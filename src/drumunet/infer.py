"""End-to-end DrumUNet transcription runtime and Bayes/HMM decoding."""
from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CANONICAL_DRUM_LABELS, DrumUNetConfig, StereoLogMelConfig
from .features import (
    extract_stereo_logmel,
    load_bar_boundaries,
    normalize_logmel,
    warmup_mel_extractor,
)
from .groove_hmm import (
    DEFAULT_GROOVE_HMM_CONFIG,
    GrooveHMMConfig,
    apply_groove_hmm_to_probs,
)
from .model import (
    DrumUNet,
    encode_song_chunked,
    load_drumunet_checkpoint,
)
from .resources import require_drumunet_checkpoint, sha256_file

VALID_PRECISIONS = ('auto', 'fp32', 'tf32', 'fp16')
VALID_DECODINGS = ('auto', 'argmax', 'mbr_f1')
DEFAULT_MBR_F1_THRESHOLD = 0.44


def configure_device(
    device_str: str | None = None, *, precision: str = 'auto'
) -> torch.device:
    """Resolve compute device (`cuda > mps > cpu`) and configure matrix precision."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(f'Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}')
    if device_str is not None:
        device = torch.device(device_str)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    if device.type == 'cuda':
        allow_tf32 = precision != 'fp32'
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    return device


def decode_s59_candidate_indices(
    energies: np.ndarray,
    candidates: np.ndarray,
    *,
    decoding: str = 'argmax',
    mbr_threshold: float = DEFAULT_MBR_F1_THRESHOLD,
) -> np.ndarray:
    """Select S59 candidate indices per onset via `argmax` or uniform-threshold MBR-F1 Bayes."""
    if decoding not in ('argmax', 'mbr_f1'):
        raise ValueError(f"Unsupported decoding {decoding!r}; expected 'argmax' or 'mbr_f1'")
    if energies.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    cands_f = np.asarray(candidates, dtype=np.float64)
    n_cands = int(cands_f.shape[0])
    e_sub = np.asarray(energies, dtype=np.float64)[:, :n_cands]
    if decoding == 'argmax':
        return np.argmax(e_sub, axis=1).astype(np.int64)
    e_max = np.max(e_sub, axis=1, keepdims=True)
    probs = np.exp(e_sub - e_max)
    probs /= np.sum(probs, axis=1, keepdims=True)
    p_marg = probs @ cands_f
    return np.argmax((p_marg - float(mbr_threshold)) @ cands_f.T, axis=1).astype(np.int64)


def format_events(
    bars: Sequence[Mapping[str, Any]],
    onsets_per_bar: Sequence[Sequence[float]],
    energies_per_bar: Sequence[np.ndarray],
    candidates: np.ndarray,
    labels: Sequence[str],
    *,
    decoding: str = 'argmax',
    mbr_threshold: float = DEFAULT_MBR_F1_THRESHOLD,
    groove_hmm: GrooveHMMConfig | bool | None = None,
) -> list[dict[str, Any]]:
    """Decode S59 instrument sets into time-sorted drum events."""
    if groove_hmm is True:
        active_cfg: GrooveHMMConfig | None = DEFAULT_GROOVE_HMM_CONFIG
    elif isinstance(groove_hmm, GrooveHMMConfig) and groove_hmm.enabled:
        active_cfg = groove_hmm
    else:
        active_cfg = None

    if active_cfg is not None and decoding == 'mbr_f1':
        cands_f = np.asarray(candidates, dtype=np.float64)
        n_cands = int(cands_f.shape[0])
        flat_list_bidx: list[int] = []
        flat_song_bidx: list[int] = []
        flat_ts: list[float] = []
        flat_energies: list[np.ndarray] = []
        for list_bar_idx, (bar, ts, energies) in enumerate(
            zip(bars, onsets_per_bar, energies_per_bar, strict=True)
        ):
            if len(ts) == 0:
                continue
            song_bar_idx = int(bar.get('bar_index', list_bar_idx))
            e_arr = np.asarray(energies, dtype=np.float64)[:, :n_cands]
            for idx_ev, t in enumerate(ts):
                flat_list_bidx.append(list_bar_idx)
                flat_song_bidx.append(song_bar_idx)
                flat_ts.append(float(t))
                flat_energies.append(e_arr[idx_ev])
        if not flat_ts:
            return []
        e_mat = np.stack(flat_energies, axis=0)
        e_max = np.max(e_mat, axis=1, keepdims=True)
        probs = np.exp(e_mat - e_max)
        probs /= np.sum(probs, axis=1, keepdims=True)
        probs_hmm = apply_groove_hmm_to_probs(
            probs,
            np.asarray(flat_song_bidx, dtype=np.int64),
            np.asarray(flat_ts, dtype=np.float64),
            candidates,
            labels,
            active_cfg,
        )
        p_marg = probs_hmm @ cands_f
        cids = np.argmax((p_marg - float(mbr_threshold)) @ cands_f.T, axis=1).astype(np.int64)
        chosen = np.asarray(candidates, dtype=np.uint8)[cids]
        events: list[dict[str, Any]] = []
        for list_bar_idx, t, vec in zip(flat_list_bidx, flat_ts, chosen, strict=True):
            active = [labels[k] for k in range(len(labels)) if int(vec[k])]
            events.append(
                {
                    'bar_index': list_bar_idx,
                    'onset_seconds': round(float(t), 6),
                    'labels': active,
                }
            )
        events.sort(key=lambda e: e['onset_seconds'])
        return events

    events = []
    for bar_idx, (_bar, ts, energies) in enumerate(
        zip(bars, onsets_per_bar, energies_per_bar, strict=True)
    ):
        if len(ts) == 0:
            continue
        cids = decode_s59_candidate_indices(
            energies, candidates, decoding=decoding, mbr_threshold=mbr_threshold
        )
        chosen = candidates[cids].astype(np.uint8)
        for t, vec in zip(ts, chosen, strict=True):
            active = [labels[k] for k in range(len(labels)) if int(vec[k])]
            events.append(
                {
                    'bar_index': bar_idx,
                    'onset_seconds': round(float(t), 6),
                    'labels': active,
                }
            )
    events.sort(key=lambda e: e['onset_seconds'])
    return events


class DrumUNetTranscriber:
    """Reusable loaded `DrumUNet` runtime optimized per hardware backend (CUDA / MPS / CPU)."""

    def __init__(
        self,
        ckpt: Path | str | Mapping[str, Any] | None = None,
        *,
        device: torch.device | str | None = None,
        precision: str = 'auto',
        chunk_frames: int | None = None,
        channels_last: bool | None = None,
        model_cache: Path | str | None = None,
        allow_download: bool = True,
        decoding: str = 'auto',
        mbr_threshold: float = DEFAULT_MBR_F1_THRESHOLD,
        groove_hmm: bool | str | GrooveHMMConfig = 'auto',
    ) -> None:
        if precision not in VALID_PRECISIONS:
            raise ValueError(
                f'Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}'
            )
        if decoding not in VALID_DECODINGS:
            raise ValueError(
                f'Unsupported decoding {decoding!r}; expected one of {VALID_DECODINGS}'
            )
        self.precision = precision
        self.device = (
            device
            if isinstance(device, torch.device)
            else configure_device(device, precision=precision)
        )
        if self.device.type == 'cuda':
            allow_tf32 = precision != 'fp32'
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32

        if ckpt is None or isinstance(ckpt, (Path, str)):
            resolved_ckpt = require_drumunet_checkpoint(
                ckpt,
                model_cache=model_cache,
                allow_download=allow_download,
                verify_cached=(ckpt is None),
            )
            self.checkpoint_path: Path | None = resolved_ckpt
            model, ck = load_drumunet_checkpoint(resolved_ckpt, self.device)
        else:
            self.checkpoint_path = None
            ck = dict(ckpt)
            cfg = DrumUNetConfig(**ck['model_config'])
            cands = np.asarray(ck['candidates'], dtype=np.uint8)
            model = DrumUNet(cfg, cands).to(self.device).eval()
            model.load_state_dict(ck['model_state_dict'], strict=True)

        self._use_cuda_bf16 = bool(
            self.device.type == 'cuda' and precision == 'auto' and torch.cuda.is_bf16_supported()
        )
        self._native_fp16 = bool(
            self.device.type == 'cuda'
            and (
                precision == 'fp16'
                or (
                    precision == 'auto'
                    and not self._use_cuda_bf16
                    and torch.cuda.get_device_capability(self.device)[0] >= 7
                )
            )
        )
        if self._native_fp16:
            model.half()

        use_cl = (
            (self.device.type == 'mps' or self._native_fp16 or self._use_cuda_bf16)
            if channels_last is None
            else bool(channels_last)
        )
        if use_cl:
            model.enable_channels_last(True)

        self.model = model
        self.checkpoint = ck
        self.candidates = np.asarray(ck['candidates'], dtype=np.uint8)
        self.label_vocabulary = list(ck.get('label_vocabulary', CANONICAL_DRUM_LABELS))

        raw_mel_cfg = dict(ck.get('mel_config', {}))
        win_raw = raw_mel_cfg.get('win_lengths', (512, 2048))
        self.mel_config = StereoLogMelConfig(
            sample_rate=int(raw_mel_cfg.get('sample_rate', 44100)),
            hop_length=int(raw_mel_cfg.get('hop_length', 256)),
            n_fft=int(raw_mel_cfg.get('n_fft', 2048)),
            win_lengths=(int(win_raw[0]), int(win_raw[1])),
            n_mels=int(raw_mel_cfg.get('n_mels', model.cfg.n_mels)),
            fmin=float(raw_mel_cfg.get('fmin', 30.0)),
            fmax=float(raw_mel_cfg.get('fmax', 20000.0)),
            htk=bool(raw_mel_cfg.get('htk', False)),
            db_floor=float(raw_mel_cfg.get('db_floor', -100.0)),
            db_ceiling=float(raw_mel_cfg.get('db_ceiling', 20.0)),
            spec_2048_scale=float(raw_mel_cfg.get('spec_2048_scale', 0.25)),
            ild_clip_db=float(raw_mel_cfg.get('ild_clip_db', 20.0)),
            ild_soft_limit_db=float(raw_mel_cfg.get('ild_soft_limit_db', 12.0)),
        )

        self.global_mean = np.asarray(ck['global_mean'], dtype=np.float32)
        self.global_scale = np.asarray(ck['global_scale'], dtype=np.float32)
        mean_t = torch.from_numpy(self.global_mean).to(self.device)
        inv_scale_t = 1.0 / torch.from_numpy(self.global_scale).to(self.device)
        self._mean_t = mean_t[None, :, None] if self.global_mean.ndim == 1 else mean_t[:, :, None]
        self._inv_scale_t = (
            inv_scale_t[None, :, None] if self.global_scale.ndim == 1 else inv_scale_t[:, :, None]
        )

        self.default_threshold = float(ck.get('default_threshold', ck.get('best_threshold', 0.36)))
        self.min_peak_distance_frames = int(ck.get('min_peak_distance_frames', 4))
        self.default_decoding = (
            str(ck.get('decoding', 'mbr_f1')) if decoding == 'auto' else str(decoding)
        )
        if self.default_decoding not in ('argmax', 'mbr_f1'):
            raise ValueError(f'Invalid resolved decoding {self.default_decoding!r}')
        self.mbr_threshold = float(ck.get('mbr_threshold', mbr_threshold))
        self.checkpoint_sha256: str | None = (
            sha256_file(self.checkpoint_path) if self.checkpoint_path is not None else None
        )

        raw_groove = ck.get('groove_hmm_config')
        self.groove_hmm_config: GrooveHMMConfig | None = (
            GrooveHMMConfig.from_dict(raw_groove) if raw_groove is not None else None
        )
        self.default_groove_hmm_policy: bool | str | GrooveHMMConfig = groove_hmm
        self._resolve_groove_hmm(None)
        self.chunk_frames = 4096 if chunk_frames is None else int(chunk_frames)

    def provenance(self) -> dict[str, str]:
        """Return checkpoint identity fields recorded in transcription outputs."""
        if self.checkpoint_sha256 is not None:
            return {'checkpoint_sha256': self.checkpoint_sha256}
        return {}

    def _autocast_ctx(self) -> contextlib.AbstractContextManager[Any]:
        if self._use_cuda_bf16:
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _resolve_decoding(self, decoding: str | None) -> str:
        resolved = (
            self.default_decoding if (decoding is None or decoding == 'auto') else str(decoding)
        )
        if resolved not in ('argmax', 'mbr_f1'):
            raise ValueError(
                f'Unsupported decoding {resolved!r}; expected one of {VALID_DECODINGS}'
            )
        return resolved

    def _resolve_groove_hmm(
        self, groove_hmm: bool | str | GrooveHMMConfig | None
    ) -> GrooveHMMConfig | None:
        """Resolve right-hand groove continuity policy (`auto`, bool, or `GrooveHMMConfig`)."""
        policy = self.default_groove_hmm_policy if groove_hmm is None else groove_hmm
        if isinstance(policy, GrooveHMMConfig):
            return policy if policy.enabled else None
        if policy is False:
            return None
        if policy is True:
            if self.groove_hmm_config is not None and self.groove_hmm_config.enabled:
                return self.groove_hmm_config
            return DEFAULT_GROOVE_HMM_CONFIG
        if policy == 'auto':
            if self.groove_hmm_config is not None and self.groove_hmm_config.enabled:
                return self.groove_hmm_config
            return None
        raise ValueError(
            f"Unsupported groove_hmm policy {policy!r}; expected 'auto', bool, or GrooveHMMConfig"
        )

    def extract_features_from_waveform(
        self, audio: np.ndarray, sample_rate: int = 44100
    ) -> np.ndarray:
        """Extract `[3, 128, T]` dual-window stereo Log-Mel features matching this model."""
        return extract_stereo_logmel(
            audio, sample_rate=int(sample_rate), cfg=self.mel_config, device=self.device
        )

    @torch.inference_mode()
    def warmup(self) -> None:
        """Warm up device kernels and cached Mel filterbanks."""
        warmup_mel_extractor(cfg=self.mel_config, device=self.device)
        dtype = torch.float16 if self._native_fp16 else torch.float32
        dummy = torch.zeros(
            (1, self.model.cfg.in_channels, self.model.cfg.n_mels, 512),
            device=self.device,
            dtype=dtype,
        )
        with self._autocast_ctx():
            h1, h2, p2_tf, b1 = encode_song_chunked(
                self.model,
                dummy,
                self.device,
                chunk=self.chunk_frames,
                halo=self.model.cfg.chunk_halo_frames,
            )
            self.model.infer_song_bars(
                h1,
                h2,
                p2_tf,
                b1,
                [
                    {'start_seconds': 0.0, 'end_seconds': 1.0},
                    {'start_seconds': 1.0, 'end_seconds': 2.2},
                ],
                self.device,
                threshold=0.0,
                min_dist_frames=64,
            )
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elif self.device.type == 'mps':
            torch.mps.synchronize()

    @torch.inference_mode()
    def transcribe_mel(
        self,
        raw_mel: np.ndarray,
        bars: Sequence[Mapping[str, Any]] | None = None,
        *,
        threshold: float | None = None,
        min_dist_frames: int | None = None,
        bar_seconds: float = 2.0,
        batch_mode: str = 'auto',
        decoding: str | None = None,
        groove_hmm: bool | str | GrooveHMMConfig | None = None,
    ) -> dict[str, Any]:
        """Transcribe a raw `[3, 128, T]` stereo Log-Mel array using `DrumUNet`."""
        resolved_decoding = self._resolve_decoding(decoding)
        active_groove_hmm = self._resolve_groove_hmm(groove_hmm)
        thr = float(threshold if threshold is not None else self.default_threshold)
        min_dist = int(
            min_dist_frames if min_dist_frames is not None else self.min_peak_distance_frames
        )
        bar_list: list[dict[str, Any]] = (
            [dict(b) for b in bars]
            if bars is not None
            else load_bar_boundaries(int(raw_mel.shape[-1]), None, bar_seconds=bar_seconds)
        )

        if self.device.type in ('cuda', 'mps'):
            raw_arr = np.asarray(raw_mel, dtype=np.float32)
            if raw_arr.ndim != 3:
                raise ValueError(f'Expected 3D [C, F, T] feature array, got shape {raw_arr.shape}')
            raw_t = torch.from_numpy(np.ascontiguousarray(raw_arr)).to(self.device)
            feat: np.ndarray | torch.Tensor = ((raw_t - self._mean_t) * self._inv_scale_t)[None]
            del raw_t
            if self._native_fp16:
                feat = feat.half()
        else:
            feat = normalize_logmel(raw_mel, self.global_mean, self.global_scale)

        try:
            with self._autocast_ctx():
                h1, h2, p2_tf, b1 = encode_song_chunked(
                    self.model,
                    feat,
                    self.device,
                    chunk=self.chunk_frames,
                    halo=self.model.cfg.chunk_halo_frames,
                )
                del feat
                if self.device.type == 'mps':
                    torch.mps.empty_cache()
                onsets_per_bar, energies_per_bar = self.model.infer_song_bars(
                    h1,
                    h2,
                    p2_tf,
                    b1,
                    bar_list,
                    self.device,
                    threshold=thr,
                    min_dist_frames=min_dist,
                    batch_mode=batch_mode,
                )
                del h1, h2, p2_tf, b1
        finally:
            if self.device.type == 'mps':
                torch.mps.empty_cache()

        out: dict[str, Any] = {
            'mode': 'drumunet',
            'model': 'DrumUNet',
            **self.provenance(),
            'threshold': thr,
            'min_peak_distance_frames': min_dist,
            'decoding': resolved_decoding,
            'label_vocabulary': self.label_vocabulary,
            'bars': bar_list,
            'events': format_events(
                bar_list,
                onsets_per_bar,
                energies_per_bar,
                self.candidates,
                self.label_vocabulary,
                decoding=resolved_decoding,
                mbr_threshold=self.mbr_threshold,
                groove_hmm=(active_groove_hmm if resolved_decoding == 'mbr_f1' else None),
            ),
        }
        if resolved_decoding == 'mbr_f1':
            out['mbr_threshold'] = self.mbr_threshold
            if active_groove_hmm is not None:
                out['groove_hmm'] = active_groove_hmm.to_dict()
        return out

    def transcribe_audio(
        self,
        audio_path: Path | str,
        bars_json: Path | str | None = None,
        *,
        threshold: float | None = None,
        min_dist_frames: int | None = None,
        bar_seconds: float = 2.0,
        batch_mode: str = 'auto',
        decoding: str | None = None,
        groove_hmm: bool | str | GrooveHMMConfig | None = None,
    ) -> dict[str, Any]:
        """Extract acoustic features from an audio file and run `DrumUNet` transcription."""
        import soundfile as sf

        audio, sr = sf.read(Path(audio_path), dtype='float32', always_2d=True)
        raw_mel = self.extract_features_from_waveform(audio.T, int(sr))
        bars = load_bar_boundaries(int(raw_mel.shape[-1]), bars_json, bar_seconds=bar_seconds)
        return self.transcribe_mel(
            raw_mel,
            bars,
            threshold=threshold,
            min_dist_frames=min_dist_frames,
            batch_mode=batch_mode,
            decoding=decoding,
            groove_hmm=groove_hmm,
        )


@torch.inference_mode()
def transcribe_mel(
    raw_mel: np.ndarray,
    ckpt_path: Path | str | None = None,
    bars: Sequence[Mapping[str, Any]] | None = None,
    *,
    device: torch.device | str | None = None,
    threshold: float | None = None,
    min_dist_frames: int | None = None,
    bar_seconds: float = 2.0,
    precision: str = 'auto',
    model_cache: Path | str | None = None,
    allow_download: bool = True,
) -> dict[str, Any]:
    """Transcribe a raw `[3, 128, T]` Log-Mel array using a cached or downloaded `DrumUNet`."""
    runner = DrumUNetTranscriber(
        ckpt_path,
        device=device,
        precision=precision,
        model_cache=model_cache,
        allow_download=allow_download,
    )
    return runner.transcribe_mel(
        raw_mel,
        bars,
        threshold=threshold,
        min_dist_frames=min_dist_frames,
        bar_seconds=bar_seconds,
    )


def transcribe_audio(
    audio_path: Path | str,
    ckpt_path: Path | str | None = None,
    bars_json: Path | str | None = None,
    *,
    device: torch.device | str | None = None,
    threshold: float | None = None,
    min_dist_frames: int | None = None,
    bar_seconds: float = 2.0,
    precision: str = 'auto',
    model_cache: Path | str | None = None,
    allow_download: bool = True,
) -> dict[str, Any]:
    """Extract features from audio and transcribe using a cached or downloaded `DrumUNet`."""
    runner = DrumUNetTranscriber(
        ckpt_path,
        device=device,
        precision=precision,
        model_cache=model_cache,
        allow_download=allow_download,
    )
    return runner.transcribe_audio(
        audio_path,
        bars_json,
        threshold=threshold,
        min_dist_frames=min_dist_frames,
        bar_seconds=bar_seconds,
    )
