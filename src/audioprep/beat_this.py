"""Resident in-process Beat This! tracker engine returning raw pulses and frame logits."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .resources import require_beat_this_checkpoint
from .runtime import resolve_device_runtime
from .types import DEFAULT_BEAT_FPS, DEFAULT_SAMPLE_RATE, RawBeatEvidence


def _hz_to_mel_slaney(freq: float) -> float:
    f_sp = 200.0 / 3.0
    mels = float(freq) / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    if freq >= min_log_hz:
        logstep = math.log(6.4) / 27.0
        mels = min_log_mel + math.log(float(freq) / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: Any) -> Any:
    import torch

    f_sp = 200.0 / 3.0
    freqs = f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    log_t = mels >= min_log_mel
    freqs[log_t] = min_log_hz * torch.exp(logstep * (mels[log_t] - min_log_mel))
    return freqs


def _slaney_mel_filterbank(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
) -> Any:
    """Create a Slaney mel filterbank matrix matching `torchaudio.functional.melscale_fbanks`."""
    import torch

    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_min = _hz_to_mel_slaney(f_min)
    m_max = _hz_to_mel_slaney(f_max)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    zero = torch.zeros(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.max(zero, torch.min(down_slopes, up_slopes))


class _BeatThisLogMelSpect:
    """Pure-PyTorch log-mel spectrogram matching `beat_this.preprocessing.LogMelSpect`."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 441,
        f_min: float = 30.0,
        f_max: float = 11000.0,
        n_mels: int = 128,
        power: float = 1.0,
        log_multiplier: float = 1000.0,
        device: Any = 'cpu',
    ) -> None:
        import torch

        dev = torch.device(device)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.n_mels = int(n_mels)
        self.power = float(power)
        self.log_multiplier = float(log_multiplier)
        self.device = dev
        self.window = torch.hann_window(self.n_fft, device=dev, dtype=torch.float32)
        self.fb = _slaney_mel_filterbank(
            self.n_fft // 2 + 1,
            self.f_min,
            self.f_max,
            self.n_mels,
            self.sample_rate,
        ).to(device=dev, dtype=torch.float32)

    def __call__(self, x: Any) -> Any:
        import torch

        spec = torch.stft(
            input=x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode='reflect',
            normalized=True,
            onesided=True,
            return_complex=True,
        ).abs()
        if self.power != 1.0:
            spec = spec.pow(self.power)
        mel = torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)
        return torch.log1p(self.log_multiplier * mel.T)


def _zeropad(spect: Any, left: int = 0, right: int = 0) -> Any:
    import torch.nn.functional as F

    if left == 0 and right == 0:
        return spect
    return F.pad(spect, (0, 0, left, right), 'constant', 0)


def _split_piece(
    spect: Any,
    chunk_size: int,
    border_size: int = 6,
    avoid_short_end: bool = True,
) -> tuple[list[Any], np.ndarray]:
    n_frames = len(spect)
    starts = np.arange(-border_size, n_frames - border_size, chunk_size - 2 * border_size)
    if avoid_short_end and n_frames > chunk_size - 2 * border_size:
        starts[-1] = n_frames - (chunk_size - border_size)
    chunks = [
        _zeropad(
            spect[max(int(start), 0) : min(int(start) + chunk_size, n_frames)],
            left=max(0, -int(start)),
            right=max(0, min(border_size, int(start) + chunk_size - n_frames)),
        )
        for start in starts
    ]
    return chunks, starts


def _aggregate_prediction(
    pred_chunks: list[dict[str, Any]],
    starts: Any,
    full_size: int,
    chunk_size: int,
    border_size: int,
    overlap_mode: str,
    device: Any,
) -> tuple[Any, Any]:
    import torch

    if border_size > 0:
        pred_chunks = [
            {
                'beat': pchunk['beat'][border_size:-border_size],
                'downbeat': pchunk['downbeat'][border_size:-border_size],
            }
            for pchunk in pred_chunks
        ]
    piece_prediction_beat = torch.full((full_size,), -1000.0, device=device)
    piece_prediction_downbeat = torch.full((full_size,), -1000.0, device=device)
    seq_chunks: Any = pred_chunks
    seq_starts: Any = starts
    if overlap_mode == 'keep_first':
        seq_chunks = reversed(pred_chunks)
        seq_starts = reversed(starts)
    for start, pchunk in zip(seq_starts, seq_chunks, strict=True):
        s = int(start)
        piece_prediction_beat[s + border_size : s + chunk_size - border_size] = pchunk['beat']
        piece_prediction_downbeat[s + border_size : s + chunk_size - border_size] = pchunk[
            'downbeat'
        ]
    return piece_prediction_beat, piece_prediction_downbeat


def _load_beat_this_model(checkpoint_path: Path | str, device: Any) -> Any:
    """Load `BeatThis` weights directly without importing `beat_this.inference`/`torchaudio`."""
    import inspect

    import torch
    from beat_this.model.beat_tracker import BeatThis
    from beat_this.utils import replace_state_dict_key

    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    valid_params = set(inspect.signature(BeatThis).parameters)
    hparams = {k: v for k, v in ckpt['hyper_parameters'].items() if k in valid_params}
    model = BeatThis(**hparams)
    state_dict = replace_state_dict_key(ckpt['state_dict'], 'model.', '')
    model.load_state_dict(state_dict)
    return model.to(device).eval()


class _BeatThisTracker:
    """Pure-PyTorch Beat This! tracker mirroring `Audio2Frames` without `torchaudio`."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        device: str | Any = 'cpu',
        float16: bool = False,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.float16 = bool(float16)
        self.model = _load_beat_this_model(checkpoint_path, self.device)
        self.spect = _BeatThisLogMelSpect(device=self.device)

    def signal2spect(self, signal: np.ndarray, sr: int) -> Any:
        import soxr
        import torch

        arr = np.asarray(signal)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim != 1:
            raise ValueError(f'Expected 1D or 2D signal, got shape {arr.shape}')
        if sr != 22050:
            arr = soxr.resample(arr, in_rate=sr, out_rate=22050)
        tensor = torch.as_tensor(
            np.ascontiguousarray(arr), dtype=torch.float32, device=self.device
        )
        return self.spect(tensor)

    def __call__(self, signal: np.ndarray, sr: int) -> tuple[Any, Any]:
        import torch

        spect = self.signal2spect(signal, sr)
        chunks, starts = _split_piece(spect, 1500, border_size=6, avoid_short_end=True)
        with torch.inference_mode():
            with torch.autocast(enabled=self.float16, device_type=self.device.type):
                pred_chunks = [self.model(chunk.unsqueeze(0)) for chunk in chunks]
                pred_chunks = [
                    {'beat': p['beat'][0], 'downbeat': p['downbeat'][0]} for p in pred_chunks
                ]
                b_pred, db_pred = _aggregate_prediction(
                    pred_chunks,
                    starts,
                    spect.shape[0],
                    1500,
                    6,
                    'keep_first',
                    spect.device,
                )
        return b_pred.float(), db_pred.float()


def _as_numpy(values: Any) -> np.ndarray:
    if hasattr(values, 'detach'):
        values = values.detach()
    if hasattr(values, 'cpu'):
        values = values.cpu()
    if hasattr(values, 'numpy'):
        values = values.numpy()
    return np.asarray(values, dtype=np.float32).squeeze()


def _fuse_conv_bn(model: Any) -> None:
    """Fold eval-mode `Conv2d + BatchNorm2d` pairs inside `Sequential` blocks."""
    import torch.nn as nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    model.eval()
    for mod in model.modules():
        if not isinstance(mod, nn.Sequential):
            continue
        for idx in range(len(mod) - 1):
            conv = mod[idx]
            bn = mod[idx + 1]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                mod[idx] = fuse_conv_bn_eval(conv, bn)
                mod[idx + 1] = nn.Identity()


def _prewarm_rope_fp32(model: Any, device: Any, max_seq_len: int = 1500) -> None:
    """Populate `RotaryEmbedding` frequency caches in float32 before FP16 autocast runs."""
    import torch

    with torch.inference_mode():
        for mod in model.modules():
            if (
                getattr(mod, 'cache_if_possible', False)
                and hasattr(mod, 'rotate_queries_or_keys')
                and hasattr(mod, 'freqs')
            ):
                dim = int(mod.freqs.shape[0]) * 2
                dummy = torch.zeros((1, 1, max_seq_len, dim), device=device, dtype=torch.float32)
                mod.rotate_queries_or_keys(dummy)


def _run_tracker_batched(
    tracker: Any,
    mono_44k: np.ndarray,
    sample_rate: int,
    *,
    batch_size: int,
    use_fp16: bool,
) -> tuple[Any, Any]:
    """Run `BeatThis` chunks in equal-length micro-batches, returning CPU FP32 frame logits."""
    import torch

    dev_type = tracker.device.type
    use_amp = bool(use_fp16 and dev_type in ('cuda', 'mps'))
    bs = max(1, int(batch_size))

    with torch.inference_mode():
        spect = tracker.signal2spect(mono_44k, sample_rate)
        chunks, starts = _split_piece(spect, 1500, border_size=6, avoid_short_end=True)
        if not chunks:
            b_raw, db_raw = tracker(mono_44k, sample_rate)
            return b_raw.float().cpu(), db_raw.float().cpu()

        preds: list[dict[str, Any]] = []
        idx = 0
        n_chunks = len(chunks)
        with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
            while idx < n_chunks:
                seq_len = int(chunks[idx].shape[0])
                end = idx + 1
                while (
                    end < n_chunks
                    and (end - idx) < bs
                    and int(chunks[end].shape[0]) == seq_len
                ):
                    end += 1
                batch = (
                    chunks[idx].unsqueeze(0)
                    if (end - idx) == 1
                    else torch.stack(chunks[idx:end], dim=0)
                )
                out = tracker.model(batch)
                for k in range(end - idx):
                    preds.append({'beat': out['beat'][k], 'downbeat': out['downbeat'][k]})
                idx = end

        b_logits, db_logits = _aggregate_prediction(
            preds, starts, spect.shape[0], 1500, 6, 'keep_first', spect.device
        )
    return b_logits.float().cpu(), db_logits.float().cpu()


class ResidentBeatThisEngine:
    """Keep Beat This! `Audio2Frames` resident on device with batched inference & CPU fallback."""

    def __init__(
        self,
        device: Any = None,
        *,
        model_cache: Path | str | None = None,
        checkpoint_path: Path | str | None = None,
        batch_size: int | None = None,
        precision: str = 'auto',
        allow_download: bool = True,
    ) -> None:
        from beat_this.model.postprocessor import Postprocessor

        self.checkpoint = require_beat_this_checkpoint(
            model_cache,
            checkpoint_path=checkpoint_path,
            allow_download=allow_download,
        )
        self.runtime = resolve_device_runtime(device, precision=precision)
        self.device = self.runtime.device
        self.batch_size = (
            max(1, int(batch_size))
            if batch_size is not None
            else self.runtime.beat_this_batch_size
        )
        self._use_fp16 = bool(self.runtime.use_cuda_fp16 or self.runtime.use_mps_fp16)
        self._tracker = _BeatThisTracker(
            checkpoint_path=self.checkpoint,
            device=self.device,
            float16=self._use_fp16,
        )
        _fuse_conv_bn(self._tracker.model)
        _prewarm_rope_fp32(self._tracker.model, self.device)
        self._cpu_tracker: Any = None
        self._postprocessor = Postprocessor(type='minimal')

    def warmup(self) -> None:
        """Confirm the primary Beat This! tracker is initialized on device."""
        _ = self._tracker

    def _fallback_cpu_tracker(self) -> Any:
        if self._cpu_tracker is None:
            self._cpu_tracker = _BeatThisTracker(
                checkpoint_path=self.checkpoint,
                device='cpu',
                float16=False,
            )
            _fuse_conv_bn(self._cpu_tracker.model)
        return self._cpu_tracker

    def analyze_mono(
        self, mono_44k: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> RawBeatEvidence:
        """Estimate raw beat/downbeat timestamps and frame logits on in-memory mono audio."""
        sig = np.ascontiguousarray(mono_44k, dtype=np.float32)
        try:
            beat_logits, downbeat_logits = _run_tracker_batched(
                self._tracker,
                sig,
                sample_rate,
                batch_size=self.batch_size,
                use_fp16=self._use_fp16,
            )
        except Exception:
            if self.device.type == 'cpu':
                raise
            beat_logits, downbeat_logits = _run_tracker_batched(
                self._fallback_cpu_tracker(),
                sig,
                sample_rate,
                batch_size=4,
                use_fp16=False,
            )

        beats_arr, downbeats_arr = self._postprocessor(beat_logits, downbeat_logits)
        raw_beats = [float(value) for value in beats_arr]
        raw_downbeats = [float(value) for value in downbeats_arr]
        b_logits_np = _as_numpy(beat_logits)
        db_logits_np = _as_numpy(downbeat_logits)
        del beat_logits, downbeat_logits
        self.runtime.empty_cache()

        if len(raw_beats) < 2:
            raise RuntimeError('Beat This! returned fewer than two beats')

        return RawBeatEvidence(
            raw_beats=np.asarray(raw_beats, dtype=np.float64),
            raw_downbeats=np.asarray(raw_downbeats, dtype=np.float64),
            beat_logits=b_logits_np,
            downbeat_logits=db_logits_np,
            frame_rate_hz=DEFAULT_BEAT_FPS,
            checkpoint=str(self.checkpoint),
        )
