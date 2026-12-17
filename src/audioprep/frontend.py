"""Unified Step 1-3 audio frontend combining decode, BS-RoFormer-SW separation, and Beat This!."""
from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any

import numpy as np

from .beat_this import ResidentBeatThisEngine
from .bs_roformer import DEFAULT_SEPARATOR_OVERLAP, ResidentBSRoFormerEngine
from .decode import decode_audio_stereo_44k, sanitize_waveform_stereo, stereo_to_mono
from .runtime import resolve_device_runtime
from .types import DEFAULT_SAMPLE_RATE, PreparedTrack, RawBeatEvidence


class AudioFrontend:
    """Resident audio frontend orchestrating decoding, drum separation, and beat tracking."""

    def __init__(
        self,
        device: Any = None,
        *,
        precision: str = 'auto',
        model_cache: Path | str | None = None,
        separator_overlap: float | None = None,
        separator_batch_size: int | None = None,
        bs_roformer_config: Path | str | None = None,
        bs_roformer_ckpt: Path | str | None = None,
        beat_this_ckpt: Path | str | None = None,
        enable_separation: bool = True,
        enable_beat_tracking: bool = True,
        allow_download: bool = True,
    ) -> None:
        eff_overlap = (
            DEFAULT_SEPARATOR_OVERLAP if separator_overlap is None else float(separator_overlap)
        )
        if not (0.0 <= eff_overlap < 1.0):
            raise ValueError(
                f'separator_overlap must be in [0.0, 1.0), got {separator_overlap!r}'
            )
        self.runtime = resolve_device_runtime(device, precision=precision)
        self.device = self.runtime.device
        self.precision = self.runtime.precision
        self.model_cache = model_cache
        self.separator_overlap = eff_overlap
        self.separator_batch_size = separator_batch_size
        self.bs_roformer_config = bs_roformer_config
        self.bs_roformer_ckpt = bs_roformer_ckpt
        self.beat_this_ckpt = beat_this_ckpt
        self.enable_separation = bool(enable_separation)
        self.enable_beat_tracking = bool(enable_beat_tracking)
        self.allow_download = bool(allow_download)
        self._overlap_beat_this_on_cpu = bool(
            self.runtime.overlap_beat_this_on_cpu
            and self.enable_separation
            and self.enable_beat_tracking
        )
        self._separator: ResidentBSRoFormerEngine | None = None
        self._beat_this: ResidentBeatThisEngine | None = None

    @property
    def separator(self) -> ResidentBSRoFormerEngine:
        """Lazily initialize and return the resident BS-RoFormer-SW separator."""
        if self._separator is None:
            self._separator = ResidentBSRoFormerEngine(
                self.device,
                model_cache=self.model_cache,
                config_path=self.bs_roformer_config,
                ckpt_path=self.bs_roformer_ckpt,
                overlap=self.separator_overlap,
                batch_size=self.separator_batch_size,
                precision=self.precision,
                allow_download=self.allow_download,
            )
        return self._separator

    @property
    def beat_this(self) -> ResidentBeatThisEngine:
        """Lazily initialize and return the resident Beat This! tracker."""
        if self._beat_this is None:
            target_device = 'cpu' if self._overlap_beat_this_on_cpu else self.device
            target_precision = 'fp32' if target_device == 'cpu' else self.precision
            self._beat_this = ResidentBeatThisEngine(
                target_device,
                model_cache=self.model_cache,
                checkpoint_path=self.beat_this_ckpt,
                precision=target_precision,
                allow_download=self.allow_download,
            )
        return self._beat_this

    def warmup(self) -> None:
        """Preload configured frontend models onto the resolved target device."""
        if self.enable_separation:
            self.separator.warmup()
        if self.enable_beat_tracking:
            self.beat_this.warmup()

    def prepare_waveform(
        self,
        mix_stereo_44k: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        *,
        drums_waveform: np.ndarray | None = None,
        separator_overlap: float | None = None,
        run_separation: bool | None = None,
        run_beat_tracking: bool | None = None,
        source_path: Path | str | None = None,
        decode_ms: float = 0.0,
    ) -> PreparedTrack:
        """Run optional BS-RoFormer-SW separation and Beat This! analysis on a waveform."""
        arr = np.asarray(mix_stereo_44k, dtype=np.float32)
        if arr.ndim == 1:
            stereo = np.ascontiguousarray(np.stack([arr, arr], axis=0))
        elif arr.ndim == 2 and arr.shape[0] == 2:
            stereo = np.ascontiguousarray(arr)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            stereo = np.ascontiguousarray(arr.T)
        else:
            raise ValueError(f'Expected stereo [2, N] or mono [N] mix array, got shape {arr.shape}')

        stereo, _sanitize_info = sanitize_waveform_stereo(stereo, int(sample_rate))
        mono = stereo_to_mono(stereo)
        sr = int(sample_rate)
        duration_sec = stereo.shape[1] / float(sr) if sr > 0 else 0.0

        do_sep = self.enable_separation if run_separation is None else bool(run_separation)
        do_beat = (
            self.enable_beat_tracking if run_beat_tracking is None else bool(run_beat_tracking)
        )

        separation_ms = 0.0
        beat_this_ms = 0.0
        drums_stereo: np.ndarray | None = (
            np.asarray(drums_waveform, dtype=np.float32) if drums_waveform is not None else None
        )
        beat_evidence: RawBeatEvidence | None = None

        overlap_cpu_beat = (
            do_sep
            and drums_stereo is None
            and do_beat
            and self.device.type == 'mps'
            and self._overlap_beat_this_on_cpu
        )
        if overlap_cpu_beat:
            sep_engine = self.separator
            bt_engine = self.beat_this
            if getattr(getattr(bt_engine, 'device', None), 'type', 'cpu') == 'cpu':

                def _run_beat_timed() -> tuple[RawBeatEvidence, float]:
                    bt_t0 = time.perf_counter()
                    ev = bt_engine.analyze_mono(mono, sr)
                    return ev, (time.perf_counter() - bt_t0) * 1000.0

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    bt_fut = pool.submit(_run_beat_timed)
                    try:
                        t0 = time.perf_counter()
                        drums_stereo = sep_engine.separate_drums(stereo, overlap=separator_overlap)
                        self.runtime.sync()
                        separation_ms = (time.perf_counter() - t0) * 1000.0
                    except Exception:
                        bt_fut.cancel()
                        raise
                    beat_evidence, beat_this_ms = bt_fut.result()

                return PreparedTrack(
                    mix_stereo=stereo,
                    mix_mono=mono,
                    drums_stereo=drums_stereo,
                    beat_evidence=beat_evidence,
                    sample_rate=sr,
                    duration_seconds=duration_sec,
                    decode_ms=float(decode_ms),
                    separation_ms=separation_ms,
                    beat_this_ms=beat_this_ms,
                    source_path=Path(source_path) if source_path is not None else None,
                )

        if drums_stereo is None and do_sep:
            t0 = time.perf_counter()
            drums_stereo = self.separator.separate_drums(stereo, overlap=separator_overlap)
            self.runtime.sync()
            separation_ms = (time.perf_counter() - t0) * 1000.0

        if do_beat:
            t0 = time.perf_counter()
            beat_evidence = self.beat_this.analyze_mono(mono, sr)
            self.runtime.sync()
            beat_this_ms = (time.perf_counter() - t0) * 1000.0

        return PreparedTrack(
            mix_stereo=stereo,
            mix_mono=mono,
            drums_stereo=drums_stereo,
            beat_evidence=beat_evidence,
            sample_rate=sr,
            duration_seconds=duration_sec,
            decode_ms=float(decode_ms),
            separation_ms=separation_ms,
            beat_this_ms=beat_this_ms,
            source_path=Path(source_path) if source_path is not None else None,
        )

    def prepare_file(
        self,
        audio_path: Path | str,
        *,
        drums_waveform: np.ndarray | None = None,
        separator_overlap: float | None = None,
        run_separation: bool | None = None,
        run_beat_tracking: bool | None = None,
        max_duration_seconds: float | None = None,
    ) -> PreparedTrack:
        """Decode an audio file and run BS-RoFormer-SW separation + Beat This! tracking."""
        path = Path(audio_path)
        t0 = time.perf_counter()
        stereo = decode_audio_stereo_44k(path, max_duration_seconds=max_duration_seconds)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        return self.prepare_waveform(
            stereo,
            sample_rate=DEFAULT_SAMPLE_RATE,
            drums_waveform=drums_waveform,
            separator_overlap=separator_overlap,
            run_separation=run_separation,
            run_beat_tracking=run_beat_tracking,
            source_path=path,
            decode_ms=decode_ms,
        )


def prepare_audio(
    audio_path: Path | str,
    *,
    device: Any = None,
    precision: str = 'auto',
    model_cache: Path | str | None = None,
    separator_overlap: float | None = None,
    separator_batch_size: int | None = None,
    bs_roformer_config: Path | str | None = None,
    bs_roformer_ckpt: Path | str | None = None,
    beat_this_ckpt: Path | str | None = None,
    drums_waveform: np.ndarray | None = None,
    run_separation: bool = True,
    run_beat_tracking: bool = True,
    allow_download: bool = True,
) -> PreparedTrack:
    """One-shot Steps 1-3 preparation for an audio file."""
    frontend = AudioFrontend(
        device=device,
        precision=precision,
        model_cache=model_cache,
        separator_overlap=separator_overlap,
        separator_batch_size=separator_batch_size,
        bs_roformer_config=bs_roformer_config,
        bs_roformer_ckpt=bs_roformer_ckpt,
        beat_this_ckpt=beat_this_ckpt,
        enable_separation=run_separation,
        enable_beat_tracking=run_beat_tracking,
        allow_download=allow_download,
    )
    return frontend.prepare_file(
        audio_path,
        drums_waveform=drums_waveform,
        run_separation=run_separation,
        run_beat_tracking=run_beat_tracking,
    )
