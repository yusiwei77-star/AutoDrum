"""Resident in-process Beat This! tracker engine returning raw pulses and frame logits."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .resources import require_beat_this_checkpoint
from .runtime import resolve_device_runtime
from .types import DEFAULT_BEAT_FPS, DEFAULT_SAMPLE_RATE, RawBeatEvidence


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
    from beat_this.inference import aggregate_prediction, split_piece

    dev_type = tracker.device.type
    use_amp = bool(use_fp16 and dev_type in ('cuda', 'mps'))
    bs = max(1, int(batch_size))

    with torch.inference_mode():
        spect = tracker.signal2spect(mono_44k, sample_rate)
        chunks, starts = split_piece(spect, 1500, border_size=6, avoid_short_end=True)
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

        b_logits, db_logits = aggregate_prediction(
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
        from beat_this.inference import Audio2Frames, Postprocessor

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
        self._tracker = Audio2Frames(
            checkpoint_path=str(self.checkpoint),
            device=str(self.device),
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
            from beat_this.inference import Audio2Frames

            self._cpu_tracker = Audio2Frames(
                checkpoint_path=str(self.checkpoint),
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
