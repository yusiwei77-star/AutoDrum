"""Public dataclasses and audio/beat frontend types for `audioprep`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SAMPLE_RATE: int = 44100
DEFAULT_BEAT_FPS: float = 50.0


@dataclass(frozen=True, slots=True)
class TrackAudio:
    """In-memory decoded stereo track (`[2, N]` float32) with metadata."""

    stereo: np.ndarray
    sample_rate: int = DEFAULT_SAMPLE_RATE
    source_path: Path | None = None

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(self.stereo.shape[-1]) / float(self.sample_rate)

    def to_mono(self) -> np.ndarray:
        """Return contiguous `float32` `[N]` mono mixdown."""
        if self.stereo.ndim == 1:
            return np.ascontiguousarray(self.stereo, dtype=np.float32)
        return np.ascontiguousarray(np.mean(self.stereo, axis=0, dtype=np.float32))


@dataclass(frozen=True, slots=True)
class RawBeatEvidence:
    """Raw beat/downbeat timestamps and frame logits duck-typed for `bardecoder`."""

    raw_beats: np.ndarray
    raw_downbeats: np.ndarray
    beat_logits: np.ndarray
    downbeat_logits: np.ndarray
    frame_rate_hz: float = DEFAULT_BEAT_FPS
    checkpoint: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedTrack:
    """Combined Step 1-3 audio frontend output ready for bar decoding & drum transcription."""

    mix_stereo: np.ndarray
    mix_mono: np.ndarray
    drums_stereo: np.ndarray | None
    beat_evidence: RawBeatEvidence | None
    sample_rate: int = DEFAULT_SAMPLE_RATE
    duration_seconds: float = 0.0
    decode_ms: float = 0.0
    separation_ms: float = 0.0
    beat_this_ms: float = 0.0
    source_path: Path | None = None
