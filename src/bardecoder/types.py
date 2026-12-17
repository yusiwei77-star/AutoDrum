"""Public data structures and constants for `bardecoder`."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

DEFAULT_MEL_FPS: float = 44100.0 / 256.0


@dataclass(frozen=True, slots=True)
class BeatTrackerEvidence:
    """Raw beat/downbeat frame and pulse evidence consumed by `bardecoder`."""

    raw_beats: np.ndarray
    raw_downbeats: np.ndarray
    beat_logits: np.ndarray
    downbeat_logits: np.ndarray
    frame_rate_hz: float = 50.0
    checkpoint: str = 'final0'


@dataclass(frozen=True, slots=True)
class BarGrid:
    """Decoded bar boundaries, meter, tempo, and beat timestamps for a whole track."""

    id: str
    bpm: float
    numerator: int
    denominator: Literal[4, 8]
    beat_times: list[float]
    downbeat_times: list[float]
    confidence: float = 0.95
    source: str = 'bardecoder:dp_flux'
    raw_beat_times: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize grid metadata and timestamps to a JSON-compatible dictionary."""
        return asdict(self)
