"""Public dataclasses and configuration types for `rhythmquant`."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TPQ: int = 480


@dataclass(frozen=True, slots=True)
class BarSpan:
    """Metric bounds and time signature of a single musical bar."""

    start_seconds: float
    end_seconds: float
    numerator: int = 4
    denominator: int = 4
    bar_index: int | None = None

    def __post_init__(self) -> None:
        if float(self.end_seconds) <= float(self.start_seconds):
            raise ValueError(
                f'BarSpan end_seconds ({self.end_seconds}) must exceed start_seconds '
                f'({self.start_seconds})'
            )
        if int(self.numerator) < 1:
            raise ValueError(f'BarSpan numerator ({self.numerator}) must be >= 1')
        if int(self.denominator) not in (1, 2, 4, 8, 16):
            raise ValueError(
                f'BarSpan denominator ({self.denominator}) must be one of (1, 2, 4, 8, 16)'
            )

    @property
    def duration_seconds(self) -> float:
        return float(self.end_seconds) - float(self.start_seconds)

    @property
    def duration_ticks(self) -> int:
        return max(1, round(int(self.numerator) * TPQ * 4 / int(self.denominator)))

    @property
    def ms_per_tick(self) -> float:
        return self.duration_seconds * 1000.0 / float(self.duration_ticks)


@dataclass(frozen=True, slots=True)
class Event:
    """Continuous-time rhythmic event to be symbolically quantized."""

    time_seconds: float
    label: str
    confidence: float = 1.0
    velocity: int = 100
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class QuantizedEvent:
    """Single symbol-quantized event placed on an integer tick grid."""

    tick: int
    bar_tick: int
    label: str
    duration_ticks: int = 120
    confidence: float = 1.0
    velocity: int = 100
    flam: bool = False
    source_time_seconds: float | None = None
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class QuantizedBar:
    """Quantized bar containing tick-aligned events and selected beat subdivisions."""

    bar_index: int
    start_seconds: float
    end_seconds: float
    start_tick: int
    duration_ticks: int
    numerator: int
    denominator: int
    events: tuple[QuantizedEvent, ...] = ()
    beat_states: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SwingInfo:
    """Song-level swing feel and 16th-note swing playback diagnostics."""

    mode: Literal['NONE', 'SW16', 'SW8'] = 'NONE'
    playback_ratio: float | None = None
    swing8_feel_ratio: float | None = None
    n_offbeats: int = 0
    residual_error: float | None = None
    straight_error: float | None = None


@dataclass(frozen=True, slots=True)
class QuantizeConfig:
    """User-configurable options and physical priors for symbolic rhythm quantization."""

    debias_quarter_offset: bool = True
    metrical_hierarchy_prior: bool = True
    detect_swing16: bool = True
    detect_swing8: bool = True
    song_subdivision_prior: bool = True
    annotate_flam: bool = True
    flam_eligible_labels: frozenset[str] | None = None
    flam_exclusive_labels: frozenset[str] | None = None

    cluster_tolerance_ticks: float = 10.0
    beat_anticipation_ticks: float = 35.0
    collision_sep_ms: float = 25.0
    collision_penalty: float = 0.24
    cross_label_collision_sep_ms: float = 48.0
    cross_label_collision_penalty: float = 0.22
    ioi_regularization_weight: float = 0.20
    flam_window_ms: float = 58.0
    flam_min_ms: float = 20.0
    isolated_flam_max_ms: float = 65.0
    flam_min_hand_neighbor_ms: float = 120.0
    eb_weight: float = 0.015
    eb_smoothing: float = 2.0
    max_debias_ms: float = 15.0
    max_debias_ticks: float = 25.0
    default_note_duration_ticks: int = 120
    mutually_exclusive_label_groups: tuple[tuple[str, ...], ...] = (
        ('hihat_open', 'hihat_closed'),
        ('snare', 'side_stick'),
    )


@dataclass(frozen=True, slots=True)
class QuantizeDiagnostics:
    """Track-level summary statistics produced during quantization."""

    debias_ticks: float
    debias_ms: float
    swing: SwingInfo = field(default_factory=SwingInfo)
    state_counts: dict[str, int] = field(default_factory=dict)
    flam_count: int = 0


@dataclass(frozen=True, slots=True)
class QuantizeResult:
    """Dual playback/score quantized bars and track-level diagnostics."""

    playback_bars: tuple[QuantizedBar, ...]
    score_bars: tuple[QuantizedBar, ...]
    diagnostics: QuantizeDiagnostics

    def to_dict(self) -> dict[str, Any]:
        """Serialize quantization results to JSON-compatible dictionaries and lists."""
        return asdict(self)
