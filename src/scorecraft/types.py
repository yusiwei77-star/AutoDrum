"""Public dataclasses and configuration types for `scorecraft`."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

TPQ: int = 480


@dataclass(frozen=True, slots=True)
class ScoreNote:
    """Single quantized score/MIDI note anchored to a bar-relative tick."""

    bar_tick: int
    label: str
    duration_ticks: int = 120
    velocity: int = 90
    confidence: float = 1.0
    flam: bool = False
    double_stroke: bool = False
    note_id: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreBar:
    """Single musical bar containing quantized notes and metric metadata."""

    bar_number: int
    start_tick: int
    duration_ticks: int
    numerator: int = 4
    denominator: int = 4
    notes: tuple[ScoreNote, ...] = ()
    start_seconds: float | None = None
    end_seconds: float | None = None

    def resolved_meter(
        self,
        default_numerator: int = 4,
        default_denominator: int = 4,
        *,
        ticks_per_quarter: int = TPQ,
    ) -> tuple[int, int]:
        """Return bar meter when consistent with `duration_ticks`, else defaults."""
        if self.denominator > 0 and (
            round(self.numerator * ticks_per_quarter * 4 / self.denominator) == self.duration_ticks
        ):
            return int(self.numerator), int(self.denominator)
        return int(default_numerator), int(default_denominator)


@dataclass(frozen=True, slots=True)
class SwingSpec:
    """Swing notation and playback ratio metadata."""

    mode: Literal['NONE', 'SW16', 'SW8'] = 'NONE'
    playback_ratio: float | None = None
    swing8_feel_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """Visual staff placement and MIDI mapping for a single logical instrument label."""

    label: str
    midi_note: int
    voice: int = 1
    display_step: str = 'C'
    display_octave: int = 5
    notehead: str = 'normal'
    notehead_filled: bool | None = None
    pitched: bool = False
    alter: int = 0
    open_hihat_mark: bool = False
    display_name: str | None = None
    allow_flam: bool = False
    uses_hand: bool = True


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """Stem orientation specification for a logical notation voice."""

    voice_id: int
    stem: Literal['up', 'down', 'none', 'double'] = 'up'


@dataclass(frozen=True, slots=True)
class NotationProfile:
    """Complete engraving and MIDI profile (instruments, voices, clef, channel)."""

    name: str
    instruments: dict[str, InstrumentSpec]
    voices: tuple[VoiceSpec, ...]
    clef_sign: str = 'percussion'
    clef_line: int = 2
    midi_channel: int = 10
    part_name: str = ''

    @property
    def flam_eligible_labels(self) -> frozenset[str]:
        """Instrument labels permitted to carry a written flam."""
        return frozenset(lbl for lbl, spec in self.instruments.items() if spec.allow_flam)

    @property
    def hand_labels(self) -> frozenset[str]:
        """Instrument labels played by hand (used to enforce two-hand constraints)."""
        return frozenset(lbl for lbl, spec in self.instruments.items() if spec.uses_hand)


@dataclass(frozen=True, slots=True)
class ScoreMetadata:
    """Header metadata embedded in exported MusicXML and MXL scores."""

    title: str = 'Untitled'
    artist: str | None = None
    bpm: float = 120.0
    numerator: int = 4
    denominator: int = 4
    software: str = 'ScoreCraft 0.1'


@dataclass(frozen=True, slots=True)
class EngraveConfig:
    """Engraving, MIDI export, and schema-validation behavioral options."""

    show_tempo: bool = True
    show_swing: bool = True
    emit_beams: bool = True
    emit_tuplets: bool = True
    collapse_empty_bars: bool = True
    trim_trailing_empty_bars: bool = True
    max_multirest_bars: int = 32
    bars_per_system: int | Literal['auto'] | None = 'auto'
    system_breaks: tuple[int, ...] | None = None
    midi_tempo_map: bool = True
    strict_xsd: bool = True
    omit_empty_secondary_voice: bool = True
    ghost_velocity_max: int | None = 45
    accent_velocity_min: int | None = 115
    title_font_family: str = 'Edwin'
    cjk_font_family: str = 'Songti SC, SimSun, Noto Serif CJK SC, Noto Serif SC, serif'
    title_font_size: float = 22.0
    title_font_weight: Literal['normal', 'bold'] = 'normal'
    artist_font_size: float = 11.0


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of structural + W3C MusicXML 4.0 XSD schema validation."""

    valid: bool
    validator: str
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert validation report into a JSON-compatible dictionary."""
        return {
            'valid': self.valid,
            'errors': list(self.errors),
            'validator': self.validator,
        }


@dataclass(frozen=True, slots=True)
class RenderReport:
    """Result of optional external MuseScore rendering and round-trip verification."""

    available: bool
    outputs: dict[str, str] = field(default_factory=dict)
    pages: dict[str, tuple[str, ...]] = field(default_factory=dict)
    roundtrip: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert render report into a JSON-compatible dictionary."""
        doc: dict[str, Any] = {
            'available': self.available,
            'outputs': dict(self.outputs),
        }
        if self.pages:
            doc['pages'] = {fmt: list(paths) for fmt, paths in self.pages.items()}
        if self.roundtrip is not None:
            doc['roundtrip'] = self.roundtrip
        if self.warnings or self.available:
            doc['warnings'] = list(self.warnings)
        if self.error is not None or self.available:
            doc['error'] = self.error
        return doc


@dataclass(frozen=True, slots=True)
class ScoreArtifacts:
    """Paths and verification reports produced by `write_score_bundle`."""

    musicxml: Path
    mxl: Path | None
    midi: Path
    validation: ValidationReport
    musescore: RenderReport | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert engraved bundle summary into a JSON-compatible dictionary."""
        doc = asdict(self)
        doc['musicxml'] = str(self.musicxml)
        doc['midi'] = str(self.midi)
        if self.mxl is not None:
            doc['mxl'] = str(self.mxl)
        else:
            doc.pop('mxl', None)
        doc['validation'] = self.validation.to_dict()
        if self.musescore is not None:
            doc['musescore'] = self.musescore.to_dict()
        else:
            doc.pop('musescore', None)
        return doc
