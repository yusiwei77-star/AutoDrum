"""Standalone MusicXML 4.0, MIDI, and score engraving toolkit (`scorecraft`)."""
from __future__ import annotations

from .adapters import bars_from_dicts, bars_from_quantized_bars, from_rhythmquant
from .engraver import engrave_quantize_result, infer_score_metadata, write_score_bundle
from .layout import (
    DEFAULT_LAYOUT_CONFIG,
    BarWidth,
    LayoutConfig,
    compute_auto_system_breaks,
)
from .midi import read_midi_meta, read_midi_notes, seconds_converter, write_midi
from .musescore_install import (
    MUSESCORE_VERSION,
    MuseScoreAssetSpec,
    MuseScoreInstallError,
    default_tool_cache,
    find_cached_musescore,
    resolve_tool_cache,
)
from .musicxml import (
    build_musicxml,
    build_musicxml_bytes,
    write_mxl,
    write_mxl_bytes,
)
from .presets import (
    CANONICAL_9_MAP,
    EXTENDED_PERCUSSION_KIT,
    STANDARD_PERCUSSION_KIT,
    pitched_profile,
)
from .render import (
    compose_score_thumbnail,
    ensure_musescore,
    find_musescore,
    render_with_musescore,
)
from .types import (
    TPQ,
    EngraveConfig,
    InstrumentSpec,
    NotationProfile,
    RenderReport,
    ScoreArtifacts,
    ScoreBar,
    ScoreMetadata,
    ScoreNote,
    SwingSpec,
    ValidationReport,
    VoiceSpec,
)
from .validate import (
    MUSICXML_SCHEMA_SHA256,
    MUSICXML_VALIDATOR,
    get_scorecraft_backend,
    validate_musicxml,
    validate_musicxml_bytes,
    warmup_scorecraft,
)

__all__ = [
    'CANONICAL_9_MAP',
    'DEFAULT_LAYOUT_CONFIG',
    'EXTENDED_PERCUSSION_KIT',
    'MUSESCORE_VERSION',
    'MUSICXML_SCHEMA_SHA256',
    'MUSICXML_VALIDATOR',
    'MuseScoreAssetSpec',
    'MuseScoreInstallError',
    'STANDARD_PERCUSSION_KIT',
    'TPQ',
    'BarWidth',
    'EngraveConfig',
    'InstrumentSpec',
    'LayoutConfig',
    'NotationProfile',
    'RenderReport',
    'ScoreArtifacts',
    'ScoreBar',
    'ScoreMetadata',
    'ScoreNote',
    'SwingSpec',
    'ValidationReport',
    'VoiceSpec',
    'bars_from_dicts',
    'bars_from_quantized_bars',
    'build_musicxml',
    'build_musicxml_bytes',
    'compose_score_thumbnail',
    'compute_auto_system_breaks',
    'default_tool_cache',
    'engrave_quantize_result',
    'ensure_musescore',
    'find_cached_musescore',
    'find_musescore',
    'from_rhythmquant',
    'get_scorecraft_backend',
    'infer_score_metadata',
    'pitched_profile',
    'read_midi_meta',
    'read_midi_notes',
    'render_with_musescore',
    'resolve_tool_cache',
    'seconds_converter',
    'validate_musicxml',
    'validate_musicxml_bytes',
    'warmup_scorecraft',
    'write_midi',
    'write_mxl',
    'write_mxl_bytes',
    'write_score_bundle',
]
