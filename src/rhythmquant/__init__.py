"""Model-agnostic symbolic rhythm quantizer (`rhythmquant`)."""
from __future__ import annotations

from ._native import get_rhythmquant_backend, warmup_rhythm_quantizer
from .adapters import bars_from_bar_grid, bars_from_dicts, events_from_transcription
from .quantizer import detect_swing, estimate_quarter_debias, quantize_song
from .types import (
    TPQ,
    BarSpan,
    Event,
    QuantizeConfig,
    QuantizedBar,
    QuantizedEvent,
    QuantizeDiagnostics,
    QuantizeResult,
    SwingInfo,
)

__all__ = [
    'TPQ',
    'BarSpan',
    'Event',
    'QuantizeConfig',
    'QuantizeDiagnostics',
    'QuantizeResult',
    'QuantizedBar',
    'QuantizedEvent',
    'SwingInfo',
    'bars_from_bar_grid',
    'bars_from_dicts',
    'detect_swing',
    'estimate_quarter_debias',
    'events_from_transcription',
    'get_rhythmquant_backend',
    'quantize_song',
    'warmup_rhythm_quantizer',
]
