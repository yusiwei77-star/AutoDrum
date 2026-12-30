"""BarDecoder: Cross-platform tempo-tracking DP + drum spectral-flux bar-grid extraction."""
from __future__ import annotations

from ._native_loader import NativeLibrary
from .decoder import (
    align_downbeats_to_drum_flux,
    build_beat_grid_from_bars,
    decode_bar_grid,
    decode_downbeats_dp,
    downbeats_to_bars,
    drum_spectral_flux,
    refine_meter_from_events,
    warmup_bar_decoder,
)
from .types import DEFAULT_MEL_FPS, BarGrid, BeatTrackerEvidence

__all__ = [
    'BarGrid',
    'BeatTrackerEvidence',
    'DEFAULT_MEL_FPS',
    'NativeLibrary',
    'align_downbeats_to_drum_flux',
    'build_beat_grid_from_bars',
    'decode_bar_grid',
    'decode_downbeats_dp',
    'downbeats_to_bars',
    'drum_spectral_flux',
    'refine_meter_from_events',
    'warmup_bar_decoder',
]
