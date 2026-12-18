"""Ctypes bindings for the `rhythmquant` native C11 quantization kernel."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Literal

import numpy as np

from ._native_loader import NativeLibrary

STATE_NAMES: tuple[str, ...] = (
    'S16',
    'T8',
    'S32',
    'T16',
    'SW16',
    'E16',
    'E32',
    'E8T',
    'C16',
    'C32',
    'C8T',
    'SW8',
)


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_ptr = ctypes.c_void_p
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double

    lib.quantize_song_core_c.argtypes = [
        c_int,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_int,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
        c_ptr,
    ]
    lib.quantize_song_core_c.restype = c_int
    return lib


_NATIVE = NativeLibrary(
    'rhythmquant',
    Path(__file__).with_name('_kernels.c'),
    bind_signatures=_bind_signatures,
    cache_subdir='rhythmquant',
    backend_env='RHYTHMQUANT_BACKEND',
)


def get_backend_preference() -> str:
    """Return configured backend preference (`auto`, `native`, `numba`, or `python`)."""
    return _NATIVE.backend_preference()


def get_rhythmquant_backend() -> Literal['native', 'numba', 'python']:
    """Report which acceleration tier (`native`, `numba`, or `python`) is active."""
    pref = _NATIVE.backend_preference()
    if pref == 'python':
        return 'python'
    if pref != 'numba' and _NATIVE.load() is not None:
        return 'native'
    if pref != 'native':
        from ._numba import has_numba_kernels

        if has_numba_kernels():
            return 'numba'
    return 'python'


def warmup_rhythm_quantizer() -> Literal['native', 'numba', 'python']:
    """Pre-compile/load the fastest available quantization backend and return its name."""
    pref = _NATIVE.backend_preference()
    if pref != 'numba' and pref != 'python' and _NATIVE.warmup():
        return 'native'
    if pref not in ('python', 'native'):
        from ._numba import warmup_numba

        if warmup_numba():
            return 'numba'
    return 'python'


def native_quantize_song_core(
    bar_starts: np.ndarray,
    bar_ends: np.ndarray,
    bar_nums: np.ndarray,
    bar_dens: np.ndarray,
    ev_times: np.ndarray,
    ev_label_ids: np.ndarray,
    ev_confs: np.ndarray,
    label_flam_eligible: np.ndarray,
    n_labels: int,
    max_beats: int,
    debias_quarter_offset: bool,
    metrical_hierarchy_prior: bool,
    detect_swing8: bool,
    detect_swing16: bool,
    song_subdivision_prior: bool,
    annotate_flam: bool,
    cluster_tolerance_ticks: float,
    beat_anticipation_ticks: float,
    collision_sep_ms: float,
    collision_penalty: float,
    cross_label_collision_sep_ms: float,
    cross_label_collision_penalty: float,
    ioi_regularization_weight: float,
    flam_window_ms: float,
    flam_min_ms: float,
    eb_weight: float,
    eb_smoothing: float,
    max_debias_ms: float,
    max_debias_ticks: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
] | None:
    """Execute full symbolic quantization pipeline via C11 shared library, or None."""
    lib = _NATIVE.load()
    if lib is None:
        return None

    n_bars = int(len(bar_starts))
    n_events = int(len(ev_times))
    out_beat_states = np.empty(max(1, max_beats), dtype=np.int32)
    cap_ev = max(1, n_events)
    out_pb_bi = np.empty(cap_ev, dtype=np.int32)
    out_pb_tk = np.empty(cap_ev, dtype=np.int32)
    out_pb_ev = np.empty(cap_ev, dtype=np.int32)
    out_pb_fl = np.empty(cap_ev, dtype=np.uint8)
    out_sc_bi = np.empty(cap_ev, dtype=np.int32)
    out_sc_tk = np.empty(cap_ev, dtype=np.int32)
    out_sc_ev = np.empty(cap_ev, dtype=np.int32)
    out_sc_fl = np.empty(cap_ev, dtype=np.uint8)
    out_counts = np.zeros(4, dtype=np.int32)
    out_diag = np.zeros(8, dtype=np.float64)

    bs = np.ascontiguousarray(bar_starts, dtype=np.float64)
    be = np.ascontiguousarray(bar_ends, dtype=np.float64)
    bn = np.ascontiguousarray(bar_nums, dtype=np.int32)
    bd = np.ascontiguousarray(bar_dens, dtype=np.int32)
    et = np.ascontiguousarray(ev_times if n_events else np.zeros(1), dtype=np.float64)
    el = np.ascontiguousarray(ev_label_ids if n_events else np.zeros(1), dtype=np.int32)
    ec = np.ascontiguousarray(ev_confs if n_events else np.zeros(1), dtype=np.float64)
    lfe = np.ascontiguousarray(
        label_flam_eligible if n_labels > 0 else np.zeros(1), dtype=np.uint8
    )

    rc = int(
        lib.quantize_song_core_c(
            n_bars,
            bs.ctypes.data,
            be.ctypes.data,
            bn.ctypes.data,
            bd.ctypes.data,
            n_events,
            et.ctypes.data,
            el.ctypes.data,
            ec.ctypes.data,
            lfe.ctypes.data,
            int(n_labels),
            1 if debias_quarter_offset else 0,
            1 if metrical_hierarchy_prior else 0,
            1 if detect_swing8 else 0,
            1 if detect_swing16 else 0,
            1 if song_subdivision_prior else 0,
            1 if annotate_flam else 0,
            float(cluster_tolerance_ticks),
            float(beat_anticipation_ticks),
            float(collision_sep_ms),
            float(collision_penalty),
            float(cross_label_collision_sep_ms),
            float(cross_label_collision_penalty),
            float(ioi_regularization_weight),
            float(flam_window_ms),
            float(flam_min_ms),
            float(eb_weight),
            float(eb_smoothing),
            float(max_debias_ms),
            float(max_debias_ticks),
            int(max_beats),
            out_beat_states.ctypes.data,
            out_pb_bi.ctypes.data,
            out_pb_tk.ctypes.data,
            out_pb_ev.ctypes.data,
            out_pb_fl.ctypes.data,
            out_sc_bi.ctypes.data,
            out_sc_tk.ctypes.data,
            out_sc_ev.ctypes.data,
            out_sc_fl.ctypes.data,
            out_counts.ctypes.data,
            out_diag.ctypes.data,
        )
    )
    if rc != 0:
        return None
    nb, n_pb, n_sc, flam_cnt = (int(out_counts[i]) for i in range(4))
    return (
        out_beat_states[:nb],
        out_pb_bi[:n_pb],
        out_pb_tk[:n_pb],
        out_pb_ev[:n_pb],
        out_pb_fl[:n_pb],
        out_sc_bi[:n_sc],
        out_sc_tk[:n_sc],
        out_sc_ev[:n_sc],
        out_sc_fl[:n_sc],
        np.array([flam_cnt], dtype=np.int32),
        out_diag,
    )
