"""Ctypes bindings for the `bardecoder` native C11 shared library."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Literal

import numpy as np

from ._native_loader import NativeLibrary


def _bind_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_dptr = ctypes.POINTER(ctypes.c_double)
    c_fptr = ctypes.POINTER(ctypes.c_float)
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double

    lib.decode_downbeats_dp_c.argtypes = [
        c_dptr,
        c_int,
        c_dptr,
        c_int,
        c_dptr,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dptr,
        c_int,
    ]
    lib.decode_downbeats_dp_c.restype = c_int

    lib.drum_spectral_flux_mt_f64.argtypes = [c_fptr, c_int, c_int, c_dptr, c_int]
    lib.drum_spectral_flux_mt_f64.restype = None

    lib.align_downbeats_from_flux_c.argtypes = [
        c_dptr,
        c_int,
        c_fptr,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dptr,
        c_dptr,
    ]
    lib.align_downbeats_from_flux_c.restype = c_int

    lib.align_downbeats_exact_c.argtypes = [
        c_dptr,
        c_int,
        c_fptr,
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dbl,
        c_int,
        c_dptr,
        c_dptr,
    ]
    lib.align_downbeats_exact_c.restype = c_int

    lib.downbeats_to_bar_bounds_c.argtypes = [
        c_dptr,
        c_int,
        c_dbl,
        c_dbl,
        c_dbl,
        c_dptr,
        c_int,
    ]
    lib.downbeats_to_bar_bounds_c.restype = c_int
    return lib


_NATIVE = NativeLibrary(
    'bar_decoder',
    Path(__file__).with_name('_kernels.c'),
    bind_signatures=_bind_signatures,
    cache_subdir='bar_decoder',
    backend_env=('BARDECODER_BACKEND', 'AUTODRUM_BAR_DECODER_BACKEND'),
    threads_env=('BARDECODER_THREADS', 'AUTODRUM_BAR_DECODER_THREADS'),
    max_default_threads=4,
)


def get_backend_preference() -> str:
    """Return configured backend preference (`auto`, `native`, `numba`, or `python`)."""
    return _NATIVE.backend_preference()


def get_native_lib() -> ctypes.CDLL | None:
    """Return compiled C11 `bar_decoder` library, compiling once on demand."""
    return _NATIVE.load()


def warmup_native() -> bool:
    """Ensure the native library is compiled and loaded; return True if active."""
    return _NATIVE.warmup()


def get_active_backend() -> Literal['native', 'python']:
    """Report whether the native C11 shared library backend is active."""
    return _NATIVE.active_backend()


def native_drum_spectral_flux(mel_2d: np.ndarray) -> np.ndarray | None:
    """Compute Log-Mel spectral flux via native C11 kernel, or None to fall back."""
    lib = _NATIVE.load()
    if lib is None:
        return None
    n_mels, n_frames = mel_2d.shape
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float64)
    arr = np.ascontiguousarray(mel_2d, dtype=np.float32)
    out = np.empty((n_frames,), dtype=np.float64)
    lib.drum_spectral_flux_mt_f64(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_mels),
        int(n_frames),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        _NATIVE.threads(),
    )
    return out


def native_decode_downbeats_dp(
    raw_beats: np.ndarray,
    raw_dbs: np.ndarray,
    db_logits: np.ndarray,
    fps: float,
    total_seconds: float,
    node_bias: float,
    lam_tempo: float,
    jump_cap: float,
    lam_anchor: float,
) -> np.ndarray | None:
    """Run exact 2nd-order downbeat Viterbi DP in native C11, or None to fall back."""
    lib = _NATIVE.load()
    if lib is None or fps <= 0.0:
        return None
    rb = np.ascontiguousarray(raw_beats, dtype=np.float64)
    rd = np.ascontiguousarray(raw_dbs, dtype=np.float64)
    dl = np.ascontiguousarray(db_logits, dtype=np.float64)
    max_out = max(16, int(rb.size + rd.size + 8))
    out = np.empty((max_out,), dtype=np.float64)
    c_dptr = ctypes.POINTER(ctypes.c_double)
    cnt = int(
        lib.decode_downbeats_dp_c(
            rb.ctypes.data_as(c_dptr),
            int(rb.size),
            rd.ctypes.data_as(c_dptr),
            int(rd.size),
            dl.ctypes.data_as(c_dptr),
            int(dl.size),
            float(fps),
            float(total_seconds),
            float(node_bias),
            float(lam_tempo),
            float(jump_cap),
            float(lam_anchor),
            out.ctypes.data_as(c_dptr),
            max_out,
        )
    )
    if cnt < 0:
        return None
    return out[:cnt].copy()


def native_align_downbeats_from_flux(
    dbs: np.ndarray,
    flux_1d: np.ndarray,
    fps: float,
    sigma_ms: float,
    rad_ms: float,
    lead_frames: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align downbeats from precomputed 1D float32 flux in native C11, or None to fall back."""
    lib = _NATIVE.load()
    if lib is None or fps <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(dbs, dtype=np.float64)
    flux_arr = np.ascontiguousarray(flux_1d, dtype=np.float32)
    out = np.empty((max(1, int(dbs_arr.size)),), dtype=np.float64)
    meta = np.empty((3,), dtype=np.float64)
    c_dptr = ctypes.POINTER(ctypes.c_double)
    cnt = int(
        lib.align_downbeats_from_flux_c(
            dbs_arr.ctypes.data_as(c_dptr),
            int(dbs_arr.size),
            flux_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(flux_arr.size),
            float(fps),
            float(sigma_ms),
            float(rad_ms),
            float(lead_frames),
            out.ctypes.data_as(c_dptr),
            meta.ctypes.data_as(c_dptr),
        )
    )
    if cnt < 0:
        return None
    return out[:cnt].copy(), meta


def native_align_downbeats_to_drum_flux(
    dbs: np.ndarray,
    mel_2d: np.ndarray,
    fps: float,
    sigma_ms: float,
    rad_ms: float,
    lead_frames: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align downbeats to drum spectral flux in native C11, or None to fall back."""
    lib = _NATIVE.load()
    if lib is None or fps <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(dbs, dtype=np.float64)
    mel_arr = np.ascontiguousarray(mel_2d, dtype=np.float32)
    n_mels, n_frames = mel_arr.shape
    out = np.empty((max(1, int(dbs_arr.size)),), dtype=np.float64)
    meta = np.empty((3,), dtype=np.float64)
    c_dptr = ctypes.POINTER(ctypes.c_double)
    cnt = int(
        lib.align_downbeats_exact_c(
            dbs_arr.ctypes.data_as(c_dptr),
            int(dbs_arr.size),
            mel_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_mels),
            int(n_frames),
            float(fps),
            float(sigma_ms),
            float(rad_ms),
            float(lead_frames),
            _NATIVE.threads(),
            out.ctypes.data_as(c_dptr),
            meta.ctypes.data_as(c_dptr),
        )
    )
    if cnt < 0:
        return None
    return out[:cnt].copy(), meta


def native_downbeats_to_bar_bounds(
    downbeats: np.ndarray,
    total_seconds: float,
    max_mult: float,
    max_bar_seconds: float,
) -> np.ndarray | None:
    """Compute monotonic bar boundary timestamps in native C11, or None to fall back."""
    lib = _NATIVE.load()
    if lib is None or max_bar_seconds <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(downbeats, dtype=np.float64)
    total_sec = max(0.25, float(total_seconds))
    step = min(max_bar_seconds, 2.0)
    est_fill = int(math.ceil(total_sec / max(step, 0.1))) + 16
    max_out = max(64, int(dbs_arr.size) * 4 + est_fill)
    c_dptr = ctypes.POINTER(ctypes.c_double)
    for _ in range(3):
        out = np.empty((max_out,), dtype=np.float64)
        cnt = int(
            lib.downbeats_to_bar_bounds_c(
                dbs_arr.ctypes.data_as(c_dptr),
                int(dbs_arr.size),
                float(total_seconds),
                float(max_mult),
                float(max_bar_seconds),
                out.ctypes.data_as(c_dptr),
                max_out,
            )
        )
        if cnt == -2:
            max_out *= 4
            continue
        if cnt < 0:
            return None
        return out[:cnt].copy()
    return None
