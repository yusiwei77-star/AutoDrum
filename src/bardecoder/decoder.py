"""Fixed-meter tempo-tracking 2nd-order DP + drum-stem spectral flux bar decoder."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from ._native import (
    get_backend_preference,
    get_native_lib,
    native_align_downbeats_from_flux,
    native_align_downbeats_to_drum_flux,
    native_decode_downbeats_dp,
    native_downbeats_to_bar_bounds,
    native_drum_spectral_flux,
    warmup_native,
)
from .types import DEFAULT_MEL_FPS, BarGrid, BeatTrackerEvidence


def _backend_preference() -> str:
    return get_backend_preference()


def _use_numba_backend() -> bool:
    pref = _backend_preference()
    if pref == 'python':
        return False
    if pref == 'numba':
        return True
    if pref == 'native':
        return False
    return get_native_lib() is None


def _get_numba_module() -> Any:
    from . import _numba

    return _numba


def warmup_bar_decoder() -> Literal['native', 'numba', 'python']:
    """Pre-compile/load the fastest bar decoder backend and return its active name."""
    pref = _backend_preference()
    if pref not in ('python', 'numba') and warmup_native():
        return 'native'
    if pref in ('auto', 'numba') and _get_numba_module().warmup_numba():
        return 'numba'
    return 'python'


def _extract_cuda_flux_f32(raw_mel: Any) -> np.ndarray | None:
    """Compute exact 1D float32 flux on CUDA when given a CUDA `torch.Tensor`, else None."""
    if isinstance(raw_mel, np.ndarray):
        return None
    dev = getattr(raw_mel, 'device', None)
    if getattr(dev, 'type', None) != 'cuda':
        return None
    import torch

    if not isinstance(raw_mel, torch.Tensor):
        return None
    mel_t = raw_mel
    if mel_t.ndim == 3 and mel_t.shape[0] == 1:
        mel_t = mel_t[0]
    if mel_t.ndim != 2:
        raise ValueError(
            f'Expected [80, T] or [1, 80, T] Log-Mel spectrogram, got {tuple(raw_mel.shape)}'
        )
    n_frames = int(mel_t.shape[1])
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32)
    if n_frames == 1:
        return np.zeros((1,), dtype=np.float32)
    with torch.inference_mode():
        mel_f = mel_t.to(dtype=torch.float32) if mel_t.dtype != torch.float32 else mel_t
        flux_gpu = torch.empty((n_frames,), device=mel_f.device, dtype=torch.float32)
        flux_gpu[0] = 0.0
        torch.mean(torch.relu(mel_f[:, 1:] - mel_f[:, :-1]), dim=0, out=flux_gpu[1:])
        return flux_gpu.cpu().numpy()


def _normalize_mel_2d(raw_mel: Any) -> np.ndarray:
    if isinstance(raw_mel, np.ndarray):
        mel = np.asarray(raw_mel, dtype=np.float32)
    elif getattr(raw_mel, 'detach', None) is not None and getattr(raw_mel, 'cpu', None) is not None:
        mel = np.asarray(raw_mel.detach().cpu().numpy(), dtype=np.float32)
    else:
        mel = np.asarray(raw_mel, dtype=np.float32)
    if mel.ndim == 3 and mel.shape[0] == 1:
        mel = mel[0]
    if mel.ndim != 2:
        raise ValueError(f'Expected [F, T] or [1, F, T] Log-Mel spectrogram, got {mel.shape}')
    return mel


def _drum_spectral_flux_py(mel: np.ndarray) -> np.ndarray:
    n_mels, n_frames = mel.shape
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float64)
    if n_frames == 1:
        return np.zeros((1,), dtype=np.float64)
    out = np.empty((n_frames,), dtype=np.float64)
    out[0] = 0.0
    blk = 2048
    inv_mels = 1.0 / float(n_mels)
    buf = np.empty((n_mels, min(blk, n_frames - 1)), dtype=np.float32)
    for s in range(1, n_frames, blk):
        e = min(n_frames, s + blk)
        w = e - s
        chunk = buf[:, :w]
        np.subtract(mel[:, s:e], mel[:, s - 1 : e - 1], out=chunk)
        np.maximum(chunk, 0.0, out=chunk)
        out[s:e] = chunk.sum(axis=0, dtype=np.float64) * inv_mels
    return out


def drum_spectral_flux(raw_mel: np.ndarray | Any) -> np.ndarray:
    """Compute half-wave rectified Log-Mel spectral flux `[T]` at `DEFAULT_MEL_FPS`."""
    cuda_flux = _extract_cuda_flux_f32(raw_mel)
    if cuda_flux is not None:
        return cuda_flux.astype(np.float64)
    mel = _normalize_mel_2d(raw_mel)
    n_frames = mel.shape[1]
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float64)
    if n_frames == 1:
        return np.zeros((1,), dtype=np.float64)
    native_out = native_drum_spectral_flux(mel)
    if native_out is not None:
        return native_out
    if _use_numba_backend():
        nb_out = _get_numba_module().numba_drum_spectral_flux(mel)
        if nb_out is not None:
            return nb_out
    return _drum_spectral_flux_py(mel)


def _decode_downbeats_dp_py(
    raw_beats_in: np.ndarray,
    raw_dbs_in: np.ndarray,
    db_logits: np.ndarray,
    fps: float,
    total_seconds: float,
    *,
    node_bias: float,
    lam_tempo: float,
    jump_cap: float,
    lam_anchor: float,
) -> np.ndarray:
    raw_beats = np.sort(raw_beats_in)
    raw_dbs = np.sort(raw_dbs_in)

    valid_dbs = raw_dbs[(raw_dbs >= 0.0) & (raw_dbs < total_seconds - 0.05)]
    if len(valid_dbs) < 2:
        return valid_dbs
    diffs = np.diff(valid_dbs)
    valid_d = diffs[(diffs >= 0.5) & (diffs <= 6.0)]
    if len(valid_d) == 0:
        return valid_dbs
    t_bar = float(np.median(valid_d))
    near = valid_d[(valid_d >= 0.7 * t_bar) & (valid_d <= 1.3 * t_bar)]
    if len(near) >= 3:
        t_bar = float(np.median(near))

    all_pts = np.sort(np.concatenate([raw_beats, raw_dbs]))
    all_pts = all_pts[(all_pts >= 0.0) & (all_pts < total_seconds - 0.05)]
    if len(all_pts) < 2:
        return valid_dbs

    def db_prob(time_sec: float) -> float:
        if len(db_logits) == 0:
            return 0.8 if np.any(np.abs(raw_dbs - time_sec) <= 0.025) else 0.05
        idx = int(round(time_sec * fps))
        lo = max(0, min(len(db_logits) - 1, idx) - 1)
        hi = min(len(db_logits), max(lo + 1, idx + 2))
        logit = float(np.max(db_logits[lo:hi]))
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))

    cands: list[float] = []
    probs: list[float] = []
    for t in all_pts:
        prob = db_prob(float(t))
        if cands and (t - cands[-1]) < 0.08:
            if prob > probs[-1]:
                cands[-1] = float(t)
                probs[-1] = prob
        else:
            cands.append(float(t))
            probs.append(prob)
    cands_arr = np.asarray(cands, dtype=np.float64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    n = len(cands_arr)
    if n < 2:
        return cands_arr

    node_w = probs_arr - node_bias
    min_bar = max(0.55, 0.45 * t_bar)
    max_bar = min(5.0, max(3.5, 2.2 * t_bar))
    min_bridge = 1.75 * t_bar
    max_gap = max(12.0, 5.0 * t_bar)

    in_edges: list[list[int]] = [[] for _ in range(n)]
    e_src: list[int] = []
    e_dst: list[int] = []
    e_dt: list[float] = []
    e_nb: list[int] = []
    e_base_pen: list[float] = []

    for j in range(1, n):
        tj = cands_arr[j]
        pj_strong = probs_arr[j] >= 0.5
        has_single = False
        for i in range(j - 1, -1, -1):
            dt = tj - cands_arr[i]
            if dt < min_bar:
                continue
            if dt > max_gap:
                break
            if dt <= max_bar:
                has_single = True
                edge_idx = len(e_src)
                e_src.append(i)
                e_dst.append(j)
                e_dt.append(dt)
                e_nb.append(1)
                e_base_pen.append(min(0.35, lam_anchor * (math.log(dt / t_bar)) ** 2))
                in_edges[j].append(edge_idx)
            if dt >= min_bridge:
                nb = max(2, int(round(dt / t_bar)))
                if (
                    (not has_single)
                    or (pj_strong and probs_arr[i] >= 0.5)
                    or (nb == 2 and probs_arr[i] >= 0.35 and probs_arr[j] >= 0.35)
                ):
                    avg_dt = dt / nb
                    edge_idx = len(e_src)
                    e_src.append(i)
                    e_dst.append(j)
                    e_dt.append(avg_dt)
                    e_nb.append(nb)
                    e_base_pen.append(
                        0.60 * (nb - 1)
                        + min(0.35, lam_anchor * (math.log(avg_dt / t_bar)) ** 2)
                    )
                    in_edges[j].append(edge_idx)

    m = len(e_src)
    if m == 0:
        return valid_dbs

    dp = np.full(m, -1e18, dtype=np.float64)
    parent_e = np.full(m, -1, dtype=np.int64)
    dt_arr = np.asarray(e_dt, dtype=np.float64)
    nb_arr = np.asarray(e_nb, dtype=np.int64)
    log_dt = np.log(dt_arr)
    log_tbar = math.log(t_bar)
    in_arrs = [np.asarray(es, dtype=np.int64) for es in in_edges]

    for edge_idx in range(m):
        i = e_src[edge_idx]
        j = e_dst[edge_idx]
        ldt = log_dt[edge_idx]
        nb = int(nb_arr[edge_idx])
        pe_arr = in_arrs[i]
        best_pe = -1
        if nb > 1:
            span = nb * float(dt_arr[edge_idx])
            best = -1e18
            if len(pe_arr):
                prev_dts = dt_arr[pe_arr]
                ok = np.abs(span - nb * prev_dts) <= 0.12 * prev_dts
                if np.any(ok):
                    valid_pe = pe_arr[ok]
                    diff = ldt - log_dt[valid_pe]
                    trans_pen = np.minimum(jump_cap, lam_tempo * diff * diff)
                    vals = dp[valid_pe] + node_w[j] - e_base_pen[edge_idx] - trans_pen
                    best_k = int(np.argmax(vals))
                    best = float(vals[best_k])
                    best_pe = int(valid_pe[best_k])
            elif abs(span - nb * t_bar) <= 0.12 * t_bar:
                start_pen = min(jump_cap, lam_tempo * (ldt - log_tbar) ** 2)
                best = node_w[i] + node_w[j] - e_base_pen[edge_idx] - start_pen
        else:
            start_pen = min(jump_cap, lam_tempo * (ldt - log_tbar) ** 2)
            best = node_w[i] + node_w[j] - e_base_pen[edge_idx] - start_pen
            if len(pe_arr):
                diff = ldt - log_dt[pe_arr]
                trans_pen = np.minimum(jump_cap, lam_tempo * diff * diff)
                vals = dp[pe_arr] + node_w[j] - e_base_pen[edge_idx] - trans_pen
                best_k = int(np.argmax(vals))
                if vals[best_k] > best:
                    best = float(vals[best_k])
                    best_pe = int(pe_arr[best_k])
        dp[edge_idx] = best
        parent_e[edge_idx] = best_pe

    best_e = int(np.argmax(dp))
    if best_e < 0 or dp[best_e] <= -1e17:
        return valid_dbs
    seq = [float(cands_arr[e_dst[best_e]])]
    cur = best_e
    while cur >= 0:
        seq.append(float(cands_arr[e_src[cur]]))
        cur = int(parent_e[cur])
    seq.reverse()
    return _repair_phase_excursions_py(seq)


def _med23(vals: np.ndarray, lo: int, hi: int) -> float:
    cnt = hi - lo
    if cnt <= 1:
        return float(vals[lo])
    if cnt == 2:
        return 0.5 * (float(vals[lo]) + float(vals[lo + 1]))
    a = float(vals[lo])
    b = float(vals[lo + 1])
    c = float(vals[lo + 2])
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return b


def _repair_phase_excursions_py(seq: list[float]) -> np.ndarray:
    """Repair short zero-net-phase excursions flanked by matching steady bars."""
    m = len(seq)
    out = np.asarray(seq, dtype=np.float64).copy()
    if m < 7:
        return out
    n_durs = m - 1
    a = 2
    while a + 4 <= n_durs:
        durs = out[1:] - out[:-1]
        t_left = _med23(durs, max(0, a - 3), a)
        if (
            t_left <= 0.0
            or abs(float(durs[a - 1]) - t_left) > 0.04 * t_left
            or abs(float(durs[a - 2]) - t_left) > 0.04 * t_left
        ):
            a += 1
            continue

        repaired = False
        for k in range(2, 7):
            b = a + k
            if b + 2 > n_durs:
                break
            t_right = _med23(durs, b, min(n_durs, b + 3))
            if (
                t_right <= 0.0
                or abs(float(durs[b]) - t_right) > 0.04 * t_right
                or abs(float(durs[b + 1]) - t_right) > 0.04 * t_right
            ):
                continue
            t_ref = 0.5 * (t_left + t_right)
            if abs(t_left - t_right) > 0.03 * t_ref:
                continue
            span = float(out[b] - out[a])
            cum_tol = min(0.035, 0.025 * t_ref)
            if abs(span - k * t_ref) > cum_tol:
                continue
            if (
                abs(float(durs[a]) - t_ref) <= 0.02 * t_ref
                or abs(float(durs[b - 1]) - t_ref) <= 0.02 * t_ref
            ):
                continue

            step = span / k
            t0 = float(out[a])
            max_dev = 0.0
            for idx_m in range(1, k):
                dev = abs(float(out[a + idx_m]) - (t0 + idx_m * step))
                if dev > max_dev:
                    max_dev = dev
            if max_dev < max(0.080, 0.075 * t_ref):
                continue

            for idx_m in range(1, k):
                out[a + idx_m] = t0 + idx_m * step
            a = b
            repaired = True
            break

        if not repaired:
            a += 1
    return out


def _sample_max_logits(
    times: np.ndarray, db_logits: np.ndarray, fps: float, *, rad: int = 1
) -> np.ndarray:
    """Sample local max downbeat logits around each timestamp."""
    n_l = len(db_logits)
    if len(times) == 0 or n_l == 0 or fps <= 0.0:
        return np.zeros((len(times),), dtype=np.float64)
    out = np.empty((len(times),), dtype=np.float64)
    for k, t in enumerate(times):
        idx = int(round(float(t) * fps))
        cidx = max(0, min(n_l - 1, idx))
        lo = max(0, cidx - rad)
        hi = min(n_l, max(lo + 1, idx + rad + 1))
        out[k] = float(np.max(db_logits[lo:hi]))
    return out


def _repair_beat_phase_excursions(
    dbs_in: np.ndarray,
    raw_beats_in: np.ndarray,
    *,
    max_bars: int = 18,
    drum_flux: np.ndarray | None = None,
    flux_fps: float = DEFAULT_MEL_FPS,
    db_logits: np.ndarray | None = None,
    logits_fps: float = 50.0,
    max_prev_dl: float = 10.5,
    max_dl_gap: float = 17.0,
) -> np.ndarray:
    """Repair half-bar phase excursions during continuous active drum grooves."""
    dbs = np.asarray(dbs_in, dtype=np.float64).copy()
    if len(dbs) < 7 or len(raw_beats_in) < 8:
        return dbs

    sorted_beats = np.sort(np.asarray(raw_beats_in, dtype=np.float64))
    beats_list: list[float] = []
    for t in sorted_beats:
        tf = float(t)
        if not beats_list or tf - beats_list[-1] >= 0.08:
            beats_list.append(tf)
    beats = np.asarray(beats_list, dtype=np.float64)
    if len(beats) < 8:
        return dbs

    flux_arr = np.asarray(drum_flux, dtype=np.float64) if drum_flux is not None else None
    has_flux = flux_arr is not None and flux_arr.ndim == 1 and len(flux_arr) >= 16
    logits_arr = np.asarray(db_logits, dtype=np.float64) if db_logits is not None else None
    has_logits = (
        logits_arr is not None
        and logits_arr.ndim == 1
        and len(logits_arr) > 0
        and logits_fps > 0.0
    )

    def _seg_p95(t0: float, t1: float) -> float:
        assert flux_arr is not None
        f0 = max(0, int(round(t0 * flux_fps)))
        f1 = min(len(flux_arr), int(round(t1 * flux_fps)))
        span_f = f1 - f0
        margin = min(4, max(0, span_f // 8))
        lo_f = f0 + margin
        hi_f = f1 - margin
        if hi_f <= lo_f:
            return 0.0
        return float(np.percentile(flux_arr[lo_f:hi_f], 95))

    def _map_downbeats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        durs = np.diff(arr)
        n_bars = len(durs)
        pos_d = durs[(durs >= 0.4) & (durs <= 6.0)]
        med_d = float(np.median(pos_d)) if len(pos_d) else 2.0
        idx_r = np.searchsorted(beats, arr, side='left')
        b_idx = np.full(len(arr), -1, dtype=np.int64)
        for i, t in enumerate(arr):
            best_j = -1
            best_err = 1e9
            for cand in (int(idx_r[i]) - 1, int(idx_r[i])):
                if 0 <= cand < len(beats):
                    err = abs(float(beats[cand]) - float(t))
                    if err < best_err:
                        best_err = err
                        best_j = cand
            loc = float(durs[i] if i < n_bars else durs[i - 1])
            ref_d = loc if 0.4 <= loc <= 6.0 else med_d
            tol = min(0.055, 0.045 * ref_d)
            if best_j >= 0 and best_err <= tol:
                b_idx[i] = best_j
        bc = np.full(n_bars, -1, dtype=np.int64)
        for i in range(n_bars):
            if b_idx[i] >= 0 and b_idx[i + 1] > b_idx[i]:
                bc[i] = b_idx[i + 1] - b_idx[i]
        return durs, b_idx, bc

    def _is_half_bar_anomaly(
        bc_val: int, dur_val: float, ref_dur: float, half: int, bpb: int
    ) -> bool:
        rel = dur_val / ref_dur
        return (
            bc_val in (half, bpb + half)
            and abs(rel - 1.0) >= 0.30
            and abs(rel - 2.0) >= 0.30
        )

    a = 2
    dirty = True
    durs = np.empty(0, dtype=np.float64)
    b_idx = np.empty(0, dtype=np.int64)
    bc = np.empty(0, dtype=np.int64)
    while True:
        if dirty:
            durs, b_idx, bc = _map_downbeats(dbs)
            dirty = False
        n_bars = len(durs)
        if a + 4 > n_bars:
            break

        t_left = _med23(durs, max(0, a - 3), a)
        bpb = int(bc[a - 1])
        half = bpb // 2
        if (
            t_left <= 0.0
            or bpb < 4
            or bpb > 12
            or (bpb % 2) != 0
            or int(bc[a - 2]) != bpb
            or b_idx[a] < 0
            or abs(float(durs[a - 1]) - t_left) > 0.06 * t_left
            or abs(float(durs[a - 2]) - t_left) > 0.06 * t_left
            or not _is_half_bar_anomaly(int(bc[a]), float(durs[a]), t_left, half, bpb)
        ):
            a += 1
            continue

        repaired = False
        for k in range(2, max_bars + 1):
            b = a + k
            if b + 2 > n_bars:
                break
            t_right = _med23(durs, b, min(n_bars, b + 3))
            if (
                t_right <= 0.0
                or int(bc[b]) != bpb
                or int(bc[b + 1]) != bpb
                or b_idx[b] < 0
                or abs(float(durs[b]) - t_right) > 0.06 * t_right
                or abs(float(durs[b + 1]) - t_right) > 0.06 * t_right
            ):
                continue
            t_ref = 0.5 * (t_left + t_right)
            if abs(t_left - t_right) > 0.05 * t_ref:
                continue
            if not _is_half_bar_anomaly(int(bc[b - 1]), float(durs[b - 1]), t_right, half, bpb):
                continue

            total_beats = int(b_idx[b] - b_idx[a])
            if total_beats <= 0 or (total_beats % bpb) != 0:
                continue
            n_new = total_beats // bpb
            if n_new < 1 or abs(n_new - k) > 1:
                continue

            interior_ok = True
            for i_int in range(a + 1, b - 1):
                if int(bc[i_int]) != bpb or abs(float(durs[i_int]) - t_ref) > 0.08 * t_ref:
                    interior_ok = False
                    break
            if not interior_ok:
                continue

            ibis = np.diff(beats[b_idx[a] : b_idx[b] + 1])
            t_beat = t_ref / float(bpb)
            if len(ibis) != total_beats or np.any((ibis < 0.72 * t_beat) | (ibis > 1.32 * t_beat)):
                continue

            if has_flux:
                flank_p95 = float(
                    np.median(
                        [
                            _seg_p95(float(dbs[idx]), float(dbs[idx + 1]))
                            for idx in (a - 2, a - 1, b, b + 1)
                        ]
                    )
                )
                if flank_p95 > 0.5:
                    groove_ok = True
                    for bar_i in (a, b - 1):
                        n_halves = int(bc[bar_i]) // half
                        bi0 = int(b_idx[bar_i])
                        for c in range(n_halves):
                            c_t0 = float(beats[bi0 + c * half])
                            c_t1 = float(beats[bi0 + (c + 1) * half])
                            if _seg_p95(c_t0, c_t1) < 0.65 * flank_p95:
                                groove_ok = False
                                break
                        if not groove_ok:
                            break
                    if not groove_ok:
                        continue

            new_inner = (
                beats[b_idx[a] + np.arange(1, n_new, dtype=np.int64) * bpb]
                if n_new > 1
                else np.zeros((0,), dtype=np.float64)
            )
            if has_logits and n_new > 1:
                assert logits_arr is not None
                prev_inner = dbs[a + 1 : b]
                if len(prev_inner) > 0:
                    prev_m = float(
                        np.mean(_sample_max_logits(prev_inner, logits_arr, logits_fps, rad=1))
                    )
                    new_m = float(
                        np.mean(_sample_max_logits(new_inner, logits_arr, logits_fps, rad=1))
                    )
                    if prev_m > max_prev_dl or (prev_m - new_m) > max_dl_gap:
                        continue

            if n_new > 1:
                dbs = np.concatenate((dbs[: a + 1], new_inner, dbs[b:]))
            else:
                dbs = np.concatenate((dbs[: a + 1], dbs[b:]))
            a = a + n_new
            dirty = True
            repaired = True
            break

        if not repaired:
            a += 1

    return dbs


def _fill_internal_gaps(
    dbs: np.ndarray, max_mult: float = 1.55, max_bar_seconds: float = 5.0
) -> np.ndarray:
    """Interpolate missed internal downbeats across large gaps before flux snapping."""
    n = len(dbs)
    if n < 2:
        return dbs
    diffs = np.diff(dbs)
    pos = diffs[diffs > 0.25]
    if len(pos) == 0:
        return dbs
    global_tbar = float(np.median(pos))

    filled: list[float] = [float(dbs[0])]
    n_diffs = len(diffs)
    for k in range(n_diffs):
        dt = float(diffs[k])
        win = diffs[max(0, k - 4) : min(n_diffs, k + 5)]
        win_pos = win[(win >= 0.35) & (win <= max_bar_seconds)]
        local_ref = float(np.median(win_pos)) if len(win_pos) > 0 else global_tbar
        cap = min(max_bar_seconds, max_mult * local_ref)
        if dt > cap and local_ref > 0.25:
            n_sub = max(2, int(round(dt / local_ref)))
            t0 = float(dbs[k])
            for s in range(1, n_sub):
                filled.append(t0 + (dt * s) / n_sub)
        filled.append(float(dbs[k + 1]))
    return np.asarray(filled, dtype=np.float64)


def _decode_downbeats_dp_core(
    evidence: BeatTrackerEvidence,
    total_seconds: float,
    *,
    node_bias: float = 0.25,
    lam_tempo: float = 40.0,
    jump_cap: float = 1.4,
    lam_anchor: float = 0.75,
) -> np.ndarray:
    raw_beats = np.asarray(evidence.raw_beats, dtype=np.float64)
    raw_dbs = np.asarray(evidence.raw_downbeats, dtype=np.float64)
    db_logits = np.asarray(evidence.downbeat_logits, dtype=np.float64)
    fps = float(evidence.frame_rate_hz)

    decoded = native_decode_downbeats_dp(
        raw_beats,
        raw_dbs,
        db_logits,
        fps,
        float(total_seconds),
        float(node_bias),
        float(lam_tempo),
        float(jump_cap),
        float(lam_anchor),
    )
    if decoded is None and _use_numba_backend():
        decoded = _get_numba_module().numba_decode_downbeats_dp(
            raw_beats,
            raw_dbs,
            db_logits,
            fps,
            float(total_seconds),
            float(node_bias),
            float(lam_tempo),
            float(jump_cap),
            float(lam_anchor),
        )
    if decoded is None:
        decoded = _decode_downbeats_dp_py(
            raw_beats,
            raw_dbs,
            db_logits,
            fps,
            float(total_seconds),
            node_bias=float(node_bias),
            lam_tempo=float(lam_tempo),
            jump_cap=float(jump_cap),
            lam_anchor=float(lam_anchor),
        )
    return decoded


def decode_downbeats_dp(
    evidence: BeatTrackerEvidence,
    total_seconds: float,
    *,
    node_bias: float = 0.25,
    lam_tempo: float = 40.0,
    jump_cap: float = 1.4,
    lam_anchor: float = 0.75,
    drum_flux: np.ndarray | None = None,
    flux_fps: float = DEFAULT_MEL_FPS,
) -> np.ndarray:
    """Decode bar-start downbeats via exact 2nd-order tempo-smoothness Viterbi DP."""
    decoded = _decode_downbeats_dp_core(
        evidence,
        total_seconds,
        node_bias=node_bias,
        lam_tempo=lam_tempo,
        jump_cap=jump_cap,
        lam_anchor=lam_anchor,
    )
    return _repair_beat_phase_excursions(
        decoded,
        np.asarray(evidence.raw_beats, dtype=np.float64),
        drum_flux=drum_flux,
        flux_fps=flux_fps,
        db_logits=np.asarray(evidence.downbeat_logits, dtype=np.float64),
        logits_fps=float(evidence.frame_rate_hz),
    )


def _estimate_quick_global_lag(dbs: np.ndarray, flux_all: np.ndarray, fps: float) -> float:
    n_frames = len(flux_all)
    if len(dbs) == 0 or n_frames < 3 or fps <= 0.0:
        return 0.0
    thr = _flux_threshold_linear(flux_all)
    if float(np.max(flux_all[1:])) < thr:
        return 0.0
    win_l = max(0, int(round(0.060 * fps)))
    win_r = max(0, int(round(0.040 * fps)))
    lags: list[float] = []
    for d in dbs:
        fi = int(round(float(d) * fps))
        lo = max(1, fi - win_l)
        hi = min(n_frames - 1, fi + win_r + 1)
        if hi <= lo:
            continue
        seg = flux_all[lo:hi]
        k = int(np.argmax(seg))
        if float(seg[k]) >= thr:
            t_pk = max(0.0, (lo + k - 0.5) / fps)
            lags.append(t_pk - float(d))
    if len(lags) >= 3:
        return float(np.clip(np.median(lags), -0.055, 0.035))
    return -0.015


def _viterbi_half_bar_parity(
    dp_dbs: np.ndarray,
    dls: np.ndarray,
    mp: float,
    switch_pen: float = 35.0,
) -> tuple[np.ndarray, float, float]:
    """Select downbeat parity mask across half-bar sequences while allowing rare 2/4 flips."""
    n = len(dp_dbs)
    if n < 4:
        return np.ones(n, dtype=bool), 0.0, 0.0
    dp = np.full((n, 2), -1e18, dtype=np.float64)
    bp = np.zeros((n, 2), dtype=np.int64)
    dp[0, 0] = -float(dls[0])
    dp[0, 1] = float(dls[0])
    ref_mp = max(mp, 0.25)
    for k in range(1, n):
        dt = float(dp_dbs[k] - dp_dbs[k - 1])
        n_half = max(1, int(round(dt / ref_mp)))
        exp_toggle = ((n_half % 2) == 1) if abs(dt - n_half * mp) <= 0.30 * n_half * mp else True
        pen0 = switch_pen if exp_toggle else 0.0
        pen1 = 0.0 if exp_toggle else switch_pen
        c0_from0 = dp[k - 1, 0] - dls[k] - pen0
        c0_from1 = dp[k - 1, 1] - dls[k] - pen1
        if c0_from1 >= c0_from0:
            dp[k, 0], bp[k, 0] = c0_from1, 1
        else:
            dp[k, 0], bp[k, 0] = c0_from0, 0
        c1_from0 = dp[k - 1, 0] + dls[k] - pen1
        c1_from1 = dp[k - 1, 1] + dls[k] - pen0
        if c1_from0 >= c1_from1:
            dp[k, 1], bp[k, 1] = c1_from0, 0
        else:
            dp[k, 1], bp[k, 1] = c1_from1, 1

    st = np.zeros(n, dtype=np.int64)
    st[-1] = 1 if dp[-1, 1] >= dp[-1, 0] else 0
    for k in range(n - 2, -1, -1):
        st[k] = bp[k + 1, st[k + 1]]

    mask = st == 1
    on = dls[mask]
    off = dls[~mask]
    on_m = float(on.mean()) if len(on) else 0.0
    off_m = float(off.mean()) if len(off) else 0.0
    return mask, on_m, off_m


def _viterbi_merge_half_bars(
    dp_dbs: np.ndarray,
    dls: np.ndarray,
    mp: float,
    switch_pen: float = 35.0,
) -> tuple[np.ndarray, float, float]:
    """Select downbeat parity across half-bar sequences while allowing rare 2/4 flips."""
    if len(dp_dbs) < 4:
        return dp_dbs, 0.0, 0.0
    mask, on_m, off_m = _viterbi_half_bar_parity(dp_dbs, dls, mp, switch_pen=switch_pen)
    return dp_dbs[mask], on_m, off_m


def _split_double_bars(dp_dbs: np.ndarray, raw_beats: np.ndarray, mp: float) -> np.ndarray:
    """Split merged 2x double bars at nearest beat-aligned midpoints."""
    if len(dp_dbs) < 2:
        return dp_dbs
    rb = np.sort(np.asarray(raw_beats, dtype=np.float64))
    out: list[float] = [float(dp_dbs[0])]
    for i in range(len(dp_dbs) - 1):
        s = float(dp_dbs[i])
        e = float(dp_dbs[i + 1])
        d = e - s
        if 0.5 * mp <= d <= 1.5 * mp:
            mid = 0.5 * (s + e)
            if len(rb) > 0:
                j = int(np.searchsorted(rb, mid, side='left'))
                best_t = mid
                best_err = 0.12 * d
                for cand in (j - 1, j):
                    if 0 <= cand < len(rb):
                        err = abs(float(rb[cand]) - mid)
                        if err <= best_err:
                            best_err = err
                            best_t = float(rb[cand])
                mid = best_t
            if mid - out[-1] >= 0.25 and e - mid >= 0.25:
                out.append(mid)
        out.append(e)
    return np.asarray(out, dtype=np.float64)


# Non-neural L2-logistic octave disambiguation weights fitted on native 172.27 Hz
# 128-Mel GSM-1813 train-1613 (M1_c1orig, 5-fold CV, C=0.20, rad=max(2, round(0.035 * flux_fps))).
_OCTAVE_MERGE_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ('log_mp', 0.4429372197276431, 0.17973860987208387, 0.158057268116956),
    ('is_bpb2', 0.09223300970873786, 0.2893545949674988, -0.03640837102252004),
    ('is_bpb3', 0.006472491909385114, 0.08019101419653009, -0.004386357197866398),
    ('is_bpb4', 0.901294498381877, 0.2982661991718759, 0.03649986459477884),
    ('bpb2_x_logmp', 0.043346302318010836, 0.1465856886061443, 0.3706501588936028),
    ('r64', 0.37049488376115164, 0.1150252909873941, 0.0516247834205455),
    ('rh_log', 0.012447424867315423, 0.38766274932919215, 1.0928456708530472),
    ('snare_24_13', 0.011648787201269958, 0.3406720217617877, -1.2440555970180227),
    ('snare_04', 0.05886102564867824, 0.19879863970674574, 0.10647039696106472),
    ('alt_margin', 3.842623981095949, 2.9271226153543233, 0.47564573871282806),
    ('dls_std', 3.6946456906418583, 1.4699972824943823, -0.15872444120511345),
    ('crash_eo', 0.0376813573142866, 0.17513178714167882, -0.2960390157321237),
    ('kick_eo', 0.10288091799610843, 0.2245025443685287, 0.18111861200800056),
    ('mid_snare_eo', -0.03207432010438917, 0.11113145909572973, -0.06484219025649282),
    ('mid_db_diff', 15.041230955010997, 2.694895049203774, 0.07245939423422475),
)
_OCTAVE_MERGE_BIAS = -2.8783421126601056
_OCTAVE_MERGE_TAU = 0.50

_OCTAVE_SPLIT_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ('log_mp', 0.9070594359087526, 0.1582690788969581, -0.12174204839984774),
    ('rd_log', -0.522715094489687, 0.2690742706846497, 1.2808083168303417),
    ('lk_log', 0.15052490644651964, 0.2818984855264342, 0.07386487496251393),
    ('half_self_sim', 0.7650895511754916, 0.21977606637788918, -0.14881706597724811),
    ('mid_db_diff', 17.043407883111453, 3.1963637330430585, -1.2698134851088954),
    ('snare_24_13', 0.1909158893693045, 0.2788383575058523, 0.36471179753792315),
    ('hi_half_log', -0.04982281614131217, 0.21353140733028297, -0.4470766235038398),
)
_OCTAVE_SPLIT_BIAS = -4.388639678466953
_OCTAVE_SPLIT_TAU = 0.45


def _mel_band_slices(n_mels: int) -> tuple[slice, slice, slice]:
    """Scale legacy 80-Mel low/mid/high band slices proportionally to `n_mels`."""
    nm = int(n_mels)
    low_end = max(1, int(round(nm * 10.0 / 80.0)))
    mid_start = max(low_end, int(round(nm * 12.0 / 80.0)))
    mid_end = min(nm, max(mid_start + 1, int(round(nm * 42.0 / 80.0))))
    high_start = min(nm - 1, max(mid_end, int(round(nm * 52.0 / 80.0))))
    return slice(0, low_end), slice(mid_start, mid_end), slice(high_start, None)


def _unwrap_mel_2d(raw_mel: Any | None) -> Any | None:
    if raw_mel is None:
        return None
    if getattr(raw_mel, 'ndim', 0) == 3 and int(raw_mel.shape[0]) == 1:
        return raw_mel[0]
    return raw_mel


def _sigmoid_scalar(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z))))


def _score_linear_specs(
    feats: dict[str, float],
    specs: tuple[tuple[str, float, float, float], ...],
    bias: float,
) -> float:
    z = bias
    for name, mu, sd, w in specs:
        z += ((float(feats[name]) - mu) / sd) * w
    return _sigmoid_scalar(z)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return 0.0 if (na < 1e-8 or nb < 1e-8) else float(np.dot(a, b) / (na * nb))


def _sample_flux_max(arr: np.ndarray, times: np.ndarray, rad: int, fps: float) -> np.ndarray:
    nf = len(arr)
    out = np.zeros(len(times), dtype=np.float64)
    if nf == 0 or len(times) == 0:
        return out
    for i, t in enumerate(times):
        ix = int(round(float(t) * fps))
        lo = max(0, ix - rad)
        hi = min(nf, ix + rad + 1)
        if hi > lo:
            out[i] = float(np.max(arr[lo:hi]))
    return out


def _disambiguate_bar_octave(
    dp_dbs: np.ndarray,
    evidence: BeatTrackerEvidence,
    raw_mel: np.ndarray | Any | None,
    *,
    flux_all: np.ndarray | None = None,
    flux_mid: np.ndarray | None = None,
    flux_fps: float = DEFAULT_MEL_FPS,
) -> tuple[np.ndarray, Literal['none', 'merge_half', 'split_double']]:
    """Resolve global 0.5x half-bar and 2.0x double-bar octave errors using drum-phase flux."""
    if raw_mel is None or len(dp_dbs) < 6:
        return dp_dbs, 'none'
    db_logits = np.asarray(evidence.downbeat_logits, dtype=np.float64)
    logits_fps = float(evidence.frame_rate_hz)
    if len(db_logits) == 0 or logits_fps <= 0.0:
        return dp_dbs, 'none'

    mel_ref = _unwrap_mel_2d(raw_mel)
    if (
        mel_ref is None
        or getattr(mel_ref, 'ndim', 0) != 2
        or int(mel_ref.shape[0]) < 60
        or int(mel_ref.shape[1]) < 32
    ):
        return dp_dbs, 'none'

    sl_low, sl_mid, sl_high = _mel_band_slices(int(mel_ref.shape[0]))
    f_all = flux_all if flux_all is not None else drum_spectral_flux(mel_ref)
    f_low = drum_spectral_flux(mel_ref[sl_low])
    f_mid = flux_mid if flux_mid is not None else drum_spectral_flux(mel_ref[sl_mid])
    f_high = drum_spectral_flux(mel_ref[sl_high])
    if len(f_all) < 32 or float(np.max(f_mid)) <= 1e-4:
        return dp_dbs, 'none'

    diffs = np.diff(dp_dbs)
    pos_d = diffs[(diffs >= 0.4) & (diffs <= 6.0)]
    if len(pos_d) < 4:
        return dp_dbs, 'none'
    mp = float(np.median(pos_d))

    rb = np.sort(np.asarray(evidence.raw_beats, dtype=np.float64))
    rb_diffs = np.diff(rb)
    valid_rb = rb_diffs[(rb_diffs >= 0.15) & (rb_diffs <= 2.0)]
    med_ibi = float(np.median(valid_rb)) if len(valid_rb) >= 2 else (mp / 4.0)
    bpb_raw = int(round(mp / max(med_ibi, 1e-3)))

    in_split_window = 1.95 <= mp <= 3.30 and bpb_raw in (4, 5, 6, 7, 8)
    in_merge_window = 0.85 <= mp <= 2.45 and bpb_raw in (2, 3, 4)
    if not (in_split_window or in_merge_window):
        return dp_dbs, 'none'

    rad = max(2, int(round(0.035 * flux_fps)))
    lag = _estimate_quick_global_lag(dp_dbs, f_all, flux_fps)
    shifted = np.maximum(0.0, dp_dbs + lag)

    def _phase_sums(arr: np.ndarray, fracs: Sequence[float]) -> np.ndarray:
        vals = np.zeros(len(fracs), dtype=np.float64)
        n_f = len(arr)
        for s, e in zip(shifted[:-1], shifted[1:], strict=True):
            d = float(e - s)
            if not (0.4 <= d <= 6.0):
                continue
            for j, f in enumerate(fracs):
                idx = int(round((float(s) + d * float(f)) * flux_fps))
                lo = max(0, idx - rad)
                hi = min(n_f, idx + rad + 1)
                if hi > lo:
                    vals[j] += float(np.max(arr[lo:hi]))
        return vals

    def _norm_profile(vals: np.ndarray) -> np.ndarray:
        return vals / max(float(vals.mean()), 1e-9)

    r64 = float(_phase_sums(f_all, (1.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0)).mean()) / max(
        float(_phase_sums(f_all, (0.25, 0.75)).mean()), 1e-9
    )
    if r64 >= 0.80:
        return dp_dbs, 'none'

    p8_low = _norm_profile(_phase_sums(f_low, [j / 8.0 for j in range(8)]))
    p8_mid = _norm_profile(_phase_sums(f_mid, [j / 8.0 for j in range(8)]))
    p8_high = _norm_profile(_phase_sums(f_high, [j / 8.0 for j in range(8)]))
    p16_low = _norm_profile(_phase_sums(f_low, [j / 16.0 for j in range(16)]))
    p16_mid = _norm_profile(_phase_sums(f_mid, [j / 16.0 for j in range(16)]))
    p16_high = _norm_profile(_phase_sums(f_high, [j / 16.0 for j in range(16)]))

    h1 = np.concatenate([p16_low[:8] - 1.0, p16_mid[:8] - 1.0, p16_high[:8] - 1.0])
    h2 = np.concatenate([p16_low[8:] - 1.0, p16_mid[8:] - 1.0, p16_high[8:] - 1.0])
    half_self_sim = _cos_sim(h1, h2)

    eps = 0.05
    rh_log = math.log((float(p8_mid[4]) + eps) / (0.5 * float(p8_mid[2] + p8_mid[6]) + eps))
    rd_log = math.log(
        (float(np.mean(p8_mid[[1, 3, 5, 7]])) + eps) / (0.5 * float(p8_mid[2] + p8_mid[6]) + eps)
    )
    lk_log = math.log(
        (0.5 * float(p8_low[2] + p8_low[6]) + eps) / (0.5 * float(p8_low[0] + p8_low[4]) + eps)
    )
    snare_24_13 = math.log(
        (0.5 * float(p8_mid[2] + p8_mid[6]) + eps) / (0.5 * float(p8_mid[0] + p8_mid[4]) + eps)
    )
    snare_04 = math.log((float(p8_mid[4]) + eps) / (float(p8_mid[0]) + eps))
    hi_half_log = math.log((float(p8_high[4]) + eps) / (float(p8_high[0]) + eps))

    dls = _sample_max_logits(dp_dbs, db_logits, logits_fps, rad=1)
    mids = 0.5 * (dp_dbs[:-1] + dp_dbs[1:])
    mdls = _sample_max_logits(mids, db_logits, logits_fps, rad=2)
    mid_db_diff = float(dls.mean() - mdls.mean())
    dls_std = float(np.std(dls))

    log_mp = math.log(max(mp, 0.2))
    mid_ptp = float(np.ptp(p8_mid))
    if in_split_window and mid_ptp >= 0.15 and float(np.mean(p8_mid[[1, 3, 5, 7]])) >= 0.25:
        split_feats = {
            'log_mp': log_mp,
            'rd_log': rd_log,
            'lk_log': lk_log,
            'half_self_sim': half_self_sim,
            'mid_db_diff': mid_db_diff,
            'snare_24_13': snare_24_13,
            'hi_half_log': hi_half_log,
        }
        split_score = _score_linear_specs(
            split_feats, _OCTAVE_SPLIT_SPECS, _OCTAVE_SPLIT_BIAS
        )
        if split_score >= _OCTAVE_SPLIT_TAU:
            return _split_double_bars(dp_dbs, rb, mp), 'split_double'

    if in_merge_window and mid_ptp >= 0.15 and float(p8_mid[4]) >= 0.25:
        mask, on_m, off_m = _viterbi_half_bar_parity(dp_dbs, dls, mp, switch_pen=35.0)
        alt_margin = on_m - off_m
        if alt_margin >= 0.5 or bpb_raw == 2:
            n = len(dp_dbs)
            e_sh = shifted[mask]
            o_sh = shifted[~mask]
            if len(e_sh) >= 2 and len(o_sh) >= 2:
                crash_eo = math.log(
                    (float(_sample_flux_max(f_high, e_sh, rad, flux_fps).mean()) + eps)
                    / (float(_sample_flux_max(f_high, o_sh, rad, flux_fps).mean()) + eps)
                )
                kick_eo = math.log(
                    (float(_sample_flux_max(f_low, e_sh, rad, flux_fps).mean()) + eps)
                    / (float(_sample_flux_max(f_low, o_sh, rad, flux_fps).mean()) + eps)
                )
                e_mids = np.array(
                    [
                        0.5 * (shifted[i] + shifted[i + 1])
                        for i in range(n - 1)
                        if mask[i] and 0.4 <= (shifted[i + 1] - shifted[i]) <= 6.0
                    ],
                    dtype=np.float64,
                )
                o_mids = np.array(
                    [
                        0.5 * (shifted[i] + shifted[i + 1])
                        for i in range(n - 1)
                        if (not mask[i]) and 0.4 <= (shifted[i + 1] - shifted[i]) <= 6.0
                    ],
                    dtype=np.float64,
                )
                if len(e_mids) >= 2 and len(o_mids) >= 2:
                    mid_snare_eo = math.log(
                        (float(_sample_flux_max(f_mid, e_mids, rad, flux_fps).mean()) + eps)
                        / (float(_sample_flux_max(f_mid, o_mids, rad, flux_fps).mean()) + eps)
                    )
                else:
                    mid_snare_eo = 0.0
            else:
                crash_eo = 0.0
                kick_eo = 0.0
                mid_snare_eo = 0.0

            merge_feats = {
                'log_mp': log_mp,
                'is_bpb2': 1.0 if bpb_raw == 2 else 0.0,
                'is_bpb3': 1.0 if bpb_raw == 3 else 0.0,
                'is_bpb4': 1.0 if bpb_raw == 4 else 0.0,
                'bpb2_x_logmp': (1.0 if bpb_raw == 2 else 0.0) * log_mp,
                'r64': r64,
                'rh_log': rh_log,
                'snare_24_13': snare_24_13,
                'snare_04': snare_04,
                'alt_margin': alt_margin,
                'dls_std': dls_std,
                'crash_eo': crash_eo,
                'kick_eo': kick_eo,
                'mid_snare_eo': mid_snare_eo,
                'mid_db_diff': mid_db_diff,
            }
            merged = dp_dbs[mask]
            if (
                len(merged) >= 2
                and _score_linear_specs(merge_feats, _OCTAVE_MERGE_SPECS, _OCTAVE_MERGE_BIAS)
                >= _OCTAVE_MERGE_TAU
            ):
                return merged, 'merge_half'

    return dp_dbs, 'none'


def _parabolic_peak_time(flux: np.ndarray, pk: int, lead_frames: float, fps: float) -> float:
    y0, y1, y2 = float(flux[pk - 1]), float(flux[pk]), float(flux[pk + 1])
    denom = y0 - 2.0 * y1 + y2
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-9 else 0.0
    return max(0.0, (pk + delta - lead_frames) / fps)


def _format_flux_meta(
    mono: np.ndarray, meta_arr: np.ndarray, total_downbeats: int
) -> tuple[np.ndarray, dict[str, Any]]:
    return mono, {
        'global_lag_ms': round(float(meta_arr[0]), 2),
        'snapped_bars': int(meta_arr[1]),
        'total_downbeats': total_downbeats,
        'flux_threshold': round(float(meta_arr[2]), 3),
    }


def _flux_threshold_linear(flux: np.ndarray) -> float:
    pos = flux[flux > 0.0]
    n_pos = len(pos)
    if n_pos <= 20:
        return 0.5
    idx = 0.75 * (n_pos - 1)
    lo_i = int(math.floor(idx))
    hi_i = int(math.ceil(idx))
    frac = idx - lo_i
    le_mask = pos <= 0.5
    n_le = int(np.count_nonzero(le_mask))
    if hi_i < n_le:
        return 0.5
    gt = pos[~le_mask]
    if lo_i < n_le and hi_i == n_le:
        val = float(np.max(pos[le_mask])) + frac * (float(np.min(gt)) - float(np.max(pos[le_mask])))
        return max(0.5, val)
    lo2 = lo_i - n_le
    hi2 = hi_i - n_le
    part = np.partition(gt, lo2)
    vlo = float(part[lo2])
    vhi = float(np.min(part[lo2 + 1 :])) if hi2 > lo2 else vlo
    return max(0.5, vlo + frac * (vhi - vlo))


def _align_downbeats_from_flux_py(
    dbs: np.ndarray,
    flux: np.ndarray,
    *,
    fps: float,
    sigma_ms: float,
    rad_ms: float,
    lead_frames: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    n_frames = len(flux)
    if len(dbs) == 0 or n_frames < 3:
        return dbs.copy(), {
            'global_lag_ms': 0.0,
            'snapped_bars': 0,
            'total_downbeats': int(len(dbs)),
            'flux_threshold': 0.5,
        }

    thr = _flux_threshold_linear(flux)
    win_l = max(0, int(round(0.060 * fps)))
    win_r = max(0, int(round(0.040 * fps)))
    lags: list[float] = []
    for d in dbs:
        fi = int(round(d * fps))
        lo = max(1, fi - win_l)
        hi = min(n_frames - 1, fi + win_r + 1)
        if hi <= lo:
            continue
        seg = flux[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] >= thr:
            lags.append(_parabolic_peak_time(flux, lo + k, lead_frames, fps) - d)

    max_all = float(np.max(flux[1:]))
    if len(lags) >= 3:
        global_lag = float(np.clip(np.median(lags), -0.055, 0.035))
    elif max_all < thr:
        global_lag = 0.0
    else:
        global_lag = -0.015
    shifted = np.maximum(0.0, dbs + global_lag)

    n_dbs = len(shifted)
    if max_all < thr:
        mono_sil: list[float] = []
        for t in sorted(float(x) for x in shifted):
            if not mono_sil or (t - mono_sil[-1]) >= 0.25:
                mono_sil.append(t)
        return np.asarray(mono_sil, dtype=np.float64), {
            'global_lag_ms': round(global_lag * 1000.0, 2),
            'snapped_bars': 0,
            'total_downbeats': int(len(dbs)),
            'flux_threshold': round(thr, 3),
        }

    rad = max(0, int(round((rad_ms / 1000.0) * fps)))
    sigma_f = max(1e-3, (sigma_ms / 1000.0) * fps)

    local_durs = np.zeros(max(0, n_dbs - 1), dtype=np.float64)
    if n_dbs >= 2:
        raw_diffs = shifted[1:] - shifted[:-1]
        pos_diffs = raw_diffs[raw_diffs > 0.25]
        global_dur = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 2.0
        for idx_i in range(n_dbs - 1):
            ri = float(raw_diffs[idx_i])
            win = raw_diffs[max(0, idx_i - 3) : min(n_dbs - 1, idx_i + 4)]
            win_pos = win[win > 0.25]
            loc = float(np.median(win_pos)) if len(win_pos) > 0 else global_dur
            if ri <= 0.25 or abs(ri - loc) <= 0.08 * loc:
                local_durs[idx_i] = loc
            else:
                local_durs[idx_i] = ri

    cand_times_list: list[list[float]] = []
    cand_unary_list: list[list[float]] = []
    cand_is_peak_list: list[list[bool]] = []
    inv_2sig2 = -0.5 / (sigma_f * sigma_f)

    for i in range(n_dbs):
        d_est = float(shifted[i])
        centers = [d_est]
        has_mid = False
        mid = d_est
        if 0 < i < n_dbs - 1:
            ref_i = 0.5 * (float(local_durs[i - 1]) + float(local_durs[i]))
            span2 = float(shifted[i + 1] - shifted[i - 1])
            if ref_i > 0.25 and abs(span2 - 2.0 * ref_i) <= 0.15 * ref_i:
                mid = max(0.0, 0.5 * (float(shifted[i - 1]) + float(shifted[i + 1])))
                if abs(mid - d_est) > 0.5 / fps:
                    centers.append(mid)
                    has_mid = True

        best_peaks: dict[int, float] = {}
        for center in centers:
            fi = int(round(center * fps))
            lo = max(1, fi - rad)
            hi = min(n_frames - 1, fi + rad + 1)
            if hi <= lo:
                continue
            seg = flux[lo:hi]
            local_thr = max(thr, float(np.median(seg)) * 3.0)
            c_f = center * fps
            for k_idx in range(lo, hi):
                v = float(flux[k_idx])
                if v < local_thr:
                    continue
                if v > float(flux[k_idx - 1]) and v >= float(flux[k_idx + 1]):
                    off = float(k_idx) - c_f
                    gauss = math.exp(inv_2sig2 * off * off)
                    amp = min(1.5, 0.5 + 0.5 * math.log(v / max(local_thr, 1e-6)))
                    u = amp * gauss
                    prev_u = best_peaks.get(k_idx)
                    if prev_u is None or u > prev_u:
                        best_peaks[k_idx] = u

        top_peaks = sorted(
            best_peaks.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )[:5]

        ctimes: list[float] = [d_est]
        cunary: list[float] = [0.0]
        cis_peak: list[bool] = [False]
        for k_idx, u in top_peaks:
            t_pk = float(_parabolic_peak_time(flux, k_idx, lead_frames, fps))
            ctimes.append(max(0.0, t_pk))
            cunary.append(u)
            cis_peak.append(True)
        if has_mid:
            ctimes.append(mid)
            cunary.append(-0.02)
            cis_peak.append(False)
        cand_times_list.append(ctimes)
        cand_unary_list.append(cunary)
        cand_is_peak_list.append(cis_peak)

    aligned = shifted.copy()
    snapped = 0
    if n_dbs > 0:
        dp_vecs: list[np.ndarray] = [
            np.asarray(cand_unary_list[0], dtype=np.float64)
        ]
        bp_vecs: list[np.ndarray] = []
        deadzone = 0.024
        inv_scale = 1.0 / 0.010

        for i in range(1, n_dbs):
            prev_t = np.asarray(cand_times_list[i - 1], dtype=np.float64)
            cur_t = np.asarray(cand_times_list[i], dtype=np.float64)
            cur_u = np.asarray(cand_unary_list[i], dtype=np.float64)
            prev_dp = dp_vecs[-1]
            ref_d = float(local_durs[i - 1])

            n_prev = len(prev_t)
            n_cur = len(cur_t)
            cur_dp = np.full(n_cur, -1e18, dtype=np.float64)
            cur_bp = np.zeros(n_cur, dtype=np.int64)
            for c_idx in range(n_cur):
                ct = float(cur_t[c_idx])
                best_val = -1e18
                best_p = 0
                for p_idx in range(n_prev):
                    err = abs((ct - float(prev_t[p_idx])) - ref_d)
                    if err > deadzone:
                        exc = (err - deadzone) * inv_scale
                        trans = 0.80 * exc * exc
                    else:
                        trans = 0.0
                    val = float(prev_dp[p_idx]) + float(cur_u[c_idx]) - trans
                    if val > best_val:
                        best_val = val
                        best_p = p_idx
                cur_dp[c_idx] = best_val
                cur_bp[c_idx] = best_p
            dp_vecs.append(cur_dp)
            bp_vecs.append(cur_bp)

        best_c = int(np.argmax(dp_vecs[-1]))
        chosen = [0] * n_dbs
        chosen[-1] = best_c
        for i in range(n_dbs - 1, 0, -1):
            best_c = int(bp_vecs[i - 1][best_c])
            chosen[i - 1] = best_c
        for i in range(n_dbs):
            c_idx = chosen[i]
            aligned[i] = cand_times_list[i][c_idx]
            if cand_is_peak_list[i][c_idx]:
                snapped += 1

    mono: list[float] = []
    for t in sorted(float(x) for x in aligned):
        if not mono or (t - mono[-1]) >= 0.25:
            mono.append(t)

    return np.asarray(mono, dtype=np.float64), {
        'global_lag_ms': round(global_lag * 1000.0, 2),
        'snapped_bars': snapped,
        'total_downbeats': int(len(dbs)),
        'flux_threshold': round(thr, 3),
    }


def align_downbeats_to_drum_flux(
    downbeats: np.ndarray,
    raw_mel: np.ndarray | Any,
    *,
    fps: float = DEFAULT_MEL_FPS,
    sigma_ms: float = 28.0,
    rad_ms: float = 45.0,
    lead_frames: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Snap decoded downbeats to drum spectral flux transients via global lag and local snap."""
    dbs = np.asarray(downbeats, dtype=np.float64)
    cuda_flux = _extract_cuda_flux_f32(raw_mel)
    if cuda_flux is not None:
        native_res = native_align_downbeats_from_flux(
            dbs,
            cuda_flux,
            float(fps),
            float(sigma_ms),
            float(rad_ms),
            float(lead_frames),
        )
        if native_res is not None:
            return _format_flux_meta(native_res[0], native_res[1], int(len(dbs)))
        if _use_numba_backend():
            nb_res = _get_numba_module().numba_align_downbeats_from_flux(
                dbs,
                cuda_flux,
                float(fps),
                float(sigma_ms),
                float(rad_ms),
                float(lead_frames),
            )
            if nb_res is not None:
                return _format_flux_meta(nb_res[0], nb_res[1], int(len(dbs)))
        return _align_downbeats_from_flux_py(
            dbs,
            cuda_flux.astype(np.float64),
            fps=float(fps),
            sigma_ms=float(sigma_ms),
            rad_ms=float(rad_ms),
            lead_frames=float(lead_frames),
        )

    mel = _normalize_mel_2d(raw_mel)
    native_res = native_align_downbeats_to_drum_flux(
        dbs,
        mel,
        float(fps),
        float(sigma_ms),
        float(rad_ms),
        float(lead_frames),
    )
    if native_res is not None:
        return _format_flux_meta(native_res[0], native_res[1], int(len(dbs)))

    if _use_numba_backend():
        nb_res = _get_numba_module().numba_align_downbeats_to_drum_flux(
            dbs,
            mel,
            float(fps),
            float(sigma_ms),
            float(rad_ms),
            float(lead_frames),
        )
        if nb_res is not None:
            return _format_flux_meta(nb_res[0], nb_res[1], int(len(dbs)))

    flux = _drum_spectral_flux_py(mel)
    return _align_downbeats_from_flux_py(
        dbs,
        flux,
        fps=float(fps),
        sigma_ms=float(sigma_ms),
        rad_ms=float(rad_ms),
        lead_frames=float(lead_frames),
    )


def _downbeats_to_bar_bounds_py(
    downbeats: np.ndarray,
    total_seconds: float,
    *,
    max_mult: float,
    max_bar_seconds: float,
) -> np.ndarray:
    total_sec = max(0.25, float(total_seconds))
    raw = np.sort(downbeats)
    raw = raw[(raw >= 0.0) & (raw < total_sec - 0.05)]
    dbs_list: list[float] = []
    for t in raw:
        tf = float(t)
        if not dbs_list or tf - dbs_list[-1] >= 0.1:
            dbs_list.append(tf)

    if len(dbs_list) < 2:
        step = min(max_bar_seconds, 2.0)
        n = max(1, int(math.ceil(total_sec / step)))
        return np.linspace(0.0, total_sec, n + 1, dtype=np.float64)

    dbs = np.asarray(dbs_list, dtype=np.float64)
    diffs = np.diff(dbs)
    valid = diffs[(diffs >= 0.4) & (diffs <= max_bar_seconds)]
    med = float(np.median(valid)) if len(valid) else 2.0

    first_raw = (
        diffs[0]
        if (0.4 <= diffs[0] <= max_bar_seconds and diffs[0] <= med * max_mult)
        else med
    )
    first_dur = float(np.clip(first_raw, 0.5, max_bar_seconds))
    head_eps = min(0.12, 0.08 * first_dur)
    out: list[float] = [float(dbs[0])]
    while out[0] > head_eps:
        out.insert(0, out[0] - first_dur)

    n_int = len(diffs)
    for k in range(n_int):
        a = float(dbs[k])
        b = float(dbs[k + 1])
        gap = b - a
        nbrs: list[float] = []
        if k > 0 and 0.4 <= diffs[k - 1] <= max_bar_seconds:
            nbrs.append(float(diffs[k - 1]))
        if k + 1 < n_int and 0.4 <= diffs[k + 1] <= max_bar_seconds:
            nbrs.append(float(diffs[k + 1]))
        local_ref = max(nbrs) if nbrs else med
        local_cap = min(max_bar_seconds, max(2.0, local_ref * max_mult))
        if gap > local_cap:
            ref_step = min(nbrs) if nbrs else med
            n_sub = max(
                2,
                int(round(gap / max(ref_step, 0.5))),
                int(math.ceil(gap / max_bar_seconds)),
            )
            for m_idx in range(1, n_sub):
                out.append(a + gap * m_idx / n_sub)
        if b - out[-1] >= 0.1:
            out.append(b)

    last_raw = (
        diffs[-1]
        if (0.4 <= diffs[-1] <= max_bar_seconds and diffs[-1] <= med * max_mult)
        else med
    )
    last_dur = float(np.clip(last_raw, 0.5, max_bar_seconds))
    tail_eps = min(0.12, 0.08 * last_dur)
    while total_sec - out[-1] > tail_eps:
        out.append(out[-1] + last_dur)
    return np.asarray(out, dtype=np.float64)


def _downbeats_to_bar_arrays(
    downbeats: np.ndarray,
    total_seconds: float,
    *,
    max_mult: float = 1.75,
    max_bar_seconds: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    dbs_arr = np.asarray(downbeats, dtype=np.float64)
    bounds = native_downbeats_to_bar_bounds(
        dbs_arr,
        float(total_seconds),
        float(max_mult),
        float(max_bar_seconds),
    )
    if bounds is None and _use_numba_backend():
        bounds = _get_numba_module().numba_downbeats_to_bar_bounds(
            dbs_arr,
            float(total_seconds),
            float(max_mult),
            float(max_bar_seconds),
        )
    if bounds is None:
        bounds = _downbeats_to_bar_bounds_py(
            dbs_arr,
            float(total_seconds),
            max_mult=float(max_mult),
            max_bar_seconds=float(max_bar_seconds),
        )
    if len(bounds) < 2:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    keep = np.diff(bounds) >= 0.1
    return bounds[:-1][keep], bounds[1:][keep]


def downbeats_to_bars(
    downbeats: np.ndarray,
    total_seconds: float,
    *,
    max_mult: float = 1.75,
    max_bar_seconds: float = 5.0,
) -> list[dict[str, float]]:
    """Convert downbeats to contiguous bars bounded in `[0.1, max_bar_seconds]`."""
    starts, ends = _downbeats_to_bar_arrays(
        downbeats,
        total_seconds,
        max_mult=max_mult,
        max_bar_seconds=max_bar_seconds,
    )
    return [
        {'start_seconds': float(s), 'end_seconds': float(e)}
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
    ]


def _bar_phase_flux_profile(
    starts: np.ndarray,
    ends: np.ndarray,
    flux: np.ndarray,
    *,
    fps: float = DEFAULT_MEL_FPS,
    n_bins: int = 840,
) -> np.ndarray | None:
    """Fold active-bar spectral flux onto a circular `[0, 1)` bar-phase grid."""
    n_f = len(flux)
    if n_f < 16 or len(starts) == 0:
        return None
    bar_durs = ends - starts
    f0s = np.clip(np.rint(starts * fps).astype(np.int64), 0, n_f)
    f1s = np.clip(np.rint(ends * fps).astype(np.int64), 0, n_f)
    bar_means = np.array(
        [
            float(flux[a:b].mean()) if b - a >= 8 else 0.0
            for a, b in zip(f0s, f1s, strict=True)
        ],
        dtype=np.float64,
    )
    pos_means = bar_means[bar_means > 1e-6]
    if len(pos_means) == 0:
        return None
    active_thr = max(1e-4, float(np.percentile(pos_means, 25)) * 0.5)

    prof = np.zeros(n_bins, dtype=np.float64)
    cnt = np.zeros(n_bins, dtype=np.float64)
    used = 0
    for s, dur, f0, f1, bm in zip(starts, bar_durs, f0s, f1s, bar_means, strict=True):
        if dur < 0.4 or dur > 6.0 or f1 - f0 < 8 or bm <= active_thr:
            continue
        seg = flux[f0:f1].astype(np.float64, copy=False)
        seg = np.maximum(0.0, seg - float(np.median(seg)))
        seg_mean = float(seg.mean())
        if seg_mean <= 1e-6:
            continue
        norm_seg = seg / seg_mean
        t_rel = (np.arange(f0, f1, dtype=np.float64) / fps - float(s)) / float(dur)
        bins = np.floor(t_rel * n_bins).astype(np.int64) % n_bins
        np.add.at(prof, bins, norm_seg)
        np.add.at(cnt, bins, 1.0)
        used += 1
    if used == 0:
        return None
    return np.divide(prof, cnt, out=np.zeros_like(prof), where=cnt > 0)


def _flux_grid_score(
    prof: np.ndarray, k: int, *, half_win_frac: float = 0.03
) -> float:
    """Measure normalized flux concentration near non-downbeat `k`-subdivision phases."""
    if k <= 1:
        return 0.0
    n = len(prof)
    mean_p = float(prof.mean())
    if mean_p <= 1e-9:
        return 0.0
    hw = max(1, int(round(half_win_frac * n)))
    vals = []
    for j in range(1, k):
        center = int(round(j * n / k)) % n
        idxs = np.arange(center - hw, center + hw + 1) % n
        vals.append(float(prof[idxs].max()) / mean_p)
    return float(np.mean(vals))


def _infer_meter(
    starts: np.ndarray,
    ends: np.ndarray,
    raw_beats: np.ndarray,
    *,
    drum_logmel: np.ndarray | Any | None = None,
    flux_all: np.ndarray | None = None,
    flux_mid: np.ndarray | None = None,
    flux_fps: float = DEFAULT_MEL_FPS,
    octave_action: Literal['none', 'merge_half', 'split_double'] = 'none',
) -> tuple[int, Literal[4, 8]]:
    """Infer `(numerator, denominator)` using per-bar beat counts and drum phase flux."""
    bar_durs = ends - starts
    valid_mask = (bar_durs >= 0.4) & (bar_durs <= 6.0)
    valid_bars = bar_durs[valid_mask]
    med_bar = float(np.median(valid_bars)) if len(valid_bars) else float(np.median(bar_durs))

    beat_diffs = np.diff(raw_beats)
    valid_beats = beat_diffs[(beat_diffs >= 0.15) & (beat_diffs <= 2.0)]
    med_beat = float(np.median(valid_beats)) if len(valid_beats) else (med_bar / 4.0)
    fallback_bpb = max(2, min(12, int(round(med_bar / max(med_beat, 1e-6)))))

    per_bar: list[int] = []
    if len(raw_beats) > 0:
        v_starts = starts[valid_mask] if np.any(valid_mask) else starts
        v_ends = ends[valid_mask] if np.any(valid_mask) else ends
        v_durs = v_ends - v_starts
        tols = np.minimum(0.05, 0.04 * v_durs)
        los = np.searchsorted(raw_beats, v_starts - tols, side='left')
        his = np.searchsorted(raw_beats, v_ends - tols, side='left')
        per_bar = [int(c) for c in (his - los) if 1 <= int(c) <= 12]

    if not per_bar:
        raw_bpb = fallback_bpb
    else:
        counts = Counter(per_bar)
        total = len(per_bar)
        mode_bpb, mode_cnt = counts.most_common(1)[0]
        mode_frac = mode_cnt / float(total)
        mel_ref = _unwrap_mel_2d(drum_logmel)

        def _get_profile(arr: np.ndarray | None = None) -> np.ndarray | None:
            src = arr
            if src is None:
                if flux_all is not None:
                    src = flux_all
                elif drum_logmel is not None:
                    src = drum_spectral_flux(drum_logmel)
            if src is None:
                return None
            return _bar_phase_flux_profile(starts, ends, src, fps=flux_fps)

        def _get_mid_profile() -> np.ndarray | None:
            src = flux_mid
            if (
                src is None
                and mel_ref is not None
                and getattr(mel_ref, 'ndim', 0) == 2
                and int(mel_ref.shape[0]) >= 42
            ):
                _, sl_mid, _ = _mel_band_slices(int(mel_ref.shape[0]))
                src = drum_spectral_flux(mel_ref[sl_mid])
            if src is None:
                return None
            return _bar_phase_flux_profile(starts, ends, src, fps=flux_fps)

        if mode_frac >= 0.55 and not (mode_bpb == 2 and med_bar >= 0.85):
            raw_bpb = mode_bpb
        elif mode_bpb == 2 and med_bar >= 0.85:
            c4 = counts.get(4, 0)
            c6 = counts.get(6, 0)
            prof = _get_profile()
            if prof is not None:
                vote4 = _flux_grid_score(prof, 4) * (1.0 + 0.5 * (c4 / float(total)))
                vote6 = _flux_grid_score(prof, 6) * (1.0 + 0.5 * (c6 / float(total)))
                prof_m = _get_mid_profile()
                if prof_m is not None:
                    n = len(prof_m)
                    hw = max(1, int(round(0.03 * n)))
                    c25, c50, c75 = (
                        int(round(0.25 * n)),
                        int(round(0.50 * n)),
                        int(round(0.75 * n)),
                    )
                    p25 = float(prof_m[np.arange(c25 - hw, c25 + hw + 1) % n].max())
                    p75 = float(prof_m[np.arange(c75 - hw, c75 + hw + 1) % n].max())
                    s24 = 0.5 * (p25 + p75)
                    s3 = float(prof_m[np.arange(c50 - hw, c50 + hw + 1) % n].max())
                    if s24 >= 1.05 * s3:
                        vote4 *= 1.25
                raw_bpb = 6 if vote6 > vote4 else 4
            elif c6 > c4 and c6 >= max(2, int(0.08 * total)):
                raw_bpb = 6
            elif c4 > c6 and c4 >= max(2, int(0.08 * total)):
                raw_bpb = 4
            else:
                raw_bpb = 2
        else:
            cand_bpbs = [
                c for c, n in counts.most_common() if c >= 2 and n >= max(2, 0.12 * total)
            ]
            if 2 in cand_bpbs and med_bar >= 0.85:
                cand_bpbs = [c for c in cand_bpbs if c != 2]
                for sub in (4, 6):
                    if sub not in cand_bpbs:
                        cand_bpbs.append(sub)
            if not cand_bpbs:
                raw_bpb = mode_bpb if mode_bpb >= 2 else fallback_bpb
            elif len(cand_bpbs) == 1:
                raw_bpb = cand_bpbs[0]
            else:
                prof = _get_profile()
                if prof is not None:
                    best_bpb = cand_bpbs[0]
                    best_score = -1.0
                    for cand in cand_bpbs:
                        prior = 1.0 if cand in (3, 4, 6, 12) else 0.75
                        score = (
                            _flux_grid_score(prof, cand)
                            * prior
                            * (1.0 + 0.5 * (counts.get(cand, 0) / float(total)))
                        )
                        if score > best_score:
                            best_score = score
                            best_bpb = cand
                    raw_bpb = best_bpb
                else:
                    raw_bpb = max(
                        cand_bpbs, key=lambda c: (counts.get(c, 0), c in (4, 6, 3))
                    )

    beat_dur = med_bar / float(max(1, raw_bpb))
    denominator: Literal[4, 8] = 8 if (raw_bpb in (6, 12) and beat_dur < 0.42) else 4
    if octave_action == 'merge_half' and raw_bpb == 8 and denominator == 4:
        raw_bpb = 4
    elif octave_action == 'split_double' and raw_bpb == 2 and denominator == 4:
        raw_bpb = 4
    return int(raw_bpb), denominator


def _build_beat_grid_from_arrays(
    starts: np.ndarray,
    ends: np.ndarray,
    evidence: BeatTrackerEvidence,
    *,
    drum_logmel: np.ndarray | Any | None = None,
    flux_all: np.ndarray | None = None,
    flux_mid: np.ndarray | None = None,
    octave_action: Literal['none', 'merge_half', 'split_double'] = 'none',
) -> BarGrid:
    n_bars = len(starts)
    if n_bars == 0:
        raise ValueError('At least one bar is required to build a BarGrid')

    bar_durs = ends - starts
    valid_bars = bar_durs[(bar_durs >= 0.4) & (bar_durs <= 6.0)]
    med_bar = float(np.median(valid_bars)) if len(valid_bars) else float(np.median(bar_durs))

    raw_beats = np.sort(np.asarray(evidence.raw_beats, dtype=np.float64))
    numerator, denominator = _infer_meter(
        starts,
        ends,
        raw_beats,
        drum_logmel=drum_logmel,
        flux_all=flux_all,
        flux_mid=flux_mid,
        octave_action=octave_action,
    )
    q_beats = max(1, numerator * 4 // denominator)
    bpm = float(np.clip(60.0 * q_beats / max(med_bar, 0.25), 30.0, 350.0))

    fracs = np.arange(q_beats, dtype=np.float64) / float(q_beats)
    grid_mat = starts[:, None] + bar_durs[:, None] * fracs[None, :]
    if q_beats > 1 and denominator == 4 and len(raw_beats) > 0:
        los = np.searchsorted(raw_beats, starts + 0.05, side='right')
        his = np.searchsorted(raw_beats, ends - 0.05, side='left')
        inner_patterns: list[tuple[int, np.ndarray]] = [(q_beats - 1, np.arange(q_beats - 1))]
        if octave_action == 'merge_half' and q_beats == 4:
            inner_patterns.append((7, np.array([1, 3, 5], dtype=np.int64)))
        for expected_inner, sel in inner_patterns:
            cand_mask = (his - los) == expected_inner
            if not np.any(cand_mask):
                continue
            cand_idx = np.flatnonzero(cand_mask)
            c_los = los[cand_idx]
            inner = raw_beats[c_los[:, None] + sel[None, :]]
            ok = (inner[:, 0] - starts[cand_idx] >= 0.05) & (
                ends[cand_idx] - inner[:, -1] >= 0.05
            )
            if q_beats > 2:
                ok &= np.all(np.diff(inner, axis=1) >= 0.05, axis=1)
            if np.any(ok):
                grid_mat[cand_idx[ok], 1:] = inner[ok]

    beat_times = np.empty(n_bars * q_beats + 1, dtype=np.float64)
    beat_times[:-1] = grid_mat.ravel()
    beat_times[-1] = ends[-1]

    return BarGrid(
        id=f'dp-flux-{bpm:.1f}-{numerator}-{denominator}',
        bpm=bpm,
        numerator=numerator,
        denominator=denominator,
        beat_times=beat_times.tolist(),
        downbeat_times=starts.tolist(),
        confidence=0.95,
        source='bardecoder:dp_flux',
        raw_beat_times=raw_beats.tolist(),
    )


def build_beat_grid_from_bars(
    bars: Sequence[dict[str, float]],
    evidence: BeatTrackerEvidence,
    *,
    drum_logmel: np.ndarray | Any | None = None,
) -> BarGrid:
    """Build a fixed-meter, bar-aligned `BarGrid` from bar bounds and beat evidence."""
    if not bars:
        raise ValueError('At least one bar is required to build a BarGrid')
    n_bars = len(bars)
    starts = np.fromiter(
        (float(b['start_seconds']) for b in bars), dtype=np.float64, count=n_bars
    )
    ends = np.fromiter(
        (float(b['end_seconds']) for b in bars), dtype=np.float64, count=n_bars
    )
    return _build_beat_grid_from_arrays(starts, ends, evidence, drum_logmel=drum_logmel)


def decode_bar_grid(
    evidence: BeatTrackerEvidence,
    total_seconds: float,
    *,
    drum_logmel: np.ndarray | Any | None = None,
    align_flux: bool = True,
) -> tuple[BarGrid, list[dict[str, float]], dict[str, Any]]:
    """Decode bar boundaries and fixed-meter beat grid in a single pass.

    Every returned bar dict carries the decoded `numerator` / `denominator`, so consumers of
    `bars` alone see the same meter as `grid`.
    """
    flux_for_dp = drum_spectral_flux(drum_logmel) if drum_logmel is not None else None
    mel_ref = _unwrap_mel_2d(drum_logmel)
    flux_mid_for_dp = (
        drum_spectral_flux(mel_ref[_mel_band_slices(int(mel_ref.shape[0]))[1]])
        if (
            mel_ref is not None
            and getattr(mel_ref, 'ndim', 0) == 2
            and int(mel_ref.shape[0]) >= 42
        )
        else None
    )
    dp_raw = _decode_downbeats_dp_core(evidence, total_seconds)
    dp_adj, octave_action = _disambiguate_bar_octave(
        dp_raw,
        evidence,
        drum_logmel,
        flux_all=flux_for_dp,
        flux_mid=flux_mid_for_dp,
    )
    dp_dbs = _repair_beat_phase_excursions(
        dp_adj,
        np.asarray(evidence.raw_beats, dtype=np.float64),
        drum_flux=flux_for_dp,
        db_logits=np.asarray(evidence.downbeat_logits, dtype=np.float64),
        logits_fps=float(evidence.frame_rate_hz),
    )
    flux_meta: dict[str, Any] | None = None
    if align_flux and drum_logmel is not None:
        filled_dbs = _fill_internal_gaps(dp_dbs)
        final_dbs, flux_meta = align_downbeats_to_drum_flux(filled_dbs, drum_logmel)
    else:
        final_dbs = dp_dbs

    starts, ends = _downbeats_to_bar_arrays(final_dbs, total_seconds)
    grid = _build_beat_grid_from_arrays(
        starts,
        ends,
        evidence,
        drum_logmel=drum_logmel,
        flux_all=flux_for_dp,
        flux_mid=flux_mid_for_dp,
        octave_action=octave_action,
    )
    bars = [
        {
            'start_seconds': float(s),
            'end_seconds': float(e),
            'numerator': int(grid.numerator),
            'denominator': int(grid.denominator),
        }
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
    ]
    meta: dict[str, Any] = {
        'decoder': 'tempo_2nd_order_dp_flux' if flux_meta is not None else 'tempo_2nd_order_dp',
        'align_flux': bool(flux_meta is not None),
        'octave_adjustment': octave_action,
        'dp_downbeat_count': int(len(dp_dbs)),
        'bar_count': int(len(bars)),
        'bpm': round(grid.bpm, 2),
        'meter': f'{grid.numerator}/{grid.denominator}',
        'flux_alignment': flux_meta,
    }
    return grid, bars, meta


def refine_meter_from_events(
    bars: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    *,
    grid: BarGrid | None = None,
    min_bar_frac6: float = 0.65,
    min_stable_frac: float = 0.70,
    edge_44_to_6: float = 0.19,
) -> tuple[list[dict[str, float]], BarGrid | None, dict[str, Any]]:
    """Review global meter after event transcription using phase coherence and backbeats.

    Bar boundaries are kept unchanged. Guardrails prevent overturning 4/4 on mixed-meter
    songs (`stable_frac < min_stable_frac`) or triplet fills (`bar_frac6 < min_bar_frac6`).
    """
    out_bars = [
        {
            'start_seconds': float(b['start_seconds']),
            'end_seconds': float(b['end_seconds']),
            'numerator': int(b.get('numerator', 4)),
            'denominator': int(b.get('denominator', 4)),
        }
        for b in bars
    ]
    if len(out_bars) < 4 or len(events) <= 40:
        return out_bars, grid, {'changed': False, 'reason': 'insufficient_data'}

    b_arr = np.asarray(
        [[x['start_seconds'], x['end_seconds']] for x in out_bars], dtype=np.float64
    )
    durs = b_arr[:, 1] - b_arr[:, 0]
    period = float(np.median(durs))
    if period <= 1e-6:
        return out_bars, grid, {'changed': False, 'reason': 'degenerate_period'}

    m0 = (int(out_bars[0]['numerator']), int(out_bars[0]['denominator']))
    ev_times: list[float] = []
    snare_times: list[float] = []
    for ev in events:
        t_raw = ev.get('onset_seconds', ev.get('time_seconds'))
        if t_raw is None:
            continue
        t_f = float(t_raw)
        ev_times.append(t_f)
        lbls = ev.get('labels')
        if lbls is None:
            one = ev.get('label')
            lbls = (one,) if one is not None else ()
        if any(lbl in ('snare', 'side_stick') for lbl in lbls):
            snare_times.append(t_f)

    if len(ev_times) <= 40:
        return out_bars, grid, {'changed': False, 'reason': 'insufficient_events'}

    t_u = np.unique(np.asarray(ev_times, dtype=np.float64))
    j = np.clip(np.searchsorted(b_arr[:, 0], t_u + 0.035) - 1, 0, len(b_arr) - 1)
    stable_bar = np.abs(durs / period - 1.0) < 0.10
    stable_frac = float(np.mean(stable_bar))
    ok = stable_bar[j]
    ph = (t_u[ok] - b_arr[j[ok], 0]) / durs[j[ok]]
    if len(ph) < 40:
        return out_bars, grid, {'changed': False, 'reason': 'insufficient_stable_events'}

    def _coh(k: int, arr: np.ndarray) -> float:
        return float(
            0.60 * np.cos(2.0 * np.pi * k * arr).mean()
            + 0.40 * np.cos(4.0 * np.pi * k * arr).mean()
        )

    scores = {k: _coh(k, ph) for k in (6, 7, 8, 10)}
    cand = max(scores, key=lambda k: scores[k])
    edge = scores[cand] - scores[8]

    b_idx = j[ok]
    _, starts_idx = np.unique(b_idx, return_index=True)
    ends_idx = np.append(starts_idx[1:], len(b_idx))
    bar_win6 = 0
    bar_tot = 0
    for si, ei in zip(starts_idx, ends_idx, strict=True):
        if ei - si < 3:
            continue
        p_b = ph[si:ei]
        bar_tot += 1
        if _coh(6, p_b) > _coh(8, p_b):
            bar_win6 += 1
    bar_frac6 = bar_win6 / max(1, bar_tot)

    m_new = m0
    if cand == 6 and len(snare_times) >= 10:
        st = np.asarray(snare_times, dtype=np.float64)
        s_idx = np.clip(np.searchsorted(b_arr[:, 0], st + 0.035) - 1, 0, len(b_arr) - 1)
        s_ok = stable_bar[s_idx]
        ps = (st[s_ok] - b_arr[s_idx[s_ok], 0]) / durs[s_idx[s_ok]]
        if len(ps) >= 10:
            sn_half = float(np.mean(np.abs(ps - 0.5) < 0.065))
            sn_third = float(max(np.mean(np.abs(ps - x) < 0.065) for x in (1.0 / 3.0, 2.0 / 3.0)))
            if m0 in ((3, 4), (6, 8)):
                if edge > 0.0 and abs(sn_half - sn_third) > 0.12:
                    m_new = (6, 8) if sn_half > sn_third + 0.08 else (3, 4)
            elif m0 == (4, 4):
                if (
                    edge > edge_44_to_6
                    and stable_frac >= min_stable_frac
                    and bar_frac6 >= min_bar_frac6
                ):
                    m_new = (6, 8) if sn_half > sn_third + 0.08 else (3, 4)
            else:
                if edge > 0.15 and bar_frac6 >= 0.55 and stable_frac >= min_stable_frac:
                    m_new = (6, 8) if sn_half > sn_third + 0.08 else (3, 4)
    elif cand in (7, 10) and edge > 0.35 and stable_frac >= min_stable_frac:
        m_new = (7, 8) if cand == 7 else (5, 4)
    elif m0 not in ((4, 4), (3, 4), (6, 8)) and (scores[8] - scores[6]) > 0.25 and cand == 8:
        m_new = (4, 4)

    meta: dict[str, Any] = {
        'changed': m_new != m0,
        'meter_before': f'{m0[0]}/{m0[1]}',
        'meter_after': f'{m_new[0]}/{m_new[1]}',
        'cand_k': int(cand),
        'edge': round(float(edge), 4),
        'stable_frac': round(stable_frac, 4),
        'bar_frac6': round(bar_frac6, 4),
    }
    if m_new == m0:
        return out_bars, grid, meta

    num, den = m_new
    for item in out_bars:
        item['numerator'] = num
        item['denominator'] = den

    new_grid = grid
    if grid is not None:
        q_beats = max(1, num * 4 // den)
        valid_durs = durs[(durs >= 0.4) & (durs <= 6.0)]
        med_bar = float(np.median(valid_durs)) if len(valid_durs) else period
        bpm = float(np.clip(60.0 * q_beats / max(med_bar, 0.25), 30.0, 350.0))
        fracs = np.arange(q_beats, dtype=np.float64) / float(q_beats)
        grid_mat = b_arr[:, 0:1] + durs[:, None] * fracs[None, :]
        beat_times = np.empty(len(out_bars) * q_beats + 1, dtype=np.float64)
        beat_times[:-1] = grid_mat.ravel()
        beat_times[-1] = float(b_arr[-1, 1])
        new_grid = BarGrid(
            id=f'dp-flux-{bpm:.1f}-{num}-{den}',
            bpm=bpm,
            numerator=num,
            denominator=den,
            beat_times=beat_times.tolist(),
            downbeat_times=b_arr[:, 0].tolist(),
            confidence=grid.confidence,
            source=grid.source,
            raw_beat_times=list(grid.raw_beat_times),
        )
    return out_bars, new_grid, meta
