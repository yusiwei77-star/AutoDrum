"""Fixed-meter tempo-tracking 2nd-order DP + drum-stem spectral flux bar decoder."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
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


def _fill_internal_gaps(
    dbs: np.ndarray, max_mult: float = 1.55, max_bar_seconds: float = 4.5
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


def decode_downbeats_dp(
    evidence: BeatTrackerEvidence,
    total_seconds: float,
    *,
    node_bias: float = 0.35,
    lam_tempo: float = 28.0,
    jump_cap: float = 1.6,
    lam_anchor: float = 0.5,
) -> np.ndarray:
    """Decode bar-start downbeats via exact 2nd-order tempo-smoothness Viterbi DP."""
    raw_beats = np.asarray(evidence.raw_beats, dtype=np.float64)
    raw_dbs = np.asarray(evidence.raw_downbeats, dtype=np.float64)
    db_logits = np.asarray(evidence.downbeat_logits, dtype=np.float64)
    fps = float(evidence.frame_rate_hz)

    native_out = native_decode_downbeats_dp(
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
    if native_out is not None:
        return native_out

    if _use_numba_backend():
        nb_out = _get_numba_module().numba_decode_downbeats_dp(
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
        if nb_out is not None:
            return nb_out

    return _decode_downbeats_dp_py(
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

    first_dur = float(
        np.clip(diffs[0] if diffs[0] <= max_bar_seconds else med, 0.5, max_bar_seconds * 0.8)
    )
    head_cap = min(max_bar_seconds, max(2.0, first_dur * max_mult))
    out: list[float] = [float(dbs[0])]
    while out[0] > head_cap:
        out.insert(0, max(0.0, out[0] - first_dur))
    if out[0] >= 0.1:
        out.insert(0, 0.0)
    elif out[0] > 0.0 and len(dbs) >= 2 and dbs[1] <= max_bar_seconds:
        out[0] = 0.0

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

    last_dur = float(
        np.clip(diffs[-1] if diffs[-1] <= max_bar_seconds else med, 0.5, max_bar_seconds * 0.8)
    )
    tail_cap = min(max_bar_seconds, max(2.0, last_dur * max_mult))
    while total_sec - out[-1] > tail_cap:
        out.append(out[-1] + last_dur)
    rem = total_sec - out[-1]
    if rem >= 0.1:
        out.append(total_sec)
    elif rem > 0.0 and len(out) >= 2 and total_sec - out[-2] <= max_bar_seconds:
        out[-1] = total_sec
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
    flux_fps: float = DEFAULT_MEL_FPS,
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

        def _get_profile() -> np.ndarray | None:
            if drum_logmel is None:
                return None
            return _bar_phase_flux_profile(
                starts, ends, drum_spectral_flux(drum_logmel), fps=flux_fps
            )

        if mode_frac >= 0.55 and not (mode_bpb == 2 and med_bar >= 1.35):
            raw_bpb = mode_bpb
        elif mode_bpb == 2 and med_bar >= 1.35:
            c4 = counts.get(4, 0)
            c6 = counts.get(6, 0)
            prof = _get_profile()
            if prof is not None:
                vote4 = _flux_grid_score(prof, 4) * (1.0 + 0.5 * (c4 / float(total)))
                vote6 = _flux_grid_score(prof, 6) * (1.0 + 0.5 * (c6 / float(total)))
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
            if 2 in cand_bpbs and med_bar >= 1.35:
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
    return int(raw_bpb), denominator


def _build_beat_grid_from_arrays(
    starts: np.ndarray,
    ends: np.ndarray,
    evidence: BeatTrackerEvidence,
    *,
    drum_logmel: np.ndarray | Any | None = None,
) -> BarGrid:
    n_bars = len(starts)
    if n_bars == 0:
        raise ValueError('At least one bar is required to build a BarGrid')

    bar_durs = ends - starts
    valid_bars = bar_durs[(bar_durs >= 0.4) & (bar_durs <= 6.0)]
    med_bar = float(np.median(valid_bars)) if len(valid_bars) else float(np.median(bar_durs))

    raw_beats = np.sort(np.asarray(evidence.raw_beats, dtype=np.float64))
    numerator, denominator = _infer_meter(
        starts, ends, raw_beats, drum_logmel=drum_logmel
    )
    q_beats = max(1, numerator * 4 // denominator)
    bpm = float(np.clip(60.0 * q_beats / max(med_bar, 0.25), 30.0, 350.0))

    fracs = np.arange(q_beats, dtype=np.float64) / float(q_beats)
    grid_mat = starts[:, None] + bar_durs[:, None] * fracs[None, :]
    if q_beats > 1 and denominator == 4 and len(raw_beats) > 0:
        los = np.searchsorted(raw_beats, starts + 0.05, side='right')
        his = np.searchsorted(raw_beats, ends - 0.05, side='left')
        cand_mask = (his - los) == (q_beats - 1)
        if np.any(cand_mask):
            cand_idx = np.flatnonzero(cand_mask)
            c_los = los[cand_idx]
            inner = raw_beats[c_los[:, None] + np.arange(q_beats - 1)[None, :]]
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
    dp_dbs = decode_downbeats_dp(evidence, total_seconds)
    flux_meta: dict[str, Any] | None = None
    if align_flux and drum_logmel is not None:
        filled_dbs = _fill_internal_gaps(dp_dbs)
        final_dbs, flux_meta = align_downbeats_to_drum_flux(filled_dbs, drum_logmel)
    else:
        final_dbs = dp_dbs

    starts, ends = _downbeats_to_bar_arrays(final_dbs, total_seconds)
    grid = _build_beat_grid_from_arrays(starts, ends, evidence, drum_logmel=drum_logmel)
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
        'dp_downbeat_count': int(len(dp_dbs)),
        'bar_count': int(len(bars)),
        'bpm': round(grid.bpm, 2),
        'meter': f'{grid.numerator}/{grid.denominator}',
        'flux_alignment': flux_meta,
    }
    return grid, bars, meta
