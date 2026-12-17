"""Zero-compiler Numba JIT fallback backend for `bardecoder`."""
from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

_LOCK = threading.Lock()
_INIT_ATTEMPTED = False
_KERNELS: dict[str, Any] | None = None


def _ensure_kernels() -> dict[str, Any] | None:
    """Lazily import `numba` and compile `@njit(cache=True)` kernels on demand."""
    global _INIT_ATTEMPTED, _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    if _INIT_ATTEMPTED:
        return None

    with _LOCK:
        if _KERNELS is not None:
            return _KERNELS
        if _INIT_ATTEMPTED:
            return None
        _INIT_ATTEMPTED = True
        try:
            from numba import njit, prange
        except Exception:
            return None

        @njit(cache=True)
        def _nb_med23(vals: np.ndarray, lo: int, hi: int) -> float:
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

        @njit(cache=True)
        def _nb_repair_phase_excursions(seq: np.ndarray) -> np.ndarray:
            m = seq.size
            out = seq.copy()
            if m < 7:
                return out
            n_durs = m - 1
            durs = np.empty(n_durs, dtype=np.float64)
            for idx in range(n_durs):
                durs[idx] = out[idx + 1] - out[idx]
            a = 2
            while a + 4 <= n_durs:
                l_lo = a - 3
                if l_lo < 0:
                    l_lo = 0
                t_left = _nb_med23(durs, l_lo, a)
                if (
                    t_left <= 0.0
                    or abs(durs[a - 1] - t_left) > 0.04 * t_left
                    or abs(durs[a - 2] - t_left) > 0.04 * t_left
                ):
                    a += 1
                    continue

                repaired = False
                for k in range(2, 7):
                    b = a + k
                    if b + 2 > n_durs:
                        break
                    r_hi = b + 3
                    if r_hi > n_durs:
                        r_hi = n_durs
                    t_right = _nb_med23(durs, b, r_hi)
                    if (
                        t_right <= 0.0
                        or abs(durs[b] - t_right) > 0.04 * t_right
                        or abs(durs[b + 1] - t_right) > 0.04 * t_right
                    ):
                        continue
                    t_ref = 0.5 * (t_left + t_right)
                    if abs(t_left - t_right) > 0.03 * t_ref:
                        continue
                    span = out[b] - out[a]
                    cum_tol = 0.025 * t_ref
                    if cum_tol > 0.035:
                        cum_tol = 0.035
                    if abs(span - float(k) * t_ref) > cum_tol:
                        continue
                    if (
                        abs(durs[a] - t_ref) <= 0.02 * t_ref
                        or abs(durs[b - 1] - t_ref) <= 0.02 * t_ref
                    ):
                        continue

                    step = span / float(k)
                    t0 = out[a]
                    max_dev = 0.0
                    for idx_m in range(1, k):
                        dev = abs(out[a + idx_m] - (t0 + float(idx_m) * step))
                        if dev > max_dev:
                            max_dev = dev
                    dev_thr = 0.075 * t_ref
                    if dev_thr < 0.080:
                        dev_thr = 0.080
                    if max_dev < dev_thr:
                        continue

                    for idx_m in range(1, k):
                        out[a + idx_m] = t0 + float(idx_m) * step
                    for idx in range(a, b):
                        durs[idx] = out[idx + 1] - out[idx]
                    a = b
                    repaired = True
                    break

                if not repaired:
                    a += 1
            return out

        @njit(cache=True)
        def _nb_decode_downbeats_dp(
            raw_beats_in: np.ndarray,
            raw_dbs_in: np.ndarray,
            db_logits: np.ndarray,
            fps: float,
            total_seconds: float,
            node_bias: float,
            lam_tempo: float,
            jump_cap: float,
            lam_anchor: float,
        ) -> np.ndarray:
            raw_beats = np.sort(raw_beats_in)
            raw_dbs = np.sort(raw_dbs_in)
            cutoff = total_seconds - 0.05
            n_b = raw_beats.size
            n_d = raw_dbs.size

            valid_dbs = np.empty(n_d, dtype=np.float64)
            n_vd = 0
            for i in range(n_d):
                v = raw_dbs[i]
                if 0.0 <= v < cutoff:
                    valid_dbs[n_vd] = v
                    n_vd += 1
            if n_vd < 2:
                return valid_dbs[:n_vd]

            valid_d = np.empty(n_vd, dtype=np.float64)
            n_dd = 0
            for i in range(1, n_vd):
                d = valid_dbs[i] - valid_dbs[i - 1]
                if 0.5 <= d <= 6.0:
                    valid_d[n_dd] = d
                    n_dd += 1
            if n_dd == 0:
                return valid_dbs[:n_vd]

            t_bar = float(np.median(valid_d[:n_dd]))
            near = np.empty(n_dd, dtype=np.float64)
            n_near = 0
            for i in range(n_dd):
                d = valid_d[i]
                if 0.7 * t_bar <= d <= 1.3 * t_bar:
                    near[n_near] = d
                    n_near += 1
            if n_near >= 3:
                t_bar = float(np.median(near[:n_near]))

            cands = np.empty(n_b + n_d, dtype=np.float64)
            probs = np.empty(n_b + n_d, dtype=np.float64)
            n = 0
            ib = 0
            id_ = 0
            db_scan = 0
            n_all = 0
            n_logits = db_logits.size
            while ib < n_b or id_ < n_d:
                if id_ >= n_d or (ib < n_b and raw_beats[ib] <= raw_dbs[id_]):
                    t = raw_beats[ib]
                    ib += 1
                else:
                    t = raw_dbs[id_]
                    id_ += 1
                if t < 0.0 or t >= cutoff:
                    continue
                n_all += 1
                if n_logits == 0:
                    while db_scan < n_d and raw_dbs[db_scan] < t - 0.025:
                        db_scan += 1
                    hit = db_scan < n_d and abs(raw_dbs[db_scan] - t) <= 0.025
                    prob = 0.8 if hit else 0.05
                else:
                    idx = int(round(t * fps))
                    cidx = 0 if idx < 0 else (n_logits - 1 if idx >= n_logits else idx)
                    lo = cidx - 1
                    if lo < 0:
                        lo = 0
                    hi = idx + 2
                    if hi < lo + 1:
                        hi = lo + 1
                    if hi > n_logits:
                        hi = n_logits
                    logit = db_logits[lo]
                    for k in range(lo + 1, hi):
                        if db_logits[k] > logit:
                            logit = db_logits[k]
                    if logit < -20.0:
                        logit = -20.0
                    elif logit > 20.0:
                        logit = 20.0
                    prob = 1.0 / (1.0 + math.exp(-logit))
                if n > 0 and (t - cands[n - 1]) < 0.08:
                    if prob > probs[n - 1]:
                        cands[n - 1] = t
                        probs[n - 1] = prob
                else:
                    cands[n] = t
                    probs[n] = prob
                    n += 1

            if n_all < 2:
                return valid_dbs[:n_vd]
            if n < 2:
                return cands[:n]

            node_w = probs[:n] - node_bias
            min_bar = max(0.55, 0.45 * t_bar)
            max_bar = min(5.0, max(3.5, 2.2 * t_bar))
            min_bridge = 1.75 * t_bar
            max_gap = max(12.0, 5.0 * t_bar)
            log_tbar = math.log(t_bar)
            inv_tbar = 1.0 / t_bar

            cap = n * 24 + 64
            e_src = np.empty(cap, dtype=np.int32)
            e_dst = np.empty(cap, dtype=np.int32)
            e_dt = np.empty(cap, dtype=np.float64)
            e_nb = np.empty(cap, dtype=np.int32)
            log_dt = np.empty(cap, dtype=np.float64)
            dp = np.empty(cap, dtype=np.float64)
            parent_e = np.empty(cap, dtype=np.int32)
            in_start = np.zeros(n + 1, dtype=np.int32)
            in_end = np.zeros(n + 1, dtype=np.int32)

            m = 0
            global_best = -1e300
            best_e = -1
            for j in range(1, n):
                tj = cands[j]
                nwj = node_w[j]
                pj_strong = probs[j] >= 0.5
                has_single = False
                in_start[j] = m
                for i in range(j - 1, -1, -1):
                    dt = tj - cands[i]
                    if dt < min_bar:
                        continue
                    if dt > max_gap:
                        break
                    for pass_kind in range(2):
                        if pass_kind == 0:
                            if dt > max_bar:
                                continue
                            has_single = True
                            nb_cur = 1
                            edge_dt = dt
                            extra_pen = 0.0
                        else:
                            if dt < min_bridge:
                                continue
                            nb_cur = int(round(dt * inv_tbar))
                            if nb_cur < 2:
                                nb_cur = 2
                            if not (
                                (not has_single)
                                or (pj_strong and probs[i] >= 0.5)
                                or (nb_cur == 2 and probs[i] >= 0.35 and probs[j] >= 0.35)
                            ):
                                continue
                            edge_dt = dt / float(nb_cur)
                            extra_pen = 0.60 * float(nb_cur - 1)

                        if m >= cap:
                            new_cap = cap * 2
                            ns = np.empty(new_cap, dtype=np.int32)
                            ns[:cap] = e_src
                            e_src = ns
                            nd = np.empty(new_cap, dtype=np.int32)
                            nd[:cap] = e_dst
                            e_dst = nd
                            nedt = np.empty(new_cap, dtype=np.float64)
                            nedt[:cap] = e_dt
                            e_dt = nedt
                            nenb = np.empty(new_cap, dtype=np.int32)
                            nenb[:cap] = e_nb
                            e_nb = nenb
                            nl = np.empty(new_cap, dtype=np.float64)
                            nl[:cap] = log_dt
                            log_dt = nl
                            ndp = np.empty(new_cap, dtype=np.float64)
                            ndp[:cap] = dp
                            dp = ndp
                            np_arr = np.empty(new_cap, dtype=np.int32)
                            np_arr[:cap] = parent_e
                            parent_e = np_arr
                            cap = new_cap

                        ldt = math.log(edge_dt)
                        ld = ldt - log_tbar
                        ld2 = ld * ld
                        ap = lam_anchor * ld2
                        base_pen = extra_pen + (ap if ap < 0.35 else 0.35)
                        sp = lam_tempo * ld2
                        if sp > jump_cap:
                            sp = jump_cap
                        add_j = nwj - base_pen
                        best_pe = -1
                        if nb_cur > 1:
                            span = float(nb_cur) * edge_dt
                            best = -1e18
                            if in_start[i] < in_end[i]:
                                for k in range(in_start[i], in_end[i]):
                                    pdt = e_dt[k]
                                    if abs(span - float(nb_cur) * pdt) > 0.12 * pdt:
                                        continue
                                    diff = ldt - log_dt[k]
                                    tp = lam_tempo * diff * diff
                                    if tp > jump_cap:
                                        tp = jump_cap
                                    val = dp[k] + add_j - tp
                                    if val > best:
                                        best = val
                                        best_pe = k
                            elif abs(span - float(nb_cur) * t_bar) <= 0.12 * t_bar:
                                best = node_w[i] + add_j - sp
                        else:
                            best = node_w[i] + add_j - sp
                            for k in range(in_start[i], in_end[i]):
                                diff = ldt - log_dt[k]
                                tp = lam_tempo * diff * diff
                                if tp > jump_cap:
                                    tp = jump_cap
                                val = dp[k] + add_j - tp
                                if val > best:
                                    best = val
                                    best_pe = k

                        e_src[m] = i
                        e_dst[m] = j
                        e_dt[m] = edge_dt
                        e_nb[m] = nb_cur
                        log_dt[m] = ldt
                        dp[m] = best
                        parent_e[m] = best_pe
                        if best > global_best:
                            global_best = best
                            best_e = m
                        m += 1
                in_end[j] = m

            if m == 0 or best_e < 0 or global_best <= -1e17:
                return valid_dbs[:n_vd]
            rev = np.empty(n + 2, dtype=np.int32)
            rlen = 0
            rev[rlen] = e_dst[best_e]
            rlen += 1
            cur = best_e
            while cur >= 0:
                rev[rlen] = e_src[cur]
                rlen += 1
                cur = parent_e[cur]
            out = np.empty(rlen, dtype=np.float64)
            for k in range(rlen):
                out[k] = cands[rev[rlen - 1 - k]]
            return _nb_repair_phase_excursions(out)

        @njit(cache=True, parallel=True, fastmath=True)
        def _nb_drum_spectral_flux_f32(mel: np.ndarray) -> np.ndarray:
            n_mels, n_frames = mel.shape
            out = np.empty(n_frames, dtype=np.float32)
            if n_frames == 0:
                return out
            out[0] = np.float32(0.0)
            if n_frames == 1:
                return out
            blk = 1024
            n_tiles = (n_frames - 1 + blk - 1) // blk
            inv_mels = np.float32(1.0 / n_mels)
            zero = np.float32(0.0)
            for bi in prange(n_tiles):
                t0 = 1 + bi * blk
                t1 = t0 + blk
                if t1 > n_frames:
                    t1 = n_frames
                ln = t1 - t0
                acc = np.zeros(ln, dtype=np.float32)
                for f in range(n_mels):
                    for k in range(ln):
                        d = mel[f, t0 + k] - mel[f, t0 + k - 1]
                        acc[k] += d if d > zero else zero
                for k in range(ln):
                    out[t0 + k] = acc[k] * inv_mels
            return out

        @njit(cache=True)
        def _nb_align_from_flux_f32(
            dbs: np.ndarray,
            flux: np.ndarray,
            fps: float,
            sigma_ms: float,
            rad_ms: float,
            lead_frames: float,
        ) -> tuple[np.ndarray, float, int, float]:
            n_dbs = dbs.size
            n_frames = flux.size
            if n_dbs == 0 or n_frames < 3:
                return dbs.copy(), 0.0, 0, 0.5

            hist = np.zeros(1024, dtype=np.int32)
            flux_u32 = flux.view(np.uint32)
            n_le = 0
            n_gt = 0
            max_le = 0.0
            min_gt = 1e30
            max_all = 0.0
            for t in range(1, n_frames):
                vf = flux[t]
                v = float(vf)
                if v > max_all:
                    max_all = v
                if v > 0.0:
                    if v <= 0.5:
                        n_le += 1
                        if v > max_le:
                            max_le = v
                    else:
                        n_gt += 1
                        if v < min_gt:
                            min_gt = v
                        b = (np.int64(flux_u32[t]) - np.int64(0x3F000000)) >> 16
                        if b < 0:
                            b = 0
                        elif b > 1023:
                            b = 1023
                        hist[b] += 1

            n_pos = n_le + n_gt
            thr = 0.5
            if n_pos > 20:
                idx = 0.75 * (n_pos - 1)
                lo = int(math.floor(idx))
                hi = int(math.ceil(idx))
                frac = idx - lo
                if hi < n_le:
                    thr = 0.5
                elif lo < n_le and hi == n_le:
                    val = max_le + frac * (min_gt - max_le)
                    thr = val if val > 0.5 else 0.5
                else:
                    tlo = lo - n_le
                    thi = hi - n_le
                    cum = 0
                    b_lo = -1
                    b_hi = -1
                    cum_lo = 0
                    for b in range(1024):
                        c = hist[b]
                        if b_lo < 0 and cum + c > tlo:
                            b_lo = b
                            cum_lo = cum
                        if b_hi < 0 and cum + c > thi:
                            b_hi = b
                            break
                        cum += c
                    if b_lo >= 0 and b_hi >= 0:
                        if b_lo == b_hi:
                            cnt = hist[b_lo]
                            buf = np.empty(cnt, dtype=np.float32)
                            j = 0
                            for t in range(1, n_frames):
                                vf = flux[t]
                                if vf > np.float32(0.5):
                                    bb = (np.int64(flux_u32[t]) - np.int64(0x3F000000)) >> 16
                                    if bb < 0:
                                        bb = 0
                                    elif bb > 1023:
                                        bb = 1023
                                    if bb == b_lo and j < cnt:
                                        buf[j] = vf
                                        j += 1
                            if j > thi - cum_lo:
                                buf[:j].sort()
                                vlo = float(buf[tlo - cum_lo])
                                vhi = float(buf[thi - cum_lo])
                                val = vlo + frac * (vhi - vlo)
                                thr = val if val > 0.5 else 0.5
                        else:
                            vlo = -1.0
                            vhi = 1e30
                            for t in range(1, n_frames):
                                vf = flux[t]
                                if vf > np.float32(0.5):
                                    bb = (np.int64(flux_u32[t]) - np.int64(0x3F000000)) >> 16
                                    if bb < 0:
                                        bb = 0
                                    elif bb > 1023:
                                        bb = 1023
                                    if bb == b_lo and float(vf) > vlo:
                                        vlo = float(vf)
                                    elif bb == b_hi and float(vf) < vhi:
                                        vhi = float(vf)
                            val = vlo + frac * (vhi - vlo)
                            thr = val if val > 0.5 else 0.5

            win_l = max(0, int(round(0.060 * fps)))
            win_r = max(0, int(round(0.040 * fps)))
            lags = np.empty(n_dbs, dtype=np.float64)
            n_lags = 0
            for i in range(n_dbs):
                d = dbs[i]
                fi = int(round(d * fps))
                lo = max(1, fi - win_l)
                hi = min(n_frames - 1, fi + win_r + 1)
                if hi <= lo:
                    continue
                bk = lo
                bv = flux[lo]
                for k in range(lo + 1, hi):
                    if flux[k] > bv:
                        bv = flux[k]
                        bk = k
                if float(bv) >= thr:
                    y0 = float(flux[bk - 1])
                    y1 = float(flux[bk])
                    y2 = float(flux[bk + 1])
                    denom = y0 - 2.0 * y1 + y2
                    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                    if delta < -0.5:
                        delta = -0.5
                    elif delta > 0.5:
                        delta = 0.5
                    pt = (bk + delta - lead_frames) / fps
                    if pt < 0.0:
                        pt = 0.0
                    lags[n_lags] = pt - d
                    n_lags += 1

            if n_lags >= 3:
                gl = float(np.median(lags[:n_lags]))
                if gl < -0.055:
                    gl = -0.055
                elif gl > 0.035:
                    gl = 0.035
            elif max_all < thr:
                gl = 0.0
            else:
                gl = -0.015

            rad = max(0, int(round((rad_ms / 1000.0) * fps)))
            sigma_f = max(1e-3, (sigma_ms / 1000.0) * fps)
            inv_2sig2 = -0.5 / (sigma_f * sigma_f)

            shifted = np.empty(n_dbs, dtype=np.float64)
            for i in range(n_dbs):
                v_sh = dbs[i] + gl
                shifted[i] = v_sh if v_sh > 0.0 else 0.0

            aligned = shifted.copy()
            if max_all < thr:
                aligned.sort()
                mono = np.empty(n_dbs, dtype=np.float64)
                nm = 0
                for i in range(n_dbs):
                    if nm == 0 or (aligned[i] - mono[nm - 1]) >= 0.25:
                        mono[nm] = aligned[i]
                        nm += 1
                return mono[:nm], gl * 1000.0, 0, thr

            n_int = n_dbs - 1 if n_dbs >= 2 else 0
            local_durs = np.empty(max(1, n_int), dtype=np.float64)
            if n_dbs >= 2:
                raw_diffs = np.empty(n_int, dtype=np.float64)
                tmp_durs = np.empty(n_int, dtype=np.float64)
                n_pos_raw = 0
                for i in range(n_int):
                    rd = shifted[i + 1] - shifted[i]
                    raw_diffs[i] = rd
                    if rd > 0.25:
                        tmp_durs[n_pos_raw] = rd
                        n_pos_raw += 1
                global_dur = float(np.median(tmp_durs[:n_pos_raw])) if n_pos_raw > 0 else 2.0
                for idx_i in range(n_int):
                    ri = raw_diffs[idx_i]
                    w_lo = idx_i - 3
                    if w_lo < 0:
                        w_lo = 0
                    w_hi = idx_i + 4
                    if w_hi > n_int:
                        w_hi = n_int
                    cnt_w = 0
                    for j in range(w_lo, w_hi):
                        wj = raw_diffs[j]
                        if wj > 0.25:
                            tmp_durs[cnt_w] = wj
                            cnt_w += 1
                    loc = float(np.median(tmp_durs[:cnt_w])) if cnt_w > 0 else global_dur
                    if ri <= 0.25 or abs(ri - loc) <= 0.08 * loc:
                        local_durs[idx_i] = loc
                    else:
                        local_durs[idx_i] = ri

            seg_buf = np.empty(max(1, min(n_frames, 2 * rad + 4)), dtype=np.float64)
            pk_cap = 4 * rad + 8
            pk_idx = np.empty(pk_cap, dtype=np.int64)
            pk_u = np.empty(pk_cap, dtype=np.float64)

            c_times = np.empty(n_dbs * 7, dtype=np.float64)
            c_unary = np.empty(n_dbs * 7, dtype=np.float64)
            c_is_peak = np.zeros(n_dbs * 7, dtype=np.int32)
            c_cnt = np.zeros(n_dbs, dtype=np.int32)
            centers = np.empty(2, dtype=np.float64)

            for i in range(n_dbs):
                d_est = shifted[i]
                centers[0] = d_est
                n_centers = 1
                has_mid = False
                mid = d_est
                if 0 < i < n_dbs - 1:
                    ref_i = 0.5 * (local_durs[i - 1] + local_durs[i])
                    span2 = shifted[i + 1] - shifted[i - 1]
                    if ref_i > 0.25 and abs(span2 - 2.0 * ref_i) <= 0.15 * ref_i:
                        mid = 0.5 * (shifted[i - 1] + shifted[i + 1])
                        if mid < 0.0:
                            mid = 0.0
                        if abs(mid - d_est) > 0.5 / fps:
                            centers[1] = mid
                            n_centers = 2
                            has_mid = True

                n_pk = 0
                for c_c in range(n_centers):
                    center = centers[c_c]
                    fi = int(round(center * fps))
                    lo = fi - rad
                    if lo < 1:
                        lo = 1
                    hi = fi + rad + 1
                    if hi > n_frames - 1:
                        hi = n_frames - 1
                    if hi <= lo:
                        continue
                    slen = hi - lo
                    for k in range(lo, hi):
                        seg_buf[k - lo] = float(flux[k])
                    lt = float(np.median(seg_buf[:slen])) * 3.0
                    if thr > lt:
                        lt = thr
                    lt_denom = lt if lt > 1e-6 else 1e-6
                    c_f = center * fps
                    for k in range(lo, hi):
                        v = float(flux[k])
                        if v < lt:
                            continue
                        if v > float(flux[k - 1]) and v >= float(flux[k + 1]):
                            off = float(k) - c_f
                            gauss = math.exp(inv_2sig2 * off * off)
                            amp = 0.5 + 0.5 * math.log(v / lt_denom)
                            if amp > 1.5:
                                amp = 1.5
                            u = amp * gauss
                            found = -1
                            for q in range(n_pk):
                                if pk_idx[q] == k:
                                    found = q
                                    break
                            if found >= 0:
                                if u > pk_u[found]:
                                    pk_u[found] = u
                            elif n_pk < pk_cap:
                                pk_idx[n_pk] = k
                                pk_u[n_pk] = u
                                n_pk += 1

                for p in range(1, n_pk):
                    ui = pk_u[p]
                    ki = pk_idx[p]
                    q = p - 1
                    while q >= 0 and (pk_u[q] < ui or (pk_u[q] == ui and pk_idx[q] > ki)):
                        pk_u[q + 1] = pk_u[q]
                        pk_idx[q + 1] = pk_idx[q]
                        q -= 1
                    pk_u[q + 1] = ui
                    pk_idx[q + 1] = ki

                base = i * 7
                cnt = 0
                c_times[base + cnt] = d_est
                c_unary[base + cnt] = 0.0
                c_is_peak[base + cnt] = 0
                cnt += 1

                keep_n = n_pk if n_pk < 5 else 5
                for p in range(keep_n):
                    bk = int(pk_idx[p])
                    y0 = float(flux[bk - 1])
                    y1 = float(flux[bk])
                    y2 = float(flux[bk + 1])
                    denom = y0 - 2.0 * y1 + y2
                    delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                    if delta < -0.5:
                        delta = -0.5
                    elif delta > 0.5:
                        delta = 0.5
                    pt = (float(bk) + delta - lead_frames) / fps
                    if pt < 0.0:
                        pt = 0.0
                    c_times[base + cnt] = pt
                    c_unary[base + cnt] = pk_u[p]
                    c_is_peak[base + cnt] = 1
                    cnt += 1

                if has_mid:
                    c_times[base + cnt] = mid
                    c_unary[base + cnt] = -0.02
                    c_is_peak[base + cnt] = 0
                    cnt += 1

                c_cnt[i] = cnt

            dp_mat = np.empty(n_dbs * 7, dtype=np.float64)
            bp_mat = np.zeros(n_dbs * 7, dtype=np.int32)
            for c_idx in range(c_cnt[0]):
                dp_mat[c_idx] = c_unary[c_idx]

            deadzone = 0.024
            inv_scale = 1.0 / 0.010
            for i in range(1, n_dbs):
                prev_base = (i - 1) * 7
                cur_base = i * 7
                n_prev = c_cnt[i - 1]
                n_cur = c_cnt[i]
                ref_d = local_durs[i - 1]
                for c_idx in range(n_cur):
                    ct = c_times[cur_base + c_idx]
                    cu = c_unary[cur_base + c_idx]
                    best_val = -1e18
                    best_p = 0
                    for p_idx in range(n_prev):
                        err = abs((ct - c_times[prev_base + p_idx]) - ref_d)
                        if err > deadzone:
                            exc = (err - deadzone) * inv_scale
                            trans = 0.80 * exc * exc
                        else:
                            trans = 0.0
                        val = dp_mat[prev_base + p_idx] + cu - trans
                        if val > best_val:
                            best_val = val
                            best_p = p_idx
                    dp_mat[cur_base + c_idx] = best_val
                    bp_mat[cur_base + c_idx] = best_p

            last_base = (n_dbs - 1) * 7
            best_c = 0
            best_last = dp_mat[last_base]
            for c_idx in range(1, c_cnt[n_dbs - 1]):
                v_last = dp_mat[last_base + c_idx]
                if v_last > best_last:
                    best_last = v_last
                    best_c = c_idx

            chosen = np.zeros(n_dbs, dtype=np.int32)
            chosen[n_dbs - 1] = best_c
            cur_c = best_c
            for i in range(n_dbs - 1, 0, -1):
                cur_c = bp_mat[i * 7 + cur_c]
                chosen[i - 1] = cur_c

            snapped = 0
            for i in range(n_dbs):
                idx_chosen = i * 7 + chosen[i]
                aligned[i] = c_times[idx_chosen]
                if c_is_peak[idx_chosen] != 0:
                    snapped += 1

            aligned.sort()
            mono = np.empty(n_dbs, dtype=np.float64)
            nm = 0
            for i in range(n_dbs):
                if nm == 0 or (aligned[i] - mono[nm - 1]) >= 0.25:
                    mono[nm] = aligned[i]
                    nm += 1
            return mono[:nm], gl * 1000.0, snapped, thr

        @njit(cache=True)
        def _nb_downbeats_to_bar_bounds(
            downbeats: np.ndarray,
            total_seconds: float,
            max_mult: float,
            max_bar_seconds: float,
        ) -> np.ndarray:
            total_sec = total_seconds if total_seconds > 0.25 else 0.25
            cutoff = total_sec - 0.05
            raw = np.sort(downbeats)
            n_in = raw.size
            dbs = np.empty(n_in, dtype=np.float64)
            n_dbs = 0
            for i in range(n_in):
                t = raw[i]
                if 0.0 <= t < cutoff:
                    if n_dbs == 0 or (t - dbs[n_dbs - 1]) >= 0.1:
                        dbs[n_dbs] = t
                        n_dbs += 1

            if n_dbs < 2:
                step = max_bar_seconds if max_bar_seconds < 2.0 else 2.0
                n = int(math.ceil(total_sec / step))
                if n < 1:
                    n = 1
                nb = n + 1
                bounds = np.empty(nb, dtype=np.float64)
                for k in range(nb):
                    bounds[k] = total_sec * k / n
                return bounds

            n_int = n_dbs - 1
            diffs = np.empty(n_int, dtype=np.float64)
            valid = np.empty(n_int, dtype=np.float64)
            n_v = 0
            for k in range(n_int):
                d = dbs[k + 1] - dbs[k]
                diffs[k] = d
                if 0.4 <= d <= max_bar_seconds:
                    valid[n_v] = d
                    n_v += 1
            med = float(np.median(valid[:n_v])) if n_v > 0 else 2.0

            first_dur = diffs[0] if diffs[0] <= max_bar_seconds else med
            if first_dur < 0.5:
                first_dur = 0.5
            elif first_dur > max_bar_seconds * 0.8:
                first_dur = max_bar_seconds * 0.8
            head_cap = min(max_bar_seconds, max(2.0, first_dur * max_mult))

            head_cap_alloc = max(256, int(math.ceil(dbs[0] / first_dur)) + 8)
            head_rev = np.empty(head_cap_alloc, dtype=np.float64)
            nh = 0
            head_rev[nh] = dbs[0]
            nh += 1
            while head_rev[nh - 1] > head_cap:
                if nh + 2 >= head_cap_alloc:
                    new_alloc = head_cap_alloc * 2
                    nr = np.empty(new_alloc, dtype=np.float64)
                    nr[:head_cap_alloc] = head_rev
                    head_rev = nr
                    head_cap_alloc = new_alloc
                nxt = head_rev[nh - 1] - first_dur
                head_rev[nh] = nxt if nxt > 0.0 else 0.0
                nh += 1
            if head_rev[nh - 1] >= 0.1:
                head_rev[nh] = 0.0
                nh += 1
            elif head_rev[nh - 1] > 0.0 and n_dbs >= 2 and dbs[1] <= max_bar_seconds:
                head_rev[nh - 1] = 0.0

            out_cap = max(64, nh + n_dbs * 4 + int(math.ceil(total_sec / 0.5)) + 16)
            out = np.empty(out_cap, dtype=np.float64)
            n_out = 0
            for k in range(nh - 1, -1, -1):
                out[n_out] = head_rev[k]
                n_out += 1

            for k in range(n_int):
                a = dbs[k]
                b = dbs[k + 1]
                gap = b - a
                has_prev = k > 0 and 0.4 <= diffs[k - 1] <= max_bar_seconds
                has_next = k + 1 < n_int and 0.4 <= diffs[k + 1] <= max_bar_seconds
                local_ref = med
                ref_step = med
                if has_prev and has_next:
                    local_ref = diffs[k - 1] if diffs[k - 1] > diffs[k + 1] else diffs[k + 1]
                    ref_step = diffs[k - 1] if diffs[k - 1] < diffs[k + 1] else diffs[k + 1]
                elif has_prev:
                    local_ref = ref_step = diffs[k - 1]
                elif has_next:
                    local_ref = ref_step = diffs[k + 1]
                local_cap = min(max_bar_seconds, max(2.0, local_ref * max_mult))
                if gap > local_cap:
                    n1 = int(round(gap / (ref_step if ref_step > 0.5 else 0.5)))
                    n2 = int(math.ceil(gap / max_bar_seconds))
                    n_sub = 2
                    if n1 > n_sub:
                        n_sub = n1
                    if n2 > n_sub:
                        n_sub = n2
                    if n_out + n_sub >= out_cap:
                        new_cap = max(out_cap * 2, n_out + n_sub + 16)
                        no = np.empty(new_cap, dtype=np.float64)
                        no[:n_out] = out[:n_out]
                        out = no
                        out_cap = new_cap
                    for m_idx in range(1, n_sub):
                        out[n_out] = a + gap * m_idx / n_sub
                        n_out += 1
                if b - out[n_out - 1] >= 0.1:
                    if n_out >= out_cap:
                        new_cap = out_cap * 2
                        no = np.empty(new_cap, dtype=np.float64)
                        no[:n_out] = out[:n_out]
                        out = no
                        out_cap = new_cap
                    out[n_out] = b
                    n_out += 1

            last_dur = diffs[n_int - 1] if diffs[n_int - 1] <= max_bar_seconds else med
            if last_dur < 0.5:
                last_dur = 0.5
            elif last_dur > max_bar_seconds * 0.8:
                last_dur = max_bar_seconds * 0.8
            tail_cap = min(max_bar_seconds, max(2.0, last_dur * max_mult))
            while total_sec - out[n_out - 1] > tail_cap:
                if n_out >= out_cap:
                    new_cap = out_cap * 2
                    no = np.empty(new_cap, dtype=np.float64)
                    no[:n_out] = out[:n_out]
                    out = no
                    out_cap = new_cap
                out[n_out] = out[n_out - 1] + last_dur
                n_out += 1

            rem = total_sec - out[n_out - 1]
            if rem >= 0.1:
                if n_out >= out_cap:
                    new_cap = out_cap * 2
                    no = np.empty(new_cap, dtype=np.float64)
                    no[:n_out] = out[:n_out]
                    out = no
                    out_cap = new_cap
                out[n_out] = total_sec
                n_out += 1
            elif rem > 0.0 and n_out >= 2 and total_sec - out[n_out - 2] <= max_bar_seconds:
                out[n_out - 1] = total_sec
            return out[:n_out]

        _KERNELS = {
            'dp': _nb_decode_downbeats_dp,
            'flux': _nb_drum_spectral_flux_f32,
            'align_flux': _nb_align_from_flux_f32,
            'bars': _nb_downbeats_to_bar_bounds,
        }
        return _KERNELS


def warmup_numba() -> bool:
    """Compile/load cached Numba kernels and trigger dummy specialization."""
    kernels = _ensure_kernels()
    if kernels is None:
        return False
    try:
        dummy_beats = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float64)
        dummy_dbs = np.array([0.0, 2.0, 4.0], dtype=np.float64)
        dummy_logits = np.zeros(256, dtype=np.float64)
        dummy_mel = np.zeros((4, 32), dtype=np.float32)
        _ = kernels['dp'](
            dummy_beats, dummy_dbs, dummy_logits, 50.0, 4.5, 0.35, 8.0, 1.6, 0.5
        )
        fl = kernels['flux'](dummy_mel)
        _ = kernels['align_flux'](dummy_dbs, fl, 50.0, 28.0, 45.0, 0.5)
        _ = kernels['bars'](dummy_dbs, 4.5, 1.75, 5.0)
    except Exception:
        return False
    return True


def numba_drum_spectral_flux(mel_2d: np.ndarray) -> np.ndarray | None:
    """Compute Log-Mel spectral flux via Numba, or None if unavailable."""
    kernels = _ensure_kernels()
    if kernels is None:
        return None
    if mel_2d.shape[1] == 0:
        return np.zeros((0,), dtype=np.float64)
    arr = np.ascontiguousarray(mel_2d, dtype=np.float32)
    try:
        return kernels['flux'](arr).astype(np.float64)
    except Exception:
        return None


def numba_decode_downbeats_dp(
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
    """Run exact 2nd-order DP via Numba, or None if unavailable."""
    kernels = _ensure_kernels()
    if kernels is None or fps <= 0.0:
        return None
    rb = np.ascontiguousarray(raw_beats, dtype=np.float64).ravel()
    rd = np.ascontiguousarray(raw_dbs, dtype=np.float64).ravel()
    dl = np.ascontiguousarray(db_logits, dtype=np.float64).ravel()
    try:
        return kernels['dp'](
            rb,
            rd,
            dl,
            float(fps),
            float(total_seconds),
            float(node_bias),
            float(lam_tempo),
            float(jump_cap),
            float(lam_anchor),
        )
    except Exception:
        return None


def numba_align_downbeats_from_flux(
    dbs: np.ndarray,
    flux_f32: np.ndarray,
    fps: float,
    sigma_ms: float,
    rad_ms: float,
    lead_frames: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align downbeats from precomputed float32 flux via Numba, or None if unavailable."""
    kernels = _ensure_kernels()
    if kernels is None or fps <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(dbs, dtype=np.float64).ravel()
    flux_arr = np.ascontiguousarray(flux_f32, dtype=np.float32).ravel()
    try:
        mono, gl_ms, snapped, thr = kernels['align_flux'](
            dbs_arr, flux_arr, float(fps), float(sigma_ms), float(rad_ms), float(lead_frames)
        )
    except Exception:
        return None
    meta = np.array([gl_ms, float(snapped), thr], dtype=np.float64)
    return mono, meta


def numba_align_downbeats_to_drum_flux(
    dbs: np.ndarray,
    mel_2d: np.ndarray,
    fps: float,
    sigma_ms: float,
    rad_ms: float,
    lead_frames: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Align downbeats to drum spectral flux via Numba, or None if unavailable."""
    kernels = _ensure_kernels()
    if kernels is None or fps <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(dbs, dtype=np.float64).ravel()
    if dbs_arr.size == 0 or mel_2d.shape[1] < 3:
        return dbs_arr.copy(), np.array([0.0, 0.0, 0.5], dtype=np.float64)
    mel_arr = np.ascontiguousarray(mel_2d, dtype=np.float32)
    try:
        flux_f32 = kernels['flux'](mel_arr)
        mono, gl_ms, snapped, thr = kernels['align_flux'](
            dbs_arr, flux_f32, float(fps), float(sigma_ms), float(rad_ms), float(lead_frames)
        )
    except Exception:
        return None
    meta = np.array([gl_ms, float(snapped), thr], dtype=np.float64)
    return mono, meta


def numba_downbeats_to_bar_bounds(
    downbeats: np.ndarray,
    total_seconds: float,
    max_mult: float,
    max_bar_seconds: float,
) -> np.ndarray | None:
    """Compute monotonic bar boundary timestamps via Numba, or None if unavailable."""
    kernels = _ensure_kernels()
    if kernels is None or max_bar_seconds <= 0.0:
        return None
    dbs_arr = np.ascontiguousarray(downbeats, dtype=np.float64).ravel()
    try:
        return kernels['bars'](
            dbs_arr, float(total_seconds), float(max_mult), float(max_bar_seconds)
        )
    except Exception:
        return None
