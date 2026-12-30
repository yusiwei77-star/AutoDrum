"""Lazy zero-compiler Numba JIT fallback backend for `rhythmquant`."""
from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

_LOCK = threading.Lock()
_INIT_ATTEMPTED = False
_KERNEL: Any = None


def _ensure_kernel() -> Any:
    global _INIT_ATTEMPTED, _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    if _INIT_ATTEMPTED:
        return None

    with _LOCK:
        if _KERNEL is not None:
            return _KERNEL
        if _INIT_ATTEMPTED:
            return None
        _INIT_ATTEMPTED = True
        try:
            from numba import njit
        except Exception:
            return None

        @njit(cache=True)
        def _nb_quantize_song_core(
            bar_starts: np.ndarray,
            bar_ends: np.ndarray,
            bar_nums: np.ndarray,
            bar_dens: np.ndarray,
            ev_times: np.ndarray,
            ev_label_ids: np.ndarray,
            ev_confs: np.ndarray,
            label_flam_eligible: np.ndarray,
            n_events: int,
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
        ]:
            tpq = 480
            max_pts = 32
            n_all_states = 12
            n_bars = bar_starts.size

            st_s16 = 0
            st_t8 = 1
            st_s32 = 2
            st_t16 = 3
            st_sw16 = 4
            st_e16 = 5
            st_e32 = 6
            st_e8t = 7
            st_c16 = 8
            st_c32 = 9
            st_c8t = 10
            st_sw8 = 11

            grp_q4 = 0
            grp_e8 = 1
            grp_c8 = 2

            bar_durs = np.empty(n_bars, dtype=np.int32)
            bar_mpt = np.empty(n_bars, dtype=np.float64)
            bar_units = np.empty(n_bars, dtype=np.int32)
            bar_grps = np.empty(n_bars, dtype=np.int32)
            bar_n_beats = np.empty(n_bars, dtype=np.int32)
            bar_beat_base = np.empty(n_bars, dtype=np.int32)

            total_beats = 0
            for bi in range(n_bars):
                num = int(bar_nums[bi])
                den = int(bar_dens[bi])
                bd = int(np.rint(float(num) * float(tpq) * 4.0 / float(den)))
                if bd < 1:
                    bd = 1
                dsec = bar_ends[bi] - bar_starts[bi]
                bar_durs[bi] = bd
                bar_mpt[bi] = dsec * 1000.0 / float(bd)
                if den == 8 and (num % 3 == 0):
                    unit = 720
                    grp = grp_c8
                elif den == 8:
                    unit = 240
                    grp = grp_e8
                else:
                    unit = 480
                    grp = grp_q4
                bar_units[bi] = unit
                bar_grps[bi] = grp
                nb = (bd + unit - 1) // unit
                if nb < 1:
                    nb = 1
                bar_n_beats[bi] = nb
                bar_beat_base[bi] = total_beats
                total_beats += nb

            if total_beats < 1:
                total_beats = 1
            cap_ev = n_events if n_events > 0 else 1

            # Map events to bars
            m_bi = np.empty(cap_ev, dtype=np.int32)
            m_rt = np.empty(cap_ev, dtype=np.float64)
            m_ts = np.empty(cap_ev, dtype=np.float64)
            m_ord = np.empty(cap_ev, dtype=np.int32)

            for ei in range(n_events):
                t = ev_times[ei]
                lo = 0
                hi = n_bars
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    if bar_starts[mid] <= t:
                        lo = mid + 1
                    else:
                        hi = mid
                bi = lo - 1
                if bi < 0:
                    bi = 0
                elif bi >= n_bars:
                    bi = n_bars - 1
                dur_s = bar_ends[bi] - bar_starts[bi]
                if dur_s < 1e-6:
                    dur_s = 1e-6
                bd_f = float(bar_durs[bi])
                rt = (t - bar_starts[bi]) / dur_s * bd_f
                if rt < 0.0:
                    rt = 0.0
                elif rt > bd_f:
                    rt = bd_f
                m_bi[ei] = bi
                m_rt[ei] = rt
                m_ts[ei] = t
                m_ord[ei] = ei

            # Iterative heapsort mapped items by (bar_idx, raw_tick, time_seconds, ev_idx)
            if n_events > 1:
                start = n_events // 2 - 1
                while start >= 0:
                    root = start
                    while True:
                        child = 2 * root + 1
                        if child >= n_events:
                            break
                        a = m_ord[child]
                        if child + 1 < n_events:
                            b = m_ord[child + 1]
                            b_gt_a = False
                            if m_bi[b] != m_bi[a]:
                                b_gt_a = m_bi[b] > m_bi[a]
                            elif m_rt[b] != m_rt[a]:
                                b_gt_a = m_rt[b] > m_rt[a]
                            elif m_ts[b] != m_ts[a]:
                                b_gt_a = m_ts[b] > m_ts[a]
                            else:
                                b_gt_a = b > a
                            if b_gt_a:
                                child += 1
                                a = b
                        r = m_ord[root]
                        a_gt_r = False
                        if m_bi[a] != m_bi[r]:
                            a_gt_r = m_bi[a] > m_bi[r]
                        elif m_rt[a] != m_rt[r]:
                            a_gt_r = m_rt[a] > m_rt[r]
                        elif m_ts[a] != m_ts[r]:
                            a_gt_r = m_ts[a] > m_ts[r]
                        else:
                            a_gt_r = a > r
                        if a_gt_r:
                            m_ord[root] = a
                            m_ord[child] = r
                            root = child
                        else:
                            break
                    start -= 1

                end = n_events - 1
                while end > 0:
                    tmp = m_ord[end]
                    m_ord[end] = m_ord[0]
                    m_ord[0] = tmp
                    root = 0
                    while True:
                        child = 2 * root + 1
                        if child >= end:
                            break
                        a = m_ord[child]
                        if child + 1 < end:
                            b = m_ord[child + 1]
                            b_gt_a = False
                            if m_bi[b] != m_bi[a]:
                                b_gt_a = m_bi[b] > m_bi[a]
                            elif m_rt[b] != m_rt[a]:
                                b_gt_a = m_rt[b] > m_rt[a]
                            elif m_ts[b] != m_ts[a]:
                                b_gt_a = m_ts[b] > m_ts[a]
                            else:
                                b_gt_a = b > a
                            if b_gt_a:
                                child += 1
                                a = b
                        r = m_ord[root]
                        a_gt_r = False
                        if m_bi[a] != m_bi[r]:
                            a_gt_r = m_bi[a] > m_bi[r]
                        elif m_rt[a] != m_rt[r]:
                            a_gt_r = m_rt[a] > m_rt[r]
                        elif m_ts[a] != m_ts[r]:
                            a_gt_r = m_ts[a] > m_ts[r]
                        else:
                            a_gt_r = a > r
                        if a_gt_r:
                            m_ord[root] = a
                            m_ord[child] = r
                            root = child
                        else:
                            break
                    end -= 1

            # Cluster sorted events
            cl_bi = np.empty(cap_ev, dtype=np.int32)
            cl_rt = np.empty(cap_ev, dtype=np.float64)
            cl_weight = np.empty(cap_ev, dtype=np.float64)
            cl_ev_start = np.empty(cap_ev, dtype=np.int32)
            cl_ev_count = np.empty(cap_ev, dtype=np.int32)
            cl_lmask = np.empty(cap_ev, dtype=np.uint64)
            cl_fmask = np.empty(cap_ev, dtype=np.uint64)
            cluster_evs = np.empty(cap_ev, dtype=np.int32)

            n_clusters = 0
            u64_zero = np.uint64(0)
            u64_one = np.uint64(1)
            i = 0
            ce_cur = 0
            while i < n_events:
                bi = m_bi[m_ord[i]]
                g_end = i + 1
                while g_end < n_events and m_bi[m_ord[g_end]] == bi:
                    o_cur = m_ord[g_end]
                    o_prv = m_ord[g_end - 1]
                    d_rt = math.fabs(m_rt[o_cur] - m_rt[o_prv])
                    d_ts = math.fabs(m_ts[o_cur] - m_ts[o_prv])
                    if d_rt <= cluster_tolerance_ticks or d_ts <= 1e-6:
                        g_end += 1
                    else:
                        break
                w_sum = 0.0
                rt_wsum = 0.0
                max_c = -1e300
                lmask = u64_zero
                fmask = u64_zero
                start_ce = ce_cur
                for k in range(i, g_end):
                    ei = m_ord[k]
                    cf = ev_confs[ei]
                    w = cf if cf > 0.05 else 0.05
                    w_sum += w
                    rt_wsum += m_rt[ei] * w
                    if cf > max_c:
                        max_c = cf
                    lid = int(ev_label_ids[ei])
                    if 0 <= lid < 64:
                        bit = u64_one << np.uint64(lid)
                        lmask |= bit
                        if label_flam_eligible[lid] != 0:
                            fmask |= bit
                    cluster_evs[ce_cur] = ei
                    ce_cur += 1
                cl_bi[n_clusters] = bi
                cl_rt[n_clusters] = rt_wsum / w_sum
                cl_weight[n_clusters] = max_c
                cl_ev_start[n_clusters] = start_ce
                cl_ev_count[n_clusters] = g_end - i
                cl_lmask[n_clusters] = lmask
                cl_fmask[n_clusters] = fmask
                n_clusters += 1
                i = g_end

            # Estimate debias helper values (used for swing detection & optional debias shift)
            mpts_buf = np.empty(n_bars, dtype=np.float64)
            n_mpt = 0
            for bi in range(n_bars):
                if bar_dens[bi] == 4:
                    mpts_buf[n_mpt] = bar_mpt[bi]
                    n_mpt += 1

            est_shift_ticks = 0.0
            est_shift_ms = 0.0
            if n_clusters > 0 and n_mpt > 0:
                res_ticks = np.empty(n_clusters, dtype=np.float64)
                n_res = 0
                for ci in range(n_clusters):
                    if bar_dens[cl_bi[ci]] != 4:
                        continue
                    rem = cl_rt[ci] % float(tpq)
                    dt = (rem - float(tpq)) if rem > float(tpq) * 0.5 else rem
                    if math.fabs(dt) <= 45.0:
                        res_ticks[n_res] = dt
                        n_res += 1
                if n_res >= 20:
                    med_tick = float(np.median(res_ticks[:n_res]))
                    med_mpt = float(np.median(mpts_buf[:n_mpt]))
                    den_mpt = med_mpt if med_mpt > 1e-6 else 1e-6
                    max_ticks_by_ms = max_debias_ms / den_mpt
                    lim = (
                        max_debias_ticks
                        if max_debias_ticks < max_ticks_by_ms
                        else max_ticks_by_ms
                    )
                    if med_tick < -lim:
                        est_shift_ticks = -lim
                    elif med_tick > lim:
                        est_shift_ticks = lim
                    else:
                        est_shift_ticks = med_tick
                    est_shift_ms = est_shift_ticks * med_mpt

            # Swing detection
            sw_mode = 0
            sw_pb_ratio = -1.0
            sw8_feel_ratio = -1.0
            sw_n_off = 0
            sw_er = -1.0
            sw_e50 = -1.0

            if (detect_swing8 or detect_swing16) and n_clusters > 0:
                off8 = np.empty(n_clusters, dtype=np.float64)
                eighth_mid = np.empty(n_clusters, dtype=np.float64)
                off16 = np.empty(n_clusters, dtype=np.float64)
                n_off8 = 0
                n_mid = 0
                n_off16 = 0
                first16 = 0
                trip1 = 0
                off16_hi = 0
                do_shift_sw = math.fabs(est_shift_ticks) >= 1e-6

                for ci in range(n_clusters):
                    dst = cl_bi[ci]
                    rt = cl_rt[ci]
                    if do_shift_sw:
                        bd_f = float(bar_durs[dst])
                        rt -= est_shift_ticks
                        if rt < 0.0:
                            if dst > 0:
                                dst -= 1
                                rt = float(bar_durs[dst]) + rt
                            else:
                                rt = 0.0
                        elif rt >= bd_f:
                            if dst + 1 < n_bars:
                                dst += 1
                                rt -= bd_f
                            else:
                                rt = bd_f
                        if rt < 0.0:
                            rt = 0.0
                    if bar_dens[dst] != 4:
                        continue
                    u4 = (rt % float(tpq)) / float(tpq)
                    if 0.38 <= u4 <= 0.78:
                        off8[n_off8] = u4
                        n_off8 += 1
                        if u4 <= 0.62:
                            eighth_mid[n_mid] = u4
                            n_mid += 1
                    if 0.18 <= u4 <= 0.32:
                        first16 += 1
                    if 0.28 <= u4 <= 0.38:
                        trip1 += 1
                    u8 = (rt % 240.0) / 240.0
                    if 0.35 <= u8 <= 0.80:
                        off16[n_off16] = u8
                        n_off16 += 1
                        if u4 >= 0.68:
                            off16_hi += 1

                detected = 0
                if (
                    detect_swing8
                    and n_off8 >= 40
                    and float(first16) <= 0.20 * float(n_off8)
                ):
                    r_hat = float(np.median(off8[:n_off8]))
                    d_r8 = np.empty(n_off8, dtype=np.float64)
                    d_50_8 = np.empty(n_off8, dtype=np.float64)
                    inl8_arr = np.empty(n_off8, dtype=np.float64)
                    n_inl = 0
                    inl50_cnt = 0
                    for k in range(n_off8):
                        dr = math.fabs(off8[k] - r_hat)
                        d50 = math.fabs(off8[k] - 0.50)
                        d_r8[k] = dr
                        d_50_8[k] = d50
                        if dr <= 0.06:
                            inl8_arr[n_inl] = off8[k]
                            n_inl += 1
                        if d50 <= 0.06:
                            inl50_cnt += 1
                    mad8 = float(np.median(d_r8))
                    e50_8 = float(np.median(d_50_8))
                    inl8 = float(n_inl) / float(n_off8)
                    inl50 = float(inl50_cnt) / float(n_off8)
                    if (
                        0.57 <= r_hat <= 0.74
                        and mad8 <= 0.040
                        and mad8 + 0.035 < e50_8
                        and inl8 >= 0.60
                        and inl8 > inl50 + 0.25
                    ):
                        if float(trip1) <= 0.22 * float(n_off8):
                            r8_ref = float(np.median(inl8_arr[:n_inl]))
                            if r8_ref < 0.57:
                                r8_ref = 0.57
                            elif r8_ref > 0.74:
                                r8_ref = 0.74
                            detected = 2
                            sw_mode = 2
                            sw_pb_ratio = r8_ref
                            sw8_feel_ratio = r8_ref
                            sw_n_off = n_off8
                            sw_er = mad8
                            sw_e50 = e50_8
                        elif 0.61 <= r_hat <= 0.74:
                            detected = 3
                            sw_mode = 3

                if (
                    detected == 0
                    and detect_swing16
                    and n_mid >= 15
                    and float(n_mid) >= 0.45 * float(n_off8)
                ):
                    med_mid = float(np.median(eighth_mid[:n_mid]))
                    if (
                        math.fabs(med_mid - 0.50) <= 0.04
                        and n_off16 >= 40
                        and float(off16_hi) >= 0.20 * float(n_off16)
                    ):
                        r_hat16 = float(np.median(off16[:n_off16]))
                        d_r16 = np.empty(n_off16, dtype=np.float64)
                        d_50_16 = np.empty(n_off16, dtype=np.float64)
                        inl16_arr = np.empty(n_off16, dtype=np.float64)
                        n_inl16 = 0
                        inl50_cnt16 = 0
                        for k in range(n_off16):
                            dr = math.fabs(off16[k] - r_hat16)
                            d50 = math.fabs(off16[k] - 0.50)
                            d_r16[k] = dr
                            d_50_16[k] = d50
                            if dr <= 0.06:
                                inl16_arr[n_inl16] = off16[k]
                                n_inl16 += 1
                            if d50 <= 0.06:
                                inl50_cnt16 += 1
                        mad16 = float(np.median(d_r16))
                        e50_16 = float(np.median(d_50_16))
                        inl16 = float(n_inl16) / float(n_off16)
                        inl50_16 = float(inl50_cnt16) / float(n_off16)
                        if (
                            0.58 <= r_hat16 <= 0.74
                            and mad16 <= 0.055
                            and mad16 + 0.040 < e50_16
                            and inl16 >= 0.50
                            and inl16 > inl50_16 + 0.25
                        ):
                            r16_ref = float(np.median(inl16_arr[:n_inl16]))
                            if r16_ref < 0.58:
                                r16_ref = 0.58
                            elif r16_ref > 0.74:
                                r16_ref = 0.74
                            sw_mode = 1
                            sw_pb_ratio = r16_ref
                            sw_n_off = n_off16
                            sw_er = mad16
                            sw_e50 = e50_16

            debias_ticks = 0.0
            debias_ms = 0.0
            if debias_quarter_offset and n_clusters > 0:
                debias_ticks = est_shift_ticks
                debias_ms = est_shift_ms
                if math.fabs(debias_ticks) >= 1e-6:
                    for ci in range(n_clusters):
                        dst = cl_bi[ci]
                        bd_f = float(bar_durs[dst])
                        rt = cl_rt[ci] - debias_ticks
                        if rt < 0.0:
                            if dst > 0:
                                dst -= 1
                                rt = float(bar_durs[dst]) + rt
                            else:
                                rt = 0.0
                        elif rt >= bd_f:
                            if dst + 1 < n_bars:
                                dst += 1
                                rt -= bd_f
                            else:
                                rt = bd_f
                        if rt < 0.0:
                            rt = 0.0
                        cl_bi[ci] = dst
                        cl_rt[ci] = rt

            sw16_tk = 144
            if sw_mode == 1 and sw_pb_ratio >= 0.0:
                sw16_tk = int(np.rint(240.0 * sw_pb_ratio))
            sw8_tk = 320
            if sw_mode == 2 and sw_pb_ratio >= 0.0:
                sw8_tk = int(np.rint(480.0 * sw_pb_ratio))

            # Build beat metadata and state templates
            b_bar_idx = np.empty(total_beats, dtype=np.int32)
            b_tick_off = np.empty(total_beats, dtype=np.int32)
            b_unit = np.empty(total_beats, dtype=np.int32)
            b_grp = np.empty(total_beats, dtype=np.int32)
            b_n_states = np.empty(total_beats, dtype=np.int32)

            st_id_arr = np.empty((total_beats, 5), dtype=np.int32)
            st_n_pts = np.empty((total_beats, 5), dtype=np.int32)
            st_pb_pts = np.empty((total_beats, 5, max_pts), dtype=np.int32)
            st_sc_pts = np.empty((total_beats, 5, max_pts), dtype=np.int32)
            st_met_ms = np.empty((total_beats, 5, max_pts), dtype=np.float64)
            st_min_step = np.empty((total_beats, 5), dtype=np.int32)
            st_base_pen = np.empty((total_beats, 5), dtype=np.float64)

            s16_pts = np.array([0, 120, 240, 360, 480], dtype=np.int32)
            t8_pts = np.array([0, 160, 320, 480], dtype=np.int32)
            s32_pts = np.array([0, 60, 120, 180, 240, 300, 360, 420, 480], dtype=np.int32)
            t16_pts = np.array([0, 80, 160, 240, 320, 400, 480], dtype=np.int32)
            sw8_sc_pts = np.array([0, 240, 480], dtype=np.int32)

            for bi in range(n_bars):
                unit = bar_units[bi]
                grp = bar_grps[bi]
                bd = bar_durs[bi]
                nb = bar_n_beats[bi]
                bbase = bar_beat_base[bi]
                for bl in range(nb):
                    t = bbase + bl
                    rem = bd - bl * unit
                    b_len = rem if rem < unit else unit
                    b_bar_idx[t] = bi
                    b_tick_off[t] = bl * unit
                    b_unit[t] = unit
                    b_grp[t] = grp

                    if grp == grp_c8:
                        b_n_states[t] = 3
                        c_sids = (st_c16, st_c32, st_c8t)
                        for si in range(3):
                            sid = c_sids[si]
                            st_id_arr[t, si] = sid
                            step = 120 if sid == st_c16 else (60 if sid == st_c32 else 80)
                            n_p = 0
                            v = 0
                            while v <= b_len and n_p < max_pts:
                                st_pb_pts[t, si, n_p] = v
                                st_sc_pts[t, si, n_p] = v
                                if unit == 720:
                                    if v % 720 == 0:
                                        mm = 0.0
                                    elif v % 240 == 0:
                                        mm = 1.5
                                    elif v % 120 == 0:
                                        mm = 3.0
                                    else:
                                        mm = 5.0
                                else:
                                    if v % 480 == 0:
                                        mm = 0.0
                                    elif v % 240 == 0:
                                        mm = 1.5
                                    elif v % 120 == 0 or v % 160 == 0:
                                        mm = 3.0
                                    else:
                                        mm = 5.0
                                st_met_ms[t, si, n_p] = mm
                                n_p += 1
                                v += step
                            st_n_pts[t, si] = n_p
                            st_min_step[t, si] = step
                            st_base_pen[t, si] = (
                                0.0 if sid == st_c16 else (0.075 if sid == st_c32 else 0.115)
                            )
                    elif grp == grp_e8:
                        b_n_states[t] = 3
                        e_sids = (st_e16, st_e32, st_e8t)
                        for si in range(3):
                            sid = e_sids[si]
                            st_id_arr[t, si] = sid
                            if sid == st_e16 or sid == st_e32:
                                step = 120 if sid == st_e16 else 60
                                n_p = 0
                                v = 0
                                while v <= b_len and n_p < max_pts:
                                    st_pb_pts[t, si, n_p] = v
                                    st_sc_pts[t, si, n_p] = v
                                    if v % 480 == 0:
                                        mm = 0.0
                                    elif v % 240 == 0:
                                        mm = 1.5
                                    elif v % 120 == 0 or v % 160 == 0:
                                        mm = 3.0
                                    else:
                                        mm = 5.0
                                    st_met_ms[t, si, n_p] = mm
                                    n_p += 1
                                    v += step
                                st_n_pts[t, si] = n_p
                                st_min_step[t, si] = step
                                st_base_pen[t, si] = 0.0 if sid == st_e16 else 0.075
                            else:
                                raw_pts = np.array([0, 80, 160, b_len], dtype=np.int32)
                                n_p = 0
                                for r_i in range(4):
                                    v = raw_pts[r_i]
                                    if v < 0 or v > b_len:
                                        continue
                                    dup = False
                                    for u_i in range(n_p):
                                        if st_pb_pts[t, si, u_i] == v:
                                            dup = True
                                            break
                                    if not dup:
                                        st_pb_pts[t, si, n_p] = v
                                        n_p += 1
                                for ii in range(1, n_p):
                                    key = st_pb_pts[t, si, ii]
                                    jj = ii - 1
                                    while jj >= 0 and st_pb_pts[t, si, jj] > key:
                                        st_pb_pts[t, si, jj + 1] = st_pb_pts[t, si, jj]
                                        jj -= 1
                                    st_pb_pts[t, si, jj + 1] = key
                                for ii in range(n_p):
                                    v = st_pb_pts[t, si, ii]
                                    st_sc_pts[t, si, ii] = v
                                    if v % 480 == 0:
                                        mm = 0.0
                                    elif v % 240 == 0:
                                        mm = 1.5
                                    elif v % 120 == 0 or v % 160 == 0:
                                        mm = 3.0
                                    else:
                                        mm = 5.0
                                    st_met_ms[t, si, ii] = mm
                                st_n_pts[t, si] = n_p
                                st_min_step[t, si] = 80
                                st_base_pen[t, si] = 0.115
                    else:
                        n_st_q4 = 5 if (sw_mode == 1 or sw_mode == 2) else 4
                        b_n_states[t] = n_st_q4
                        for si in range(n_st_q4):
                            if si == 0:
                                sid = st_s16
                                n_p = 5
                                for j in range(5):
                                    st_pb_pts[t, si, j] = s16_pts[j]
                                    st_sc_pts[t, si, j] = s16_pts[j]
                                st_min_step[t, si] = 120
                                st_base_pen[t, si] = (
                                    0.015 if (sw_mode == 1 or sw_mode == 2 or sw_mode == 3) else 0.0
                                )
                            elif si == 1:
                                sid = st_t8
                                n_p = 4
                                for j in range(4):
                                    st_pb_pts[t, si, j] = t8_pts[j]
                                    st_sc_pts[t, si, j] = t8_pts[j]
                                st_min_step[t, si] = 160
                                st_base_pen[t, si] = 0.0 if sw_mode == 3 else 0.020
                            elif si == 2:
                                sid = st_s32
                                n_p = 9
                                for j in range(9):
                                    st_pb_pts[t, si, j] = s32_pts[j]
                                    st_sc_pts[t, si, j] = s32_pts[j]
                                st_min_step[t, si] = 60
                                st_base_pen[t, si] = 0.075 + (0.06 if sw_mode == 1 else 0.0)
                            elif si == 3:
                                sid = st_t16
                                n_p = 7
                                for j in range(7):
                                    st_pb_pts[t, si, j] = t16_pts[j]
                                    st_sc_pts[t, si, j] = t16_pts[j]
                                st_min_step[t, si] = 80
                                st_base_pen[t, si] = 0.115 + (0.06 if sw_mode == 1 else 0.0)
                            elif sw_mode == 1:
                                sid = st_sw16
                                n_p = 5
                                st_pb_pts[t, si, 0] = 0
                                st_pb_pts[t, si, 1] = sw16_tk
                                st_pb_pts[t, si, 2] = 240
                                st_pb_pts[t, si, 3] = 240 + sw16_tk
                                st_pb_pts[t, si, 4] = 480
                                for j in range(5):
                                    st_sc_pts[t, si, j] = s16_pts[j]
                                d2 = 240 - sw16_tk
                                st_min_step[t, si] = sw16_tk if sw16_tk < d2 else d2
                                st_base_pen[t, si] = 0.0
                            else:
                                sid = st_sw8
                                n_p = 3
                                st_pb_pts[t, si, 0] = 0
                                st_pb_pts[t, si, 1] = sw8_tk
                                st_pb_pts[t, si, 2] = 480
                                for j in range(3):
                                    st_sc_pts[t, si, j] = sw8_sc_pts[j]
                                d2 = 480 - sw8_tk
                                st_min_step[t, si] = sw8_tk if sw8_tk < d2 else d2
                                st_base_pen[t, si] = 0.0
                            st_id_arr[t, si] = sid
                            st_n_pts[t, si] = n_p
                            for j in range(n_p):
                                v = st_sc_pts[t, si, j]
                                if v % 480 == 0:
                                    mm = 0.0
                                elif v % 240 == 0:
                                    mm = 1.5
                                elif v % 120 == 0 or v % 160 == 0:
                                    mm = 3.0
                                else:
                                    mm = 5.0
                                st_met_ms[t, si, j] = mm

            # Assign clusters to beat buckets (downbeat & intra-beat anticipation guards)
            n_cl_cap = n_clusters if n_clusters > 0 else 1
            first_in_beat = np.full(total_beats, -1.0, dtype=np.float64)
            last_in_beat = np.full(total_beats, -1.0, dtype=np.float64)
            for ci in range(n_clusters):
                bi = cl_bi[ci]
                unit = bar_units[bi]
                nb = bar_n_beats[bi]
                rt = cl_rt[ci]
                bl = int(math.floor(rt / float(unit)))
                if bl < 0:
                    bl = 0
                elif bl >= nb:
                    bl = nb - 1
                rt_in = rt - float(bl * unit)
                t_i = bar_beat_base[bi] + bl
                if rt_in < 30.0 and (first_in_beat[t_i] < 0.0 or rt_in < first_in_beat[t_i]):
                    first_in_beat[t_i] = rt_in
                if last_in_beat[t_i] < 0.0 or rt_in > last_in_beat[t_i]:
                    last_in_beat[t_i] = rt_in

            cl_dst_beat = np.empty(n_cl_cap, dtype=np.int32)
            cl_rt_loc = np.empty(n_cl_cap, dtype=np.float64)
            bucket_cnt = np.zeros(total_beats, dtype=np.int32)
            bucket_off = np.empty(total_beats + 1, dtype=np.int32)
            bucket_cl = np.empty(n_cl_cap, dtype=np.int32)

            for ci in range(n_clusters):
                bi = cl_bi[ci]
                unit = bar_units[bi]
                bd = bar_durs[bi]
                nb = bar_n_beats[bi]
                mpt = bar_mpt[bi]
                rt = cl_rt[ci]
                bl = int(math.floor(rt / float(unit)))
                if bl < 0:
                    bl = 0
                elif bl >= nb:
                    bl = nb - 1
                rt_in = rt - float(bl * unit)
                dst_beat = bar_beat_base[bi] + bl
                dst_loc = rt_in
                if rt_in >= float(unit) - beat_anticipation_ticks:
                    nxt_ti = -1
                    shifted = 0.0
                    if bl + 1 < nb:
                        nxt_ti = bar_beat_base[bi] + bl + 1
                        shifted = rt_in - float(unit)
                    elif bi + 1 < n_bars:
                        nxt_ti = bar_beat_base[bi + 1]
                        shifted = rt - float(bd)
                    if nxt_ti >= 0:
                        lib = last_in_beat[dst_beat]
                        fib = first_in_beat[nxt_ti]
                        blk_later = lib >= 0.0 and (lib - rt_in) * mpt >= collision_sep_ms
                        blk_next = fib >= 0.0 and (fib - shifted) * mpt >= collision_sep_ms
                        if not blk_later and not blk_next:
                            dst_beat = nxt_ti
                            dst_loc = shifted
                cl_dst_beat[ci] = dst_beat
                cl_rt_loc[ci] = dst_loc
                bucket_cnt[dst_beat] += 1

            bucket_off[0] = 0
            for t in range(total_beats):
                bucket_off[t + 1] = bucket_off[t] + bucket_cnt[t]
                bucket_cnt[t] = 0
            for ci in range(n_clusters):
                t = cl_dst_beat[ci]
                pos = bucket_off[t] + bucket_cnt[t]
                bucket_cnt[t] += 1
                bucket_cl[pos] = ci

            max_cls_b = 0
            for t in range(total_beats):
                b0 = bucket_off[t]
                b1 = bucket_off[t + 1]
                if b1 - b0 > max_cls_b:
                    max_cls_b = b1 - b0
                for ii in range(b0 + 1, b1):
                    key = bucket_cl[ii]
                    kloc = cl_rt_loc[key]
                    jj = ii - 1
                    while jj >= b0 and cl_rt_loc[bucket_cl[jj]] > kloc:
                        bucket_cl[jj + 1] = bucket_cl[jj]
                        jj -= 1
                    bucket_cl[jj + 1] = key

            # Precompute within-beat monotonic IOI-aware DP assignments
            assign_cost = np.zeros((total_beats, 5), dtype=np.float64)
            assign_sidx = np.empty((n_cl_cap, 5), dtype=np.int32)
            max_k_cap = max_cls_b if max_cls_b > 0 else 1
            wb_node = np.empty((max_k_cap, max_pts), dtype=np.float64)
            wb_dp = np.empty((max_k_cap, max_pts), dtype=np.float64)
            wb_bp = np.empty((max_k_cap, max_pts), dtype=np.int32)

            for t in range(total_beats):
                bi = b_bar_idx[t]
                b0 = bucket_off[t]
                b1 = bucket_off[t + 1]
                k_n = b1 - b0
                if k_n == 0:
                    continue
                mpt = bar_mpt[bi]
                unit_t = b_unit[t]
                n_st = b_n_states[t]
                dp_fcap = flam_window_ms
                if mpt > 0.0 and 0.90 * 60.0 * mpt < dp_fcap:
                    dp_fcap = 0.90 * 60.0 * mpt

                for si in range(n_st):
                    m_n = st_n_pts[t, si]
                    if (
                        t == total_beats - 1
                        and m_n >= 2
                        and b_tick_off[t] + st_pb_pts[t, si, m_n - 1] >= bar_durs[bi]
                    ):
                        m_n -= 1
                    mpt_safe = mpt if mpt > 1e-6 else 1e-6
                    eff_ms_scale = 0.5 * (mpt / 500.0) + 0.5 * (1.0 / 480.0)
                    hinge_t = 0.5 * (65.0 / mpt_safe) + 0.5 * 62.4
                    excess_scale = eff_ms_scale * eff_ms_scale * 100.0
                    for k in range(k_n):
                        ci = bucket_cl[b0 + k]
                        rt_loc = cl_rt_loc[ci]
                        w = cl_weight[ci]
                        for j in range(m_n):
                            met_ms = st_met_ms[t, si, j] if metrical_hierarchy_prior else 0.0
                            raw_err_t = math.fabs(float(st_pb_pts[t, si, j]) - rt_loc)
                            over_t = raw_err_t - hinge_t
                            excess = (over_t * over_t) * excess_scale if over_t > 0.0 else 0.0
                            c = (raw_err_t * eff_ms_scale + met_ms / 500.0 + excess) * w
                            if (
                                j == m_n - 1
                                and st_pb_pts[t, si, j] == unit_t
                                and t + 1 < total_beats
                            ):
                                nb0 = bucket_off[t + 1]
                                nb1 = bucket_off[t + 2]
                                add_same = False
                                add_cross = False
                                for n_pos in range(nb0, nb1):
                                    nci = bucket_cl[n_pos]
                                    n_loc = cl_rt_loc[nci]
                                    if n_loc > 75.0:
                                        break
                                    dt_b_ms = (float(unit_t) + n_loc - rt_loc) * mpt
                                    if n_labels <= 64:
                                        b_shared = (cl_lmask[ci] & cl_lmask[nci]) != u64_zero
                                    else:
                                        b_shared = False
                                        sa = cl_ev_start[ci]
                                        sb = cl_ev_start[nci]
                                        for ia in range(cl_ev_count[ci]):
                                            la = ev_label_ids[cluster_evs[sa + ia]]
                                            for ib in range(cl_ev_count[nci]):
                                                if la == ev_label_ids[cluster_evs[sb + ib]]:
                                                    b_shared = True
                                                    break
                                            if b_shared:
                                                break
                                    if b_shared:
                                        if dt_b_ms >= collision_sep_ms:
                                            if n_labels <= 64:
                                                b_elig = (cl_fmask[ci] & cl_fmask[nci]) != u64_zero
                                            else:
                                                b_elig = False
                                                sa = cl_ev_start[ci]
                                                sb = cl_ev_start[nci]
                                                for ia in range(cl_ev_count[ci]):
                                                    la = int(ev_label_ids[cluster_evs[sa + ia]])
                                                    if label_flam_eligible[la] == 0:
                                                        continue
                                                    for ib in range(cl_ev_count[nci]):
                                                        cid_b = ev_label_ids[cluster_evs[sb + ib]]
                                                        if la == int(cid_b):
                                                            b_elig = True
                                                            break
                                                    if b_elig:
                                                        break
                                            iso_bnd = (k == k_n - 1) and (n_pos == nb0)
                                            if iso_bnd:
                                                for o in range(k):
                                                    co = bucket_cl[b0 + o]
                                                    if n_labels <= 64:
                                                        hit = (
                                                            cl_lmask[co]
                                                            & cl_lmask[ci]
                                                            & cl_lmask[nci]
                                                        ) != u64_zero
                                                    else:
                                                        hit = False
                                                        s1 = cl_ev_start[ci]
                                                        s2 = cl_ev_start[nci]
                                                        s3 = cl_ev_start[co]
                                                        for i1 in range(cl_ev_count[ci]):
                                                            la = ev_label_ids[cluster_evs[s1 + i1]]
                                                            in2 = False
                                                            for i2 in range(cl_ev_count[nci]):
                                                                cid2 = ev_label_ids[
                                                                    cluster_evs[s2 + i2]
                                                                ]
                                                                if la == cid2:
                                                                    in2 = True
                                                                    break
                                                            if not in2:
                                                                continue
                                                            for i3 in range(cl_ev_count[co]):
                                                                cid3 = ev_label_ids[
                                                                    cluster_evs[s3 + i3]
                                                                ]
                                                                if la == cid3:
                                                                    hit = True
                                                                    break
                                                            if hit:
                                                                break
                                                    if hit and (rt_loc - cl_rt_loc[co]) <= 160.0:
                                                        iso_bnd = False
                                                        break
                                            is_fl = (
                                                annotate_flam
                                                and iso_bnd
                                                and (dt_b_ms <= dp_fcap)
                                                and (dt_b_ms >= flam_min_ms)
                                                and b_elig
                                            )
                                            if not is_fl:
                                                add_same = True
                                    elif dt_b_ms >= cross_label_collision_sep_ms:
                                        add_cross = True
                                if add_same:
                                    c += collision_penalty
                                elif add_cross:
                                    c += cross_label_collision_penalty
                            wb_node[k, j] = c

                    for j in range(m_n):
                        wb_dp[0, j] = wb_node[0, j]
                        wb_bp[0, j] = 0

                    for k in range(1, k_n):
                        cp = bucket_cl[b0 + k - 1]
                        cc = bucket_cl[b0 + k]
                        rt_p = cl_rt_loc[cp]
                        rt_c = cl_rt_loc[cc]
                        dt_raw = rt_c - rt_p
                        dt_ms = math.fabs(dt_raw) * mpt
                        if n_labels <= 64:
                            shared = (cl_lmask[cp] & cl_lmask[cc]) != u64_zero
                        else:
                            shared = False
                            sa = cl_ev_start[cp]
                            sb = cl_ev_start[cc]
                            for ia in range(cl_ev_count[cp]):
                                la = ev_label_ids[cluster_evs[sa + ia]]
                                for ib in range(cl_ev_count[cc]):
                                    if la == ev_label_ids[cluster_evs[sb + ib]]:
                                        shared = True
                                        break
                                if shared:
                                    break
                        shared_elig = False
                        if shared:
                            if n_labels <= 64:
                                shared_elig = (cl_fmask[cp] & cl_fmask[cc]) != u64_zero
                            else:
                                sa = cl_ev_start[cp]
                                sb = cl_ev_start[cc]
                                for ia in range(cl_ev_count[cp]):
                                    la = int(ev_label_ids[cluster_evs[sa + ia]])
                                    if label_flam_eligible[la] == 0:
                                        continue
                                    for ib in range(cl_ev_count[cc]):
                                        if la == int(ev_label_ids[cluster_evs[sb + ib]]):
                                            shared_elig = True
                                            break
                                    if shared_elig:
                                        break
                        iso_pair = shared
                        if iso_pair:
                            for o in range(k_n):
                                if o == k - 1 or o == k:
                                    continue
                                co = bucket_cl[b0 + o]
                                if n_labels <= 64:
                                    inter = (cl_lmask[co] & cl_lmask[cp] & cl_lmask[cc]) != u64_zero
                                else:
                                    inter = False
                                    sa = cl_ev_start[cp]
                                    sb = cl_ev_start[cc]
                                    so = cl_ev_start[co]
                                    for ia in range(cl_ev_count[cp]):
                                        la = ev_label_ids[cluster_evs[sa + ia]]
                                        in_b = False
                                        for ib in range(cl_ev_count[cc]):
                                            if la == ev_label_ids[cluster_evs[sb + ib]]:
                                                in_b = True
                                                break
                                        if not in_b:
                                            continue
                                        for io in range(cl_ev_count[co]):
                                            if la == ev_label_ids[cluster_evs[so + io]]:
                                                inter = True
                                                break
                                        if inter:
                                            break
                                if inter and (
                                    math.fabs(cl_rt_loc[co] - rt_p) <= 160.0
                                    or math.fabs(cl_rt_loc[co] - rt_c) <= 160.0
                                ):
                                    iso_pair = False
                                    break
                        w_pair = cl_weight[cp] if cl_weight[cp] < cl_weight[cc] else cl_weight[cc]
                        for j in range(m_n):
                            best_val = 1e300
                            best_jp = 0
                            node_kj = wb_node[k, j]
                            for jp in range(j + 1):
                                val = wb_dp[k - 1, jp] + node_kj
                                if jp == j:
                                    if shared:
                                        if dt_ms >= collision_sep_ms:
                                            is_fl = (
                                                annotate_flam
                                                and iso_pair
                                                and (st_sc_pts[t, si, j] % 240 == 0)
                                                and dt_ms <= dp_fcap
                                                and dt_ms >= flam_min_ms
                                                and shared_elig
                                            )
                                            if not is_fl:
                                                val += collision_penalty
                                    elif dt_ms >= cross_label_collision_sep_ms:
                                        val += cross_label_collision_penalty
                                elif ioi_regularization_weight > 0.0:
                                    diff_pb = float(
                                        st_pb_pts[t, si, j] - st_pb_pts[t, si, jp]
                                    )
                                    val += (
                                        ioi_regularization_weight
                                        * math.fabs(diff_pb - dt_raw)
                                        * eff_ms_scale
                                        * w_pair
                                    )
                                if val < best_val:
                                    best_val = val
                                    best_jp = jp
                            wb_dp[k, j] = best_val
                            wb_bp[k, j] = best_jp

                    best_end = 0
                    best_end_val = wb_dp[k_n - 1, 0]
                    for j in range(1, m_n):
                        v = wb_dp[k_n - 1, j]
                        if v < best_end_val:
                            best_end_val = v
                            best_end = j
                    assign_cost[t, si] = best_end_val
                    cur_j = best_end
                    for k in range(k_n - 1, -1, -1):
                        assign_sidx[b0 + k, si] = cur_j
                        cur_j = wb_bp[k, cur_j]

                    sid_cur = st_id_arr[t, si]
                    if b_grp[t] == grp_q4 and (
                        sid_cur == st_s32 or sid_cur == st_t16 or sid_cur == st_t8
                    ):
                        has_prv = t > 0 and bucket_off[t] > bucket_off[t - 1]
                        prv_last_loc = (
                            cl_rt_loc[bucket_cl[bucket_off[t] - 1]] - float(b_unit[t - 1])
                            if has_prv
                            else 0.0
                        )
                        has_nxt = t + 1 < total_beats and bucket_off[t + 2] > bucket_off[t + 1]
                        nxt_first_loc = (
                            float(unit_t) + cl_rt_loc[bucket_cl[bucket_off[t + 1]]]
                            if has_nxt
                            else 0.0
                        )
                        if sid_cur == st_s32:
                            pen = 0.25 if sw_mode == 3 else (0.22 if k_n == 1 else 0.12)
                            for k in range(k_n):
                                j = assign_sidx[b0 + k, si]
                                if (st_sc_pts[t, si, j] % 120) == 60:
                                    ci = bucket_cl[b0 + k]
                                    rt_loc = cl_rt_loc[ci]
                                    if k > 0:
                                        d_prev = rt_loc - cl_rt_loc[bucket_cl[b0 + k - 1]]
                                    elif has_prv:
                                        d_prev = rt_loc - prv_last_loc
                                    else:
                                        d_prev = 1e9
                                    if k + 1 < k_n:
                                        d_next = cl_rt_loc[bucket_cl[b0 + k + 1]] - rt_loc
                                    elif has_nxt:
                                        d_next = nxt_first_loc - rt_loc
                                    else:
                                        d_next = 1e9
                                    d_min = d_prev if d_prev < d_next else d_next
                                    if d_min > 105.0:
                                        best_end_val += pen * cl_weight[ci]
                        elif sid_cur == st_t16:
                            for k in range(k_n):
                                j = assign_sidx[b0 + k, si]
                                if (st_sc_pts[t, si, j] % 240) != 0:
                                    ci = bucket_cl[b0 + k]
                                    rt_loc = cl_rt_loc[ci]
                                    if k > 0:
                                        d_prev = rt_loc - cl_rt_loc[bucket_cl[b0 + k - 1]]
                                    elif has_prv:
                                        d_prev = rt_loc - prv_last_loc
                                    else:
                                        d_prev = 1e9
                                    if k + 1 < k_n:
                                        d_next = cl_rt_loc[bucket_cl[b0 + k + 1]] - rt_loc
                                    elif has_nxt:
                                        d_next = nxt_first_loc - rt_loc
                                    else:
                                        d_next = 1e9
                                    d_min = d_prev if d_prev < d_next else d_next
                                    if d_min > 105.0:
                                        best_end_val += 0.12 * cl_weight[ci]
                        elif sw_mode != 2 and sw_mode != 3 and k_n <= 2:
                            has_trip = False
                            for k in range(k_n):
                                j = assign_sidx[b0 + k, si]
                                sp = st_sc_pts[t, si, j]
                                if sp == 160 or sp == 320:
                                    has_trip = True
                                    break
                            if has_trip:
                                best_end_val += 0.04
                        assign_cost[t, si] = best_end_val

            # Viterbi DP (1 or 2 passes)
            eb_bonus = np.zeros((3, n_all_states), dtype=np.float64)
            back = np.empty((total_beats, 5), dtype=np.int32)
            choices = np.empty(total_beats, dtype=np.int32)
            dp_prev = np.zeros(5, dtype=np.float64)
            dp_cur = np.zeros(5, dtype=np.float64)
            bp_cur = np.zeros(5, dtype=np.int32)
            n_passes = 2 if song_subdivision_prior else 1

            for p_idx in range(n_passes):
                for s_z in range(5):
                    dp_prev[s_z] = 0.0
                for t in range(total_beats):
                    bi = b_bar_idx[t]
                    mg = b_grp[t]
                    n_st = b_n_states[t]
                    b0 = bucket_off[t]
                    n_cls_b = bucket_off[t + 1] - b0
                    mpt = bar_mpt[bi]

                    for si in range(n_st):
                        sid = st_id_arr[t, si]
                        err_col = assign_cost[t, si]
                        eff_step = st_min_step[t, si]
                        if sid == st_s16:
                            uses_16th = False
                            for k in range(n_cls_b):
                                j = assign_sidx[b0 + k, si]
                                if (st_sc_pts[t, si, j] % 240) == 120:
                                    uses_16th = True
                                    break
                            if not uses_16th:
                                eff_step = 240
                        step_ms = float(eff_step) * mpt
                        x_step = 90.0 - step_ms
                        phys_pen = 0.10 * ((x_step / 35.0) ** 1.5) if x_step > 0.0 else 0.0
                        c_pen = st_base_pen[t, si] + phys_pen
                        eb = eb_bonus[mg, sid] if p_idx == 1 else 0.0
                        if n_cls_b > 0:
                            em = err_col + c_pen + eb
                        else:
                            if mg == grp_q4 and sw_mode == 1:
                                is_prim = sid == st_sw16
                            elif mg == grp_q4 and sw_mode == 2:
                                is_prim = sid == st_sw8
                            elif mg == grp_q4 and sw_mode == 3:
                                is_prim = sid == st_t8
                            else:
                                is_prim = sid == st_s16 or sid == st_e16 or sid == st_c16
                            base_empty = 0.0 if is_prim else c_pen
                            em = base_empty + eb

                        if t == 0:
                            dp_cur[si] = em
                            bp_cur[si] = si
                        else:
                            n_prev = b_n_states[t - 1]
                            best_c = 1e300
                            best_p = 0
                            is_fine_cur = (
                                sid == st_s32
                                or sid == st_t16
                                or sid == st_e32
                                or sid == st_e8t
                                or sid == st_c32
                                or sid == st_c8t
                            )
                            for psi in range(n_prev):
                                psid = st_id_arr[t - 1, psi]
                                if psid == sid:
                                    trans = 0.0
                                elif sw_mode == 3 and (
                                    (psid == st_t8 and sid == st_s32)
                                    or (psid == st_s32 and sid == st_t8)
                                ):
                                    trans = 0.10
                                elif is_fine_cur or (
                                    psid == st_s32
                                    or psid == st_t16
                                    or psid == st_e32
                                    or psid == st_e8t
                                    or psid == st_c32
                                    or psid == st_c8t
                                ):
                                    trans = 0.04
                                elif sid == st_t8 or psid == st_t8:
                                    trans = 0.04
                                elif sw_mode == 1 and (
                                    (sid == st_sw16 and psid == st_s16)
                                    or (psid == st_sw16 and sid == st_s16)
                                ):
                                    trans = 0.06
                                elif sw_mode == 2 and (
                                    (sid == st_sw8 and psid == st_s16)
                                    or (psid == st_sw8 and sid == st_s16)
                                ):
                                    trans = 0.06
                                else:
                                    trans = 0.10
                                cand_c = dp_prev[psi] + trans + em
                                if cand_c < best_c:
                                    best_c = cand_c
                                    best_p = psi
                            dp_cur[si] = best_c
                            bp_cur[si] = best_p

                    for si in range(n_st):
                        dp_prev[si] = dp_cur[si]
                        back[t, si] = bp_cur[si]

                n_last = b_n_states[total_beats - 1]
                cur_si = 0
                for si in range(1, n_last):
                    if dp_prev[si] < dp_prev[cur_si]:
                        cur_si = si
                for t in range(total_beats - 1, -1, -1):
                    choices[t] = cur_si
                    cur_si = back[t, cur_si]

                if p_idx == 0 and n_passes == 2:
                    grp_counts = np.zeros((3, n_all_states), dtype=np.int32)
                    grp_totals = np.zeros(3, dtype=np.int32)
                    grp_nstates = np.zeros(3, dtype=np.int32)
                    for t in range(total_beats):
                        mg = b_grp[t]
                        grp_nstates[mg] = b_n_states[t]
                        if bucket_off[t + 1] > bucket_off[t]:
                            chosen_sid = st_id_arr[t, choices[t]]
                            grp_counts[mg, chosen_sid] += 1
                            grp_totals[mg] += 1
                    for t in range(total_beats):
                        mg = b_grp[t]
                        n_tot = grp_totals[mg]
                        n_st_g = grp_nstates[mg]
                        for si in range(b_n_states[t]):
                            sid = st_id_arr[t, si]
                            p_s = (float(grp_counts[mg, sid]) + eb_smoothing) / (
                                float(n_tot) + eb_smoothing * float(n_st_g)
                            )
                            eb_bonus[mg, sid] = -eb_weight * math.log(p_s)

            out_beat_states = np.empty(max(1, max_beats), dtype=np.int32)
            for t in range(total_beats):
                out_beat_states[t] = st_id_arr[t, choices[t]]

            # Decode clusters to playback and score ticks
            pb_raw_bi = np.empty(cap_ev, dtype=np.int32)
            pb_raw_tk = np.empty(cap_ev, dtype=np.int32)
            pb_raw_lid = np.empty(cap_ev, dtype=np.int32)
            pb_raw_orig = np.empty(cap_ev, dtype=np.int32)
            sc_raw_bi = np.empty(cap_ev, dtype=np.int32)
            sc_raw_tk = np.empty(cap_ev, dtype=np.int32)
            sc_raw_lid = np.empty(cap_ev, dtype=np.int32)
            sc_raw_orig = np.empty(cap_ev, dtype=np.int32)

            raw_cur = 0
            for t in range(total_beats):
                si = choices[t]
                n_pts = st_n_pts[t, si]
                bi = b_bar_idx[t]
                t_off = b_tick_off[t]
                bd = bar_durs[bi]
                b0 = bucket_off[t]
                b1 = bucket_off[t + 1]
                for c_i in range(b0, b1):
                    ci = bucket_cl[c_i]
                    best_j = assign_sidx[c_i, si]
                    pb_tk = t_off + st_pb_pts[t, si, best_j]
                    sc_tk = t_off + st_sc_pts[t, si, best_j]
                    if pb_tk >= bd:
                        if bi + 1 < n_bars:
                            dst_bi = bi + 1
                            pb_fin = 0
                            sc_fin = 0
                        else:
                            prev_pb = st_pb_pts[t, si, n_pts - 2] if n_pts >= 2 else 0
                            prev_sc = st_sc_pts[t, si, n_pts - 2] if n_pts >= 2 else 0
                            dst_bi = bi
                            pb_fin = t_off + prev_pb
                            sc_fin = t_off + prev_sc
                    else:
                        dst_bi = bi
                        pb_fin = pb_tk if pb_tk > 0 else 0
                        sc_fin = sc_tk if sc_tk > 0 else 0
                    c_start = cl_ev_start[ci]
                    c_cnt = cl_ev_count[ci]
                    for k in range(c_cnt):
                        ev_i = cluster_evs[c_start + k]
                        lid = int(ev_label_ids[ev_i])
                        pb_raw_bi[raw_cur] = dst_bi
                        pb_raw_tk[raw_cur] = pb_fin
                        pb_raw_lid[raw_cur] = lid
                        pb_raw_orig[raw_cur] = ev_i
                        sc_raw_bi[raw_cur] = dst_bi
                        sc_raw_tk[raw_cur] = sc_fin
                        sc_raw_lid[raw_cur] = lid
                        sc_raw_orig[raw_cur] = ev_i
                        raw_cur += 1

            out_pb_bi = np.empty(cap_ev, dtype=np.int32)
            out_pb_tk = np.empty(cap_ev, dtype=np.int32)
            out_pb_ev = np.empty(cap_ev, dtype=np.int32)
            out_pb_fl = np.empty(cap_ev, dtype=np.uint8)
            out_sc_bi = np.empty(cap_ev, dtype=np.int32)
            out_sc_tk = np.empty(cap_ev, dtype=np.int32)
            out_sc_ev = np.empty(cap_ev, dtype=np.int32)
            out_sc_fl = np.empty(cap_ev, dtype=np.uint8)

            n_pb = 0
            n_sc = 0
            flam_tot = 0
            if raw_cur > 0:
                ord_buf = np.empty(raw_cur, dtype=np.int32)
                for render_mode in range(2):
                    if render_mode == 0:
                        r_bi = pb_raw_bi
                        r_tk = pb_raw_tk
                        r_lid = pb_raw_lid
                        r_orig = pb_raw_orig
                        o_bi = out_pb_bi
                        o_tk = out_pb_tk
                        o_ev = out_pb_ev
                        o_fl = out_pb_fl
                    else:
                        r_bi = sc_raw_bi
                        r_tk = sc_raw_tk
                        r_lid = sc_raw_lid
                        r_orig = sc_raw_orig
                        o_bi = out_sc_bi
                        o_tk = out_sc_tk
                        o_ev = out_sc_ev
                        o_fl = out_sc_fl

                    for k in range(raw_cur):
                        ord_buf[k] = k

                    if raw_cur > 1:
                        start = raw_cur // 2 - 1
                        while start >= 0:
                            root = start
                            while True:
                                child = 2 * root + 1
                                if child >= raw_cur:
                                    break
                                a = ord_buf[child]
                                if child + 1 < raw_cur:
                                    b = ord_buf[child + 1]
                                    b_gt_a = False
                                    if r_bi[b] != r_bi[a]:
                                        b_gt_a = r_bi[b] > r_bi[a]
                                    elif r_tk[b] != r_tk[a]:
                                        b_gt_a = r_tk[b] > r_tk[a]
                                    elif r_lid[b] != r_lid[a]:
                                        b_gt_a = r_lid[b] > r_lid[a]
                                    else:
                                        b_gt_a = r_orig[b] > r_orig[a]
                                    if b_gt_a:
                                        child += 1
                                        a = b
                                r = ord_buf[root]
                                a_gt_r = False
                                if r_bi[a] != r_bi[r]:
                                    a_gt_r = r_bi[a] > r_bi[r]
                                elif r_tk[a] != r_tk[r]:
                                    a_gt_r = r_tk[a] > r_tk[r]
                                elif r_lid[a] != r_lid[r]:
                                    a_gt_r = r_lid[a] > r_lid[r]
                                else:
                                    a_gt_r = r_orig[a] > r_orig[r]
                                if a_gt_r:
                                    ord_buf[root] = a
                                    ord_buf[child] = r
                                    root = child
                                else:
                                    break
                            start -= 1

                        end = raw_cur - 1
                        while end > 0:
                            tmp = ord_buf[end]
                            ord_buf[end] = ord_buf[0]
                            ord_buf[0] = tmp
                            root = 0
                            while True:
                                child = 2 * root + 1
                                if child >= end:
                                    break
                                a = ord_buf[child]
                                if child + 1 < end:
                                    b = ord_buf[child + 1]
                                    b_gt_a = False
                                    if r_bi[b] != r_bi[a]:
                                        b_gt_a = r_bi[b] > r_bi[a]
                                    elif r_tk[b] != r_tk[a]:
                                        b_gt_a = r_tk[b] > r_tk[a]
                                    elif r_lid[b] != r_lid[a]:
                                        b_gt_a = r_lid[b] > r_lid[a]
                                    else:
                                        b_gt_a = r_orig[b] > r_orig[a]
                                    if b_gt_a:
                                        child += 1
                                        a = b
                                r = ord_buf[root]
                                a_gt_r = False
                                if r_bi[a] != r_bi[r]:
                                    a_gt_r = r_bi[a] > r_bi[r]
                                elif r_tk[a] != r_tk[r]:
                                    a_gt_r = r_tk[a] > r_tk[r]
                                elif r_lid[a] != r_lid[r]:
                                    a_gt_r = r_lid[a] > r_lid[r]
                                else:
                                    a_gt_r = r_orig[a] > r_orig[r]
                                if a_gt_r:
                                    ord_buf[root] = a
                                    ord_buf[child] = r
                                    root = child
                                else:
                                    break
                            end -= 1

                    out_n = 0
                    flam_pass = 0
                    ri = 0
                    while ri < raw_cur:
                        oi = ord_buf[ri]
                        cur_bi = r_bi[oi]
                        cur_tk = r_tk[oi]
                        cur_lid = r_lid[oi]
                        rj = ri + 1
                        while rj < raw_cur:
                            oj = ord_buf[rj]
                            if (
                                r_bi[oj] == cur_bi
                                and r_tk[oj] == cur_tk
                                and r_lid[oj] == cur_lid
                            ):
                                rj += 1
                            else:
                                break
                        best_ev = r_orig[oi]
                        best_c = ev_confs[best_ev]
                        best_t = ev_times[best_ev]
                        for rk in range(ri + 1, rj):
                            ek = r_orig[ord_buf[rk]]
                            ck = ev_confs[ek]
                            tk_s = ev_times[ek]
                            if ck > best_c or (ck == best_c and (-tk_s) > (-best_t)):
                                best_ev = ek
                                best_c = ck
                                best_t = tk_s
                        is_flam = np.uint8(0)
                        if annotate_flam and (rj - ri) > 1:
                            fl_lo_ms = flam_min_ms if flam_min_ms > 1e-3 else 1e-3
                            for rk in range(ri, rj):
                                dt_ms = (
                                    math.fabs(ev_times[r_orig[ord_buf[rk]]] - best_t) * 1000.0
                                )
                                lo_ok = dt_ms >= fl_lo_ms if flam_min_ms > 0.0 else dt_ms > 1e-3
                                if lo_ok and dt_ms < flam_window_ms:
                                    is_flam = np.uint8(1)
                                    break
                        if is_flam != 0:
                            flam_pass += 1
                        o_bi[out_n] = cur_bi
                        o_tk[out_n] = cur_tk
                        o_ev[out_n] = best_ev
                        o_fl[out_n] = is_flam
                        out_n += 1
                        ri = rj

                    if render_mode == 0:
                        n_pb = out_n
                        flam_tot = flam_pass
                    else:
                        n_sc = out_n

            out_diag = np.empty(8, dtype=np.float64)
            out_diag[0] = debias_ticks
            out_diag[1] = debias_ms
            out_diag[2] = 0.0 if sw_mode == 3 else float(sw_mode)
            out_diag[3] = sw_pb_ratio
            out_diag[4] = sw8_feel_ratio
            out_diag[5] = float(sw_n_off)
            out_diag[6] = sw_er
            out_diag[7] = sw_e50

            return (
                out_beat_states[:total_beats],
                out_pb_bi[:n_pb],
                out_pb_tk[:n_pb],
                out_pb_ev[:n_pb],
                out_pb_fl[:n_pb],
                out_sc_bi[:n_sc],
                out_sc_tk[:n_sc],
                out_sc_ev[:n_sc],
                out_sc_fl[:n_sc],
                np.array([flam_tot], dtype=np.int32),
                out_diag,
            )

        _KERNEL = _nb_quantize_song_core
        return _KERNEL


def has_numba_kernels() -> bool:
    """Return True if optional `numba` JIT kernels compiled cleanly."""
    return _ensure_kernel() is not None


def warmup_numba() -> bool:
    """Compile/load cached Numba quantization kernel and trigger dummy specialization."""
    fn = _ensure_kernel()
    if fn is None:
        return False
    try:
        out = numba_quantize_song_core(
            np.array([0.0], dtype=np.float64),
            np.array([2.0], dtype=np.float64),
            np.array([4], dtype=np.int32),
            np.array([4], dtype=np.int32),
            np.array([0.0, 0.5], dtype=np.float64),
            np.array([0, 1], dtype=np.int32),
            np.array([0.9, 0.9], dtype=np.float64),
            np.ones(2, dtype=np.uint8),
            2,
            4,
            True,
            True,
            True,
            True,
            True,
            True,
            18.0,
            20.0,
            35.0,
            0.8,
            48.0,
            0.22,
            0.20,
            48.0,
            20.0,
            0.15,
            2.0,
            28.0,
            60.0,
        )
        if out is None:
            return False
    except Exception:
        return False
    return True


def numba_quantize_song_core(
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
) -> (
    tuple[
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
    ]
    | None
):
    """Run symbolic quantization core via lazy Numba `@njit(cache=True)`, or return None."""
    fn = _ensure_kernel()
    if fn is None:
        return None
    n_events = int(len(ev_times))
    bs = np.ascontiguousarray(bar_starts, dtype=np.float64)
    be = np.ascontiguousarray(bar_ends, dtype=np.float64)
    bn = np.ascontiguousarray(bar_nums, dtype=np.int32)
    bd = np.ascontiguousarray(bar_dens, dtype=np.int32)
    et = np.ascontiguousarray(ev_times if n_events else np.zeros(1), dtype=np.float64)
    el = np.ascontiguousarray(ev_label_ids if n_events else np.zeros(1), dtype=np.int32)
    ec = np.ascontiguousarray(ev_confs if n_events else np.zeros(1), dtype=np.float64)
    lfe = np.ascontiguousarray(
        label_flam_eligible if len(label_flam_eligible) else np.zeros(1),
        dtype=np.uint8,
    )
    return fn(
        bs,
        be,
        bn,
        bd,
        et,
        el,
        ec,
        lfe,
        n_events,
        int(n_labels),
        int(max_beats),
        bool(debias_quarter_offset),
        bool(metrical_hierarchy_prior),
        bool(detect_swing8),
        bool(detect_swing16),
        bool(song_subdivision_prior),
        bool(annotate_flam),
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
    )
