"""Physics-aware Viterbi beat-grid symbolic rhythm quantizer (`rhythmquant`)."""
from __future__ import annotations

import math
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ._native import STATE_NAMES, native_quantize_song_core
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

FINE_SUBDIVISION_STATES: frozenset[str] = frozenset({'S32', 'E32', 'C32', 'T16', 'C8T', 'E8T'})
_S32_ADJ_SUPPORT_TOL_TICKS: float = 105.0
_SINGLE_S32_UNSUP_PEN: float = 0.22
_T8_DOM_S32_UNSUP_PEN: float = 0.25
_FINE_UNSUP_PEN: float = 0.12
_SW16_FINE_EXTRA_PEN: float = 0.06
_T8_SPARSE_PEN: float = 0.04
_T8_S32_DOM_TRANS: float = 0.10


@dataclass(slots=True)
class _OnsetCluster:
    """Simultaneous events grouped at a single physical onset within a bar."""

    raw_tick: float
    weight: float
    events: list[Event]
    labels: frozenset[str]


@dataclass(frozen=True, slots=True)
class _BeatTemplate:
    """Candidate grid template for a single rhythmic beat."""

    name: str
    playback_points: tuple[int, ...]
    score_points: tuple[int, ...]
    min_step_ticks: int
    base_penalty: float


@dataclass(frozen=True, slots=True)
class _BeatMeta:
    """Indexable beat span and allowed grid state templates."""

    bar_idx: int
    tick_offset: int
    unit: int
    meter_group: str
    states: tuple[_BeatTemplate, ...]


def _phys_step_penalty(step_ms: float) -> float:
    return 0.10 * (max(0.0, 90.0 - step_ms) / 35.0) ** 1.5


def _metrical_ms(grid_tick: int, unit: int) -> float:
    if unit == 720:
        if grid_tick % 720 == 0:
            return 0.0
        if grid_tick % 240 == 0:
            return 1.5
        if grid_tick % 120 == 0:
            return 3.0
        return 5.0
    if grid_tick % 480 == 0:
        return 0.0
    if grid_tick % 240 == 0:
        return 1.5
    if grid_tick % 120 == 0 or grid_tick % 160 == 0:
        return 3.0
    return 5.0


def _map_events_to_bars(
    events: Sequence[Event], bars: Sequence[BarSpan]
) -> list[list[tuple[Event, float]]]:
    n_bars = len(bars)
    starts = np.asarray([float(b.start_seconds) for b in bars], dtype=np.float64)
    per_bar: list[list[tuple[Event, float]]] = [[] for _ in range(n_bars)]
    for ev in events:
        t = float(ev.time_seconds)
        bi = int(np.searchsorted(starts, t, side='right') - 1)
        bi = max(0, min(n_bars - 1, bi))
        bar = bars[bi]
        bd = float(bar.duration_ticks)
        rt = (t - float(bar.start_seconds)) / max(bar.duration_seconds, 1e-6) * bd
        per_bar[bi].append((ev, max(0.0, min(bd, rt))))
    return per_bar


def _cluster_bar_events(
    per_bar: list[list[tuple[Event, float]]], tol_ticks: float
) -> list[list[_OnsetCluster]]:
    out: list[list[_OnsetCluster]] = [[] for _ in range(len(per_bar))]
    for bi, items in enumerate(per_bar):
        if not items:
            continue
        sorted_items = sorted(items, key=lambda x: (x[1], float(x[0].time_seconds)))
        groups: list[list[tuple[Event, float]]] = [[sorted_items[0]]]
        for ev, rt in sorted_items[1:]:
            prev_ev, prev_rt = groups[-1][-1]
            if (
                abs(rt - prev_rt) <= tol_ticks
                or abs(float(ev.time_seconds) - float(prev_ev.time_seconds)) <= 1e-6
            ):
                groups[-1].append((ev, rt))
            else:
                groups.append([(ev, rt)])

        for grp in groups:
            ws = [max(0.05, float(ev.confidence)) for ev, _ in grp]
            rt_mean = sum(rt * w for (_ev, rt), w in zip(grp, ws, strict=True)) / sum(ws)
            out[bi].append(
                _OnsetCluster(
                    raw_tick=rt_mean,
                    weight=max(float(ev.confidence) for ev, _ in grp),
                    events=[ev for ev, _ in grp],
                    labels=frozenset(ev.label for ev, _ in grp),
                )
            )
    return out


def _estimate_quarter_debias_clusters(
    clusters_pb: Sequence[Sequence[_OnsetCluster]],
    bars: Sequence[BarSpan],
    *,
    max_debias_ms: float = 15.0,
    max_debias_ticks: float = 25.0,
) -> tuple[float, float]:
    res_ticks: list[float] = []
    ms_per_ticks: list[float] = []
    for bar, cls in zip(bars, clusters_pb, strict=True):
        if int(bar.denominator) != 4:
            continue
        ms_per_ticks.append(bar.ms_per_tick)
        for cl in cls:
            rem = cl.raw_tick % TPQ
            dt = rem - TPQ if rem > TPQ / 2.0 else rem
            if abs(dt) <= 45.0:
                res_ticks.append(dt)
    if len(res_ticks) < 20 or not ms_per_ticks:
        return 0.0, 0.0
    med_tick = float(np.median(res_ticks))
    med_ms_pt = float(np.median(ms_per_ticks))
    max_ticks_by_ms = max_debias_ms / max(med_ms_pt, 1e-6)
    lim = min(max_debias_ticks, max_ticks_by_ms)
    shift_ticks = float(np.clip(med_tick, -lim, lim))
    return shift_ticks, shift_ticks * med_ms_pt


def _apply_debias(
    clusters_pb: list[list[_OnsetCluster]],
    bar_durs_ticks: Sequence[int],
    shift_ticks: float,
) -> list[list[_OnsetCluster]]:
    if abs(shift_ticks) < 1e-6:
        return clusters_pb
    n_bars = len(clusters_pb)
    out: list[list[_OnsetCluster]] = [[] for _ in range(n_bars)]
    for bi, cls in enumerate(clusters_pb):
        bd = float(bar_durs_ticks[bi])
        for cl in cls:
            rt = cl.raw_tick - shift_ticks
            dst = bi
            if rt < 0.0:
                if bi > 0:
                    dst = bi - 1
                    rt = float(bar_durs_ticks[dst]) + rt
                else:
                    rt = 0.0
            elif rt >= bd:
                if bi + 1 < n_bars:
                    dst = bi + 1
                    rt = rt - bd
                else:
                    rt = bd
            out[dst].append(
                _OnsetCluster(
                    raw_tick=max(0.0, rt),
                    weight=cl.weight,
                    events=cl.events,
                    labels=cl.labels,
                )
            )
    return out


def _detect_feel_clusters(
    clusters_pb: list[list[_OnsetCluster]],
    bars: Sequence[BarSpan],
    *,
    detect_swing8: bool = True,
    detect_swing16: bool = True,
    max_debias_ms: float = 15.0,
    max_debias_ticks: float = 25.0,
) -> tuple[SwingInfo, bool]:
    if not detect_swing8 and not detect_swing16:
        return SwingInfo(), False
    shift_ticks, _ = _estimate_quarter_debias_clusters(
        clusters_pb,
        bars,
        max_debias_ms=max_debias_ms,
        max_debias_ticks=max_debias_ticks,
    )
    bar_durs_ticks = [b.duration_ticks for b in bars]
    adj_pb = _apply_debias(clusters_pb, bar_durs_ticks, shift_ticks)

    off8: list[float] = []
    eighth_mid: list[float] = []
    off16: list[float] = []
    first16 = 0
    trip1 = 0
    off16_hi = 0
    for bar, cls in zip(bars, adj_pb, strict=True):
        if int(bar.denominator) != 4:
            continue
        for cl in cls:
            u4 = (cl.raw_tick % TPQ) / float(TPQ)
            if 0.38 <= u4 <= 0.78:
                off8.append(u4)
                if u4 <= 0.62:
                    eighth_mid.append(u4)
            if 0.18 <= u4 <= 0.32:
                first16 += 1
            if 0.28 <= u4 <= 0.38:
                trip1 += 1
            u8 = (cl.raw_tick % 240.0) / 240.0
            if 0.35 <= u8 <= 0.80:
                off16.append(u8)
                if u4 >= 0.68:
                    off16_hi += 1

    if detect_swing8 and len(off8) >= 40 and first16 <= 0.20 * len(off8):
        arr8 = np.asarray(off8, dtype=np.float64)
        r_hat = float(np.median(arr8))
        mad8 = float(np.median(np.abs(arr8 - r_hat)))
        e50_8 = float(np.median(np.abs(arr8 - 0.50)))
        inl8_mask = np.abs(arr8 - r_hat) <= 0.06
        inl8 = float(np.mean(inl8_mask))
        inl50 = float(np.mean(np.abs(arr8 - 0.50) <= 0.06))
        if (
            0.57 <= r_hat <= 0.74
            and mad8 <= 0.040
            and mad8 + 0.035 < e50_8
            and inl8 >= 0.60
            and inl8 > inl50 + 0.25
        ):
            if trip1 <= 0.22 * len(off8):
                r8_ref = float(np.clip(float(np.median(arr8[inl8_mask])), 0.57, 0.74))
                return (
                    SwingInfo(
                        mode='SW8',
                        playback_ratio=r8_ref,
                        swing8_feel_ratio=round(r8_ref, 4),
                        n_offbeats=len(off8),
                        residual_error=round(mad8, 4),
                        straight_error=round(e50_8, 4),
                    ),
                    False,
                )
            if 0.61 <= r_hat <= 0.74:
                return SwingInfo(), True

    if (
        detect_swing16
        and len(eighth_mid) >= 15
        and len(eighth_mid) >= 0.45 * len(off8)
        and abs(float(np.median(eighth_mid)) - 0.50) <= 0.04
        and len(off16) >= 40
        and off16_hi >= 0.20 * len(off16)
    ):
        arr16 = np.asarray(off16, dtype=np.float64)
        r_hat16 = float(np.median(arr16))
        mad16 = float(np.median(np.abs(arr16 - r_hat16)))
        e50_16 = float(np.median(np.abs(arr16 - 0.50)))
        inl16_mask = np.abs(arr16 - r_hat16) <= 0.06
        inl16 = float(np.mean(inl16_mask))
        inl50_16 = float(np.mean(np.abs(arr16 - 0.50) <= 0.06))
        if (
            0.58 <= r_hat16 <= 0.74
            and mad16 <= 0.055
            and mad16 + 0.040 < e50_16
            and inl16 >= 0.50
            and inl16 > inl50_16 + 0.25
        ):
            r16_ref = float(np.clip(float(np.median(arr16[inl16_mask])), 0.58, 0.74))
            return (
                SwingInfo(
                    mode='SW16',
                    playback_ratio=r16_ref,
                    swing8_feel_ratio=None,
                    n_offbeats=len(off16),
                    residual_error=round(mad16, 4),
                    straight_error=round(e50_16, 4),
                ),
                False,
            )

    return SwingInfo(), False


def _detect_swing_clusters(
    clusters_pb: list[list[_OnsetCluster]],
    bars: Sequence[BarSpan],
    *,
    detect_swing8: bool = True,
    detect_swing16: bool = True,
    max_debias_ms: float = 15.0,
    max_debias_ticks: float = 25.0,
) -> SwingInfo:
    swing_info, _t8_dominant = _detect_feel_clusters(
        clusters_pb,
        bars,
        detect_swing8=detect_swing8,
        detect_swing16=detect_swing16,
        max_debias_ms=max_debias_ms,
        max_debias_ticks=max_debias_ticks,
    )
    return swing_info


def estimate_quarter_debias(
    events: Sequence[Event],
    bars: Sequence[BarSpan],
    *,
    cluster_tolerance_ticks: float = 10.0,
    max_debias_ms: float = 15.0,
    max_debias_ticks: float = 25.0,
) -> tuple[float, float]:
    """Estimate song-wide systematic quarter-beat offset `(debias_ticks, debias_ms)`."""
    if not bars:
        raise ValueError('bars must be non-empty')
    per_bar = _map_events_to_bars(events, bars)
    clusters_pb = _cluster_bar_events(per_bar, cluster_tolerance_ticks)
    return _estimate_quarter_debias_clusters(
        clusters_pb, bars, max_debias_ms=max_debias_ms, max_debias_ticks=max_debias_ticks
    )


def detect_swing(
    events: Sequence[Event],
    bars: Sequence[BarSpan],
    *,
    cluster_tolerance_ticks: float = 10.0,
    detect_swing8: bool = True,
    detect_swing16: bool = True,
    max_debias_ms: float = 15.0,
    max_debias_ticks: float = 25.0,
) -> SwingInfo:
    """Detect tight 8th-note swing (`SW8`) or 16th-note swing (`SW16`)."""
    if not bars:
        raise ValueError('bars must be non-empty')
    per_bar = _map_events_to_bars(events, bars)
    clusters_pb = _cluster_bar_events(per_bar, cluster_tolerance_ticks)
    return _detect_swing_clusters(
        clusters_pb,
        bars,
        detect_swing8=detect_swing8,
        detect_swing16=detect_swing16,
        max_debias_ms=max_debias_ms,
        max_debias_ticks=max_debias_ticks,
    )


def _bar_unit_and_group(bar: BarSpan) -> tuple[int, str]:
    num, den = int(bar.numerator), int(bar.denominator)
    if den == 8 and (num % 3 == 0):
        return 720, 'C8'
    if den == 8:
        return 240, 'E8'
    return 480, 'Q4'


def _build_beat_templates(
    mgrp: str,
    b_len: int,
    *,
    sw_mode: str,
    sw16_tk: int,
    sw8_tk: int = 320,
    t8_dominant: bool = False,
) -> tuple[_BeatTemplate, ...]:
    if mgrp == 'C8':
        c16 = tuple(range(0, b_len + 1, 120))
        c32 = tuple(range(0, b_len + 1, 60))
        c8t = tuple(range(0, b_len + 1, 80))
        return (
            _BeatTemplate('C16', c16, c16, 120, 0.0),
            _BeatTemplate('C32', c32, c32, 60, 0.075),
            _BeatTemplate('C8T', c8t, c8t, 80, 0.115),
        )
    if mgrp == 'E8':
        e16 = tuple(range(0, b_len + 1, 120))
        e32 = tuple(range(0, b_len + 1, 60))
        e8t = tuple(sorted({0, 80, 160, b_len} & set(range(0, b_len + 1))))
        return (
            _BeatTemplate('E16', e16, e16, 120, 0.0),
            _BeatTemplate('E32', e32, e32, 60, 0.075),
            _BeatTemplate('E8T', e8t, e8t, 80, 0.115),
        )
    s16 = (0, 120, 240, 360, 480)
    t8 = (0, 160, 320, 480)
    s32 = (0, 60, 120, 180, 240, 300, 360, 420, 480)
    t16 = (0, 80, 160, 240, 320, 400, 480)
    s16_pen = 0.015 if (sw_mode in ('SW8', 'SW16') or t8_dominant) else 0.0
    t8_pen = 0.0 if t8_dominant else 0.020
    sw16_extra = _SW16_FINE_EXTRA_PEN if sw_mode == 'SW16' else 0.0
    states = [
        _BeatTemplate('S16', s16, s16, 120, s16_pen),
        _BeatTemplate('T8', t8, t8, 160, t8_pen),
        _BeatTemplate('S32', s32, s32, 60, 0.075 + sw16_extra),
        _BeatTemplate('T16', t16, t16, 80, 0.115 + sw16_extra),
    ]
    if sw_mode == 'SW16':
        states.append(
            _BeatTemplate(
                'SW16',
                (0, sw16_tk, 240, 240 + sw16_tk, 480),
                s16,
                min(sw16_tk, 240 - sw16_tk),
                0.0,
            )
        )
    elif sw_mode == 'SW8':
        states.append(
            _BeatTemplate(
                'SW8',
                (0, sw8_tk, 480),
                (0, 240, 480),
                min(sw8_tk, 480 - sw8_tk),
                0.0,
            )
        )
    return tuple(states)


def _assign_beat_clusters(
    b_cls: list[tuple[_OnsetCluster, float]],
    st: _BeatTemplate,
    bm: _BeatMeta,
    mpt: float,
    next_beat_cls: Sequence[tuple[_OnsetCluster, float]],
    cfg: QuantizeConfig,
    *,
    exclude_end: bool = False,
) -> tuple[float, list[int]]:
    """Assign sorted beat clusters onto a beat template via monotonic IOI-aware DP."""
    k_n = len(b_cls)
    if k_n == 0:
        return 0.0, []

    pts = st.playback_points
    s_pts = st.score_points
    m_n = len(pts) - 1 if (exclude_end and len(pts) >= 2) else len(pts)
    flam_elig = cfg.flam_eligible_labels
    dp_fcap = min(cfg.flam_window_ms, 0.90 * 60.0 * mpt) if mpt > 0.0 else cfg.flam_window_ms
    mpt_safe = mpt if mpt > 1e-6 else 1e-6
    eff_ms_scale = 0.5 * (mpt / 500.0) + 0.5 * (1.0 / 480.0)
    hinge_t = 0.5 * (65.0 / mpt_safe) + 0.5 * 62.4
    excess_scale = eff_ms_scale * eff_ms_scale * 100.0

    node = [[0.0] * m_n for _ in range(k_n)]
    for k, (cl, rt_loc) in enumerate(b_cls):
        for j in range(m_n):
            met_ms = _metrical_ms(s_pts[j], bm.unit) if cfg.metrical_hierarchy_prior else 0.0
            raw_err_t = abs(pts[j] - rt_loc)
            over_t = raw_err_t - hinge_t
            excess = (over_t * over_t) * excess_scale if over_t > 0.0 else 0.0
            cost = (raw_err_t * eff_ms_scale + met_ms / 500.0 + excess) * cl.weight
            if j == m_n - 1 and pts[j] == bm.unit and next_beat_cls:
                add_same = False
                add_cross = False
                for n_pos, (n_cl, n_rt) in enumerate(next_beat_cls):
                    if n_rt > 75.0:
                        break
                    dt_b_ms = (bm.unit + n_rt - rt_loc) * mpt
                    shared = cl.labels & n_cl.labels
                    if shared:
                        if dt_b_ms >= cfg.collision_sep_ms:
                            iso_bnd = (
                                k == k_n - 1
                                and n_pos == 0
                                and all(
                                    (rt_loc - b_cls[o][1]) > 160.0
                                    for o in range(k)
                                    if (b_cls[o][0].labels & shared)
                                )
                            )
                            is_fl = (
                                cfg.annotate_flam
                                and iso_bnd
                                and cfg.flam_min_ms <= dt_b_ms <= dp_fcap
                                and (flam_elig is None or bool(shared & flam_elig))
                            )
                            if not is_fl:
                                add_same = True
                    elif dt_b_ms >= cfg.cross_label_collision_sep_ms:
                        add_cross = True
                if add_same:
                    cost += cfg.collision_penalty
                elif add_cross:
                    cost += cfg.cross_label_collision_penalty
            node[k][j] = cost

    dp = [[float('inf')] * m_n for _ in range(k_n)]
    bp = [[0] * m_n for _ in range(k_n)]
    for j in range(m_n):
        dp[0][j] = node[0][j]

    ioi_w = cfg.ioi_regularization_weight
    for k in range(1, k_n):
        cl_p, rt_p = b_cls[k - 1]
        cl_c, rt_c = b_cls[k]
        shared = cl_p.labels & cl_c.labels
        dt_raw = rt_c - rt_p
        dt_ms = abs(dt_raw) * mpt
        iso_pair = bool(shared) and all(
            abs(b_cls[o][1] - rt_p) > 160.0 and abs(b_cls[o][1] - rt_c) > 160.0
            for o in range(k_n)
            if o not in (k - 1, k) and (b_cls[o][0].labels & shared)
        )
        w_pair = min(cl_p.weight, cl_c.weight)
        for j in range(m_n):
            best_val = float('inf')
            best_jp = 0
            for jp in range(j + 1):
                val = dp[k - 1][jp] + node[k][j]
                if jp == j:
                    if shared:
                        if dt_ms >= cfg.collision_sep_ms:
                            is_fl = (
                                cfg.annotate_flam
                                and iso_pair
                                and (s_pts[j] % 240 == 0)
                                and cfg.flam_min_ms <= dt_ms <= dp_fcap
                                and (flam_elig is None or bool(shared & flam_elig))
                            )
                            if not is_fl:
                                val += cfg.collision_penalty
                    elif dt_ms >= cfg.cross_label_collision_sep_ms:
                        val += cfg.cross_label_collision_penalty
                elif ioi_w > 0.0:
                    val += ioi_w * abs((pts[j] - pts[jp]) - dt_raw) * eff_ms_scale * w_pair
                if val < best_val:
                    best_val = val
                    best_jp = jp
            dp[k][j] = best_val
            bp[k][j] = best_jp

    best_end = min(range(m_n), key=lambda j: dp[k_n - 1][j])
    s_idx = [0] * k_n
    cur_j = best_end
    for k in range(k_n - 1, -1, -1):
        s_idx[k] = cur_j
        cur_j = bp[k][cur_j]
    return dp[k_n - 1][best_end], s_idx


def quantize_song(
    events: Sequence[Event],
    bars: Sequence[BarSpan],
    config: QuantizeConfig | None = None,
) -> QuantizeResult:
    """Symbolically quantize continuous events across metrical bars into playback & score grids."""
    if not bars:
        raise ValueError('bars must contain at least one BarSpan')

    cfg = config or QuantizeConfig()
    n_bars = len(bars)
    bar_durs_ticks = [b.duration_ticks for b in bars]
    bar_starts_ticks = [0]
    for bd in bar_durs_ticks:
        bar_starts_ticks.append(bar_starts_ticks[-1] + bd)

    accel = _try_accelerated_quantize(bars, events, cfg, bar_durs_ticks, bar_starts_ticks)
    if accel is not None:
        return accel

    bar_ms_per_tick = [b.ms_per_tick for b in bars]

    per_bar = _map_events_to_bars(events, bars)
    clusters_pb = _cluster_bar_events(per_bar, cfg.cluster_tolerance_ticks)

    swing_info, t8_dominant = (
        _detect_feel_clusters(
            clusters_pb,
            bars,
            detect_swing8=cfg.detect_swing8,
            detect_swing16=cfg.detect_swing16,
            max_debias_ms=cfg.max_debias_ms,
            max_debias_ticks=cfg.max_debias_ticks,
        )
        if (cfg.detect_swing8 or cfg.detect_swing16)
        else (SwingInfo(), False)
    )

    debias_ticks = 0.0
    debias_ms = 0.0
    if cfg.debias_quarter_offset:
        debias_ticks, debias_ms = _estimate_quarter_debias_clusters(
            clusters_pb,
            bars,
            max_debias_ms=cfg.max_debias_ms,
            max_debias_ticks=cfg.max_debias_ticks,
        )
        clusters_pb = _apply_debias(clusters_pb, bar_durs_ticks, debias_ticks)

    sw_mode = swing_info.mode
    sw16_tk = (
        int(round(240.0 * float(swing_info.playback_ratio)))
        if (sw_mode == 'SW16' and swing_info.playback_ratio is not None)
        else 144
    )
    sw8_tk = (
        int(round(480.0 * float(swing_info.playback_ratio)))
        if (sw_mode == 'SW8' and swing_info.playback_ratio is not None)
        else 320
    )

    beats_meta: list[_BeatMeta] = []
    beat_index_of_bar: dict[tuple[int, int], int] = {}
    n_beats_per_bar: list[int] = []
    for bi, bar in enumerate(bars):
        unit, mgrp = _bar_unit_and_group(bar)
        bd = bar_durs_ticks[bi]
        n_beats = max(1, (bd + unit - 1) // unit)
        n_beats_per_bar.append(n_beats)
        for bl in range(n_beats):
            b_len = min(unit, bd - bl * unit)
            states = _build_beat_templates(
                mgrp,
                b_len,
                sw_mode=sw_mode,
                sw16_tk=sw16_tk,
                sw8_tk=sw8_tk,
                t8_dominant=t8_dominant,
            )
            beat_index_of_bar[(bi, bl)] = len(beats_meta)
            beats_meta.append(_BeatMeta(bi, bl * unit, unit, mgrp, states))

    # Precompute earliest near-downbeat and latest cluster positions per beat so late pickups
    # before a populated downbeat or before a later same-beat cluster stay in their source beat.
    first_in_beat: list[float | None] = [None] * len(beats_meta)
    last_in_beat: list[float | None] = [None] * len(beats_meta)
    for bi, bar in enumerate(bars):
        unit, _mgrp = _bar_unit_and_group(bar)
        n_beats = n_beats_per_bar[bi]
        for cl in clusters_pb[bi]:
            rt = cl.raw_tick
            bl = min(n_beats - 1, max(0, int(rt // unit)))
            rt_in = rt - bl * unit
            t_i = beat_index_of_bar[(bi, bl)]
            if rt_in < 30.0:
                cur_first = first_in_beat[t_i]
                if cur_first is None or rt_in < cur_first:
                    first_in_beat[t_i] = rt_in
            cur_last = last_in_beat[t_i]
            if cur_last is None or rt_in > cur_last:
                last_in_beat[t_i] = rt_in

    beat_buckets: list[list[tuple[_OnsetCluster, float]]] = [[] for _ in range(len(beats_meta))]
    for bi, bar in enumerate(bars):
        unit, _mgrp = _bar_unit_and_group(bar)
        bd = bar_durs_ticks[bi]
        n_beats = n_beats_per_bar[bi]
        mpt = bar_ms_per_tick[bi]
        for cl in clusters_pb[bi]:
            rt = cl.raw_tick
            bl = min(n_beats - 1, max(0, int(rt // unit)))
            rt_in = rt - bl * unit
            src_ti = beat_index_of_bar[(bi, bl)]
            if rt_in >= unit - cfg.beat_anticipation_ticks:
                nxt_ti: int | None = None
                shifted = 0.0
                if bl + 1 < n_beats:
                    nxt_ti = beat_index_of_bar[(bi, bl + 1)]
                    shifted = rt_in - unit
                elif bi + 1 < n_bars:
                    nxt_ti = beat_index_of_bar[(bi + 1, 0)]
                    shifted = rt - bd
                if nxt_ti is not None:
                    lib = last_in_beat[src_ti]
                    fib = first_in_beat[nxt_ti]
                    if (lib is not None and (lib - rt_in) * mpt >= cfg.collision_sep_ms) or (
                        fib is not None and (fib - shifted) * mpt >= cfg.collision_sep_ms
                    ):
                        beat_buckets[src_ti].append((cl, rt_in))
                        continue
                    beat_buckets[nxt_ti].append((cl, shifted))
                    continue
            beat_buckets[src_ti].append((cl, rt_in))

    for b_cls in beat_buckets:
        b_cls.sort(key=lambda item: item[1])

    m_beats = len(beats_meta)
    cached_assign: dict[tuple[int, str], tuple[float, list[int]]] = {}
    for t_idx, bm in enumerate(beats_meta):
        b_cls = beat_buckets[t_idx]
        nxt_cls = beat_buckets[t_idx + 1] if t_idx + 1 < m_beats else ()
        k_n = len(b_cls)
        adj_supported: list[bool] | None = None
        if k_n > 0 and bm.meter_group == 'Q4':
            prv_last_loc = (
                beat_buckets[t_idx - 1][-1][1] - beats_meta[t_idx - 1].unit
                if (t_idx > 0 and beat_buckets[t_idx - 1])
                else None
            )
            nxt_first_loc = (
                bm.unit + beat_buckets[t_idx + 1][0][1]
                if (t_idx + 1 < m_beats and beat_buckets[t_idx + 1])
                else None
            )
            adj_supported = []
            for k, (_cl, rt_loc) in enumerate(b_cls):
                d_prev = (
                    (rt_loc - b_cls[k - 1][1])
                    if k > 0
                    else ((rt_loc - prv_last_loc) if prv_last_loc is not None else 1e9)
                )
                d_next = (
                    (b_cls[k + 1][1] - rt_loc)
                    if k + 1 < k_n
                    else ((nxt_first_loc - rt_loc) if nxt_first_loc is not None else 1e9)
                )
                adj_supported.append(min(d_prev, d_next) <= _S32_ADJ_SUPPORT_TOL_TICKS)

        for st in bm.states:
            cost, s_idx = _assign_beat_clusters(
                b_cls,
                st,
                bm,
                bar_ms_per_tick[bm.bar_idx],
                nxt_cls,
                cfg,
                exclude_end=(
                    t_idx == m_beats - 1
                    and bm.tick_offset + st.playback_points[-1] >= bar_durs_ticks[-1]
                ),
            )
            if adj_supported is not None:
                s_pts = st.score_points
                if st.name == 'S32':
                    pen = (
                        _T8_DOM_S32_UNSUP_PEN
                        if t8_dominant
                        else (_SINGLE_S32_UNSUP_PEN if k_n == 1 else _FINE_UNSUP_PEN)
                    )
                    for k, j in enumerate(s_idx):
                        if (s_pts[j] % 120 == 60) and (not adj_supported[k]):
                            cost += pen * b_cls[k][0].weight
                elif st.name == 'T16':
                    for k, j in enumerate(s_idx):
                        if (s_pts[j] % 240 != 0) and (not adj_supported[k]):
                            cost += _FINE_UNSUP_PEN * b_cls[k][0].weight
                elif (
                    st.name == 'T8'
                    and (not t8_dominant)
                    and sw_mode != 'SW8'
                    and k_n <= 2
                    and any(s_pts[j] in (160, 320) for j in s_idx)
                ):
                    cost += _T8_SPARSE_PEN
            cached_assign[(t_idx, st.name)] = (cost, s_idx)

    def _run_dp(eb_bonus: dict[tuple[str, str], float] | None) -> list[str]:
        dp_prev: dict[str, float] = {}
        back: list[dict[str, str]] = []
        for t_idx, bm in enumerate(beats_meta):
            b_cls = beat_buckets[t_idx]
            mpt = bar_ms_per_tick[bm.bar_idx]
            default_primary = (
                'S16'
                if bm.meter_group == 'Q4'
                else ('C16' if bm.meter_group == 'C8' else 'E16')
            )
            if bm.meter_group == 'Q4' and sw_mode in ('SW8', 'SW16'):
                primary = sw_mode
            elif bm.meter_group == 'Q4' and t8_dominant:
                primary = 'T8'
            else:
                primary = default_primary
            emit: dict[str, float] = {}
            for st in bm.states:
                err_col, s_idx_st = cached_assign[(t_idx, st.name)]
                eff_step = st.min_step_ticks
                if st.name == 'S16' and not any(
                    (st.score_points[j] % 240) == 120 for j in s_idx_st
                ):
                    eff_step = 240
                phys_pen = _phys_step_penalty(eff_step * mpt)
                c_pen = st.base_penalty + phys_pen
                eb = eb_bonus.get((bm.meter_group, st.name), 0.0) if eb_bonus is not None else 0.0
                if b_cls:
                    emit[st.name] = err_col + c_pen + eb
                else:
                    base_empty = 0.0 if st.name == primary else c_pen
                    emit[st.name] = base_empty + eb

            if t_idx == 0:
                dp_prev = dict(emit)
                back.append({st.name: st.name for st in bm.states})
            else:
                dp_cur: dict[str, float] = {}
                bp_cur: dict[str, str] = {}
                for st in bm.states:
                    name = st.name
                    best_cost = float('inf')
                    best_prev = ''
                    for pname, pval in dp_prev.items():
                        if pname == name:
                            trans = 0.0
                        elif t8_dominant and (
                            (pname == 'T8' and name == 'S32')
                            or (pname == 'S32' and name == 'T8')
                        ):
                            trans = _T8_S32_DOM_TRANS
                        elif name in FINE_SUBDIVISION_STATES or pname in FINE_SUBDIVISION_STATES:
                            trans = 0.04
                        elif name == 'T8' or pname == 'T8':
                            trans = 0.04
                        elif sw_mode in ('SW8', 'SW16') and (
                            (name == sw_mode and pname == 'S16')
                            or (pname == sw_mode and name == 'S16')
                        ):
                            trans = 0.06
                        else:
                            trans = 0.10
                        c = pval + trans + emit[name]
                        if c < best_cost:
                            best_cost = c
                            best_prev = pname
                    dp_cur[name] = best_cost
                    bp_cur[name] = best_prev
                dp_prev = dp_cur
                back.append(bp_cur)

        cur_name = min(dp_prev, key=dp_prev.get)  # type: ignore[arg-type]
        choices = [''] * m_beats
        for t_idx in range(m_beats - 1, -1, -1):
            choices[t_idx] = cur_name
            cur_name = back[t_idx][cur_name]
        return choices

    state_choices = _run_dp(None)
    if cfg.song_subdivision_prior:
        grp_counts: dict[str, Counter[str]] = defaultdict(Counter)
        grp_totals: Counter[str] = Counter()
        grp_states: dict[str, int] = {}
        for t_idx, bm in enumerate(beats_meta):
            grp_states[bm.meter_group] = len(bm.states)
            if beat_buckets[t_idx]:
                grp_counts[bm.meter_group][state_choices[t_idx]] += 1
                grp_totals[bm.meter_group] += 1
        eb_bonus: dict[tuple[str, str], float] = {}
        for bm in beats_meta:
            n_tot = grp_totals[bm.meter_group]
            n_st = grp_states[bm.meter_group]
            for st in bm.states:
                key = (bm.meter_group, st.name)
                if key not in eb_bonus:
                    p_s = (grp_counts[bm.meter_group][st.name] + cfg.eb_smoothing) / (
                        n_tot + cfg.eb_smoothing * n_st
                    )
                    eb_bonus[key] = -cfg.eb_weight * math.log(p_s)
        state_choices = _run_dp(eb_bonus)

    pb_raw: list[list[tuple[Event, int]]] = [[] for _ in range(n_bars)]
    sc_raw: list[list[tuple[Event, int]]] = [[] for _ in range(n_bars)]
    for t_idx, bm in enumerate(beats_meta):
        chosen_name = state_choices[t_idx]
        st = next(s for s in bm.states if s.name == chosen_name)
        _, snapped_idx = cached_assign[(t_idx, chosen_name)]
        pts = st.playback_points
        s_pts = st.score_points
        bi = bm.bar_idx
        bd = bar_durs_ticks[bi]
        for (cl, _rt_loc), best_j in zip(beat_buckets[t_idx], snapped_idx, strict=True):
            pb_tk = bm.tick_offset + pts[best_j]
            sc_tk = bm.tick_offset + s_pts[best_j]
            if pb_tk >= bd:
                if bi + 1 < n_bars:
                    dst_bi, pb_fin, sc_fin = bi + 1, 0, 0
                else:
                    prev_pb = pts[-2] if len(pts) >= 2 else 0
                    prev_sc = s_pts[-2] if len(s_pts) >= 2 else 0
                    dst_bi, pb_fin, sc_fin = bi, bm.tick_offset + prev_pb, bm.tick_offset + prev_sc
            else:
                dst_bi, pb_fin, sc_fin = bi, max(0, pb_tk), max(0, sc_tk)
            for ev in cl.events:
                pb_raw[dst_bi].append((ev, pb_fin))
                sc_raw[dst_bi].append((ev, sc_fin))

    beat_states_pb = [
        tuple(state_choices[beat_index_of_bar[(bi, bl)]] for bl in range(n_beats_per_bar[bi]))
        for bi in range(n_bars)
    ]

    def _to_bars(raw_lists: list[list[tuple[Event, int]]]) -> tuple[tuple[QuantizedBar, ...], int]:
        out_bars: list[QuantizedBar] = []
        flam_total = 0
        for bi, bar in enumerate(bars):
            bt0 = bar_starts_ticks[bi]
            grouped: dict[tuple[int, str], list[Event]] = defaultdict(list)
            for ev, tk in raw_lists[bi]:
                grouped[(tk, ev.label)].append(ev)

            q_events: list[QuantizedEvent] = []
            for tk, lbl in sorted(grouped):
                grp = grouped[(tk, lbl)]
                primary = max(grp, key=lambda e: (float(e.confidence), -float(e.time_seconds)))
                has_flam = False
                fl_lo_ms = max(1e-3, float(cfg.flam_min_ms))
                if cfg.annotate_flam and len(grp) > 1:
                    t_ref = float(primary.time_seconds)
                    has_flam = any(
                        (
                            (dt_ms >= fl_lo_ms if cfg.flam_min_ms > 0.0 else dt_ms > 1e-3)
                            and dt_ms < cfg.flam_window_ms
                        )
                        for e in grp
                        for dt_ms in (abs(float(e.time_seconds) - t_ref) * 1000.0,)
                    )
                if has_flam:
                    flam_total += 1
                q_events.append(
                    QuantizedEvent(
                        tick=bt0 + tk,
                        bar_tick=tk,
                        label=lbl,
                        duration_ticks=cfg.default_note_duration_ticks,
                        confidence=float(primary.confidence),
                        velocity=int(primary.velocity),
                        flam=has_flam,
                        source_time_seconds=float(primary.time_seconds),
                        event_id=primary.event_id,
                    )
                )

            resolved_idx = bar.bar_index if bar.bar_index is not None else bi
            out_bars.append(
                QuantizedBar(
                    bar_index=int(resolved_idx),
                    start_seconds=float(bar.start_seconds),
                    end_seconds=float(bar.end_seconds),
                    start_tick=bt0,
                    duration_ticks=bar_durs_ticks[bi],
                    numerator=int(bar.numerator),
                    denominator=int(bar.denominator),
                    events=tuple(q_events),
                    beat_states=beat_states_pb[bi],
                )
            )
        return tuple(out_bars), flam_total

    pb_bars, _ = _to_bars(pb_raw)
    sc_bars, _ = _to_bars(sc_raw)
    pb_bars = _resolve_mutually_exclusive_labels(pb_bars, cfg)
    sc_bars = _resolve_mutually_exclusive_labels(sc_bars, cfg)
    playback_bars, flam_count = _apply_flam_constraints(pb_bars, cfg)
    score_bars, _ = _apply_flam_constraints(sc_bars, cfg)
    diagnostics = QuantizeDiagnostics(
        debias_ticks=round(debias_ticks, 4),
        debias_ms=round(debias_ms, 4),
        swing=swing_info,
        state_counts=dict(Counter(state_choices)),
        flam_count=flam_count,
    )
    return QuantizeResult(
        playback_bars=playback_bars,
        score_bars=score_bars,
        diagnostics=diagnostics,
    )


def _collapse_isolated_32nd_flams(
    bars: tuple[QuantizedBar, ...],
    cfg: QuantizeConfig,
) -> tuple[QuantizedBar, ...]:
    """Collapse isolated beat/eighth-anchored split pairs (32nd, triplet, fast 16th) into flams."""
    eligible = cfg.flam_eligible_labels
    if cfg.isolated_flam_max_ms <= 0.0 or eligible is None:
        return bars

    hand_labels = (
        cfg.flam_exclusive_labels if cfg.flam_exclusive_labels is not None else eligible
    )
    hand_ticks: dict[int, list[tuple[int, int, QuantizedEvent]]] = {}
    all_ticks: dict[int, list[tuple[int, int, QuantizedEvent]]] = {}
    for bar_idx, bar in enumerate(bars):
        for ev_idx, ev in enumerate(bar.events):
            abs_tick = bar.start_tick + ev.bar_tick
            all_ticks.setdefault(abs_tick, []).append((bar_idx, ev_idx, ev))
            if ev.label in hand_labels:
                hand_ticks.setdefault(abs_tick, []).append((bar_idx, ev_idx, ev))

    sorted_ticks = sorted(hand_ticks)
    if len(sorted_ticks) < 2:
        return bars
    sorted_all_ticks = sorted(all_ticks)

    promote: dict[tuple[int, int], QuantizedEvent] = {}
    drop: set[tuple[int, int]] = set()
    collapsed_to: dict[int, int] = {}
    for idx in range(len(sorted_ticks) - 1):
        t1 = sorted_ticks[idx]
        t2 = sorted_ticks[idx + 1]
        dt_ticks = t2 - t1
        if dt_ticks not in (60, 80, 120):
            continue
        if len(hand_ticks[t1]) != 1 or len(hand_ticks[t2]) != 1:
            continue

        bar1, idx1, ev1 = hand_ticks[t1][0]
        bar2, idx2, ev2 = hand_ticks[t2][0]
        same_bar = bar1 == bar2
        cross_bar_ok = (bar2 == bar1 + 1) and (ev2.bar_tick == 0)
        if not (same_bar or cross_bar_ok) or ev1.label != ev2.label or ev1.label not in eligible:
            continue
        if (
            ev1.flam
            or ev2.flam
            or (bar1, idx1) in drop
            or (bar1, idx1) in promote
            or (bar2, idx2) in drop
            or (bar2, idx2) in promote
        ):
            continue
        if ev1.source_time_seconds is None or ev2.source_time_seconds is None:
            continue
        a1 = same_bar and (ev1.bar_tick % 240 == 0)
        a2 = ev2.bar_tick % 240 == 0
        if not (a1 or a2):
            continue
        anchor_tick = t1 if a1 else t2

        bar = bars[bar1 if a1 else bar2]
        bar_dur_ms = (float(bar.end_seconds) - float(bar.start_seconds)) * 1000.0
        ms_per_tick = (
            bar_dur_ms / float(bar.duration_ticks)
            if bar.duration_ticks > 0 and bar_dur_ms > 0.0
            else 0.0
        )
        dt_ms = (float(ev2.source_time_seconds) - float(ev1.source_time_seconds)) * 1000.0
        flam_lo = float(cfg.flam_min_ms)
        hi_ms = min(cfg.flam_window_ms, cfg.isolated_flam_max_ms)
        lo_ok = (dt_ms >= flam_lo) if flam_lo > 0.0 else (dt_ms > 0.0)
        if not (lo_ok and dt_ms <= hi_ms):
            continue
        if dt_ticks == 120 and (
            ms_per_tick <= 0.0
            or dt_ms > min(cfg.flam_window_ms, 0.65 * 120.0 * ms_per_tick)
        ):
            continue

        prev_eff = (
            collapsed_to.get(sorted_ticks[idx - 1], sorted_ticks[idx - 1])
            if idx > 0
            else None
        )
        next_tick = sorted_ticks[idx + 2] if idx + 2 < len(sorted_ticks) else None
        if prev_eff is not None and next_tick is not None and next_tick - prev_eff <= 240:
            continue
        if prev_eff is not None:
            if dt_ticks == 120:
                if t1 - prev_eff < 240:
                    prev_evs = hand_ticks[sorted_ticks[idx - 1]]
                    gap_l = anchor_tick - prev_eff
                    if not (
                        t1 - prev_eff >= 120
                        and gap_l >= 120
                        and dt_ms <= min(cfg.flam_window_ms, 0.45 * 120.0 * ms_per_tick)
                        and (
                            cfg.flam_min_hand_neighbor_ms <= 0.0
                            or gap_l * ms_per_tick >= cfg.flam_min_hand_neighbor_ms
                        )
                        and all(pe.label != ev1.label for _, _, pe in prev_evs)
                    ):
                        continue
            else:
                if t1 - prev_eff <= 80:
                    continue
                gap_l = anchor_tick - prev_eff
                if gap_l < 240:
                    prev_evs = hand_ticks[sorted_ticks[idx - 1]]
                    if not (
                        gap_l >= 120
                        and (
                            cfg.flam_min_hand_neighbor_ms <= 0.0
                            or gap_l * ms_per_tick >= cfg.flam_min_hand_neighbor_ms
                        )
                        and all(pe.label != ev1.label for _, _, pe in prev_evs)
                    ):
                        continue
        if next_tick is not None:
            if dt_ticks == 120:
                if next_tick - t2 < 240:
                    nxt_evs = hand_ticks[next_tick]
                    gap_r = next_tick - anchor_tick
                    if not (
                        next_tick - t2 >= 120
                        and gap_r >= 120
                        and dt_ms <= min(cfg.flam_window_ms, 0.45 * 120.0 * ms_per_tick)
                        and (
                            cfg.flam_min_hand_neighbor_ms <= 0.0
                            or gap_r * ms_per_tick >= cfg.flam_min_hand_neighbor_ms
                        )
                        and all(ne.label != ev1.label for _, _, ne in nxt_evs)
                    ):
                        continue
            else:
                if next_tick - t2 <= 80:
                    continue
                gap_r = next_tick - anchor_tick
                if gap_r < 240:
                    nxt_evs = hand_ticks[next_tick]
                    if not (
                        gap_r >= 120
                        and (
                            cfg.flam_min_hand_neighbor_ms <= 0.0
                            or gap_r * ms_per_tick >= cfg.flam_min_hand_neighbor_ms
                        )
                        and all(ne.label != ev1.label for _, _, ne in nxt_evs)
                    ):
                        continue

        pos_before = bisect_left(sorted_all_ticks, t1)
        if pos_before > 0 and t1 - sorted_all_ticks[pos_before - 1] < 120:
            pt_all = sorted_all_ticks[pos_before - 1]
            if pt_all in hand_ticks:
                continue
            prev_ts = [
                float(x[2].source_time_seconds)
                for x in all_ticks[pt_all]
                if x[2].source_time_seconds is not None
            ]
            if not prev_ts or (float(ev1.source_time_seconds) - max(prev_ts)) * 1000.0 < max(
                90.0, 2.0 * dt_ms
            ):
                continue
        pos_after = bisect_right(sorted_all_ticks, t2)
        if pos_after < len(sorted_all_ticks) and sorted_all_ticks[pos_after] - t2 < 120:
            nt_all = sorted_all_ticks[pos_after]
            if nt_all in hand_ticks:
                continue
            next_ts = [
                float(x[2].source_time_seconds)
                for x in all_ticks[nt_all]
                if x[2].source_time_seconds is not None
            ]
            if not next_ts or (min(next_ts) - float(ev2.source_time_seconds)) * 1000.0 < max(
                90.0, 2.0 * dt_ms
            ):
                continue

        if a1:
            anchor, anchor_key, drop_key = ev1, (bar1, idx1), (bar2, idx2)
        else:
            anchor, anchor_key, drop_key = ev2, (bar2, idx2), (bar1, idx1)
        main = ev2 if ev2.confidence >= ev1.confidence else ev1
        promote[anchor_key] = replace(
            anchor,
            confidence=main.confidence,
            velocity=main.velocity,
            source_time_seconds=main.source_time_seconds,
            event_id=main.event_id,
            flam=True,
        )
        drop.add(drop_key)
        collapsed_to[t2 if a1 else t1] = anchor_tick

    if not drop:
        return bars

    touched = {b for b, _ in drop} | {b for b, _ in promote}
    out_bars: list[QuantizedBar] = []
    for bar_idx, bar in enumerate(bars):
        if bar_idx not in touched:
            out_bars.append(bar)
            continue
        new_events: list[QuantizedEvent] = []
        for ev_idx, ev in enumerate(bar.events):
            key = (bar_idx, ev_idx)
            if key in drop:
                continue
            new_events.append(promote.get(key, ev))
        out_bars.append(replace(bar, events=tuple(new_events)))
    return tuple(out_bars)


def _resolve_mutually_exclusive_labels(
    bars: tuple[QuantizedBar, ...],
    cfg: QuantizeConfig,
) -> tuple[QuantizedBar, ...]:
    """Keep one winner per mutually-exclusive instrument group at the same `bar_tick`."""
    groups = cfg.mutually_exclusive_label_groups
    if not groups:
        return bars
    label_to_group: dict[str, tuple[int, int]] = {}
    for grp_idx, group in enumerate(groups):
        for prio_idx, lbl in enumerate(group):
            label_to_group.setdefault(lbl, (grp_idx, prio_idx))
    if not label_to_group:
        return bars

    out_bars: list[QuantizedBar] = []
    changed_any = False
    for bar in bars:
        best_for_slot: dict[tuple[int, int], tuple[int, tuple[float, int, float]]] = {}
        collided = False
        for idx, ev in enumerate(bar.events):
            grp_info = label_to_group.get(ev.label)
            if grp_info is None:
                continue
            key = (ev.bar_tick, grp_info[0])
            rank = (
                float(ev.confidence),
                -grp_info[1],
                -(float(ev.source_time_seconds) if ev.source_time_seconds is not None else 0.0),
            )
            prev = best_for_slot.get(key)
            if prev is None:
                best_for_slot[key] = (idx, rank)
            else:
                collided = True
                if rank > prev[1]:
                    best_for_slot[key] = (idx, rank)
        if not collided:
            out_bars.append(bar)
            continue
        changed_any = True
        winners = {best_idx for best_idx, _ in best_for_slot.values()}
        kept = tuple(
            ev
            for idx, ev in enumerate(bar.events)
            if label_to_group.get(ev.label) is None or idx in winners
        )
        out_bars.append(replace(bar, events=kept))
    return tuple(out_bars) if changed_any else bars


def _apply_flam_constraints(
    bars: tuple[QuantizedBar, ...],
    cfg: QuantizeConfig,
) -> tuple[tuple[QuantizedBar, ...], int]:
    """Filter flams by eligible labels, hand exclusivity, rolls, streams, and speed."""
    if not cfg.annotate_flam:
        return bars, 0
    bars = _collapse_isolated_32nd_flams(bars, cfg)
    if not any(ev.flam for bar in bars for ev in bar.events):
        return bars, 0
    eligible = cfg.flam_eligible_labels
    exclusive = cfg.flam_exclusive_labels

    ticks_by_label: dict[str, list[int]] = defaultdict(list)
    for bar in bars:
        for ev in bar.events:
            ticks_by_label[ev.label].append(bar.start_tick + ev.bar_tick)
    for ts in ticks_by_label.values():
        ts.sort()

    hand_ticks: list[int] = (
        sorted(
            {
                bar.start_tick + ev.bar_tick
                for bar in bars
                for ev in bar.events
                if ev.label in exclusive
            }
        )
        if exclusive is not None
        else []
    )

    def _has_adjacent_fine_same_label(label: str, abs_tick: int) -> bool:
        ts = ticks_by_label.get(label)
        if not ts:
            return False
        pos = bisect_left(ts, abs_tick)
        if pos > 0 and abs_tick - ts[pos - 1] <= 80:
            return True
        nxt = bisect_right(ts, abs_tick)
        return nxt < len(ts) and ts[nxt] - abs_tick <= 80

    def _is_sandwiched_in_16th_stream(label: str, abs_tick: int) -> bool:
        ts = (
            hand_ticks
            if (exclusive is not None and label in exclusive)
            else ticks_by_label.get(label)
        )
        if not ts:
            return False
        pos = bisect_left(ts, abs_tick)
        nxt = bisect_right(ts, abs_tick)
        if pos == 0 or nxt >= len(ts):
            return False
        return ts[nxt] - ts[pos - 1] <= 240

    min_hand_ms = float(cfg.flam_min_hand_neighbor_ms)

    def _has_fast_hand_neighbor(label: str, abs_tick: int, ms_per_tick: float) -> bool:
        if min_hand_ms <= 0.0 or ms_per_tick <= 0.0:
            return False
        ts = (
            hand_ticks
            if (exclusive is not None and label in exclusive)
            else ticks_by_label.get(label)
        )
        if not ts:
            return False
        pos = bisect_left(ts, abs_tick)
        if pos > 0 and (abs_tick - ts[pos - 1]) * ms_per_tick < min_hand_ms:
            return True
        nxt = bisect_right(ts, abs_tick)
        return nxt < len(ts) and (ts[nxt] - abs_tick) * ms_per_tick < min_hand_ms

    flam_total = 0
    out_bars: list[QuantizedBar] = []
    for bar in bars:
        bar_dur_ms = (float(bar.end_seconds) - float(bar.start_seconds)) * 1000.0
        ms_per_tick = (
            bar_dur_ms / float(bar.duration_ticks)
            if bar.duration_ticks > 0 and bar_dur_ms > 0.0
            else 0.0
        )
        excl_by_tick: dict[int, set[str]] = {}
        if exclusive is not None:
            for ev in bar.events:
                if ev.label in exclusive:
                    excl_by_tick.setdefault(ev.bar_tick, set()).add(ev.label)
        changed = False
        new_events: list[QuantizedEvent] = []
        for ev in bar.events:
            keep = ev.flam
            if keep and eligible is not None and ev.label not in eligible:
                keep = False
            if (
                keep
                and exclusive is not None
                and ev.label in exclusive
                and len(excl_by_tick.get(ev.bar_tick, ())) >= 2
            ):
                keep = False
            abs_tick = bar.start_tick + ev.bar_tick
            if keep and _has_adjacent_fine_same_label(ev.label, abs_tick):
                keep = False
            if keep and _is_sandwiched_in_16th_stream(ev.label, abs_tick):
                keep = False
            if keep and _has_fast_hand_neighbor(ev.label, abs_tick, ms_per_tick):
                keep = False
            if keep:
                flam_total += 1
                new_events.append(ev)
            elif ev.flam:
                changed = True
                new_events.append(replace(ev, flam=False))
            else:
                new_events.append(ev)
        out_bars.append(replace(bar, events=tuple(new_events)) if changed else bar)
    return tuple(out_bars), flam_total


def _render_bars_from_arrays(
    bars: Sequence[BarSpan],
    ev_meta: list[tuple[str, float, int, float, str | None]],
    bar_durs_ticks: list[int],
    bar_starts_ticks: list[int],
    beat_states_pb: list[tuple[str, ...]],
    default_dur: int,
    out_bi: np.ndarray,
    out_tk: np.ndarray,
    out_ev: np.ndarray,
    out_fl: np.ndarray,
) -> tuple[QuantizedBar, ...]:
    bi_l = out_bi.tolist()
    tk_l = out_tk.tolist()
    ev_l = out_ev.tolist()
    fl_l = out_fl.tolist()
    n_items = len(bi_l)
    cursor = 0
    out_bars: list[QuantizedBar] = []
    q_event = QuantizedEvent
    q_bar = QuantizedBar

    for bi, bar in enumerate(bars):
        bt0 = bar_starts_ticks[bi]
        q_events: list[QuantizedEvent] = []
        append_ev = q_events.append
        while cursor < n_items and bi_l[cursor] == bi:
            lbl, cf, vel, ts, eid = ev_meta[ev_l[cursor]]
            tk = tk_l[cursor]
            append_ev(
                q_event(
                    bt0 + tk,
                    tk,
                    lbl,
                    default_dur,
                    cf,
                    vel,
                    bool(fl_l[cursor]),
                    ts,
                    eid,
                )
            )
            cursor += 1

        resolved_idx = bar.bar_index if bar.bar_index is not None else bi
        out_bars.append(
            q_bar(
                int(resolved_idx),
                float(bar.start_seconds),
                float(bar.end_seconds),
                bt0,
                bar_durs_ticks[bi],
                int(bar.numerator),
                int(bar.denominator),
                tuple(q_events),
                beat_states_pb[bi],
            )
        )
    return tuple(out_bars)


def _try_accelerated_quantize(
    bars: Sequence[BarSpan],
    events: Sequence[Event],
    cfg: QuantizeConfig,
    bar_durs_ticks: list[int],
    bar_starts_ticks: list[int],
) -> QuantizeResult | None:
    pref = os.environ.get('RHYTHMQUANT_BACKEND', 'auto').strip().lower()
    if pref == 'python':
        return None

    n_bars = len(bars)
    bar_starts_arr = np.empty(n_bars, dtype=np.float64)
    bar_ends_arr = np.empty(n_bars, dtype=np.float64)
    bar_nums_arr = np.empty(n_bars, dtype=np.int32)
    bar_dens_arr = np.empty(n_bars, dtype=np.int32)
    beats_per_bar: list[int] = []
    max_beats = 0
    for bi, bar in enumerate(bars):
        bar_starts_arr[bi] = float(bar.start_seconds)
        bar_ends_arr[bi] = float(bar.end_seconds)
        num = int(bar.numerator)
        den = int(bar.denominator)
        bar_nums_arr[bi] = num
        bar_dens_arr[bi] = den
        unit = 720 if (den == 8 and num % 3 == 0) else (240 if den == 8 else 480)
        nb = max(1, (bar_durs_ticks[bi] + unit - 1) // unit)
        beats_per_bar.append(nb)
        max_beats += nb

    n_events = len(events)
    ev_meta: list[tuple[str, float, int, float, str | None]] = []
    if n_events:
        unique_labels = sorted({e.label for e in events})
        lbl_to_id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        ev_times_arr = np.empty(n_events, dtype=np.float64)
        ev_label_ids_arr = np.empty(n_events, dtype=np.int32)
        ev_confs_arr = np.empty(n_events, dtype=np.float64)
        for ei, ev in enumerate(events):
            lbl = ev.label
            ts = float(ev.time_seconds)
            cf = float(ev.confidence)
            ev_times_arr[ei] = ts
            ev_label_ids_arr[ei] = lbl_to_id[lbl]
            ev_confs_arr[ei] = cf
            ev_meta.append((lbl, cf, int(ev.velocity), ts, ev.event_id))
        n_labels = len(unique_labels)
        elig_set = cfg.flam_eligible_labels
        label_flam_eligible_arr = np.asarray(
            [1 if (elig_set is None or lbl in elig_set) else 0 for lbl in unique_labels],
            dtype=np.uint8,
        )
    else:
        ev_times_arr = np.empty(0, dtype=np.float64)
        ev_label_ids_arr = np.empty(0, dtype=np.int32)
        ev_confs_arr = np.empty(0, dtype=np.float64)
        n_labels = 0
        label_flam_eligible_arr = np.zeros(1, dtype=np.uint8)

    args = (
        bar_starts_arr,
        bar_ends_arr,
        bar_nums_arr,
        bar_dens_arr,
        ev_times_arr,
        ev_label_ids_arr,
        ev_confs_arr,
        label_flam_eligible_arr,
        n_labels,
        max_beats,
        cfg.debias_quarter_offset,
        cfg.metrical_hierarchy_prior,
        cfg.detect_swing8,
        cfg.detect_swing16,
        cfg.song_subdivision_prior,
        cfg.annotate_flam,
        cfg.cluster_tolerance_ticks,
        cfg.beat_anticipation_ticks,
        cfg.collision_sep_ms,
        cfg.collision_penalty,
        cfg.cross_label_collision_sep_ms,
        cfg.cross_label_collision_penalty,
        cfg.ioi_regularization_weight,
        cfg.flam_window_ms,
        cfg.flam_min_ms,
        cfg.eb_weight,
        cfg.eb_smoothing,
        cfg.max_debias_ms,
        cfg.max_debias_ticks,
    )

    core_out = None
    if pref != 'numba':
        core_out = native_quantize_song_core(*args)
    if core_out is None and pref != 'native':
        from ._numba import numba_quantize_song_core

        core_out = numba_quantize_song_core(*args)
    if core_out is None:
        return None

    (
        out_beat_states,
        out_pb_bi,
        out_pb_tk,
        out_pb_ev,
        out_pb_fl,
        out_sc_bi,
        out_sc_tk,
        out_sc_ev,
        out_sc_fl,
        flam_cnt_arr,
        out_diag,
    ) = core_out

    beat_state_names = [STATE_NAMES[sid] for sid in out_beat_states.tolist()]
    beat_states_pb: list[tuple[str, ...]] = []
    b_off = 0
    for nb in beats_per_bar:
        beat_states_pb.append(tuple(beat_state_names[b_off : b_off + nb]))
        b_off += nb

    (
        debias_ticks,
        debias_ms,
        sw_mode,
        sw_pb_ratio,
        sw8_feel_ratio,
        sw_n_off,
        sw_er,
        sw_e50,
    ) = out_diag.tolist()
    default_dur = int(cfg.default_note_duration_ticks)
    pb_bars = _render_bars_from_arrays(
        bars,
        ev_meta,
        bar_durs_ticks,
        bar_starts_ticks,
        beat_states_pb,
        default_dur,
        out_pb_bi,
        out_pb_tk,
        out_pb_ev,
        out_pb_fl,
    )
    pb_bars = _resolve_mutually_exclusive_labels(pb_bars, cfg)
    sw_mode_int = int(sw_mode)
    playback_bars, flam_count = _apply_flam_constraints(pb_bars, cfg)
    if sw_mode_int == 0:
        score_bars = playback_bars
    else:
        sc_bars = _render_bars_from_arrays(
            bars,
            ev_meta,
            bar_durs_ticks,
            bar_starts_ticks,
            beat_states_pb,
            default_dur,
            out_sc_bi,
            out_sc_tk,
            out_sc_ev,
            out_sc_fl,
        )
        sc_bars = _resolve_mutually_exclusive_labels(sc_bars, cfg)
        score_bars, _ = _apply_flam_constraints(sc_bars, cfg)
    swing_info = SwingInfo(
        mode='SW16' if sw_mode_int == 1 else ('SW8' if sw_mode_int == 2 else 'NONE'),
        playback_ratio=None if sw_pb_ratio < 0.0 else float(sw_pb_ratio),
        swing8_feel_ratio=None if sw8_feel_ratio < 0.0 else round(float(sw8_feel_ratio), 4),
        n_offbeats=int(sw_n_off),
        residual_error=None if sw_er < 0.0 else round(float(sw_er), 4),
        straight_error=None if sw_e50 < 0.0 else round(float(sw_e50), 4),
    )
    diagnostics = QuantizeDiagnostics(
        debias_ticks=round(float(debias_ticks), 4),
        debias_ms=round(float(debias_ms), 4),
        swing=swing_info,
        state_counts=dict(Counter(beat_state_names)),
        flam_count=flam_count,
    )
    return QuantizeResult(
        playback_bars=playback_bars,
        score_bars=score_bars,
        diagnostics=diagnostics,
    )
