"""Mass-conserving 2-state Hybrid DNN-HMM right-hand groove continuity decoder."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GrooveHMMConfig:
    """Parameters governing right-hand groove continuity between closed hi-hat and ride."""

    enabled: bool = True
    tau_in: float = 0.004
    tau_bar: float = 0.025
    tau_gap: float = 0.27
    long_gap_seconds: float = 3.0
    long_gap_tau: float = 0.35
    alpha: float = 0.02
    prior_r_boost: float = 1.8

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GrooveHMMConfig:
        """Deserialize configuration from a mapping, filling defaults for omitted fields."""
        return cls(
            enabled=bool(data.get('enabled', True)),
            tau_in=float(data.get('tau_in', 0.004)),
            tau_bar=float(data.get('tau_bar', 0.025)),
            tau_gap=float(data.get('tau_gap', 0.27)),
            long_gap_seconds=float(data.get('long_gap_seconds', 3.0)),
            long_gap_tau=float(data.get('long_gap_tau', 0.35)),
            alpha=float(data.get('alpha', 0.02)),
            prior_r_boost=float(data.get('prior_r_boost', 1.8)),
        )


DEFAULT_GROOVE_HMM_CONFIG = GrooveHMMConfig()


def apply_groove_hmm_to_probs(
    probs: np.ndarray,
    bar_indices: np.ndarray,
    onset_times: np.ndarray,
    candidates: np.ndarray,
    labels: Sequence[str],
    config: GrooveHMMConfig = DEFAULT_GROOVE_HMM_CONFIG,
) -> np.ndarray:
    """Apply exact 2-state Forward-Backward BP across chronological events.

    Redistributes probability mass strictly inside 1-to-1 `(base + H, base + R)` twin pairs
    so marginal probabilities of all non-`{hihat_closed, ride_or_bell}` instruments and
    `P(H) + P(R)` remain strictly invariant.
    """
    p_in = np.asarray(probs, dtype=np.float64)
    n_events = int(p_in.shape[0])
    if (
        not config.enabled
        or n_events <= 1
        or 'hihat_closed' not in labels
        or 'ride_or_bell' not in labels
    ):
        return p_in

    cands = np.asarray(candidates)[: int(p_in.shape[1])]
    n_cands = int(cands.shape[0])
    idx_h = labels.index('hihat_closed')
    idx_r = labels.index('ride_or_bell')
    other_cols = [k for k in range(int(cands.shape[1])) if k not in (idx_h, idx_r)]

    h_map: dict[tuple[int, ...], int] = {}
    r_map: dict[tuple[int, ...], int] = {}
    for ci in range(n_cands):
        is_h = bool(cands[ci, idx_h] > 0.5)
        is_r = bool(cands[ci, idx_r] > 0.5)
        if is_h == is_r:
            continue
        key = tuple(int(cands[ci, k] > 0.5) for k in other_cols)
        if is_h:
            h_map[key] = ci
        else:
            r_map[key] = ci

    common_keys = sorted(set(h_map) & set(r_map))
    if not common_keys:
        return p_in
    paired_h = np.array([h_map[k] for k in common_keys], dtype=np.int64)
    paired_r = np.array([r_map[k] for k in common_keys], dtype=np.int64)

    times_arr = np.asarray(onset_times, dtype=np.float64)
    bidx_arr = np.asarray(bar_indices, dtype=np.int64)
    order = np.argsort(times_arr, kind='mergesort')
    is_sorted = bool(np.array_equal(order, np.arange(n_events)))
    if is_sorted:
        p64 = p_in
        bidx_s = bidx_arr
        times_s = times_arr
    else:
        p64 = p_in[order]
        bidx_s = bidx_arr[order]
        times_s = times_arr[order]

    has_h = cands[:, idx_h] > 0.5
    has_r = cands[:, idx_r] > 0.5
    alpha_val = float(config.alpha)
    w = np.ones((2, int(p64.shape[1])), dtype=np.float64)
    w[0, :n_cands] = np.where(has_r & (~has_h), alpha_val, 1.0)
    w[1, :n_cands] = np.where(has_h & (~has_r), alpha_val, 1.0)

    likelihood = np.clip(p64 @ w.T, 1e-12, None)
    p_hr = np.clip(
        p64[:, :n_cands][:, has_h].sum(axis=1) + p64[:, :n_cands][:, has_r].sum(axis=1),
        0.0,
        1.0,
    )
    likelihood[:, 1] *= float(config.prior_r_boost) ** p_hr

    db = np.diff(bidx_s)
    dt = np.diff(times_s)
    tau_bar_step = np.where(
        db <= 0,
        float(config.tau_in),
        np.where(
            db == 1,
            float(config.tau_bar),
            1.0 - (1.0 - float(config.tau_gap)) ** np.clip(db - 1, 1, 8),
        ),
    )
    tau = np.where(
        dt > float(config.long_gap_seconds),
        np.maximum(tau_bar_step, float(config.long_gap_tau)),
        tau_bar_step,
    )
    tau = np.clip(tau, 1e-6, 0.5)

    m_fwd = np.full((n_events, 2), 0.5, dtype=np.float64)
    alpha_f = np.empty((n_events, 2), dtype=np.float64)
    a0_init = m_fwd[0] * likelihood[0]
    alpha_f[0] = a0_init / a0_init.sum()
    for i in range(1, n_events):
        t = float(tau[i - 1])
        p0 = alpha_f[i - 1, 0] * (1.0 - t) + alpha_f[i - 1, 1] * t
        p1 = alpha_f[i - 1, 0] * t + alpha_f[i - 1, 1] * (1.0 - t)
        m_fwd[i, 0], m_fwd[i, 1] = p0, p1
        a0, a1 = p0 * likelihood[i, 0], p1 * likelihood[i, 1]
        s = a0 + a1
        alpha_f[i, 0], alpha_f[i, 1] = a0 / s, a1 / s

    m_bwd = np.ones((n_events, 2), dtype=np.float64)
    for i in range(n_events - 2, -1, -1):
        t = float(tau[i])
        b_next = m_bwd[i + 1] * likelihood[i + 1]
        q0 = b_next[0] * (1.0 - t) + b_next[1] * t
        q1 = b_next[0] * t + b_next[1] * (1.0 - t)
        s = q0 + q1
        m_bwd[i, 0], m_bwd[i, 1] = q0 / s, q1 / s

    ext = m_fwd * m_bwd
    ext /= ext.sum(axis=1, keepdims=True)

    w_h = ext[:, 0:1] + alpha_val * ext[:, 1:2]
    w_r = alpha_val * ext[:, 0:1] + ext[:, 1:2]
    p_new = p64.copy()
    ph = p64[:, paired_h]
    pr = p64[:, paired_r]
    pair_sum = ph + pr
    wh_ph = ph * w_h
    wr_pr = pr * w_r
    denom = wh_ph + wr_pr
    valid_pair = denom > 1e-15
    safe_denom = np.where(valid_pair, denom, 1.0)
    p_new[:, paired_h] = np.where(valid_pair, pair_sum * (wh_ph / safe_denom), ph)
    p_new[:, paired_r] = np.where(valid_pair, pair_sum * (wr_pr / safe_denom), pr)

    if not is_sorted:
        restored = np.empty_like(p_new)
        restored[order] = p_new
        return restored
    return p_new
