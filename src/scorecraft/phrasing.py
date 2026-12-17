"""Musical phrasing analysis: ostinato detection, turnaround fills, and boundary strength."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from .types import ScoreBar

_OSTINATO_LABELS: frozenset[str] = frozenset({'hihat_closed', 'hihat_open', 'ride_or_bell'})
_HH_OR_RIDE_LABELS: frozenset[str] = frozenset({'hihat_closed', 'ride_or_bell'})
_OPEN_OR_CRASH_LABELS: frozenset[str] = frozenset({'hihat_open', 'crash'})
_HIHAT_LABELS: frozenset[str] = frozenset({'hihat_closed', 'hihat_open'})
_FILL_DRUM_LABELS: frozenset[str] = frozenset({
    'snare', 'tom_high_or_mid', 'tom_high', 'tom_mid', 'tom_floor',
})
_TOM_LABELS: frozenset[str] = frozenset({'tom_high_or_mid', 'tom_high', 'tom_mid', 'tom_floor'})


def _canon_hh_ride_sig(
    sig: frozenset[tuple[int, str]],
) -> frozenset[tuple[int, str]]:
    """Equate closed hi-hat and ride/bell in rhythmic signatures to ignore timbre flicker."""
    return frozenset(
        (slot, 'hh_or_ride' if label in _HH_OR_RIDE_LABELS else label)
        for slot, label in sig
    )


def _canon_hihat_sig(
    sig: frozenset[tuple[int, str]],
) -> frozenset[tuple[int, str]]:
    """Equate closed and open hi-hat in rhythmic signatures to ignore articulation flicker."""
    return frozenset(
        (slot, 'hihat_closed' if label in _HIHAT_LABELS else label)
        for slot, label in sig
    )


def is_straight_16th_bar(bar: ScoreBar) -> bool:
    """Return True when a bar has no flams and stays on the straight 16th grid (<= 4/4)."""
    if bar.duration_ticks > 1920:
        return False
    return all((not note.flam) and (note.bar_tick % 120 == 0) for note in bar.notes)


def is_straight_32nd_bar(bar: ScoreBar) -> bool:
    """Return True when a bar has no flams and stays on the straight 32nd grid (<= 4/4)."""
    if bar.duration_ticks > 1920:
        return False
    return all((not note.flam) and (note.bar_tick % 60 == 0) for note in bar.notes)


def is_short_tail_cadence_bar(bar: ScoreBar) -> bool:
    """Return True when a bar is a sparse ending stop or a short first-half cadence tag."""
    if not bar.notes:
        return False
    if len(bar.notes) <= 3:
        return True
    distinct_ticks = {note.bar_tick for note in bar.notes}
    return len(distinct_ticks) <= 4 and max(distinct_ticks) < bar.duration_ticks // 2


def is_multirest_pickup_bar(bar: ScoreBar) -> bool:
    """Return True when `bar` is a sparse (<=3-note) or half-2-only non-ostinato pickup."""
    if not bar.notes:
        return False
    if len(bar.notes) <= 3:
        return True
    mid = bar.duration_ticks // 2
    return (
        len(bar.notes) <= 8
        and dominant_ostinato(bar) is None
        and all(note.bar_tick >= mid for note in bar.notes)
    )


def bar_rhythmic_signature(
    bar: ScoreBar, half: int | None = None
) -> frozenset[tuple[int, str]]:
    """Quantized `(16th_slot, label)` set capturing bar or half-bar groove identity."""
    if not bar.notes:
        return frozenset()
    mid = bar.duration_ticks // 2
    out: set[tuple[int, str]] = set()
    for note in bar.notes:
        if note.label == 'crash' and note.bar_tick <= 60:
            continue
        if half == 1 and note.bar_tick >= mid:
            continue
        if half == 2 and note.bar_tick < mid:
            continue
        out.add((round(note.bar_tick / 120), note.label))
    return frozenset(out)


def sig_jaccard(
    a: frozenset[tuple[int, str]], b: frozenset[tuple[int, str]]
) -> float:
    """Return Jaccard similarity between two bar rhythmic signatures."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dominant_ostinato(bar: ScoreBar) -> str | None:
    """Return the dominant cymbal ostinato label for `bar`, or None when fill-dominated."""
    counts = Counter(note.label for note in bar.notes if note.label in _OSTINATO_LABELS)
    hhc = counts.get('hihat_closed', 0)
    hho = counts.get('hihat_open', 0)
    ride = counts.get('ride_or_bell', 0)
    crash = sum(1 for note in bar.notes if note.label == 'crash')
    # Sustained crash riding (>= 4 hits, tying or outnumbering hi-hat/ride) dominates
    # over minor open-hihat or ride bleed within the same bar.
    if crash >= 4 and crash >= max(hhc + hho, ride):
        return 'crash'
    # Mixed closed/open hi-hat grooves (e.g. disco/funk "x o" ostinatos) have ~50/50
    # closed/open counts on steady bars and fewer closed hits on beat-1 crash bars;
    # canonicalize sustained open-hihat presence (>= 50% with >= 3 hits, or >= 40%
    # with >= 4 hits in denser 16th grooves) without flipping closed-majority 8th bars
    # (such as 4 closed / 3 open) into open hi-hat.
    if (hhc + hho) > ride and (
        (hho >= 3 and hho >= hhc)
        or (hho >= 4 and hho * 5 >= (hhc + hho) * 2)
    ):
        return 'hihat_open'
    if counts:
        label, count = counts.most_common(1)[0]
        if count >= 2:
            return label
    return None


def has_beat1_crash(bar: ScoreBar) -> bool:
    """Return True when `bar` opens with a beat-1 crash cymbal hit."""
    return any(note.label == 'crash' and note.bar_tick <= 60 for note in bar.notes)


def _is_unanchored_tom_passage(
    k: int,
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    is_empty: Sequence[bool],
    tom_1: int,
    tom_2: int,
) -> bool:
    """Return True when an all-tom bar sits inside an unanchored tom passage, not a fill."""
    total = len(visible)
    next_is_stop = (
        k + 1 >= total
        or is_empty[k + 1]
        or len(bars[visible[k + 1]].notes) <= 3
    )
    next_crash = (
        k + 1 < total
        and not is_empty[k + 1]
        and has_beat1_crash(bars[visible[k + 1]])
    )
    next_cym = (
        k + 1 < total
        and not is_empty[k + 1]
        and dominant_ostinato(bars[visible[k + 1]]) is not None
    )
    prev_cym = (
        k > 0
        and not is_empty[k - 1]
        and dominant_ostinato(bars[visible[k - 1]]) is not None
    )
    inside_non_cymbal_passage = not next_is_stop and not next_crash and not next_cym
    unanchored_whole_tom = (
        tom_1 >= tom_2
        and not next_is_stop
        and not next_crash
        and not (prev_cym and next_cym)
    )
    return inside_non_cymbal_passage or unanchored_whole_tom


def _is_groove_skeleton(
    sig: frozenset[tuple[int, str]],
    ref: frozenset[tuple[int, str]],
) -> bool:
    """Return True when >=75% of `sig` (>=3 hits) matches `ref` with kick + snare/side_stick."""
    overlap = sig & ref
    return (
        len(sig) >= 3
        and len(overlap) * 4 >= len(sig) * 3
        and any(lbl == 'kick' for _, lbl in overlap)
        and any(lbl in ('snare', 'side_stick') for _, lbl in overlap)
    )


def resolved_bar_ostinatos(
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    is_empty: Sequence[bool],
    tom_ostinato: Sequence[bool],
) -> list[str | None]:
    """Identify each visible bar's cymbal or sustained-tom ostinato (>=4 notes)."""
    out: list[str | None] = []
    for k in range(len(visible)):
        if is_empty[k]:
            out.append(None)
        elif tom_ostinato[k]:
            out.append('tom')
        else:
            bar = bars[visible[k]]
            out.append(dominant_ostinato(bar) if len(bar.notes) >= 4 else None)
    return out


def _sparse_cadence_score(
    k: int,
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    is_empty: Sequence[bool],
    sigs: Sequence[frozenset[tuple[int, str]]],
    crash_resolution: bool,
) -> float:
    """Score an abrupt density drop as a phrase-ending cadence stop vs a breakdown start."""
    prev_notes = len(bars[visible[k - 1]].notes)
    cur_notes = len(bars[visible[k]].notes)
    total = len(visible)
    next_ok = k + 1 < total and not is_empty[k + 1]
    next_repeats = next_ok and (
        sig_jaccard(sigs[k], sigs[k + 1]) >= 0.45
        or _is_groove_skeleton(sigs[k], sigs[k + 1])
    )
    if cur_notes <= 3 and prev_notes >= 6:
        if next_ok and (next_repeats or len(bars[visible[k + 1]].notes) <= 4):
            return 0.0
        return 2.2
    if cur_notes <= 6 and prev_notes >= 10 and not crash_resolution:
        repeats_two_bar = (
            k + 2 < total
            and not is_empty[k + 2]
            and sig_jaccard(sigs[k], sigs[k + 2]) >= 0.65
        ) or (
            k >= 2
            and not is_empty[k - 2]
            and sig_jaccard(sigs[k], sigs[k - 2]) >= 0.65
        )
        if repeats_two_bar or (next_ok and (next_repeats or len(bars[visible[k + 1]].notes) <= 5)):
            return 0.0
        if next_ok and sig_jaccard(sigs[k - 1], sigs[k + 1]) >= 0.65:
            return 0.0
        return 1.8
    return 0.0


def _cym2_eff(bar: ScoreBar) -> int:
    """Count effective half-2 cymbal ostinato/crash hits for turnaround detection."""
    mid = bar.duration_ticks // 2
    crash_riding = sum(1 for note in bar.notes if note.label == 'crash') >= 4
    cym_labels = _OSTINATO_LABELS | ({'crash'} if crash_riding else set())
    cym_2 = sum(1 for note in bar.notes if note.bar_tick >= mid and note.label in cym_labels)
    crash_2 = sum(1 for note in bar.notes if note.bar_tick >= mid and note.label == 'crash')
    return cym_2 + (0 if crash_riding else crash_2)


def structural_turnaround_score(
    k: int,
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    is_empty: Sequence[bool],
    sigs: Sequence[frozenset[tuple[int, str]]],
    sigs_h2: Sequence[frozenset[tuple[int, str]]] | None = None,
    *,
    prev_fill_score: float = 0.0,
) -> float:
    """Compute structural drum-fill and cadence-stop evidence for visible bar `k`."""
    if is_empty[k]:
        return 0.0
    bar = bars[visible[k]]
    mid = bar.duration_ticks // 2
    q3 = (bar.duration_ticks * 3) // 4
    crash_riding = sum(1 for note in bar.notes if note.label == 'crash') >= 4
    cym_labels = _OSTINATO_LABELS | ({'crash'} if crash_riding else set())
    cym_1 = cym_2 = crash_2 = fill_1 = tom_1 = fill_2 = tom_2 = snare_1 = snare_2 = h1_n = h2_n = 0
    cym_4 = fill_4 = q4_n = 0
    tom_2_ticks: set[int] = set()
    for note in bar.notes:
        if note.bar_tick < mid:
            h1_n += 1
            if note.label in cym_labels:
                cym_1 += 1
            elif note.label == 'snare':
                snare_1 += 1
            if note.label in _FILL_DRUM_LABELS:
                fill_1 += 1
            if note.label in _TOM_LABELS:
                tom_1 += 1
        else:
            h2_n += 1
            if note.label in cym_labels:
                cym_2 += 1
            if note.label == 'crash':
                crash_2 += 1
            if note.label in _FILL_DRUM_LABELS:
                fill_2 += 1
            if note.label in _TOM_LABELS:
                tom_2 += 1
                tom_2_ticks.add(note.bar_tick)
            if note.label == 'snare':
                snare_2 += 1
            if note.bar_tick >= q3:
                q4_n += 1
                if note.label in cym_labels:
                    cym_4 += 1
                if note.label in _FILL_DRUM_LABELS:
                    fill_4 += 1

    def _repeats_h2_groove(*, allow_two_bar_cycle: bool = False) -> bool:
        if sigs_h2 is None:
            return False
        total = len(visible)
        canon_k = _canon_hh_ride_sig(sigs_h2[k])
        sim_m1 = (
            sig_jaccard(sigs_h2[k], sigs_h2[k - 1])
            if k >= 1 and not is_empty[k - 1]
            else 0.0
        )
        sim_p1 = (
            sig_jaccard(sigs_h2[k], sigs_h2[k + 1])
            if k + 1 < total and not is_empty[k + 1]
            else 0.0
        )
        sim_m2 = (
            sig_jaccard(canon_k, _canon_hh_ride_sig(sigs_h2[k - 2]))
            if k >= 2 and not is_empty[k - 2]
            else 0.0
        )
        sim_p2 = (
            sig_jaccard(canon_k, _canon_hh_ride_sig(sigs_h2[k + 2]))
            if k + 2 < total and not is_empty[k + 2]
            else 0.0
        )
        if (
            (sim_m1 >= 0.5 and sim_p1 >= 0.5)
            or (sim_p1 >= 0.4 and sim_p2 >= 0.65)
            or (sim_m1 >= 0.4 and sim_m2 >= 0.65)
        ):
            return True
        if not allow_two_bar_cycle:
            return False
        if sim_m2 >= 0.65 and sim_p2 >= 0.65:
            return True
        if (
            sim_p2 >= 0.65
            and k + 3 < total
            and not is_empty[k + 1]
            and not is_empty[k + 3]
            and sig_jaccard(sigs[k + 1], sigs[k + 3]) >= 0.5
        ):
            return True
        return (
            sim_m2 >= 0.65
            and k >= 3
            and not is_empty[k - 1]
            and not is_empty[k - 3]
            and sig_jaccard(sigs[k - 1], sigs[k - 3]) >= 0.5
        )

    cym_2_eff = cym_2 + (0 if crash_riding else crash_2)
    if cym_1 >= 2 and cym_2_eff <= 1 and fill_2 >= 2:
        if sigs_h2 is not None:
            total = len(visible)
            canon_h2 = _canon_hihat_sig(sigs_h2[k])

            def _matches_repeating_drop(j: int) -> bool:
                if j < 0 or j >= total or is_empty[j]:
                    return False
                return (
                    _cym2_eff(bars[visible[j]]) <= 1
                    and sig_jaccard(canon_h2, _canon_hihat_sig(sigs_h2[j])) >= 0.75
                )

            if (
                _matches_repeating_drop(k - 1)
                or _matches_repeating_drop(k + 1)
                or (_matches_repeating_drop(k - 2) and _matches_repeating_drop(k + 2))
            ):
                return 0.0
        return 2.5
    if cym_1 >= 2 and cym_4 == 0 and fill_4 >= 4:
        if not _repeats_h2_groove(allow_two_bar_cycle=True):
            return 2.5
    crash_resolution = has_beat1_crash(bar) and prev_fill_score >= 2.0
    if crash_resolution:
        cym_ticks_2 = {
            note.bar_tick
            for note in bar.notes
            if note.bar_tick >= mid and note.label in _OSTINATO_LABELS
        }
        eff_fill_2 = sum(
            1
            for note in bar.notes
            if note.bar_tick >= mid
            and note.label in _FILL_DRUM_LABELS
            and not (note.label == 'snare' and note.bar_tick in cym_ticks_2)
        )
    else:
        eff_fill_2 = fill_2
    if len(tom_2_ticks) >= 2 and eff_fill_2 >= 3 and (cym_2 <= 1 or tom_1 == 0 or eff_fill_2 >= 4):
        if not _repeats_h2_groove(allow_two_bar_cycle=True):
            if cym_1 == 0 and cym_2 == 0 and _is_unanchored_tom_passage(
                k, bars, visible, is_empty, tom_1, tom_2
            ):
                return 0.0
            return 2.5
    if snare_2 >= max(3, snare_1 + 2) and cym_2_eff <= 2:
        repeats_adj_pair = False
        if sigs_h2 is not None:
            total = len(visible)
            if (
                k >= 1
                and not is_empty[k - 1]
                and sig_jaccard(sigs_h2[k], sigs_h2[k - 1]) >= 0.85
                and sig_jaccard(sigs[k], sigs[k - 1]) >= 0.70
            ):
                repeats_adj_pair = True
            elif (
                k + 1 < total
                and not is_empty[k + 1]
                and sig_jaccard(sigs_h2[k], sigs_h2[k + 1]) >= 0.85
                and sig_jaccard(sigs[k], sigs[k + 1]) >= 0.70
            ):
                repeats_adj_pair = True
        if not repeats_adj_pair and not _repeats_h2_groove(allow_two_bar_cycle=True):
            return 2.0
    if (
        h1_n >= 8
        and tom_1 >= 2
        and fill_1 >= 4
        and h2_n <= 2
        and cym_2 <= 1
        and q4_n == 0
    ):
        return 2.5
    if k > 0 and not is_empty[k - 1]:
        return _sparse_cadence_score(k, bars, visible, is_empty, sigs, crash_resolution)
    return 0.0


def tom_ostinato_mask(
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    is_empty: Sequence[bool],
) -> list[bool]:
    """Return True for bars inside a sustained (>=3-bar) tom-dominated ostinato."""
    total = len(visible)
    raw: list[bool] = []
    for k in range(total):
        if is_empty[k]:
            raw.append(False)
            continue
        bar = bars[visible[k]]
        mid = bar.duration_ticks // 2
        tom_1 = sum(1 for n in bar.notes if n.label in _TOM_LABELS and n.bar_tick < mid)
        tom_2 = sum(1 for n in bar.notes if n.label in _TOM_LABELS and n.bar_tick >= mid)
        cym_n = sum(
            1 for n in bar.notes if n.label in _OSTINATO_LABELS or n.label == 'crash'
        )
        snare_n = sum(1 for n in bar.notes if n.label == 'snare')
        floor_n = sum(1 for n in bar.notes if n.label == 'tom_floor')
        backbeat_tom = (
            snare_n == 2
            and cym_n == 0
            and floor_n >= 6
            and tom_1 >= 2
            and tom_2 >= 2
            and (tom_1 + tom_2) - floor_n <= 1
        )
        raw.append(
            (tom_1 + tom_2) >= 5
            and tom_1 >= 2
            and tom_2 >= 1
            and ((cym_n <= 2 and snare_n <= 1) or backbeat_tom)
        )
    mask = [False] * total
    i = 0
    while i < total:
        if not raw[i]:
            i += 1
            continue
        j = i
        while j < total and raw[j]:
            j += 1
        if j - i >= 3:
            for k in range(i, j):
                mask[k] = True
        i = j
    return mask


def turnaround_scores(
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    sigs: Sequence[frozenset[tuple[int, str]]],
    sigs_h2: Sequence[frozenset[tuple[int, str]]],
    is_empty: Sequence[bool],
    *,
    tom_ostinato: Sequence[bool] | None = None,
) -> list[float]:
    """Estimate phrase-ending fill or turnaround strength for every visible bar."""
    total = len(visible)
    tom_ost = (
        tom_ostinato
        if tom_ostinato is not None
        else tom_ostinato_mask(bars, visible, is_empty)
    )
    base: list[float] = []
    for k in range(total):
        prev_fill = base[k - 1] if k > 0 else 0.0
        # Inside a sustained tom-ostinato section (including a groove-continuing exit bar),
        # steady tom hits are the groove itself rather than a phrase-ending fill.
        if tom_ost[k] and (
            (k + 1 < total and tom_ost[k + 1])
            or (
                k > 0
                and tom_ost[k - 1]
                and sig_jaccard(sigs_h2[k], sigs_h2[k - 1]) >= 0.70
            )
        ):
            base.append(0.0)
        else:
            base.append(
                structural_turnaround_score(
                    k, bars, visible, is_empty, sigs, sigs_h2, prev_fill_score=prev_fill
                )
            )
    scores = list(base)
    crashes = [has_beat1_crash(bars[i]) for i in visible]
    osts = resolved_bar_ostinatos(bars, visible, is_empty, tom_ost)
    canon_h2 = [_canon_hh_ride_sig(s) for s in sigs_h2]
    for k in range(1, total - 1):
        if is_empty[k] or is_empty[k - 1] or is_empty[k + 1]:
            continue
        if tom_ost[k] and tom_ost[k + 1]:
            continue
        # A bar without structural fill evidence right after a structural fill
        # is the next phrase's entry/resolution, never a second turnaround.
        if base[k] == 0.0 and base[k - 1] >= 1.5:
            continue
        bar = bars[visible[k]]
        # Sparse bars (<= 6 notes) never stack half-2 dissimilarity onto a cadence drop.
        if len(bar.notes) <= 6:
            continue
        # A fresh beat-1 crash bar that drops in density with no half-2 fill drums
        # marks a sparse breakdown entry, not a phrase-ending fill.
        prev_bar = bars[visible[k - 1]]
        if (
            base[k] == 0.0
            and crashes[k]
            and not crashes[k - 1]
            and len(bar.notes) < len(prev_bar.notes)
            and not any(
                note.label in _FILL_DRUM_LABELS
                for note in bar.notes
                if note.bar_tick >= bar.duration_ticks // 2
            )
        ):
            continue
        sim_h2_prev = sig_jaccard(canon_h2[k], canon_h2[k - 1])
        sim_h2_next = sig_jaccard(canon_h2[k], canon_h2[k + 1])
        sim_prev_g = sig_jaccard(sigs[k - 1], sigs[k - 2]) if k >= 2 else 0.0
        # Exclude 2-bar alternating grooves (A-B-A-B) where bar k matches k-2 or k+2.
        sim_h2_m2 = (
            sig_jaccard(canon_h2[k], canon_h2[k - 2]) if k >= 2 and not is_empty[k - 2] else 0.0
        )
        sim_h2_p2 = (
            sig_jaccard(canon_h2[k], canon_h2[k + 2])
            if k + 2 < total and not is_empty[k + 2]
            else 0.0
        )
        if (
            sim_h2_prev < 0.45
            and sim_h2_next < 0.45
            and max(sim_h2_m2, sim_h2_p2) < 0.65
            and sim_prev_g >= 0.55
        ):
            scores[k] = min(scores[k] + 2.2, 4.0)

    # Suppress repeating 4-bar non-cadence groove bars that recur intact 4 bars away.
    for k in range(total):
        if scores[k] <= 0.0 or is_empty[k] or len(bars[visible[k]].notes) < 6:
            continue
        m4_h2 = (
            sig_jaccard(canon_h2[k], canon_h2[k - 4]) if k >= 4 and not is_empty[k - 4] else 0.0
        )
        p4_h2 = (
            sig_jaccard(canon_h2[k], canon_h2[k + 4])
            if k + 4 < total and not is_empty[k + 4]
            else 0.0
        )
        next_entry = (
            k + 1 < total
            and not is_empty[k + 1]
            and (
                (crashes[k + 1] and not crashes[k])
                or (osts[k + 1] is not None and osts[k + 1] != osts[k])
            )
        )
        if max(m4_h2, p4_h2) >= 0.75 and not next_entry and (
            (k >= 4 and not is_empty[k - 4] and sig_jaccard(sigs[k], sigs[k - 4]) >= 0.65)
            or (
                k + 4 < total
                and not is_empty[k + 4]
                and sig_jaccard(sigs[k], sigs[k + 4]) >= 0.65
            )
        ):
            scores[k] = 0.0
    return scores


def multirest_pickup_bars(
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    rest_groups: dict[int, int],
    sigs: Sequence[frozenset[tuple[int, str]]],
    is_empty: Sequence[bool],
    osts: Sequence[str | None],
) -> tuple[set[int], dict[int, float]]:
    """Identify post-multirest pickup bars and their following groove re-entry weights."""
    total = len(visible)
    pickup_bars: set[int] = set()
    pickup_reentries: dict[int, float] = {}
    for k in range(1, total - 1):
        if visible[k - 1] not in rest_groups or is_empty[k] or is_empty[k + 1]:
            continue
        mr_len = rest_groups[visible[k - 1]]
        bar_k = bars[visible[k]]
        bar_next = bars[visible[k + 1]]
        sim_next = sig_jaccard(sigs[k], sigs[k + 1])
        next_crash = has_beat1_crash(bar_next)
        next_groove = osts[k + 1] is not None or next_crash or len(bar_next.notes) >= 6
        is_pk = sim_next < 0.45 and (
            is_multirest_pickup_bar(bar_k)
            or (
                osts[k] is None
                and not has_beat1_crash(bar_k)
                and (osts[k + 1] is not None or next_crash)
                and len(bar_next.notes) >= 6
            )
        )
        if is_pk and next_groove:
            pickup_bars.add(k)
            pickup_reentries[k + 1] = 4.2 if mr_len >= 4 else 2.8
    return pickup_bars, pickup_reentries


def _adjust_compound_phrase_boundaries(
    boundaries: list[float],
    osts: Sequence[str | None],
    meters: Sequence[tuple[int, int]],
    is_empty: Sequence[bool],
) -> None:
    """Suppress mid-cycle splits and promote cycle-start boundaries in (A, A, B, B) x >= 2."""
    total = len(boundaries)
    s = 0
    while s + 8 <= total:
        ost_a, ost_b = osts[s], osts[s + 2]
        meter = meters[s]
        if (
            ost_a is None
            or ost_b is None
            or ost_a == ost_b
            or is_empty[s]
            or (
                s > 0
                and not is_empty[s - 1]
                and meters[s - 1] == meter
                and osts[s - 1] == ost_a
            )
        ):
            s += 1
            continue
        cycles = 0
        while s + 4 * (cycles + 1) <= total:
            base = s + 4 * cycles
            if (
                not any(is_empty[base : base + 4])
                and all(meters[j] == meter for j in range(base, base + 4))
                and osts[base] == ost_a
                and osts[base + 1] == ost_a
                and osts[base + 2] == ost_b
                and osts[base + 3] == ost_b
            ):
                cycles += 1
            else:
                break
        if cycles >= 2:
            if s > 1 or (s == 1 and not is_empty[0]):
                boundaries[s] = max(boundaries[s], 4.0)
            for c in range(cycles):
                base = s + 4 * c
                if c >= 1:
                    boundaries[base] = max(boundaries[base], 4.5)
                boundaries[base + 2] = min(boundaries[base + 2], 0.5)
            end = s + 4 * cycles
            if end < total and not is_empty[end]:
                boundaries[end] = max(boundaries[end], 2.5)
            s = end
        else:
            s += 1


def phrase_boundary_scores(
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    rest_groups: dict[int, int],
    sigs: Sequence[frozenset[tuple[int, str]]],
    is_empty: Sequence[bool],
    turns: Sequence[float],
    *,
    tom_ostinato: Sequence[bool] | None = None,
) -> list[float]:
    """Compute desired phrase-break weight `B[k]` before each visible bar `k`."""
    total = len(visible)
    tom_ost = (
        tom_ostinato
        if tom_ostinato is not None
        else tom_ostinato_mask(bars, visible, is_empty)
    )
    osts = resolved_bar_ostinatos(bars, visible, is_empty, tom_ost)
    pickup_bars, pickup_reentries = multirest_pickup_bars(
        bars, visible, rest_groups, sigs, is_empty, osts
    )
    crashes = [has_beat1_crash(bars[i]) for i in visible]
    meters = [(bars[i].numerator, bars[i].denominator) for i in visible]
    note_cnts = [len(bars[i].notes) for i in visible]
    active_cnt = max(1, sum(1 for empty in is_empty if not empty))
    crash_rate = (
        sum(1 for c, empty in zip(crashes, is_empty, strict=True) if c and not empty) / active_cnt
    )
    cr_scale = max(0.30, min(1.0, 1.15 - 0.9 * crash_rate))

    sim_next = [
        sig_jaccard(sigs[k], sigs[k + 1]) if k + 1 < total and not is_empty[k + 1] else 0.0
        for k in range(total)
    ]
    sim_prev = [
        sig_jaccard(sigs[k], sigs[k - 1]) if k > 0 and not is_empty[k - 1] else 0.0
        for k in range(total)
    ]
    sim_p2 = [
        sig_jaccard(sigs[k], sigs[k + 2]) if k + 2 < total and not is_empty[k + 2] else 0.0
        for k in range(total)
    ]
    sim4_max = [
        max(
            sig_jaccard(sigs[k], sigs[k + 4]) if k + 4 < total and not is_empty[k + 4] else 0.0,
            sig_jaccard(sigs[k], sigs[k - 4]) if k >= 4 and not is_empty[k - 4] else 0.0,
        )
        for k in range(total)
    ]
    groove_onset = [
        max(0.0, sim_next[k] - sim_prev[k])
        if (0 < k < total - 1 and not is_empty[k] and not is_empty[k - 1] and not is_empty[k + 1])
        else 0.0
        for k in range(total)
    ]
    cycle4_onset = [
        max(0.0, sim4_max[k] - sim4_max[k - 1])
        if (k > 0 and not is_empty[k] and not is_empty[k - 1])
        else 0.0
        for k in range(total)
    ]

    boundaries = [0.0] * total
    for k in range(1, total):
        hard = 0.0
        soft = 0.0
        if meters[k] != meters[k - 1]:
            hard += 5.0
        if visible[k - 1] in rest_groups and not is_empty[k]:
            if k in pickup_bars or note_cnts[k] <= 3:
                pass
            elif k == 1:
                soft += 0.4
            else:
                hard += 3.5 if rest_groups[visible[k - 1]] >= 4 else 2.0
        elif is_empty[k - 1] and visible[k - 1] not in rest_groups and not is_empty[k]:
            if k == 1:
                soft += 0.4
            elif note_cnts[k] >= 4 or osts[k] is not None or crashes[k]:
                soft += 1.6
        elif not is_empty[k - 1] and visible[k] in rest_groups:
            if note_cnts[k - 1] <= 3 and k >= 2 and is_empty[k - 2]:
                pass
            elif turns[k - 1] >= 2.0 or is_short_tail_cadence_bar(bars[visible[k - 1]]):
                soft += 1.4
            else:
                soft += 0.2
        if k in pickup_reentries:
            hard += pickup_reentries[k]

        sparse_cont = note_cnts[k - 1] <= 3 and note_cnts[k] <= 3 and not crashes[k]
        if turns[k - 1] >= 1.5 and turns[k] < 1.5 and not is_empty[k] and not sparse_cont:
            soft += turns[k - 1] * 1.1
        elif (
            turns[k - 1] >= 3.5
            and turns[k] >= 1.5
            and crashes[k]
            and not crashes[k - 1]
            and not is_empty[k]
        ):
            soft += 2.0

        if (
            not is_empty[k]
            and not is_empty[k - 1]
            and osts[k] is not None
            and osts[k] != osts[k - 1]
            and k + 1 < total
            and osts[k + 1] == osts[k]
        ):
            pair = {osts[k - 1], osts[k]}
            if osts[k - 1] is None:
                returns_same = (
                    k >= 2
                    and not is_empty[k - 2]
                    and osts[k - 2] == osts[k]
                    and turns[k - 1] >= 1.5
                )
                if not returns_same:
                    soft += 3.2
            elif pair in (_HH_OR_RIDE_LABELS, _HIHAT_LABELS, _OPEN_OR_CRASH_LABELS):
                soft += 0.5
            else:
                soft += 3.4

        continuing_crash_ride = (
            osts[k] == 'crash' and osts[k - 1] == 'crash' and turns[k - 1] < 1.5
        )
        if crashes[k] and not is_empty[k] and turns[k] < 1.5 and not continuing_crash_ride:
            repeats_g = sim_next[k] >= 0.45 or sim_p2[k] >= 0.65
            is_per4 = (
                not crashes[k - 1]
                and (k + 1 >= total or not crashes[k + 1])
                and (
                    (k >= 4 and crashes[k - 4])
                    or (k + 4 < total and crashes[k + 4])
                )
            )
            if is_per4:
                soft += 2.6 * cr_scale + 0.8
            elif not crashes[k - 1] or turns[k - 1] >= 1.5:
                soft += (2.2 if repeats_g else 1.32) * cr_scale
            elif repeats_g and crash_rate < 0.45:
                soft += 0.88 * cr_scale

        if groove_onset[k] >= 0.25:
            soft += 2.6 * groove_onset[k]
        if cycle4_onset[k] >= 0.25 and sim4_max[k] >= 0.55:
            soft += 2.2 * cycle4_onset[k]

        boundaries[k] = hard + 12.0 * math.tanh(soft / 12.0)

    _adjust_compound_phrase_boundaries(boundaries, osts, meters, is_empty)
    return boundaries
