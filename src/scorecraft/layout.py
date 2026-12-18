"""System layout, width estimation, multimeasure-rest folding, and Knuth-Plass breaking."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from .notation import (
    VoiceSlot,
    annotate_beams,
    annotate_tuplets,
    bar_hand_labels_by_tick,
    build_voice_slots,
    meter_beat_unit,
    resolve_flam_note,
)
from .phrasing import (
    bar_rhythmic_signature,
    multirest_pickup_bars,
    phrase_boundary_scores,
    resolved_bar_ostinatos,
    sig_jaccard,
    tom_ostinato_mask,
    turnaround_scores,
)
from .presets import STANDARD_PERCUSSION_KIT
from .types import (
    EngraveConfig,
    InstrumentSpec,
    NotationProfile,
    ScoreBar,
    ScoreMetadata,
    VoiceSpec,
)


@dataclass(frozen=True, slots=True)
class BarWidth:
    """Structured horizontal width components for one rendered bar or multimeasure rest."""

    raw: float
    fast32_surcharge: float = 0.0
    single_voice_discount: float = 0.0

    @property
    def effective(self) -> float:
        """Estimated width after applying single-voice straight-16th spacing compaction."""
        return self.raw - self.single_voice_discount

    @property
    def non_fast32_effective(self) -> float:
        """Effective width excluding the 32nd-note/faster slot density surcharge."""
        return self.effective - self.fast32_surcharge

    @property
    def non_fast32_raw(self) -> float:
        """Raw width excluding both single-voice discount and fast-32nd surcharge."""
        return self.raw - self.fast32_surcharge


@dataclass(frozen=True, slots=True)
class LayoutConfig:
    """Tuning parameters governing automatic system breaking and MuseScore lock detection."""

    max_bars_per_system: int = 4
    max_system_width: float = 66.0
    five_cell_unlocked_margin: float = 12.0
    single_voice_straight16_discount: float = 1.25
    fast32_slot_width_surcharge: float = 0.35

    locked_max_width_extra: float = 14.0
    locked_four_bar_hard_extra: float = 40.0
    locked_five_bar_hard_extra: float = 22.0
    locked_overwidth_penalty: float = 0.35
    locked_six_bar_extra: float = 9.5
    locked_seven_bar_extra: float = 6.0

    len_cost_4: float = 0.0
    len_cost_5: float = 3.0
    len_cost_5_last: float = 1.5
    len_cost_6: float = 3.6
    len_cost_6_last: float = 2.2
    len_cost_3: float = 4.0
    len_cost_3_last: float = 1.5
    len_cost_2: float = 6.2
    len_cost_2_last: float = 2.5
    len_cost_1: float = 14.0
    len_cost_1_last: float = 8.5

    mr_solo_cost: float = 1.8
    mr_sparse_pair_cost: float = 0.5
    mr_off_four_penalty: float = 0.5
    mr_extra_cell_cost: float = 0.4
    mr_groove_steal_penalty: float = 3.5

    def __post_init__(self) -> None:
        if self.max_bars_per_system < 1:
            raise ValueError(f'max_bars_per_system ({self.max_bars_per_system}) must be >= 1')
        if self.max_system_width <= 0.0:
            raise ValueError(f'max_system_width ({self.max_system_width}) must be positive')
        if not (0.0 <= self.five_cell_unlocked_margin < self.max_system_width):
            raise ValueError(
                'five_cell_unlocked_margin must satisfy 0 <= margin < max_system_width '
                f'({self.five_cell_unlocked_margin}, {self.max_system_width})'
            )
        if (
            self.locked_max_width_extra < 0.0
            or self.locked_four_bar_hard_extra < 0.0
            or self.locked_five_bar_hard_extra < 0.0
            or self.locked_six_bar_extra < 0.0
            or self.locked_seven_bar_extra < 0.0
        ):
            raise ValueError('locked bar width extensions must be non-negative')
        if self.locked_overwidth_penalty < 0.0:
            raise ValueError('locked_overwidth_penalty must be non-negative')
        if (
            self.single_voice_straight16_discount < 0.0
            or self.fast32_slot_width_surcharge < 0.0
        ):
            raise ValueError('width discount and fast32 parameters must be non-negative')
        if (
            self.mr_solo_cost < 0.0
            or self.mr_sparse_pair_cost < 0.0
            or self.mr_off_four_penalty < 0.0
            or self.mr_extra_cell_cost < 0.0
            or self.mr_groove_steal_penalty < 0.0
        ):
            raise ValueError('multirest penalty parameters must be non-negative')


DEFAULT_LAYOUT_CONFIG = LayoutConfig()


@dataclass(frozen=True, slots=True)
class PreparedBar:
    """Engraving-ready voice slots, metadata, and structured width for one bar."""

    meter: tuple[int, int]
    voices: tuple[VoiceSpec, ...]
    slots_by_voice: dict[int, list[VoiceSlot]]
    hand_labels_by_tick: dict[int, set[str]]
    width: BarWidth


@dataclass(slots=True)
class PreparedScoreLayout:
    """Complete precomputed layout context shared by break inspection and MusicXML export."""

    work_bars: list[ScoreBar]
    default_den: int
    rest_groups: dict[int, int]
    prepared: list[PreparedBar]
    system_breaks: set[int]
    needs_lock: bool


def visible_bar_indices(bar_count: int, rest_groups: dict[int, int]) -> list[int]:
    """Return non-hidden bar indices after folding interior multimeasure-rest bars."""
    continuation = {
        index for start, length in rest_groups.items() for index in range(start + 1, start + length)
    }
    return [index for index in range(bar_count) if index not in continuation]


def multiple_rest_groups(
    bars: Sequence[ScoreBar],
    default_numerator: int = 4,
    default_denominator: int = 4,
    maximum_group_size: int = 32,
    break_indices: Collection[int] = (),
) -> dict[int, int]:
    """Identify leading and interior contiguous runs of >=2 empty constant-meter bars."""
    if not bars or maximum_group_size < 2:
        return {}
    default_den = 8 if default_denominator == 8 else 4
    groups: dict[int, int] = {}
    i = 0
    n = len(bars)
    while i < n:
        if bars[i].notes:
            i += 1
            continue
        meter = bars[i].resolved_meter(default_numerator, default_den)
        j = i + 1
        while (
            j < n
            and j not in break_indices
            and not bars[j].notes
            and bars[j].resolved_meter(default_numerator, default_den) == meter
        ):
            j += 1
        run_len = j - i
        if run_len >= 2:
            cursor = i
            rem = run_len
            while rem >= 2:
                size = min(maximum_group_size, rem)
                if rem - size == 1 and size > 2:
                    size -= 1
                groups[cursor] = size
                cursor += size
                rem -= size
        i = j
    return groups


def _single_voice_straight16_discount(
    index: int,
    rest_groups: dict[int, int],
    slots_by_voice: dict[int, list[VoiceSlot]],
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> float:
    """Return the width discount applied to single-voice straight-16th bars."""
    if index in rest_groups or len(slots_by_voice) != 1:
        return 0.0
    all_slots = [slot for slots in slots_by_voice.values() for slot in slots]
    distinct_ticks = len({slot.tick for slot in all_slots})
    n_fast32 = sum(1 for slot in all_slots if slot.note_type in ('32nd', '64th', '128th'))
    n_tuplets = sum(1 for slot in all_slots if slot.tuplet_mark == 'start')
    return (
        layout_config.single_voice_straight16_discount
        if distinct_ticks >= 12 and n_fast32 == 0 and n_tuplets == 0
        else 0.0
    )


def estimate_bar_width(
    bar: ScoreBar,
    index: int,
    bar_meter: tuple[int, int],
    prev_meter: tuple[int, int],
    rest_groups: dict[int, int],
    slots_by_voice: dict[int, list[VoiceSlot]],
    specs: dict[str, InstrumentSpec] | None = None,
    hand_labels_by_tick: dict[int, set[str]] | None = None,
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> BarWidth:
    """Estimate horizontal width components for one bar or multimeasure-rest cell."""
    base = 2.5
    if index == 0:
        base += 3.0
    elif bar_meter != prev_meter:
        base += 1.5
    if bar.duration_ticks > 1920:
        base += 1.5 * ((bar.duration_ticks - 1920) / 480.0)
    if index in rest_groups:
        return BarWidth(raw=base + 4.0)

    all_slots = [slot for slots in slots_by_voice.values() for slot in slots]
    distinct_ticks = len({slot.tick for slot in all_slots})
    n_fast32 = sum(1 for slot in all_slots if slot.note_type in ('32nd', '64th', '128th'))
    n_tuplets = sum(1 for slot in all_slots if slot.tuplet_mark == 'start')
    n_flams = (
        sum(
            1
            for slot in all_slots
            if resolve_flam_note(slot, specs, hand_labels_by_tick) is not None
        )
        if specs is not None
        else sum(1 for slot in all_slots if any(note.flam for note in slot.notes))
    )
    n_dots = sum(slot.dots for slot in all_slots)
    fast32_surcharge = layout_config.fast32_slot_width_surcharge * n_fast32
    single_voice_discount = _single_voice_straight16_discount(
        index, rest_groups, slots_by_voice, layout_config
    )
    raw = (
        base
        + float(distinct_ticks)
        + fast32_surcharge
        + 0.25 * n_tuplets
        + 0.5 * n_flams
        + 0.25 * n_dots
    )
    return BarWidth(
        raw=raw,
        fast32_surcharge=fast32_surcharge,
        single_voice_discount=single_voice_discount,
    )


def prepare_bar_layout(
    bar: ScoreBar,
    index: int,
    prev_meter: tuple[int, int] | None,
    default_num: int,
    default_den: int,
    rest_groups: dict[int, int],
    voices: tuple[VoiceSpec, ...],
    profile: NotationProfile,
    cfg: EngraveConfig,
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> PreparedBar:
    """Build voice slots, annotations, and structured width for one bar."""
    bar_meter = bar.resolved_meter(default_num, default_den)
    beat_unit = meter_beat_unit(*bar_meter)
    if cfg.omit_empty_secondary_voice and len(voices) > 1:
        active_voice_ids = {
            spec.voice
            for note in bar.notes
            if (spec := profile.instruments.get(note.label)) is not None
        }
        bar_voices = (
            tuple(v for v in voices if v.voice_id in active_voice_ids)
            if active_voice_ids
            else (voices[0],)
        )
    else:
        bar_voices = voices

    slots_by_voice: dict[int, list[VoiceSlot]] = {}
    for voice_spec in bar_voices:
        slots = build_voice_slots(
            bar,
            voice_spec.voice_id,
            profile.instruments,
            beat_unit,
            bar_meter=bar_meter,
        )
        if cfg.emit_tuplets:
            annotate_tuplets(slots, beat_unit)
        if cfg.emit_beams:
            annotate_beams(slots, beat_unit, bar_meter=bar_meter, voice_id=voice_spec.voice_id)
        slots_by_voice[voice_spec.voice_id] = slots

    hand_by_tick = bar_hand_labels_by_tick(bar, profile.instruments)
    resolved_prev = prev_meter if prev_meter is not None else bar_meter
    width = estimate_bar_width(
        bar,
        index,
        bar_meter,
        resolved_prev,
        rest_groups,
        slots_by_voice,
        specs=profile.instruments,
        hand_labels_by_tick=hand_by_tick,
        layout_config=layout_config,
    )
    return PreparedBar(
        meter=bar_meter,
        voices=bar_voices,
        slots_by_voice=slots_by_voice,
        hand_labels_by_tick=hand_by_tick,
        width=width,
    )


def _played_length_cost(
    played_bars: int,
    eff_max_bars: int,
    is_last: bool,
    cfg: LayoutConfig,
) -> float:
    """Return base phrase-length cost centered around 4-bar hypermeter."""
    if played_bars == eff_max_bars:
        return cfg.len_cost_4
    if played_bars == eff_max_bars + 1:
        return cfg.len_cost_5_last if is_last else cfg.len_cost_5
    if played_bars == eff_max_bars + 2:
        return cfg.len_cost_6_last if is_last else cfg.len_cost_6
    if played_bars == 3:
        return cfg.len_cost_3_last if is_last else cfg.len_cost_3
    if played_bars == 2:
        return cfg.len_cost_2_last if is_last else cfg.len_cost_2
    if played_bars == 1:
        return cfg.len_cost_1_last if is_last else cfg.len_cost_1
    return 6.0


def _multirest_line_cost(
    a: int,
    b: int,
    length: int,
    musical_bars: int,
    total: int,
    eff_max_bars: int,
    bars: Sequence[ScoreBar],
    visible: Sequence[int],
    rest_groups: dict[int, int],
    is_empty: Sequence[bool],
    pickup_bars: set[int],
    sim_next: Sequence[float],
    cfg: LayoutConfig,
) -> tuple[float, bool]:
    """Score a multimeasure-rest line using true musical bar counts and run integrity."""
    is_last = b == total
    if musical_bars < 4:
        return _played_length_cost(musical_bars, eff_max_bars, is_last, cfg), False
    if length == 1:
        return cfg.mr_solo_cost, musical_bars % 4 == 0
    if musical_bars == 4:
        return 0.0, True

    runs: list[list[int]] = []
    cur_run: list[int] = []
    for j in range(a, b):
        if visible[j] in rest_groups:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
        else:
            cur_run.append(j)
    if cur_run:
        runs.append(cur_run)

    lcost = 0.0
    for run in runs:
        rk = len(run)
        if rk == 1:
            j0 = run[0]
            if (
                j0 == b - 1
                and b < total
                and not is_empty[j0]
                and j0 not in pickup_bars
                and sim_next[j0] >= 0.45
            ):
                lcost += cfg.mr_groove_steal_penalty
        elif rk != eff_max_bars:
            rc = _played_length_cost(rk, eff_max_bars, is_last, cfg)
            if musical_bars == 8 and rk <= 3:
                rc *= 0.5
            lcost += rc

    if length == 2 and all(
        visible[j] in rest_groups or len(bars[visible[j]].notes) <= 3
        for j in range(a, b)
    ):
        lcost += cfg.mr_sparse_pair_cost
    if (
        a > 0
        and musical_bars % 4 != 0
        and (b - 1) not in pickup_bars
        and not (len(runs) == 1 and len(runs[0]) == eff_max_bars)
    ):
        lcost += cfg.mr_off_four_penalty
    if length > 5:
        lcost += cfg.mr_extra_cell_cost * (length - 5)
    return lcost, lcost == 0.0


def auto_system_breaks(
    bars: Sequence[ScoreBar],
    rest_groups: dict[int, int],
    widths: Sequence[BarWidth] | Sequence[float],
    max_bars: int | None = None,
    max_width: float | None = None,
    raw_widths: Sequence[float] | None = None,
    fast32_surcharges: Sequence[float] | None = None,  # noqa: ARG001
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> set[int]:
    """Optimize system breaks via Knuth-Plass DP balancing width, 4-bar phrasing, and multirests."""
    visible = visible_bar_indices(len(bars), rest_groups)
    total = len(visible)
    if total <= 1:
        return set()

    eff_max_bars = layout_config.max_bars_per_system if max_bars is None else max_bars
    eff_max_width = layout_config.max_system_width if max_width is None else max_width

    if widths and isinstance(widths[0], BarWidth):
        bw_list = list(widths)  # type: ignore[arg-type]
        eff_raw_widths: Sequence[float] = (
            [w.raw for w in bw_list] if raw_widths is None else raw_widths
        )
    else:
        eff_raw_widths = widths if raw_widths is None else raw_widths  # type: ignore[assignment]

    sigs = [bar_rhythmic_signature(bars[i]) for i in visible]
    sigs_h2 = [bar_rhythmic_signature(bars[i], half=2) for i in visible]
    is_empty = [visible[k] in rest_groups or not bars[visible[k]].notes for k in range(total)]
    tom_ost = tom_ostinato_mask(bars, visible, is_empty)
    turns = turnaround_scores(bars, visible, sigs, sigs_h2, is_empty, tom_ostinato=tom_ost)
    boundaries = phrase_boundary_scores(
        bars, visible, rest_groups, sigs, is_empty, turns, tom_ostinato=tom_ost
    )
    osts = resolved_bar_ostinatos(bars, visible, is_empty, tom_ost)
    pickup_bars, _ = multirest_pickup_bars(
        bars, visible, rest_groups, sigs, is_empty, osts
    )
    note_cnts = [len(bars[i].notes) for i in visible]
    sim_next = [
        sig_jaccard(sigs[k], sigs[k + 1]) if k + 1 < total and not is_empty[k + 1] else 0.0
        for k in range(total)
    ]

    first_is_prelude = (
        total >= 2
        and not is_empty[1]
        and (
            is_empty[0]
            or (boundaries[1] >= 2.2 and osts[0] is None and note_cnts[0] <= 6)
        )
    )
    first_bar1_is_pickup = (1 in pickup_bars) or (
        is_empty[0]
        and visible[0] not in rest_groups
        and total >= 3
        and not is_empty[2]
        and osts[1] is None
        and note_cnts[1] <= 6
        and boundaries[2] >= 2.0
    )

    inf = 1e9
    dp = [inf] * (total + 1)
    parent = [-1] * (total + 1)
    dp[0] = 0.0
    max_cells = eff_max_bars + 3
    w_soft = eff_max_width + layout_config.locked_max_width_extra

    for a in range(total):
        if dp[a] >= inf:
            continue
        raw_lw = 0.0
        musical_bars = 0
        for length in range(1, min(max_cells + 1, total - a + 1)):
            b = a + length
            idx = visible[b - 1]
            raw_lw += eff_raw_widths[idx]
            musical_bars += rest_groups.get(idx, 1)
            has_mr = musical_bars > length
            if not has_mr and length > eff_max_bars + 2:
                break
            if length <= eff_max_bars:
                w_hard = eff_max_width + layout_config.locked_four_bar_hard_extra
            elif length == eff_max_bars + 1:
                w_hard = eff_max_width + layout_config.locked_five_bar_hard_extra
            elif length == eff_max_bars + 2:
                w_hard = eff_max_width + layout_config.locked_six_bar_extra
            else:
                w_hard = eff_max_width + layout_config.locked_seven_bar_extra
            if length > 1 and raw_lw > w_hard + 1e-9:
                break

            is_last = b == total
            is_four_eq = False
            if not has_mr:
                if (
                    a == 0
                    and first_is_prelude
                    and not first_bar1_is_pickup
                    and 2 <= length <= eff_max_bars + 1
                ):
                    played = length - 1
                    lcost = _played_length_cost(played, eff_max_bars, is_last, layout_config)
                    is_four_eq = played == eff_max_bars
                else:
                    lcost = _played_length_cost(length, eff_max_bars, is_last, layout_config)
                    is_four_eq = length == eff_max_bars
            else:
                lcost, is_four_eq = _multirest_line_cost(
                    a,
                    b,
                    length,
                    musical_bars,
                    total,
                    eff_max_bars,
                    bars,
                    visible,
                    rest_groups,
                    is_empty,
                    pickup_bars,
                    sim_next,
                    layout_config,
                )

            crowd_pen = (
                layout_config.locked_overwidth_penalty * max(0.0, raw_lw - w_soft)
                if length > 1
                else 0.0
            )
            interior_pen = sum(
                boundaries[j]
                for j in range(a + 1, b)
                if not (a == 0 and j == 1 and first_is_prelude and not first_bar1_is_pickup)
            )
            tie_eps = 1e-4 * (0 if is_four_eq else (total - a))
            cost = dp[a] + lcost + crowd_pen + interior_pen + tie_eps
            if cost < dp[b] - 1e-9:
                dp[b] = cost
                parent[b] = a

    breaks: set[int] = set()
    cur = total
    while cur > 0:
        prev = parent[cur]
        if prev > 0:
            breaks.add(visible[prev])
        cur = prev
    return breaks


def systems_need_lock(
    bar_count: int,
    rest_groups: dict[int, int],
    system_breaks: set[int],
    bar_widths: Sequence[BarWidth] | Sequence[float],
    unlocked_width: float | None = None,
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> bool:
    """Return True when any multi-cell system exceeds MuseScore's unlocked natural width."""
    eff_unlocked = (
        layout_config.max_system_width if unlocked_width is None else unlocked_width
    )
    visible = visible_bar_indices(bar_count, rest_groups)
    cur_width = 0.0
    cur_cells = 0

    def _exceeds(cells: int, width: float) -> bool:
        if cells < 2:
            return False
        extra_cells = max(0, cells - layout_config.max_bars_per_system)
        limit = max(
            0.0,
            eff_unlocked - extra_cells * layout_config.five_cell_unlocked_margin,
        )
        return width > limit + 1e-9

    for pos, idx in enumerate(visible):
        if pos > 0 and idx in system_breaks:
            if _exceeds(cur_cells, cur_width):
                return True
            cur_width = 0.0
            cur_cells = 0
        w_item = bar_widths[idx]
        cur_width += w_item.effective if isinstance(w_item, BarWidth) else w_item
        cur_cells += 1
    return _exceeds(cur_cells, cur_width)


def should_keep_trailing_cadence_rest(
    work_bars: Sequence[ScoreBar],
    rest_groups: dict[int, int],
    system_breaks: set[int],
    bar_widths: Sequence[BarWidth] | Sequence[float],
    last_meter: tuple[int, int],
    trailing_meter: tuple[int, int],
    trailing_width: float,
    max_width: float | None = None,
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> bool:
    """Return True when keeping one trailing whole-bar rest completes a 4-bar final phrase."""
    if not work_bars or trailing_meter != last_meter:
        return False
    eff_max_width = layout_config.max_system_width if max_width is None else max_width
    visible = visible_bar_indices(len(work_bars), rest_groups)
    sys_starts = [0] + [pos for pos, idx in enumerate(visible) if idx in system_breaks and pos > 0]
    if len(sys_starts) < 2:
        return False
    last_sys = visible[sys_starts[-1] :]
    prev_sys = visible[sys_starts[-2] : sys_starts[-1]]
    if len(last_sys) != 3 or any(idx in rest_groups for idx in last_sys):
        return False
    prev_is_four_bar = len(prev_sys) == 4 or (
        sys_starts[-2] == 0 and len(prev_sys) == 5 and prev_sys[0] in rest_groups
    )
    if not prev_is_four_bar:
        return False
    last_bar = work_bars[-1]
    if len(last_bar.notes) < 4 or not any(
        n.bar_tick >= last_bar.duration_ticks // 2 for n in last_bar.notes
    ):
        return False
    total_w = sum(
        w.effective if isinstance(w := bar_widths[idx], BarWidth) else w for idx in last_sys
    )
    return total_w + trailing_width <= eff_max_width


def system_break_indices(
    bars: Sequence[ScoreBar],
    rest_groups: dict[int, int],
    bars_per_system: int | str | None,
    bar_widths: Sequence[BarWidth] | Sequence[float] | None = None,
    explicit_breaks: Sequence[int] | None = None,
    raw_bar_widths: Sequence[float] | None = None,
    fast32_surcharges: Sequence[float] | None = None,
    *,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> set[int]:
    """Resolve 0-based line-start bar indices for auto, fixed, or explicit breaking."""
    if explicit_breaks is not None:
        return {int(i) for i in explicit_breaks if 0 < int(i) < len(bars)}
    if bars_per_system is None:
        return set()
    if bars_per_system == 'auto':
        if bar_widths is None:
            raise ValueError('bar_widths must be provided when bars_per_system == "auto"')
        return auto_system_breaks(
            bars,
            rest_groups,
            bar_widths,
            raw_widths=raw_bar_widths,
            fast32_surcharges=fast32_surcharges,
            layout_config=layout_config,
        )
    visible = visible_bar_indices(len(bars), rest_groups)
    breaks: set[int] = set()
    count = 0
    step = max(1, int(bars_per_system))
    for index in visible:
        if index == 0:
            count = 1
            continue
        if count == step:
            breaks.add(index)
            count = 1
        else:
            count += 1
    return breaks


def prepare_score_layout(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    config: EngraveConfig | None = None,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
    auto_only: bool = False,
) -> PreparedScoreLayout:
    """Trim, fold multirests, prepare voice slots/widths, and compute system breaks & locks."""
    meta = metadata or ScoreMetadata()
    cfg = config or EngraveConfig()
    default_den = 8 if meta.denominator == 8 else 4
    if auto_only and len(bars) <= 1:
        return PreparedScoreLayout(
            work_bars=list(bars),
            default_den=default_den,
            rest_groups={},
            prepared=[],
            system_breaks=set(),
            needs_lock=False,
        )

    work_bars = list(bars)
    trailing_empty_bar: ScoreBar | None = None
    if cfg.trim_trailing_empty_bars:
        while len(work_bars) > 1 and not work_bars[-1].notes:
            trailing_empty_bar = work_bars.pop()

    explicit_break_set = (
        frozenset(int(i) for i in cfg.system_breaks if 0 < int(i) < len(work_bars))
        if (not auto_only and cfg.system_breaks is not None)
        else frozenset()
    )
    rest_groups = (
        multiple_rest_groups(
            work_bars,
            meta.numerator,
            default_den,
            cfg.max_multirest_bars,
            break_indices=explicit_break_set,
        )
        if cfg.collapse_empty_bars
        else {}
    )
    voices = profile.voices or ()
    prepared: list[PreparedBar] = []
    for index, bar in enumerate(work_bars):
        prev_meter = prepared[-1].meter if prepared else None
        prepared.append(
            prepare_bar_layout(
                bar,
                index,
                prev_meter,
                meta.numerator,
                default_den,
                rest_groups,
                voices,
                profile,
                cfg,
                layout_config=layout_config,
            )
        )

    bar_widths = [item.width for item in prepared]
    if auto_only:
        system_breaks = auto_system_breaks(
            work_bars, rest_groups, bar_widths, layout_config=layout_config
        )
        needs_lock = systems_need_lock(
            len(work_bars), rest_groups, system_breaks, bar_widths, layout_config=layout_config
        )
        return PreparedScoreLayout(
            work_bars=work_bars,
            default_den=default_den,
            rest_groups=rest_groups,
            prepared=prepared,
            system_breaks=system_breaks,
            needs_lock=needs_lock,
        )

    system_breaks = system_break_indices(
        work_bars,
        rest_groups,
        cfg.bars_per_system,
        bar_widths=bar_widths,
        explicit_breaks=cfg.system_breaks,
        layout_config=layout_config,
    )
    if (
        trailing_empty_bar is not None
        and cfg.system_breaks is None
        and cfg.bars_per_system == 'auto'
        and prepared
    ):
        trailing_prep = prepare_bar_layout(
            trailing_empty_bar,
            len(work_bars),
            prepared[-1].meter,
            meta.numerator,
            default_den,
            rest_groups,
            voices,
            profile,
            cfg,
            layout_config=layout_config,
        )
        if should_keep_trailing_cadence_rest(
            work_bars,
            rest_groups,
            system_breaks,
            bar_widths,
            prepared[-1].meter,
            trailing_prep.meter,
            trailing_prep.width.effective,
            layout_config=layout_config,
        ):
            cand_bars = [*work_bars, trailing_empty_bar]
            cand_prepared = [*prepared, trailing_prep]
            cand_widths = [item.width for item in cand_prepared]
            cand_breaks = system_break_indices(
                cand_bars,
                rest_groups,
                cfg.bars_per_system,
                bar_widths=cand_widths,
                layout_config=layout_config,
            )
            if cand_breaks == system_breaks:
                work_bars = cand_bars
                prepared = cand_prepared
                bar_widths = cand_widths

    needs_lock = cfg.system_breaks is not None or (
        cfg.bars_per_system == 'auto'
        and systems_need_lock(
            len(work_bars), rest_groups, system_breaks, bar_widths, layout_config=layout_config
        )
    )
    return PreparedScoreLayout(
        work_bars=work_bars,
        default_den=default_den,
        rest_groups=rest_groups,
        prepared=prepared,
        system_breaks=system_breaks,
        needs_lock=needs_lock,
    )


def compute_auto_system_breaks(
    bars: Sequence[ScoreBar],
    metadata: ScoreMetadata | None = None,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    config: EngraveConfig | None = None,
    layout_config: LayoutConfig = DEFAULT_LAYOUT_CONFIG,
) -> list[int]:
    """Compute automatic line-start bar indices honoring default multirest folding."""
    layout = prepare_score_layout(
        bars,
        metadata,
        profile=profile,
        config=config,
        layout_config=layout_config,
        auto_only=True,
    )
    return sorted(layout.system_breaks)
