"""Measure-level notation primitives: duration quantization, rests, beams, tuplets, and flams."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .types import TPQ, InstrumentSpec, ScoreBar, ScoreNote

_DURATION_TABLE: dict[int, tuple[str, int, tuple[int, int] | None]] = {
    1920: ('whole', 0, None),
    1440: ('half', 1, None),
    960: ('half', 0, None),
    720: ('quarter', 1, None),
    640: ('half', 0, (3, 2)),
    480: ('quarter', 0, None),
    360: ('eighth', 1, None),
    320: ('quarter', 0, (3, 2)),
    240: ('eighth', 0, None),
    180: ('16th', 1, None),
    160: ('eighth', 0, (3, 2)),
    120: ('16th', 0, None),
    90: ('32nd', 1, None),
    80: ('16th', 0, (3, 2)),
    60: ('32nd', 0, None),
    45: ('64th', 1, None),
    40: ('32nd', 0, (3, 2)),
    30: ('64th', 0, None),
    20: ('64th', 0, (3, 2)),
    15: ('128th', 0, None),
    10: ('128th', 0, (3, 2)),
}

_ALL_DURATIONS: tuple[int, ...] = tuple(sorted(_DURATION_TABLE, reverse=True))
_STRAIGHT_DURATIONS: tuple[int, ...] = tuple(
    sorted((d for d, (_, _, tm) in _DURATION_TABLE.items() if tm is None), reverse=True)
)
_TRIPLET_DURATIONS: tuple[int, ...] = tuple(
    sorted((d for d, (_, _, tm) in _DURATION_TABLE.items() if tm is not None), reverse=True)
)

_BEAM_DEPTH: dict[str, int] = {
    'eighth': 1,
    '16th': 2,
    '32nd': 3,
    '64th': 4,
    '128th': 5,
}


def type_for_duration(duration: int) -> tuple[str | None, int, tuple[int, int] | None]:
    """Return `(note_type, dots, time_modification)` for a tick duration, if representable."""
    return _DURATION_TABLE.get(duration, (None, 0, None))


def meter_beat_unit(numerator: int, denominator: int) -> int:
    """Return beat-grouping duration in ticks for beaming and duration clamping."""
    if denominator == 8 and (numerator % 3 == 0):
        return 720
    if denominator == 8:
        return 240
    return 480


def _default_grid_duration(relative_tick: int, beat_unit: int) -> int:
    candidates = (
        (720, 480, 240, 160, 120, 80, 60, 40, 30, 20, 15, 10)
        if beat_unit >= 720
        else (480, 240, 160, 120, 80, 60, 40, 30, 20, 15, 10)
    )
    for dur in candidates:
        if relative_tick % dur == 0:
            return dur
    return 10


def written_duration(
    relative_tick: int, next_tick: int, bar_duration: int, beat_unit: int
) -> int:
    """Choose a notatable note duration bounded by the next onset and beat-group boundary."""
    beat_end = min(((relative_tick // beat_unit) + 1) * beat_unit, bar_duration)
    local_span = min(next_tick, beat_end) - relative_tick
    if local_span <= 0:
        return 10
    if relative_tick % TPQ == 0 and local_span == 320 and next_tick % TPQ == 320:
        return 320
    if relative_tick % 60 != 0:
        if type_for_duration(local_span)[2] is not None:
            return local_span
        if relative_tick % 160 == 0 and local_span >= 160 and next_tick % 160 == 0:
            return 160
        half_end = min(((relative_tick // 240) + 1) * 240, beat_end, next_tick)
        tri_span = half_end - relative_tick
        if type_for_duration(tri_span)[2] is not None:
            return tri_span
        for dur in (160, 80, 40, 20, 10):
            if dur <= tri_span:
                return dur
        return 10
    if (
        next_tick < beat_end
        and (next_tick % 60 != 0)
        and (relative_tick // 240) < (next_tick // 240)
    ):
        local_span = min(local_span, ((next_tick // 240) * 240) - relative_tick)
    if local_span <= 240 and type_for_duration(local_span)[0] is not None:
        return local_span
    if beat_unit >= 720 and local_span == 720:
        return 720
    duration = min(_default_grid_duration(relative_tick, beat_unit), local_span)
    for val in range(duration, 0, -1):
        if type_for_duration(val)[0] is not None:
            return val
    return 10


@lru_cache(maxsize=2048)
def _decompose_rest_duration(duration: int) -> tuple[int, ...]:
    if duration <= 0:
        return ()
    if duration % 15 == 0:
        supported = _STRAIGHT_DURATIONS
    elif duration % 10 == 0:
        supported = _TRIPLET_DURATIONS
    else:
        supported = _ALL_DURATIONS
    decompositions: list[list[int] | None] = [None] * (duration + 1)
    decompositions[0] = []
    for total in range(1, duration + 1):
        candidates = [
            [segment, *decompositions[total - segment]]
            for segment in supported
            if segment <= total and decompositions[total - segment] is not None
        ]
        if candidates:
            decompositions[total] = min(
                candidates, key=lambda candidate: (len(candidate), [-x for x in candidate])
            )
    segments = decompositions[duration]
    if segments is None:
        raise ValueError(f'rest duration {duration} cannot be notated exactly')
    return tuple(segments)


def _decompose_with_split(duration: int) -> list[int]:
    if duration <= 1920:
        return list(_decompose_rest_duration(duration))
    out: list[int] = []
    rem = duration
    while rem > 1920:
        out.append(1920)
        rem -= 1920
    if rem > 0:
        out.extend(_decompose_rest_duration(rem))
    return out


def _can_emit_half_rest(cur: int, rem: int, beat_unit: int, bar_meter: tuple[int, int]) -> bool:
    if beat_unit != TPQ or rem < 2 * TPQ:
        return False
    if bar_meter == (4, 4):
        return cur in (0, 2 * TPQ)
    if bar_meter in ((3, 4), (2, 2)):
        return cur == 0
    if bar_meter == (5, 4):
        return cur in (0, TPQ, 3 * TPQ)
    if bar_meter in ((6, 4), (7, 4)):
        return cur in (0, 2 * TPQ, 4 * TPQ)
    return False


def rest_segments(
    start_tick: int,
    duration: int,
    beat_unit: int,
    bar_meter: tuple[int, int] = (4, 4),
) -> list[int]:
    """Split a rest span into beat-aligned, notatable rest durations."""
    if start_tick < 0:
        raise ValueError('rest start tick cannot be negative')
    if duration <= 0:
        raise ValueError('rest duration must be positive')

    segments: list[int] = []
    cur = start_tick
    rem = duration
    while rem > 0:
        if _can_emit_half_rest(cur, rem, beat_unit, bar_meter):
            segments.append(2 * TPQ)
            cur += 2 * TPQ
            rem -= 2 * TPQ
            continue
        next_beat = ((cur // beat_unit) + 1) * beat_unit
        chunk = min(rem, next_beat - cur)
        in_beat = cur % beat_unit
        end_tick = cur + chunk
        # Keep straight half-beat (240) & triplet-8th (160/320) boundaries clean
        if in_beat % TPQ == 0 and chunk == 320:
            segments.append(320)
        elif in_beat % TPQ in (160, 320) and chunk == 320 and (in_beat + chunk) % TPQ == 0:
            segments.extend([160, 160])
        elif in_beat % 240 != 0:
            next_half = ((cur // 240) + 1) * 240
            if end_tick > next_half:
                first_part = next_half - cur
                segments.extend(_decompose_with_split(first_part))
                cur = next_half
                rem -= first_part
                continue
            segments.extend(_decompose_with_split(chunk))
        elif end_tick % 60 != 0 and ((end_tick // 240) * 240) > cur:
            split_pt = (end_tick // 240) * 240
            segments.extend(_decompose_with_split(split_pt - cur))
            segments.extend(_decompose_with_split(end_tick - split_pt))
        else:
            segments.extend(_decompose_with_split(chunk))
        cur += chunk
        rem -= chunk
    return segments


@dataclass(slots=True)
class VoiceSlot:
    """Single chord/note or rest slot within one bar and one voice."""

    tick: int
    duration: int
    is_rest: bool = False
    is_measure_rest: bool = False
    notes: tuple[ScoreNote, ...] = ()
    note_type: str | None = None
    dots: int = 0
    time_mod: tuple[int, int] | None = None
    beam_levels: dict[int, str] | None = None
    tuplet_mark: str | None = None  # 'start', 'stop', or None


def _dedup_slot_notes(
    notes: list[ScoreNote],
    specs: dict[str, InstrumentSpec],
) -> tuple[ScoreNote, ...]:
    """Keep at most one note per `(display_step, display_octave)` within a voice slot."""
    if len(notes) <= 1:
        return tuple(notes)
    best_by_pos: dict[tuple[str, int], tuple[int, tuple[float, bool, bool, bool, int]]] = {}
    pos_order: list[tuple[str, int]] = []
    for idx, note in enumerate(notes):
        spec = specs[note.label]
        pos = (spec.display_step, int(spec.display_octave))
        rank = (
            float(note.confidence),
            bool(spec.open_hihat_mark),
            spec.notehead == 'normal',
            bool(note.flam),
            int(note.velocity),
        )
        prev = best_by_pos.get(pos)
        if prev is None:
            pos_order.append(pos)
            best_by_pos[pos] = (idx, rank)
        elif rank > prev[1]:
            best_by_pos[pos] = (idx, rank)
    if len(pos_order) == len(notes):
        return tuple(notes)
    return tuple(notes[best_by_pos[pos][0]] for pos in pos_order)


def build_voice_slots(
    bar: ScoreBar,
    voice_id: int,
    specs: dict[str, InstrumentSpec],
    beat_unit: int,
    bar_meter: tuple[int, int] = (4, 4),
) -> list[VoiceSlot]:
    """Materialize a complete, contiguous sequence of slots covering `bar` for `voice_id`."""
    groups: dict[int, list[ScoreNote]] = {}
    for note in bar.notes:
        spec = specs.get(note.label)
        if spec is None or spec.voice != voice_id:
            continue
        tk = max(0, min(bar.duration_ticks - 1, int(note.bar_tick)))
        groups.setdefault(tk, []).append(note)

    if not groups:
        return [
            VoiceSlot(
                tick=0,
                duration=bar.duration_ticks,
                is_rest=True,
                is_measure_rest=True,
            )
        ]

    slots: list[VoiceSlot] = []
    sorted_ticks = sorted(groups)
    cursor = 0
    for idx, rel_tick in enumerate(sorted_ticks):
        if rel_tick > cursor:
            r_cur = cursor
            for seg in rest_segments(cursor, rel_tick - cursor, beat_unit, bar_meter=bar_meter):
                ntype, dots, tmod = type_for_duration(seg)
                slots.append(
                    VoiceSlot(
                        tick=r_cur,
                        duration=seg,
                        is_rest=True,
                        note_type=ntype,
                        dots=dots,
                        time_mod=tmod,
                    )
                )
                r_cur += seg
            cursor = rel_tick

        next_tick = sorted_ticks[idx + 1] if idx + 1 < len(sorted_ticks) else bar.duration_ticks
        dur = written_duration(rel_tick, next_tick, bar.duration_ticks, beat_unit)
        ntype, dots, tmod = type_for_duration(dur)
        slots.append(
            VoiceSlot(
                tick=rel_tick,
                duration=dur,
                is_rest=False,
                notes=_dedup_slot_notes(groups[rel_tick], specs),
                note_type=ntype,
                dots=dots,
                time_mod=tmod,
            )
        )
        cursor = rel_tick + dur

    if cursor < bar.duration_ticks:
        r_cur = cursor
        for seg in rest_segments(
            cursor, bar.duration_ticks - cursor, beat_unit, bar_meter=bar_meter
        ):
            ntype, dots, tmod = type_for_duration(seg)
            slots.append(
                VoiceSlot(
                    tick=r_cur,
                    duration=seg,
                    is_rest=True,
                    note_type=ntype,
                    dots=dots,
                    time_mod=tmod,
                )
            )
            r_cur += seg
    return slots


def annotate_tuplets(slots: list[VoiceSlot], beat_unit: int) -> None:
    """Mark contiguous tuplet start/stop brackets aligned on 240/480/720-tick boundaries."""
    i = 0
    n = len(slots)
    while i < n:
        tmod = slots[i].time_mod
        if tmod is None or slots[i].is_measure_rest:
            i += 1
            continue
        beat_idx = slots[i].tick // beat_unit
        j = i + 1
        while j < n and slots[j].time_mod == tmod and (slots[j].tick // beat_unit) == beat_idx:
            j += 1
        if j - i >= 2:
            # Split contiguous tuplet blocks cleanly at quarter / half-beat units when exact
            k = i
            while k < j:
                acc = 0
                has_note = False
                m = k
                while m < j:
                    acc += slots[m].duration
                    if not slots[m].is_rest:
                        has_note = True
                    if m > k and acc in (240, 480, 720):
                        if has_note:
                            slots[k].tuplet_mark = 'start'
                            slots[m].tuplet_mark = 'stop'
                        k = m + 1
                        break
                    m += 1
                else:
                    if m - 1 > k and has_note and acc % 240 == 0:
                        slots[k].tuplet_mark = 'start'
                        slots[m - 1].tuplet_mark = 'stop'
                    break
        i = j


def annotate_beams(
    slots: list[VoiceSlot],
    beat_unit: int,
    *,
    bar_meter: tuple[int, int] = (4, 4),
    voice_id: int = 1,
) -> None:
    """Assign primary and subdivided MusicXML beam tags (half-bar 8ths in 4/4 & 2/4 Voice 1)."""
    use_half_bar_8ths = voice_id == 1 and beat_unit == TPQ and bar_meter in ((4, 4), (2, 4))
    beat_is_pure_eighth: dict[int, bool] = {}
    if use_half_bar_8ths:
        by_beat: dict[int, list[VoiceSlot]] = {}
        for slot in slots:
            if not slot.is_measure_rest:
                by_beat.setdefault(slot.tick // beat_unit, []).append(slot)
        for q_idx, b_slots in by_beat.items():
            has_note = False
            ok = True
            for slot in b_slots:
                if slot.is_rest:
                    if slot.duration < 240 or slot.time_mod is not None:
                        ok = False
                        break
                else:
                    has_note = True
                    if slot.note_type != 'eighth' or slot.dots != 0 or slot.time_mod is not None:
                        ok = False
                        break
            beat_is_pure_eighth[q_idx] = has_note and ok

    def _beam_group_key(slot: VoiceSlot) -> tuple[str, int]:
        q_idx = slot.tick // beat_unit
        if use_half_bar_8ths:
            pair_base = (q_idx // 2) * 2
            if beat_is_pure_eighth.get(pair_base, False) and beat_is_pure_eighth.get(
                pair_base + 1, False
            ):
                return ('half', q_idx // 2)
        return ('beat', q_idx)

    i = 0
    n = len(slots)
    while i < n:
        s_i = slots[i]
        depth_i = _BEAM_DEPTH.get(s_i.note_type or '', 0)
        if s_i.is_rest or depth_i == 0:
            i += 1
            continue
        group_i = _beam_group_key(s_i)
        run = [i]
        j = i + 1
        while j < n:
            s_prev = slots[run[-1]]
            s_cur = slots[j]
            depth_cur = _BEAM_DEPTH.get(s_cur.note_type or '', 0)
            if (
                s_cur.is_rest
                or depth_cur == 0
                or _beam_group_key(s_cur) != group_i
                or s_cur.tick != s_prev.tick + s_prev.duration
            ):
                break
            run.append(j)
            j += 1

        if len(run) >= 2:
            max_depth = max(_BEAM_DEPTH[slots[idx].note_type or ''] for idx in run)
            for idx in run:
                slots[idx].beam_levels = {}
            for level in range(1, max_depth + 1):
                r_len = len(run)
                pos = 0
                while pos < r_len:
                    d_pos = _BEAM_DEPTH[slots[run[pos]].note_type or '']
                    if d_pos < level:
                        pos += 1
                        continue
                    end = pos + 1
                    while end < r_len and _BEAM_DEPTH[slots[run[end]].note_type or ''] >= level:
                        end += 1
                    if end - pos >= 2:
                        slots[run[pos]].beam_levels[level] = 'begin'  # type: ignore[index]
                        for mid in range(pos + 1, end - 1):
                            slots[run[mid]].beam_levels[level] = 'continue'  # type: ignore[index]
                        slots[run[end - 1]].beam_levels[level] = 'end'  # type: ignore[index]
                    elif level >= 2:
                        slot_cur = slots[run[pos]]
                        if pos == 0:
                            hook = 'forward hook'
                        elif pos == r_len - 1:
                            hook = 'backward hook'
                        else:
                            sub_unit = max(30, 240 // (1 << (level - 2)))
                            if slot_cur.tick % sub_unit == 0:
                                hook = 'forward hook'
                            elif (slot_cur.tick + slot_cur.duration) % sub_unit == 0:
                                hook = 'backward hook'
                            elif (slots[run[pos - 1]].tick // sub_unit) == (
                                slot_cur.tick // sub_unit
                            ):
                                hook = 'backward hook'
                            else:
                                hook = 'forward hook'
                        slot_cur.beam_levels[level] = hook  # type: ignore[index]
                    pos = end
        i = j


def bar_hand_labels_by_tick(
    bar: ScoreBar,
    specs: dict[str, InstrumentSpec],
) -> dict[int, set[str]]:
    """Map bar-relative tick to the distinct hand-played labels active at that tick."""
    hand_by_tick: dict[int, set[str]] = {}
    max_tk = max(0, bar.duration_ticks - 1)
    for note in bar.notes:
        spec = specs.get(note.label)
        if spec is None or not spec.uses_hand:
            continue
        tk = max(0, min(max_tk, int(note.bar_tick)))
        hand_by_tick.setdefault(tk, set()).add(note.label)
    return hand_by_tick


def resolve_flam_note(
    slot: VoiceSlot,
    specs: dict[str, InstrumentSpec],
    hand_labels_by_tick: dict[int, set[str]] | None = None,
) -> ScoreNote | None:
    """Return the note to engrave as a flam when instrument & two-hand constraints allow."""
    hand_count = (
        len(hand_labels_by_tick.get(slot.tick, ()))
        if hand_labels_by_tick is not None
        else sum(
            1 for n in slot.notes if (sp := specs.get(n.label)) is not None and sp.uses_hand
        )
    )
    for note in slot.notes:
        if not note.flam:
            continue
        spec = specs.get(note.label)
        if spec is None or not spec.allow_flam:
            continue
        if spec.uses_hand and hand_count != 1:
            continue
        return note
    return None
