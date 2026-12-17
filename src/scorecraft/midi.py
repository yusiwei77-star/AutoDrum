"""Standard MIDI File reader and writer driven by `NotationProfile`."""
from __future__ import annotations

import math
import struct
from bisect import bisect_right
from collections.abc import Callable, Sequence
from pathlib import Path

from .presets import STANDARD_PERCUSSION_KIT
from .types import TPQ, NotationProfile, ScoreBar


def _vlq_uncached(value: int) -> bytes:
    if value == 0:
        return b'\x00'
    parts = [value & 0x7F]
    value >>= 7
    while value:
        parts.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(parts))


_VLQ_CACHE: tuple[bytes, ...] = tuple(_vlq_uncached(i) for i in range(2049))


def _vlq(value: int) -> bytes:
    return _VLQ_CACHE[value] if 0 <= value <= 2048 else _vlq_uncached(value)


# Bar lines may sit this far from the recording: about one DrumUNet frame (5.8 ms), the precision
# of the bar times themselves, so their jitter does not turn into tempo changes.
TEMPO_MAP_TOLERANCE_SECONDS = 0.005
# Tempos DAWs accept; a bar that would need more (e.g. a very short lead-in) is caught up by the
# next bar instead.
_MIN_BPM, _MAX_BPM = 20.0, 400.0
_FASTEST_US, _SLOWEST_US = round(60_000_000 / _MAX_BPM), round(60_000_000 / _MIN_BPM)


def _tempo_us(bpm: float) -> int:
    return round(60_000_000 / max(_MIN_BPM, min(_MAX_BPM, bpm)))


def _bar_lines(bars: Sequence[ScoreBar]) -> list[tuple[int, float]]:
    """`(tick, seconds)` of every bar line whose real time is known, in order."""
    lines: list[tuple[int, float]] = []
    for bar in bars:
        start, end = bar.start_seconds, bar.end_seconds
        if start is None or end is None or end <= start + 1e-4 or bar.duration_ticks <= 0:
            continue
        if lines and bar.start_tick < lines[-1][0]:
            continue
        if not lines or bar.start_tick > lines[-1][0]:
            lines.append((bar.start_tick, start))
        lines.append((bar.start_tick + bar.duration_ticks, end))
    return lines


def _fit_tempo_map(
    lines: list[tuple[int, float]], ticks_per_quarter: int, start_us: int
) -> list[tuple[int, int]]:
    """Fewest tempo changes that keep every bar line within the tolerance of its real time."""
    tempos = [(0, start_us)]
    if len(lines) < 2:
        return tempos
    tick = lines[0][0]
    seconds = tick * start_us / 1e6 / ticks_per_quarter  # MIDI time at `tick`
    origin = lines[0][1] - seconds  # recording time at MIDI time 0
    tolerance = TEMPO_MAP_TOLERANCE_SECONDS
    i = 0
    while i < len(lines) - 1:
        # One tempo covers as many bar lines as it can keep in tolerance; it hits the last of them
        # as closely as allowed, so the next tempo starts on time.
        lo, hi, end, us = _FASTEST_US, _SLOWEST_US, i + 1, None
        for j in range(i + 1, len(lines)):
            quarters = (lines[j][0] - tick) / ticks_per_quarter
            target = lines[j][1] - origin - seconds
            j_lo = max(lo, math.ceil((target - tolerance) * 1e6 / quarters))
            j_hi = min(hi, math.floor((target + tolerance) * 1e6 / quarters))
            if j_lo > j_hi:
                break
            lo, hi, end = j_lo, j_hi, j
            us = min(hi, max(lo, round(target * 1e6 / quarters)))
        quarters = (lines[end][0] - tick) / ticks_per_quarter
        if us is None:  # out of reach within the tempo limits: get as close as possible
            target = lines[end][1] - origin - seconds
            exact = round(target * 1e6 / quarters) if target > 0 else _FASTEST_US
            us = min(_SLOWEST_US, max(_FASTEST_US, exact))
        if us != tempos[-1][1]:
            if tempos[-1][0] == tick:
                tempos[-1] = (tick, us)
            else:
                tempos.append((tick, us))
        tick, seconds, i = lines[end][0], seconds + quarters * us / 1e6, end
    return tempos


def _read_vlq(data: bytes, position: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[position]
        position += 1
        value = (value << 7) | (byte & 0x7F)
        if byte & 0x80 == 0:
            return value, position


def write_midi(
    path: Path | str,
    bars: Sequence[ScoreBar],
    bpm: float,
    ticks_per_quarter: int = TPQ,
    *,
    profile: NotationProfile = STANDARD_PERCUSSION_KIT,
    numerator: int = 4,
    denominator: int = 4,
    tempo_map: bool = True,
) -> Path:
    """Write a Standard MIDI File (Type 0) track from `ScoreBar` bars and `NotationProfile`.

    With `tempo_map`, bars that carry `start_seconds`/`end_seconds` get the fewest tempo changes
    that keep every bar line within `TEMPO_MAP_TOLERANCE_SECONDS` of its real time (counted from
    the first such bar), so the file lines up with the recording; other bars play at `bpm`.
    """
    if not 1 <= numerator <= 255:
        raise ValueError('MIDI time-signature numerator must be between 1 and 255')
    if denominator <= 0 or denominator & (denominator - 1):
        raise ValueError('MIDI time-signature denominator must be a power of two')
    if not 1 <= profile.midi_channel <= 16:
        raise ValueError('NotationProfile midi_channel must be between 1 and 16')

    out_path = Path(path)
    default_den = 8 if denominator == 8 else 4
    current_meter = (
        bars[0].resolved_meter(numerator, default_den, ticks_per_quarter=ticks_per_quarter)
        if bars
        else (numerator, default_den)
    )
    events: list[tuple[int, int, bytes]] = []
    tempo_us = _tempo_us(float(bpm))
    tempos = (
        _fit_tempo_map(_bar_lines(bars), ticks_per_quarter, tempo_us)
        if tempo_map
        else [(0, tempo_us)]
    )
    events.append(
        (
            0,
            1,
            b'\xff\x58\x04'
            + bytes([current_meter[0], current_meter[1].bit_length() - 1, 24, 8]),
        )
    )

    ch = int(profile.midi_channel) - 1
    note_on_status = 0x90 | ch
    note_off_status = 0x80 | ch
    specs = profile.instruments
    pending_notes: list[tuple[int, int, int, int]] = []
    ticks_by_pitch: dict[int, set[int]] = {}

    for bar in bars:
        bar_meter = bar.resolved_meter(
            numerator, default_den, ticks_per_quarter=ticks_per_quarter
        )
        if bar_meter != current_meter:
            events.append(
                (
                    bar.start_tick,
                    1,
                    b'\xff\x58\x04'
                    + bytes([bar_meter[0], bar_meter[1].bit_length() - 1, 24, 8]),
                )
            )
            current_meter = bar_meter

        for note in bar.notes:
            spec = specs.get(note.label)
            if spec is None:
                continue
            midi_note = int(spec.midi_note) & 0x7F
            vel = max(1, min(127, int(note.velocity)))
            abs_tick = bar.start_tick + max(0, int(note.bar_tick))
            dur = max(1, min(int(note.duration_ticks), 60))
            pending_notes.append((abs_tick, midi_note, vel, dur))
            ticks_by_pitch.setdefault(midi_note, set()).add(abs_tick)

    next_by_pitch: dict[int, dict[int, int]] = {}
    off_payload_by_pitch: dict[int, bytes] = {}
    for midi_note, tick_set in ticks_by_pitch.items():
        off_payload_by_pitch[midi_note] = bytes((note_off_status, midi_note, 0))
        if len(tick_set) > 1:
            sorted_ticks = sorted(tick_set)
            next_by_pitch[midi_note] = {
                sorted_ticks[idx_t]: sorted_ticks[idx_t + 1]
                for idx_t in range(len(sorted_ticks) - 1)
            }

    for abs_tick, midi_note, vel, dur in pending_notes:
        events.append((abs_tick, 3, bytes((note_on_status, midi_note, vel))))
        next_map = next_by_pitch.get(midi_note)
        next_same = next_map.get(abs_tick) if next_map is not None else None
        off_tick = (
            abs_tick + dur
            if next_same is None
            else max(abs_tick + 1, min(abs_tick + dur, next_same))
        )
        events.append((off_tick, 2, off_payload_by_pitch[midi_note]))

    events.extend((tick, 0, b'\xff\x51\x03' + us.to_bytes(3, 'big')) for tick, us in tempos)
    events.sort(key=lambda item: (item[0], item[1]))
    track = bytearray()
    previous = 0
    for tick, _, payload in events:
        track.extend(_vlq(max(0, tick - previous)))
        track.extend(payload)
        previous = tick
    track.extend(b'\x00\xff\x2f\x00')
    header = b'MThd' + struct.pack('>IHHH', 6, 0, 1, ticks_per_quarter)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + b'MTrk' + struct.pack('>I', len(track)) + track)
    return out_path


def _parse_smf(
    path: Path | str,
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int]],
    list[tuple[int, int, int]],
    int,
]:
    data = Path(path).read_bytes()
    if data[:4] != b'MThd':
        raise ValueError('not a MIDI file')
    header_length, _format, tracks, division = struct.unpack('>IHHH', data[4:14])
    if division & 0x8000:
        raise ValueError('SMPTE time division not supported')
    position = 8 + header_length
    note_ons: list[tuple[int, int, int, int]] = []
    tempo_events: list[tuple[int, int]] = []
    time_sigs: list[tuple[int, int, int]] = []
    for _ in range(tracks):
        if data[position : position + 4] != b'MTrk':
            raise ValueError('invalid MIDI track')
        length = int.from_bytes(data[position + 4 : position + 8], 'big')
        track = data[position + 8 : position + 8 + length]
        position += 8 + length
        cursor = 0
        tick = 0
        running = None
        while cursor < len(track):
            delta, cursor = _read_vlq(track, cursor)
            tick += delta
            status = track[cursor]
            if status < 0x80:
                if running is None:
                    raise ValueError('invalid MIDI running status')
                status = running
            else:
                cursor += 1
                running = status
            if status == 0xFF:
                meta_type = track[cursor]
                cursor += 1
                size, cursor = _read_vlq(track, cursor)
                payload = track[cursor : cursor + size]
                cursor += size
                if meta_type == 0x51 and size == 3:
                    tempo_events.append((tick, int.from_bytes(payload, 'big')))
                elif meta_type == 0x58 and size >= 2:
                    time_sigs.append((tick, payload[0], 2 ** payload[1]))
                continue
            if status in (0xF0, 0xF7):
                size, cursor = _read_vlq(track, cursor)
                cursor += size
                continue
            event = status & 0xF0
            event_channel = status & 0x0F
            data_length = 1 if event in (0xC0, 0xD0) else 2
            payload = track[cursor : cursor + data_length]
            cursor += data_length
            if event == 0x90 and len(payload) == 2 and payload[1] > 0:
                note_ons.append((tick, payload[0], payload[1], event_channel))
    note_ons.sort()
    tempo_events.sort()
    time_sigs.sort()
    if not tempo_events or tempo_events[0][0] > 0:
        tempo_events.insert(0, (0, 500_000))
    return note_ons, tempo_events, time_sigs, division


def _tick_seconds(tempo_events: list[tuple[int, int]], division: int) -> list[tuple[int, float]]:
    segments: list[tuple[int, float]] = []
    seconds = 0.0
    for index, (tick, _tempo) in enumerate(tempo_events):
        if index > 0:
            prev_tick, prev_tempo = tempo_events[index - 1]
            seconds += (tick - prev_tick) * prev_tempo / 1_000_000 / division
        segments.append((tick, seconds))
    return segments


def seconds_converter(tempo_events: list[tuple[int, int]], division: int) -> Callable[[int], float]:
    """Build a tempo-map-aware tick-to-seconds converter."""
    segments = _tick_seconds(tempo_events, division)
    seg_ticks = [seg_tick for seg_tick, _seg_seconds in segments]
    seg_secs = [seg_seconds for _seg_tick, seg_seconds in segments]
    tempos = [tempo for _tick, tempo in tempo_events]

    def convert(tick: int) -> float:
        idx = max(0, bisect_right(seg_ticks, tick) - 1)
        return seg_secs[idx] + (tick - seg_ticks[idx]) * tempos[idx] / 1_000_000 / division

    return convert


def read_midi_notes(
    path: Path | str, *, channel: int | None = None
) -> list[tuple[float, int, int]]:
    """Return `(time_seconds, note, velocity)` for MIDI `note_on` events."""
    note_ons, tempo_events, _time_sigs, division = _parse_smf(path)
    convert = seconds_converter(tempo_events, division)
    return [
        (convert(tick), note, velocity)
        for tick, note, velocity, event_channel in note_ons
        if channel is None or event_channel == channel
    ]


def read_midi_meta(
    path: Path | str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]], int]:
    """Return `(tempo_events, time_sigs, ticks_per_beat)` for grid comparison."""
    _notes, tempo_events, time_sigs, division = _parse_smf(path)
    if not time_sigs:
        time_sigs = [(0, 4, 4)]
    return tempo_events, time_sigs, division
