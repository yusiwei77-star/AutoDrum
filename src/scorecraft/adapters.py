"""Model-agnostic boundary adapters converting external quantizer bars into `ScoreBar`s."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .types import TPQ, ScoreBar, ScoreNote, SwingSpec


def _coerce_label(raw_label: Any) -> str:
    if hasattr(raw_label, 'value'):
        return str(raw_label.value)
    return str(raw_label)


def _convert_bar(bar: Any, index: int, running_tick: int) -> tuple[ScoreBar, int]:
    if isinstance(bar, Mapping):
        num = int(bar.get('numerator', 4))
        den = int(bar.get('denominator', 4))
        dur_ticks = int(bar.get('duration_ticks', max(1, round(num * TPQ * 4 / den))))
        start_tick = int(bar.get('start_tick', running_tick))
        bar_num = int(bar.get('bar_number', int(bar.get('bar_index', index)) + 1))
        raw_notes = bar.get('events') or bar.get('notes') or bar.get('hits') or ()
        start_sec = bar.get('start_seconds')
        end_sec = bar.get('end_seconds')
    else:
        num = int(getattr(bar, 'numerator', 4))
        den = int(getattr(bar, 'denominator', 4))
        dur_ticks = int(getattr(bar, 'duration_ticks', max(1, round(num * TPQ * 4 / den))))
        start_tick = int(getattr(bar, 'start_tick', running_tick))
        if hasattr(bar, 'bar_number'):
            bar_num = int(bar.bar_number)
        elif hasattr(bar, 'bar_index'):
            bar_num = int(bar.bar_index) + 1
        else:
            bar_num = index + 1
        raw_notes = (
            getattr(bar, 'notes', None)
            or getattr(bar, 'events', None)
            or getattr(bar, 'hits', None)
            or ()
        )
        start_sec = getattr(bar, 'start_seconds', None)
        end_sec = getattr(bar, 'end_seconds', None)

    notes: list[ScoreNote] = []
    for item in raw_notes:
        if isinstance(item, Mapping):
            tick = int(item['bar_tick']) if 'bar_tick' in item else int(item['tick']) - start_tick
            label = _coerce_label(item['label'] if 'label' in item else item['drum_class'])
            notes.append(
                ScoreNote(
                    bar_tick=max(0, tick),
                    label=label,
                    duration_ticks=int(item.get('duration_ticks', 120)),
                    velocity=int(item.get('velocity', 90)),
                    confidence=float(item.get('confidence', 1.0)),
                    flam=bool(item.get('flam', False)),
                    double_stroke=bool(item.get('double_stroke', False)),
                    note_id=item.get('event_id') or item.get('candidate_id'),
                )
            )
        else:
            if hasattr(item, 'bar_tick'):
                bar_tick = int(item.bar_tick)
            else:
                bar_tick = int(item.tick) - start_tick
            if hasattr(item, 'label'):
                label = _coerce_label(item.label)
            else:
                label = _coerce_label(item.drum_class)
            nid = getattr(item, 'note_id', None)
            if nid is None:
                nid = getattr(item, 'event_id', getattr(item, 'candidate_id', None))
            notes.append(
                ScoreNote(
                    bar_tick=max(0, bar_tick),
                    label=label,
                    duration_ticks=int(getattr(item, 'duration_ticks', 120)),
                    velocity=int(getattr(item, 'velocity', 90)),
                    confidence=float(getattr(item, 'confidence', 1.0)),
                    flam=bool(getattr(item, 'flam', False)),
                    double_stroke=bool(getattr(item, 'double_stroke', False)),
                    note_id=None if nid is None else str(nid),
                )
            )

    sb = ScoreBar(
        bar_number=bar_num,
        start_tick=start_tick,
        duration_ticks=dur_ticks,
        numerator=num,
        denominator=den,
        notes=tuple(notes),
        start_seconds=None if start_sec is None else float(start_sec),
        end_seconds=None if end_sec is None else float(end_sec),
    )
    return sb, start_tick + dur_ticks


def bars_from_quantized_bars(bars: Sequence[Any]) -> tuple[ScoreBar, ...]:
    """Convert `rhythmquant.QuantizedBar` or legacy `BarHypothesis` objects into `ScoreBar`s."""
    out: list[ScoreBar] = []
    running_tick = 0
    for idx, bar in enumerate(bars):
        if isinstance(bar, ScoreBar):
            out.append(bar)
            running_tick = bar.start_tick + bar.duration_ticks
        else:
            sb, running_tick = _convert_bar(bar, idx, running_tick)
            out.append(sb)
    return tuple(out)


def bars_from_dicts(bar_dicts: Sequence[Mapping[str, Any]]) -> tuple[ScoreBar, ...]:
    """Convert serialized bar dictionaries into `ScoreBar` instances."""
    return bars_from_quantized_bars(bar_dicts)


def from_rhythmquant(
    result: Any,
) -> tuple[tuple[ScoreBar, ...], tuple[ScoreBar, ...], SwingSpec]:
    """Extract `(score_bars, playback_bars, swing)` from a `rhythmquant.QuantizeResult`."""
    score_bars = bars_from_quantized_bars(result.score_bars)
    playback_bars = bars_from_quantized_bars(result.playback_bars)
    diag = getattr(result, 'diagnostics', None)
    sw_obj = getattr(diag, 'swing', None) if diag is not None else None
    if sw_obj is None:
        swing = SwingSpec()
    else:
        raw_mode = getattr(sw_obj, 'mode', 'NONE')
        mode: Literal['NONE', 'SW16', 'SW8'] = (
            raw_mode if raw_mode in ('SW16', 'SW8') else 'NONE'
        )
        swing = SwingSpec(
            mode=mode,
            playback_ratio=getattr(sw_obj, 'playback_ratio', None),
            swing8_feel_ratio=getattr(sw_obj, 'swing8_feel_ratio', None),
        )
    return score_bars, playback_bars, swing
