"""Zero-dependency adapters converting common pipeline outputs into `rhythmquant` types."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .types import BarSpan, Event


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def bars_from_bar_grid(grid: Any) -> list[BarSpan]:
    """Convert a `BarGrid`-like object or dictionary into a list of `BarSpan` entries."""
    downbeats = [float(t) for t in (_field(grid, 'downbeat_times', ()) or ())]
    if not downbeats:
        raise ValueError('grid must contain at least one downbeat time')

    beat_times = [float(t) for t in (_field(grid, 'beat_times', ()) or ())]
    raw_meters = _field(grid, 'bar_meters')
    n_bars = len(downbeats)
    if raw_meters is not None and len(raw_meters) == n_bars:
        meters = [(int(m[0]), int(m[1])) for m in raw_meters]
    else:
        num = int(_field(grid, 'numerator', 4))
        den = int(_field(grid, 'denominator', 4))
        meters = [(num, den)] * n_bars

    bpm = max(float(_field(grid, 'bpm', 120.0)), 20.0)
    end_fallback = beat_times[-1] if beat_times and beat_times[-1] > downbeats[-1] + 1e-4 else None

    spans: list[BarSpan] = []
    for idx in range(n_bars):
        start = downbeats[idx]
        num, den = meters[idx]
        if idx + 1 < n_bars:
            end = downbeats[idx + 1]
        elif end_fallback is not None:
            end = end_fallback
        else:
            end = start + 60.0 / bpm * (num * 4.0 / den)
        if end <= start + 1e-4:
            end = start + 60.0 / max(bpm, 40.0) * (num * 4.0 / den)
        spans.append(
            BarSpan(
                start_seconds=start,
                end_seconds=end,
                numerator=num,
                denominator=den,
                bar_index=idx,
            )
        )
    return spans


def bars_from_dicts(
    bars: Sequence[Mapping[str, Any]],
    *,
    default_numerator: int = 4,
    default_denominator: int = 4,
) -> list[BarSpan]:
    """Convert `[{'start_seconds': ..., 'end_seconds': ...}, ...]` dicts into `BarSpan`s."""
    spans: list[BarSpan] = []
    for idx, item in enumerate(bars):
        start = float(
            item['start_seconds'] if 'start_seconds' in item else item['audio_start_seconds']
        )
        end = float(item['end_seconds'] if 'end_seconds' in item else item['audio_end_seconds'])
        num = int(item.get('numerator', default_numerator))
        den = int(item.get('denominator', default_denominator))
        bar_idx = int(item['bar_index']) if 'bar_index' in item else idx
        spans.append(
            BarSpan(
                start_seconds=start,
                end_seconds=end,
                numerator=num,
                denominator=den,
                bar_index=bar_idx,
            )
        )
    return spans


def events_from_transcription(events: Sequence[Mapping[str, Any]]) -> list[Event]:
    """Expand transcription event dictionaries into flat `rhythmquant.Event` items."""
    flat: list[Event] = []
    for idx, item in enumerate(events):
        t = float(item['onset_seconds'] if 'onset_seconds' in item else item['time_seconds'])
        conf = float(item.get('confidence', 1.0))
        vel = int(item.get('velocity', 100))
        base_id = item.get('event_id')

        if 'label' in item:
            labels = [str(item['label'])]
        else:
            labels = [str(lbl) for lbl in item.get('labels', ())]

        for k, lbl in enumerate(labels):
            ev_id = str(base_id) if (base_id is not None and len(labels) == 1) else f'ev-{idx}-{k}'
            flat.append(
                Event(
                    time_seconds=t,
                    label=lbl,
                    confidence=conf,
                    velocity=vel,
                    event_id=ev_id,
                )
            )
    return flat
