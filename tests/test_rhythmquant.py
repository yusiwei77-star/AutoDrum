"""Unit, behavioral switch, adapter, and CLI tests for `rhythmquant`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autodrum.cli import main as cli_main
from bardecoder import BarGrid
from rhythmquant import (
    TPQ,
    BarSpan,
    Event,
    QuantizeConfig,
    QuantizeResult,
    bars_from_bar_grid,
    bars_from_dicts,
    detect_swing,
    estimate_quarter_debias,
    events_from_transcription,
    get_rhythmquant_backend,
    quantize_song,
    warmup_rhythm_quantizer,
)
from tests.test_drumunet import _save_dummy_drumunet_ckpt, _tiny_cfg


def _uniform_bars(n_bars: int, bar_sec: float = 2.0, num: int = 4, den: int = 4) -> list[BarSpan]:
    return [
        BarSpan(i * bar_sec, (i + 1) * bar_sec, numerator=num, denominator=den, bar_index=i)
        for i in range(n_bars)
    ]


def test_rhythmquant_is_standalone_and_drum_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, rhythmquant; '
                "assert 'torch' not in sys.modules; "
                "assert 'numba' not in sys.modules; "
                "assert 'drumunet' not in sys.modules; "
                "assert 'bardecoder' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    pkg_dir = Path(__file__).resolve().parent.parent / 'src' / 'rhythmquant'
    for src_file in (*pkg_dir.glob('*.py'), *pkg_dir.glob('*.c')):
        assert 'drum' not in src_file.name.lower()
        assert 'drum' not in src_file.read_text(encoding='utf-8').lower()

    with pytest.raises(ValueError):
        quantize_song([], [])
    with pytest.raises(ValueError):
        BarSpan(1.0, 1.0)
    with pytest.raises(ValueError):
        BarSpan(0.0, 1.0, denominator=3)


def test_quantize_subdivisions_and_compound_odd_meters() -> None:
    # Generic labels (`C4`, `G4`) across straight 16th, T8 triplet, 6/8 compound, 5/8 odd
    bars = [
        BarSpan(0.0, 2.0, 4, 4, 0),
        BarSpan(2.0, 4.0, 4, 4, 1),
        BarSpan(4.0, 5.5, 6, 8, 2),  # 1440 ticks = 2 x 720
        BarSpan(5.5, 6.75, 5, 8, 3),  # 1200 ticks = 5 x 240
    ]
    events = [
        # Bar 0: straight 16ths in beat 0 (0, 120, 240, 360) + slight jitter
        Event(0.005, 'C4'),
        Event(0.128, 'G4'),
        Event(0.252, 'C4'),
        Event(0.370, 'G4'),
        # Bar 1: triplet phrase across beats 0 and 1 (0, 160, 320 ticks per beat)
        Event(2.002, 'C4'),
        Event(2.169, 'C4'),
        Event(2.330, 'C4'),
        Event(2.501, 'C4'),
        Event(2.665, 'C4'),
        Event(2.835, 'C4'),
        # Bar 2: compound 6/8 (dotted quarter = 720 ticks = 0.75 s)
        Event(4.0, 'C4'),
        Event(4.75, 'G4'),
        # Bar 3: odd 5/8 (eighth = 240 ticks = 0.25 s)
        Event(5.5, 'C4'),
        Event(6.25, 'G4'),
    ]
    res = quantize_song(events, bars, QuantizeConfig(debias_quarter_offset=False))
    pb = res.playback_bars

    assert [e.bar_tick for e in pb[0].events] == [0, 120, 240, 360]
    assert pb[0].beat_states[0] == 'S16'
    assert [e.bar_tick for e in pb[1].events[:3]] == [0, 160, 320]
    assert pb[1].beat_states[:2] == ('T8', 'T8')
    assert pb[2].duration_ticks == 1440 and len(pb[2].beat_states) == 2
    assert [e.bar_tick for e in pb[2].events] == [0, 720]
    assert pb[3].duration_ticks == 1200 and len(pb[3].beat_states) == 5
    assert [e.bar_tick for e in pb[3].events] == [0, 720]


def test_debias_quarter_offset_and_clamping() -> None:
    bars = _uniform_bars(8, bar_sec=2.0)  # 1 tick = 2000/1920 = 1.04167 ms
    events_10ms: list[Event] = []
    for bi in range(8):
        for beat in range(4):
            events_10ms.append(Event(bi * 2.0 + beat * 0.5 + 0.010, 'C4'))

    db_ticks, db_ms = estimate_quarter_debias(events_10ms, bars)
    assert db_ms == pytest.approx(10.0, abs=0.2)
    assert db_ticks == pytest.approx(10.0 * 1920.0 / 2000.0, abs=0.2)

    res_on = quantize_song(events_10ms, bars, QuantizeConfig(debias_quarter_offset=True))
    assert res_on.diagnostics.debias_ms == pytest.approx(10.0, abs=0.2)
    assert all(e.bar_tick in (0, 480, 960, 1440) for b in res_on.playback_bars for e in b.events)

    res_off = quantize_song(events_10ms, bars, QuantizeConfig(debias_quarter_offset=False))
    assert res_off.diagnostics.debias_ticks == 0.0

    # +40 ms systematic shift must clamp strictly to +-15 ms
    events_40ms = [
        Event(bi * 2.0 + beat * 0.5 + 0.040, 'C4') for bi in range(8) for beat in range(4)
    ]
    _, db_ms_clamped = estimate_quarter_debias(events_40ms, bars)
    assert db_ms_clamped == pytest.approx(15.0, abs=1e-4)


def test_swing16_and_swing8_feel_detection() -> None:
    bars = _uniform_bars(10, bar_sec=2.0)

    # Tight SW16 groove: straight 8ths (0, 240 ticks) + swung 16th offbeats at 0.625 (= 150 ticks)
    sw16_events: list[Event] = []
    for bi in range(10):
        b0 = bi * 2.0
        for beat in range(4):
            t_q = b0 + beat * 0.5
            sw16_events.append(Event(t_q, 'A4'))
            sw16_events.append(Event(t_q + 0.25 * 0.625, 'A4'))  # 150 ticks
            sw16_events.append(Event(t_q + 0.25, 'A4'))          # 240 ticks
            sw16_events.append(Event(t_q + 0.25 * 1.625, 'A4'))  # 390 ticks

    sw = detect_swing(sw16_events, bars)
    assert sw.mode == 'SW16' and sw.playback_ratio == pytest.approx(0.625, abs=0.01)

    res_sw = quantize_song(sw16_events, bars, QuantizeConfig(detect_swing16=True))
    assert res_sw.diagnostics.swing.mode == 'SW16'
    assert res_sw.playback_bars[0].beat_states[0] == 'SW16'
    # Playback captures 150/390 swung ticks while score outputs canonical 120/360 16ths!
    assert [e.bar_tick for e in res_sw.playback_bars[0].events[:4]] == [0, 150, 240, 390]
    assert [e.bar_tick for e in res_sw.score_bars[0].events[:4]] == [0, 120, 240, 360]

    res_no_sw = quantize_song(sw16_events, bars, QuantizeConfig(detect_swing16=False))
    assert res_no_sw.diagnostics.swing.mode == 'NONE'
    assert all(st != 'SW16' for b in res_no_sw.playback_bars for st in b.beat_states)

    # Straight 16ths must not false-trigger SW16
    straight = [
        Event(bi * 2.0 + k * 0.125, 'A4') for bi in range(8) for k in range(16)
    ]
    assert detect_swing(straight, _uniform_bars(8)).mode == 'NONE'

    # 8th-note shuffle (ratio 0.667) triggers mode='SW8' with straight score 8ths and swung playback
    sw8_events = []
    for bi in range(12):
        for beat in range(4):
            tq = bi * 2.0 + beat * 0.5
            sw8_events.append(Event(tq, 'C4'))
            sw8_events.append(Event(tq + 0.5 * (2.0 / 3.0), 'G4'))
    sw8 = detect_swing(sw8_events, _uniform_bars(12))
    assert sw8.mode == 'SW8'
    assert sw8.playback_ratio == pytest.approx(2.0 / 3.0, abs=0.02)
    assert sw8.swing8_feel_ratio == pytest.approx(2.0 / 3.0, abs=0.02)

    from rhythmquant._numba import has_numba_kernels

    backends_sw8 = ['python', 'native']
    if has_numba_kernels():
        backends_sw8.append('numba')
    old_backend = os.environ.get('RHYTHMQUANT_BACKEND')
    try:
        ref_sw8_doc = None
        for backend in backends_sw8:
            os.environ['RHYTHMQUANT_BACKEND'] = backend
            res_sw8 = quantize_song(
                sw8_events, _uniform_bars(12), QuantizeConfig(detect_swing8=True)
            )
            assert res_sw8.diagnostics.swing.mode == 'SW8'
            assert res_sw8.playback_bars[0].beat_states[0] == 'SW8'
            assert [e.bar_tick for e in res_sw8.playback_bars[0].events[:2]] == [0, 320]
            assert [e.bar_tick for e in res_sw8.score_bars[0].events[:2]] == [0, 240]
            doc_sw8 = res_sw8.to_dict()
            if ref_sw8_doc is None:
                ref_sw8_doc = doc_sw8
            else:
                assert doc_sw8 == ref_sw8_doc

        res_no_sw8 = quantize_song(
            sw8_events, _uniform_bars(12), QuantizeConfig(detect_swing8=False)
        )
        assert res_no_sw8.diagnostics.swing.mode == 'NONE'
    finally:
        if old_backend is None:
            os.environ.pop('RHYTHMQUANT_BACKEND', None)
        else:
            os.environ['RHYTHMQUANT_BACKEND'] = old_backend


def test_optional_toggles_metrical_eb_flam_and_boundary_anticipation() -> None:
    # 1) metrical_hierarchy_prior break-tie test at 179.5 ticks (60.5t from 240, 59.5t from 120)
    bar1 = [BarSpan(0.0, 2.0, 4, 4, 0)]
    t_mid = 179.5 / 1920.0 * 2.0
    t_anchor = 360.0 / 1920.0 * 2.0
    res_met_on = quantize_song(
        [Event(t_mid, 'C4'), Event(t_anchor, 'G4')],
        bar1,
        QuantizeConfig(
            debias_quarter_offset=False,
            metrical_hierarchy_prior=True,
            detect_swing16=False,
            song_subdivision_prior=False,
        ),
    )
    res_met_off = quantize_song(
        [Event(t_mid, 'C4'), Event(t_anchor, 'G4')],
        bar1,
        QuantizeConfig(
            debias_quarter_offset=False,
            metrical_hierarchy_prior=False,
            detect_swing16=False,
            song_subdivision_prior=False,
        ),
    )
    assert res_met_on.playback_bars[0].events[0].bar_tick == 240
    assert res_met_off.playback_bars[0].events[0].bar_tick == 120

    # 2) Flam annotation (>=20 ms and <58 ms duplicate same-label hits collapsed onto 1 flam event;
    # <20 ms micro-double collapses cleanly without false flam flag)
    flam_events = [Event(0.0, 'D3', confidence=0.6), Event(0.028, 'D3', confidence=0.9)]
    res_flam_on = quantize_song(
        flam_events, bar1, QuantizeConfig(debias_quarter_offset=False, annotate_flam=True)
    )
    res_flam_off = quantize_song(
        flam_events, bar1, QuantizeConfig(debias_quarter_offset=False, annotate_flam=False)
    )
    assert len(res_flam_on.playback_bars[0].events) == 1
    assert res_flam_on.playback_bars[0].events[0].flam is True
    assert res_flam_on.diagnostics.flam_count == 1
    assert res_flam_off.playback_bars[0].events[0].flam is False
    assert res_flam_off.diagnostics.flam_count == 0
    assert (
        res_flam_on.playback_bars[0].events[0].bar_tick
        == res_flam_off.playback_bars[0].events[0].bar_tick
    )
    res_submin_flam = quantize_song(
        [Event(0.0, 'D3', confidence=0.6), Event(0.014, 'D3', confidence=0.9)],
        bar1,
        QuantizeConfig(debias_quarter_offset=False, annotate_flam=True),
    )
    assert len(res_submin_flam.playback_bars[0].events) == 1
    assert res_submin_flam.playback_bars[0].events[0].flam is False
    assert res_submin_flam.diagnostics.flam_count == 0

    # 3) Beat anticipation across bar boundary and final-bar clamping
    bars2 = _uniform_bars(2, bar_sec=2.0)
    early_cross = Event(2.0 - 0.012, 'C4')  # anticipates bar 1 beat 0
    early_end = Event(4.0 - 0.012, 'G4')    # clamped to nearest in-bar grid point before song end
    res_b = quantize_song(
        [early_cross, early_end],
        bars2,
        QuantizeConfig(debias_quarter_offset=False, detect_swing16=False),
    )
    assert [e.tick for e in res_b.playback_bars[1].events] == [1920, 1920 + 1840]

    # 4) song_subdivision_prior pulls a borderline T8 bar toward dominant S16 song grid
    bars_eb = _uniform_bars(8, bar_sec=2.0)
    ev_eb = [
        Event(bi * 2.0 + beat * 0.5 + 0.125 * k, 'C4')
        for bi in range(7)
        for beat in range(4)
        for k in range(4)
    ]
    # Bar 7 (4 beats) has hits at (0, 148, 332) ticks -> slightly closer to T8 than S16 per beat
    for beat in range(4):
        base = 14.0 + beat * 0.5
        ev_eb.extend(
            [
                Event(base, 'C4'),
                Event(base + (148.0 / 480.0) * 0.5, 'C4'),
                Event(base + (332.0 / 480.0) * 0.5, 'C4'),
            ]
        )
    res_eb_off = quantize_song(
        ev_eb,
        bars_eb,
        QuantizeConfig(debias_quarter_offset=False, song_subdivision_prior=False, eb_weight=0.05),
    )
    res_eb_on = quantize_song(
        ev_eb,
        bars_eb,
        QuantizeConfig(debias_quarter_offset=False, song_subdivision_prior=True, eb_weight=0.05),
    )
    assert res_eb_off.playback_bars[7].beat_states[0] == 'T8'
    assert res_eb_on.playback_bars[7].beat_states[0] == 'S16'


def test_adapters_and_cli_quantize_end_to_end(tmp_path: Path) -> None:
    grid = BarGrid(
        id='test-120',
        bpm=120.0,
        numerator=4,
        denominator=4,
        beat_times=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        downbeat_times=[0.0, 2.0],
    )
    spans = bars_from_bar_grid(grid)
    assert len(spans) == 2 and spans[0].duration_ticks == 4 * TPQ

    dict_spans = bars_from_dicts([{'start_seconds': 0.0, 'end_seconds': 2.0}])
    assert dict_spans[0].numerator == 4 and dict_spans[0].denominator == 4

    ev_list = events_from_transcription(
        [{'bar_index': 0, 'onset_seconds': 0.5, 'labels': ['kick', 'snare']}]
    )
    assert [e.label for e in ev_list] == ['kick', 'snare']

    res = quantize_song(ev_list, spans)
    doc = res.to_dict()
    assert json.loads(json.dumps(doc))['diagnostics']['swing']['mode'] == 'NONE'

    # CLI --quantize end-to-end
    cfg = _tiny_cfg()
    ckpt = tmp_path / 'cli_q.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, seed=3)
    mel_path = tmp_path / 'mel.npy'
    np.save(
        mel_path,
        np.random.default_rng(31).normal(-28.0, 4.0, size=(3, 128, 480)).astype(np.float32),
    )
    bars_path = tmp_path / 'bars.json'
    bars_path.write_text(
        json.dumps(
            [{'start_seconds': 0.1, 'end_seconds': 1.2}, {'start_seconds': 1.2, 'end_seconds': 2.4}]
        ),
        encoding='utf-8',
    )
    out_dir = tmp_path / 'out_q'
    cli_main(
        [
            '--mel', str(mel_path),
            '--bars', str(bars_path),
            '--weights', str(ckpt),
            '--device', 'cpu',
            '--precision', 'fp32',
            '-o', str(out_dir),
        ]
    )
    cli_doc = json.loads((out_dir / 'mel.json').read_text(encoding='utf-8'))
    assert 'quantized' in cli_doc and len(cli_doc['quantized']['playback_bars']) == 2


def test_rhythmquant_cross_backend_parity_and_many_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._native_loader import discover_vcvars_bat
    from rhythmquant._numba import has_numba_kernels

    if sys.platform != 'win32':
        assert discover_vcvars_bat() is None

    active = warmup_rhythm_quantizer()
    assert active in ('native', 'numba', 'python')
    assert get_rhythmquant_backend() == active

    scenarios: list[tuple[list[BarSpan], list[Event], QuantizeConfig]] = []

    # 1) Mixed 4/4 straight/triplet/fine, 6/8 compound, 5/8 odd + flam + debias + anticipation
    bars_mixed = [
        BarSpan(0.0, 2.0, 4, 4, 0),
        BarSpan(2.0, 4.0, 4, 4, 1),
        BarSpan(4.0, 5.5, 6, 8, 2),
        BarSpan(5.5, 6.75, 5, 8, 3),
        *(BarSpan(6.75 + i * 2.0, 8.75 + i * 2.0, 4, 4, 4 + i) for i in range(8)),
    ]
    ev_mixed = [
        Event(0.012, 'C4', 0.95, 110, 'e0'),
        Event(0.024, 'C4', 0.55, 70, 'e1'),  # 12 ms flam
        Event(0.138, 'G4', 0.80, 90, 'e2'),
        Event(0.261, 'C4', 0.90, 100, 'e3'),
        Event(0.382, 'G4', 0.85, 95, 'e4'),
        Event(2.012, 'C4', 0.90),
        Event(2.178, 'C4', 0.88),
        Event(2.342, 'C4', 0.86),
        Event(4.010, 'C4', 0.90),
        Event(4.762, 'G4', 0.90),
        Event(5.510, 'C4', 0.90),
        Event(6.260, 'G4', 0.90),
        Event(6.735, 'D4', 0.85),  # anticipates bar 4 beat 0 across bar boundary
    ]
    for bi in range(8):
        b0 = 6.75 + bi * 2.0
        for beat in range(4):
            ev_mixed.append(Event(b0 + beat * 0.5 + 0.012, 'C4', 0.92))
            ev_mixed.append(Event(b0 + beat * 0.5 + 0.074, 'E4', 0.78))  # 32nd-ish fill
    scenarios.append((bars_mixed, ev_mixed, QuantizeConfig()))

    # 2) SW16 + >64 unique labels (L=80) to exercise full label fallback beyond bitmask
    bars_sw16 = _uniform_bars(10, bar_sec=2.0)
    ev_sw16: list[Event] = []
    idx = 0
    for bi in range(10):
        b0 = bi * 2.0
        for beat in range(4):
            tq = b0 + beat * 0.5
            for off in (0.0, 0.25 * 0.625, 0.25, 0.25 * 1.625):
                ev_sw16.append(Event(tq + off, f'N_{idx % 80:02d}', 0.85))
                idx += 1
    scenarios.append((bars_sw16, ev_sw16, QuantizeConfig(detect_swing16=True)))

    # 3) SW8 feel metadata + empty events
    bars_sw8 = _uniform_bars(12, bar_sec=2.0)
    ev_sw8 = [
        Event(bi * 2.0 + beat * 0.5 + d, 'K_0' if d == 0.0 else 'K_1', 0.9)
        for bi in range(12)
        for beat in range(4)
        for d in (0.0, 0.5 * (2.0 / 3.0))
    ]
    scenarios.append((bars_sw8, ev_sw8, QuantizeConfig(detect_swing16=True)))
    scenarios.append((_uniform_bars(4), [], QuantizeConfig()))

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    for bars, evs, cfg in scenarios:
        ref_doc = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            assert get_rhythmquant_backend() == backend
            doc = quantize_song(evs, bars, cfg).to_dict()
            if ref_doc is None:
                ref_doc = doc
            else:
                assert doc == ref_doc


def test_flam_physical_label_and_exclusivity_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    from rhythmquant._numba import has_numba_kernels

    bars = [BarSpan(0.0, 2.0, 4, 4)]
    events = [
        # Beat 0: solo snare flam -> kept
        Event(0.0, 'snare', 0.95),
        Event(0.028, 'snare', 0.70),
        # Beat 1: kick + snare both have double hits -> snare kept, kick cleared
        Event(0.5, 'kick', 0.95),
        Event(0.528, 'kick', 0.70),
        Event(0.5, 'snare', 0.95),
        Event(0.528, 'snare', 0.70),
        # Beat 2: hihat_open + snare both have double hits -> four-hand conflict -> both cleared
        Event(1.0, 'hihat_open', 0.95),
        Event(1.028, 'hihat_open', 0.70),
        Event(1.0, 'snare', 0.95),
        Event(1.028, 'snare', 0.70),
        # Beat 3: solo hihat_closed double hit -> ineligible instrument -> cleared
        Event(1.5, 'hihat_closed', 0.95),
        Event(1.528, 'hihat_closed', 0.70),
    ]
    cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        assert res.diagnostics.flam_count == 2
        flam_pairs = [
            (ev.bar_tick, ev.label) for ev in res.score_bars[0].events if ev.flam
        ]
        assert flam_pairs == [(0, 'snare'), (480, 'snare')]
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_default_flam_window_captures_human_flams_and_rejects_wider_rolls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    bars = [BarSpan(0.0, 2.16, 6, 8)]
    events = [
        # Beat 1 (0.36s): 42ms snare pair -> flam
        Event(0.339, 'snare', 0.96),
        Event(0.381, 'snare', 0.98),
        # Beat 3 (1.08s): 54ms tom pair -> flam (within 58ms window)
        Event(1.068, 'tom_high_or_mid', 0.88),
        Event(1.122, 'tom_high_or_mid', 0.96),
        # Beat 5 (1.80s): 63ms snare pair -> outside 58ms window (single main hit)
        Event(1.768, 'snare', 0.92),
        Event(1.831, 'snare', 0.95),
    ]
    cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )
    assert cfg.flam_window_ms == 58.0

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        assert res.diagnostics.flam_count == 2
        flam_pairs = [
            (ev.bar_tick, ev.label) for ev in res.score_bars[0].events if ev.flam
        ]
        assert flam_pairs == [(240, 'snare'), (720, 'tom_high_or_mid')]
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_same_label_32nd_roll_suppresses_flam_while_16th_neighbor_keeps_flam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    bars = [BarSpan(0.0, 2.0, 4, 4)]
    events = [
        # Beat 0 (S32): continuous 32nd/64th snare roll; first two hits merge at tick 0 (28ms)
        # next to a 32nd-note snare at tick 60 (0.0625s) -> flam must be suppressed.
        Event(0.000, 'snare', 0.95),
        Event(0.028, 'snare', 0.92),
        Event(0.0625, 'snare', 0.94),
        Event(0.125, 'snare', 0.95),
        Event(0.1875, 'snare', 0.93),
        # Beat 2 (S16): 54ms snare pair centered on beat 2 followed 16th later -> flam kept.
        Event(0.975, 'snare', 0.94),
        Event(1.029, 'snare', 0.97),
        Event(1.125, 'snare', 0.95),
    ]
    cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        assert res.diagnostics.flam_count == 1
        flam_pairs = [
            (ev.bar_tick, ev.label) for ev in res.score_bars[0].events if ev.flam
        ]
        assert flam_pairs == [(960, 'snare')]
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_continuous_16th_hand_stream_suppresses_interior_flam_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    bars = [
        BarSpan(0.0, 2.0, 4, 4, 0),
        BarSpan(2.0, 4.0, 4, 4, 1),
    ]
    events = [
        # Case 1 (bar 0 beat 0): continuous 16th snare stream -> interior tick 240 flam suppressed
        Event(0.000, 'snare', 0.95),
        Event(0.125, 'snare', 0.94),
        Event(0.235, 'snare', 0.91),
        Event(0.265, 'snare', 0.97),
        Event(0.375, 'snare', 0.95),
        # Case 2 (bar 0 beat 3 -> bar 1 beat 0): alternating 16ths across bar -> suppressed
        Event(1.750, 'hihat_closed', 0.94),
        Event(1.860, 'snare', 0.90),
        Event(1.884, 'snare', 0.96),
        Event(2.000, 'hihat_closed', 0.95),
        # Case 3 (bar 1 beat 1): start of a 16th fill (preceded 480t earlier) -> flam kept
        Event(2.485, 'snare', 0.90),
        Event(2.520, 'snare', 0.97),
        Event(2.625, 'snare', 0.94),
        # Case 4 (bar 1 beat 2): end of a 16th fill (followed 480t later by hand hit) -> flam kept
        Event(2.875, 'hihat_closed', 0.94),
        Event(2.985, 'snare', 0.90),
        Event(3.020, 'snare', 0.97),
        # Case 5 (bar 1 beat 3): flanked only by non-hand 16th kicks -> flam kept
        Event(3.375, 'kick', 0.95),
        Event(3.485, 'snare', 0.90),
        Event(3.520, 'snare', 0.97),
        Event(3.625, 'kick', 0.95),
    ]
    cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        assert res.diagnostics.flam_count == 3
        flam_pairs = [
            (bar.bar_index, ev.bar_tick, ev.label)
            for bar in res.score_bars
            for ev in bar.events
            if ev.flam
        ]
        assert flam_pairs == [
            (1, 480, 'snare'),
            (1, 960, 'snare'),
            (1, 1440, 'snare'),
        ]
        all_notes = {
            (bar.bar_index, ev.bar_tick, ev.label): ev.flam
            for bar in res.score_bars
            for ev in bar.events
        }
        assert all_notes[(0, 240, 'snare')] is False
        assert all_notes[(0, 1800, 'snare')] is False
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_isolated_32nd_drumhead_pair_collapses_into_flam_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QuantizeConfig(
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_low'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_low', 'hihat_closed', 'hihat_open'}
        ),
    )
    bars_68 = [
        BarSpan(bar_index=1, start_seconds=0.0, end_seconds=1.744, numerator=6, denominator=8)
    ]
    # Case A: isolated beat-anchored 53ms snare pair followed by a rest before hihat.
    events_flam = [
        Event(time_seconds=0.001, label='snare', confidence=0.49, velocity=92, event_id='s1'),
        Event(time_seconds=0.054, label='snare', confidence=0.92, velocity=110, event_id='s2'),
        Event(
            time_seconds=0.899, label='hihat_closed', confidence=0.90, velocity=95, event_id='h1'
        ),
    ]
    ref_doc: dict | None = None
    for name in ('python', 'native', 'numba'):
        try:
            get_rhythmquant_backend(name)
        except Exception:
            continue
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', name)
        res = quantize_song(events_flam, bars_68, cfg)
        bar_evs = res.score_bars[0].events
        assert [(e.bar_tick, e.label, e.flam) for e in bar_evs] == [
            (0, 'snare', True),
            (720, 'hihat_closed', False),
        ]
        assert bar_evs[0].event_id == 's2'
        assert abs(bar_evs[0].confidence - 0.92) < 1e-6
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc

    # Case B: 3-hit 32nd roll (tick 120 neighbor) and offbeat 16th-pickup drag must NOT collapse.
    monkeypatch.setenv('RHYTHMQUANT_BACKEND', 'python')
    roll_events = [
        Event(time_seconds=0.001, label='snare', confidence=0.49, velocity=92, event_id='r1'),
        Event(time_seconds=0.054, label='snare', confidence=0.92, velocity=110, event_id='r2'),
        Event(time_seconds=0.145, label='snare', confidence=0.90, velocity=100, event_id='r3'),
    ]
    roll_res = quantize_song(roll_events, bars_68, cfg)
    assert [(e.bar_tick, e.flam) for e in roll_res.score_bars[0].events] == [
        (0, False),
        (60, False),
        (120, False),
    ]

    bars_44 = [BarSpan(bar_index=1, start_seconds=0.0, end_seconds=2.0, numerator=4, denominator=4)]
    pickup_events = [
        Event(time_seconds=1.875, label='snare', confidence=0.90, velocity=100, event_id='p1'),
        Event(time_seconds=1.930, label='snare', confidence=0.90, velocity=100, event_id='p2'),
    ]
    pickup_res = quantize_song(pickup_events, bars_44, cfg)
    assert [(e.bar_tick, e.flam) for e in pickup_res.score_bars[0].events] == [
        (1800, False),
        (1860, False),
    ]

    # Case C: linear 32nd run ending in a non-hand label (<120 ticks away) must NOT collapse,
    # while a non-hand neighbor >=120 ticks away still allows collapsing an isolated flam pair.
    bars_3s = [BarSpan(bar_index=0, start_seconds=0.0, end_seconds=3.0, numerator=4, denominator=4)]
    linear_events = [
        Event(time_seconds=1.125, label='snare', confidence=0.98, velocity=100, event_id='l1'),
        Event(time_seconds=1.186, label='snare', confidence=0.96, velocity=100, event_id='l2'),
        Event(time_seconds=1.243, label='kick', confidence=0.89, velocity=100, event_id='l3'),
    ]
    linear_ref: dict | None = None
    for name in ('python', 'native', 'numba'):
        try:
            get_rhythmquant_backend(name)
        except Exception:
            continue
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', name)
        res_lin = quantize_song(linear_events, bars_3s, cfg)
        assert [(e.bar_tick, e.label, e.flam) for e in res_lin.score_bars[0].events] == [
            (720, 'snare', False),
            (780, 'snare', False),
            (840, 'kick', False),
        ]
        doc_lin = res_lin.to_dict()
        if linear_ref is None:
            linear_ref = doc_lin
        else:
            assert doc_lin == linear_ref

    spaced_events = [
        Event(time_seconds=0.938, label='kick', confidence=0.95, velocity=100, event_id='k1'),
        Event(time_seconds=1.125, label='snare', confidence=0.98, velocity=100, event_id='s3'),
        Event(time_seconds=1.175, label='snare', confidence=0.95, velocity=100, event_id='s4'),
    ]
    monkeypatch.setenv('RHYTHMQUANT_BACKEND', 'python')
    res_spaced = quantize_song(spaced_events, bars_3s, cfg)
    assert [(e.bar_tick, e.label, e.flam) for e in res_spaced.score_bars[0].events] == [
        (600, 'kick', False),
        (720, 'snare', True),
    ]


def test_warmup_rhythm_quantizer_numba_precompiles_kernel_with_exact_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rhythmquant._numba as rq_nb

    if not rq_nb.has_numba_kernels():
        pytest.skip('numba not installed')

    monkeypatch.setenv('RHYTHMQUANT_BACKEND', 'numba')
    assert warmup_rhythm_quantizer() == 'numba'

    kernel = rq_nb._KERNEL
    assert kernel is not None
    before = len(kernel.signatures)
    assert before >= 1

    bars = [BarSpan(0.0, 2.0, 4, 4, bar_index=0)]
    events = [
        Event(0.0, 'kick', 0.95),
        Event(0.5, 'snare', 0.92),
        Event(1.0, 'hihat_closed', 0.90),
    ]
    res = quantize_song(events, bars, QuantizeConfig())
    assert len(res.score_bars) == 1
    assert len(kernel.signatures) == before


def test_fast_hand_neighbor_suppresses_flam_while_slow_or_kick_keeps_flam_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    bars = [
        # ~135 BPM: 16th grid spacing = 111.125 ms (< 120 ms)
        BarSpan(0.0, 1.778, 4, 4, 0),
        # 120 BPM: 16th grid spacing = 125.0 ms (>= 120 ms)
        BarSpan(1.778, 3.778, 4, 4, 1),
    ]
    step_fast = 1.778 / 16.0
    events = [
        # Bar 0 beat 0 (tick 0): tom_floor flam followed 16th later (+111.1 ms) -> suppressed
        Event(0.000, 'tom_floor', 0.90),
        Event(0.028, 'tom_floor', 0.96),
        Event(step_fast, 'tom_floor', 0.95),
        # Bar 0 beat 2 (tick 960): tom_floor flam preceded 16th earlier (-111.1 ms) -> suppressed
        Event(7 * step_fast, 'tom_high_or_mid', 0.94),
        Event(8 * step_fast, 'tom_floor', 0.90),
        Event(8 * step_fast + 0.030, 'tom_floor', 0.96),
        # Bar 0 beat 3 (tick 1440): snare flam flanked only by kick 16ths -> kept
        Event(11 * step_fast, 'kick', 0.95),
        Event(12 * step_fast, 'snare', 0.90),
        Event(12 * step_fast + 0.030, 'snare', 0.97),
        Event(13 * step_fast, 'kick', 0.95),
        # Bar 1 beat 1 (tick 480): 120 BPM snare flam followed 16th later (+125 ms) -> kept
        Event(1.778 + 0.500, 'snare', 0.90),
        Event(1.778 + 0.530, 'snare', 0.97),
        Event(1.778 + 0.625, 'snare', 0.95),
    ]
    base_kwargs = dict(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )
    cfg = QuantizeConfig(**base_kwargs)
    assert cfg.flam_min_hand_neighbor_ms == 120.0

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        assert res.diagnostics.flam_count == 2
        flam_pairs = [
            (bar.bar_index, ev.bar_tick, ev.label)
            for bar in res.score_bars
            for ev in bar.events
            if ev.flam
        ]
        assert flam_pairs == [
            (0, 1440, 'snare'),
            (1, 480, 'snare'),
        ]
        all_notes = {
            (bar.bar_index, ev.bar_tick, ev.label): ev.flam
            for bar in res.score_bars
            for ev in bar.events
        }
        assert all_notes[(0, 0, 'tom_floor')] is False
        assert all_notes[(0, 960, 'tom_floor')] is False
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc

    # Setting flam_min_hand_neighbor_ms=0.0 disables the fast-neighbor guard.
    monkeypatch.setenv('RHYTHMQUANT_BACKEND', 'python')
    res_disabled = quantize_song(
        events, bars, QuantizeConfig(flam_min_hand_neighbor_ms=0.0, **base_kwargs)
    )
    assert res_disabled.diagnostics.flam_count == 4
    assert [
        (bar.bar_index, ev.bar_tick, ev.label)
        for bar in res_disabled.score_bars
        for ev in bar.events
        if ev.flam
    ] == [
        (0, 0, 'tom_floor'),
        (0, 960, 'tom_floor'),
        (0, 1440, 'snare'),
        (1, 480, 'snare'),
    ]


def test_split_triplet_and_fast_16th_flams_and_triplet_roll_guard_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    base_kwargs = dict(
        debias_quarter_offset=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed', 'hihat_open'}
        ),
    )
    cfg = QuantizeConfig(**base_kwargs)

    # Bar 0 (~123 BPM, 1.95s):
    # - Beat 0: kick+hihat
    # - Beat 3 (1.4625s): post-beat T16-split snare flam (dt=53ms) -> (1440, True)
    # Bar 1 (~120 BPM, 2.00s):
    # - Beat 0 (0.0s): T16 same-label triplet roll (0 double 30ms + 80 + 160) -> suppressed
    # - Beat 3 (1.50s) & 3& (1.75s): consecutive 8th-spaced S32-split flams -> both True
    # Bar 2 (~170 BPM, 1.412s, mpt=0.7354ms, 16th=88.25ms):
    # - Beat 0 (0.0s): isolated S16-split flam (dt=48ms <= 0.65*88.25=57.4ms) -> (0, True)
    # - Beat 1 (0.353s): fast S16 double (dt=76ms > 57.4ms) -> (480, False), (600, False)
    # - Beat 2.5..3: non-isolated 16th fill (1200 tom, 1320 snare, 1440 snare) -> False
    # Bar 3 (~91 BPM, 2.63s):
    # - Non-hand 16th kicks flanking isolated S32 snare flam -> (1440, True)
    bars = [
        BarSpan(0.0, 1.95, 4, 4, 0),
        BarSpan(2.0, 4.0, 4, 4, 1),
        BarSpan(4.0, 5.412, 4, 4, 2),
        BarSpan(6.0, 8.63, 4, 4, 3),
    ]
    b0_beat3 = 1.95 * 0.75
    b2_tick = 1.412 / 1920.0
    b3_tick = 2.63 / 1920.0
    events = [
        # Bar 0: T16-split flam (dt=53ms at tick ~1440 and ~1492)
        Event(0.0, 'kick', 0.95),
        Event(0.0, 'hihat_closed', 0.90),
        Event(b0_beat3, 'snare', 0.92),
        Event(b0_beat3 + 0.053, 'snare', 0.97),
        # Bar 1 beat 0: T16 triplet roll (0 double 30ms + 80 + 160 + 240) -> suppressed
        Event(2.0, 'snare', 0.92),
        Event(2.0 + 0.030, 'snare', 0.96),
        Event(2.0 + 0.5 / 6.0, 'snare', 0.95),
        Event(2.0 + 1.0 / 6.0, 'snare', 0.95),
        Event(2.0 + 1.5 / 6.0, 'snare', 0.95),
        # Bar 1 beat 3 & 3&: consecutive 8th-spaced S32-split flams
        Event(3.500, 'snare', 0.91),
        Event(3.544, 'snare', 0.97),
        Event(3.750, 'snare', 0.91),
        Event(3.790, 'snare', 0.97),
        # Bar 2 beat 0: fast 16th-split flam (48ms at 170 BPM)
        Event(4.000, 'snare', 0.91),
        Event(4.048, 'snare', 0.97),
        # Bar 2 beat 1: genuine fast 16th double (76ms) -> not flam
        Event(4.0 + 480 * b2_tick, 'snare', 0.95),
        Event(4.0 + 480 * b2_tick + 0.076, 'snare', 0.95),
        # Bar 2 beat 2.5..3: non-isolated 16th fill (1200 tom, 1320 snare, 1440 snare)
        Event(4.0 + 1200 * b2_tick, 'tom_high_or_mid', 0.95),
        Event(4.0 + 1320 * b2_tick, 'snare', 0.95),
        Event(4.0 + 1320 * b2_tick + 0.048, 'snare', 0.95),
        # Bar 3 beat 3: non-hand 16th kicks flanking isolated S32 snare flam
        Event(6.0 + 1440 * b3_tick - 0.162, 'kick', 0.95),
        Event(6.0 + 1440 * b3_tick, 'snare', 0.92),
        Event(6.0 + 1440 * b3_tick + 0.046, 'snare', 0.97),
        Event(6.0 + 1440 * b3_tick + 0.165, 'kick', 0.95),
    ]

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        assert get_rhythmquant_backend() == backend
        res = quantize_song(events, bars, cfg)
        flam_pairs = [
            (bar.bar_index, ev.bar_tick, ev.label)
            for bar in res.score_bars
            for ev in bar.events
            if ev.flam
        ]
        assert flam_pairs == [
            (0, 1440, 'snare'),
            (1, 1440, 'snare'),
            (1, 1680, 'snare'),
            (2, 0, 'snare'),
            (3, 1440, 'snare'),
        ]
        # Verify Bar 2 fast 16th double stayed unmerged
        bar2_snare_ticks = [
            (ev.bar_tick, ev.flam) for ev in res.score_bars[2].events if ev.label == 'snare'
        ]
        assert bar2_snare_ticks == [
            (0, True),
            (480, False),
            (600, False),
            (1320, False),
            (1440, False),
        ]
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_robust_swing_with_fills_and_triplet_rejection_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    # 1) SW8 with outlier straight 16th fill bars still detects SW8 cleanly
    sw8_with_fills: list[Event] = []
    bars12 = _uniform_bars(12, bar_sec=2.0)
    for bi in range(10):
        for beat in range(4):
            tq = bi * 2.0 + beat * 0.5
            sw8_with_fills.append(Event(tq, 'kick'))
            sw8_with_fills.append(Event(tq + 0.5 * (2.0 / 3.0), 'hihat'))
    for bi in range(10, 12):
        for sub in range(16):
            sw8_with_fills.append(Event(bi * 2.0 + sub * 0.125, 'snare'))

    # 2) SW16 with outlier straight 16th/triplet fill bars still detects SW16 cleanly
    sw16_with_fills: list[Event] = []
    for bi in range(10):
        for beat in range(4):
            tq = bi * 2.0 + beat * 0.5
            sw16_with_fills.append(Event(tq, 'A4'))
            sw16_with_fills.append(Event(tq + 0.25 * 0.625, 'A4'))
            sw16_with_fills.append(Event(tq + 0.25, 'A4'))
            sw16_with_fills.append(Event(tq + 0.25 * 1.625, 'A4'))
    for bi in range(10, 12):
        for sub in range(16):
            sw16_with_fills.append(Event(bi * 2.0 + sub * 0.125, 'B4'))

    # 3) Pure triplet (T8) groove must NOT false-trigger SW8
    triplet_groove = [
        Event(bi * 2.0 + beat * 0.5 + sub * (0.5 / 3.0), 'C4')
        for bi in range(12)
        for beat in range(4)
        for sub in range(3)
    ]

    for case_events, expected_mode in (
        (sw8_with_fills, 'SW8'),
        (sw16_with_fills, 'SW16'),
        (triplet_groove, 'NONE'),
    ):
        ref_doc = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            res = quantize_song(case_events, bars12)
            assert res.diagnostics.swing.mode == expected_mode
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
            else:
                assert doc == ref_doc


def test_anticipation_guard_and_cross_label_anti_collision_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    # 4/4, 2.0s bar -> 1920 ticks, 1.04167 ms/tick
    bars = [BarSpan(0.0, 2.0, 4, 4, 0)]
    cfg = QuantizeConfig(debias_quarter_offset=False, detect_swing8=False, detect_swing16=False)
    events = [
        # Beat 0 pickup at 450.0 ticks (-30.0t before beat 1) with beat 1 downbeat at +27.6t
        # -> 60ms separation (>= 25ms guard & > 58ms flam window): pickup stays on beat 0.
        Event(450.0 / 1920.0 * 2.0, 'snare', 0.95, 100, 'p0'),
        Event(507.6 / 1920.0 * 2.0, 'snare', 0.95, 100, 'd1'),
        # Beat 2: cross-label pair (58ms >= 48ms) separates onto 960 and >960.
        Event(960.0 / 1920.0 * 2.0, 'snare', 0.95, 100, 's2'),
        Event(1015.68 / 1920.0 * 2.0, 'kick', 0.95, 100, 'k2'),
    ]

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res = quantize_song(events, bars, cfg)
        ticks_by_id = {ev.event_id: ev.bar_tick for ev in res.score_bars[0].events}
        assert len(res.score_bars[0].events) == 4
        assert ticks_by_id['p0'] < ticks_by_id['d1'] == 480
        assert ticks_by_id['s2'] == 960 and ticks_by_id['k2'] > 960
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_monotonic_ioi_dp_and_subdivision_calibration_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    # Test 1: Sextuplet fill vs 32nd fill vs T8 triplet fill calibration
    bars = _uniform_bars(3, bar_sec=2.0)
    cfg = QuantizeConfig(debias_quarter_offset=False, detect_swing8=False, detect_swing16=False)
    events = [
        # Bar 0 Beat 0: 6-note sextuplet [0, 80, 160, 240, 320, 400] -> T16
        *[Event((k * 80.0) / 1920.0 * 2.0, 'snare', 0.95) for k in range(6)],
        # Bar 1 Beat 0: 8-note 32nd [0, 60, ..., 420] -> S32
        *[Event(2.0 + (k * 60.0) / 1920.0 * 2.0, 'snare', 0.95) for k in range(8)],
        # Bar 2 Beat 0: 3-note triplet [0, 160, 320] -> T8
        *[Event(4.0 + (k * 160.0) / 1920.0 * 2.0, 'snare', 0.95) for k in range(3)],
    ]
    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res = quantize_song(events, bars, cfg)
        assert res.playback_bars[0].beat_states[0] == 'T16'
        assert res.playback_bars[1].beat_states[0] == 'S32'
        assert res.playback_bars[2].beat_states[0] == 'T8'
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc

    # Test 2: Monotonic IOI DP keeps strictly ordered events from collapsing out of order
    bars1 = [BarSpan(0.0, 2.0, 4, 4, 0)]
    mono_events = [
        Event(172.0 / 1920.0 * 2.0, 'hihat_closed', 0.95, 100, 'm0'),
        Event(178.0 / 1920.0 * 2.0 + 0.045, 'snare', 0.95, 100, 'm1'),
    ]
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res_mono = quantize_song(mono_events, bars1, cfg)
        by_id = {ev.event_id: ev.bar_tick for ev in res_mono.score_bars[0].events}
        assert by_id['m0'] < by_id['m1']


def test_tight_120tick_flam_rescue_vs_same_label_16th_run_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing8=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid'}),
        flam_exclusive_labels=frozenset({'snare', 'tom_high_or_mid', 'hihat_closed'}),
    )
    bars = [BarSpan(0.0, 2.0, 4, 4, 0), BarSpan(2.0, 4.0, 4, 4, 1)]
    events = [
        # Bar 0: hihat at 0 (diff label, 250ms before 240), snare split 120/240 (47ms) -> rescued!
        Event(0.000, 'hihat_closed', 0.95, 100, 'h0'),
        Event(170.0 / 1920.0 * 2.0, 'snare', 0.88, 90, 'sf1'),
        Event(170.0 / 1920.0 * 2.0 + 0.047, 'snare', 0.97, 110, 'sf2'),
        # Bar 1: same-label snare at tick 0 + snare pair at 120/240 -> must NOT collapse!
        Event(2.000, 'snare', 0.95, 100, 's0'),
        Event(2.000 + 170.0 / 1920.0 * 2.0, 'snare', 0.88, 90, 'sr1'),
        Event(2.000 + 170.0 / 1920.0 * 2.0 + 0.047, 'snare', 0.97, 110, 'sr2'),
    ]

    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res = quantize_song(events, bars, cfg)
        assert [(e.bar_tick, e.label, e.flam) for e in res.score_bars[0].events] == [
            (0, 'hihat_closed', False),
            (240, 'snare', True),
        ]
        assert [(e.bar_tick, e.label, e.flam) for e in res.score_bars[1].events] == [
            (0, 'snare', False),
            (120, 'snare', False),
            (240, 'snare', False),
        ]
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc


def test_downbeat_occupancy_anticipation_chain_and_large_error_hinge_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    def _check_all_backends(
        events: list[Event],
        bars: list[BarSpan],
        cfg: QuantizeConfig,
    ) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    base_cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing8=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed'}),
    )

    # 1) Early downbeat before an early 32nd note (~58.6t): downbeat must snap to 1440 (not 1380).
    bars_cx = [BarSpan(0.0, 3.074, 4, 4, 0)]
    cx_t = 3.074 / 1920.0
    events_cx = [
        Event(1200.0 * cx_t, 'snare', 0.95),
        Event(1260.0 * cx_t, 'snare', 0.95),
        Event(1320.0 * cx_t, 'crash', 0.95),
        Event(1320.0 * cx_t, 'kick', 0.95),
        Event(1436.3 * cx_t, 'snare', 0.96),
        Event(1498.6 * cx_t, 'snare', 0.96),
        Event(1560.8 * cx_t, 'snare', 0.96),
        Event(1618.5 * cx_t, 'snare', 0.96),
        Event(1680.0 * cx_t, 'tom_high_or_mid', 0.95),
        Event(1740.0 * cx_t, 'tom_high_or_mid', 0.95),
        Event(1860.0 * cx_t, 'tom_floor', 0.95),
    ]
    res_cx = _check_all_backends(events_cx, bars_cx, base_cfg)
    assert [
        (ev.bar_tick, ev.label, ev.flam)
        for ev in res_cx.score_bars[0].events
        if ev.bar_tick >= 1380
    ] == [
        (1440, 'snare', False),
        (1500, 'snare', False),
        (1560, 'snare', False),
        (1620, 'snare', False),
        (1680, 'tom_high_or_mid', False),
        (1740, 'tom_high_or_mid', False),
        (1860, 'tom_floor', False),
    ]

    # 2) Double-anticipation chain + boundary 32nd roll across barline: zero drops, no false flam.
    bars_mat = _uniform_bars(2, bar_sec=2.81)
    mat_t = 2.81 / 1920.0
    events_mat = [
        Event(1680.0 * mat_t, 'hihat_closed', 0.95),
        Event(1680.0 * mat_t, 'kick', 0.95),
        Event(1835.2 * mat_t, 'snare', 0.95),
        Event(1885.7 * mat_t, 'snare', 0.95),
        Event(1919.4 * mat_t, 'snare', 0.96),
        Event(2.81 + 120.5 * mat_t, 'snare', 0.95),
        Event(2.81 + 179.3 * mat_t, 'snare', 0.95),
    ]
    res_mat = _check_all_backends(events_mat, bars_mat, base_cfg)
    assert [
        (ev.bar_tick, ev.label, ev.flam)
        for ev in res_mat.score_bars[0].events
        if ev.bar_tick >= 1680
    ] == [
        (1680, 'hihat_closed', False),
        (1680, 'kick', False),
        (1800, 'snare', False),
        (1860, 'snare', False),
    ]
    assert [(ev.bar_tick, ev.label, ev.flam) for ev in res_mat.score_bars[1].events] == [
        (0, 'snare', False),
        (120, 'snare', False),
        (180, 'snare', False),
    ]

    # 3) Fast-tempo (~200 BPM) late S16 downbeat (+34t = ~21ms <= 35ms) blocks anticipation.
    bars_fast = [BarSpan(0.0, 1.202, 4, 4, 0)]
    fast_t = 1.202 / 1920.0
    events_fast = [
        Event(700.0 * fast_t, 'tom_high_or_mid', 0.95),
        Event(895.0 * fast_t, 'tom_high_or_mid', 0.95),
        Event(994.0 * fast_t, 'tom_high_or_mid', 0.95),
        Event(1044.0 * fast_t, 'tom_high_or_mid', 0.95),
    ]
    res_fast = _check_all_backends(events_fast, bars_fast, base_cfg)
    assert [(ev.bar_tick, ev.flam) for ev in res_fast.score_bars[0].events] == [
        (720, False),
        (840, False),
        (960, False),
        (1080, False),
    ]

    # 4a) Superlinear hinge prevents coarse S16 from shoving 1790 backwards ~100ms onto 1680.
    bars_hinge = [BarSpan(0.0, 2.688, 4, 4, 0)]
    ht = 2.688 / 1920.0
    events_hinge = [
        Event(1440.0 * ht, 'snare', 0.95),
        Event(1560.0 * ht, 'kick', 0.95),
        Event(1560.0 * ht, 'crash', 0.95),
        Event(1790.0 * ht, 'snare', 0.95),
        Event(1830.0 * ht, 'snare', 0.95),
    ]
    res_hinge = _check_all_backends(events_hinge, bars_hinge, base_cfg)
    assert [(ev.bar_tick, ev.label) for ev in res_hinge.score_bars[0].events] == [
        (1440, 'snare'),
        (1560, 'crash'),
        (1560, 'kick'),
        (1800, 'snare'),
        (1860, 'snare'),
    ]

    # 4b) Superlinear hinge lets an SW8 beat with a straight-8th hit (~83ms off SW8) switch to S16.
    bars_sw8 = _uniform_bars(12, bar_sec=2.0)
    sw8_events: list[Event] = []
    for bi in range(12):
        for beat in range(4):
            tq = bi * 2.0 + beat * 0.5
            sw8_events.append(Event(tq, 'hihat_closed', 0.95))
            if bi == 5 and beat == 0:
                sw8_events.append(Event(tq + 0.25, 'kick', 0.95))
            else:
                sw8_events.append(Event(tq + 0.5 * (2.0 / 3.0), 'kick', 0.95))
    sw8_cfg = QuantizeConfig(debias_quarter_offset=False, detect_swing8=True, detect_swing16=True)
    res_sw8 = _check_all_backends(sw8_events, bars_sw8, sw8_cfg)
    assert res_sw8.diagnostics.swing.mode == 'SW8'
    assert res_sw8.playback_bars[5].beat_states[0] == 'S16'
    assert [
        ev.bar_tick
        for ev in res_sw8.playback_bars[5].events
        if ev.label == 'kick' and ev.bar_tick < 480
    ] == [240]


def test_multicluster_boundary_crossbar_flam_min_ms_and_t8_calibration_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    def _check_backends(
        events: list[Event],
        bars: list[BarSpan],
        cfg: QuantizeConfig,
    ) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            assert get_rhythmquant_backend() == backend
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    base_cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing8=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset(
            {'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed'}
        ),
    )

    # 1) Multi-cluster beat-boundary next_db scan (<=75t, no 35ms truncation):
    # Bar 0 (1.536s, mpt=0.8ms/tick): Beat 0 ends with snare at 425t; Beat 1 has kick at 480t (0t)
    # and snare at 536t (56t, 44.8ms > 35ms, <=75t). Multi-cluster scan catches the same-label snare
    # at 56t and keeps 425t snare at tick 360 instead of colliding onto beat 1 downbeat (480).
    bars_bnd = [BarSpan(0.0, 1.536, 4, 4, 0)]
    bt = 1.536 / 1920.0
    events_bnd = [
        Event(425.0 * bt, 'snare', 0.95),
        Event(480.0 * bt, 'kick', 0.95),
        Event(536.0 * bt, 'snare', 0.95),
    ]
    res_bnd = _check_backends(events_bnd, bars_bnd, base_cfg)
    assert [(ev.bar_tick, ev.label) for ev in res_bnd.score_bars[0].events] == [
        (360, 'snare'),
        (480, 'kick'),
        (480, 'snare'),
    ]

    # 2) Cross-bar isolated 32nd collapse onto bar 1 downbeat (flam=True) + 15ms < 20ms rejection
    bars_cb = _uniform_bars(3, bar_sec=1.0)  # mpt=0.52083ms/tick, 60t=31.25ms
    events_cb = [
        Event(0.0, 'kick', 0.95),
        # Cross-bar isolated pair: bar 0 (1862t -> 1860t) and bar 1 downbeat (1.000s, dt=30.2ms)
        Event(1.0 - 0.0302, 'snare', 0.90),
        Event(1.0, 'snare', 0.97),
        # Bar 2 beat 0: 15ms micro-double < flam_min_ms (20ms) -> collapsed with flam=False
        Event(2.0, 'snare', 0.90),
        Event(2.015, 'snare', 0.97),
    ]
    res_cb = _check_backends(events_cb, bars_cb, base_cfg)
    assert [(ev.bar_tick, ev.label, ev.flam) for ev in res_cb.score_bars[0].events] == [
        (0, 'kick', False),
    ]
    assert [(ev.bar_tick, ev.label, ev.flam) for ev in res_cb.score_bars[1].events] == [
        (0, 'snare', True),
    ]
    assert [(ev.bar_tick, ev.label, ev.flam) for ev in res_cb.score_bars[2].events] == [
        (0, 'snare', False),
    ]

    # 3) T8 transition calibration accepts an isolated clean triplet beat amidst S16 beats
    bars_t8 = [BarSpan(0.0, 2.0, 4, 4, 0)]
    t_b = 0.5
    events_t8 = [
        Event(0.0, 'snare', 0.95),
        Event(t_b, 'snare', 0.95),
        Event(2 * t_b, 'snare', 0.95),
        Event(2 * t_b + t_b / 3.0, 'snare', 0.95),
        Event(2 * t_b + 2.0 * t_b / 3.0, 'snare', 0.95),
        Event(3 * t_b, 'snare', 0.95),
        Event(3 * t_b + 0.25, 'snare', 0.95),
    ]
    res_t8 = _check_backends(events_t8, bars_t8, base_cfg)
    assert res_t8.playback_bars[0].beat_states == ('S16', 'S16', 'T8', 'S16')
    assert [ev.bar_tick for ev in res_t8.score_bars[0].events] == [
        0,
        480,
        960,
        1120,
        1280,
        1440,
        1680,
    ]


def test_mutually_exclusive_same_tick_dedup_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    # ~68.6 BPM (~3.503s/bar): hihat_open and hihat_closed ~33ms apart snap to beat 3 (tick 960).
    bar_sec = 3.503
    bars = [BarSpan(0.0, bar_sec, 4, 4, 0)]
    t_b3 = bar_sec * 0.5

    def _run_all(events: list[Event], cfg: QuantizeConfig) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    base_cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing8=False,
        detect_swing16=False,
        flam_eligible_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor'}),
        flam_exclusive_labels=frozenset({'snare', 'tom_high_or_mid', 'tom_floor', 'hihat_closed'}),
    )

    # 1) Confidence tie prefers hihat_open over hihat_closed and drops colliding closed hit.
    res_tie = _run_all(
        [
            Event(0.0, 'kick', 1.0, event_id='k0'),
            Event(t_b3 - 0.016, 'hihat_open', 1.0, event_id='hho'),
            Event(t_b3 + 0.017, 'hihat_closed', 1.0, event_id='hhc'),
            Event(t_b3 - 0.016, 'kick', 1.0, event_id='k1'),
        ],
        base_cfg,
    )
    assert [(ev.bar_tick, ev.label) for ev in res_tie.playback_bars[0].events] == [
        (0, 'kick'),
        (960, 'hihat_open'),
        (960, 'kick'),
    ]
    assert res_tie.score_bars[0].events == res_tie.playback_bars[0].events

    # 2) Strictly higher confidence wins even for secondary label (hihat_closed > hihat_open).
    res_conf = _run_all(
        [
            Event(0.0, 'kick', 1.0),
            Event(t_b3 - 0.012, 'hihat_open', 0.65),
            Event(t_b3 + 0.012, 'hihat_closed', 0.96),
        ],
        base_cfg,
    )
    assert [(ev.bar_tick, ev.label) for ev in res_conf.score_bars[0].events] == [
        (0, 'kick'),
        (960, 'hihat_closed'),
    ]

    # 3) Snare vs side_stick at same tick resolves cleanly to snare on confidence tie.
    res_sn = _run_all(
        [
            Event(0.0, 'snare', 1.0),
            Event(0.025, 'side_stick', 1.0),
        ],
        base_cfg,
    )
    assert [(ev.bar_tick, ev.label) for ev in res_sn.score_bars[0].events] == [(0, 'snare')]

    # 4) Passing mutually_exclusive_label_groups=() disables the merge cleanly.
    res_off = _run_all(
        [
            Event(t_b3 - 0.016, 'hihat_open', 1.0),
            Event(t_b3 + 0.017, 'hihat_closed', 1.0),
        ],
        QuantizeConfig(
            debias_quarter_offset=False,
            detect_swing8=False,
            detect_swing16=False,
            mutually_exclusive_label_groups=(),
        ),
    )
    assert sorted(ev.label for ev in res_off.score_bars[0].events) == [
        'hihat_closed',
        'hihat_open',
    ]


def test_t8_dominant_feel_and_sw16_human_jitter_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    # 1) Triplet-dominant song feel (T8-primary without Swing 8ths header):
    # Bars 0..9 supply >=40 full triplet beats so trip1 > 0.22 * len(off8).
    # Bars 10..24 add many pure-onbeat quarter beats (0 tick only) so EB leans S16 without
    # T8-dominant feel, pulling Bar 17 beat 0's slightly late pickup (338 ticks) onto 360.
    # With T8-dominant feel, pure-onbeat and empty /4 beats stay T8 and 338 snaps to 320.
    beat_sec = 60.0 / 140.0
    bar_sec = 4.0 * beat_sec
    bars = [BarSpan(i * bar_sec, (i + 1) * bar_sec, 4, 4, i) for i in range(25)]
    ev_t8_dom: list[Event] = []
    for bi in range(10):
        b0 = bi * bar_sec
        for beat in range(4):
            tq = b0 + beat * beat_sec
            for sub in range(3):
                ev_t8_dom.append(Event(tq + sub * (beat_sec / 3.0), 'ride', 0.9))
    for bi in range(10, 24):
        b0 = bi * bar_sec
        for beat in range(4):
            ev_t8_dom.append(Event(b0 + beat * beat_sec, 'kick', 0.95))
            if bi == 17 and beat == 0:
                ev_t8_dom.append(Event(b0 + (338.0 / 480.0) * beat_sec, 'kick', 0.90))
    ev_t8_dom.append(Event(24 * bar_sec, 'crash', 0.95))

    cfg_on = QuantizeConfig(debias_quarter_offset=False, detect_swing8=True, detect_swing16=True)
    ref_doc = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res = quantize_song(ev_t8_dom, bars, cfg_on)
        assert res.diagnostics.swing.mode == 'NONE'
        assert res.playback_bars[17].beat_states[0] == 'T8'
        assert [ev.bar_tick for ev in res.score_bars[17].events[:2]] == [0, 320]
        assert res.playback_bars[24].beat_states == ('T8', 'T8', 'T8', 'T8')
        assert res.score_bars == res.playback_bars
        doc = res.to_dict()
        if ref_doc is None:
            ref_doc = doc
        else:
            assert doc == ref_doc

    res_off = quantize_song(
        ev_t8_dom,
        bars,
        QuantizeConfig(debias_quarter_offset=False, detect_swing8=False, detect_swing16=True),
    )
    assert res_off.diagnostics.swing.mode == 'NONE'
    assert res_off.playback_bars[17].beat_states[0] == 'S16'
    assert [ev.bar_tick for ev in res_off.score_bars[17].events[:2]] == [0, 360]
    assert res_off.playback_bars[24].beat_states == ('S16', 'S16', 'S16', 'S16')

    # 2) SW16 with human timing jitter in (0.035, 0.045] MAD still triggers SW16 cleanly;
    # similarly jittered straight 16ths do not false-trigger SW16.
    sw16_jitter: list[Event] = []
    straight_jitter: list[Event] = []
    bars10 = _uniform_bars(10, bar_sec=2.0)
    idx = 0
    for bi in range(10):
        b0 = bi * 2.0
        for beat in range(4):
            tq = b0 + beat * 0.5
            for half_i in range(2):
                h0 = tq + half_i * 0.25
                delta = -0.040 if (idx % 2 == 0) else 0.040
                sw16_jitter.append(Event(h0, 'hihat_closed', 0.9))
                sw16_jitter.append(Event(h0 + 0.25 * (0.625 + delta), 'hihat_closed', 0.9))
                straight_jitter.append(Event(h0, 'hihat_closed', 0.9))
                straight_jitter.append(Event(h0 + 0.25 * (0.50 + delta), 'hihat_closed', 0.9))
                idx += 1

    assert detect_swing(sw16_jitter, bars10).mode == 'SW16'
    assert detect_swing(straight_jitter, bars10).mode == 'NONE'

    ref_sw16 = None
    for backend in backends:
        monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
        res_j = quantize_song(sw16_jitter, bars10, QuantizeConfig(debias_quarter_offset=False))
        assert res_j.diagnostics.swing.mode == 'SW16'
        assert res_j.diagnostics.swing.residual_error == pytest.approx(0.040, abs=1e-4)
        assert quantize_song(
            straight_jitter, bars10, QuantizeConfig(debias_quarter_offset=False)
        ).diagnostics.swing.mode == 'NONE'
        doc_j = res_j.to_dict()
        if ref_sw16 is None:
            ref_sw16 = doc_j
        else:
            assert doc_j == ref_sw16


def test_s32_rubato_anti_overfit_guardrails_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    def _run_all_backends(
        events: list[Event],
        bars: list[BarSpan],
        cfg: QuantizeConfig,
    ) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            assert get_rhythmquant_backend() == backend
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    base_cfg = QuantizeConfig(
        debias_quarter_offset=False,
        detect_swing8=False,
        detect_swing16=False,
        song_subdivision_prior=False,
    )

    # 1a) Slow 4/4 (75 BPM, mpt=1.667ms -> 32nd=100ms, phys penalty=0):
    # Isolated single-cluster beat at 180t (no neighbor <=105t) must NOT enter S32.
    bar_sec_slow = 3.2
    tick_s = bar_sec_slow / 1920.0
    bars_iso = _uniform_bars(2, bar_sec=bar_sec_slow, num=4, den=4)
    ev_iso = [
        Event(0.0, 'kick', 0.95),
        Event(480.0 * tick_s, 'snare', 0.95),
        Event(960.0 * tick_s, 'kick', 0.95),
        # Beat 3 has a single drifted hit at 1620 (in-beat 180t), >105t from 960 and 1920
        Event(1620.0 * tick_s, 'kick', 0.95),
        Event(bar_sec_slow, 'crash', 0.95),
    ]
    res_iso = _run_all_backends(ev_iso, bars_iso, base_cfg)
    assert res_iso.score_bars[0].beat_states[3] != 'S32'
    assert 'S32' not in res_iso.score_bars[0].beat_states

    # 1b) Genuine 32nd-note burst (Flim Bar 51 pattern: 120, 180, 240 inside beat 3) stays S32.
    ev_roll = [
        Event(0.0, 'kick', 0.95),
        Event(480.0 * tick_s, 'snare', 0.95),
        Event(960.0 * tick_s, 'kick', 0.95),
        Event(1560.0 * tick_s, 'kick', 0.98),
        Event(1620.0 * tick_s, 'snare', 0.98),
        Event(1680.0 * tick_s, 'snare', 0.98),
        Event(1800.0 * tick_s, 'snare', 0.95),
        Event(bar_sec_slow, 'kick', 0.95),
    ]
    res_roll = _run_all_backends(ev_roll, bars_iso, base_cfg)
    assert res_roll.score_bars[0].beat_states[3] == 'S32'
    assert [
        (ev.bar_tick, ev.label) for ev in res_roll.score_bars[0].events if ev.bar_tick >= 1440
    ] == [
        (1560, 'kick'),
        (1620, 'snare'),
        (1680, 'snare'),
        (1800, 'snare'),
    ]

    # 2) Cross-beat adjacent support (d_prev <= 105t and d_next <= 105t) preserves legitimate S32.
    ev_cross = [
        # < 480-35=445 stays in Beat 0: 440t gives d_prev = 540 - 440 = 100 <= 105t.
        Event(0.0, 'kick', 0.95),
        Event(440.0 * tick_s, 'snare', 0.95),
        # Beat 1 has single hit at 540t (in-beat 60t; d_prev = 540 - 440 = 100 <= 105t)
        Event(540.0 * tick_s, 'snare', 0.98),
        # Beat 2 has single hit at 1380t (in-beat 420t; d_next = 1440 - 1380 = 60 <= 105t)
        Event(1380.0 * tick_s, 'snare', 0.98),
        Event(1440.0 * tick_s, 'kick', 0.98),
        Event(bar_sec_slow, 'kick', 0.95),
    ]
    res_cross = _run_all_backends(ev_cross, bars_iso, base_cfg)
    assert res_cross.score_bars[0].beat_states[1] == 'S32'
    assert res_cross.score_bars[0].beat_states[2] == 'S32'
    assert [(ev.bar_tick, ev.label) for ev in res_cross.score_bars[0].events] == [
        (0, 'kick'),
        (420, 'snare'),
        (540, 'snare'),
        (1380, 'snare'),
        (1440, 'kick'),
    ]

    # 3) T8-dominant slow 3/4 (~75 BPM, >=40 triplet beats): unsupported drifted multi-hit beat
    # stays T8, while a genuine consecutive 32nd-note burst (0, 60, 120, 180, 240) still uses S32.
    beat_s = 0.8  # 75 BPM -> 3/4 bar = 2.4s
    bar_34_s = 3.0 * beat_s
    t34 = bar_34_s / 1440.0
    bars_t8 = _uniform_bars(20, bar_sec=bar_34_s, num=3, den=4)
    ev_t8: list[Event] = []
    for bi in range(16):
        b0 = bi * bar_34_s
        for beat in range(3):
            tq = b0 + beat * beat_s
            for sub in range(3):
                ev_t8.append(Event(tq + sub * (beat_s / 3.0), 'ride', 0.95))
    # Bar 16 beat 1: unsupported phase-drifted pair (48t and 302t, diff=254t > 105t) -> stays T8.
    b16 = 16 * bar_34_s
    ev_t8.extend(
        [
            Event(b16 + 0.0, 'ride', 0.95),
            Event(b16 + 160.0 * t34, 'ride', 0.95),
            Event(b16 + 320.0 * t34, 'ride', 0.95),
            Event(b16 + 528.0 * t34, 'ride', 0.95),  # beat 1 in-beat 48t (d_next=254t > 105t)
            Event(b16 + 782.0 * t34, 'snare', 0.95),  # beat 1 in-beat 302t
            Event(b16 + 960.0 * t34, 'ride', 0.95),
        ]
    )
    # Bar 18 beat 0: genuine dense 32nd-note burst (0, 60, 120, 180, 240)
    b18 = 18 * bar_34_s
    for tk in (0.0, 60.0, 120.0, 180.0, 240.0):
        ev_t8.append(Event(b18 + tk * t34, 'snare', 0.98))
    ev_t8.append(Event(19 * bar_34_s, 'crash', 0.95))

    cfg_t8 = QuantizeConfig(debias_quarter_offset=False, detect_swing8=True, detect_swing16=True)
    res_t8 = _run_all_backends(ev_t8, bars_t8, cfg_t8)
    assert res_t8.score_bars[16].beat_states[1] == 'T8'
    assert res_t8.score_bars[18].beat_states[0] == 'S32'
    assert [
        ev.bar_tick for ev in res_t8.score_bars[18].events if ev.bar_tick <= 240
    ] == [0, 60, 120, 180, 240]


def test_trim_empty_virtual_edge_bars_edge_cases() -> None:
    from autodrum.pipeline import trim_empty_virtual_edge_bars

    def _raw_from_spans(spans: list[BarSpan]) -> list[dict[str, object]]:
        return [
            {
                'bar_index': i,
                'start_seconds': sp.start_seconds,
                'end_seconds': sp.end_seconds,
                'numerator': sp.numerator,
                'denominator': sp.denominator,
            }
            for i, sp in enumerate(spans)
        ]

    # 1) Empty virtual leading (<0) and trailing (>duration+0.05) bars trimmed cleanly;
    #    non-negative empty intro bar [0.25, 2.25] & ending bar [6.25, 8.25] <= 8.5 are kept.
    spans = [
        BarSpan(-1.75, 0.25, 4, 4, 0),
        BarSpan(0.25, 2.25, 4, 4, 1),
        BarSpan(2.25, 4.25, 4, 4, 2),
        BarSpan(4.25, 6.25, 4, 4, 3),
        BarSpan(6.25, 8.25, 4, 4, 4),
        BarSpan(8.25, 10.25, 4, 4, 5),
    ]
    events = [
        Event(2.25, 'kick', 0.95),
        Event(2.75, 'snare', 0.95),
        Event(4.25, 'kick', 0.95),
    ]
    raw_bars = _raw_from_spans(spans)
    q_res = quantize_song(events, spans)
    t_bars, t_res = trim_empty_virtual_edge_bars(raw_bars, q_res, duration_seconds=8.5)

    assert len(t_bars) == 4
    assert [b['bar_index'] for b in t_bars] == [0, 1, 2, 3]
    assert [b['start_seconds'] for b in t_bars] == pytest.approx([0.25, 2.25, 4.25, 6.25])
    assert len(t_res.score_bars) == 4
    assert len(t_res.playback_bars) == 4
    assert [b.bar_index for b in t_res.score_bars] == [0, 1, 2, 3]
    assert [b.start_tick for b in t_res.score_bars] == [0, 1920, 3840, 5760]
    assert [b.start_tick for b in t_res.playback_bars] == [0, 1920, 3840, 5760]
    assert t_res.score_bars[0].events == ()  # non-negative empty intro preserved
    assert [ev.tick for ev in t_res.score_bars[1].events] == [1920, 2400]
    assert [ev.tick for ev in t_res.score_bars[2].events] == [3840]
    assert t_res.diagnostics.state_counts == {'S16': 16}

    # 2) Virtual leading bar (<0) WITH pickup event & trailing (>dur+0.05) WITH ring-out are kept.
    pickup_events = [
        Event(0.05, 'snare', 0.95),  # lands in bar 0 [-1.75, 0.25]
        Event(2.25, 'kick', 0.95),
        Event(8.52, 'crash', 0.95),  # lands in bar 5 [8.25, 10.25]
    ]
    q_pick = quantize_song(pickup_events, spans)
    p_bars, p_res = trim_empty_virtual_edge_bars(raw_bars, q_pick, duration_seconds=8.5)
    assert len(p_bars) == 6
    assert p_bars[0]['start_seconds'] == pytest.approx(-1.75)
    assert p_res.score_bars[0].start_tick == 0
    assert len(p_res.score_bars[0].events) == 1
    assert len(p_res.score_bars[5].events) == 1

    # 3) Never trims down to 0 bars even when every bar is empty virtual
    all_virt = [BarSpan(-2.0, 0.0, 4, 4, 0), BarSpan(0.0, 2.0, 4, 4, 1)]
    q_empty = quantize_song([], all_virt)
    e_bars, e_res = trim_empty_virtual_edge_bars(
        _raw_from_spans(all_virt), q_empty, duration_seconds=1.0
    )
    assert len(e_bars) == 1
    assert e_bars[0]['bar_index'] == 0
    assert e_res.score_bars[0].bar_index == 0
    assert e_res.score_bars[0].start_tick == 0


def test_fast_tempo_straight_eighths_do_not_collapse_to_t8_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    def _run_all(events: list[Event], bars: list[BarSpan], cfg: QuantizeConfig) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            assert get_rhythmquant_backend() == backend
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    cfg = QuantizeConfig(debias_quarter_offset=False)
    bar_sec = 4.0 * 60.0 / 235.0
    tick_s = bar_sec / 1920.0
    bars = _uniform_bars(8, bar_sec=bar_sec, num=4, den=4)

    # 1) 235 BPM straight-8th groove with quarter-only beats + slight-early 8th offbeat (~0.49 beat)
    ev_straight: list[Event] = []
    for bi in range(8):
        t0 = bi * bar_sec
        ev_straight.append(Event(t0 + 0.0 * tick_s, 'kick', 0.95))
        ev_straight.append(Event(t0 + 0.0 * tick_s, 'ride', 0.95))
        ev_straight.append(Event(t0 + 480.0 * tick_s, 'ride', 0.95))
        ev_straight.append(Event(t0 + 715.0 * tick_s, 'snare', 0.95))  # beat 2 & (~0.49 beat)
        ev_straight.append(Event(t0 + 960.0 * tick_s, 'kick', 0.95))
        ev_straight.append(Event(t0 + 960.0 * tick_s, 'ride', 0.95))
        ev_straight.append(Event(t0 + 1440.0 * tick_s, 'ride', 0.95))
        ev_straight.append(Event(t0 + 1675.0 * tick_s, 'snare', 0.95))  # beat 4 & (~0.49 beat)
    res_straight = _run_all(ev_straight, bars, cfg)
    assert res_straight.diagnostics.state_counts.get('T8', 0) == 0
    assert res_straight.diagnostics.state_counts == {'S16': 32}
    snare_ticks = [
        e.bar_tick % 480 for b in res_straight.score_bars for e in b.events if e.label == 'snare'
    ]
    assert snare_ticks and all(tk == 240 for tk in snare_ticks)

    # 2) 235 BPM genuine triplet groove must still select T8 cleanly across all backends
    ev_trip: list[Event] = []
    for bi in range(8):
        t0 = bi * bar_sec
        for b_i in range(4):
            off = b_i * 480.0
            ev_trip.append(Event(t0 + (off + 0.0) * tick_s, 'snare', 0.95))
            ev_trip.append(Event(t0 + (off + 160.0) * tick_s, 'snare', 0.95))
            ev_trip.append(Event(t0 + (off + 320.0) * tick_s, 'snare', 0.95))
    res_trip = _run_all(ev_trip, bars, cfg)
    assert res_trip.diagnostics.state_counts == {'T8': 32}

    # 3) 235 BPM straight 16th-note fill must still quantize to S16 with exact 16th ticks
    ev_16: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec
        for b_i in range(4):
            off = b_i * 480.0
            for s_i in (0.0, 120.0, 240.0, 360.0):
                ev_16.append(Event(t0 + (off + s_i) * tick_s, 'snare', 0.95))
    res_16 = _run_all(ev_16, bars[:4], cfg)
    assert res_16.diagnostics.state_counts == {'S16': 16}
    fill_ticks = sorted({e.bar_tick % 480 for b in res_16.score_bars for e in b.events})
    assert fill_ticks == [0, 120, 240, 360]


def test_rhythmquant_v2_swing16_fine_subdivision_and_tempo_calibration_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rhythmquant._numba import has_numba_kernels

    backends = ['python', 'native']
    if has_numba_kernels():
        backends.append('numba')

    def _run_all(events: list[Event], bars: list[BarSpan], cfg: QuantizeConfig) -> QuantizeResult:
        ref_doc = None
        ref_res = None
        for backend in backends:
            monkeypatch.setenv('RHYTHMQUANT_BACKEND', backend)
            assert get_rhythmquant_backend() == backend
            res = quantize_song(events, bars, cfg)
            doc = res.to_dict()
            if ref_doc is None:
                ref_doc = doc
                ref_res = res
            else:
                assert doc == ref_doc
        assert ref_res is not None
        return ref_res

    cfg = QuantizeConfig(debias_quarter_offset=False)

    # 1a) Heavy SW16 (r=0.72) detects SW16, outputs canonical 120/360 ticks, resists T16/S32
    bar_sec_105 = 4.0 * 60.0 / 105.0
    tick_s_105 = bar_sec_105 / 1920.0
    bars_sw = _uniform_bars(6, bar_sec=bar_sec_105, num=4, den=4)
    ev_sw_heavy: list[Event] = []
    for bi in range(6):
        t0 = bi * bar_sec_105
        for beat in range(4):
            off = beat * 480.0
            for tk in (0.0, 172.8, 240.0, 412.8):
                ev_sw_heavy.append(Event(t0 + (off + tk) * tick_s_105, 'A4', 0.95))
    res_sw_heavy = _run_all(ev_sw_heavy, bars_sw, cfg)
    assert res_sw_heavy.diagnostics.swing.mode == 'SW16'
    assert res_sw_heavy.diagnostics.state_counts.get('T16', 0) == 0
    assert res_sw_heavy.diagnostics.state_counts.get('S32', 0) == 0
    assert res_sw_heavy.diagnostics.state_counts.get('SW16', 0) == 24
    assert sorted({e.bar_tick % 480 for b in res_sw_heavy.score_bars for e in b.events}) == [
        0,
        120,
        240,
        360,
    ]

    # 1b) Humanized SW16 (r=0.63, mad≈0.05) still detects SW16 and avoids T16/S32 hijacking
    ev_sw_hum: list[Event] = []
    for bi in range(6):
        t0 = bi * bar_sec_105
        for beat in range(4):
            off = beat * 480.0
            jit = 0.05 if ((bi + beat) % 2 == 0) else -0.05
            sw_tk = (0.63 + jit) * 240.0
            for tk in (0.0, sw_tk, 240.0, 240.0 + sw_tk):
                ev_sw_hum.append(Event(t0 + (off + tk) * tick_s_105, 'A4', 0.95))
    res_sw_hum = _run_all(ev_sw_hum, bars_sw, cfg)
    assert res_sw_hum.diagnostics.swing.mode == 'SW16'
    assert res_sw_hum.diagnostics.state_counts.get('T16', 0) == 0
    assert res_sw_hum.diagnostics.state_counts.get('S32', 0) == 0
    assert res_sw_hum.diagnostics.state_counts.get('SW16', 0) == 24
    assert sorted({e.bar_tick % 480 for b in res_sw_hum.score_bars for e in b.events}) == [
        0,
        120,
        240,
        360,
    ]

    # 2a) Fast 165 BPM genuine 32nd-note burst selects S32 (not T16)
    bar_sec_165 = 4.0 * 60.0 / 165.0
    tick_s_165 = bar_sec_165 / 1920.0
    bars_165 = _uniform_bars(4, bar_sec=bar_sec_165, num=4, den=4)
    ev_s32_165: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec_165
        for beat in range(4):
            off = beat * 480.0
            if bi == 2 and beat == 3:
                for tk in (0, 60, 120, 180, 240, 300, 360, 420):
                    ev_s32_165.append(Event(t0 + (off + tk) * tick_s_165, 'A4', 0.95))
            else:
                ev_s32_165.append(Event(t0 + off * tick_s_165, 'A4', 0.95))
                ev_s32_165.append(Event(t0 + (off + 240.0) * tick_s_165, 'A4', 0.95))
    res_s32_165 = _run_all(ev_s32_165, bars_165, cfg)
    assert res_s32_165.diagnostics.state_counts.get('S32', 0) == 1
    assert res_s32_165.diagnostics.state_counts.get('T16', 0) == 0

    # 2b) 140 BPM genuine partial 32nd burst (120, 180, 300, 360) selects S32 (not T16)
    bar_sec_140 = 4.0 * 60.0 / 140.0
    tick_s_140 = bar_sec_140 / 1920.0
    bars_140 = _uniform_bars(4, bar_sec=bar_sec_140, num=4, den=4)
    ev_s32_140: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec_140
        for beat in range(4):
            off = beat * 480.0
            if bi == 2 and beat == 1:
                for tk in (120, 180, 300, 360):
                    ev_s32_140.append(Event(t0 + (off + tk) * tick_s_140, 'A4', 0.95))
            else:
                ev_s32_140.append(Event(t0 + off * tick_s_140, 'A4', 0.95))
                ev_s32_140.append(Event(t0 + (off + 240.0) * tick_s_140, 'A4', 0.95))
    res_s32_140 = _run_all(ev_s32_140, bars_140, cfg)
    assert res_s32_140.diagnostics.state_counts.get('S32', 0) == 1
    assert res_s32_140.diagnostics.state_counts.get('T16', 0) == 0

    # 3a) Unsupported multi-hit drifted beat (k_n=2, spacing >105t) stays S16
    bar_sec_120 = 4.0 * 60.0 / 120.0
    tick_s_120 = bar_sec_120 / 1920.0
    bars_120 = _uniform_bars(4, bar_sec=bar_sec_120, num=4, den=4)
    ev_unsup: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec_120
        for beat in range(4):
            off = beat * 480.0
            if bi == 2 and beat == 2:
                ev_unsup.append(Event(t0 + (off + 62.0) * tick_s_120, 'A4', 0.95))
                ev_unsup.append(Event(t0 + (off + 302.0) * tick_s_120, 'A4', 0.95))
            else:
                ev_unsup.append(Event(t0 + off * tick_s_120, 'A4', 0.95))
                ev_unsup.append(Event(t0 + (off + 240.0) * tick_s_120, 'A4', 0.95))
    res_unsup = _run_all(ev_unsup, bars_120, cfg)
    assert res_unsup.diagnostics.state_counts == {'S16': 16}

    # 3b) Sparse k_n=2 drifted 16th beat resists false T8
    ev_sparse_t8: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec_120
        for beat in range(4):
            off = beat * 480.0
            if bi == 2 and beat == 2:
                ev_sparse_t8.append(Event(t0 + off * tick_s_120, 'A4', 0.95))
                ev_sparse_t8.append(Event(t0 + (off + 148.0) * tick_s_120, 'A4', 0.95))
            else:
                ev_sparse_t8.append(Event(t0 + off * tick_s_120, 'A4', 0.95))
                ev_sparse_t8.append(Event(t0 + (off + 240.0) * tick_s_120, 'A4', 0.95))
    res_sparse_t8 = _run_all(ev_sparse_t8, bars_120, cfg)
    assert res_sparse_t8.diagnostics.state_counts.get('T8', 0) == 0
    assert res_sparse_t8.diagnostics.state_counts == {'S16': 16}

    # 3c) Genuine 3-note triplets at 195 BPM select T8
    bar_sec_195 = 4.0 * 60.0 / 195.0
    tick_s_195 = bar_sec_195 / 1920.0
    bars_195 = _uniform_bars(4, bar_sec=bar_sec_195, num=4, den=4)
    ev_trip_195: list[Event] = []
    for bi in range(4):
        t0 = bi * bar_sec_195
        for beat in range(4):
            off = beat * 480.0
            for tk in (0.0, 160.0, 320.0):
                ev_trip_195.append(Event(t0 + (off + tk) * tick_s_195, 'A4', 0.95))
    res_trip_195 = _run_all(ev_trip_195, bars_195, cfg)
    assert res_trip_195.diagnostics.state_counts == {'T8': 16}
