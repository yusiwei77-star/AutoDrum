"""Unit, parity, and native-loader tests for standalone `bardecoder`."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bardecoder import (
    DEFAULT_MEL_FPS,
    BarGrid,
    BeatTrackerEvidence,
    NativeLibrary,
    align_downbeats_to_drum_flux,
    build_beat_grid_from_bars,
    decode_bar_grid,
    decode_downbeats_dp,
    downbeats_to_bars,
    drum_spectral_flux,
    warmup_bar_decoder,
)


def test_dp_cleans_slivers_and_recovers_missed_downbeat() -> None:
    fps = 50.0
    dur = 18.06
    true_dbs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    raw_dbs = np.array([0.0, 2.0, 2.22, 4.0, 8.0, 10.0, 12.0, 14.0, 16.0], dtype=np.float64)
    raw_beats = np.unique(np.concatenate([np.arange(0.0, 16.1, 0.5), raw_dbs])).astype(np.float64)

    db_logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for t in [0.0, 2.0, 4.0, 8.0, 10.0, 12.0, 14.0, 16.0]:
        db_logits[int(round(t * fps))] = 4.0
    db_logits[int(round(2.22 * fps))] = 1.0

    evidence = BeatTrackerEvidence(
        raw_beats=raw_beats,
        raw_downbeats=raw_dbs,
        beat_logits=db_logits,
        downbeat_logits=db_logits,
        frame_rate_hz=fps,
    )
    decoded = decode_downbeats_dp(evidence, dur)
    for expected in true_dbs:
        assert np.min(np.abs(decoded - expected)) < 1e-3, f'missing {expected} in {decoded}'
    assert np.min(np.abs(decoded - 2.22)) > 0.15


def test_tracks_sudden_and_gradual_tempo_changes() -> None:
    fps = 50.0
    # Part A: sudden 120 -> 85.7 -> 171 BPM (2.0s -> 2.8s -> 1.4s, 30 bars)
    dbs_s: list[float] = [0.0]
    beats_s: list[float] = [0.0]
    for tb, n_bars in ((0.5, 10), (0.7, 10), (0.35, 10)):
        for _ in range(n_bars):
            t0 = dbs_s[-1]
            for k in range(1, 5):
                beats_s.append(t0 + k * tb)
            dbs_s.append(t0 + 4.0 * tb)
    dbs_s_arr = np.asarray(dbs_s, dtype=np.float64)
    dur_s = float(dbs_s_arr[-1] + 0.04)
    logits_s = np.full(int((dur_s + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs_s_arr:
        logits_s[int(round(d * fps))] = 4.0
    ev_s = BeatTrackerEvidence(
        raw_beats=np.unique(beats_s),
        raw_downbeats=dbs_s_arr,
        beat_logits=logits_s,
        downbeat_logits=logits_s,
        frame_rate_hz=fps,
    )
    grid_s, bars_s, meta_s = decode_bar_grid(ev_s, dur_s, drum_logmel=None, align_flux=False)
    assert isinstance(grid_s, BarGrid)
    assert meta_s['decoder'] == 'tempo_2nd_order_dp'
    assert meta_s['align_flux'] is False
    assert len(bars_s) == 30
    for bar, expected_start in zip(bars_s, dbs_s_arr[:-1], strict=True):
        assert abs(bar['start_seconds'] - expected_start) < 1e-3

    # Part B: continuous rubato 2.0s -> 3.7s -> 1.5s (40 bars) + end-to-end flux alignment
    dbs_r: list[float] = [0.0]
    beats_r: list[float] = [0.0]
    for idx in range(40):
        bdur = 2.0 + (3.7 - 2.0) * (idx / 19.0) if idx < 20 else 3.7 + (1.5 - 3.7) * (
            (idx - 20) / 19.0
        )
        t0 = dbs_r[-1]
        for k in range(1, 5):
            beats_r.append(t0 + k * bdur / 4.0)
        dbs_r.append(t0 + bdur)
    dbs_r_arr = np.asarray(dbs_r, dtype=np.float64)
    dur_r = float(dbs_r_arr[-1] + 0.04)
    logits_r = np.full(int((dur_r + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs_r_arr:
        logits_r[int(round(d * fps))] = 4.0
    ev_r = BeatTrackerEvidence(
        raw_beats=np.unique(beats_r),
        raw_downbeats=dbs_r_arr,
        beat_logits=logits_r,
        downbeat_logits=logits_r,
        frame_rate_hz=fps,
    )
    _, bars_r, _ = decode_bar_grid(ev_r, dur_r)
    assert len(bars_r) == 40
    for bar, expected_start in zip(bars_r, dbs_r_arr[:-1], strict=True):
        assert abs(bar['start_seconds'] - expected_start) < 1e-3

    n_frames_r = int((dur_r + 1.0) * DEFAULT_MEL_FPS)
    mel_r = np.full((80, n_frames_r), -80.0, dtype=np.float32)
    for d in dbs_r_arr:
        fi = int(round(d * DEFAULT_MEL_FPS))
        if fi + 4 < n_frames_r:
            mel_r[:, fi : fi + 4] = -15.0
    _grid_r_flux, bars_r_flux, meta_r_flux = decode_bar_grid(
        ev_r, dur_r, drum_logmel=mel_r, align_flux=True
    )
    assert meta_r_flux['decoder'] == 'tempo_2nd_order_dp_flux'
    assert meta_r_flux['align_flux'] is True
    assert len(bars_r_flux) == 40


def test_bridges_silent_breakdown_with_stray_beat() -> None:
    fps = 50.0
    dbs = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 16.0, 18.0, 20.0, 22.0], dtype=np.float64)
    raw_beats = np.unique(
        np.concatenate([np.arange(0.0, 10.1, 0.5), [14.5], np.arange(16.0, 22.1, 0.5)])
    )
    dur = 22.04
    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs:
        logits[int(round(d * fps))] = 4.0

    ev = BeatTrackerEvidence(
        raw_beats=raw_beats,
        raw_downbeats=dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )
    decoded = decode_downbeats_dp(ev, dur)
    assert np.min(np.abs(decoded - 14.5)) > 0.5
    bars = downbeats_to_bars(decoded, dur)
    assert len(bars) == 11
    for idx, bar in enumerate(bars):
        assert abs(bar['start_seconds'] - idx * 2.0) < 1e-3


def test_resists_beat_halving() -> None:
    fps = 50.0
    dbs = np.arange(0.0, 28.81, 1.2, dtype=np.float64)
    first_half_beats = np.arange(0.0, 14.4, 0.3, dtype=np.float64)
    second_half_beats = np.arange(14.4, 28.81, 0.6, dtype=np.float64)
    raw_beats = np.unique(np.concatenate([first_half_beats, second_half_beats]))

    dur = 28.86
    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs:
        logits[int(round(d * fps))] = 4.0

    evidence = BeatTrackerEvidence(
        raw_beats=raw_beats,
        raw_downbeats=dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )
    _grid, bars, _meta = decode_bar_grid(evidence, dur, drum_logmel=None, align_flux=False)
    assert len(bars) == 24
    for idx, bar in enumerate(bars):
        assert abs(bar['start_seconds'] - idx * 1.2) < 1e-3


def test_flux_alignment_corrects_late_early_and_silence() -> None:
    dur = 18.0
    n_frames = int(dur * DEFAULT_MEL_FPS)
    true_dbs = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0], dtype=np.float64)

    mel = np.full((80, n_frames), -80.0, dtype=np.float32)
    for t in true_dbs:
        idx = int(round(t * DEFAULT_MEL_FPS))
        for k in range(10):
            if idx + k < n_frames:
                mel[:, idx + k] = -10.0 - 6.0 * k

    late_aligned, late_meta = align_downbeats_to_drum_flux(true_dbs + 0.024, mel)
    early_aligned, early_meta = align_downbeats_to_drum_flux(true_dbs - 0.016, mel)
    assert float(np.median(np.abs(late_aligned - true_dbs))) < 0.006
    assert float(np.median(np.abs(early_aligned - true_dbs))) < 0.006
    assert late_meta['global_lag_ms'] < -10.0
    assert early_meta['global_lag_ms'] > 5.0

    silent_mel = np.full((80, n_frames), -100.0, dtype=np.float32)
    silent_out, silent_meta = align_downbeats_to_drum_flux(true_dbs + 0.02, silent_mel)
    assert len(silent_out) == len(true_dbs)
    assert np.all(np.diff(silent_out) >= 0.25)
    assert silent_meta['global_lag_ms'] == 0.0


def test_decode_bar_grid_bounds_bars_and_meters() -> None:
    fps = 50.0
    # Case 1: 4/4 with a 20s silent intro -> leading bars remain bounded in [0.1, 5.0]s
    raw_dbs_44 = np.arange(20.0, 32.1, 2.0, dtype=np.float64)
    raw_beats_44 = np.arange(20.0, 32.1, 0.5, dtype=np.float64)
    logits_44 = np.full(int(34.0 * fps), -4.0, dtype=np.float32)
    for t in raw_dbs_44:
        logits_44[int(round(t * fps))] = 4.0
    ev_44 = BeatTrackerEvidence(
        raw_beats=raw_beats_44,
        raw_downbeats=raw_dbs_44,
        beat_logits=logits_44,
        downbeat_logits=logits_44,
        frame_rate_hz=fps,
    )
    grid_44, bars_44, meta_44 = decode_bar_grid(ev_44, 34.0)
    assert meta_44['meter'] == '4/4'
    assert all(0.1 <= (b['end_seconds'] - b['start_seconds']) <= 5.0 for b in bars_44)
    assert all((b['numerator'], b['denominator']) == (4, 4) for b in bars_44)
    q_44 = grid_44.numerator * 4 // grid_44.denominator
    assert all(grid_44.beat_times[k * q_44] == d for k, d in enumerate(grid_44.downbeat_times))
    assert np.all(np.diff(grid_44.beat_times) > 0)

    # Case 2: compound 6/8 (1.8s bar, 0.3s 8th-note beat) + BarGrid.to_dict() serialization
    raw_dbs_68 = np.arange(0.0, 14.5, 1.8, dtype=np.float64)
    raw_beats_68 = np.arange(0.0, 14.5, 0.3, dtype=np.float64)
    logits_68 = np.full(int(16.0 * fps), -4.0, dtype=np.float32)
    for t in raw_dbs_68:
        logits_68[int(round(t * fps))] = 4.0
    ev_68 = BeatTrackerEvidence(
        raw_beats=raw_beats_68,
        raw_downbeats=raw_dbs_68,
        beat_logits=logits_68,
        downbeat_logits=logits_68,
        frame_rate_hz=fps,
    )
    grid_68, bars_68, meta_68 = decode_bar_grid(ev_68, 16.0)
    assert (grid_68.numerator, grid_68.denominator) == (6, 8)
    assert meta_68['meter'] == '6/8'
    assert all(0.1 <= (b['end_seconds'] - b['start_seconds']) <= 5.0 for b in bars_68)
    # Bars must carry the decoded meter so `transcribe_mel(bars=...)` preserves 6/8, not 4/4.
    assert all((b['numerator'], b['denominator']) == (6, 8) for b in bars_68)
    q_68 = grid_68.numerator * 4 // grid_68.denominator
    assert all(grid_68.beat_times[k * q_68] == d for k, d in enumerate(grid_68.downbeat_times))
    grid_dict = grid_68.to_dict()
    assert grid_dict['numerator'] == 6 and grid_dict['denominator'] == 8
    assert grid_dict['downbeat_times'] == grid_68.downbeat_times
    assert grid_dict['source'] == 'bardecoder:dp_flux'


def test_native_numba_python_parity_and_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    has_cc = any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc'))
    backend = warmup_bar_decoder()
    if has_cc:
        assert backend == 'native'
    else:
        return

    rng = np.random.default_rng(2026)
    fps = 50.0
    dbs = np.array([35.0, 37.0, 39.0, 41.0, 47.0, 49.0, 51.0, 53.0], dtype=np.float64)
    beats = np.unique(
        np.concatenate(
            [
                np.arange(35.0, 41.1, 0.5),
                [44.2],
                np.arange(47.0, 53.1, 0.5),
                np.array([37.22]),
            ]
        )
    )
    dur = 55.2
    logits_f32 = np.full(int((dur + 1.0) * fps), -3.5, dtype=np.float32)
    for d in dbs:
        logits_f32[int(round(d * fps))] = 3.8
    logits_f32[int(round(37.22 * fps))] = 0.8

    ev_f32 = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=np.insert(dbs, 2, 37.22),
        beat_logits=logits_f32,
        downbeat_logits=logits_f32,
        frame_rate_hz=fps,
    )
    ev_f64 = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=np.insert(dbs, 2, 37.22),
        beat_logits=logits_f32.astype(np.float64),
        downbeat_logits=logits_f32.astype(np.float64),
        frame_rate_hz=fps,
    )
    ev_empty_logits = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=dbs,
        beat_logits=np.zeros((0,), dtype=np.float32),
        downbeat_logits=np.zeros((0,), dtype=np.float32),
        frame_rate_hz=fps,
    )

    n_frames = int((dur + 0.5) * DEFAULT_MEL_FPS)
    mel = rng.normal(-65.0, 2.0, size=(80, n_frames)).astype(np.float32)
    for d in dbs:
        idx = int(round((d - 0.015) * DEFAULT_MEL_FPS))
        for k in range(6):
            if 0 <= idx + k < n_frames:
                mel[:, idx + k] = -12.0 - 5.0 * k
    mel_3d = mel[None, :, :]
    mel_fortran = np.asfortranarray(mel)
    silent_mel = np.full((80, n_frames), -80.0, dtype=np.float32)

    def run_all() -> dict[str, object]:
        dp_32 = decode_downbeats_dp(ev_f32, dur)
        dp_64 = decode_downbeats_dp(ev_f64, dur)
        dp_empty = decode_downbeats_dp(ev_empty_logits, dur)
        flux = drum_spectral_flux(mel)
        flux_3d = drum_spectral_flux(mel_3d)
        al, al_meta = align_downbeats_to_drum_flux(dp_32, mel)
        al_f, _ = align_downbeats_to_drum_flux(dp_32, mel_fortran)
        al_sil, al_sil_meta = align_downbeats_to_drum_flux(dp_32, silent_mel)
        bars_intro = downbeats_to_bars(al, dur)
        bars_few = downbeats_to_bars(np.array([1.2], dtype=np.float64), 10.0)
        bars_empty = downbeats_to_bars(np.zeros((0,), dtype=np.float64), 1.0)
        grid = build_beat_grid_from_bars(bars_intro, ev_f32)
        g_full, b_full, m_full = decode_bar_grid(ev_f32, dur, drum_logmel=mel_3d, align_flux=True)
        return {
            'dp_32': dp_32,
            'dp_64': dp_64,
            'dp_empty': dp_empty,
            'flux': flux,
            'flux_3d': flux_3d,
            'al': al,
            'al_meta': al_meta,
            'al_f': al_f,
            'al_sil': al_sil,
            'al_sil_meta': al_sil_meta,
            'bars_intro': bars_intro,
            'bars_few': bars_few,
            'bars_empty': bars_empty,
            'grid': grid,
            'g_full': g_full,
            'b_full': b_full,
            'm_full': m_full,
        }

    monkeypatch.setenv('BARDECODER_BACKEND', 'native')
    nat = run_all()
    monkeypatch.setenv('BARDECODER_BACKEND', 'numba')
    assert warmup_bar_decoder() == 'numba'
    num = run_all()
    monkeypatch.setenv('BARDECODER_BACKEND', 'python')
    assert warmup_bar_decoder() == 'python'
    py = run_all()
    monkeypatch.setenv('BARDECODER_BACKEND', 'native')

    for backend_name, cand in (('native', nat), ('numba', num)):
        for key in ('dp_32', 'dp_64', 'dp_empty'):
            assert np.array_equal(cand[key], py[key]), (backend_name, key)
        assert float(np.max(np.abs(cand['flux'] - py['flux']))) < 2e-5  # type: ignore[operator]
        assert float(np.max(np.abs(cand['flux_3d'] - cand['flux']))) < 1e-6  # type: ignore[operator]
        assert float(np.max(np.abs(cand['al'] - py['al']))) < 1e-6  # type: ignore[operator]
        assert float(np.max(np.abs(cand['al_f'] - cand['al']))) < 1e-6  # type: ignore[operator]
        assert float(np.max(np.abs(cand['al_sil'] - py['al_sil']))) < 1e-6  # type: ignore[operator]

        c_meta = cand['al_meta']
        p_meta = py['al_meta']
        assert isinstance(c_meta, dict) and isinstance(p_meta, dict)
        assert c_meta['snapped_bars'] == p_meta['snapped_bars']
        assert c_meta['total_downbeats'] == p_meta['total_downbeats']
        assert abs(c_meta['global_lag_ms'] - p_meta['global_lag_ms']) <= 0.02
        assert abs(c_meta['flux_threshold'] - p_meta['flux_threshold']) <= 0.002
        assert cand['al_sil_meta'] == py['al_sil_meta']

        for bkey in ('bars_intro', 'bars_few', 'bars_empty', 'b_full'):
            nb = cand[bkey]
            pb = py[bkey]
            assert len(nb) == len(pb)  # type: ignore[arg-type]
            for b1, b2 in zip(nb, pb, strict=True):  # type: ignore[arg-type]
                assert abs(b1['start_seconds'] - b2['start_seconds']) < 1e-6
                assert abs(b1['end_seconds'] - b2['end_seconds']) < 1e-6

        ng = cand['g_full']
        pg = py['g_full']
        assert isinstance(ng, BarGrid) and isinstance(pg, BarGrid)
        assert ng.bpm == pytest.approx(pg.bpm, abs=1e-5)
        assert (ng.numerator, ng.denominator) == (pg.numerator, pg.denominator)
        assert np.allclose(ng.beat_times, pg.beat_times, atol=1e-6)
        assert np.allclose(ng.downbeat_times, pg.downbeat_times, atol=1e-6)
        cm = cand['m_full']
        pm = py['m_full']
        assert isinstance(cm, dict) and isinstance(pm, dict)
        assert cm['decoder'] == pm['decoder']
        assert cm['bar_count'] == pm['bar_count']
        assert cm['meter'] == pm['meter']

    from bardecoder._native import native_align_downbeats_from_flux
    from bardecoder._numba import numba_align_downbeats_from_flux

    dp_ref = nat['dp_32']
    assert isinstance(dp_ref, np.ndarray)
    flux_f32 = nat['flux'].astype(np.float32)  # type: ignore[union-attr]
    nat_ff = native_align_downbeats_from_flux(dp_ref, flux_f32, DEFAULT_MEL_FPS, 28.0, 45.0, 0.5)
    num_ff = numba_align_downbeats_from_flux(dp_ref, flux_f32, DEFAULT_MEL_FPS, 28.0, 45.0, 0.5)
    assert nat_ff is not None and num_ff is not None
    assert float(np.max(np.abs(nat_ff[0] - py['al']))) < 1e-6  # type: ignore[operator]
    assert float(np.max(np.abs(num_ff[0] - py['al']))) < 1e-6  # type: ignore[operator]

    for bad_mel in (np.zeros((80,), dtype=np.float32), np.zeros((1, 2, 80, 10), dtype=np.float32)):
        with pytest.raises(ValueError):
            drum_spectral_flux(bad_mel)
        with pytest.raises(ValueError):
            align_downbeats_to_drum_flux(dbs, bad_mel)

    for n_fr in (0, 1, 2):
        tiny = np.full((80, n_fr), -20.0, dtype=np.float32)
        f_tiny = drum_spectral_flux(tiny)
        assert f_tiny.shape == (n_fr,)
        assert np.all(f_tiny == 0.0)
        al_tiny, meta_tiny = align_downbeats_to_drum_flux(dbs, tiny)
        assert np.array_equal(al_tiny, dbs)
        assert meta_tiny['snapped_bars'] == 0
        assert meta_tiny['flux_threshold'] == 0.5

    al_nodbs, meta_nodbs = align_downbeats_to_drum_flux(np.zeros((0,), dtype=np.float64), mel)
    assert len(al_nodbs) == 0
    assert meta_nodbs['total_downbeats'] == 0

    ev_tiny = BeatTrackerEvidence(
        raw_beats=np.zeros((0,), dtype=np.float64),
        raw_downbeats=np.array([0.5], dtype=np.float64),
        beat_logits=np.zeros((0,), dtype=np.float32),
        downbeat_logits=np.zeros((0,), dtype=np.float32),
        frame_rate_hz=fps,
    )
    assert len(decode_downbeats_dp(ev_tiny, 0.2)) == 0


def test_accepts_torch_tensor() -> None:
    import torch

    rng = np.random.default_rng(73)
    fps = 50.0
    dbs = np.array([0.5, 2.5, 4.5, 6.5], dtype=np.float64)
    beats = np.arange(0.5, 7.0, 0.5, dtype=np.float64)
    dur = 7.2
    logits = np.full(int((dur + 1.0) * fps), -3.0, dtype=np.float32)
    for d in dbs:
        logits[int(round(d * fps))] = 3.5
    ev = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )

    n_frames = int(dur * DEFAULT_MEL_FPS)
    mel_np = rng.normal(-40.0, 3.0, size=(80, n_frames)).astype(np.float32)
    for d in dbs:
        fi = int(round(d * DEFAULT_MEL_FPS))
        if fi + 4 < n_frames:
            mel_np[:, fi : fi + 4] = -10.0
    mel_t = torch.from_numpy(mel_np)

    assert np.allclose(drum_spectral_flux(mel_t), drum_spectral_flux(mel_np), atol=1e-6)
    assert np.allclose(drum_spectral_flux(mel_t[None]), drum_spectral_flux(mel_np), atol=1e-6)
    al_t, meta_t = align_downbeats_to_drum_flux(dbs, mel_t)
    al_n, meta_n = align_downbeats_to_drum_flux(dbs, mel_np)
    assert np.allclose(al_t, al_n, atol=1e-6)
    assert meta_t == meta_n

    g_t, b_t, m_t = decode_bar_grid(ev, dur, drum_logmel=mel_t, align_flux=True)
    g_n, b_n, m_n = decode_bar_grid(ev, dur, drum_logmel=mel_np, align_flux=True)
    assert g_t.bpm == pytest.approx(g_n.bpm, abs=1e-6)
    assert len(b_t) == len(b_n)
    assert m_t == m_n

    with pytest.raises(ValueError):
        drum_spectral_flux(torch.zeros((80,), dtype=torch.float32))


def test_windows_native_build_and_discovery_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bardecoder import _native as bn
    from bardecoder import _native_loader as nl

    monkeypatch.delenv('AUTODRUM_CACHE_DIR', raising=False)
    monkeypatch.delenv('BARDECODER_BACKEND', raising=False)
    monkeypatch.delenv('AUTODRUM_BAR_DECODER_BACKEND', raising=False)
    monkeypatch.delenv('AUTODRUM_NATIVE_BACKEND', raising=False)
    assert bn.get_backend_preference() == 'auto'
    monkeypatch.setenv('AUTODRUM_NATIVE_BACKEND', 'numba')
    assert bn.get_backend_preference() == 'numba'
    monkeypatch.setenv('AUTODRUM_BAR_DECODER_BACKEND', 'python')
    assert bn.get_backend_preference() == 'python'
    monkeypatch.setenv('BARDECODER_BACKEND', 'native')
    assert bn.get_backend_preference() == 'native'
    monkeypatch.delenv('BARDECODER_BACKEND', raising=False)
    monkeypatch.delenv('AUTODRUM_BAR_DECODER_BACKEND', raising=False)
    monkeypatch.delenv('AUTODRUM_NATIVE_BACKEND', raising=False)

    monkeypatch.setattr(nl.sys, 'platform', 'win32')
    monkeypatch.setattr(nl.platform, 'machine', lambda: 'AMD64')
    app_data = tmp_path / 'LocalAppData'
    monkeypatch.setenv('LOCALAPPDATA', str(app_data))

    assert nl.native_cache_dir('bar_decoder') == app_data / 'AutoDrum' / 'cache' / 'bar_decoder'
    art_name = bn._NATIVE.artifact_name()
    assert art_name.startswith('libbar_decoder_win32_amd64_')
    assert art_name.endswith('.dll')

    fake_bundled = bn._NATIVE.c_source.parent / '_native' / art_name
    with monkeypatch.context() as mp:
        mp.setattr(Path, 'is_file', lambda p: p == fake_bundled)
        assert bn._NATIVE.bundled_path() == fake_bundled

    vcvars = (
        tmp_path
        / 'VS'
        / 'Microsoft Visual Studio'
        / '2022'
        / 'BuildTools'
        / 'VC'
        / 'Auxiliary'
        / 'Build'
        / 'vcvars64.bat'
    )
    vcvars.parent.mkdir(parents=True)
    vcvars.write_text('@echo off\n', encoding='utf-8')
    monkeypatch.setenv('ProgramFiles', str(tmp_path / 'VS'))
    monkeypatch.setenv('ProgramFiles(x86)', str(tmp_path / 'MissingX86'))
    assert nl.discover_vcvars_bat() == vcvars

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: str | None = None) -> bool:
        del cwd
        recorded_cmds.append(list(cmd))
        out_flags = [c for c in cmd if c.startswith('/Fe:')]
        if out_flags:
            Path(out_flags[0][4:]).write_bytes(b'MZ')
        elif '-o' in cmd:
            Path(cmd[cmd.index('-o') + 1]).write_bytes(b'MZ')
        return True

    target_dll = tmp_path / 'out' / 'bar_decoder.dll'
    monkeypatch.setattr(nl, '_run_compile_cmd', fake_run)
    monkeypatch.setattr(nl.shutil, 'which', lambda tool: f'/fake/{tool}' if tool == 'gcc' else None)
    assert nl._compile_windows_library(bn._NATIVE.c_source, target_dll) is True
    assert '-static-libgcc' in recorded_cmds[0]
    assert target_dll.is_file()

    recorded_cmds.clear()
    target_dll.unlink()
    monkeypatch.setattr(nl.shutil, 'which', lambda tool: f'/fake/{tool}' if tool == 'cl' else None)
    assert nl._compile_windows_library(bn._NATIVE.c_source, target_dll) is True
    assert '/arch:AVX2' in recorded_cmds[0]
    assert '/LD' in recorded_cmds[0]
    assert '/MD' in recorded_cmds[0]
    assert target_dll.is_file()


def test_native_loader_generic_c_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc', 'cl')):
        return

    c_file = tmp_path / 'tiny_add.c'
    c_file.write_text(
        '#ifdef _WIN32\n'
        '__declspec(dllexport)\n'
        '#endif\n'
        'int add_i32(int a, int b) { return a + b; }\n',
        encoding='utf-8',
    )

    def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
        lib.add_i32.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.add_i32.restype = ctypes.c_int
        return lib

    monkeypatch.setenv('AUTODRUM_CACHE_DIR', str(tmp_path / 'cache'))
    native = NativeLibrary('tiny_add', c_file, bind_signatures=_bind)
    lib1 = native.load()
    assert lib1 is not None
    assert int(lib1.add_i32(19, 23)) == 42
    assert native.cache_path().is_file()

    native2 = NativeLibrary('tiny_add', c_file, bind_signatures=_bind)
    lib2 = native2.load()
    assert lib2 is not None
    assert int(lib2.add_i32(-5, 47)) == 42


def test_warmup_avoids_eager_torch_and_numba_import() -> None:
    if not any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc')):
        return
    src_root = str(Path(__file__).resolve().parents[1] / 'src')
    isolated = (
        f'import sys; sys.path.insert(0, {src_root!r}); '
        'import bardecoder; '
        'b = bardecoder.warmup_bar_decoder(); '
        'assert b == "native", b; '
        'assert "numba" not in sys.modules; '
        'assert "torch" not in sys.modules; '
        'assert "drumunet" not in sys.modules'
    )
    subprocess.run([sys.executable, '-c', isolated], check=True, capture_output=True, text=True)


def test_infer_meter_handles_bimodal_compound_and_flux_disambiguation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0

    def _make_evidence(
        n_bars: int, bar_dur: float, pulses_per_bar: list[int]
    ) -> tuple[BeatTrackerEvidence, float]:
        dbs = np.arange(n_bars + 1, dtype=np.float64) * bar_dur
        beats: list[float] = []
        for idx, ppb in enumerate(pulses_per_bar):
            t0 = dbs[idx]
            for j in range(ppb):
                beats.append(t0 + j * bar_dur / float(ppb))
        beats.append(float(dbs[-1]))
        dur = float(dbs[-1] + 0.04)
        logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
        for d in dbs:
            logits[int(round(d * fps))] = 4.0
        ev = BeatTrackerEvidence(
            raw_beats=np.unique(np.asarray(beats, dtype=np.float64)),
            raw_downbeats=dbs,
            beat_logits=logits,
            downbeat_logits=logits,
            frame_rate_hz=fps,
        )
        return ev, dur

    # Case 1: bimodal 6/8 (16 bars with 2 dotted-quarter beats + 8 bars with 6 eighth beats)
    ev_fg, dur_fg = _make_evidence(24, 1.65, [2] * 16 + [6] * 8)
    grid_fg, _bars_fg, meta_fg = decode_bar_grid(ev_fg, dur_fg, drum_logmel=None, align_flux=False)
    assert (grid_fg.numerator, grid_fg.denominator) == (6, 8)
    assert meta_fg['meter'] == '6/8'
    assert grid_fg.bpm == pytest.approx(60.0 * 3.0 / 1.65, abs=0.5)

    # Case 2: bimodal 4/4 half-time (16 bars with 2 half-note beats + 8 bars with 4 quarter beats)
    ev_44, dur_44 = _make_evidence(24, 1.80, [2] * 16 + [4] * 8)
    grid_44, _, meta_44 = decode_bar_grid(ev_44, dur_44, drum_logmel=None, align_flux=False)
    assert (grid_44.numerator, grid_44.denominator) == (4, 4)
    assert meta_44['meter'] == '4/4'

    # Case 3: pure 2-beat tracking disambiguated via drum_logmel bar-phase flux + backend parity
    ev_2b, dur_2b = _make_evidence(12, 1.65, [2] * 12)
    n_frames = int((dur_2b + 0.5) * DEFAULT_MEL_FPS)

    def _make_mel(phases: tuple[float, ...]) -> np.ndarray:
        mel = np.full((80, n_frames), -75.0, dtype=np.float32)
        for bar_idx in range(12):
            t0 = bar_idx * 1.65
            for ph in phases:
                fi = int(round((t0 + ph * 1.65) * DEFAULT_MEL_FPS))
                if 0 <= fi and fi + 3 < n_frames:
                    mel[:, fi : fi + 3] = -12.0
        return mel

    mel_68 = _make_mel((0.0, 2.0 / 6.0, 3.0 / 6.0, 5.0 / 6.0))
    mel_44 = _make_mel((0.0, 0.25, 0.5, 0.75))

    grid_m68, _, _ = decode_bar_grid(ev_2b, dur_2b, drum_logmel=mel_68, align_flux=True)
    grid_m44, _, _ = decode_bar_grid(ev_2b, dur_2b, drum_logmel=mel_44, align_flux=True)
    assert (grid_m68.numerator, grid_m68.denominator) == (6, 8)
    assert (grid_m44.numerator, grid_m44.denominator) == (4, 4)

    if any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc')):
        results = []
        for backend in ('native', 'numba', 'python'):
            monkeypatch.setenv('BARDECODER_BACKEND', backend)
            g, _, m = decode_bar_grid(ev_2b, dur_2b, drum_logmel=mel_68, align_flux=True)
            results.append(((g.numerator, g.denominator), round(g.bpm, 4), m['meter']))
        assert results[0] == results[1] == results[2]
        assert results[0][0] == (6, 8)
        assert results[0][2] == '6/8'
        assert results[0][1] == pytest.approx(60.0 * 3.0 / 1.65, abs=0.5)

    # Case 4: genuine unimodal 5/4 (every bar has 5 quarter-note beats) must remain 5/4
    ev_54, dur_54 = _make_evidence(12, 2.50, [5] * 12)
    grid_54, _, meta_54 = decode_bar_grid(ev_54, dur_54, drum_logmel=None, align_flux=False)
    assert (grid_54.numerator, grid_54.denominator) == (5, 4)
    assert meta_54['meter'] == '5/4'


def test_dp_bridges_single_barline_zigzag_and_flux_snaps_midpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0
    t_bar = 1.90
    true_dbs = np.arange(16, dtype=np.float64) * t_bar
    zigzag_dbs = true_dbs.copy()
    zigzag_dbs[8] += 0.22  # 2.12s + 1.68s = 3.80s <= max_bar (4.18s)
    beats_grid = np.arange(0.0, 15 * t_bar + 0.01, t_bar / 4.0, dtype=np.float64)
    # Remove any tracker beat near true Bar 8 so Stage 1 must bridge 7 -> 9 via nb=2.
    beats = beats_grid[np.abs(beats_grid - true_dbs[8]) > 0.25]
    beats = np.unique(np.concatenate((beats, np.array([zigzag_dbs[8]]))))
    dur = float(true_dbs[-1] + 0.08)
    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for d in zigzag_dbs:
        logits[int(round(d * fps))] = 3.5

    ev = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=zigzag_dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )

    n_frames = int((dur + 0.5) * DEFAULT_MEL_FPS)
    mel = np.full((80, n_frames), -75.0, dtype=np.float32)
    for idx_b, d in enumerate(true_dbs):
        # Put a real +8 ms offset on Bar 8 so linear interpolation differs from flux peak.
        t_hit = float(d) + (0.008 if idx_b == 8 else 0.0)
        fi = int(round(t_hit * DEFAULT_MEL_FPS))
        if 0 <= fi and fi + 3 < n_frames:
            mel[:, fi : fi + 3] = -10.0

    results = []
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        dp = decode_downbeats_dp(ev, dur)
        assert len(dp) == 15
        assert float(np.max(np.abs(dp - np.delete(true_dbs, 8)))) < 1e-6

        grid, bars, _meta = decode_bar_grid(ev, dur, drum_logmel=mel, align_flux=True)
        assert len(bars) == 15
        durs = np.array([b['end_seconds'] - b['start_seconds'] for b in bars], dtype=np.float64)
        assert float(np.max(np.abs(durs[:-1] - t_bar))) < 0.015
        assert abs(bars[8]['start_seconds'] - (true_dbs[8] + 0.008)) < 0.006
        results.append(grid.downbeat_times)

    assert np.allclose(results[0], results[1], atol=1e-6)
    assert np.allclose(results[0], results[2], atol=1e-6)


def test_dp_repairs_short_excursion_and_preserves_3_4_meter_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0

    def _ev_from_durs(durs: list[float]) -> tuple[BeatTrackerEvidence, np.ndarray, float]:
        dbs = np.concatenate(([0.0], np.cumsum(np.asarray(durs, dtype=np.float64))))
        beats = []
        for idx, dt in enumerate(durs):
            n_sub = 3 if abs(dt - 1.05) < 0.05 else 4
            for s in range(n_sub):
                beats.append(float(dbs[idx]) + dt * s / n_sub)
        beats.append(float(dbs[-1]))
        dur = float(dbs[-1] + 0.2)
        logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
        for d in dbs:
            logits[int(round(float(d) * fps))] = 4.0
        ev = BeatTrackerEvidence(
            raw_beats=np.unique(np.asarray(beats, dtype=np.float64)),
            raw_downbeats=dbs,
            beat_logits=logits,
            downbeat_logits=logits,
            frame_rate_hz=fps,
        )
        return ev, dbs, dur

    # Case 1: short 5-bar zero-net-phase excursion flanked by steady 1.32s bars
    durs_exc = [1.32] * 6 + [1.16, 1.32, 1.32, 1.38, 1.42] + [1.32] * 6
    ev_exc, _, dur_exc = _ev_from_durs(durs_exc)

    # Case 2: genuine 3/4 bar (1.05s) between steady 4/4 (1.40s) bars
    durs_34 = [1.40] * 6 + [1.05] + [1.40] * 8
    ev_34, dbs_34, dur_34 = _ev_from_durs(durs_34)

    exc_runs = []
    m34_runs = []
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        out_exc = decode_downbeats_dp(ev_exc, dur_exc)
        assert len(out_exc) == len(durs_exc) + 1
        assert float(np.max(np.abs(np.diff(out_exc) - 1.32))) < 1e-6
        exc_runs.append(out_exc)

        out_34 = decode_downbeats_dp(ev_34, dur_34)
        assert len(out_34) == len(dbs_34)
        assert float(np.max(np.abs(out_34 - dbs_34))) < 1e-6
        assert np.diff(out_34)[6] == pytest.approx(1.05, abs=1e-6)
        m34_runs.append(out_34)

    for arr in (exc_runs, m34_runs):
        assert np.array_equal(arr[0], arr[1])
        assert np.array_equal(arr[0], arr[2])


def test_flux_alignment_resists_isolated_anticipation_with_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t_bar = 1.20
    dbs = np.arange(1, 13, dtype=np.float64) * t_bar
    dur = float(dbs[-1] + 1.0)
    n_frames = int(dur * DEFAULT_MEL_FPS) + 10
    mel = np.full((80, n_frames), -75.0, dtype=np.float32)

    for idx_b, d in enumerate(dbs):
        if idx_b == 4:
            # No on-beat hit at bar 5; place a loud anticipation -42 ms earlier.
            t_hit = float(d) - 0.042
            lvl = -4.0
        else:
            t_hit = float(d)
            lvl = -14.0
        fi = int(round(t_hit * DEFAULT_MEL_FPS))
        if 0 <= fi and fi + 3 < n_frames:
            mel[:, fi : fi + 3] = lvl

    aligned_runs = []
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        al, _meta = align_downbeats_to_drum_flux(dbs, mel)
        assert len(al) == len(dbs)
        # Isolated -42 ms anticipation must not pull Bar 5 off the grid.
        assert abs(float(al[4]) - float(dbs[4])) < 0.015
        # Regular bars still align within < 6 ms.
        regular_err = np.delete(np.abs(al - dbs), 4)
        assert float(np.max(regular_err)) < 0.006
        aligned_runs.append(al)

    assert np.allclose(aligned_runs[0], aligned_runs[1], atol=1e-6)
    assert np.allclose(aligned_runs[0], aligned_runs[2], atol=1e-6)

    # Silent audio with uneven downbeats must remain unchanged and identical across backends.
    dbs_uneven = np.array([1.0, 2.5, 4.0, 5.60, 7.0, 8.5, 10.0], dtype=np.float64)
    mel_sil = np.full((80, int(12 * DEFAULT_MEL_FPS)), -75.0, dtype=np.float32)
    sil_runs = []
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        al_sil, meta_sil = align_downbeats_to_drum_flux(dbs_uneven, mel_sil)
        assert meta_sil['snapped_bars'] == 0
        assert np.allclose(al_sil, dbs_uneven, atol=1e-6)
        sil_runs.append(al_sil)
    assert np.allclose(sil_runs[0], sil_runs[1], atol=1e-6)
    assert np.allclose(sil_runs[0], sil_runs[2], atol=1e-6)


def test_dp_repairs_long_beat_phase_excursions_and_preserves_real_meter_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0

    def _build_from_counts(
        bar_beat_counts: list[int],
        beat_durs: float | list[float],
    ) -> tuple[BeatTrackerEvidence, np.ndarray, np.ndarray, float]:
        total_beats = sum(bar_beat_counts)
        if isinstance(beat_durs, (int, float)):
            beats = np.arange(0, total_beats + 1, dtype=np.float64) * float(beat_durs)
        else:
            assert len(beat_durs) == total_beats
            beats = np.concatenate(([0.0], np.cumsum(np.asarray(beat_durs, dtype=np.float64))))
        db_indices = [0]
        acc = 0
        for cnt in bar_beat_counts:
            acc += cnt
            db_indices.append(acc)
        raw_dbs = beats[np.asarray(db_indices, dtype=np.int64)]
        dur = float(beats[-1] + 0.08)
        logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
        for d in raw_dbs:
            logits[int(round(float(d) * fps))] = 4.0
        ev = BeatTrackerEvidence(
            raw_beats=beats,
            raw_downbeats=raw_dbs,
            beat_logits=logits,
            downbeat_logits=logits,
            frame_rate_hz=fps,
        )
        return ev, beats, raw_dbs, dur

    def _build_mel(
        total_seconds: float,
        hits: np.ndarray,
    ) -> np.ndarray:
        n_frames = int((total_seconds + 0.5) * DEFAULT_MEL_FPS)
        mel = np.full((80, n_frames), -75.0, dtype=np.float32)
        envelope = np.array([-55.0, -35.0, -18.0, -10.0, -25.0, -45.0], dtype=np.float32)
        for t_hit in hits:
            fi = int(round(float(t_hit) * DEFAULT_MEL_FPS))
            if 0 <= fi and fi + 6 < n_frames:
                mel[:, fi : fi + 6] = envelope
        return mel

    # Case 1: 11-bar [6, 4x9, 2] half-bar excursion with slight live-drummer drift inside
    durs_1 = [0.512] * (7 * 4) + [0.515] * (11 * 4) + [0.512] * (7 * 4)
    ev_1, beats_1, _, dur_1 = _build_from_counts([4] * 7 + [6] + [4] * 9 + [2] + [4] * 7, durs_1)
    expected_1 = beats_1[np.arange(0, len(beats_1), 4)]

    # Case 2: 11-bar [2, 4x9, 2] same-sign half-bar excursion (40 beats -> 10 repaired bars)
    ev_2, beats_2, _, dur_2 = _build_from_counts([4] * 7 + [2] + [4] * 9 + [2] + [4] * 7, 0.520)
    expected_2 = beats_2[np.arange(0, len(beats_2), 4)]

    # Case 3 (with active drum_logmel): steady drum hits on every 8th note -> repaired cleanly
    hits_active = np.unique(np.concatenate([beats_1, 0.5 * (beats_1[:-1] + beats_1[1:])]))
    mel_active = _build_mel(dur_1, hits_active)

    # Case 4 (negative control A): single unpaired genuine 2/4 bar [4x7, 2, 4x8]
    ev_neg_a, _, expected_neg_a, dur_neg_a = _build_from_counts([4] * 7 + [2] + [4] * 8, 0.50)

    # Case 5 (negative control B): genuine [5/4, 4/4x15, 3/4] mixed-meter passage (Val-100 model)
    ev_neg_b, _, expected_neg_b, dur_neg_b = _build_from_counts(
        [4] * 7 + [5] + [4] * 15 + [3] + [4] * 7, 0.60
    )

    # Case 6 (negative control C): genuine 2/4 rest bar [4x7, 2, 4x8, 6, 4x7] + silent rest mel
    ev_neg_c, beats_c, expected_neg_c, dur_neg_c = _build_from_counts(
        [4] * 7 + [2] + [4] * 8 + [6] + [4] * 7, 0.525
    )
    rest_start = float(beats_c[7 * 4])
    rest_end = float(beats_c[7 * 4 + 2])
    hits_c_all = np.arange(0.0, float(beats_c[-1]), 0.2625, dtype=np.float64)
    # Keep beat-0 hit at rest_start, silence the rest interior (after edge margin)
    hits_c = hits_c_all[(hits_c_all <= rest_start + 0.005) | (hits_c_all >= rest_end - 0.005)]
    mel_rest = _build_mel(dur_neg_c, hits_c)

    runs: dict[str, list[np.ndarray]] = {k: [] for k in ('c1', 'c2', 'c3', 'na', 'nb', 'nc')}
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        out_1 = decode_downbeats_dp(ev_1, dur_1)
        out_2 = decode_downbeats_dp(ev_2, dur_2)
        grid_3, bars_3, _ = decode_bar_grid(ev_1, dur_1, drum_logmel=mel_active, align_flux=True)
        out_3 = np.asarray(grid_3.downbeat_times, dtype=np.float64)
        out_na = decode_downbeats_dp(ev_neg_a, dur_neg_a)
        out_nb = decode_downbeats_dp(ev_neg_b, dur_neg_b)
        grid_c, bars_c, _ = decode_bar_grid(
            ev_neg_c, dur_neg_c, drum_logmel=mel_rest, align_flux=False
        )
        out_nc = np.asarray(grid_c.downbeat_times, dtype=np.float64)

        assert np.allclose(out_1, expected_1, atol=1e-6)
        assert np.allclose(out_2, expected_2, atol=1e-6)
        assert len(bars_3) == len(expected_1) - 1
        assert np.max(np.abs(out_3 - expected_1[:-1])) < 0.015
        assert np.allclose(out_na, expected_neg_a, atol=1e-6)
        assert np.allclose(out_nb, expected_neg_b, atol=1e-6)
        assert len(bars_c) == len(expected_neg_c) - 1
        assert np.allclose(out_nc, expected_neg_c[:-1], atol=1e-6)

        runs['c1'].append(out_1)
        runs['c2'].append(out_2)
        runs['c3'].append(out_3)
        runs['na'].append(out_na)
        runs['nb'].append(out_nb)
        runs['nc'].append(out_nc)

    for arr in runs.values():
        assert np.array_equal(arr[0], arr[1])
        assert np.array_equal(arr[0], arr[2])


def _synth_band_mel(
    total_seconds: float,
    band_hits: list[tuple[slice, float, float]],
    *,
    n_mels: int = 80,
) -> np.ndarray:
    """Create synthetic `[n_mels, T]` Log-Mel spectrogram with band-specific attack/decay hits."""
    n_frames = int((total_seconds + 0.5) * DEFAULT_MEL_FPS)
    mel = np.full((n_mels, n_frames), -75.0, dtype=np.float32)
    env = np.array([1.0, 0.70, 0.45, 0.25, 0.10, 0.0], dtype=np.float32)
    for band_slice, t_hit, peak_db in band_hits:
        fi = int(round(float(t_hit) * DEFAULT_MEL_FPS))
        if 0 <= fi and fi + 6 < n_frames:
            vals = -75.0 + (peak_db + 75.0) * env[:, None]
            mel[band_slice, fi : fi + 6] = np.maximum(mel[band_slice, fi : fi + 6], vals.T)
    return mel


def test_octave_merge_half_bars_with_2_4_turnaround_and_meter_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0
    # 8 full bars (3.70s) + 1 genuine 2/4 turnaround bar (1.85s) + 8 full bars (3.70s)
    half_dur = 1.85
    half_steps = [0.0] + [half_dur] * 33
    half_dbs = np.cumsum(np.asarray(half_steps, dtype=np.float64))
    dur = float(half_dbs[-1] + 0.06)

    # True downbeats follow even phase before turnaround (bar 8) and odd phase after it.
    true_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 19, 21, 23, 25, 27, 29, 31, 33]
    expected_dbs = half_dbs[np.asarray(true_indices, dtype=np.int64)]

    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for idx_h, t in enumerate(half_dbs):
        logits[int(round(float(t) * fps))] = 6.0 if idx_h in true_indices else 1.0

    # Snare in mid-band [12:42] hits at every half-bar midpoint (0.50 of 1.85s = beats 2 & 4).
    hits: list[tuple[slice, float, float]] = []
    for k in range(len(half_dbs) - 1):
        t0 = float(half_dbs[k])
        hits.append((slice(0, 10), t0, -10.0))
        hits.append((slice(50, 75), t0, -12.0))
        hits.append((slice(12, 42), t0 + 0.5 * half_dur, -20.0))
    mel = _synth_band_mel(dur, hits)

    for sub_per_half in (4, 2):
        beats = np.arange(
            0.0, float(half_dbs[-1]) + 0.01, half_dur / sub_per_half, dtype=np.float64
        )
        ev = BeatTrackerEvidence(
            raw_beats=beats,
            raw_downbeats=half_dbs,
            beat_logits=logits,
            downbeat_logits=logits,
            frame_rate_hz=fps,
        )
        grids: list[BarGrid] = []
        for backend in ('native', 'numba', 'python'):
            monkeypatch.setenv('BARDECODER_BACKEND', backend)
            grid, bars, meta = decode_bar_grid(ev, dur, drum_logmel=mel, align_flux=True)
            assert meta['octave_adjustment'] == 'merge_half'
            assert (grid.numerator, grid.denominator) == (4, 4)
            assert grid.bpm == pytest.approx(60.0 * 4.0 / (2.0 * half_dur), abs=2.0)
            assert len(bars) == 17
            assert abs((bars[8]['end_seconds'] - bars[8]['start_seconds']) - half_dur) < 0.05
            assert np.max(np.abs(np.asarray(grid.downbeat_times) - expected_dbs[:-1])) < 0.015
            grids.append(grid)
        assert np.allclose(grids[0].downbeat_times, grids[1].downbeat_times, atol=1e-6)
        assert np.allclose(grids[0].downbeat_times, grids[2].downbeat_times, atol=1e-6)
        assert np.allclose(grids[0].beat_times, grids[2].beat_times, atol=1e-6)


def test_octave_split_double_bars_and_meter_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = 50.0
    true_bar = 1.25
    expected_dbs = np.arange(0.0, 16 * true_bar + 0.01, true_bar, dtype=np.float64)
    double_dbs = expected_dbs[::2]
    dur = float(expected_dbs[-1] + 0.07)
    beats = np.arange(0.0, float(expected_dbs[-1]) + 0.01, true_bar / 2.0, dtype=np.float64)

    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for d in double_dbs:
        logits[int(round(float(d) * fps))] = 8.0

    # Kick on quarter notes (0, 2/8, 4/8, 6/8), snare on backbeats (1/8, 3/8, 5/8, 7/8).
    hits: list[tuple[slice, float, float]] = []
    for s in double_dbs[:-1]:
        d2 = 2.0 * true_bar
        for j in (0, 2, 4, 6):
            hits.append((slice(0, 10), float(s) + d2 * j / 8.0, -10.0))
            hits.append((slice(50, 75), float(s) + d2 * j / 8.0, -12.0))
        for j in (1, 3, 5, 7):
            hits.append((slice(12, 42), float(s) + d2 * j / 8.0, -20.0))
    mel = _synth_band_mel(dur, hits)

    ev = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=double_dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )
    runs: list[np.ndarray] = []
    for backend in ('native', 'numba', 'python'):
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        grid, bars, meta = decode_bar_grid(ev, dur, drum_logmel=mel, align_flux=True)
        assert meta['octave_adjustment'] == 'split_double'
        assert (grid.numerator, grid.denominator) == (4, 4)
        assert grid.bpm == pytest.approx(60.0 * 4.0 / true_bar, abs=2.0)
        assert len(bars) == 16
        out_dbs = np.asarray(grid.downbeat_times, dtype=np.float64)
        assert np.max(np.abs(out_dbs - expected_dbs[:-1])) < 0.015
        runs.append(out_dbs)
    assert np.allclose(runs[0], runs[1], atol=1e-6)
    assert np.allclose(runs[0], runs[2], atol=1e-6)


def test_octave_disambiguation_negative_controls_and_logit_excursion_guard() -> None:
    fps = 50.0

    # Negative A: genuine 6/8 compound groove (1.80s, 6 eighth-note pulses) stays untouched.
    dbs_68 = np.arange(0.0, 12 * 1.80 + 0.01, 1.80, dtype=np.float64)
    beats_68 = np.arange(0.0, 12 * 1.80 + 0.01, 0.30, dtype=np.float64)
    dur_68 = float(dbs_68[-1] + 0.06)
    logits_68 = np.full(int((dur_68 + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs_68:
        logits_68[int(round(float(d) * fps))] = 5.0
    hits_68: list[tuple[slice, float, float]] = []
    for s in dbs_68[:-1]:
        hits_68.append((slice(0, 10), float(s), -12.0))
        for sub in (1, 2, 4, 5):
            hits_68.append((slice(12, 42), float(s) + 1.80 * sub / 6.0, -14.0))
    mel_68 = _synth_band_mel(dur_68, hits_68)
    ev_68 = BeatTrackerEvidence(beats_68, dbs_68, logits_68, logits_68, fps)
    g68, b68, m68 = decode_bar_grid(ev_68, dur_68, drum_logmel=mel_68, align_flux=True)
    assert m68['octave_adjustment'] == 'none'
    assert (g68.numerator, g68.denominator) == (6, 8)
    assert len(b68) == 12

    # Negative B: genuine 1.0x half-time 4/4 (snare on 0.50) with equal strong downbeat logits.
    dbs_ht = np.arange(0.0, 12 * 1.85 + 0.01, 1.85, dtype=np.float64)
    beats_ht = np.arange(0.0, 12 * 1.85 + 0.01, 1.85 / 4.0, dtype=np.float64)
    dur_ht = float(dbs_ht[-1] + 0.06)
    logits_ht = np.full(int((dur_ht + 1.0) * fps), -4.0, dtype=np.float32)
    for idx_b, d in enumerate(dbs_ht):
        logits_ht[int(round(float(d) * fps))] = 6.5 if idx_b % 2 == 0 else 6.2
    hits_ht = [
        h
        for s in dbs_ht[:-1]
        for h in ((slice(0, 10), float(s), -12.0), (slice(12, 42), float(s) + 0.925, -10.0))
    ]
    mel_ht = _synth_band_mel(dur_ht, hits_ht)
    ev_ht = BeatTrackerEvidence(beats_ht, dbs_ht, logits_ht, logits_ht, fps)
    _ght, bht, mht = decode_bar_grid(ev_ht, dur_ht, drum_logmel=mel_ht, align_flux=True)
    assert mht['octave_adjustment'] == 'none'
    assert len(bht) == 12

    # Negative C: genuine slow 1.0x ballad (mp = 3.60s > 3.12s) stays untouched.
    dbs_sl = np.arange(0.0, 10 * 3.60 + 0.01, 3.60, dtype=np.float64)
    beats_sl = np.arange(0.0, 10 * 3.60 + 0.01, 0.90, dtype=np.float64)
    dur_sl = float(dbs_sl[-1] + 0.06)
    logits_sl = np.full(int((dur_sl + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs_sl:
        logits_sl[int(round(float(d) * fps))] = 6.0
    hits_sl = [
        (slice(12, 42), float(s) + 3.60 * j / 8.0, -14.0)
        for s in dbs_sl[:-1]
        for j in (1, 3, 5, 7)
    ] + [
        (slice(0, 10), float(s) + 3.60 * j / 8.0, -14.0)
        for s in dbs_sl[:-1]
        for j in (0, 2, 4, 6)
    ]
    mel_sl = _synth_band_mel(dur_sl, hits_sl)
    ev_sl = BeatTrackerEvidence(beats_sl, dbs_sl, logits_sl, logits_sl, fps)
    _gsl, bsl, msl = decode_bar_grid(ev_sl, dur_sl, drum_logmel=mel_sl, align_flux=True)
    assert msl['octave_adjustment'] == 'none'
    assert len(bsl) == 10

    # Negative D: high-confidence 2/4-flanked passage (logit +12.0 > 10.5) & >18-bar span preserved.
    def _build_count_ev(
        counts: list[int], inner_logit: float
    ) -> tuple[BeatTrackerEvidence, np.ndarray, float]:
        tot_b = sum(counts)
        b_arr = np.arange(0, tot_b + 1, dtype=np.float64) * 0.50
        db_idx = [0]
        acc = 0
        for cnt in counts:
            acc += cnt
            db_idx.append(acc)
        r_dbs = b_arr[np.asarray(db_idx, dtype=np.int64)]
        d_tot = float(b_arr[-1] + 0.08)
        lg = np.full(int((d_tot + 1.0) * fps), -4.0, dtype=np.float32)
        for idx_d, d in enumerate(r_dbs):
            is_inner = 6 <= idx_d <= len(counts) - 6
            lg[int(round(float(d) * fps))] = inner_logit if is_inner else 5.0
        return BeatTrackerEvidence(b_arr, r_dbs, lg, lg, fps), r_dbs, d_tot

    ev_hi, dbs_hi, dur_hi = _build_count_ev([4] * 5 + [6] + [4] * 9 + [2] + [4] * 5, 12.0)
    assert np.allclose(decode_downbeats_dp(ev_hi, dur_hi), dbs_hi, atol=1e-6)

    ev_19, dbs_19, dur_19 = _build_count_ev([4] * 4 + [6] + [4] * 17 + [2] + [4] * 4, 4.0)
    assert np.allclose(decode_downbeats_dp(ev_19, dur_19), dbs_19, atol=1e-6)


def test_constant_tempo_head_and_tail_bar_bounds_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backends = ['python', 'numba']
    if any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc')):
        backends.append('native')

    cases: list[tuple[np.ndarray, float, list[tuple[float, float]]]] = [
        # 1) Short lead-in 0.090s & short tail 0.090s: neither clamps to 0.0 or duration_seconds
        (
            np.array([0.090, 2.090, 4.090, 6.090], dtype=np.float64),
            6.180,
            [(0.090, 2.090), (2.090, 4.090), (4.090, 6.090)],
        ),
        # 2) Partial pickup 2.586s (virtual start < 0) & long tail 0.500s (virtual end > dur)
        (
            np.array([2.586, 4.586, 6.586], dtype=np.float64),
            7.086,
            [
                (-1.414, 0.586),
                (0.586, 2.586),
                (2.586, 4.586),
                (4.586, 6.586),
                (6.586, 8.586),
            ],
        ),
        # 3) Partial pickup 2.086s -> 0.086s <= head_eps (no extra negative bar, no 0.0 clamp)
        (
            np.array([2.086, 4.086, 6.086], dtype=np.float64),
            6.500,
            [(0.086, 2.086), (2.086, 4.086), (4.086, 6.086), (6.086, 8.086)],
        ),
        # 4) Oversized intro 4.501s -> multiple constant-tempo bars back from first downbeat
        (
            np.array([4.501, 6.501, 8.501], dtype=np.float64),
            8.600,
            [
                (-1.499, 0.501),
                (0.501, 2.501),
                (2.501, 4.501),
                (4.501, 6.501),
                (6.501, 8.501),
            ],
        ),
        # 5) Micro first/last downbeat gap (<0.4s) falls back to median (2.0s), not 0.5s clip
        (
            np.array([1.0, 1.25, 3.25, 5.25, 7.25, 9.25, 11.25, 11.50], dtype=np.float64),
            12.0,
            [
                (-1.0, 1.0),
                (1.0, 1.25),
                (1.25, 3.25),
                (3.25, 5.25),
                (5.25, 7.25),
                (7.25, 9.25),
                (9.25, 11.25),
                (11.25, 11.50),
                (11.50, 13.50),
            ],
        ),
        # 6) Multi-bar oversized first (>max_bar) & last (>med*max_mult) gap falls back to median
        (
            np.array([1.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 20.8], dtype=np.float64),
            21.3,
            [
                (-1.0, 1.0),
                (1.0, 3.0),
                (3.0, 5.0),
                (5.0, 7.0),
                (7.0, 9.0),
                (9.0, 11.0),
                (11.0, 13.0),
                (13.0, 15.0),
                (15.0, 17.0),
                (17.0, 18.9),
                (18.9, 20.8),
                (20.8, 22.8),
            ],
        ),
    ]

    for dbs, dur, expected in cases:
        per_backend: list[np.ndarray] = []
        for backend in backends:
            monkeypatch.setenv('BARDECODER_BACKEND', backend)
            bars = downbeats_to_bars(dbs, dur)
            arr = np.asarray(
                [(b['start_seconds'], b['end_seconds']) for b in bars],
                dtype=np.float64,
            )
            per_backend.append(arr)
            np.testing.assert_allclose(arr, np.asarray(expected, dtype=np.float64), atol=1e-9)
        for other in per_backend[1:]:
            np.testing.assert_allclose(per_backend[0], other, atol=1e-12)


def test_infer_meter_fast_4_4_and_6_8_with_two_beat_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    fps = 50.0
    bar_dur = 1.10  # < 1.35s legacy wall, >= 0.85s upgraded wall
    n_bars = 12
    dbs = np.arange(n_bars + 1, dtype=np.float64) * bar_dur
    beats = np.arange(n_bars * 2 + 1, dtype=np.float64) * (bar_dur / 2.0)
    dur = float(dbs[-1] + 0.06)
    logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
    for d in dbs:
        logits[int(round(float(d) * fps))] = 4.0
    ev = BeatTrackerEvidence(
        raw_beats=beats,
        raw_downbeats=dbs,
        beat_logits=logits,
        downbeat_logits=logits,
        frame_rate_hz=fps,
    )

    # Fast 4/4: kick on beats 1 & 3 (0, 0.5), mid-band snare [12:42] on beats 2 & 4 (0.25, 0.75)
    hits_44: list[tuple[slice, float, float]] = []
    for s in dbs[:-1]:
        hits_44.append((slice(0, 10), float(s), -12.0))
        hits_44.append((slice(0, 10), float(s) + 0.50 * bar_dur, -12.0))
        hits_44.append((slice(12, 42), float(s) + 0.25 * bar_dur, -14.0))
        hits_44.append((slice(12, 42), float(s) + 0.75 * bar_dur, -14.0))
    mel_44 = _synth_band_mel(dur, hits_44)

    # Fast 6/8: compound hits at 0, 1/6, 2/6, 3/6, 4/6, 5/6
    hits_68: list[tuple[slice, float, float]] = []
    for s in dbs[:-1]:
        hits_68.append((slice(0, 10), float(s), -12.0))
        for sub in (1, 2, 3, 4, 5):
            hits_68.append((slice(12, 42), float(s) + bar_dur * sub / 6.0, -14.0))
    mel_68 = _synth_band_mel(dur, hits_68)

    backends = ['python', 'numba']
    if any(shutil.which(cc) for cc in ('clang', 'cc', 'gcc')):
        backends.append('native')

    res_44 = []
    res_68 = []
    for backend in backends:
        monkeypatch.setenv('BARDECODER_BACKEND', backend)
        g44, b44, m44 = decode_bar_grid(ev, dur, drum_logmel=mel_44, align_flux=True)
        g44_3d, _, m44_3d = decode_bar_grid(
            ev, dur, drum_logmel=mel_44[None, :, :], align_flux=True
        )
        g44_t, _, _ = decode_bar_grid(
            ev, dur, drum_logmel=torch.from_numpy(mel_44), align_flux=True
        )
        assert (g44.numerator, g44.denominator) == (4, 4)
        assert m44['meter'] == '4/4'
        assert all((b['numerator'], b['denominator']) == (4, 4) for b in b44)
        assert (g44_3d.numerator, g44_3d.denominator) == (4, 4)
        assert m44_3d['meter'] == '4/4'
        assert (g44_t.numerator, g44_t.denominator) == (4, 4)
        res_44.append(((g44.numerator, g44.denominator), round(g44.bpm, 4)))

        g68, b68, m68 = decode_bar_grid(ev, dur, drum_logmel=mel_68, align_flux=True)
        g68_3d, _, _ = decode_bar_grid(ev, dur, drum_logmel=mel_68[None, :, :], align_flux=True)
        assert (g68.numerator, g68.denominator) == (6, 8)
        assert m68['meter'] == '6/8'
        assert all((b['numerator'], b['denominator']) == (6, 8) for b in b68)
        assert (g68_3d.numerator, g68_3d.denominator) == (6, 8)
        res_68.append(((g68.numerator, g68.denominator), round(g68.bpm, 4)))

    assert len(set(res_44)) == 1
    assert len(set(res_68)) == 1


def test_mel_band_slices_and_128mel_octave_disambiguation() -> None:
    from bardecoder.decoder import _mel_band_slices

    assert _mel_band_slices(80) == (slice(0, 10), slice(12, 42), slice(52, None))
    assert _mel_band_slices(128) == (slice(0, 16), slice(19, 67), slice(83, None))

    # Build synthetic 128-Mel double-bar (needs split_double) and half-bar (needs merge_half)
    fps = 50.0
    n_bars = 12

    # 1) 128-Mel merge_half: 1.05s half-bars -> 2.10s 4/4 bars
    bar_h = 1.05
    dbs_h = np.arange(n_bars * 2 + 1, dtype=np.float64) * bar_h
    beats_h = np.arange(n_bars * 4 + 1, dtype=np.float64) * (bar_h / 2.0)
    dur_h = float(dbs_h[-1] + 0.1)
    dl_h = np.full(int((dur_h + 1.0) * fps), -4.0, dtype=np.float32)
    bl_h = np.full(int((dur_h + 1.0) * fps), -4.0, dtype=np.float32)
    for bt in beats_h:
        bl_h[int(round(float(bt) * fps))] = 4.0
    for i, d in enumerate(dbs_h):
        dl_h[int(round(float(d) * fps))] = 4.0 if (i % 2 == 0) else 0.5
    ev_h = BeatTrackerEvidence(
        raw_beats=beats_h,
        raw_downbeats=dbs_h,
        beat_logits=bl_h,
        downbeat_logits=dl_h,
        frame_rate_hz=fps,
    )
    hits_h: list[tuple[slice, float, float]] = []
    for i, s in enumerate(dbs_h[:-1]):
        if i % 2 == 0:
            hits_h.append((slice(0, 16), float(s), -12.0))
            hits_h.append((slice(19, 67), float(s) + 0.5 * bar_h, -12.0))
        else:
            hits_h.append((slice(0, 16), float(s), -12.0))
            hits_h.append((slice(19, 67), float(s) + 0.5 * bar_h, -12.0))
    mel_h = _synth_band_mel(dur_h, hits_h, n_mels=128)
    g_h, _, meta_h = decode_bar_grid(ev_h, dur_h, drum_logmel=mel_h, align_flux=True)
    assert meta_h['octave_adjustment'] == 'merge_half'
    assert (g_h.numerator, g_h.denominator) == (4, 4)

    # 2) 128-Mel split_double: 2.80s double-bars -> 1.40s 4/4 bars
    bar_d = 2.80
    dbs_d = np.arange(n_bars + 1, dtype=np.float64) * bar_d
    beats_d = np.arange(n_bars * 8 + 1, dtype=np.float64) * (bar_d / 8.0)
    dur_d = float(dbs_d[-1] + 0.1)
    dl_d = np.full(int((dur_d + 1.0) * fps), -4.0, dtype=np.float32)
    bl_d = np.full(int((dur_d + 1.0) * fps), -4.0, dtype=np.float32)
    for bt in beats_d:
        bl_d[int(round(float(bt) * fps))] = 4.0
    for d in dbs_d:
        dl_d[int(round(float(d) * fps))] = 4.0
    ev_d = BeatTrackerEvidence(
        raw_beats=beats_d,
        raw_downbeats=dbs_d,
        beat_logits=bl_d,
        downbeat_logits=dl_d,
        frame_rate_hz=fps,
    )
    hits_d: list[tuple[slice, float, float]] = []
    for s in dbs_d[:-1]:
        for half in (0.0, 0.5):
            base = float(s) + half * bar_d
            hits_d.append((slice(0, 16), base, -12.0))
            hits_d.append((slice(19, 67), base + 0.125 * bar_d, -12.0))
            hits_d.append((slice(0, 16), base + 0.25 * bar_d, -12.0))
            hits_d.append((slice(19, 67), base + 0.375 * bar_d, -12.0))
    mel_d = _synth_band_mel(dur_d, hits_d, n_mels=128)
    g_d, _, meta_d = decode_bar_grid(ev_d, dur_d, drum_logmel=mel_d, align_flux=True)
    assert meta_d['octave_adjustment'] == 'split_double'
    assert (g_d.numerator, g_d.denominator) == (4, 4)


def test_refine_meter_from_events_guards_and_upgrades() -> None:
    from bardecoder import BarGrid, refine_meter_from_events

    def _mk_bars(n: int, dur: float, num: int, den: int) -> tuple[list[dict[str, float]], BarGrid]:
        bars = [
            {
                'start_seconds': i * dur,
                'end_seconds': (i + 1) * dur,
                'numerator': num,
                'denominator': den,
            }
            for i in range(n)
        ]
        qb = max(1, num * 4 // den)
        bpm = 60.0 * qb / dur
        bts = [i * (dur / qb) for i in range(n * qb + 1)]
        grid = BarGrid(
            id='test',
            bpm=bpm,
            numerator=num,
            denominator=den,
            beat_times=bts,
            downbeat_times=[b['start_seconds'] for b in bars],
            confidence=0.95,
            source='test',
        )
        return bars, grid

    # 1) Clear 3/4 waltz mislabeled as 4/4 -> upgrades to 3/4
    bars_w, grid_w = _mk_bars(16, 1.5, 4, 4)
    evs_w: list[dict[str, object]] = []
    for i in range(16):
        t0 = i * 1.5
        evs_w.append({'onset_seconds': t0, 'labels': ['kick', 'hihat_closed']})
        evs_w.append({'onset_seconds': t0 + 0.5, 'labels': ['snare', 'hihat_closed']})
        evs_w.append({'onset_seconds': t0 + 1.0, 'labels': ['snare', 'hihat_closed']})
    rb_w, rg_w, meta_w = refine_meter_from_events(bars_w, evs_w, grid=grid_w)
    assert meta_w['changed'] is True
    assert (rg_w.numerator, rg_w.denominator) == (3, 4)
    assert all((b['numerator'], b['denominator']) == (3, 4) for b in rb_w)

    # 2) Clear 6/8 groove mislabeled as 6/4 -> upgrades to 6/8
    bars_c, grid_c = _mk_bars(16, 1.8, 6, 4)
    evs_c: list[dict[str, object]] = []
    for i in range(16):
        t0 = i * 1.8
        for sub in range(6):
            lbls = ['hihat_closed']
            if sub == 0:
                lbls.append('kick')
            if sub == 3:
                lbls.append('snare')
            evs_c.append({'onset_seconds': t0 + sub * 0.3, 'labels': lbls})
    _, rg_c, meta_c = refine_meter_from_events(bars_c, evs_c, grid=grid_c)
    assert meta_c['changed'] is True
    assert (rg_c.numerator, rg_c.denominator) == (6, 8)

    # 3) 3/4 <-> 6/8 switch based on snare backbeat (half-bar -> 6/8)
    bars_34, grid_34 = _mk_bars(16, 1.8, 3, 4)
    _, rg_34, meta_34 = refine_meter_from_events(bars_34, evs_c, grid=grid_34)
    assert meta_34['changed'] is True
    assert (rg_34.numerator, rg_34.denominator) == (6, 8)

    # 4) Mixed-meter 4/4 song with triplet fills must stay 4/4 (stable_frac guard)
    bars_mm: list[dict[str, float]] = []
    evs_mm: list[dict[str, object]] = []
    t_cur = 0.0
    for i in range(16):
        dur = 1.8 if i < 9 else (1.45 if i % 2 == 0 else 2.25)  # stable_frac = 9/16 = 0.5625 < 0.70
        bars_mm.append(
            {'start_seconds': t_cur, 'end_seconds': t_cur + dur, 'numerator': 4, 'denominator': 4}
        )
        for sub in range(6):
            lbls = ['hihat_closed'] + (['snare'] if sub == 3 else ['kick'] if sub == 0 else [])
            evs_mm.append({'onset_seconds': t_cur + dur * sub / 6.0, 'labels': lbls})
        t_cur += dur
    _, _, meta_mm = refine_meter_from_events(bars_mm, evs_mm)
    assert meta_mm['changed'] is False
    assert meta_mm['stable_frac'] < 0.70
    assert meta_mm['meter_after'] == '4/4'

    # 5) 4/4 song where most bars are straight 4/4 but a few dense triplet bars dominate pooled q6
    bars_tr: list[dict[str, float]] = []
    evs_tr: list[dict[str, object]] = []
    for i in range(16):
        t0 = i * 2.0
        bars_tr.append(
            {'start_seconds': t0, 'end_seconds': t0 + 2.0, 'numerator': 4, 'denominator': 4}
        )
        if i < 6:
            for sub in range(12):
                evs_tr.append({'onset_seconds': t0 + 2.0 * sub / 12.0, 'labels': ['snare']})
        else:
            for sub in range(4):
                lbls = ['kick'] if sub in (0, 2) else ['snare']
                evs_tr.append({'onset_seconds': t0 + 2.0 * sub / 4.0, 'labels': lbls})
    _, _, meta_tr = refine_meter_from_events(bars_tr, evs_tr)
    assert meta_tr['changed'] is False
    assert meta_tr['meter_after'] == '4/4'

    # 5) Straight 4/4 groove with beats 2 & 4 snare backbeat stays 4/4
    bars_44, grid_44 = _mk_bars(16, 2.0, 4, 4)
    evs_44: list[dict[str, object]] = []
    for i in range(16):
        t0 = i * 2.0
        for sub in range(8):
            lbls = ['hihat_closed']
            if sub in (0, 4):
                lbls.append('kick')
            if sub in (2, 6):
                lbls.append('snare')
            evs_44.append({'onset_seconds': t0 + sub * 0.25, 'labels': lbls})
    _, rg_44, meta_44 = refine_meter_from_events(bars_44, evs_44, grid=grid_44)
    assert meta_44['changed'] is False
    assert (rg_44.numerator, rg_44.denominator) == (4, 4)
