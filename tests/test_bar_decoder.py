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
