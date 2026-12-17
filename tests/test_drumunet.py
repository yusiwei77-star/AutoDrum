"""Architecture, checkpoint round-trip, loss, device acceleration, and CLI tests for DrumUNet."""
from __future__ import annotations

import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autodrum.cli import main as cli_main
from drumunet import (
    CANONICAL_DRUM_LABELS,
    DEFAULT_GROOVE_HMM_CONFIG,
    DRUMUNET_CHECKPOINT_NAME,
    DrumUNet,
    DrumUNetConfig,
    DrumUNetResourceError,
    DrumUNetTranscriber,
    GrooveHMMConfig,
    MaskedFreqMixStyle,
    StereoLogMelConfig,
    apply_groove_hmm_to_probs,
    configure_device,
    decode_s59_candidate_indices,
    encode_song_chunked,
    extract_stereo_logmel,
    format_events,
    joint_probabilistic_loss,
    load_drumunet_checkpoint,
    require_drumunet_checkpoint,
    transcribe_mel,
)


def _make_s59_candidates() -> np.ndarray:
    rows = []
    for i in range(9):
        row = np.zeros(9, dtype=np.uint8)
        row[i] = 1
        rows.append(row)
    for i, j in list(itertools.combinations(range(8), 2)) + [(0, 8)]:
        row = np.zeros(9, dtype=np.uint8)
        row[i] = 1
        row[j] = 1
        rows.append(row)
    for comb in itertools.combinations(range(8), 3):
        if len(rows) == 59:
            break
        row = np.zeros(9, dtype=np.uint8)
        row[list(comb)] = 1
        rows.append(row)
    return np.stack(rows)


def _tiny_cfg(**overrides: object) -> DrumUNetConfig:
    defaults: dict[str, object] = {
        'd_model': 64,
        'band_proj_channels': 16,
        'ffn_dim': 128,
        'n_heads': 4,
        'encoder_layers': 1,
        'decoder_layers': 1,
        'tf_layers': 1,
        'tf_dilations': (1,),
        'tf_channels': 32,
        'tf_heads': 4,
        'onset_band_dim': 16,
        'song_event_layers': 1,
        'song_event_heads': 4,
        'head_mlp_hidden': 32,
    }
    defaults.update(overrides)
    return DrumUNetConfig(**defaults)  # type: ignore[arg-type]


def _save_dummy_drumunet_ckpt(
    path: Path,
    cfg: DrumUNetConfig | None = None,
    seed: int = 11,
    *,
    threshold: float = 0.30,
    include_groove_hmm: bool = False,
) -> np.ndarray:
    torch.manual_seed(seed)
    resolved_cfg = cfg or _tiny_cfg()
    cands = _make_s59_candidates()
    model = DrumUNet(resolved_cfg, cands).eval()
    with torch.no_grad():
        model.encoder.skip_fusion.gate.fill_(0.4)
        model.s59_head.pair_head[1].weight.normal_(0.0, 0.05)
        model.s59_head.pair_bias.normal_(0.0, 0.05)
        model.set_onset_prior_bias(0.35)
    mean = np.full((3, resolved_cfg.n_mels), -28.0, dtype=np.float32)
    mean[2].fill(0.0)
    scale = np.full((3, resolved_cfg.n_mels), 4.0, dtype=np.float32)
    doc: dict[str, object] = {
        'model_arch': 'DrumUNet',
        'model_config': resolved_cfg.to_inference_dict(),
        'model_state_dict': model.state_dict(),
        'candidates': cands,
        'label_vocabulary': list(CANONICAL_DRUM_LABELS),
        'mel_config': StereoLogMelConfig().to_dict(),
        'global_mean': mean,
        'global_scale': scale,
        'default_threshold': float(threshold),
        'best_threshold': float(threshold),
        'min_peak_distance_frames': 4,
        'decoding': 'mbr_f1',
        'mbr_threshold': 0.44,
    }
    if include_groove_hmm:
        doc['groove_hmm_config'] = DEFAULT_GROOVE_HMM_CONFIG.to_dict()
    torch.save(doc, path)
    return cands


def test_drumunet_parameter_count_and_chunked_parity() -> None:
    torch.manual_seed(0)
    cands = _make_s59_candidates()
    cfg = DrumUNetConfig()
    model = DrumUNet(cfg, cands).eval()
    sd = model.state_dict()
    assert len(sd) == 436
    assert sum(p.numel() for p in model.parameters()) == 11396034
    assert sum(v.numel() for v in sd.values()) == 11398297

    with torch.no_grad():
        model.encoder.skip_fusion.gate.fill_(0.5)

    rng = np.random.default_rng(123)
    feat = rng.normal(size=(3, 128, 543)).astype(np.float32)
    with torch.inference_mode():
        d1, _, d2, _, dtf, db1 = model.encode(torch.from_numpy(feat[None]), torch.tensor([543]))
        c_h1, c_h2, c_tf, c_b1 = encode_song_chunked(
            model, feat, torch.device('cpu'), chunk=160, halo=cfg.chunk_halo_frames
        )
    assert float((d1 - c_h1).abs().max().item()) < 2e-5
    assert float((d2 - c_h2).abs().max().item()) < 2e-5
    assert float((dtf - c_tf).abs().max().item()) < 2e-5
    assert float((db1 - c_b1).abs().max().item()) < 2e-5


def test_checkpoint_save_load_roundtrip_zero_diff(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    ckpt_path = tmp_path / 'drumunet.pt'
    cands = _save_dummy_drumunet_ckpt(ckpt_path, cfg, seed=42)

    ref_model = DrumUNet(cfg, cands).eval()
    raw_doc = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    assert raw_doc['model_arch'] == 'DrumUNet'
    ref_model.load_state_dict(raw_doc['model_state_dict'], strict=True)

    loaded_model, loaded_doc = load_drumunet_checkpoint(ckpt_path, torch.device('cpu'))
    assert loaded_doc['model_arch'] == 'DrumUNet'

    feat = np.random.default_rng(3).normal(size=(3, 128, 421)).astype(np.float32)
    with torch.inference_mode():
        rh1, rfl, rh2, rcl, rtf, rb1 = ref_model.encode(
            torch.from_numpy(feat[None]), torch.tensor([421])
        )
        lh1, lfl, lh2, lcl, ltf, lb1 = loaded_model.encode(
            torch.from_numpy(feat[None]), torch.tensor([421])
        )
        assert torch.equal(rfl, lfl) and torch.equal(rcl, lcl)
        assert float((rh1 - lh1).abs().max().item()) == 0.0
        assert float((rh2 - lh2).abs().max().item()) == 0.0
        assert float((rtf - ltf).abs().max().item()) == 0.0
        assert float((rb1 - lb1).abs().max().item()) == 0.0

        bars = [
            {'start_seconds': 0.2, 'end_seconds': 1.2},
            {'start_seconds': 1.2, 'end_seconds': 2.2},
        ]
        r_ts, r_en = ref_model.infer_song_bars(
            rh1, rh2, rtf, rb1, bars, torch.device('cpu'), threshold=0.25
        )
        l_ts, l_en = loaded_model.infer_song_bars(
            lh1, lh2, ltf, lb1, bars, torch.device('cpu'), threshold=0.25
        )
        assert r_ts == l_ts
        for re, le in zip(r_en, l_en, strict=True):
            assert np.array_equal(re, le)


def test_joint_probabilistic_loss_mixed_and_empty_bars() -> None:
    torch.manual_seed(5)
    cands = _make_s59_candidates()
    cfg = _tiny_cfg()
    model = DrumUNet(cfg, cands)

    bsz, t_frames, c_len, m_len, max_ev = 2, 160, 40, 20, 3
    features = torch.randn(bsz, 3, 128, t_frames)
    frame_lengths = torch.tensor([160, 150])
    ctx_offsets = torch.tensor([40, 40])
    ctx_lengths = torch.tensor([c_len, 35])
    owner_mask = torch.ones(bsz, c_len, dtype=torch.bool)
    owner_mask[1, 35:] = False
    fine_rel_sec = torch.linspace(-0.05, 0.2, c_len).unsqueeze(0).expand(bsz, -1)
    mem_tok_offsets = torch.tensor([20, 20])
    mem_tok_lengths = torch.tensor([m_len, 18])
    mem_rel_sec = torch.linspace(-0.05, 0.2, m_len).unsqueeze(0).expand(bsz, -1)
    bar_duration = torch.tensor([1.0, 1.0])
    query_coarse_pos = torch.tensor([[25.0, 30.0, 32.0], [0.0, 0.0, 0.0]])
    query_rel_sec = torch.tensor([[0.2, 0.4, 0.6], [0.0, 0.0, 0.0]])
    event_mask = torch.tensor([[True, True, True], [False, False, False]])
    onset_targets = torch.zeros(bsz, c_len, 1)
    onset_targets[0, 10, 0] = 1.0
    group_targets = torch.zeros(bsz, c_len, 3)
    group_targets[0, 10, 0] = 1.0

    truth = torch.zeros(bsz, max_ev, 9)
    truth[0, 0] = torch.from_numpy(cands[0].astype(np.float32))
    truth[0, 1] = torch.from_numpy(cands[10].astype(np.float32))
    truth[0, 2, :4] = 1.0

    on_l, u_l, p_l = model(
        features,
        frame_lengths,
        ctx_offsets,
        ctx_lengths,
        fine_rel_sec,
        mem_tok_offsets,
        mem_tok_lengths,
        mem_rel_sec,
        bar_duration,
        query_coarse_pos,
        query_rel_sec,
        event_mask,
    )
    assert on_l.shape == (bsz, c_len, 4)
    assert u_l.shape == (bsz, max_ev, 9)
    assert p_l.shape == (bsz, max_ev, 29)
    tot, on_term, cls_term = joint_probabilistic_loss(
        model,
        on_l,
        onset_targets,
        owner_mask,
        u_l,
        p_l,
        truth,
        event_mask,
        onset_loss_weight=2.5,
        group_onset_targets=group_targets,
        group_onset_loss_weight=0.5,
        label_smoothing=0.05,
        marginal_bce_weight=0.25,
    )
    tot.backward()
    assert torch.isfinite(tot) and torch.isfinite(on_term) and torch.isfinite(cls_term)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_encode_unpadded_and_channels_last_bit_exact_zero_diff() -> None:
    torch.manual_seed(17)
    cands = _make_s59_candidates()
    model = DrumUNet(_tiny_cfg(), cands).eval()
    with torch.no_grad():
        model.encoder.skip_fusion.gate.fill_(0.5)

    for length in (543, 337):
        x = torch.randn(1, 3, 128, length, dtype=torch.float32)
        lens = torch.tensor([length], dtype=torch.long)
        with torch.inference_mode():
            ref_h1, _, ref_h2, _, ref_tf, ref_b1 = model.encode(x, lens)
            unp_h1, unp_h2, unp_tf, unp_b1 = model.encode_unpadded(x)
            assert float((ref_h1 - unp_h1).abs().max().item()) == 0.0
            assert float((ref_h2 - unp_h2).abs().max().item()) == 0.0
            assert float((ref_tf - unp_tf).abs().max().item()) == 0.0
            assert float((ref_b1 - unp_b1).abs().max().item()) == 0.0

            model.enable_channels_last(True)
            cl_h1, cl_h2, cl_tf, cl_b1 = model.encode_unpadded(x)
            assert float((ref_h1 - cl_h1).abs().max().item()) < 5e-5
            assert float((ref_h2 - cl_h2).abs().max().item()) < 5e-5
            assert float((ref_tf - cl_tf).abs().max().item()) < 5e-5
            assert float((ref_b1 - cl_b1).abs().max().item()) < 5e-5
            model.enable_channels_last(False)


def test_infer_song_bars_batched_and_serial_parity() -> None:
    torch.manual_seed(23)
    cands = _make_s59_candidates()
    cfg = _tiny_cfg()
    model = DrumUNet(cfg, cands).eval()
    with torch.no_grad():
        model.encoder.skip_fusion.gate.fill_(0.35)
        model.s59_head.pair_head[1].weight.normal_(0.0, 0.05)
        model.s59_head.pair_bias.normal_(0.0, 0.05)

    feat = np.random.default_rng(29).normal(size=(3, 128, 720)).astype(np.float32)
    bars = [
        {'start_seconds': 0.15, 'end_seconds': 0.92},
        {'start_seconds': 0.92, 'end_seconds': 1.88},
        {'start_seconds': 1.88, 'end_seconds': 2.65},
        {'start_seconds': 2.65, 'end_seconds': 3.55},
        {'start_seconds': 3.55, 'end_seconds': 4.10},
    ]
    thr = 0.25
    with torch.inference_mode():
        h1, h2, p2_tf, b1 = encode_song_chunked(
            model, feat, torch.device('cpu'), chunk=360, halo=cfg.chunk_halo_frames
        )
        ser_ts, ser_e = model.infer_song_bars(
            h1, h2, p2_tf, b1, bars, torch.device('cpu'),
            threshold=thr, min_dist_frames=4, batch_mode='serial',
        )
        bat_ts, bat_e = model.infer_song_bars(
            h1, h2, p2_tf, b1, bars, torch.device('cpu'),
            threshold=thr, min_dist_frames=4, batch_mode='batched',
        )
    assert [len(x) for x in bat_ts] == [len(x) for x in ser_ts]
    assert any(len(x) > 0 for x in ser_ts)
    for bts, sts in zip(bat_ts, ser_ts, strict=True):
        assert all(abs(b - s) < 1e-6 for b, s in zip(bts, sts, strict=True))
    for be, se in zip(bat_e, ser_e, strict=True):
        assert be.shape == se.shape
        if be.size:
            assert float(np.max(np.abs(be - se))) < 1e-4
            assert np.array_equal(np.argmax(be, axis=1), np.argmax(se, axis=1))


def test_drumunet_transcriber_reuse_precision_and_mps(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    ckpt = tmp_path / 'drumunet_small.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, include_groove_hmm=True)

    with pytest.raises(ValueError):
        configure_device('cpu', precision='bad_mode')

    mel = np.random.default_rng(77).normal(-28.0, 4.0, size=(3, 128, 650)).astype(np.float32)
    mel[2] = np.random.default_rng(78).normal(0.0, 2.0, size=(128, 650)).astype(np.float32)
    bars = [
        {'start_seconds': 0.1, 'end_seconds': 1.2},
        {'start_seconds': 1.2, 'end_seconds': 2.25},
        {'start_seconds': 2.25, 'end_seconds': 3.4},
    ]

    ref = transcribe_mel(mel, ckpt, bars, device='cpu', precision='fp32')
    runner = DrumUNetTranscriber(ckpt, device='cpu', precision='auto')
    assert runner.default_decoding == 'mbr_f1'
    assert runner.mbr_threshold == pytest.approx(0.44)
    runner.warmup()
    res_a = runner.transcribe_mel(mel, bars)
    res_b = runner.transcribe_mel(mel, bars)
    assert res_a == ref and res_b == ref
    assert res_a['decoding'] == 'mbr_f1'
    assert res_a['mbr_threshold'] == pytest.approx(0.44)
    assert 'groove_hmm' in res_a

    if torch.backends.mps.is_available():
        mps_runner = DrumUNetTranscriber(ckpt, device='mps', precision='auto')
        mps_runner.warmup()
        res_mps = mps_runner.transcribe_mel(mel, bars)
        assert len(res_mps['events']) == len(ref['events'])
        for ev_cpu, ev_mps in zip(ref['events'], res_mps['events'], strict=True):
            assert ev_cpu['bar_index'] == ev_mps['bar_index']
            assert ev_cpu['labels'] == ev_mps['labels']
            assert abs(ev_cpu['onset_seconds'] - ev_mps['onset_seconds']) < 1e-4


def test_infer_cli_drumunet_end_to_end(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    ckpt = tmp_path / 'drumunet_cli.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg)
    mel_path = tmp_path / 'mel.npy'
    mel_arr = np.random.default_rng(31).normal(-28.0, 4.0, size=(3, 128, 480)).astype(np.float32)
    np.save(mel_path, mel_arr)
    bars_path = tmp_path / 'bars.json'
    bars_path.write_text(
        json.dumps(
            [{'start_seconds': 0.1, 'end_seconds': 1.2}, {'start_seconds': 1.2, 'end_seconds': 2.4}]
        ),
        encoding='utf-8',
    )
    out_dir = tmp_path / 'cli_out'

    cli_main(
        [
            '--mel',
            str(mel_path),
            '--bars',
            str(bars_path),
            '--weights',
            str(ckpt),
            '--threshold',
            '0.3',
            '--min-gap-ms',
            '23',
            '--device',
            'cpu',
            '--precision',
            'auto',
            '--no-score',
            '-o',
            str(out_dir),
        ]
    )
    doc = json.loads((out_dir / 'mel.json').read_text(encoding='utf-8'))
    assert doc['mode'] == 'drumunet'
    assert doc['model'] == 'DrumUNet'
    assert doc['min_peak_distance_frames'] == 4
    assert doc['label_vocabulary'] == list(CANONICAL_DRUM_LABELS)
    assert isinstance(doc['events'], list)
    assert 'score' not in doc and not (out_dir / 'mel.musicxml').exists()

    import soundfile as sf

    wav_path = tmp_path / 'sample.wav'
    wav_audio = np.random.default_rng(37).normal(0.0, 0.1, size=(44100 * 3, 2)).astype(np.float32)
    sf.write(wav_path, wav_audio, 44100, subtype='FLOAT')
    cli_main(
        [
            str(wav_path),
            '--drums-only',
            '--bars',
            str(bars_path),
            '--weights',
            str(ckpt),
            '--device',
            'cpu',
            '--precision',
            'fp32',
            '-o',
            str(out_dir),
        ]
    )
    doc_audio = json.loads((out_dir / 'sample.json').read_text(encoding='utf-8'))
    assert (out_dir / 'sample.musicxml').is_file() and (out_dir / 'sample.mid').is_file()
    assert doc_audio['mode'] == 'drumunet'
    assert doc_audio['bars'] == json.loads(bars_path.read_text(encoding='utf-8'))
    assert isinstance(doc_audio['events'], list)


def test_tensor_chunked_encoding_and_position_half_cast() -> None:
    torch.manual_seed(41)
    cands = _make_s59_candidates()
    cfg = _tiny_cfg()
    model = DrumUNet(cfg, cands).eval()
    feat = np.random.default_rng(43).normal(size=(3, 128, 355)).astype(np.float32)
    feat_t = torch.from_numpy(feat)[None]
    with torch.inference_mode():
        np_h1, np_h2, np_tf, np_b1 = encode_song_chunked(
            model, feat, torch.device('cpu'), chunk=200, halo=cfg.chunk_halo_frames
        )
        t_h1, t_h2, t_tf, t_b1 = encode_song_chunked(
            model, feat_t, torch.device('cpu'), chunk=200, halo=cfg.chunk_halo_frames
        )
        one_h1, one_h2, one_tf, one_b1 = encode_song_chunked(
            model, feat_t, torch.device('cpu'), chunk=512, halo=cfg.chunk_halo_frames
        )
        assert float((np_h1 - t_h1).abs().max().item()) == 0.0
        assert float((np_h2 - t_h2).abs().max().item()) == 0.0
        assert float((np_tf - t_tf).abs().max().item()) == 0.0
        assert float((np_b1 - t_b1).abs().max().item()) == 0.0
        assert float((np_h1 - one_h1).abs().max().item()) < 2e-5
        assert float((np_h2 - one_h2).abs().max().item()) < 2e-5
        assert float((np_tf - one_tf).abs().max().item()) < 2e-5
        assert float((np_b1 - one_b1).abs().max().item()) < 2e-5

        pos_half = model.position.half()
        out_half = pos_half(
            torch.tensor([[0.1, 0.5]], dtype=torch.float16),
            torch.tensor([1.0], dtype=torch.float32),
        )
        assert out_half.dtype == torch.float16 and out_half.shape == (1, 2, cfg.d_model)


def test_drumunet_default_checkpoint_download_and_zero_ckpt_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import drumunet.resources as res_mod

    monkeypatch.delenv('AUTODRUM_MODEL_CACHE', raising=False)
    monkeypatch.delenv('DRUMUNET_CHECKPOINT', raising=False)
    monkeypatch.delenv('LOCALAPPDATA', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)

    monkeypatch.setattr(res_mod.sys, 'platform', 'win32')
    assert res_mod.default_model_cache() == Path.home() / '.cache' / 'autodrum' / 'models'
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'WinLocal'))
    assert res_mod.default_model_cache() == tmp_path / 'WinLocal' / 'AutoDrum' / 'models'

    monkeypatch.setattr(res_mod.sys, 'platform', 'darwin')
    assert res_mod.default_model_cache() == (
        Path.home() / 'Library' / 'Caches' / 'AutoDrum' / 'models'
    )

    monkeypatch.setattr(res_mod.sys, 'platform', 'linux')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'Xdg'))
    assert res_mod.default_model_cache() == tmp_path / 'Xdg' / 'autodrum' / 'models'

    assert DRUMUNET_CHECKPOINT_NAME == 'drumunet_20261216.pt'

    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(DrumUNetResourceError):
        require_drumunet_checkpoint(model_cache=cache_dir, allow_download=False)

    src_ckpt = tmp_path / 'source_drumunet.pt'
    _save_dummy_drumunet_ckpt(src_ckpt, _tiny_cfg(), seed=61)
    ckpt_bytes = src_ckpt.read_bytes()
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
    monkeypatch.setattr(res_mod, 'DRUMUNET_CHECKPOINT_SHA256', ckpt_sha)

    monkeypatch.setattr(
        res_mod.urllib.request,
        'urlopen',
        lambda _url, timeout=180.0: io.BytesIO(b'corrupted-drumunet'),
    )
    with pytest.raises(DrumUNetResourceError, match='SHA-256'):
        require_drumunet_checkpoint(model_cache=cache_dir, allow_download=True)
    assert not (cache_dir / DRUMUNET_CHECKPOINT_NAME).exists()
    assert not list(cache_dir.glob('*.part'))

    dl_calls = 0

    def fake_urlopen_ok(_url: str, timeout: float = 180.0):
        nonlocal dl_calls
        _ = timeout
        dl_calls += 1
        return io.BytesIO(ckpt_bytes)

    monkeypatch.setattr(res_mod.urllib.request, 'urlopen', fake_urlopen_ok)
    resolved = require_drumunet_checkpoint(model_cache=cache_dir, allow_download=True)
    assert resolved == (cache_dir / DRUMUNET_CHECKPOINT_NAME).resolve()
    assert dl_calls == 1
    assert require_drumunet_checkpoint(model_cache=cache_dir, allow_download=False) == resolved
    assert dl_calls == 1

    transcriber = DrumUNetTranscriber(device='cpu', model_cache=cache_dir, allow_download=False)
    assert transcriber.checkpoint_path == resolved

    mel_path = tmp_path / 'raw_mel.npy'
    raw_mel = np.random.default_rng(71).normal(-28.0, 4.0, size=(3, 128, 400)).astype(np.float32)
    np.save(mel_path, raw_mel)
    bars_path = tmp_path / 'auto_ckpt_bars.json'
    bars_path.write_text(json.dumps([{'start_seconds': 0.0, 'end_seconds': 2.0}]), encoding='utf-8')
    out_dir = tmp_path / 'auto_ckpt_out'
    assert (
        cli_main(
            [
                '--mel',
                str(mel_path),
                '--bars',
                str(bars_path),
                '--model-cache',
                str(cache_dir),
                '--device',
                'cpu',
                '--precision',
                'fp32',
                '--offline',
                '--no-score',
                '-o',
                str(out_dir),
            ]
        )
        == 0
    )
    assert json.loads((out_dir / 'raw_mel.json').read_text(encoding='utf-8'))['model'] == 'DrumUNet'


def test_cli_rejects_removed_flags_and_bad_input_combinations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mel_path = tmp_path / 'm.npy'
    np.save(mel_path, np.zeros((3, 128, 10), dtype=np.float32))
    cases = [
        (['--mix', 'song.mp3'], 'autodrum song.mp3'),
        (['song.mp3', '--out', 'x.json'], '<output-dir>/<name>.json'),
        (['song.mp3', '--out=x.json'], '<output-dir>/<name>.json'),
        (['--audio', 'drums.wav'], '--drums-only'),
        (['--mel-npy', str(mel_path)], '--mel together with --bars'),
        (['song.mp3', '--score-dir', 'out'], '-o/--output-dir'),
        (['song.mp3', '--musescore'], '--pdf'),
        ([], 'give one song'),
        (['--mel', str(mel_path)], '--mel needs --bars'),
        (
            ['--mel', str(mel_path), '--bars', str(mel_path), '--drums-only'],
            'only applies to audio',
        ),
        ([str(tmp_path / 'missing.mp3')], 'input file not found'),
    ]
    for argv, expected in cases:
        with pytest.raises(SystemExit) as exc:
            cli_main(argv)
        assert exc.value.code == 2, argv
        assert expected in capsys.readouterr().err, argv


def test_regularization_config_and_checkpoint_compat(tmp_path: Path) -> None:
    cfg = DrumUNetConfig(
        decoder_dropout=0.25,
        memory_dropout=0.10,
        mixstyle_prob=0.5,
        mixstyle_alpha=0.3,
        song_event_dropout=0.20,
    )
    assert cfg.effective_decoder_dropout == pytest.approx(0.25)
    assert DrumUNetConfig(**cfg.to_dict()) == cfg

    inf_doc = cfg.to_inference_dict()
    for hidden_key in (
        'decoder_dropout',
        'memory_dropout',
        'mixstyle_prob',
        'mixstyle_alpha',
        'song_event_dropout',
    ):
        assert hidden_key not in inf_doc
    assert DrumUNetConfig(**inf_doc).effective_decoder_dropout == pytest.approx(0.15)

    for bad_kwargs in (
        {'dropout': 1.0},
        {'decoder_dropout': -0.1},
        {'memory_dropout': 1.0},
        {'mixstyle_prob': 1.2},
        {'mixstyle_alpha': 0.0},
        {'tf_layers': 0},
        {'tf_dilations': (1, 2)},
        {'song_event_layers': 0},
        {'band_offsets': ()},
    ):
        with pytest.raises(ValueError):
            DrumUNetConfig(**bad_kwargs)  # type: ignore[arg-type]

    cands = _make_s59_candidates()
    model = DrumUNet(cfg, cands)
    assert sum(p.numel() for p in model.parameters()) == 11396034
    assert model.onset_encoder[0].dropout1.p == pytest.approx(0.15)
    assert model.band_res_decoder.layers[0].drop1.p == pytest.approx(0.25)
    assert model.s59_head.unary[0].p == pytest.approx(0.25)

    ckpt_path = tmp_path / 'clean_roundtrip.pt'
    torch.save(
        {
            'model_arch': 'DrumUNet',
            'label_vocabulary': list(CANONICAL_DRUM_LABELS),
            'candidates': cands,
            'model_config': inf_doc,
            'mel_config': StereoLogMelConfig().to_dict(),
            'global_mean': np.zeros((3, 128), dtype=np.float32),
            'global_scale': np.ones((3, 128), dtype=np.float32),
            'model_state_dict': model.state_dict(),
        },
        ckpt_path,
    )
    loaded, _ = load_drumunet_checkpoint(ckpt_path, torch.device('cpu'))
    assert sum(p.numel() for p in loaded.parameters()) == 11396034


def test_masked_freq_mixstyle_and_extreme_memory_dropout() -> None:
    torch.manual_seed(17)
    x = torch.randn(4, 8, 16, 30, dtype=torch.float32) + 2.0
    mask = torch.ones(4, 1, 1, 30, dtype=torch.float32)
    mask[:, :, :, 22:] = 0.0
    x_masked = x * mask

    ms_off = MaskedFreqMixStyle(prob=0.0, alpha=0.3).train()
    assert torch.equal(ms_off(x_masked, mask), x_masked)

    ms_on = MaskedFreqMixStyle(prob=1.0, alpha=0.3).train()
    mixed = ms_on(x_masked, mask)
    assert mixed.shape == x_masked.shape
    assert torch.all(mixed[:, :, :, 22:] == 0.0)
    assert float((mixed[:, :, :, :22] - x_masked[:, :, :, :22]).abs().max().item()) > 1e-3

    ms_on.eval()
    assert torch.equal(ms_on(x_masked, mask), x_masked)

    ms_on.train()
    mixed_fp16 = ms_on(x_masked.half(), mask)
    assert mixed_fp16.dtype == torch.float16
    assert torch.isfinite(mixed_fp16).all()

    cands = _make_s59_candidates()
    cfg = _tiny_cfg(
        d_model=32,
        band_proj_channels=8,
        ffn_dim=64,
        n_heads=4,
        tf_channels=16,
        song_event_heads=4,
        decoder_dropout=0.25,
        memory_dropout=0.99,
        mixstyle_prob=1.0,
        mixstyle_alpha=0.3,
    )
    model = DrumUNet(cfg, cands).train()
    features = torch.randn(3, 3, 128, 120)
    frame_lengths = torch.tensor([120, 108, 96])
    ctx_offsets = torch.tensor([20, 20, 20])
    ctx_lengths = torch.tensor([40, 36, 30])
    owner_mask = torch.ones(3, 40, dtype=torch.bool)
    owner_mask[1, 36:] = False
    owner_mask[2, 30:] = False
    fine_rel_sec = torch.linspace(-0.05, 0.2, 40).unsqueeze(0).expand(3, -1)
    mem_tok_offsets = torch.tensor([10, 10, 10])
    mem_tok_lengths = torch.tensor([20, 18, 15])
    mem_rel_sec = torch.linspace(-0.05, 0.2, 20).unsqueeze(0).expand(3, -1)
    bar_duration = torch.tensor([1.0, 1.0, 1.0])
    query_coarse_pos = torch.tensor([[12.0, 16.0], [11.0, 15.0], [10.0, 13.0]])
    query_rel_sec = torch.tensor([[0.15, 0.35], [0.15, 0.35], [0.15, 0.35]])
    event_mask = torch.tensor([[True, True], [True, True], [True, False]])
    onset_targets = torch.zeros(3, 40, 1)
    truth = torch.zeros(3, 2, 9)
    truth[:, :, 0] = 1.0

    for _ in range(5):
        on_l, u_l, p_l = model(
            features,
            frame_lengths,
            ctx_offsets,
            ctx_lengths,
            fine_rel_sec,
            mem_tok_offsets,
            mem_tok_lengths,
            mem_rel_sec,
            bar_duration,
            query_coarse_pos,
            query_rel_sec,
            event_mask,
        )
        assert torch.isfinite(on_l).all() and torch.isfinite(u_l).all()
        assert torch.isfinite(p_l).all()
        tot, _, _ = joint_probabilistic_loss(
            model, on_l, onset_targets, owner_mask, u_l, p_l, truth, event_mask
        )
        assert torch.isfinite(tot)
        model.zero_grad(set_to_none=True)
        tot.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


def test_stereo_logmel_invariance_and_mbr_f1_decoding() -> None:
    sr = 44100
    dur = 4.0
    n = int(sr * dur)
    rng = np.random.default_rng(2026)
    t = np.arange(n, dtype=np.float32) / float(sr)

    kick_snare = 0.08 * np.sin(2.0 * np.pi * 110.0 * t)
    for k in range(8):
        pos = int((k * 0.5 + 0.05) * sr)
        env = np.exp(-np.arange(4000, dtype=np.float32) / 700.0)
        kick_snare[pos : pos + 4000] += 0.35 * env * np.sin(2.0 * np.pi * 80.0 * t[:4000])

    cym_carrier = np.sin(2.0 * np.pi * 8000.0 * t) + 0.5 * rng.normal(0.0, 0.2, size=n).astype(
        np.float32
    )
    cym_env = np.zeros(n, dtype=np.float32)
    for k in range(16):
        pos = int((k * 0.25 + 0.02) * sr)
        cym_env[pos : pos + 3000] += np.exp(-np.arange(3000, dtype=np.float32) / 600.0)
    cym = 0.12 * cym_env * cym_carrier

    pan_gain = np.float32(10.0 ** (3.0 / 20.0))
    left = kick_snare.copy()
    right = kick_snare.copy()
    mid = n // 2
    left[:mid] += cym[:mid] * pan_gain
    right[:mid] += cym[:mid]
    left[mid:] += cym[mid:]
    right[mid:] += cym[mid:] * pan_gain
    stereo = np.ascontiguousarray(np.stack([left, right], axis=0), dtype=np.float32)

    mono_mel = extract_stereo_logmel(left, sample_rate=sr, device='cpu')
    assert mono_mel.shape[0] == 3 and mono_mel.shape[1] == 128 and mono_mel.dtype == np.float32
    assert np.all(mono_mel[2] == 0.0)

    f_ref = extract_stereo_logmel(stereo, sample_rate=sr, device='cpu')
    assert f_ref.shape == mono_mel.shape
    active_cols = f_ref[1].mean(axis=0) > float(np.percentile(f_ref[1].mean(axis=0), 70.0))

    # 1. Gain invariance
    for scale in (0.1, 0.25):
        f_scaled = extract_stereo_logmel(stereo * np.float32(scale), sample_rate=sr, device='cpu')
        for ch in range(3):
            diff = float(np.max(np.abs(f_scaled[ch, :, active_cols] - f_ref[ch, :, active_cols])))
            assert diff < 0.05

    # 2. +8 dB L/R channel imbalance preserves HH vs Ride separation and centers ILD DC
    imb = stereo.copy()
    imb[0] *= np.float32(10.0 ** (8.0 / 20.0))
    f_imb = extract_stereo_logmel(imb, sample_rate=sr, device='cpu')
    assert abs(float(np.mean(f_imb[2, :, active_cols]))) < 1.0
    half_f = f_ref.shape[2] // 2
    cym_bins = slice(90, 112)
    sep_clean = float(f_ref[2, cym_bins, :half_f].mean() - f_ref[2, cym_bins, half_f:].mean())
    sep_imb = float(f_imb[2, cym_bins, :half_f].mean() - f_imb[2, cym_bins, half_f:].mean())
    assert sep_clean > 1.5 and abs(sep_imb - sep_clean) < 0.25

    # 3. Dead channel collapses ILD to zero; anti-phase L=-R preserves mono signal
    f_dead = extract_stereo_logmel(np.stack([left, np.zeros_like(left)], axis=0), sr, device='cpu')
    assert np.all(f_dead[2] == 0.0)
    f_anti = extract_stereo_logmel(np.stack([left, -left], axis=0), sr, device='cpu')
    assert float(f_anti[1].max()) > -10.0

    # 4. Split-probability multi-hit: argmax picks (0,1) while MBR-F1@0.42 recovers (0,1,3).
    cands = _make_s59_candidates()
    c_01 = int(np.where((cands[:, 0] == 1) & (cands[:, 1] == 1) & (cands.sum(1) == 2))[0][0])
    c_03 = int(np.where((cands[:, 0] == 1) & (cands[:, 3] == 1) & (cands.sum(1) == 2))[0][0])
    c_13 = int(np.where((cands[:, 1] == 1) & (cands[:, 3] == 1) & (cands.sum(1) == 2))[0][0])
    c_013 = int(np.where((cands[:, 0] == 1) & (cands[:, 1] == 1) & (cands[:, 3] == 1))[0][0])
    probs = np.full((1, len(cands)), 1e-9, dtype=np.float64)
    probs[0, c_01] = 0.34
    probs[0, c_013] = 0.28
    probs[0, c_03] = 0.24
    probs[0, c_13] = 0.14
    energies = np.log(probs)
    assert int(decode_s59_candidate_indices(energies, cands, decoding='argmax')[0]) == c_01
    assert (
        int(decode_s59_candidate_indices(energies, cands, decoding='mbr_f1', mbr_threshold=0.42)[0])
        == c_013
    )


def test_groove_hmm_mass_conservation_and_sporadic_hihat_cleanup(tmp_path: Path) -> None:
    cands = _make_s59_candidates()
    cands_f = cands.astype(np.float64)
    labels = list(CANONICAL_DRUM_LABELS)

    def cid_for(*names: str) -> int:
        vec = np.zeros(len(labels), dtype=np.uint8)
        for name in names:
            vec[labels.index(name)] = 1
        matches = np.where((cands == vec[None, :]).all(axis=1))[0]
        assert len(matches) == 1
        return int(matches[0])

    def probs_from_dist(spec: dict[int, float]) -> np.ndarray:
        p = np.full(len(cands), 1e-6, dtype=np.float64)
        rem = max(0.0, 1.0 - sum(spec.values()))
        p *= rem / max(1e-12, float(p.sum()))
        for cid, val in spec.items():
            p[cid] = val
        p /= p.sum()
        return p

    # 1. Exact mass conservation on non-{H, R} marginals + P(H) + P(R), including unsorted events
    rng = np.random.default_rng(77)
    raw_p = rng.dirichlet(np.ones(len(cands)), size=12)
    bidx = np.array([2, 0, 1, 0, 2, 1, 0, 1, 2, 1, 0, 2], dtype=np.int64)
    times = np.array([2.5, 0.2, 1.2, 0.5, 2.2, 1.5, 0.8, 1.0, 2.0, 1.8, 0.1, 2.8], dtype=np.float64)
    hmm_p = apply_groove_hmm_to_probs(raw_p, bidx, times, cands, labels, DEFAULT_GROOVE_HMM_CONFIG)
    assert float(np.max(np.abs(hmm_p.sum(axis=1) - 1.0))) < 1e-12
    idx_h = labels.index('hihat_closed')
    idx_r = labels.index('ride_or_bell')
    other_cols = [k for k in range(len(labels)) if k not in (idx_h, idx_r)]
    marg_raw = raw_p @ cands_f
    marg_hmm = hmm_p @ cands_f
    assert float(np.max(np.abs(marg_raw[:, other_cols] - marg_hmm[:, other_cols]))) < 1e-12
    hr_raw = marg_raw[:, idx_h] + marg_raw[:, idx_r]
    hr_hmm = marg_hmm[:, idx_h] + marg_hmm[:, idx_r]
    assert float(np.max(np.abs(hr_raw - hr_hmm))) < 1e-12

    # 2. 2-bar Ride groove: clean Ride hits rescue masked S+H beats without leaking HHO on edge hit
    cid_kc = cid_for('kick', 'crash')
    cid_r = cid_for('ride_or_bell')
    cid_kr = cid_for('kick', 'ride_or_bell')
    cid_sh = cid_for('snare', 'hihat_closed')
    cid_sr = cid_for('snare', 'ride_or_bell')
    cid_kh = cid_for('kick', 'hihat_closed')
    cid_ko = cid_for('kick', 'hihat_open')

    bar_probs_2 = [
        np.stack(
            [
                probs_from_dist({cid_kc: 0.95}),
                probs_from_dist({cid_r: 0.90, cid_kr: 0.05}),
                probs_from_dist({cid_sh: 0.53, cid_sr: 0.41}),
                probs_from_dist({cid_kr: 0.85, cid_r: 0.08}),
                probs_from_dist({cid_r: 0.90}),
                probs_from_dist({cid_kh: 0.34, cid_ko: 0.33, cid_kr: 0.05}),
                probs_from_dist({cid_sh: 0.53, cid_sr: 0.41}),
                probs_from_dist({cid_r: 0.90}),
            ]
        ),
        np.stack(
            [
                probs_from_dist({cid_kc: 0.92}),
                probs_from_dist({cid_r: 0.90}),
                probs_from_dist({cid_sr: 0.88}),
                probs_from_dist({cid_kr: 0.90}),
                probs_from_dist({cid_r: 0.90}),
                probs_from_dist({cid_kr: 0.90}),
                probs_from_dist({cid_sr: 0.88}),
                probs_from_dist({cid_r: 0.90}),
            ]
        ),
    ]
    bars_2 = [
        {'start_seconds': 0.0, 'end_seconds': 2.0},
        {'start_seconds': 2.0, 'end_seconds': 4.0},
    ]
    onsets_2 = [
        [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75],
        [2.0, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75],
    ]
    energies_2 = [np.log(np.clip(bp, 1e-12, None)) for bp in bar_probs_2]
    ev_base = format_events(
        bars_2, onsets_2, energies_2, cands, labels, decoding='mbr_f1', mbr_threshold=0.44
    )
    ev_hmm = format_events(
        bars_2,
        onsets_2,
        energies_2,
        cands,
        labels,
        decoding='mbr_f1',
        mbr_threshold=0.44,
        groove_hmm=DEFAULT_GROOVE_HMM_CONFIG,
    )
    assert set(ev_base[2]['labels']) == {'snare', 'hihat_closed'}
    assert set(ev_base[6]['labels']) == {'snare', 'hihat_closed'}
    assert set(ev_hmm[0]['labels']) == {'kick', 'crash'}
    assert set(ev_hmm[2]['labels']) == {'snare', 'ride_or_bell'}
    assert set(ev_hmm[6]['labels']) == {'snare', 'ride_or_bell'}
    assert 'hihat_open' not in ev_hmm[5]['labels'] and 'hihat_closed' not in ev_hmm[5]['labels']

    # 3. 4-bar Verse (H) -> Chorus (R) transition preserves Verse H and switches cleanly at bar 3
    cid_h = cid_for('hihat_closed')
    h_bar = np.stack([probs_from_dist({cid_h: 0.92}) for _ in range(8)])
    r_bar = np.stack([probs_from_dist({cid_r: 0.92}) for _ in range(8)])
    bars_4 = [{'start_seconds': float(b * 2), 'end_seconds': float((b + 1) * 2)} for b in range(4)]
    onsets_4 = [[b * 2.0 + k * 0.25 for k in range(8)] for b in range(4)]
    energies_4 = [np.log(np.clip(b_p, 1e-12, None)) for b_p in (h_bar, h_bar, r_bar, r_bar)]
    ev_switch = format_events(
        bars_4,
        onsets_4,
        energies_4,
        cands,
        labels,
        decoding='mbr_f1',
        mbr_threshold=0.44,
        groove_hmm=DEFAULT_GROOVE_HMM_CONFIG,
    )
    for b in range(2):
        assert all(ev['labels'] == ['hihat_closed'] for ev in ev_switch[b * 8 : (b + 1) * 8])
    for b in range(2, 4):
        assert all(ev['labels'] == ['ride_or_bell'] for ev in ev_switch[b * 8 : (b + 1) * 8])

    # 4. DrumUNetTranscriber checkpoint round-trip for groove_hmm_config
    ckpt_no_hmm = tmp_path / 'no_hmm.pt'
    ckpt_with_hmm = tmp_path / 'with_hmm.pt'
    _save_dummy_drumunet_ckpt(ckpt_no_hmm, _tiny_cfg(), include_groove_hmm=False)
    _save_dummy_drumunet_ckpt(ckpt_with_hmm, _tiny_cfg(), include_groove_hmm=True)
    tr_no = DrumUNetTranscriber(ckpt_no_hmm, device='cpu', precision='fp32')
    tr_yes = DrumUNetTranscriber(ckpt_with_hmm, device='cpu', precision='fp32')
    assert tr_no.groove_hmm_config is None
    assert tr_yes.groove_hmm_config == DEFAULT_GROOVE_HMM_CONFIG

    mel = np.random.default_rng(11).normal(0.0, 1.0, size=(3, 128, 350)).astype(np.float32)
    res_no = tr_no.transcribe_mel(mel, bars=bars_2)
    res_yes = tr_yes.transcribe_mel(mel, bars=bars_2)
    res_yes_off = tr_yes.transcribe_mel(mel, bars=bars_2, groove_hmm=False)
    assert 'groove_hmm' not in res_no
    assert res_yes['groove_hmm'] == GrooveHMMConfig().to_dict()
    assert 'groove_hmm' not in res_yes_off


def test_coarse_event_bucketing_vectorized_ild_and_warmup_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drumunet.features import (
        _DEFAULT_MEL_CFG,
        _MIN_MEDIAN_FRAMES,
        _compute_logmel_from_wave,
        _compute_relative_ild,
        _get_mel_buffers,
    )

    torch.manual_seed(41)
    cands = _make_s59_candidates()
    cfg = _tiny_cfg()
    model = DrumUNet(cfg, cands).eval()
    feat = torch.randn((1, 3, 128, 720), dtype=torch.float32)
    bars = [
        {'start_seconds': 0.1 + 0.7 * i, 'end_seconds': 0.1 + 0.7 * (i + 1)}
        for i in range(6)
    ]
    with torch.inference_mode():
        h1, h2, p2_tf, b1 = encode_song_chunked(
            model, feat, torch.device('cpu'), chunk=720, halo=cfg.chunk_halo_frames
        )
        spans = model._compute_bar_spans(h1, h2, bars)
        bar_indices = list(range(len(bars)))
        # Mix counts inside the same 4-wide coarse buckets: {0}, {1,2,3}, {5,7}
        onsets_per_bar = [
            [],
            [0.25],
            [0.90, 1.25],
            [1.60, 1.80, 2.05],
            [2.25, 2.38, 2.52, 2.66, 2.80],
            [2.95, 3.04, 3.13, 3.22, 3.31, 3.40, 3.49],
        ]
        h2_cls, p2_cal = model.prepare_song_kit_state(h2, spans, p2_tf, use_kit_memory=True)
        ser_e = model._decode_event_jobs(
            h2_cls,
            p2_cal,
            spans,
            onsets_per_bar,
            torch.device('cpu'),
            resolved_mode='serial',
            bar_indices=bar_indices,
        )
        bat_e = model._decode_event_jobs(
            h2_cls,
            p2_cal,
            spans,
            onsets_per_bar,
            torch.device('cpu'),
            resolved_mode='batched',
            bar_indices=bar_indices,
        )
    for se, be in zip(ser_e, bat_e, strict=True):
        assert se.shape == be.shape
        if se.size:
            assert float(np.max(np.abs(se - be))) < 1e-4
            assert np.array_equal(np.argmax(se, axis=1), np.argmax(be, axis=1))

    # Vectorized ILD vs loop median parity
    mel_lr = torch.randn((2, 128, 256), dtype=torch.float32) * 15.0 - 40.0
    mel_long = 0.5 * (mel_lr[0] + mel_lr[1])
    ref_ild = _compute_relative_ild(mel_lr, mel_long, _DEFAULT_MEL_CFG)
    if torch.backends.mps.is_available():
        mps_ild = _compute_relative_ild(
            mel_lr.to('mps'), mel_long.to('mps'), _DEFAULT_MEL_CFG
        ).cpu()
        assert float((mps_ild - ref_ild).abs().max().item()) < 1e-5
    # Directly verify vectorized sort-based median formula matches loop exactly
    clip_db = _DEFAULT_MEL_CFG.ild_clip_db
    raw_ild = (mel_lr[0] - mel_lr[1]).clamp(-clip_db, clip_db)
    med_mask = mel_long > -78.0
    counts = med_mask.sum(dim=1)
    masked_vals = torch.where(med_mask, raw_ild, torch.full_like(raw_ild, float('inf')))
    sorted_v, _ = torch.sort(masked_vals, dim=1)
    mid_idx = ((counts - 1) // 2).clamp_min(0).unsqueeze(1)
    med_vec = torch.where(
        counts >= _MIN_MEDIAN_FRAMES,
        sorted_v.gather(1, mid_idx).squeeze(1),
        torch.zeros((128,)),
    )
    for f in range(128):
        if int(counts[f]) >= _MIN_MEDIAN_FRAMES:
            expected = float(torch.median(raw_ild[f, med_mask[f]]))
        else:
            expected = 0.0
        assert abs(float(med_vec[f]) - expected) < 1e-6

    # Batched stereo STFT matches individual long-window STFTs on the same device
    rng = np.random.default_rng(19)
    stereo_w = rng.normal(0.0, 0.1, size=(2, 22050)).astype(np.float32)
    fb, _ws, wl = _get_mel_buffers(torch.device('cpu'), _DEFAULT_MEL_CFG)
    wav3 = torch.stack(
        [
            torch.from_numpy(0.5 * (stereo_w[0] + stereo_w[1])),
            torch.from_numpy(stereo_w[0]),
            torch.from_numpy(stereo_w[1]),
        ],
        dim=0,
    )
    scale = float(_DEFAULT_MEL_CFG.spec_2048_scale)
    batched_mels = _compute_logmel_from_wave(wav3, fb, wl, _DEFAULT_MEL_CFG, 2048, scale)
    for ch in range(3):
        single = _compute_logmel_from_wave(wav3[ch], fb, wl, _DEFAULT_MEL_CFG, 2048, scale)
        assert float((batched_mels[ch] - single).abs().max().item()) < 1e-5
    feat_cpu = extract_stereo_logmel(stereo_w, 22050, device='cpu')
    assert feat_cpu.shape[0] == 3 and feat_cpu.shape[1] == 128 and np.isfinite(feat_cpu).all()
    if torch.backends.mps.is_available():
        fb_m, _wsm, wl_m = _get_mel_buffers(torch.device('mps'), _DEFAULT_MEL_CFG)
        wav3_m = wav3.to('mps')
        batched_mps = _compute_logmel_from_wave(wav3_m, fb_m, wl_m, _DEFAULT_MEL_CFG, 2048, scale)
        for ch in range(3):
            single_m = _compute_logmel_from_wave(
                wav3_m[ch], fb_m, wl_m, _DEFAULT_MEL_CFG, 2048, scale
            )
            assert float((batched_mps[ch] - single_m).abs().max().item()) < 1e-5
        feat_mps = extract_stereo_logmel(stereo_w, 22050, device='mps')
        assert float(np.mean(np.abs(feat_cpu - feat_mps))) < 1e-4
        assert float(np.max(np.abs(feat_cpu - feat_mps))) < 0.1

    # Warmup executes decoder with threshold=0.0 across two unequal bars
    ckpt = tmp_path / 'warm.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg)
    tr = DrumUNetTranscriber(ckpt, device='cpu', precision='fp32')
    called: list[float] = []
    orig_infer = tr.model.infer_song_bars

    def spy_infer(*args, **kwargs):
        called.append(float(kwargs['threshold']))
        return orig_infer(*args, **kwargs)

    monkeypatch.setattr(tr.model, 'infer_song_bars', spy_infer)
    tr.warmup()
    assert called == [0.0]
