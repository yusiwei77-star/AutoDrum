"""Unit, resource, runtime, frontend integration, and CLI tests for `audioprep`."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from audioprep import (
    BEAT_THIS_CHECKPOINT_NAME,
    BS_ROFORMER_SW_CKPT_NAME,
    BS_ROFORMER_SW_CONFIG_NAME,
    AudioFrontend,
    ModelResourceError,
    PreparedTrack,
    RawBeatEvidence,
    decode_audio_stereo_44k,
    resolve_device_runtime,
    sanitize_waveform_stereo,
    stereo_to_mono,
)
from autodrum.cli import main as cli_main
from bardecoder import decode_bar_grid
from drumunet import (
    extract_stereo_logmel,
    extract_stereo_logmel_from_file,
)
from tests.test_drumunet import _save_dummy_drumunet_ckpt, _tiny_cfg


def test_audioprep_is_standalone_with_zero_heavy_imports() -> None:
    src_root = str(Path(__file__).resolve().parent.parent / 'src')
    proc = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import sys, audioprep\n'
                "for mod in ('torch', 'beat_this', 'yaml', 'imageio_ffmpeg', 'soundfile', "
                "'drumunet', 'bardecoder', 'rhythmquant', 'scorecraft'):\n"
                '    assert mod not in sys.modules, f"{mod} unexpectedly imported"\n'
            ),
        ],
        env={**os.environ, 'PYTHONPATH': src_root},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_decode_audio_stereo_44k_soundfile_and_ffmpeg_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audioprep.decode as decode_mod

    with pytest.raises(FileNotFoundError):
        decode_audio_stereo_44k(tmp_path / 'missing.wav')

    rng = np.random.default_rng(11)
    mono = rng.normal(0.0, 0.1, size=(22050,)).astype(np.float32)
    wav_mono = tmp_path / 'mono.wav'
    sf.write(wav_mono, mono, 44100, subtype='FLOAT')
    got_mono = decode_audio_stereo_44k(wav_mono)
    assert got_mono.shape == (2, 22050) and got_mono.dtype == np.float32
    assert np.allclose(got_mono[0], mono, atol=1e-6)
    assert np.allclose(got_mono[1], mono, atol=1e-6)

    quad = rng.normal(0.0, 0.1, size=(12000, 4)).astype(np.float32)
    wav_quad = tmp_path / 'quad.wav'
    sf.write(wav_quad, quad, 44100, subtype='FLOAT')
    got_quad = decode_audio_stereo_44k(wav_quad)
    assert got_quad.shape == (2, 12000)
    assert np.allclose(got_quad[0], np.mean(quad, axis=1), atol=1e-6)
    assert stereo_to_mono(got_quad).shape == (12000,)

    # Mock ffmpeg fallback for non-wav container + stdin=DEVNULL + truncation check
    fake_mp3 = tmp_path / 'song.mp3'
    fake_mp3.write_bytes(b'ID3dummy')
    pcm_samples = np.arange(88200 * 2, dtype=np.float32) * 1e-6
    stdins: list[object] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        stdins.append(kwargs.get('stdin'))
        assert '-ar' in cmd and cmd[cmd.index('-ar') + 1] == '44100'
        return subprocess.CompletedProcess(cmd, 0, stdout=pcm_samples.astype('<f4').tobytes())

    monkeypatch.setattr(decode_mod, 'find_ffmpeg', lambda: '/usr/bin/ffmpeg')
    monkeypatch.setattr(decode_mod.subprocess, 'run', fake_run)
    monkeypatch.setattr(decode_mod, '_duration_seconds', lambda _p: 2.0)
    got_mp3 = decode_audio_stereo_44k(fake_mp3)
    assert got_mp3.shape == (2, 88200)
    assert stdins == [subprocess.DEVNULL]

    monkeypatch.setattr(decode_mod, '_duration_seconds', lambda _p: 10.0)
    with pytest.raises(RuntimeError, match='truncated'):
        decode_audio_stereo_44k(fake_mp3)


def test_decode_audio_stereo_44k_vbr_mp3_truncation_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audioprep.decode as decode_mod

    monkeypatch.setattr(decode_mod, 'find_ffmpeg', lambda: '/usr/bin/ffmpeg')
    sample_rate = 44100
    stderr_payload: bytes = b''

    def make_fake_run(decoded_seconds: float):
        n_frames = int(round(decoded_seconds * sample_rate))
        raw_bytes = np.zeros(n_frames * 2, dtype='<f4').tobytes()

        def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(cmd, 0, stdout=raw_bytes, stderr=stderr_payload)

        return _fake_run

    # Use a compact 100s clip vs header estimate 100.5s? Test exact production ratio via helper
    assert not decode_mod._is_truncated_decode(Path('song.mp3'), 346.7, 348.4, stderr_text='')
    assert decode_mod._is_truncated_decode(
        Path('song.mp3'), 346.7, 348.4, stderr_text='Header missing'
    )
    assert decode_mod._is_truncated_decode(Path('song.mp3'), 330.0, 348.4, stderr_text='')
    assert decode_mod._is_truncated_decode(Path('song.wav'), 346.7, 348.4, stderr_text='')
    assert decode_mod._is_truncated_decode(Path('song.mp3'), 2.0, 10.0, stderr_text='')

    # End-to-end through decode_audio_stereo_44k (small buffers for speed)
    fake_mp3 = tmp_path / 'vbr.mp3'
    fake_mp3.write_bytes(b'ID3dummy')
    fake_wav = tmp_path / 'exact.wav'
    fake_wav.write_bytes(b'RIFFdummy')

    # 100s nominal vs 98.5s decoded (1.5% drift <= 2%) passes with clean stderr
    monkeypatch.setattr(decode_mod, '_duration_seconds', lambda _p: 100.0)
    stderr_payload = b''
    monkeypatch.setattr(decode_mod.subprocess, 'run', make_fake_run(98.5))
    got = decode_audio_stereo_44k(fake_mp3)
    assert abs(got.shape[1] / float(sample_rate) - 98.5) < 0.01

    # Same 1.5s gap fails if ffmpeg emitted stderr warnings
    stderr_payload = b'Invalid data found when processing input\n'
    with pytest.raises(RuntimeError, match='decoded audio truncated'):
        decode_audio_stereo_44k(fake_mp3)

    # Same 1.5s gap fails on exact-frame container (.wav)
    stderr_payload = b''
    with pytest.raises(RuntimeError, match='decoded audio truncated'):
        decode_audio_stereo_44k(fake_wav)

    # >2% missing fails even with clean stderr on .mp3
    monkeypatch.setattr(decode_mod.subprocess, 'run', make_fake_run(94.0))
    with pytest.raises(RuntimeError, match='decoded audio truncated'):
        decode_audio_stereo_44k(fake_mp3)


def test_decode_audio_stereo_44k_wraps_ffmpeg_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audioprep.decode as decode_mod

    bad_m4a = tmp_path / 'corrupt_track.m4a'
    bad_m4a.write_bytes(b'not-a-valid-m4a')
    monkeypatch.setattr(decode_mod, 'find_ffmpeg', lambda: '/secret/bin/ffmpeg')

    def raise_with_stderr(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.CalledProcessError(
            1, cmd, stderr=b'moov atom not found\nInvalid data found when processing input\n'
        )

    monkeypatch.setattr(decode_mod.subprocess, 'run', raise_with_stderr)
    with pytest.raises(RuntimeError) as exc_info:
        decode_audio_stereo_44k(bad_m4a)
    msg = str(exc_info.value)
    assert 'audio decode failed for corrupt_track.m4a' in msg
    assert 'moov atom not found' in msg
    assert '/secret/bin/ffmpeg' not in msg and str(tmp_path) not in msg

    def raise_no_stderr(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.CalledProcessError(23, cmd, stderr=b'')

    monkeypatch.setattr(decode_mod.subprocess, 'run', raise_no_stderr)
    err_pat = r'audio decode failed for corrupt_track\.m4a \(exit code 23\)'
    with pytest.raises(RuntimeError, match=err_pat):
        decode_audio_stereo_44k(bad_m4a)

    def raise_timeout(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(decode_mod.subprocess, 'run', raise_timeout)
    with pytest.raises(RuntimeError, match=r'audio decode timed out for corrupt_track\.m4a'):
        decode_audio_stereo_44k(bad_m4a)


def test_sanitize_waveform_stereo_repairs_edge_cases_and_preserves_clean_audio() -> None:
    rng = np.random.default_rng(7)
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    clean_l = (0.20 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * rng.normal(size=t.size)).astype(
        np.float32
    )
    clean_r = (0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * rng.normal(size=t.size)).astype(
        np.float32
    )
    clean_stereo = np.ascontiguousarray(np.stack([clean_l, clean_r], axis=0))

    # 1. Healthy stereo passes through bit-exact with empty diagnostics
    out_clean, info_clean = sanitize_waveform_stereo(clean_stereo, sr)
    assert info_clean == {}
    assert np.array_equal(out_clean, clean_stereo)

    # 2. Non-finite + DC offset cleanup
    dirty = clean_stereo.copy()
    dirty[0, 100:110] = np.nan
    dirty[1, 200] = np.inf
    dirty[0] += 0.15
    dirty[1] -= 0.08
    out_dirty, info_dirty = sanitize_waveform_stereo(dirty, sr)
    assert np.isfinite(out_dirty).all()
    assert info_dirty.get('repaired_nonfinite') is True
    assert info_dirty.get('removed_dc') is True
    assert abs(float(out_dirty[0].mean())) < 1e-4
    assert abs(float(out_dirty[1].mean())) < 1e-4

    # 3. Anti-phase L ~= -R repair preserves mono sum instead of cancelling
    antiphase = np.ascontiguousarray(np.stack([clean_l, -clean_l], axis=0))
    assert float(np.sqrt(np.mean(stereo_to_mono(antiphase) ** 2))) < 1e-6
    out_ap, info_ap = sanitize_waveform_stereo(antiphase, sr)
    assert info_ap.get('repaired_antiphase') is True
    assert info_ap.get('orig_lr_corr', 0.0) < -0.9
    mono_rms = float(np.sqrt(np.mean(stereo_to_mono(out_ap) ** 2)))
    assert abs(mono_rms - float(np.sqrt(np.mean(clean_l**2)))) < 1e-4

    # 4. Dead right channel duplicates the live left channel
    dead_r = np.ascontiguousarray(np.stack([clean_l, np.zeros_like(clean_l)], axis=0))
    out_dead, info_dead = sanitize_waveform_stereo(dead_r, sr)
    assert info_dead.get('repaired_dead_channel') == 'right'
    assert np.array_equal(out_dead[0], out_dead[1])
    assert float(np.sqrt(np.mean(out_dead[1] ** 2))) > 0.1

    # 5. Extreme quiet continuous audio gets safely gained without clipping
    quiet = clean_stereo * np.float32(0.06)  # ~-38 dBFS RMS, ~-27 dBFS peak
    out_q, info_q = sanitize_waveform_stereo(quiet, sr)
    assert info_q.get('applied_gain_db', 0.0) > 10.0
    out_rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(stereo_to_mono(out_q) ** 2))))
    assert -23.0 <= out_rms_db <= -17.0
    assert float(np.max(np.abs(out_q))) <= 0.95

    # 6. Sparse high-peak impulse train is left untouched
    sparse = np.zeros((2, sr * 2), dtype=np.float32)
    sparse[:, :: (sr // 2)] = 0.4
    out_sp, info_sp = sanitize_waveform_stereo(sparse, sr)
    assert info_sp == {}
    assert np.array_equal(out_sp, sparse)


def test_model_cache_and_verified_download_and_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audioprep.resources as res_mod

    monkeypatch.delenv('AUTODRUM_MODEL_CACHE', raising=False)
    monkeypatch.delenv('LOCALAPPDATA', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    monkeypatch.delenv('TORCH_HOME', raising=False)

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

    cache_dir = tmp_path / 'cache'
    monkeypatch.setenv('AUTODRUM_MODEL_CACHE', str(cache_dir))
    assert res_mod.resolve_model_cache() == cache_dir.resolve()

    # Beat This! offline missing -> raises when allow_download=False (isolating $HOME too)
    monkeypatch.setenv('HOME', str(tmp_path / 'empty_home'))
    with pytest.raises(ModelResourceError):
        res_mod.require_beat_this_checkpoint(cache_dir, allow_download=False)

    # Beat This! allow_download=True streams, verifies SHA-256 atomically, and caches
    good_bytes = b'beat-this-verified-weights'
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    monkeypatch.setattr(res_mod, 'BEAT_THIS_CHECKPOINT_SHA256', good_sha)

    def fake_urlopen_bad(_url: str, timeout: float = 120.0):
        _ = timeout
        return io.BytesIO(b'corrupted-payload')

    monkeypatch.setattr(res_mod.urllib.request, 'urlopen', fake_urlopen_bad)
    with pytest.raises(ModelResourceError, match='SHA-256'):
        res_mod.require_beat_this_checkpoint(cache_dir, allow_download=True)
    expected_bt = cache_dir / 'hub' / 'checkpoints' / BEAT_THIS_CHECKPOINT_NAME
    assert not expected_bt.exists()
    assert not list(expected_bt.parent.glob('*.part'))

    dl_calls = 0

    def fake_urlopen_ok(_url: str, timeout: float = 120.0):
        nonlocal dl_calls
        _ = timeout
        dl_calls += 1
        return io.BytesIO(good_bytes)

    monkeypatch.setattr(res_mod.urllib.request, 'urlopen', fake_urlopen_ok)
    got_bt = res_mod.require_beat_this_checkpoint(cache_dir, allow_download=True)
    assert got_bt == expected_bt.resolve() and got_bt.read_bytes() == good_bytes and dl_calls == 1
    # Cached hit requires zero network calls even with allow_download=False
    assert res_mod.require_beat_this_checkpoint(cache_dir, allow_download=False) == got_bt
    assert dl_calls == 1

    # BS-RoFormer-SW offline miss -> allow_download=True verified fetch + SHA-256 check
    cfg_bytes = b'audio:\n  chunk_size: 588800\n  sample_rate: 44100\n'
    wt_bytes = b'bs-roformer-sw-weights-bytes'
    monkeypatch.setattr(
        res_mod, 'BS_ROFORMER_SW_CONFIG_SHA256', hashlib.sha256(cfg_bytes).hexdigest()
    )
    monkeypatch.setattr(res_mod, 'BS_ROFORMER_SW_CKPT_SHA256', hashlib.sha256(wt_bytes).hexdigest())
    with pytest.raises(ModelResourceError):
        res_mod.require_bs_roformer_model(cache_dir, allow_download=False)

    def fake_urlopen_bsr(url: str, timeout: float = 120.0):
        _ = timeout
        if url.endswith(BS_ROFORMER_SW_CONFIG_NAME):
            return io.BytesIO(cfg_bytes)
        if url.endswith(BS_ROFORMER_SW_CKPT_NAME):
            return io.BytesIO(wt_bytes)
        raise AssertionError(f'Unexpected URL: {url}')

    monkeypatch.setattr(res_mod.urllib.request, 'urlopen', fake_urlopen_bsr)
    cfg_p, wt_p = res_mod.require_bs_roformer_model(cache_dir, allow_download=True)
    assert cfg_p.read_bytes() == cfg_bytes and wt_p.read_bytes() == wt_bytes
    assert res_mod.require_bs_roformer_model(cache_dir, allow_download=False) == (cfg_p, wt_p)


def test_device_runtime_policy_standalone(monkeypatch: pytest.MonkeyPatch) -> None:
    rt_cpu = resolve_device_runtime('cpu', precision='auto')
    assert rt_cpu.device.type == 'cpu'
    assert rt_cpu.separator_batch_size == 1
    assert rt_cpu.beat_this_batch_size == 4
    assert rt_cpu.share_mel_on_device is False
    assert rt_cpu.use_cuda_fp16 is False
    assert rt_cpu.use_mps_fp16 is False
    assert rt_cpu.overlap_beat_this_on_cpu is False
    with rt_cpu.autocast():
        pass

    rt_mps = resolve_device_runtime(torch.device('mps'), precision='auto')
    assert rt_mps.device.type == 'mps'
    assert rt_mps.separator_batch_size == 1
    assert rt_mps.beat_this_batch_size == 6
    assert rt_mps.share_mel_on_device is False
    assert rt_mps.use_cuda_fp16 is False
    assert rt_mps.use_mps_fp16 is True
    assert rt_mps.overlap_beat_this_on_cpu is True
    assert resolve_device_runtime(torch.device('mps'), precision='fp32').use_mps_fp16 is False

    cuda_dev = torch.device('cuda')
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', True)
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _dev: (6, 1))
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _dev: SimpleNamespace(total_memory=8 * 1024**3)
    )
    rt_sm61 = resolve_device_runtime(cuda_dev, precision='auto')
    assert rt_sm61.use_cuda_fp16 is False and rt_sm61.separator_batch_size == 1
    assert rt_sm61.beat_this_batch_size == 16 and rt_sm61.overlap_beat_this_on_cpu is False
    assert rt_sm61.share_mel_on_device is True

    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _dev: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _dev: SimpleNamespace(total_memory=6 * 1024**3),
    )
    rt_sm89_6g = resolve_device_runtime(cuda_dev, precision='auto')
    assert rt_sm89_6g.use_cuda_fp16 is True and rt_sm89_6g.separator_batch_size == 1

    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _dev: SimpleNamespace(total_memory=8 * 1024**3),
    )
    rt_sm89_8g = resolve_device_runtime(cuda_dev, precision='auto')
    assert rt_sm89_8g.use_cuda_fp16 is True
    assert rt_sm89_8g.use_mps_fp16 is False
    assert rt_sm89_8g.separator_batch_size == 2

    monkeypatch.setattr(
        torch.cuda,
        'get_device_properties',
        lambda _dev: SimpleNamespace(total_memory=24 * 1024**3),
    )
    rt_sm89_24g = resolve_device_runtime(cuda_dev, precision='auto')
    assert rt_sm89_24g.separator_batch_size == 4

    rt_fp32 = resolve_device_runtime(cuda_dev, precision='fp32')
    assert rt_fp32.use_cuda_fp16 is False
    assert rt_fp32.separator_batch_size == 2
    assert torch.backends.cuda.matmul.allow_tf32 is False


def test_audio_frontend_duck_types_into_bardecoder(tmp_path: Path) -> None:
    sr = 44100
    dur = 8.0
    stereo = np.zeros((2, int(sr * dur)), dtype=np.float32)
    stereo[:, :: int(sr * 0.5)] = 0.4
    wav_path = tmp_path / 'mix.wav'
    sf.write(wav_path, stereo.T, sr, subtype='FLOAT')

    class _StubSeparator:
        def warmup(self) -> None:
            pass

        def separate_drums(self, mix: np.ndarray, **_kw: object) -> np.ndarray:
            return mix * 0.5

    class _StubBeatThis:
        def warmup(self) -> None:
            pass

        def analyze_mono(self, mono: np.ndarray, sample_rate: int = 44100) -> RawBeatEvidence:
            total = len(mono) / float(sample_rate)
            fps = 50.0
            dbs = np.arange(0.0, total - 0.1, 2.0, dtype=np.float64)
            beats = np.arange(0.0, total - 0.1, 0.5, dtype=np.float64)
            logits = np.full(int((total + 1.0) * fps), -4.0, dtype=np.float32)
            for d in dbs:
                logits[int(round(d * fps))] = 4.0
            return RawBeatEvidence(
                raw_beats=beats,
                raw_downbeats=dbs,
                beat_logits=logits,
                downbeat_logits=logits,
                frame_rate_hz=fps,
            )

    frontend = AudioFrontend(device='cpu', precision='fp32')
    frontend._separator = _StubSeparator()  # type: ignore[assignment]
    frontend._beat_this = _StubBeatThis()  # type: ignore[assignment]
    frontend.warmup()

    prep = frontend.prepare_file(wav_path)
    assert isinstance(prep, PreparedTrack)
    assert prep.drums_stereo is not None and prep.drums_stereo.shape == stereo.shape
    assert prep.beat_evidence is not None
    assert prep.decode_ms >= 0.0 and prep.separation_ms >= 0.0 and prep.beat_this_ms >= 0.0

    feats = extract_stereo_logmel(prep.drums_stereo, prep.sample_rate)
    grid, bars, meta = decode_bar_grid(
        prep.beat_evidence, prep.duration_seconds, drum_logmel=feats[0], align_flux=True
    )
    assert grid.numerator == 4 and grid.denominator == 4
    assert len(bars) == 4
    assert meta['align_flux'] is True


@pytest.mark.parametrize(
    ('bar_step', 'beat_step', 'meter', 'drums_only'),
    [(2.0, 0.5, (4, 4), False), (1.8, 0.3, (6, 8), False), (2.0, 0.5, (4, 4), True)],
)
def test_cli_song_and_drum_track_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bar_step: float,
    beat_step: float,
    meter: tuple[int, int],
    drums_only: bool,
) -> None:
    import audioprep
    import drumunet.model as model_mod

    cfg = _tiny_cfg()
    ckpt = tmp_path / 'cli_mix.pt'
    _save_dummy_drumunet_ckpt(ckpt, cfg, seed=17)

    mix_wav = tmp_path / 'full_song.wav'
    rng = np.random.default_rng(23)
    audio = rng.normal(0.0, 0.08, size=(2, 44100 * 6)).astype(np.float32)
    sf.write(mix_wav, audio.T, 44100, subtype='FLOAT')

    frontend_kwargs: list[dict[str, object]] = []

    class _FakeAudioFrontend:
        def __init__(self, **kwargs: object) -> None:
            frontend_kwargs.append(kwargs)
            self.enable_separation = kwargs.get('enable_separation', True)

        def prepare_file(self, audio_path: Path | str, **_kwargs: object) -> PreparedTrack:
            _ = audio_path
            dur = 6.0
            fps = 50.0
            dbs = np.arange(0.0, dur - 0.5, bar_step, dtype=np.float64)
            beats = np.arange(0.0, 5.6, beat_step, dtype=np.float64)
            logits = np.full(int((dur + 1.0) * fps), -4.0, dtype=np.float32)
            for d in dbs:
                logits[int(round(d * fps))] = 4.0
            return PreparedTrack(
                mix_stereo=audio,
                mix_mono=np.mean(audio, axis=0, dtype=np.float32),
                drums_stereo=audio if self.enable_separation else None,
                beat_evidence=RawBeatEvidence(
                    raw_beats=beats,
                    raw_downbeats=dbs,
                    beat_logits=logits,
                    downbeat_logits=logits,
                    frame_rate_hz=fps,
                ),
                sample_rate=44100,
                duration_seconds=dur,
            )

    monkeypatch.setattr(audioprep, 'AudioFrontend', _FakeAudioFrontend)
    decoded_meters: list[set[tuple[int, int]]] = []
    orig_infer = model_mod.DrumUNet.infer_song_bars

    def _spy_infer(self, h1, h2, p2_tf, b1, bars, *args, **kwargs):  # type: ignore[no-untyped-def]
        decoded_meters.append({(int(b['numerator']), int(b['denominator'])) for b in bars})
        return orig_infer(self, h1, h2, p2_tf, b1, bars, *args, **kwargs)

    monkeypatch.setattr(model_mod.DrumUNet, 'infer_song_bars', _spy_infer)
    out_dir = tmp_path / 'out'
    cli_main(
        [
            str(mix_wav),
            *(['--drums-only'] if drums_only else []),
            '--weights',
            str(ckpt),
            '--device',
            'cpu',
            '--precision',
            'fp32',
            '--mxl',
            '--offline',
            '-o',
            str(out_dir),
        ]
    )
    assert [(k['enable_separation'], k['enable_beat_tracking']) for k in frontend_kwargs] == [
        (not drums_only, True)
    ]
    doc = json.loads((out_dir / 'full_song.json').read_text(encoding='utf-8'))
    assert 'grid_resolution' in doc
    assert 'quantized' in doc
    assert doc['score']['validation']['valid'] is True
    for ext in ('musicxml', 'mid', 'mxl'):
        assert (out_dir / f'full_song.{ext}').is_file(), ext
    summary = capsys.readouterr().out
    assert summary.startswith(f"full_song.wav: {len(doc['bars'])} bars, {meter[0]}/{meter[1]} at ")
    assert str(out_dir / 'full_song.json') in summary

    assert doc['grid_resolution']['meter'] == f'{meter[0]}/{meter[1]}'
    assert decoded_meters == [{meter}]
    assert all((b['numerator'], b['denominator']) == meter for b in doc['bars'])
    assert {
        (b['numerator'], b['denominator']) for b in doc['quantized']['score_bars']
    } == {meter}
    xml = Path(doc['score']['musicxml']).read_text(encoding='utf-8')
    assert f'<beats>{meter[0]}</beats>' in xml and f'<beat-type>{meter[1]}</beat-type>' in xml


def test_extract_stereo_logmel_from_file_zero_diff(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    stereo = rng.normal(0.0, 0.2, size=(2, 44100 * 3)).astype(np.float32)
    wav_path = tmp_path / 'sample.wav'
    sf.write(wav_path, stereo.T, 44100, subtype='FLOAT')

    ref_mel = extract_stereo_logmel_from_file(wav_path)
    mem_mel = extract_stereo_logmel(stereo, 44100)
    assert ref_mel.shape == mem_mel.shape
    assert float(np.max(np.abs(ref_mel - mem_mel))) == 0.0


def test_audio_frontend_concurrent_mps_overlap_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import audioprep.runtime as runtime_mod

    if not torch.backends.mps.is_available():
        monkeypatch.setattr(runtime_mod, 'sync_device', lambda _dev: None)

    sr = 44100
    stereo = np.zeros((2, sr * 4), dtype=np.float32)
    wav_path = tmp_path / 'conc.wav'
    sf.write(wav_path, stereo.T, sr, subtype='FLOAT')

    threads_seen: list[int] = []

    class _StubSeparator:
        def separate_drums(self, mix: np.ndarray, **_kw: object) -> np.ndarray:
            threads_seen.append(threading.get_ident())
            return mix * 0.5

    class _StubBeatThis:
        device = torch.device('cpu')

        def analyze_mono(self, mono: np.ndarray, sample_rate: int = 44100) -> RawBeatEvidence:
            threads_seen.append(threading.get_ident())
            total = len(mono) / float(sample_rate)
            fps = 50.0
            dbs = np.array([0.0, 2.0], dtype=np.float64)
            beats = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float64)
            logits = np.full(int((total + 1.0) * fps), -4.0, dtype=np.float32)
            return RawBeatEvidence(
                raw_beats=beats,
                raw_downbeats=dbs,
                beat_logits=logits,
                downbeat_logits=logits,
                frame_rate_hz=fps,
            )

    frontend = AudioFrontend(device='mps', precision='auto')
    frontend._separator = _StubSeparator()  # type: ignore[assignment]
    frontend._beat_this = _StubBeatThis()  # type: ignore[assignment]
    prep = frontend.prepare_file(wav_path)
    assert prep.drums_stereo is not None
    assert prep.beat_evidence is not None
    assert len(threads_seen) == 2 and threads_seen[0] != threads_seen[1]


def test_bs_roformer_resources_yaml_state_dict_and_frontend_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import audioprep.resources as res_mod
    from audioprep.bs_roformer import (
        _build_bs_roformer_drums,
        _extract_drums_state_dict,
        _load_bs_roformer_yaml,
    )

    cache_dir = tmp_path / 'models'
    monkeypatch.delenv('BS_ROFORMER_SW_CONFIG', raising=False)
    monkeypatch.delenv('BS_ROFORMER_SW_CKPT', raising=False)
    with pytest.raises(ModelResourceError, match='not found'):
        res_mod.require_bs_roformer_model(cache_dir, allow_download=False)

    yaml_text = (
        'audio:\n'
        '  chunk_size: 1024\n'
        '  sample_rate: 44100\n'
        'model:\n'
        '  dim: 16\n'
        '  depth: 1\n'
        '  stereo: true\n'
        '  time_transformer_depth: 1\n'
        '  freq_transformer_depth: 1\n'
        '  dim_head: 8\n'
        '  heads: 2\n'
        '  stft_n_fft: 32\n'
        '  stft_hop_length: 8\n'
        '  stft_win_length: 32\n'
        '  freqs_per_bands: !!python/tuple\n'
        '    - 8\n'
        '    - 9\n'
        '  mask_estimator_depth: 1\n'
        '  mlp_expansion_factor: 2\n'
    )
    bsr_dir = cache_dir / 'bs_roformer_sw'
    bsr_dir.mkdir(parents=True)
    cfg_p = bsr_dir / res_mod.BS_ROFORMER_SW_CONFIG_NAME
    ckpt_p = bsr_dir / res_mod.BS_ROFORMER_SW_CKPT_NAME
    cfg_p.write_text(yaml_text, encoding='utf-8')
    ckpt_p.write_bytes(b'dummy-bsr-ckpt')
    monkeypatch.setattr(
        res_mod, 'BS_ROFORMER_SW_CONFIG_SHA256', hashlib.sha256(cfg_p.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        res_mod, 'BS_ROFORMER_SW_CKPT_SHA256', hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    )
    got_cfg, got_ckpt = res_mod.require_bs_roformer_model(cache_dir, allow_download=False)
    assert got_cfg == cfg_p.resolve() and got_ckpt == ckpt_p.resolve()

    loaded_cfg = _load_bs_roformer_yaml(got_cfg)
    assert loaded_cfg['model']['freqs_per_bands'] == (8, 9)

    tiny_model = _build_bs_roformer_drums(**loaded_cfg['model']).eval()
    raw_sd: dict[str, torch.Tensor] = {}
    for k, v in tiny_model.state_dict().items():
        if k.startswith('mask_estimator.'):
            suffix = k[len('mask_estimator.') :]
            raw_sd[f'module.mask_estimators.0.{suffix}'] = v.clone() * 0.0
            raw_sd[f'module.mask_estimators.1.{suffix}'] = v.clone()
            raw_sd[f'module.mask_estimators.2.{suffix}'] = v.clone() * 0.0
        else:
            raw_sd[f'module._orig_mod.{k}'] = v.clone()
    extracted = _extract_drums_state_dict({'state': raw_sd}, drums_index=1)
    assert not any(k.startswith('mask_estimators.') for k in extracted)
    tiny_model.load_state_dict(extracted, strict=True)
    with torch.inference_mode():
        y = tiny_model(torch.zeros((1, 2, 64), dtype=torch.float32))
    assert y.shape == (1, 2, 64) and torch.isfinite(y).all()

    with pytest.raises(ValueError, match='separator_overlap'):
        AudioFrontend(device='cpu', separator_overlap=1.0)

    seen: list[tuple[str, float | None]] = []

    class _StubBSRoFormer:
        def warmup(self) -> None:
            seen.append(('warmup', None))

        def separate_drums(self, mix: np.ndarray, *, overlap: float | None = None) -> np.ndarray:
            seen.append(('sep', overlap))
            return mix * 0.25

    fe = AudioFrontend(
        device='cpu',
        precision='fp32',
        separator_overlap=0.25,
        enable_beat_tracking=False,
    )
    fe._separator = _StubBSRoFormer()  # type: ignore[assignment]
    assert fe.separator is fe._separator
    fe.warmup()
    prep_bsr = fe.prepare_waveform(np.zeros((2, 44100), dtype=np.float32))
    assert seen == [('warmup', None), ('sep', None)]
    assert prep_bsr.drums_stereo is not None and prep_bsr.drums_stereo.shape == (2, 44100)


def test_real_track_audioprep_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import audioprep.decode as decode_mod

    flac_sample = tmp_path / 'direct_44k.flac'
    tone = np.random.default_rng(13).normal(0.0, 0.1, size=(22050, 2)).astype(np.float32)
    sf.write(flac_sample, tone, 44100, subtype='PCM_24')
    monkeypatch.setattr(
        decode_mod,
        'find_ffmpeg',
        lambda: (_ for _ in ()).throw(AssertionError('should decode 44.1k flac without ffmpeg')),
    )
    decoded_flac = decode_audio_stereo_44k(flac_sample)
    assert decoded_flac.shape == (2, 22050) and decoded_flac.dtype == np.float32

    raw_sample = os.environ.get('AUTODRUM_TEST_AUDIO')
    sample = Path(raw_sample) if raw_sample else None
    if sample is None or not sample.is_file():
        return

    from beat_this.inference import Audio2Frames, Postprocessor

    from audioprep import ResidentBeatThisEngine, ResidentBSRoFormerEngine

    try:
        sf.read(sample, frames=1, dtype='float32')
        mp3_readable_by_sf = True
    except Exception:
        mp3_readable_by_sf = False
    if mp3_readable_by_sf:
        stereo_full = decode_audio_stereo_44k(sample)
        monkeypatch.undo()
    else:
        monkeypatch.undo()
        stereo_full = decode_audio_stereo_44k(sample)
    assert stereo_full.shape[0] == 2 and stereo_full.dtype == np.float32

    clip = stereo_full[:, 44100 * 60 : 44100 * 72]
    dev = (
        'cuda'
        if torch.cuda.is_available()
        else ('mps' if torch.backends.mps.is_available() else 'cpu')
    )
    eng = ResidentBSRoFormerEngine(device=dev, overlap=0.5, precision='auto')
    drums = eng.separate_drums(clip)
    assert drums.shape == clip.shape and drums.dtype == np.float32 and np.isfinite(drums).all()

    mono_clip = stereo_to_mono(stereo_full[:, 44100 * 50 : 44100 * 110])
    eng_bt_cpu = ResidentBeatThisEngine(device='cpu', precision='auto')
    ref_tracker = Audio2Frames(str(eng_bt_cpu.checkpoint), device='cpu', float16=False)
    ref_b_log, ref_db_log = ref_tracker(mono_clip, 44100)
    ref_beats, ref_dbs = Postprocessor(type='minimal')(ref_b_log, ref_db_log)

    got_bt_cpu = eng_bt_cpu.analyze_mono(mono_clip, 44100)
    assert np.allclose(got_bt_cpu.raw_beats, ref_beats, atol=1e-4)
    assert np.allclose(got_bt_cpu.raw_downbeats, ref_dbs, atol=1e-4)

    if dev != 'cpu':
        eng_bt_dev = ResidentBeatThisEngine(device=dev, precision='auto')
        got_bt_dev = eng_bt_dev.analyze_mono(mono_clip, 44100)
        assert got_bt_dev.raw_beats.shape == ref_beats.shape
        assert got_bt_dev.raw_downbeats.shape == ref_dbs.shape
        assert np.allclose(got_bt_dev.raw_beats, ref_beats, atol=1e-4)
        assert np.allclose(got_bt_dev.raw_downbeats, ref_dbs, atol=1e-4)


def test_bs_roformer_native_fp16_and_nonfinite_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from audioprep.bs_roformer import ResidentBSRoFormerEngine, _build_bs_roformer_drums

    torch.manual_seed(7)
    model_cfg = {
        'dim': 32,
        'depth': 1,
        'stereo': True,
        'time_transformer_depth': 1,
        'freq_transformer_depth': 1,
        'freqs_per_bands': [2, 2, 4, 8, 17],
        'dim_head': 16,
        'heads': 2,
        'stft_n_fft': 64,
        'stft_hop_length': 16,
        'stft_win_length': 64,
        'mask_estimator_depth': 1,
        'mlp_expansion_factor': 2,
    }
    tiny = _build_bs_roformer_drums(**model_cfg).eval()
    x = torch.randn((1, 2, 512), dtype=torch.float32) * 0.2
    with torch.inference_mode():
        ref = tiny(x)
        tiny.enable_native_fp16(True)
        assert tiny._compute_dtype == torch.float16
        assert tiny.final_norm.gamma.dtype == torch.float16
        for mod in tiny.modules():
            if hasattr(mod, 'freqs') and hasattr(mod, '_cos_sin_cache'):
                assert mod.freqs.dtype == torch.float32
        out_fp16 = tiny(x)
        assert out_fp16.dtype == torch.float32 and torch.isfinite(out_fp16).all()
        assert float((out_fp16 - ref).abs().max().item()) < 5e-3
        tiny.enable_native_fp16(False)
        assert tiny._compute_dtype == torch.float32
        assert tiny.final_norm.gamma.dtype == torch.float32
        out_restored = tiny(x)
        assert out_restored.dtype == torch.float32 and torch.isfinite(out_restored).all()
        assert float((out_restored - out_fp16).abs().max().item()) < 2e-3

    # Verify non-finite guard in ResidentBSRoFormerEngine cleanly falls back to float32
    cfg_path = tmp_path / 'BS-Roformer-SW.yaml'
    ckpt_path = tmp_path / 'BS-Roformer-SW.ckpt'
    cfg_doc = {
        'audio': {'chunk_size': 256, 'sample_rate': 44100},
        'inference': {'chunk_size': 256},
        'training': {'instruments': ['bass', 'drums', 'other', 'vocals']},
        'model': model_cfg,
    }
    cfg_path.write_text(yaml.safe_dump(cfg_doc), encoding='utf-8')
    raw_sd = {}
    for k, v in tiny.state_dict().items():
        if k.startswith('mask_estimator.'):
            raw_sd['mask_estimators.1.' + k[len('mask_estimator.') :]] = v.clone()
            raw_sd['mask_estimators.0.' + k[len('mask_estimator.') :]] = v.clone()
        else:
            raw_sd[k] = v.clone()
    torch.save({'state_dict': raw_sd}, ckpt_path)

    eng = ResidentBSRoFormerEngine(
        device='cpu',
        config_path=cfg_path,
        ckpt_path=ckpt_path,
        precision='fp32',
        allow_download=False,
    )
    eng.model.enable_native_fp16(True)
    eng._native_fp16 = True
    orig_forward = eng.model.forward
    calls = 0

    def flaky_forward(audio: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 1:
            return torch.full_like(audio, float('nan'))
        return orig_forward(audio)

    monkeypatch.setattr(eng.model, 'forward', flaky_forward)
    clip = np.random.default_rng(9).normal(0.0, 0.1, size=(2, 256)).astype(np.float32)
    drums = eng.separate_drums(clip, overlap=0.5)
    assert calls >= 2
    assert drums.shape == (2, 256) and drums.dtype == np.float32 and np.isfinite(drums).all()
    assert eng._native_fp16 is False
    assert eng.model._compute_dtype == torch.float32


def test_bs_roformer_rms_norm_fp16_zero_input_finite() -> None:
    import torch.nn.functional as F

    from audioprep.bs_roformer import _rms_norm_fp32

    w = torch.linspace(0.5, 1.5, 16, dtype=torch.float16)
    z = torch.zeros((2, 4, 16), dtype=torch.float16)
    out_zero = _rms_norm_fp32(z, w)
    assert out_zero.dtype == torch.float16 and torch.isfinite(out_zero).all()
    assert float(out_zero.abs().max().item()) == 0.0

    x = torch.randn((2, 4, 16), dtype=torch.float16)
    out_x = _rms_norm_fp32(x, w)
    assert out_x.dtype == torch.float16 and torch.isfinite(out_x).all()
    if hasattr(F, 'rms_norm'):
        ref = F.rms_norm(x, (16,), w, eps=1e-12)
        assert float((out_x - ref).abs().max().item()) < 5e-3


def test_beat_this_frontend_avoids_torchaudio_and_matches_mel_parity() -> None:
    from beat_this.inference import aggregate_prediction as ref_agg
    from beat_this.inference import split_piece as ref_split
    from beat_this.preprocessing import LogMelSpect as RefLogMelSpect

    from audioprep.beat_this import (
        _aggregate_prediction,
        _BeatThisLogMelSpect,
        _split_piece,
    )

    rng = np.random.default_rng(7)
    t_ax = np.arange(22050 * 4, dtype=np.float32) / 22050.0
    wav_np = (
        0.4 * np.sin(2.0 * np.pi * 220.0 * t_ax)
        + 0.25 * np.sin(2.0 * np.pi * 1760.0 * t_ax)
        + 0.05 * rng.normal(0.0, 1.0, size=t_ax.shape[0]).astype(np.float32)
    )
    wav_t = torch.from_numpy(wav_np)

    ref_spect = RefLogMelSpect(device='cpu')
    got_spect = _BeatThisLogMelSpect(device='cpu')
    with torch.inference_mode():
        ref_mel = ref_spect(wav_t).cpu().numpy()
        got_mel = got_spect(wav_t).cpu().numpy()
    assert got_mel.shape == ref_mel.shape
    assert np.allclose(got_mel, ref_mel, atol=1e-5, rtol=1e-5)

    for total_frames in (400, 3700):
        spect = torch.randn((total_frames, 128), dtype=torch.float32)
        ref_chunks, ref_starts = ref_split(spect, 1500, border_size=6, avoid_short_end=True)
        got_chunks, got_starts = _split_piece(spect, 1500, border_size=6, avoid_short_end=True)
        assert np.array_equal(got_starts, ref_starts)
        assert len(got_chunks) == len(ref_chunks)
        for g_c, r_c in zip(got_chunks, ref_chunks, strict=True):
            assert torch.equal(g_c, r_c)

        preds = [
            {
                'beat': torch.randn((c.shape[0],), dtype=torch.float32),
                'downbeat': torch.randn((c.shape[0],), dtype=torch.float32),
            }
            for c in got_chunks
        ]
        ref_b, ref_db = ref_agg(
            preds, ref_starts, total_frames, 1500, 6, 'keep_first', torch.device('cpu')
        )
        got_b, got_db = _aggregate_prediction(
            preds, got_starts, total_frames, 1500, 6, 'keep_first', torch.device('cpu')
        )
        assert torch.allclose(got_b, ref_b, atol=1e-6)
        assert torch.allclose(got_db, ref_db, atol=1e-6)

    src_root = str(Path(__file__).resolve().parent.parent / 'src')
    sub_code = """
import sys
import importlib.abc
import numpy as np
import torch
from beat_this.model.beat_tracker import BeatThis
from beat_this.model.postprocessor import Postprocessor
from beat_this.utils import replace_state_dict_key
from audioprep.beat_this import ResidentBeatThisEngine, _BeatThisLogMelSpect
from audioprep.resources import ModelResourceError, require_beat_this_checkpoint


class _BlockTorchAudio(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torchaudio' or fullname.startswith('torchaudio.'):
            raise OSError('Could not load this library: _torchaudio.pyd')
        return None


sys.meta_path.insert(0, _BlockTorchAudio())
assert BeatThis is not None and Postprocessor is not None and replace_state_dict_key is not None

mel_fn = _BeatThisLogMelSpect(device='cpu')
mel = mel_fn(torch.randn((22050 * 2,), dtype=torch.float32))
assert mel.ndim == 2 and mel.shape[1] == 128 and torch.isfinite(mel).all()
assert 'torchaudio' not in sys.modules

try:
    require_beat_this_checkpoint(allow_download=False)
except ModelResourceError:
    ckpt_ready = False
else:
    ckpt_ready = True

if ckpt_ready:
    sr = 44100
    n_samples = sr * 6
    pulse = np.zeros((n_samples,), dtype=np.float32)
    t_env = np.arange(sr // 5, dtype=np.float32) / float(sr)
    kick_burst = np.sin(2.0 * np.pi * 100.0 * t_env) * np.exp(-25.0 * t_env)
    for beat_idx in range(12):
        start = int(beat_idx * 0.5 * sr)
        end = min(n_samples, start + kick_burst.shape[0])
        pulse[start:end] += kick_burst[: end - start]
    eng = ResidentBeatThisEngine(device='cpu', precision='fp32', allow_download=False)
    evidence = eng.analyze_mono(pulse, sr)
    assert len(evidence.raw_beats) >= 2
    assert 'torchaudio' not in sys.modules
"""
    subprocess.run(
        [sys.executable, '-c', sub_code],
        env={**os.environ, 'PYTHONPATH': src_root},
        check=True,
    )

