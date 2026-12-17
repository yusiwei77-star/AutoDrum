"""Dual-window 128-Mel + stereo ILD extraction, normalization, and bar grid utilities."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import FPS, StereoLogMelConfig

_DEFAULT_MEL_CFG = StereoLogMelConfig()
_TARGET_ACTIVE_RMS = 10.0 ** (-16.0 / 20.0)
_PEAK_CEILING = 0.98
_MIN_MEDIAN_FRAMES = 16
_BufferKey = tuple[str, int, int, int, int, int, float, float, bool]
_BUFFERS_CACHE: dict[_BufferKey, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=8)
def _slaney_mel_filter(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    htk: bool,
) -> np.ndarray:
    import librosa

    arr = librosa.filters.mel(
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=htk,
        norm='slaney',
    ).astype(np.float32)
    arr.setflags(write=False)
    return arr


def _get_mel_buffers(
    device: torch.device, cfg: StereoLogMelConfig = _DEFAULT_MEL_CFG
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    short_win, long_win = int(cfg.win_lengths[0]), int(cfg.win_lengths[1])
    key = (
        str(device),
        int(cfg.sample_rate),
        int(cfg.n_fft),
        short_win,
        long_win,
        int(cfg.n_mels),
        float(cfg.fmin),
        float(cfg.fmax),
        bool(cfg.htk),
    )
    cached = _BUFFERS_CACHE.get(key)
    if cached is None:
        fb_np = _slaney_mel_filter(
            int(cfg.sample_rate),
            int(cfg.n_fft),
            int(cfg.n_mels),
            float(cfg.fmin),
            float(cfg.fmax),
            bool(cfg.htk),
        ).copy()
        fb_t = torch.from_numpy(fb_np).to(device=device, dtype=torch.float32)
        w_short = torch.hann_window(short_win, periodic=True, device=device, dtype=torch.float32)
        w_long = torch.hann_window(long_win, periodic=True, device=device, dtype=torch.float32)
        cached = (fb_t, w_short, w_long)
        _BUFFERS_CACHE[key] = cached
    return cached


def warmup_mel_extractor(
    cfg: StereoLogMelConfig | None = None,
    *,
    device: torch.device | str | None = None,
) -> None:
    """Pre-import librosa and populate cached Slaney mel filterbanks and Hann windows."""
    dev = torch.device('cpu' if device is None else device)
    _get_mel_buffers(dev, cfg or _DEFAULT_MEL_CFG)


def _stereo_rms_and_corr(left: np.ndarray, right: np.ndarray) -> tuple[float, float, float]:
    """Compute per-channel RMS and zero-lag L/R correlation in bounded float64 chunks."""
    n = int(left.shape[0])
    if n == 0:
        return 0.0, 0.0, 0.0
    sum_l2 = 0.0
    sum_r2 = 0.0
    sum_lr = 0.0
    chunk = 262144
    for start in range(0, n, chunk):
        l_blk = left[start : start + chunk].astype(np.float64, copy=False)
        r_blk = right[start : start + chunk].astype(np.float64, copy=False)
        sum_l2 += float(np.dot(l_blk, l_blk))
        sum_r2 += float(np.dot(r_blk, r_blk))
        sum_lr += float(np.dot(l_blk, r_blk))
    rms_l = float(np.sqrt(sum_l2 / float(n)))
    rms_r = float(np.sqrt(sum_r2 / float(n)))
    denom = float(np.sqrt(sum_l2 * sum_r2))
    corr = (sum_lr / denom) if denom > 1e-24 else 0.0
    return rms_l, rms_r, corr


def _prepare_stereo_waveform(
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
    *,
    is_mono: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Clean non-finite/DC/anti-phase/dead-channel issues and normalize active drum RMS."""
    l_buf = np.array(left, dtype=np.float32, copy=True)
    r_buf = l_buf if is_mono else np.array(right, dtype=np.float32, copy=True)

    if not bool(np.isfinite(l_buf).all()):
        l_buf = np.nan_to_num(l_buf, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
    if not is_mono and not bool(np.isfinite(r_buf).all()):
        r_buf = np.nan_to_num(r_buf, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )

    mu_l = float(np.mean(l_buf, dtype=np.float64)) if l_buf.size else 0.0
    if mu_l != 0.0:
        l_buf -= np.float32(mu_l)
    if not is_mono:
        mu_r = float(np.mean(r_buf, dtype=np.float64)) if r_buf.size else 0.0
        if mu_r != 0.0:
            r_buf -= np.float32(mu_r)

    if not is_mono and l_buf.size:
        rms_l, rms_r, corr = _stereo_rms_and_corr(l_buf, r_buf)
        hi_rms = max(rms_l, rms_r)
        lo_rms = min(rms_l, rms_r)
        if hi_rms > 1e-7 and (
            lo_rms <= 1e-8 or 20.0 * float(np.log10(hi_rms / max(lo_rms, 1e-12))) > 24.0
        ):
            live = l_buf if rms_l >= rms_r else r_buf
            l_buf = np.array(live, dtype=np.float32, copy=True)
            r_buf = l_buf
            is_mono = True
        elif lo_rms > 1e-8 and corr < -0.5 and not np.array_equal(l_buf, r_buf):
            r_buf *= np.float32(-1.0)

    mono = l_buf if is_mono else np.ascontiguousarray(np.float32(0.5) * (l_buf + r_buf))
    n = int(mono.shape[0])
    if n > 0:
        blk = max(1, int(round(0.05 * max(1, int(sample_rate)))))
        n_blk = n // blk
        if n_blk >= 1:
            trimmed = mono[: n_blk * blk].reshape(n_blk, blk)
            brms = np.sqrt(
                np.mean(np.square(trimmed, dtype=np.float32), axis=1, dtype=np.float64)
            )
        else:
            brms = np.array([float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))])
        max_brms = float(np.max(brms)) if brms.size else 0.0
        active = brms[brms > max(1e-8, 0.05 * max_brms)]
        if active.size > 0:
            top = active[active >= np.percentile(active, 70.0)]
            active_rms = float(np.sqrt(np.mean(np.square(top, dtype=np.float64))))
            if active_rms > 1e-8:
                peak_l = float(np.max(np.abs(l_buf)))
                peak_r = peak_l if is_mono else float(np.max(np.abs(r_buf)))
                peak = max(peak_l, peak_r, 1e-6)
                gain = min(_TARGET_ACTIVE_RMS / active_rms, _PEAK_CEILING / peak)
                gain32 = np.float32(gain)
                l_buf = np.ascontiguousarray(l_buf * gain32, dtype=np.float32)
                if is_mono:
                    r_buf = l_buf
                    mono = l_buf
                else:
                    r_buf = np.ascontiguousarray(r_buf * gain32, dtype=np.float32)
                    mono = np.ascontiguousarray(mono * gain32, dtype=np.float32)
    return mono, l_buf, r_buf, is_mono


def _compute_relative_ild(
    mel_lr: torch.Tensor,
    mel_long: torch.Tensor,
    cfg: StereoLogMelConfig,
) -> torch.Tensor:
    """Compute song-median centered, tanh-compressed, active-gated ILD `[128, T]`."""
    clip_db = float(cfg.ild_clip_db)
    soft_db = float(cfg.ild_soft_limit_db)
    raw_ild = (mel_lr[0] - mel_lr[1]).clamp(-clip_db, clip_db)

    frame_mean = mel_long.mean(dim=0)
    max_q_cols = 8192
    if frame_mean.shape[0] > max_q_cols:
        step = max(1, int(frame_mean.shape[0]) // max_q_cols)
        fm_sub = frame_mean[::step]
        mel_sub = mel_long[:, ::step]
    else:
        fm_sub = frame_mean
        mel_sub = mel_long
    thr70 = torch.quantile(fm_sub, 0.70)
    act_cols = fm_sub > thr70
    if int(act_cols.sum().item()) > 0:
        song_ref_db = float(torch.quantile(mel_sub[:, act_cols], 0.90).item())
    else:
        song_ref_db = -20.0
    ild_gate_db = max(-92.0, min(-72.0, song_ref_db - 60.0))
    med_thr_db = max(ild_gate_db + 12.0, -78.0)

    n_mels = int(mel_long.shape[0])
    med_mask = mel_long > med_thr_db
    if raw_ild.device.type == 'cpu':
        med_ild = torch.zeros((n_mels,), device=mel_long.device, dtype=raw_ild.dtype)
        for f in range(n_mels):
            idx = med_mask[f]
            if int(idx.sum().item()) >= _MIN_MEDIAN_FRAMES:
                med_ild[f] = torch.median(raw_ild[f, idx])
    elif raw_ild.shape[1] > 0:
        counts = med_mask.sum(dim=1)
        masked_vals = torch.where(med_mask, raw_ild, torch.full_like(raw_ild, float('inf')))
        sorted_vals, _ = torch.sort(masked_vals, dim=1)
        mid_idx = ((counts - 1) // 2).clamp_min(0).unsqueeze(1)
        med_raw = sorted_vals.gather(1, mid_idx).squeeze(1)
        med_ild = torch.where(counts >= _MIN_MEDIAN_FRAMES, med_raw, torch.zeros_like(med_raw))
    else:
        med_ild = torch.zeros((n_mels,), device=mel_long.device, dtype=raw_ild.dtype)

    rel_ild = raw_ild - med_ild[:, None]
    soft_ild = soft_db * torch.tanh(rel_ild / soft_db)
    return torch.where(mel_long > ild_gate_db, soft_ild, torch.zeros_like(soft_ild))


def _compute_logmel_from_wave(
    wav: torch.Tensor,
    fb: torch.Tensor,
    window: torch.Tensor,
    cfg: StereoLogMelConfig,
    win_length: int,
    power_scale: float = 1.0,
) -> torch.Tensor:
    """Compute bounded Log-Mel spectrogram `[..., n_mels, T]` for 1D `[N]` or 2D `[B, N]` audio."""
    spec = (
        torch.stft(
            wav,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=win_length,
            window=window,
            center=True,
            pad_mode='constant',
            return_complex=True,
        )
        .abs()
        .square()
    )
    if power_scale != 1.0:
        spec = spec * float(power_scale)
    return (10.0 * torch.log10(torch.matmul(fb, spec).clamp_min(1e-10))).clamp(
        cfg.db_floor, cfg.db_ceiling
    )


@torch.inference_mode()
def extract_stereo_logmel(
    audio: np.ndarray,
    sample_rate: int = 44100,
    *,
    cfg: StereoLogMelConfig | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Extract `[3, 128, T]` `(Mono_512, Mono_2048, RelSoftTanhILD)` from `[2, N]`/`[N]` audio."""
    m = cfg or _DEFAULT_MEL_CFG
    arr = np.asarray(audio, dtype=np.float32)
    is_mono = False
    if arr.ndim == 1:
        mono = np.ascontiguousarray(arr, dtype=np.float32)
        left, right = mono, mono
        is_mono = True
    elif arr.ndim == 2:
        ch_first = arr if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else arr.T
        if ch_first.shape[0] == 2:
            left = np.ascontiguousarray(ch_first[0], dtype=np.float32)
            right = np.ascontiguousarray(ch_first[1], dtype=np.float32)
            mono = np.ascontiguousarray(np.float32(0.5) * (left + right), dtype=np.float32)
            is_mono = bool(np.array_equal(left, right))
        else:
            mono = np.ascontiguousarray(np.mean(ch_first, axis=0, dtype=np.float32))
            left, right = mono, mono
            is_mono = True
    else:
        raise ValueError(f'Expected 1D/2D waveform, got shape {arr.shape}')

    sr = int(sample_rate)
    mono, left, right, is_mono = _prepare_stereo_waveform(left, right, sr, is_mono=is_mono)

    target_sr = int(m.sample_rate)
    if sr != target_sr:
        import librosa

        if is_mono or np.array_equal(left, right):
            mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            left, right = mono, mono
            is_mono = True
        else:
            left = librosa.resample(left, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            right = librosa.resample(right, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            mono = np.ascontiguousarray(np.float32(0.5) * (left + right), dtype=np.float32)

    dev = torch.device('cpu' if device is None else device)
    fb, w_short, w_long = _get_mel_buffers(dev, m)
    short_win, long_win = int(m.win_lengths[0]), int(m.win_lengths[1])
    stereo_active = not (is_mono or np.array_equal(left, right))
    if stereo_active:
        wav_3 = torch.from_numpy(np.ascontiguousarray(np.stack([mono, left, right], axis=0))).to(
            dev
        )
        mel_short = _compute_logmel_from_wave(wav_3[0], fb, w_short, m, short_win)
        mel_long_3 = _compute_logmel_from_wave(
            wav_3, fb, w_long, m, long_win, power_scale=float(m.spec_2048_scale)
        )
        mel_long = mel_long_3[0]
        ild = _compute_relative_ild(mel_long_3[1:], mel_long, m)
    else:
        wav_m = torch.from_numpy(mono).to(dev)
        mel_short = _compute_logmel_from_wave(wav_m, fb, w_short, m, short_win)
        mel_long = _compute_logmel_from_wave(
            wav_m, fb, w_long, m, long_win, power_scale=float(m.spec_2048_scale)
        )
        ild = torch.zeros_like(mel_long)

    return torch.stack([mel_short, mel_long, ild], dim=0).cpu().numpy().astype(np.float32)


def extract_stereo_logmel_from_file(
    audio_path: Path | str,
    *,
    cfg: StereoLogMelConfig | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Extract `[3, 128, T]` dual-window stereo Log-Mel features directly from an audio file."""
    import soundfile as sf

    audio, sr = sf.read(Path(audio_path), dtype='float32', always_2d=True)
    return extract_stereo_logmel(audio.T, sample_rate=int(sr), cfg=cfg, device=device)


def normalize_logmel(
    raw_mel: np.ndarray, global_mean: np.ndarray, global_scale: np.ndarray
) -> np.ndarray:
    """Apply dataset-level per-band z-score normalization -> contiguous `[C, F, T]`."""
    raw32 = np.asarray(raw_mel, dtype=np.float32)
    mean32 = np.asarray(global_mean, dtype=np.float32)
    scale32 = np.asarray(global_scale, dtype=np.float32)
    if raw32.ndim != 3:
        raise ValueError(f'Expected 3D [C, F, T] feature array, got shape {raw32.shape}')
    m = mean32[None, :] if mean32.ndim == 1 else mean32
    s = scale32[None, :] if scale32.ndim == 1 else scale32
    return np.ascontiguousarray((raw32 - m[:, :, None]) / s[:, :, None])


def load_bar_boundaries(
    total_frames: int, bars_json: Path | str | None, *, bar_seconds: float = 2.0
) -> list[dict[str, Any]]:
    """Load bar boundaries JSON or tile uniform metric windows across the spectrogram."""
    if bars_json is not None:
        raw = json.loads(Path(bars_json).read_text(encoding='utf-8'))
        items = raw['bars'] if isinstance(raw, dict) and 'bars' in raw else raw
        bars: list[dict[str, Any]] = []
        for item in items:
            s = float(
                item['start_seconds'] if 'start_seconds' in item else item['audio_start_seconds']
            )
            e = float(item['end_seconds'] if 'end_seconds' in item else item['audio_end_seconds'])
            if e > s + 1e-3:
                entry: dict[str, Any] = {'start_seconds': s, 'end_seconds': e}
                for key in ('bar_index', 'numerator', 'denominator'):
                    if key in item:
                        entry[key] = int(item[key])
                bars.append(entry)
        if not bars:
            raise ValueError(f'No valid bars found in {bars_json}')
        return bars

    total_sec = max(0.25, float(total_frames) / FPS)
    bars = []
    cur = 0.0
    while cur < total_sec - 1e-4:
        nxt = min(total_sec, cur + bar_seconds)
        if bars and (nxt - cur) < 0.25:
            bars[-1]['end_seconds'] = nxt
            break
        bars.append({'start_seconds': cur, 'end_seconds': nxt})
        cur = nxt
    return bars
