"""Cross-platform in-memory audio decoding and mono conversion."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .types import DEFAULT_SAMPLE_RATE, TrackAudio

_SOUNDFILE_FAST_SUFFIXES = frozenset({'.wav', '.flac', '.mp3', '.ogg'})
_ESTIMATED_DURATION_SUFFIXES = frozenset({'.mp3', '.ogg', '.opus'})


def _is_truncated_decode(
    path: Path, actual: float, expected: float, *, stderr_text: str = ''
) -> bool:
    """Return True when decoded duration falls short enough to indicate truncation."""
    shortfall = expected - actual
    if shortfall <= 0.0:
        return False
    if path.suffix.lower() in _ESTIMATED_DURATION_SUFFIXES and not stderr_text.strip():
        tolerance = max(1.0, min(10.0, expected * 0.02))
    else:
        tolerance = 1.0
    return shortfall > tolerance


def find_ffmpeg() -> str | None:
    """Locate an `ffmpeg` executable on PATH, active Python env dirs, or `imageio_ffmpeg`."""
    if executable := shutil.which('ffmpeg'):
        return executable
    exe_name = 'ffmpeg.exe' if sys.platform == 'win32' else 'ffmpeg'
    bin_dir = 'Scripts' if sys.platform == 'win32' else 'bin'
    for candidate in (
        Path(sys.executable).resolve().parent / exe_name,
        Path(sys.prefix) / bin_dir / exe_name,
        Path(sys.base_prefix) / bin_dir / exe_name,
    ):
        if candidate.is_file():
            return str(candidate)
    try:
        import imageio_ffmpeg

        executable = imageio_ffmpeg.get_ffmpeg_exe()
        return executable if Path(executable).is_file() else None
    except (ImportError, RuntimeError):
        return None


def _duration_seconds(path: Path) -> float | None:
    try:
        import soundfile as sf

        return float(sf.info(path).duration)
    except Exception:
        return None


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Convert `[T]` or `[T, C]` audio into contiguous `float32` `[2, T]`."""
    if audio.ndim == 1:
        mono = np.asarray(audio, dtype=np.float32)
        return np.ascontiguousarray(np.stack([mono, mono], axis=0))
    if audio.shape[1] == 1:
        mono = np.asarray(audio[:, 0], dtype=np.float32)
        return np.ascontiguousarray(np.stack([mono, mono], axis=0))
    if audio.shape[1] == 2:
        return np.ascontiguousarray(audio.T.astype(np.float32, copy=False))
    mono = np.mean(audio, axis=1, dtype=np.float32)
    return np.ascontiguousarray(np.stack([mono, mono], axis=0))


def stereo_to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert `[2, N]`, `[N, 2]`, or `[N]` waveform into contiguous `float32` `[N]`."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return np.ascontiguousarray(np.mean(arr, axis=0, dtype=np.float32))
        return np.ascontiguousarray(np.mean(arr, axis=1, dtype=np.float32))
    raise ValueError(f'Expected 1D or 2D audio array, got shape {arr.shape}')


def decode_audio_stereo_44k(
    audio_path: Path | str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    max_duration_seconds: float | None = None,
) -> np.ndarray:
    """Decode any audio file in memory to contiguous `float32` `[2, N]` at `44100 Hz`."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f'Audio file not found: {path}')

    limit_sec = (
        float(max_duration_seconds)
        if max_duration_seconds is not None and max_duration_seconds > 0
        else None
    )
    if path.suffix.lower() in _SOUNDFILE_FAST_SUFFIXES:
        try:
            import soundfile as sf

            info = sf.info(path)
            if limit_sec is not None and info.duration > limit_sec + 0.25:
                raise ValueError(f'audio too long ({info.duration:.0f}s; max {limit_sec:.0f}s)')
            if int(info.samplerate) == int(sample_rate):
                if limit_sec is not None:
                    max_frames = int(round((limit_sec + 0.25) * sample_rate))
                    data, sr = sf.read(
                        path, frames=max_frames + 1, dtype='float32', always_2d=True
                    )
                    if int(data.shape[0]) > max_frames:
                        raise ValueError(f'audio too long (max {limit_sec:.0f}s)')
                else:
                    data, sr = sf.read(path, dtype='float32', always_2d=True)
                if int(sr) == int(sample_rate):
                    return _ensure_stereo(data)
        except ValueError:
            raise
        except Exception:
            pass

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(f'ffmpeg is required to decode/resample {path}')

    cmd = [ffmpeg, '-v', 'error', '-i', str(path), '-vn', '-sn', '-dn']
    if limit_sec is not None:
        cmd.extend(['-t', f'{limit_sec + 1.0:.3f}'])
    cmd.extend([
        '-f', 'f32le',
        '-acodec', 'pcm_f32le',
        '-ar', str(sample_rate),
        '-ac', '2',
        'pipe:1',
    ])
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'audio decode timed out for {path.name}') from exc
    except subprocess.CalledProcessError as exc:
        raw_err = exc.stderr
        if isinstance(raw_err, bytes):
            err_text = raw_err.decode('utf-8', errors='replace')
        elif isinstance(raw_err, str):
            err_text = raw_err
        else:
            err_text = ''
        detail = ' '.join(line.strip() for line in err_text.splitlines() if line.strip())
        if len(detail) > 240:
            detail = detail[:237].rstrip() + '...'
        if detail:
            raise RuntimeError(f'audio decode failed for {path.name}: {detail}') from exc
        raise RuntimeError(
            f'audio decode failed for {path.name} (exit code {exc.returncode})'
        ) from exc
    raw_stderr = proc.stderr
    if isinstance(raw_stderr, bytes):
        stderr_text = raw_stderr.decode('utf-8', errors='replace')
    elif isinstance(raw_stderr, str):
        stderr_text = raw_stderr
    else:
        stderr_text = ''
    pcm = np.frombuffer(proc.stdout, dtype='<f4')
    n_samples = (pcm.size // 2) * 2
    if n_samples == 0:
        raise RuntimeError(f'ffmpeg produced zero audio samples for {path}')
    stereo = np.ascontiguousarray(pcm[:n_samples].reshape(-1, 2).T)

    actual = stereo.shape[1] / float(sample_rate)
    if limit_sec is not None and actual > limit_sec + 0.25:
        raise ValueError(f'audio too long (max {limit_sec:.0f}s)')
    expected = _duration_seconds(path)
    if expected is not None and _is_truncated_decode(
        path, actual, expected, stderr_text=stderr_text
    ):
        raise RuntimeError(
            f'decoded audio truncated: {actual:.1f}s of {expected:.1f}s ({path})'
        )
    return stereo


def _stereo_rms_and_corr(stereo: np.ndarray) -> tuple[float, float, float]:
    """Compute per-channel RMS and zero-lag L/R correlation in bounded float64 chunks."""
    n = int(stereo.shape[1])
    if n == 0:
        return 0.0, 0.0, 0.0
    sum_l2 = 0.0
    sum_r2 = 0.0
    sum_lr = 0.0
    chunk = 262144
    for start in range(0, n, chunk):
        l_blk = stereo[0, start : start + chunk].astype(np.float64, copy=False)
        r_blk = stereo[1, start : start + chunk].astype(np.float64, copy=False)
        sum_l2 += float(np.dot(l_blk, l_blk))
        sum_r2 += float(np.dot(r_blk, r_blk))
        sum_lr += float(np.dot(l_blk, r_blk))
    rms_l = float(np.sqrt(sum_l2 / float(n)))
    rms_r = float(np.sqrt(sum_r2 / float(n)))
    denom = float(np.sqrt(sum_l2 * sum_r2))
    corr = (sum_lr / denom) if denom > 1e-24 else 0.0
    return rms_l, rms_r, corr


def _active_block_rms(stereo: np.ndarray, sample_rate: int) -> float:
    """Compute RMS over the top-30% non-silent 50 ms mono blocks."""
    n = int(stereo.shape[1])
    if n == 0:
        return 0.0
    blk = max(1, int(round(0.05 * max(1, int(sample_rate)))))
    n_blk = n // blk
    if n_blk >= 1:
        mono_trim = (
            np.float32(0.5) * (stereo[0, : n_blk * blk] + stereo[1, : n_blk * blk])
        ).reshape(n_blk, blk)
        brms = np.sqrt(np.mean(np.square(mono_trim, dtype=np.float32), axis=1, dtype=np.float64))
    else:
        mono = np.float32(0.5) * (stereo[0] + stereo[1])
        brms = np.array([float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))])
    pos = brms[brms > 1e-6]
    if pos.size == 0:
        return 0.0
    top = pos[pos >= np.percentile(pos, 70.0)]
    return float(np.sqrt(np.mean(np.square(top, dtype=np.float64))))


def sanitize_waveform_stereo(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    dc_threshold: float = 1e-3,
    antiphase_corr_threshold: float = -0.5,
    dead_channel_db: float = 24.0,
    quiet_floor_dbfs: float = -28.0,
    quiet_peak_ceiling_dbfs: float = -12.0,
    quiet_target_dbfs: float = -20.0,
    peak_ceiling: float = 0.95,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair pathological waveform issues (NaN/Inf, DC, dead channel, anti-phase, extreme quiet).

    Returns bit-exact input (with empty diagnostics) when audio is already healthy.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.ascontiguousarray(np.stack([arr, arr], axis=0))
    elif arr.ndim == 2:
        if arr.shape[0] == 2:
            stereo = np.ascontiguousarray(arr)
        elif arr.shape[1] == 2:
            stereo = np.ascontiguousarray(arr.T)
        elif arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            mono = np.mean(arr, axis=0, dtype=np.float32)
            stereo = np.ascontiguousarray(np.stack([mono, mono], axis=0))
        else:
            mono = np.mean(arr, axis=1, dtype=np.float32)
            stereo = np.ascontiguousarray(np.stack([mono, mono], axis=0))
    else:
        raise ValueError(f'Expected 1D or 2D audio array, got shape {arr.shape}')

    if stereo.shape[1] == 0:
        return stereo, {}

    info: dict[str, Any] = {}
    owns_buffer = False

    def _ensure_writable() -> np.ndarray:
        nonlocal stereo, owns_buffer
        if not owns_buffer:
            stereo = stereo.copy()
            owns_buffer = True
        return stereo

    if not bool(np.isfinite(stereo).all()):
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        owns_buffer = True
        info['repaired_nonfinite'] = True

    for ch in (0, 1):
        mu = float(np.mean(stereo[ch], dtype=np.float64))
        if abs(mu) > dc_threshold:
            _ensure_writable()[ch] -= np.float32(mu)
            info['removed_dc'] = True

    rms_l, rms_r, corr = _stereo_rms_and_corr(stereo)
    hi_rms = max(rms_l, rms_r)
    lo_rms = min(rms_l, rms_r)
    if hi_rms > 1e-5 and (
        lo_rms <= 1e-5 or 20.0 * float(np.log10(hi_rms / max(lo_rms, 1e-12))) > dead_channel_db
    ):
        buf = _ensure_writable()
        if rms_l >= rms_r:
            buf[1] = buf[0]
            info['repaired_dead_channel'] = 'right'
        else:
            buf[0] = buf[1]
            info['repaired_dead_channel'] = 'left'
    elif (
        not np.array_equal(stereo[0], stereo[1])
        and lo_rms > 1e-5
        and corr < antiphase_corr_threshold
    ):
        _ensure_writable()[1] *= np.float32(-1.0)
        info['repaired_antiphase'] = True
        info['orig_lr_corr'] = round(corr, 4)

    peak = float(np.max(np.abs(stereo)))
    active_rms = _active_block_rms(stereo, sample_rate)
    if (
        active_rms > 1e-7
        and 20.0 * float(np.log10(active_rms)) < quiet_floor_dbfs
        and 20.0 * float(np.log10(max(peak, 1e-12))) < quiet_peak_ceiling_dbfs
    ):
        target_rms = 10.0 ** (quiet_target_dbfs / 20.0)
        gain = min(target_rms / active_rms, peak_ceiling / max(peak, 1e-6))
        if gain > 1.0 + 1e-4:
            _ensure_writable()[:] *= np.float32(gain)
            info['applied_gain_db'] = round(float(20.0 * np.log10(gain)), 2)

    return np.ascontiguousarray(stereo, dtype=np.float32), info


def load_track_audio(
    audio_path: Path | str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    max_duration_seconds: float | None = None,
) -> TrackAudio:
    """Decode `audio_path` into a `TrackAudio` container."""
    path = Path(audio_path)
    return TrackAudio(
        stereo=decode_audio_stereo_44k(
            path, sample_rate=sample_rate, max_duration_seconds=max_duration_seconds
        ),
        sample_rate=int(sample_rate),
        source_path=path,
    )
