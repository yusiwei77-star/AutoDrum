"""Backend state, asset capture, re-engraving, and contribution ZIP export for score revision."""
from __future__ import annotations

import copy
import hashlib
import http.client
import importlib.metadata
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

import scorecraft.render as render_mod
from drumunet.config import FPS
from scorecraft import (
    CANONICAL_9_MAP,
    EXTENDED_PERCUSSION_KIT,
    TPQ,
    EngraveConfig,
    ScoreBar,
    ScoreMetadata,
    ScoreNote,
    SwingSpec,
    compute_auto_system_breaks,
    write_score_bundle,
)
from scorecraft.musicxml import _build_musicxml_bytes_with_lock_hint

CONTRIB_ENDPOINT = 'https://contrib.siweiyu.com/v1/contrib'
CONTRIB_UPLOAD_TIMEOUT_SECONDS = 90.0
CONTRIB_UPLOAD_MAX_SECONDS = 180.0
CONTRIB_SCHEMA_VERSION = 1
CONTRIB_MAX_FLAC_BYTES = 46 * 1024 * 1024
CONTRIB_STREAM_BLOCKSIZE = 64 * 1024
_DEFAULT_URLOPEN = urllib.request.urlopen


class ContribUploadError(RuntimeError):
    """Raised when uploading a contribution package to the remote endpoint fails."""

    def __init__(self, message: str, *, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


def active_contrib_endpoint() -> str:
    """Return the configured contribution upload endpoint URL."""
    return os.environ.get('AUTODRUM_CONTRIB_ENDPOINT', '').strip() or CONTRIB_ENDPOINT

# Ordered top-to-bottom on the drum staff: 10 core + 9 extended kit classes.
_KIT_LABELS_SPEC: tuple[tuple[str, str, str, str, str], ...] = (
    ('crash', 'core', '吊镲', 'Crash', 'CR'),
    ('hihat_open', 'core', '开镲', 'Open HH', 'HHO'),
    ('hihat_closed', 'core', '闭镲', 'Closed HH', 'HHC'),
    ('ride_or_bell', 'core', '叮叮镲', 'Ride', 'RD'),
    ('snare', 'core', '军鼓', 'Snare', 'SD'),
    ('side_stick', 'core', '边击', 'Side Stick', 'SS'),
    ('tom_high', 'core', '高嗵', 'High Tom', 'HT'),
    ('tom_mid', 'core', '中嗵', 'Mid Tom', 'MT'),
    ('tom_floor', 'core', '落地嗵', 'Floor Tom', 'FT'),
    ('kick', 'core', '底鼓', 'Kick', 'KD'),
    ('splash', 'extended', '水镲', 'Splash', 'SPL'),
    ('china', 'extended', '中国镲', 'China', 'CHN'),
    ('ride', 'extended', '叮叮镲(面)', 'Ride Bow', 'RDC'),
    ('ride_bell', 'extended', '叮叮镲(帽)', 'Ride Bell', 'RDB'),
    ('rimshot', 'extended', '压边击', 'Rimshot', 'RS'),
    ('cowbell', 'extended', '牛铃', 'Cowbell', 'CB'),
    ('tambourine', 'extended', '铃鼓', 'Tambourine', 'TMB'),
    ('shaker', 'extended', '沙锤', 'Shaker', 'SHK'),
    ('hihat_pedal', 'extended', '脚踩镲', 'Pedal HH', 'HHP'),
)

MUTEX_GROUPS: tuple[tuple[str, ...], ...] = (
    ('hihat_closed', 'hihat_open'),
    ('snare', 'side_stick', 'rimshot'),
    ('ride_or_bell', 'ride', 'ride_bell'),
)

GHOST_VELOCITY = 35
ACCENT_VELOCITY = 120
_VALID_TREMOLO_MARKS: frozenset[str] = frozenset({'trem1', 'trem2', 'trem3', 'buzz'})
_VALID_ARTICULATION_MARKS: frozenset[str] = frozenset({'marcato', 'staccato', 'tenuto', 'comma'})
_VALID_ALIGNMENT_TIERS: frozenset[str] = frozenset(
    {
        'tier1_exact',
        'tier1_recovered',
        'tier2_model_peak',
        'tier2_subband_flux',
        'tier3_ignore',
    }
)
_TIER_PRIORITY: dict[str, int] = {
    'tier1_exact': 0,
    'tier1_recovered': 1,
    'tier2_model_peak': 2,
    'tier2_subband_flux': 3,
    'tier3_ignore': 4,
}

VALID_LABELS: frozenset[str] = frozenset(lbl for lbl, *_rest in _KIT_LABELS_SPEC)
_REVISE_LABEL_ALIASES: dict[str, str] = {'tom_high_or_mid': 'tom_mid'}
CANONICAL_9_ORDER: tuple[str, ...] = (
    'kick',
    'snare',
    'side_stick',
    'hihat_closed',
    'hihat_open',
    'crash',
    'ride_or_bell',
    'tom_high_or_mid',
    'tom_floor',
)
_LABEL_ORDER: dict[str, int] = {
    lbl: idx for idx, (lbl, *_rest) in enumerate(_KIT_LABELS_SPEC)
}


def _build_kit_meta() -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    for label, group, zh, en, abbr in _KIT_LABELS_SPEC:
        spec = EXTENDED_PERCUSSION_KIT.instruments[label]
        meta.append({
            'id': label,
            'group': group,
            'zh': zh,
            'en': en,
            'abbr': abbr,
            'voice': spec.voice,
            'step': spec.display_step,
            'octave': spec.display_octave,
            'notehead': spec.notehead,
            'filled': spec.notehead_filled is not False,
            'openMark': bool(spec.open_hihat_mark),
            'allowFlam': bool(spec.allow_flam),
            'usesHand': bool(spec.uses_hand),
            'midi': spec.midi_note,
            'canonical': CANONICAL_9_MAP.get(label),
        })
    return meta


KIT_META: list[dict[str, Any]] = _build_kit_meta()


def _autodrum_version() -> str:
    try:
        return importlib.metadata.version('autodrum')
    except importlib.metadata.PackageNotFoundError:
        return '0.1.0'


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}-', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as fp:
            fp.write(data)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    atomic_write_bytes(path, raw)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


_WIN_DRIVE_PATH_RE = re.compile(r'(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\'"<>|,;)\]]*')
_UNC_PATH_RE = re.compile(r'\\\\[^\s\'"<>|,;)\]]+')
_UNIX_HOST_PATH_RE = re.compile(
    r'(?<![A-Za-z0-9_:/])/(?:Users|home|tmp|var|opt|app|root|etc|usr|private)/[^\s\'"<>|,;)\]]*'
)
_PATH_TAIL_RE = r'(?:[\\/][^\s\'"<>|,;)\]]*)*'


def _basename_only(raw: str) -> str:
    return PurePosixPath(raw.replace('\\', '/')).name or raw


def redact_local_paths(text: str, *, extra_roots: Sequence[Path | str] = ()) -> str:
    """Replace host directory paths in `text` with `<path>` while preserving URLs and filenames."""
    if not text:
        return text
    roots_raw: list[Path | str] = [*extra_roots, tempfile.gettempdir()]
    try:
        roots_raw.append(Path.home())
    except RuntimeError:
        pass

    variants: set[str] = set()
    for item in roots_raw:
        raw_str = str(item).strip()
        if not raw_str:
            continue
        for sep_form in (raw_str, raw_str.replace('\\', '/'), raw_str.replace('/', '\\')):
            cleaned = sep_form.rstrip('/\\')
            if len(cleaned) >= 2:
                variants.add(cleaned)

    out = text
    for root in sorted(variants, key=len, reverse=True):
        win_like = sys.platform == 'win32' or (len(root) >= 2 and root[1] == ':')
        flags = re.IGNORECASE if win_like else 0
        out = re.sub(re.escape(root) + _PATH_TAIL_RE, '<path>', out, flags=flags)

    out = _WIN_DRIVE_PATH_RE.sub('<path>', out)
    out = _UNC_PATH_RE.sub('<path>', out)
    out = _UNIX_HOST_PATH_RE.sub('<path>', out)
    return out


def scrub_score_doc_paths(score_doc: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `score_doc` with local absolute paths reduced to basenames."""
    clean = copy.deepcopy(score_doc)
    for key in ('musicxml', 'midi', 'mxl'):
        val = clean.get(key)
        if isinstance(val, str):
            clean[key] = _basename_only(val)

    validation = clean.get('validation')
    if isinstance(validation, dict) and isinstance(validation.get('errors'), list):
        validation['errors'] = [redact_local_paths(str(err)) for err in validation['errors']]

    musescore = clean.get('musescore')
    if isinstance(musescore, dict):
        outputs = musescore.get('outputs')
        if isinstance(outputs, dict):
            musescore['outputs'] = {
                k: (_basename_only(v) if isinstance(v, str) else v) for k, v in outputs.items()
            }
        pages = musescore.get('pages')
        if isinstance(pages, dict):
            musescore['pages'] = {
                k: [(_basename_only(p) if isinstance(p, str) else p) for p in v]
                if isinstance(v, list)
                else v
                for k, v in pages.items()
            }
        if isinstance(musescore.get('warnings'), list):
            musescore['warnings'] = [redact_local_paths(str(w)) for w in musescore['warnings']]
        if isinstance(musescore.get('error'), str):
            musescore['error'] = redact_local_paths(musescore['error'])
        roundtrip = musescore.get('roundtrip')
        if isinstance(roundtrip, dict) and isinstance(roundtrip.get('errors'), list):
            roundtrip['errors'] = [redact_local_paths(str(e)) for e in roundtrip['errors']]
    return clean


def _normalize_stereo_interleaved(audio: np.ndarray) -> np.ndarray | None:
    """Convert `[N]`, `[2, N]`, `[N, 2]`, or mono array into `[N, 2]` float32 samples."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        interleaved = np.stack((arr, arr), axis=1)
    elif arr.ndim == 2:
        if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        if arr.shape[1] == 1:
            interleaved = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] >= 2:
            interleaved = arr[:, :2]
        else:
            return None
    else:
        return None
    if interleaved.shape[0] == 0:
        return None
    return np.ascontiguousarray(interleaved, dtype=np.float32)


def encode_stereo_mp3(
    audio: np.ndarray,
    sample_rate: int,
    dst: Path,
    *,
    bitrate: str = '192k',
) -> bool:
    """Encode stereo (`[2, N]` or `[N, 2]`) float32 PCM into an MP3 file via ffmpeg."""
    from audioprep.decode import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if ffmpeg is None or sample_rate <= 0:
        return False

    interleaved = _normalize_stereo_interleaved(audio)
    if interleaved is None:
        return False

    pcm = np.ascontiguousarray(np.clip(interleaved, -1.0, 1.0), dtype=np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{dst.stem}-', suffix='.mp3', dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                '-hide_banner',
                '-loglevel',
                'error',
                '-f',
                'f32le',
                '-ar',
                str(int(sample_rate)),
                '-ac',
                '2',
                '-i',
                'pipe:0',
                '-codec:a',
                'libmp3lame',
                '-b:a',
                str(bitrate),
                '-y',
                str(tmp_path),
            ],
            input=pcm.tobytes(),
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            return False
        os.replace(tmp_path, dst)
        return True
    except (OSError, subprocess.SubprocessError):
        tmp_path.unlink(missing_ok=True)
        return False


def encode_stereo_flac(audio: np.ndarray, sample_rate: int, dst: Path) -> tuple[bool, float]:
    """Losslessly encode stereo PCM to peak-safe 16-bit FLAC, returning `(ok, scale)`."""
    if sample_rate <= 0:
        return False, 1.0
    interleaved = _normalize_stereo_interleaved(audio)
    if interleaved is None:
        return False, 1.0

    import soundfile as sf

    peak = float(np.max(np.abs(interleaved)))
    scale = (0.999 / peak) if peak > 0.999 else 1.0
    scaled = (
        np.ascontiguousarray(interleaved * np.float32(scale), dtype=np.float32)
        if scale != 1.0
        else interleaved
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{dst.stem}-', suffix='.flac', dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(tmp_path, scaled, int(sample_rate), subtype='PCM_16', format='FLAC')
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            return False, 1.0
        os.replace(tmp_path, dst)
        return True, round(scale, 6)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False, 1.0


def save_beat_evidence_npz(beat_evidence: Any, dst: Path) -> bool:
    """Persist raw Beat This! logits and decoded beat timestamps as compressed NPZ."""
    if beat_evidence is None:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{dst.stem}-', suffix='.npz', dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        ckpt = getattr(beat_evidence, 'checkpoint', None) or ''
        np.savez_compressed(
            tmp_path,
            beat_logits=np.asarray(beat_evidence.beat_logits, dtype=np.float32),
            downbeat_logits=np.asarray(beat_evidence.downbeat_logits, dtype=np.float32),
            raw_beats=np.asarray(beat_evidence.raw_beats, dtype=np.float32),
            raw_downbeats=np.asarray(beat_evidence.raw_downbeats, dtype=np.float32),
            frame_rate_hz=np.float64(beat_evidence.frame_rate_hz),
            checkpoint=np.asarray(str(ckpt)),
        )
        os.replace(tmp_path, dst)
        return True
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False


def load_beat_evidence_npz(path: Path) -> Any:
    """Reconstruct a `RawBeatEvidence` instance from a saved `beat_evidence.npz` archive."""
    from audioprep.types import RawBeatEvidence

    with np.load(path) as data:
        raw_ckpt = str(data['checkpoint'].item()) if 'checkpoint' in data else ''
        return RawBeatEvidence(
            raw_beats=np.asarray(data['raw_beats'], dtype=np.float64),
            raw_downbeats=np.asarray(data['raw_downbeats'], dtype=np.float64),
            beat_logits=np.asarray(data['beat_logits'], dtype=np.float32),
            downbeat_logits=np.asarray(data['downbeat_logits'], dtype=np.float32),
            frame_rate_hz=float(data['frame_rate_hz']),
            checkpoint=raw_ckpt or None,
        )


def capture_revision_assets(
    cache_dir: Path,
    *,
    source: Path,
    kind: str,
    raw_mel: np.ndarray,
    prepared: Any,
    result: dict[str, Any],
    score_bars: Sequence[ScoreBar] | None,
    meta: ScoreMetadata | None,
    title: str | None,
    byline: str | None,
    copy_source_video: bool = False,
    scrub_paths: bool = False,
) -> None:
    """Persist acoustic features, lossless/playback stems, beat logits, and raw metadata."""
    from autodrum.dynamic_video import capture_source_video
    cache_dir.mkdir(parents=True, exist_ok=True)

    npz_tmp = cache_dir / '.drum_logmel.tmp.npz'
    try:
        np.savez_compressed(
            npz_tmp,
            mel=np.asarray(raw_mel, dtype=np.float16),
            fps=np.float64(FPS),
        )
        os.replace(npz_tmp, cache_dir / 'drum_logmel.npz')
    finally:
        npz_tmp.unlink(missing_ok=True)

    audio_sha256: str | None = None
    if kind != 'mel' and source.is_file():
        audio_sha256 = file_sha256(source)

    duration_seconds = float(raw_mel.shape[-1]) / float(FPS)
    has_mix = False
    has_drums = False
    has_drums_flac = False
    drums_peak_scale = 1.0
    has_beat_evidence = False
    sample_rate = 44100
    if prepared is not None:
        sample_rate = int(getattr(prepared, 'sample_rate', 44100) or 44100)
        if getattr(prepared, 'duration_seconds', 0.0):
            duration_seconds = float(prepared.duration_seconds)
        drums_audio = (
            getattr(prepared, 'mix_stereo', None)
            if kind == 'drums'
            else getattr(prepared, 'drums_stereo', None)
        )
        if drums_audio is not None:
            has_drums = encode_stereo_mp3(drums_audio, sample_rate, cache_dir / 'drums.mp3')
            has_drums_flac, drums_peak_scale = encode_stereo_flac(
                drums_audio, sample_rate, cache_dir / 'drums.flac'
            )
        if kind != 'drums' and getattr(prepared, 'mix_stereo', None) is not None:
            has_mix = encode_stereo_mp3(
                prepared.mix_stereo, sample_rate, cache_dir / 'mix.mp3'
            )
        beat_ev = getattr(prepared, 'beat_evidence', None)
        if beat_ev is not None:
            has_beat_evidence = save_beat_evidence_npz(beat_ev, cache_dir / 'beat_evidence.npz')

    if score_bars is not None:
        auto_breaks = compute_auto_system_breaks(
            score_bars, meta, profile=EXTENDED_PERCUSSION_KIT
        )
    else:
        n_bars = len(result.get('bars') or ())
        auto_breaks = list(range(4, n_bars, 4))

    raw_bars = result.get('bars') or []
    first_num = int(raw_bars[0].get('numerator', 4)) if raw_bars else 4
    first_den = int(raw_bars[0].get('denominator', 4)) if raw_bars else 4
    bpm = float(meta.bpm) if meta is not None else _infer_bpm_from_bars(raw_bars)
    video_meta = (
        capture_source_video(
            source,
            cache_dir,
            copy_file=copy_source_video,
            scrub_paths=scrub_paths,
        )
        if kind != 'mel'
        else {'has_video': False}
    )

    doc = dict(result)
    doc['revision_meta'] = {
        'audio_sha256': audio_sha256,
        'duration_seconds': round(duration_seconds, 6),
        'sample_rate': sample_rate,
        'channels': 2,
        'kind': kind,
        'bpm': round(bpm, 3),
        'numerator': int(meta.numerator) if meta is not None else first_num,
        'denominator': int(meta.denominator) if meta is not None else first_den,
        'title': title,
        'byline': byline,
        'model_version': _autodrum_version(),
        'checkpoint_version': result.get('checkpoint_version'),
        'checkpoint_sha256': result.get('checkpoint_sha256'),
        'auto_system_breaks': auto_breaks,
        'has_mix': has_mix,
        'has_drums': has_drums,
        'has_drums_flac': has_drums_flac,
        'drums_peak_scale': drums_peak_scale,
        'has_beat_evidence': has_beat_evidence,
        **video_meta,
    }
    atomic_write_json(cache_dir / 'raw_prediction.json', doc)


def _infer_bpm_from_bars(bars: Sequence[dict[str, Any]]) -> float:
    bpms: list[float] = []
    for bar in bars:
        s0 = bar.get('start_seconds')
        s1 = bar.get('end_seconds')
        num = int(bar.get('numerator', 4))
        den = int(bar.get('denominator', 4))
        dur_ticks = int(bar.get('duration_ticks', round(num * TPQ * 4 / max(1, den))))
        if s0 is not None and s1 is not None and float(s1) > float(s0) + 1e-3:
            bpms.append((dur_ticks / float(TPQ)) * 60.0 / (float(s1) - float(s0)))
    if not bpms:
        return 120.0
    bpms.sort()
    return max(20.0, min(400.0, float(bpms[len(bpms) // 2])))


def project_canonical_9(labels: Iterable[str]) -> list[str]:
    mapped = {CANONICAL_9_MAP[lbl] for lbl in labels if CANONICAL_9_MAP.get(lbl) is not None}
    return [lbl for lbl in CANONICAL_9_ORDER if lbl in mapped]


def _sort_labels(labels: Iterable[str]) -> list[str]:
    unique = {
        _REVISE_LABEL_ALIASES.get(str(lbl), str(lbl))
        for lbl in labels
    }
    filtered = {lbl for lbl in unique if lbl in VALID_LABELS}
    return sorted(filtered, key=lambda lbl: _LABEL_ORDER.get(lbl, 999))


def _infer_subdivision(ticks: Sequence[int]) -> int:
    if any(tk % 60 == 0 and tk % 120 != 0 for tk in ticks):
        return 32
    if any(tk % 80 == 0 and tk % 120 != 0 and tk % 160 != 0 for tk in ticks):
        return 24
    if any(tk % 160 == 0 and tk % 120 != 0 for tk in ticks):
        return 12
    return 16


def _extract_source_score_bars(raw_doc: dict[str, Any]) -> tuple[list[dict[str, Any]], SwingSpec]:
    quantized = raw_doc.get('quantized')
    if isinstance(quantized, dict) and isinstance(quantized.get('score_bars'), list):
        diag = quantized.get('diagnostics') or {}
        sw = diag.get('swing') or {}
        sw_mode = sw.get('mode')
        swing = SwingSpec(
            mode=sw_mode if sw_mode in ('SW16', 'SW8') else 'NONE',
            playback_ratio=sw.get('playback_ratio'),
            swing8_feel_ratio=sw.get('swing8_feel_ratio'),
        )
        return quantized['score_bars'], swing

    raw_bars = raw_doc.get('bars') or []
    if not raw_bars:
        return [], SwingSpec()

    from rhythmquant import (
        QuantizeConfig,
        bars_from_dicts,
        events_from_transcription,
        quantize_song,
    )
    from scorecraft import STANDARD_PERCUSSION_KIT

    q_res = quantize_song(
        events_from_transcription(raw_doc.get('events') or []),
        bars_from_dicts(raw_bars),
        config=QuantizeConfig(
            flam_eligible_labels=STANDARD_PERCUSSION_KIT.flam_eligible_labels,
            flam_exclusive_labels=STANDARD_PERCUSSION_KIT.hand_labels,
        ),
    )
    q_dict = q_res.to_dict()
    sw = q_dict.get('diagnostics', {}).get('swing', {})
    sw_mode = sw.get('mode')
    swing = SwingSpec(
        mode=sw_mode if sw_mode in ('SW16', 'SW8') else 'NONE',
        playback_ratio=sw.get('playback_ratio'),
        swing8_feel_ratio=sw.get('swing8_feel_ratio'),
    )
    return q_dict['score_bars'], swing


def _grid_time_for_tick(bar: dict[str, Any], bar_tick: int) -> float | None:
    s0 = bar.get('start_seconds')
    s1 = bar.get('end_seconds')
    dur = int(bar.get('duration_ticks', 0))
    if s0 is None or s1 is None or dur <= 0:
        return None
    frac = max(0.0, min(1.0, float(bar_tick) / float(dur)))
    return round(float(s0) + frac * (float(s1) - float(s0)), 6)


def initial_bars_from_prediction(raw_doc: dict[str, Any]) -> list[dict[str, Any]]:
    score_bars, _swing = _extract_source_score_bars(raw_doc)
    bars_out: list[dict[str, Any]] = []
    for idx, bar in enumerate(score_bars):
        num = int(bar.get('numerator', 4))
        den = int(bar.get('denominator', 4))
        dur = int(bar.get('duration_ticks', max(1, round(num * TPQ * 4 / den))))
        start_tick = int(bar.get('start_tick', idx * dur))
        start_sec = bar.get('start_seconds')
        end_sec = bar.get('end_seconds')
        by_tick: dict[int, list[dict[str, Any]]] = {}
        for ev in bar.get('events') or []:
            lbl = _REVISE_LABEL_ALIASES.get(str(ev.get('label', '')), str(ev.get('label', '')))
            if lbl not in VALID_LABELS:
                continue
            tk = max(0, min(dur - 1, int(ev.get('bar_tick', 0))))
            by_tick.setdefault(tk, []).append(ev)

        cols: list[dict[str, Any]] = []
        for tk in sorted(by_tick):
            group = by_tick[tk]
            labels = _sort_labels(ev['label'] for ev in group)
            if not labels:
                continue
            flam = any(bool(ev.get('flam')) for ev in group)
            ghost_set: set[str] = set()
            accent_set: set[str] = set()
            for ev in group:
                ev_lbl = _REVISE_LABEL_ALIASES.get(
                    str(ev.get('label', '')), str(ev.get('label', ''))
                )
                if ev_lbl not in VALID_LABELS:
                    continue
                ev_vel = max(1, min(127, int(ev.get('velocity', 90))))
                if ev.get('ghost') is True or ev_vel <= 45:
                    ghost_set.add(ev_lbl)
                elif ev.get('accent') is True or ev_vel >= 115:
                    accent_set.add(ev_lbl)
            ghost_labels = _sort_labels(ghost_set)
            accent_labels = _sort_labels(accent_set - set(ghost_labels))
            src_time = next(
                (
                    float(ev['source_time_seconds'])
                    for ev in group
                    if ev.get('source_time_seconds') is not None
                ),
                None,
            )
            vel = max(1, min(127, int(group[0].get('velocity', 90))))
            col: dict[str, Any] = {
                'id': f'm-{idx}-{tk}',
                'bar_tick': tk,
                'labels': labels,
                'flam': flam,
                'velocity': vel,
                'origin': 'model',
                'source_time_seconds': src_time,
                'grid_time_seconds': _grid_time_for_tick(
                    {'start_seconds': start_sec, 'end_seconds': end_sec, 'duration_ticks': dur}, tk
                ),
            }
            if ghost_labels:
                col['ghost_labels'] = ghost_labels
            if accent_labels:
                col['accent_labels'] = accent_labels
            cols.append(col)

        bars_out.append({
            'bar_index': idx,
            'bar_number': int(bar.get('bar_index', idx)) + 1,
            'start_tick': start_tick,
            'duration_ticks': dur,
            'numerator': num,
            'denominator': den,
            'start_seconds': None if start_sec is None else float(start_sec),
            'end_seconds': None if end_sec is None else float(end_sec),
            'subdivision': _infer_subdivision([c['bar_tick'] for c in cols]),
            'events': cols,
        })
    return bars_out


def _normalize_event_modifier_maps(
    ev: dict[str, Any],
    lbl_set: set[str],
) -> tuple[dict[str, str], dict[str, list[str]], dict[str, int]]:
    trem_out: dict[str, str] = {}
    raw_trem = ev.get('tremolo_labels')
    if isinstance(raw_trem, dict):
        for k, v in raw_trem.items():
            lbl = _REVISE_LABEL_ALIASES.get(str(k or ''), str(k or ''))
            val = str(v or '').strip()
            if lbl in lbl_set and val in _VALID_TREMOLO_MARKS:
                trem_out[lbl] = val

    art_out: dict[str, list[str]] = {}
    raw_arts = ev.get('articulation_labels')
    if isinstance(raw_arts, dict):
        for k, vals in raw_arts.items():
            lbl = _REVISE_LABEL_ALIASES.get(str(k or ''), str(k or ''))
            if lbl not in lbl_set or not isinstance(vals, (list, tuple)):
                continue
            cleaned: list[str] = []
            for a in vals:
                at = str(a or '').strip()
                if at in _VALID_ARTICULATION_MARKS and at not in cleaned:
                    cleaned.append(at)
            if cleaned:
                art_out[lbl] = cleaned

    grace_out: dict[str, int] = {}
    raw_grace = ev.get('grace_labels')
    if isinstance(raw_grace, dict):
        for k, v in raw_grace.items():
            lbl = _REVISE_LABEL_ALIASES.get(str(k or ''), str(k or ''))
            if lbl not in lbl_set or isinstance(v, bool):
                continue
            try:
                gc = int(v)
            except (TypeError, ValueError):
                continue
            if gc in (1, 2):
                grace_out[lbl] = gc

    return trem_out, art_out, grace_out


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if bool(np.isfinite(fv)) else None


def _normalize_alignment_fields(ev: dict[str, Any], lbl_set: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tier_raw = ev.get('alignment_tier')
    align_tier = str(tier_raw) if tier_raw in _VALID_ALIGNMENT_TIERS else None
    if align_tier is not None:
        out['alignment_tier'] = align_tier

    aligned_t = _finite_float_or_none(ev.get('aligned_time_seconds'))
    if aligned_t is not None and aligned_t >= 0.0:
        out['aligned_time_seconds'] = round(aligned_t, 6)
    elif 'aligned_time_seconds' in ev and align_tier == 'tier3_ignore':
        out['aligned_time_seconds'] = None

    conf = _finite_float_or_none(ev.get('alignment_confidence'))
    if conf is not None:
        out['alignment_confidence'] = round(max(0.0, min(1.0, conf)), 4)

    delta_ms = _finite_float_or_none(ev.get('alignment_delta_ms'))
    if delta_ms is not None:
        out['alignment_delta_ms'] = round(delta_ms, 2)
    elif 'alignment_delta_ms' in ev and align_tier == 'tier3_ignore':
        out['alignment_delta_ms'] = None

    raw_comp = ev.get('tremolo_companion')
    if isinstance(raw_comp, dict):
        comp_lbls = [lbl for lbl in _sort_labels(raw_comp.get('labels') or ()) if lbl in lbl_set]
        comp_tier_raw = raw_comp.get('alignment_tier')
        comp_tier = (
            str(comp_tier_raw) if comp_tier_raw in _VALID_ALIGNMENT_TIERS else 'tier3_ignore'
        )
        comp_t = _finite_float_or_none(raw_comp.get('time_seconds'))
        comp_conf = _finite_float_or_none(raw_comp.get('confidence'))
        if comp_lbls:
            out['tremolo_companion'] = {
                'time_seconds': (
                    round(comp_t, 6) if (comp_t is not None and comp_t >= 0.0) else None
                ),
                'labels': comp_lbls,
                'alignment_tier': comp_tier,
                'confidence': round(max(0.0, min(1.0, comp_conf)), 4)
                if comp_conf is not None
                else 0.0,
            }

    raw_fcomp = ev.get('flam_companion')
    if isinstance(raw_fcomp, dict):
        fcomp_lbls = [lbl for lbl in _sort_labels(raw_fcomp.get('labels') or ()) if lbl in lbl_set]
        fcomp_tier_raw = raw_fcomp.get('alignment_tier')
        fcomp_tier = (
            str(fcomp_tier_raw) if fcomp_tier_raw in _VALID_ALIGNMENT_TIERS else 'tier3_ignore'
        )
        fcomp_t = _finite_float_or_none(raw_fcomp.get('time_seconds'))
        fcomp_conf = _finite_float_or_none(raw_fcomp.get('confidence'))
        fcomp_off = _finite_float_or_none(raw_fcomp.get('offset_ms'))
        if fcomp_lbls:
            out['flam_companion'] = {
                'time_seconds': (
                    round(fcomp_t, 6) if (fcomp_t is not None and fcomp_t >= 0.0) else None
                ),
                'labels': fcomp_lbls,
                'alignment_tier': fcomp_tier,
                'confidence': round(max(0.0, min(1.0, fcomp_conf)), 4)
                if fcomp_conf is not None
                else 0.0,
                'offset_ms': round(fcomp_off, 2) if fcomp_off is not None else None,
            }
    return out


def validate_and_normalize_bars(
    raw_bars: Any, original_bars: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Validate client-submitted bars against exact timing/metrics of `original_bars`."""
    if not isinstance(raw_bars, list) or len(raw_bars) != len(original_bars):
        raise ValueError(f'expected {len(original_bars)} bars')

    orig_lookup: dict[str, dict[str, Any]] = {
        ev['id']: ev for bar in original_bars for ev in bar['events']
    }
    normalized: list[dict[str, Any]] = []
    for idx, (orig, client) in enumerate(zip(original_bars, raw_bars, strict=True)):
        if not isinstance(client, dict):
            raise ValueError(f'invalid bar payload at index {idx}')
        dur = int(orig['duration_ticks'])
        subdiv = int(client.get('subdivision', orig['subdivision']))
        if subdiv not in (12, 16, 24, 32):
            subdiv = 16
        raw_events = client.get('events') or []
        if not isinstance(raw_events, list):
            raise ValueError(f'invalid events list at bar {idx}')

        s0 = orig.get('start_seconds')
        s1 = orig.get('end_seconds')
        bar_dur_sec = (float(s1) - float(s0)) if (s0 is not None and s1 is not None) else 0.0
        den = max(1, int(orig.get('denominator', 4)))
        beat_ticks = float(orig.get('beat_ticks') or max(1.0, TPQ * 4.0 / den))
        beat_sec = (bar_dur_sec * (beat_ticks / dur)) if (bar_dur_sec > 0 and dur > 0) else 0.5
        drift_limit = max(0.12, 0.35 * beat_sec)

        seen_ticks: dict[int, dict[str, Any]] = {}
        for ev in raw_events:
            if not isinstance(ev, dict):
                continue
            tk = int(ev.get('bar_tick', 0))
            if tk < 0 or tk >= dur:
                raise ValueError(f'bar_tick {tk} out of range [0, {dur}) in bar {idx}')
            labels = _sort_labels(ev.get('labels') or ())
            if not labels:
                continue
            ev_id = str(ev.get('id') or f'h-{idx}-{tk}')[:120]
            orig_ev = orig_lookup.get(ev_id)
            origin = 'model' if orig_ev is not None else 'human'
            src_time = orig_ev['source_time_seconds'] if orig_ev is not None else None
            if orig_ev is None and ev.get('alignment_tier') == 'tier1_recovered':
                recov_t = _finite_float_or_none(ev.get('source_time_seconds'))
                if recov_t is not None and recov_t >= 0.0:
                    origin = 'model'
                    src_time = round(recov_t, 6)
            grid_t = _grid_time_for_tick(orig, tk)
            if src_time is not None and grid_t is not None and abs(src_time - grid_t) > drift_limit:
                src_time = None
            vel = max(1, min(127, int(ev.get('velocity', 100 if origin == 'human' else 90))))
            flam = bool(ev.get('flam', False)) and any(
                EXTENDED_PERCUSSION_KIT.instruments[lbl].allow_flam for lbl in labels
            )
            lbl_set = set(labels)
            ghost_list = [
                lbl
                for lbl in _sort_labels(ev.get('ghost_labels') or ())
                if lbl in lbl_set
            ]
            ghost_set = set(ghost_list)
            accent_list = [
                lbl
                for lbl in _sort_labels(ev.get('accent_labels') or ())
                if lbl in lbl_set and lbl not in ghost_set
            ]
            trem_map, art_map, grace_map = _normalize_event_modifier_maps(ev, lbl_set)
            align_fields = _normalize_alignment_fields(ev, lbl_set)
            col: dict[str, Any] = {
                'id': ev_id,
                'bar_tick': tk,
                'labels': labels,
                'flam': flam,
                'velocity': vel,
                'origin': origin,
                'source_time_seconds': src_time,
                'grid_time_seconds': grid_t,
            }
            if ghost_list:
                col['ghost_labels'] = ghost_list
            if accent_list:
                col['accent_labels'] = accent_list
            if trem_map:
                col['tremolo_labels'] = trem_map
            if art_map:
                col['articulation_labels'] = art_map
            if grace_map:
                col['grace_labels'] = grace_map
            col.update(align_fields)
            if tk in seen_ticks:
                prev_col = seen_ticks[tk]
                if src_time is not None and prev_col.get('source_time_seconds') is None:
                    prev_col['source_time_seconds'] = src_time
                    prev_col['origin'] = 'model'
                merged = _sort_labels([*prev_col['labels'], *labels])
                merged_set = set(merged)
                merged_ghosts = [
                    lbl
                    for lbl in _sort_labels([
                        *(prev_col.get('ghost_labels') or ()),
                        *ghost_list,
                    ])
                    if lbl in merged_set
                ]
                merged_ghost_set = set(merged_ghosts)
                merged_accents = [
                    lbl
                    for lbl in _sort_labels([
                        *(prev_col.get('accent_labels') or ()),
                        *accent_list,
                    ])
                    if lbl in merged_set and lbl not in merged_ghost_set
                ]
                prev_col['labels'] = merged
                prev_col['flam'] = prev_col['flam'] or flam
                if merged_ghosts:
                    prev_col['ghost_labels'] = merged_ghosts
                else:
                    prev_col.pop('ghost_labels', None)
                if merged_accents:
                    prev_col['accent_labels'] = merged_accents
                else:
                    prev_col.pop('accent_labels', None)
                merged_trem = {
                    k: v
                    for k, v in {**(prev_col.get('tremolo_labels') or {}), **trem_map}.items()
                    if k in merged_set
                }
                if merged_trem:
                    prev_col['tremolo_labels'] = merged_trem
                else:
                    prev_col.pop('tremolo_labels', None)
                merged_art: dict[str, list[str]] = {}
                for src_map in (prev_col.get('articulation_labels') or {}, art_map):
                    for lbl, a_list in src_map.items():
                        if lbl not in merged_set:
                            continue
                        dst_list = merged_art.setdefault(lbl, [])
                        for a in a_list:
                            if a not in dst_list:
                                dst_list.append(a)
                if merged_art:
                    prev_col['articulation_labels'] = merged_art
                else:
                    prev_col.pop('articulation_labels', None)
                merged_grace: dict[str, int] = {}
                for src_map in (prev_col.get('grace_labels') or {}, grace_map):
                    for lbl, gc in src_map.items():
                        if lbl in merged_set:
                            merged_grace[lbl] = max(merged_grace.get(lbl, 0), int(gc))
                if merged_grace:
                    prev_col['grace_labels'] = merged_grace
                else:
                    prev_col.pop('grace_labels', None)
                prev_tier = str(prev_col.get('alignment_tier') or '')
                cur_tier = str(align_fields.get('alignment_tier') or '')
                if cur_tier and (
                    not prev_tier
                    or _TIER_PRIORITY.get(cur_tier, 99) < _TIER_PRIORITY.get(prev_tier, 99)
                ):
                    for ak in (
                        'aligned_time_seconds',
                        'alignment_tier',
                        'alignment_confidence',
                        'alignment_delta_ms',
                    ):
                        if ak in align_fields:
                            prev_col[ak] = align_fields[ak]
                        else:
                            prev_col.pop(ak, None)
                if 'tremolo_companion' in align_fields:
                    comp_keep = dict(align_fields['tremolo_companion'])
                    comp_keep['labels'] = [lbl for lbl in comp_keep['labels'] if lbl in merged_set]
                    if comp_keep['labels']:
                        prev_col['tremolo_companion'] = comp_keep
                elif isinstance(prev_col.get('tremolo_companion'), dict):
                    comp_keep = dict(prev_col['tremolo_companion'])
                    comp_keep['labels'] = [lbl for lbl in comp_keep['labels'] if lbl in merged_set]
                    if comp_keep['labels']:
                        prev_col['tremolo_companion'] = comp_keep
                    else:
                        prev_col.pop('tremolo_companion', None)
                if 'flam_companion' in align_fields:
                    fcomp_keep = dict(align_fields['flam_companion'])
                    fcomp_keep['labels'] = [
                        lbl for lbl in fcomp_keep['labels'] if lbl in merged_set
                    ]
                    if fcomp_keep['labels']:
                        prev_col['flam_companion'] = fcomp_keep
                elif isinstance(prev_col.get('flam_companion'), dict):
                    fcomp_keep = dict(prev_col['flam_companion'])
                    fcomp_keep['labels'] = [
                        lbl for lbl in fcomp_keep['labels'] if lbl in merged_set
                    ]
                    if fcomp_keep['labels']:
                        prev_col['flam_companion'] = fcomp_keep
                    else:
                        prev_col.pop('flam_companion', None)
            else:
                seen_ticks[tk] = col

        cols = [seen_ticks[tk] for tk in sorted(seen_ticks)]
        normalized.append({
            **orig,
            'subdivision': subdiv,
            'events': cols,
        })
    return normalized


def normalize_system_breaks(
    raw_breaks: Any, n_bars: int
) -> list[int] | None:
    if raw_breaks is None:
        return None
    if not isinstance(raw_breaks, list):
        raise ValueError('system_breaks must be a list or null')
    cleaned = sorted({int(x) for x in raw_breaks if 0 < int(x) < n_bars})
    return cleaned


def compute_revision_diff(
    original_bars: Sequence[dict[str, Any]],
    revised_bars: Sequence[dict[str, Any]],
    auto_breaks: Sequence[int],
    system_breaks: Sequence[int] | None,
    *,
    meta_changed: bool = False,
) -> dict[str, Any]:
    orig_map = {
        ev['id']: (int(bar['bar_index']), ev) for bar in original_bars for ev in bar['events']
    }
    cur_map = {
        ev['id']: (int(bar['bar_index']), ev) for bar in revised_bars for ev in bar['events']
    }

    deleted = sum(1 for eid in orig_map if eid not in cur_map)
    added = sum(1 for eid in cur_map if eid not in orig_map)
    modified = 0
    for eid, (orig_bar_idx, orig) in orig_map.items():
        cur_item = cur_map.get(eid)
        if cur_item is None:
            continue
        cur_bar_idx, cur = cur_item
        if (
            cur_bar_idx != orig_bar_idx
            or cur['bar_tick'] != orig['bar_tick']
            or cur['labels'] != orig['labels']
            or bool(cur['flam']) != bool(orig['flam'])
            or list(cur.get('ghost_labels') or ()) != list(orig.get('ghost_labels') or ())
            or list(cur.get('accent_labels') or ()) != list(orig.get('accent_labels') or ())
        ):
            modified += 1

    layout_changed = system_breaks is not None and list(system_breaks) != list(auto_breaks)
    return {
        'modified': modified,
        'added': added,
        'deleted': deleted,
        'layout_changed': layout_changed,
        'meta_changed': bool(meta_changed),
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def _clean_header_text(raw: Any, *, max_len: int = 160) -> str:
    if raw is None:
        return ''
    return ' '.join(str(raw).split())[:max_len]


def _resolve_header_meta(
    raw_doc: dict[str, Any],
    draft: dict[str, Any] | None,
    *,
    fallback_title: str | None = None,
    fallback_byline: str | None = None,
) -> tuple[str, str, str, str]:
    meta = raw_doc.get('revision_meta') or {}
    orig_title = (
        _clean_header_text(meta.get('title') or fallback_title or raw_doc.get('title'))
        or 'Untitled'
    )
    raw_orig_byline = meta.get('byline') if meta.get('byline') is not None else fallback_byline
    orig_byline = _clean_header_text(raw_orig_byline)

    draft_title = _clean_header_text((draft or {}).get('title'))
    active_title = draft_title or orig_title

    if draft is not None and isinstance(draft.get('byline'), str):
        active_byline = _clean_header_text(draft.get('byline'))
    else:
        active_byline = orig_byline
    return orig_title, orig_byline, active_title, active_byline


def active_header_meta(
    cache_dir: Path,
    *,
    fallback_title: str | None = None,
    fallback_byline: str | None = None,
) -> tuple[str, str]:
    """Return `(active_title, active_byline)` merging `raw_prediction.json` and `draft.json`."""
    raw_doc = _read_json(cache_dir / 'raw_prediction.json')
    draft_path = cache_dir / 'draft.json'
    draft = _read_json(draft_path) if draft_path.is_file() else None
    _, _, active_title, active_byline = _resolve_header_meta(
        raw_doc,
        draft,
        fallback_title=fallback_title,
        fallback_byline=fallback_byline,
    )
    return active_title, active_byline


def load_revision_state(
    cache_dir: Path,
    job_meta: dict[str, Any],
    *,
    offline: bool = False,
    allow_url_downloads: bool = False,
    hosted: bool = False,
) -> dict[str, Any]:
    """Load merged initial prediction + draft state + MuseScore SVG layout for `/revise/<id>`."""
    from autodrum.dynamic_video import resolve_video_capabilities
    raw_doc = _read_json(cache_dir / 'raw_prediction.json')
    meta = raw_doc.get('revision_meta') or {}
    original_bars = initial_bars_from_prediction(raw_doc)
    auto_breaks = list(meta.get('auto_system_breaks') or [])

    draft_path = cache_dir / 'draft.json'
    draft = _read_json(draft_path) if draft_path.is_file() else None
    if draft is not None:
        bars = validate_and_normalize_bars(draft.get('bars'), original_bars)
        system_breaks = normalize_system_breaks(draft.get('system_breaks'), len(bars))
        layout_approved = bool(draft.get('layout_approved', False))
        updated_at = draft.get('updated_at')
    else:
        bars = original_bars
        system_breaks = None
        layout_approved = False
        updated_at = None

    orig_title, orig_byline, title, byline = _resolve_header_meta(
        raw_doc,
        draft,
        fallback_title=job_meta.get('title') or job_meta.get('name'),
        fallback_byline=job_meta.get('byline'),
    )
    render_info = render_revision_preview(
        cache_dir,
        name=str(job_meta.get('name') or title),
        title=title,
        byline=byline or None,
        offline=offline,
    )

    meta_changed = (title != orig_title) or (byline != orig_byline)
    diff = compute_revision_diff(
        original_bars,
        bars,
        auto_breaks,
        system_breaks,
        meta_changed=meta_changed,
    )
    has_mix = (cache_dir / 'mix.mp3').is_file()
    has_drums = (cache_dir / 'drums.mp3').is_file()
    video = resolve_video_capabilities(
        cache_dir,
        source_url=job_meta.get('source_url'),
        allow_url_downloads=allow_url_downloads,
        offline=offline,
        allow_external_path=not hosted,
    )

    return {
        'job_id': job_meta.get('id'),
        'name': job_meta.get('name'),
        'title': title,
        'byline': byline,
        'original_title': orig_title,
        'original_byline': orig_byline,
        'source_url': job_meta.get('source_url') or '',
        'kind': meta.get('kind') or job_meta.get('kind') or 'song',
        'purposes': list(job_meta.get('purposes') or ('read',)),
        'out_dir': str(job_meta.get('out_dir') or ''),
        'bpm': meta.get('bpm', 120.0),
        'numerator': meta.get('numerator', 4),
        'denominator': meta.get('denominator', 4),
        'duration_seconds': meta.get('duration_seconds', 0.0),
        'audio': {'mix': has_mix, 'drums': has_drums},
        'video': video,
        'kit': KIT_META,
        'mutex_groups': [list(g) for g in MUTEX_GROUPS],
        'auto_system_breaks': auto_breaks,
        'system_breaks': system_breaks,
        'bars': bars,
        'original_bars': original_bars,
        'diff': diff,
        'layout_approved': layout_approved,
        'updated_at': updated_at,
        'revision': job_meta.get('revision') or {},
        'render': render_info,
        'contrib_endpoint': active_contrib_endpoint(),
    }


def save_revision_draft(
    cache_dir: Path,
    payload: dict[str, Any],
    *,
    fallback_title: str | None = None,
    fallback_byline: str | None = None,
) -> tuple[dict[str, Any], float]:
    """Validate and atomically persist `draft.json`, returning `(diff, updated_at)`."""
    raw_doc = _read_json(cache_dir / 'raw_prediction.json')
    meta = raw_doc.get('revision_meta') or {}
    original_bars = initial_bars_from_prediction(raw_doc)
    auto_breaks = list(meta.get('auto_system_breaks') or [])

    draft_path = cache_dir / 'draft.json'
    prev_draft = _read_json(draft_path) if draft_path.is_file() else {}

    if 'bars' in payload:
        bars = validate_and_normalize_bars(payload['bars'], original_bars)
    elif prev_draft.get('bars') is not None:
        bars = validate_and_normalize_bars(prev_draft.get('bars'), original_bars)
    else:
        bars = copy.deepcopy(original_bars)
    raw_breaks = (
        payload['system_breaks'] if 'system_breaks' in payload else prev_draft.get('system_breaks')
    )
    system_breaks = normalize_system_breaks(raw_breaks, len(bars))
    if 'layout_approved' in payload:
        layout_approved = bool(payload.get('layout_approved'))
    else:
        layout_approved = bool(prev_draft.get('layout_approved', False))

    if 'title' in payload:
        draft_title: str | None = _clean_header_text(payload.get('title')) or None
    else:
        draft_title = _clean_header_text(prev_draft.get('title')) or None

    if 'byline' in payload:
        raw_b = payload.get('byline')
        draft_byline: str | None = None if raw_b is None else _clean_header_text(raw_b)
    elif isinstance(prev_draft.get('byline'), str):
        draft_byline = _clean_header_text(prev_draft.get('byline'))
    else:
        draft_byline = None

    draft_doc = {
        'schema_version': 1,
        'updated_at': time.time(),
        'title': draft_title,
        'byline': draft_byline,
        'system_breaks': system_breaks,
        'layout_approved': layout_approved,
        'bars': bars,
    }
    orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
        raw_doc,
        draft_doc,
        fallback_title=fallback_title,
        fallback_byline=fallback_byline,
    )
    meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
    diff = compute_revision_diff(
        original_bars,
        bars,
        auto_breaks,
        system_breaks,
        meta_changed=meta_changed,
    )

    atomic_write_json(draft_path, draft_doc)
    return diff, float(draft_doc['updated_at'])


def _to_score_bars(bars: Sequence[dict[str, Any]]) -> list[ScoreBar]:
    out: list[ScoreBar] = []
    for idx, bar in enumerate(bars):
        notes: list[ScoreNote] = []
        for col in bar['events']:
            tk = int(col['bar_tick'])
            vel = int(col.get('velocity', 90))
            flam = bool(col.get('flam', False))
            ghost_set = set(col.get('ghost_labels') or ())
            accent_set = set(col.get('accent_labels') or ())
            flam_applied = False
            for lbl in col['labels']:
                spec = EXTENDED_PERCUSSION_KIT.instruments.get(lbl)
                if spec is None:
                    continue
                use_flam = False
                if flam and spec.allow_flam and not flam_applied:
                    use_flam = True
                    flam_applied = True
                note_vel = (
                    GHOST_VELOCITY
                    if lbl in ghost_set
                    else (ACCENT_VELOCITY if lbl in accent_set else vel)
                )
                notes.append(
                    ScoreNote(
                        bar_tick=tk,
                        label=lbl,
                        duration_ticks=120,
                        velocity=note_vel,
                        flam=use_flam,
                        note_id=col['id'],
                    )
                )
        out.append(
            ScoreBar(
                bar_number=int(bar.get('bar_number', idx + 1)),
                start_tick=int(bar['start_tick']),
                duration_ticks=int(bar['duration_ticks']),
                numerator=int(bar['numerator']),
                denominator=int(bar['denominator']),
                notes=tuple(notes),
                start_seconds=bar.get('start_seconds'),
                end_seconds=bar.get('end_seconds'),
            )
        )
    return out


def _engrave_config(system_breaks: Sequence[int] | None) -> EngraveConfig:
    if system_breaks is not None:
        return EngraveConfig(system_breaks=tuple(int(i) for i in system_breaks))
    return EngraveConfig()


def _load_active_revision(
    cache_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any] | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[int],
    list[int] | None,
    SwingSpec,
]:
    raw_doc = _read_json(cache_dir / 'raw_prediction.json')
    meta = raw_doc.get('revision_meta') or {}
    original_bars = initial_bars_from_prediction(raw_doc)
    _, swing = _extract_source_score_bars(raw_doc)
    auto_breaks = list(meta.get('auto_system_breaks') or [])

    draft_path = cache_dir / 'draft.json'
    draft = _read_json(draft_path) if draft_path.is_file() else None
    if draft is not None:
        bars = validate_and_normalize_bars(draft.get('bars'), original_bars)
        system_breaks = normalize_system_breaks(draft.get('system_breaks'), len(bars))
    else:
        bars = original_bars
        system_breaks = None
    return raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, swing


_HEX_VERSION_RE = re.compile(r'^[0-9a-f]{8,64}$')
_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_WIDTH_MM_RE = re.compile(r'width="([\d.]+)mm"')
_PATH_TOKEN_RE = re.compile(r'[A-Za-z]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?')


def _svg_path_bbox(d: str) -> tuple[float, float, float, float] | None:
    tokens = _PATH_TOKEN_RE.findall(d)
    if not tokens:
        return None
    xs: list[float] = []
    ys: list[float] = []
    cur_x = 0.0
    cur_y = 0.0
    cmd = ''
    idx = 0

    def _num(i: int) -> float:
        return float(tokens[i])

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            continue
        if cmd in ('H', 'h'):
            val = _num(idx)
            cur_x = val if cmd == 'H' else cur_x + val
            xs.append(cur_x)
            ys.append(cur_y)
            idx += 1
        elif cmd in ('V', 'v'):
            val = _num(idx)
            cur_y = val if cmd == 'V' else cur_y + val
            xs.append(cur_x)
            ys.append(cur_y)
            idx += 1
        elif cmd in ('C', 'c') and idx + 5 < len(tokens):
            base_x = 0.0 if cmd == 'C' else cur_x
            base_y = 0.0 if cmd == 'C' else cur_y
            for off in (0, 2, 4):
                xs.append(base_x + _num(idx + off))
                ys.append(base_y + _num(idx + off + 1))
            cur_x = xs[-1]
            cur_y = ys[-1]
            idx += 6
        elif cmd in ('Q', 'q', 'S', 's') and idx + 3 < len(tokens):
            base_x = 0.0 if cmd.isupper() else cur_x
            base_y = 0.0 if cmd.isupper() else cur_y
            for off in (0, 2):
                xs.append(base_x + _num(idx + off))
                ys.append(base_y + _num(idx + off + 1))
            cur_x = xs[-1]
            cur_y = ys[-1]
            idx += 4
        elif idx + 1 < len(tokens) and not tokens[idx + 1].isalpha():
            base_x = 0.0 if cmd.isupper() else cur_x
            base_y = 0.0 if cmd.isupper() else cur_y
            cur_x = base_x + _num(idx)
            cur_y = base_y + _num(idx + 1)
            xs.append(cur_x)
            ys.append(cur_y)
            if cmd == 'M':
                cmd = 'L'
            elif cmd == 'm':
                cmd = 'l'
            idx += 2
        else:
            idx += 1

    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _parse_svg_header_boxes(
    svg_path: Path,
    vb_w: float,
    vb_h: float,
    first_measure_y: float | None,
) -> dict[str, Any]:
    title_boxes: list[tuple[float, float, float, float]] = []
    byline_boxes: list[tuple[float, float, float, float]] = []
    y_cap = vb_h * 0.122
    if first_measure_y is not None:
        y_cap = min(y_cap, first_measure_y - vb_h * 0.015)

    try:
        root = ET.parse(svg_path).getroot()
    except ET.ParseError:
        root = None

    if root is not None:
        for el in root.iter():
            if el.attrib.get('class') != 'Text':
                continue
            d = el.attrib.get('d')
            if not d:
                continue
            box = _svg_path_bbox(d)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            cy = (y0 + y1) * 0.5
            if cy <= 0 or cy >= y_cap:
                continue
            if cy < vb_h * 0.092:
                title_boxes.append(box)
            elif x1 > vb_w * 0.45:
                byline_boxes.append(box)

    if title_boxes:
        tx0 = min(b[0] for b in title_boxes)
        ty0 = min(b[1] for b in title_boxes)
        tx1 = max(b[2] for b in title_boxes)
        ty1 = max(b[3] for b in title_boxes)
        pad_x = vb_w * 0.024
        half_w = max(vb_w * 0.22, abs(tx1 - vb_w * 0.5) + pad_x, abs(vb_w * 0.5 - tx0) + pad_x)
        half_w = min(half_w, vb_w * 0.44)
        title_box = {
            'x': round(vb_w * 0.5 - half_w, 2),
            'y': round(max(vb_h * 0.02, ty0 - vb_h * 0.008), 2),
            'w': round(half_w * 2.0, 2),
            'h': round(max(vb_h * 0.038, (ty1 - ty0) + vb_h * 0.016), 2),
        }
    else:
        title_box = {
            'x': round(vb_w * 0.26, 2),
            'y': round(vb_h * 0.044, 2),
            'w': round(vb_w * 0.48, 2),
            'h': round(vb_h * 0.038, 2),
        }

    right_anchor = vb_w * 0.929
    if byline_boxes:
        bx0 = min(b[0] for b in byline_boxes)
        by0 = min(b[1] for b in byline_boxes)
        bx1 = max(b[2] for b in byline_boxes)
        by1 = max(b[3] for b in byline_boxes)
        rx = min(vb_w * 0.955, max(right_anchor, bx1 + vb_w * 0.014))
        lx = max(vb_w * 0.07, min(bx0 - vb_w * 0.018, rx - vb_w * 0.20))
        byline_box = {
            'x': round(lx, 2),
            'y': round(min(by0 - vb_h * 0.005, vb_h * 0.095), 2),
            'w': round(rx - lx, 2),
            'h': round(max(vb_h * 0.022, (by1 - by0) + vb_h * 0.010), 2),
        }
    else:
        w_def = vb_w * 0.20
        byline_box = {
            'x': round(right_anchor - w_def, 2),
            'y': round(vb_h * 0.095, 2),
            'w': round(w_def, 2),
            'h': round(vb_h * 0.022, 2),
        }

    return {'page': 1, 'title': title_box, 'byline': byline_box}


def _parse_svg_page_info(
    svg_path: Path, page_num: int, *, mpos_dpi: float = 1200.0
) -> dict[str, Any]:
    with svg_path.open('r', encoding='utf-8', errors='replace') as fh:
        head = fh.read(4096)
    vb_w = 9921.26
    vb_h = 14031.5
    vb_match = _VIEWBOX_RE.search(head)
    if vb_match:
        nums = vb_match.group(1).replace(',', ' ').split()
        if len(nums) == 4:
            vb_w = float(nums[2])
            vb_h = float(nums[3])
    dpi_units = 12.0 * float(mpos_dpi)
    mm_match = _WIDTH_MM_RE.search(head)
    if mm_match and float(mm_match.group(1)) > 0:
        w_mm = float(mm_match.group(1))
        scale = vb_w / (w_mm / 25.4 * dpi_units)
    else:
        scale = vb_w / (210.0 / 25.4 * dpi_units)
    return {
        'page': page_num,
        'file': svg_path.name,
        'width': round(vb_w, 2),
        'height': round(vb_h, 2),
        'scale': scale,
    }


def _parse_pos_xml(path: Path) -> list[dict[str, float | int]]:
    root = ET.parse(path).getroot()
    elements: dict[str, dict[str, float | int]] = {}
    for el in root.findall('./elements/element'):
        el_id = el.attrib.get('id')
        if el_id is None:
            continue
        elements[el_id] = {
            'x': float(el.attrib.get('x', 0.0)),
            'y': float(el.attrib.get('y', 0.0)),
            'sx': float(el.attrib.get('sx', 0.0)),
            'sy': float(el.attrib.get('sy', 0.0)),
            'page': int(float(el.attrib.get('page', 0))),
        }
    items: list[dict[str, float | int]] = []
    for ev in root.findall('./events/event'):
        el_id = ev.attrib.get('elid')
        if el_id is None or el_id not in elements:
            continue
        info = elements[el_id]
        items.append(
            {
                **info,
                'pos_ms': float(ev.attrib.get('position', 0.0)),
            }
        )
    return items


def _nominal_bar_starts(bars: Sequence[dict[str, Any]], bpm: float) -> tuple[list[float], float]:
    eff_bpm = float(f'{max(20.0, float(bpm)):.3f}')
    ms_per_tick = 60000.0 / (eff_bpm * TPQ)
    starts: list[float] = [0.0]
    acc = 0.0
    for bar in bars:
        acc += float(bar['duration_ticks']) * ms_per_tick
        starts.append(acc)
    return starts, ms_per_tick


def _nearest_nom_bar(pos_ms: float, nom_bar_starts: Sequence[float]) -> int:
    if not nom_bar_starts:
        return 0
    return min(range(len(nom_bar_starts)), key=lambda i: abs(nom_bar_starts[i] - pos_ms))


def _snap_bar_tick(
    raw_tick: float,
    duration_ticks: int,
    bar_events: Sequence[dict[str, Any]],
) -> int:
    if bar_events:
        closest = min(
            (int(ev['bar_tick']) for ev in bar_events),
            key=lambda tk: abs(tk - raw_tick),
        )
        if abs(closest - raw_tick) <= 30.0:
            return max(0, min(max(0, duration_ticks - 1), closest))
    snapped = int(round(raw_tick / 20.0) * 20)
    return max(0, min(max(0, duration_ticks - 1), snapped))


def parse_musescore_layout(
    svg_paths: Sequence[Path],
    mpos_path: Path,
    spos_path: Path,
    bars: Sequence[dict[str, Any]],
    bpm: float,
    *,
    mpos_dpi: float = 1200.0,
) -> dict[str, Any]:
    """Build exact SVG page dimensions, bar hit rects (`mpos`), and segment positions (`spos`)."""
    raw_pages = [
        _parse_svg_page_info(Path(p), idx + 1, mpos_dpi=mpos_dpi)
        for idx, p in enumerate(svg_paths)
    ]
    page_by_num = {p['page']: p for p in raw_pages}
    num_bars = len(bars)
    nom_starts, ms_per_tick = _nominal_bar_starts(bars, bpm)

    mpos_items = _parse_pos_xml(mpos_path)
    spos_items = _parse_pos_xml(spos_path)

    measures: list[dict[str, Any]] = []
    for idx, item in enumerate(mpos_items):
        page_num = max(1, min(len(raw_pages), int(item['page']) + 1)) if raw_pages else 1
        scale = float(page_by_num.get(page_num, {}).get('scale', 1.0 / 12.0))
        bar_start = _nearest_nom_bar(float(item['pos_ms']), nom_starts[:num_bars])
        if idx + 1 < len(mpos_items):
            next_bar = _nearest_nom_bar(float(mpos_items[idx + 1]['pos_ms']), nom_starts[:num_bars])
            bar_end = max(bar_start + 1, min(num_bars, next_bar))
        else:
            bar_end = min(num_bars, bar_start + 1)

        nom_s = nom_starts[bar_start]
        nom_e = nom_starts[min(bar_end, len(nom_starts) - 1)]
        x = round(float(item['x']) * scale, 2)
        y = round(float(item['y']) * scale, 2)
        w = round(float(item['sx']) * scale, 2)
        h = round(float(item['sy']) * scale, 2)
        measures.append(
            {
                'id': idx,
                'page': page_num,
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'bar_start': bar_start,
                'bar_end': bar_end,
                'is_multirest': (bar_end - bar_start) > 1,
                'segments': [],
                '_nom_start': nom_s,
                '_nom_end': nom_e,
                '_seen_ticks': set(),
            }
        )

    for seg in spos_items:
        if not measures:
            break
        page_num = max(1, min(len(raw_pages), int(seg['page']) + 1)) if raw_pages else 1
        scale = float(page_by_num.get(page_num, {}).get('scale', 1.0 / 12.0))
        sx = float(seg['x']) * scale
        pos_ms = float(seg['pos_ms'])

        target: dict[str, Any] | None = None
        for m in measures:
            if m['page'] == page_num and (m['_nom_start'] - 2.0 <= pos_ms < m['_nom_end'] - 2.0):
                target = m
                break
        if target is None:
            on_page = [m for m in measures if m['page'] == page_num]
            pool = on_page or measures
            target = min(
                pool,
                key=lambda m: (
                    0 if m['x'] - 25.0 <= sx <= m['x'] + m['w'] + 25.0 else 1,
                    abs((m['_nom_start'] + m['_nom_end']) * 0.5 - pos_ms),
                ),
            )
        if target['is_multirest']:
            continue

        b_idx = target['bar_start']
        bar = bars[b_idx]
        dur_ticks = max(1, int(bar['duration_ticks']))
        raw_tick = max(0.0, (pos_ms - target['_nom_start']) / ms_per_tick)
        bar_tick = _snap_bar_tick(raw_tick, dur_ticks, bar['events'])
        if bar_tick in target['_seen_ticks']:
            continue
        target['_seen_ticks'].add(bar_tick)
        seg_x = round(max(target['x'], min(target['x'] + target['w'], sx)), 2)
        seg_w = round(max(0.0, float(seg['sx']) * scale), 2)
        target['segments'].append(
            {
                'x': seg_x,
                'w': seg_w,
                'bar_tick': bar_tick,
                'frac': round(bar_tick / dur_ticks, 6),
                'pos_ms': round(pos_ms, 2),
            }
        )

    for m in measures:
        m['segments'].sort(key=lambda s: int(s['bar_tick']))
        m.pop('_nom_start', None)
        m.pop('_nom_end', None)
        m.pop('_seen_ticks', None)

    ordered = sorted(measures, key=lambda m: (m['page'], m['y'], m['x']))
    groups: list[list[dict[str, Any]]] = []
    for m in ordered:
        if (
            groups
            and groups[-1][0]['page'] == m['page']
            and abs(m['y'] - groups[-1][0]['y'])
            <= max(40.0, 0.35 * max(m['h'], groups[-1][0]['h']))
        ):
            groups[-1].append(m)
        else:
            groups.append([m])

    rows: list[dict[str, Any]] = []
    cell_cursor = 0
    for r_idx, grp in enumerate(groups):
        grp_sorted = sorted(grp, key=lambda m: m['x'])
        bar_start = int(grp_sorted[0]['bar_start'])
        bar_end = int(grp_sorted[-1]['bar_end'])
        cell_count = len(grp_sorted)
        rows.append(
            {
                'row_index': r_idx,
                'page': int(grp_sorted[0]['page']),
                'cell_start': cell_cursor,
                'cell_end': cell_cursor + cell_count,
                'bar_start': bar_start,
                'bar_end': bar_end,
                'count': cell_count,
                'bar_count': bar_end - bar_start,
                'y': round(min(float(m['y']) for m in grp_sorted), 2),
                'h': round(max(float(m['h']) for m in grp_sorted), 2),
                'right_x': round(max(float(m['x']) + float(m['w']) for m in grp_sorted), 2),
            }
        )
        cell_cursor += cell_count

    clean_pages = [
        {'page': p['page'], 'file': p['file'], 'width': p['width'], 'height': p['height']}
        for p in raw_pages
    ]
    header = None
    if svg_paths and clean_pages:
        first_p = clean_pages[0]
        first_row_y = next((float(r['y']) for r in rows if int(r['page']) == 1), None)
        header = _parse_svg_header_boxes(
            Path(svg_paths[0]),
            float(first_p['width']),
            float(first_p['height']),
            first_row_y,
        )
    return {
        'pages': clean_pages,
        'measures': ordered,
        'rows': rows,
        'header': header,
    }


def _prune_preview_cache(preview_root: Path, keep_version: str, max_keep: int = 2) -> None:
    if not preview_root.is_dir():
        return
    dirs = [
        p
        for p in preview_root.iterdir()
        if p.is_dir() and not p.name.startswith('.') and p.name != keep_version
    ]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for old in dirs[max(0, max_keep - 1) :]:
        shutil.rmtree(old, ignore_errors=True)


def _musicxml_system_breaks(xml_bytes: bytes) -> list[int]:
    """Extract sorted 0-based system-start bar indices declared in serialized MusicXML."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []
    breaks: list[int] = []
    for measure in root.findall('./part/measure'):
        pr = measure.find('print')
        if pr is None or (
            pr.attrib.get('new-system') != 'yes' and pr.attrib.get('new-page') != 'yes'
        ):
            continue
        raw_num = (measure.attrib.get('number') or '').strip()
        try:
            idx = int(raw_num) - 1
        except ValueError:
            continue
        if idx > 0:
            breaks.append(idx)
    return sorted(set(breaks))


def _layout_matches_system_breaks(
    layout: dict[str, Any], system_breaks: Sequence[int]
) -> bool:
    rows = layout.get('rows') or []
    if not rows:
        return True
    max_bar = max(int(r['bar_end']) for r in rows)
    expected = [int(b) for b in system_breaks if 0 < int(b) < max_bar]
    actual = [int(r['bar_start']) for r in rows[1:]]
    return actual == expected


def render_revision_preview(
    cache_dir: Path,
    *,
    name: str,
    title: str | None,
    byline: str | None,
    offline: bool = False,
) -> dict[str, Any]:
    """Render current revision state with MuseScore 4 to exact SVGs + mpos/spos layout."""
    raw_doc, draft, _orig_bars, bars, _auto_breaks, system_breaks, swing = _load_active_revision(
        cache_dir
    )
    meta = raw_doc.get('revision_meta') or {}
    _, _, active_title, active_byline = _resolve_header_meta(
        raw_doc,
        draft,
        fallback_title=title or name,
        fallback_byline=byline,
    )
    score_bars = _to_score_bars(bars)
    score_meta = ScoreMetadata(
        title=active_title,
        artist=active_byline or None,
        bpm=float(meta.get('bpm', 120.0)),
        numerator=int(meta.get('numerator', 4)),
        denominator=int(meta.get('denominator', 4)),
    )
    cfg = _engrave_config(system_breaks)
    xml_bytes, auto_needs_lock = _build_musicxml_bytes_with_lock_hint(
        score_bars,
        metadata=score_meta,
        swing=swing,
        profile=EXTENDED_PERCUSSION_KIT,
        config=cfg,
    )
    expected_breaks = _musicxml_system_breaks(xml_bytes)
    unlocked_version = hashlib.sha256(xml_bytes + b'\n--svg-preview--').hexdigest()[:16]
    locked_version = hashlib.sha256(xml_bytes + b'\n--svg-preview-locked--').hexdigest()[:16]
    preview_root = cache_dir / 'preview'
    preview_root.mkdir(parents=True, exist_ok=True)

    auto_lock = system_breaks is None and auto_needs_lock
    breaks_sig = '' if system_breaks is None else ','.join(str(b) for b in system_breaks)
    lock_hint_path = preview_root / 'lock_hint.txt'
    hinted_lock = (
        bool(breaks_sig)
        and lock_hint_path.is_file()
        and lock_hint_path.read_text(encoding='utf-8').strip() == breaks_sig
    )
    initial_lock = auto_lock or hinted_lock

    def _try_cached_preview(ver: str) -> dict[str, Any] | None:
        vdir = preview_root / ver
        lpath = vdir / 'layout.json'
        if not lpath.is_file():
            return None
        cached_layout = _read_json(lpath)
        pages = cached_layout.get('pages') or []
        if not pages or not all((vdir / p['file']).is_file() for p in pages):
            return None
        if not _layout_matches_system_breaks(cached_layout, expected_breaks):
            return None
        (preview_root / 'current.txt').write_text(ver, encoding='utf-8')
        return {'version': ver, 'layout': cached_layout}

    if (cached := _try_cached_preview(locked_version)) is not None:
        return cached
    if not initial_lock and (cached := _try_cached_preview(unlocked_version)) is not None:
        return cached

    def _run_preview_pass(target_dir: Path, *, lock_breaks: bool) -> dict[str, Any]:
        xml_path = target_dir / 'score.musicxml'
        xml_path.write_bytes(xml_bytes)
        report = render_mod.render_with_musescore(
            xml_path,
            target_dir,
            formats=('svg', 'mpos', 'spos'),
            export_thumbnail=False,
            allow_download=not offline,
            lock_system_breaks=lock_breaks,
        )
        svg_list = [Path(p) for p in report.pages.get('svg', ())]
        mpos_str = report.outputs.get('mpos')
        spos_str = report.outputs.get('spos')
        if (
            not report.available
            or not svg_list
            or not mpos_str
            or not spos_str
            or not Path(mpos_str).is_file()
            or not Path(spos_str).is_file()
        ):
            reason = (
                report.error or '; '.join(report.warnings) or 'MuseScore SVG/mpos render failed'
            )
            raise RuntimeError(f'MuseScore preview unavailable: {reason}')
        return parse_musescore_layout(
            svg_list,
            Path(mpos_str),
            Path(spos_str),
            bars,
            score_meta.bpm,
        )

    used_lock = initial_lock
    staging = Path(tempfile.mkdtemp(prefix='.render-', dir=preview_root))
    try:
        layout = _run_preview_pass(staging, lock_breaks=initial_lock)
        if not used_lock and not _layout_matches_system_breaks(layout, expected_breaks):
            locked_staging = Path(tempfile.mkdtemp(prefix='.render-lock-', dir=preview_root))
            try:
                layout = _run_preview_pass(locked_staging, lock_breaks=True)
            except Exception:
                shutil.rmtree(locked_staging, ignore_errors=True)
                raise
            shutil.rmtree(staging, ignore_errors=True)
            staging = locked_staging
            used_lock = True
            if breaks_sig:
                lock_hint_path.write_text(breaks_sig, encoding='utf-8')
        elif system_breaks is None or (not hinted_lock and lock_hint_path.is_file()):
            lock_hint_path.unlink(missing_ok=True)
        final_version = locked_version if used_lock else unlocked_version
        ver_dir = preview_root / final_version
        atomic_write_json(staging / 'layout.json', layout)
        if ver_dir.exists():
            shutil.rmtree(ver_dir, ignore_errors=True)
        staging.rename(ver_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    (preview_root / 'current.txt').write_text(final_version, encoding='utf-8')
    _prune_preview_cache(preview_root, final_version, max_keep=2)
    return {'version': final_version, 'layout': layout}


def get_preview_svg_path(
    cache_dir: Path,
    page_num: int,
    version: str | None = None,
) -> Path | None:
    """Resolve the cached MuseScore SVG file for 1-based `page_num` and `version`."""
    preview_root = cache_dir / 'preview'
    ver = (version or '').strip()
    if not ver:
        cur = preview_root / 'current.txt'
        if not cur.is_file():
            return None
        ver = cur.read_text(encoding='utf-8').strip()
    if not _HEX_VERSION_RE.fullmatch(ver):
        return None
    ver_dir = preview_root / ver
    layout_path = ver_dir / 'layout.json'
    if not layout_path.is_file():
        return None
    layout = _read_json(layout_path)
    for p in layout.get('pages') or ():
        if int(p.get('page', -1)) == page_num:
            fname = str(p.get('file') or '')
            if not fname or '/' in fname or '\\' in fname:
                return None
            target = ver_dir / fname
            return target if target.is_file() else None
    return None


def finalize_score_artifacts(
    artifacts: Any,
    wanted: frozenset[str],
    renders: Sequence[str],
) -> tuple[list[Path], str | None, dict[str, Any]]:
    """Keep only user-selected formats from `write_score_bundle` output and build warning/doc."""
    files: list[Path] = []
    warning: str | None = None
    rendered = artifacts.musescore
    render_failed = bool(renders) and (
        rendered is None or not rendered.available or bool(rendered.error)
    )
    keep_xml = 'musicxml' in wanted or render_failed
    score_doc = artifacts.to_dict()
    if keep_xml:
        files.append(artifacts.musicxml)
    else:
        artifacts.musicxml.unlink(missing_ok=True)
        score_doc.pop('musicxml', None)
    if 'mid' in wanted:
        files.append(artifacts.midi)
    else:
        artifacts.midi.unlink(missing_ok=True)
        score_doc.pop('midi', None)
    if artifacts.mxl is not None:
        files.append(artifacts.mxl)
    if rendered is not None and rendered.available:
        files += [Path(p) for fmt, p in rendered.outputs.items() if fmt != 'png']
        files += [Path(p) for p in rendered.pages.get('png', ())]
    if render_failed:
        reason = 'not run' if rendered is None else rendered.error or 'unavailable'
        warning = f'MuseScore rendering failed: {reason}'
        if 'musicxml' not in wanted:
            warning += '; the MusicXML was kept instead'
    return files, warning, score_doc


def re_engrave_revision(
    cache_dir: Path,
    out_dir: Path,
    *,
    name: str,
    purposes: tuple[str, ...],
    title: str | None,
    byline: str | None,
    offline: bool,
    purpose_formats: dict[str, tuple[str, ...]],
    musescore_formats: tuple[str, ...],
    scrub_paths: bool = False,
) -> tuple[list[Path], str | None, dict[str, Any]]:
    """Regenerate PDF/PNG/MusicXML/MSCZ/MIDI in `out_dir` from current revised draft."""
    raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, swing = _load_active_revision(
        cache_dir
    )
    meta = raw_doc.get('revision_meta') or {}
    orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
        raw_doc,
        draft,
        fallback_title=title or name,
        fallback_byline=byline,
    )
    meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
    diff = compute_revision_diff(
        original_bars,
        bars,
        auto_breaks,
        system_breaks,
        meta_changed=meta_changed,
    )

    score_bars = _to_score_bars(bars)
    score_meta = ScoreMetadata(
        title=active_title,
        artist=active_byline or None,
        bpm=float(meta.get('bpm', 120.0)),
        numerator=int(meta.get('numerator', 4)),
        denominator=int(meta.get('denominator', 4)),
    )
    wanted = frozenset(fmt for p in purposes for fmt in purpose_formats.get(p, ()))
    if not wanted:
        wanted = frozenset(purpose_formats['edit'])
    renders = tuple(fmt for fmt in musescore_formats if fmt in wanted)
    cfg = _engrave_config(system_breaks)

    artifacts = write_score_bundle(
        out_dir,
        score_bars,
        metadata=score_meta,
        swing=swing,
        profile=EXTENDED_PERCUSSION_KIT,
        config=cfg,
        export_mxl='mxl' in wanted,
        export_musescore=bool(renders),
        musescore_formats=renders or ('pdf',),
        export_thumbnail='thumbnail' in wanted,
        allow_download=not offline,
        basename=name,
    )
    files, warning, _score_doc = finalize_score_artifacts(artifacts, wanted, renders)
    if scrub_paths:
        _score_doc = scrub_score_doc_paths(_score_doc)
        if warning is not None:
            warning = redact_local_paths(warning)

    if 'json' in wanted:
        out_raw = dict(raw_doc)
        if scrub_paths:
            out_raw['score'] = _score_doc
        json_path = out_dir / f'{name}.json'
        atomic_write_json(
            json_path,
            {
                **out_raw,
                'revision': {
                    'title': active_title,
                    'byline': active_byline,
                    'system_breaks': system_breaks,
                    'auto_system_breaks': auto_breaks,
                    'diff': diff,
                    'bars': bars,
                },
            },
        )
        files.insert(0, json_path)
    return files, warning, diff


_CONTRIB_MODEL_PREDICTION_KEYS: tuple[str, ...] = (
    'model',
    'checkpoint_sha256',
    'mode',
    'threshold',
    'min_peak_distance_frames',
    'mbr_threshold',
    'decoding',
    'groove_hmm',
    'grid_resolution',
    'label_vocabulary',
    'events',
)


def build_contrib_zip(
    cache_dir: Path,
    dst_path: Path,
    *,
    name: str,
    title: str | None,
    byline: str | None,
    source_url: str | None,
    contributor: str | None,
    all_bars_verified: bool = False,
) -> tuple[int, str, dict[str, Any], dict[str, str]]:
    """Bundle lossless drum audio, beat evidence, and raw labels into a ZIP archive."""
    raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, swing = _load_active_revision(
        cache_dir
    )
    rmeta = raw_doc.get('revision_meta') or {}
    orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
        raw_doc,
        draft,
        fallback_title=title or name,
        fallback_byline=byline,
    )
    meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
    diff = compute_revision_diff(
        original_bars,
        bars,
        auto_breaks,
        system_breaks,
        meta_changed=meta_changed,
    )

    score_meta = ScoreMetadata(
        title=active_title,
        artist=active_byline or None,
        bpm=float(rmeta.get('bpm', 120.0)),
        numerator=int(rmeta.get('numerator', 4)),
        denominator=int(rmeta.get('denominator', 4)),
    )

    consensus_path = cache_dir / 'consensus.json'
    consensus_doc: dict[str, Any] | None = None
    if consensus_path.is_file():
        loaded_cons = _read_json(consensus_path)
        if isinstance(loaded_cons, dict):
            consensus_doc = loaded_cons

    alignment_path = cache_dir / 'onset_alignment.json'
    alignment_doc: dict[str, Any] | None = None
    if alignment_path.is_file():
        loaded_align = _read_json(alignment_path)
        if isinstance(loaded_align, dict):
            alignment_doc = loaded_align

    trusted_mask: list[bool] | None = None
    if consensus_doc is not None:
        raw_mask = consensus_doc.get('trusted_bar_mask')
        if isinstance(raw_mask, list) and len(raw_mask) == len(bars):
            trusted_mask = [bool(x) for x in raw_mask]

    labels_bars: list[dict[str, Any]] = []
    for idx, bar in enumerate(bars):
        bar_entry: dict[str, Any] = {
            'bar_index': bar['bar_index'],
            'bar_number': bar['bar_number'],
            'start_tick': bar['start_tick'],
            'duration_ticks': bar['duration_ticks'],
            'numerator': bar['numerator'],
            'denominator': bar['denominator'],
            'start_seconds': bar['start_seconds'],
            'end_seconds': bar['end_seconds'],
            'subdivision': bar['subdivision'],
        }
        if trusted_mask is not None:
            bar_entry['trusted'] = trusted_mask[idx]
        labels_bars.append(bar_entry)

    revised_events: list[dict[str, Any]] = []
    for bar in bars:
        b_idx = bar['bar_index']
        is_trusted = (
            bool(trusted_mask[b_idx])
            if (trusted_mask is not None and 0 <= b_idx < len(trusted_mask))
            else True
        )
        for col in bar['events']:
            src_time_val = col.get('source_time_seconds') if col.get('origin') == 'model' else None
            ev_entry: dict[str, Any] = {
                'id': col['id'],
                'bar_index': b_idx,
                'bar_tick': col['bar_tick'],
                'grid_time_seconds': col.get('grid_time_seconds'),
                'source_time_seconds': src_time_val,
                'labels': col['labels'],
                'velocity': int(col.get('velocity', 90)),
                'flam': bool(col.get('flam', False)),
                'origin': col.get('origin', 'human'),
            }
            if col.get('ghost_labels'):
                ev_entry['ghost_labels'] = list(col['ghost_labels'])
            if col.get('accent_labels'):
                ev_entry['accent_labels'] = list(col['accent_labels'])
            if col.get('tremolo_labels'):
                ev_entry['tremolo_labels'] = dict(col['tremolo_labels'])
            if col.get('articulation_labels'):
                ev_entry['articulation_labels'] = {
                    k: list(v) for k, v in col['articulation_labels'].items()
                }
            if col.get('grace_labels'):
                ev_entry['grace_labels'] = dict(col['grace_labels'])
            for ak in (
                'aligned_time_seconds',
                'alignment_tier',
                'alignment_confidence',
                'alignment_delta_ms',
            ):
                if ak in col:
                    ev_entry[ak] = col[ak]
            if isinstance(col.get('tremolo_companion'), dict):
                ev_entry['tremolo_companion'] = dict(col['tremolo_companion'])
            if isinstance(col.get('flam_companion'), dict):
                ev_entry['flam_companion'] = dict(col['flam_companion'])
            if alignment_doc is not None or 'alignment_tier' in col:
                tier = col.get('alignment_tier')
                eff_aligned_t = col.get('aligned_time_seconds')
                if eff_aligned_t is None and tier is None and src_time_val is not None:
                    eff_aligned_t = src_time_val
                    tier = 'tier1_exact'
                sup_valid = bool(
                    is_trusted and tier != 'tier3_ignore' and eff_aligned_t is not None
                )
                ev_entry['supervise_onset'] = sup_valid
                ev_entry['supervise_cls'] = sup_valid
                if not sup_valid:
                    ev_entry['onset_weight'] = 0.0
                elif str(tier).startswith('tier2'):
                    ev_entry['onset_weight'] = 0.7
                else:
                    ev_entry['onset_weight'] = 1.0
            revised_events.append(ev_entry)

    revised_labels_doc: dict[str, Any] = {
        'schema_version': CONTRIB_SCHEMA_VERSION,
        'profile': EXTENDED_PERCUSSION_KIT.name,
        'tpq': TPQ,
        'bars': labels_bars,
        'events': revised_events,
    }
    if consensus_doc is not None and trusted_mask is not None:
        revised_labels_doc['trusted_bar_mask'] = trusted_mask
        revised_labels_doc['dropped_bar_details'] = list(
            consensus_doc.get('dropped_bar_details') or ()
        )
    if alignment_doc is not None:
        revised_labels_doc['alignment_summary'] = (
            alignment_doc.get('trusted_summary') or alignment_doc.get('summary')
        )
        revised_labels_doc['ignore_time_ranges'] = list(
            alignment_doc.get('ignore_time_ranges') or ()
        )

    model_prediction_doc = {
        k: raw_doc[k] for k in _CONTRIB_MODEL_PREDICTION_KEYS if k in raw_doc
    }

    flac_path = cache_dir / 'drums.flac'
    mp3_path = cache_dir / 'drums.mp3'
    mel_path = cache_dir / 'drum_logmel.npz'
    beat_ev_path = cache_dir / 'beat_evidence.npz'
    has_beat_evidence = beat_ev_path.is_file()

    drums_audio: str | None = None
    audio_arcpath: Path | None = None
    tmp_fallback_mp3: Path | None = None
    mel_arcpath: Path | None = None

    if flac_path.is_file() and flac_path.stat().st_size <= CONTRIB_MAX_FLAC_BYTES:
        drums_audio = 'drums.flac'
        audio_arcpath = flac_path
    elif flac_path.is_file():
        try:
            from audioprep.decode import decode_audio_stereo_44k

            sr_val = int(rmeta.get('sample_rate') or 44100)
            wav = decode_audio_stereo_44k(flac_path, sample_rate=sr_val)
            fd_mp3, mp3_tmp = tempfile.mkstemp(
                prefix=f'.{dst_path.stem}-', suffix='.mp3', dir=str(dst_path.parent)
            )
            os.close(fd_mp3)
            tmp_fallback_mp3 = Path(mp3_tmp)
            if encode_stereo_mp3(wav, sr_val, tmp_fallback_mp3, bitrate='320k'):
                drums_audio = 'drums.mp3'
                audio_arcpath = tmp_fallback_mp3
        except Exception:
            if tmp_fallback_mp3 is not None:
                tmp_fallback_mp3.unlink(missing_ok=True)
                tmp_fallback_mp3 = None

    if audio_arcpath is None and mp3_path.is_file():
        drums_audio = 'drums.mp3'
        audio_arcpath = mp3_path

    if audio_arcpath is None and mel_path.is_file():
        mel_arcpath = mel_path

    clean_contrib = ' '.join(str(contributor or '').split())[:120] or None
    version = str(rmeta.get('model_version') or _autodrum_version())
    meta_doc: dict[str, Any] = {
        'schema_version': CONTRIB_SCHEMA_VERSION,
        'autodrum_version': version,
        'model': raw_doc.get('model') or 'DrumUNet',
        'checkpoint_sha256': rmeta.get('checkpoint_sha256')
        or raw_doc.get('checkpoint_sha256'),
        'name': name,
        'title': score_meta.title,
        'byline': score_meta.artist,
        'source_url': source_url or None,
        'kind': rmeta.get('kind', 'song'),
        'audio_sha256': rmeta.get('audio_sha256'),
        'duration_seconds': rmeta.get('duration_seconds'),
        'sample_rate': rmeta.get('sample_rate', 44100),
        'channels': rmeta.get('channels', 2),
        'drums_audio': drums_audio,
        'drums_peak_scale': (
            rmeta.get('drums_peak_scale', 1.0) if drums_audio == 'drums.flac' else 1.0
        ),
        'has_beat_evidence': has_beat_evidence,
        'bpm': score_meta.bpm,
        'meter': [score_meta.numerator, score_meta.denominator],
        'bar_count': len(bars),
        'swing': {
            'mode': swing.mode,
            'playback_ratio': swing.playback_ratio,
            'swing8_feel_ratio': swing.swing8_feel_ratio,
        },
        'auto_system_breaks': auto_breaks,
        'system_breaks': system_breaks,
        'diff': diff,
        'contributor': clean_contrib,
        'all_bars_verified': bool(all_bars_verified),
        'privacy_notice': 'Only for improving AutoDrum; never redistributed.',
        'exported_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    if consensus_doc is not None:
        meta_doc['consensus'] = {
            'model_a': consensus_doc.get('model_a'),
            'model_b': consensus_doc.get('model_b'),
            'total_bars': consensus_doc.get('total_bars', len(bars)),
            'trusted_bars': consensus_doc.get('trusted_bars'),
            'dropped_bars': consensus_doc.get('dropped_bars'),
            'trusted_ratio': consensus_doc.get('trusted_ratio'),
            'min_trusted_ratio': consensus_doc.get('min_trusted_ratio'),
            'song_accepted': consensus_doc.get('song_accepted'),
            'acoustic_gate_active': consensus_doc.get('acoustic_gate_active'),
        }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f'.{dst_path.stem}-', suffix='.zip', dir=str(dst_path.parent)
    )
    os.close(fd)
    tmp_zip = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            zf.writestr('meta.json', json.dumps(meta_doc, indent=2, ensure_ascii=False) + '\n')
            zf.writestr(
                'revised_labels.json',
                json.dumps(revised_labels_doc, indent=2, ensure_ascii=False) + '\n',
            )
            zf.writestr(
                'model_prediction.json',
                json.dumps(model_prediction_doc, indent=2, ensure_ascii=False) + '\n',
            )
            if has_beat_evidence:
                zf.write(
                    beat_ev_path,
                    arcname='beat_evidence.npz',
                    compress_type=zipfile.ZIP_STORED,
                )
            if consensus_doc is not None:
                zf.writestr(
                    'consensus.json',
                    json.dumps(consensus_doc, indent=2, ensure_ascii=False) + '\n',
                )
            if alignment_doc is not None and alignment_path.is_file():
                zf.write(alignment_path, arcname='onset_alignment.json')
            if audio_arcpath is not None and drums_audio is not None:
                zf.write(audio_arcpath, arcname=drums_audio, compress_type=zipfile.ZIP_STORED)
            elif mel_arcpath is not None:
                zf.write(mel_arcpath, arcname='drum_logmel.npz', compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_zip, dst_path)
    except Exception:
        tmp_zip.unlink(missing_ok=True)
        raise
    finally:
        if tmp_fallback_mp3 is not None:
            tmp_fallback_mp3.unlink(missing_ok=True)

    size_bytes = dst_path.stat().st_size
    sha256_hex = file_sha256(dst_path)
    upload_meta = {
        'version': version,
        'title': score_meta.title,
        'contributor': clean_contrib or '',
        'audio_sha256': str(rmeta.get('audio_sha256') or ''),
        'all_bars_verified': 'true' if all_bars_verified else 'false',
    }
    return size_bytes, sha256_hex, diff, upload_meta


_CONTRIB_SSL_LINE_RE = re.compile(r'\s*\(_ssl\.c:\d+\)')
_CONTRIB_RETRYABLE_HTTP_CODES = frozenset({502, 503, 504})
_CONTRIB_RETRYABLE_ERRNOS = frozenset({10053, 10054})
_CONTRIB_RETRYABLE_MARKERS = (
    'unexpected_eof',
    'eof occurred',
    'connection reset',
    'connection aborted',
    'software in your host machine',
    '10053',
    '10054',
    '你的主机中的软件中止',
    '远程主机强迫关闭',
    'broken pipe',
    'remote end closed',
    'temporarily unavailable',
)


def _extract_errno(exc: BaseException) -> int | None:
    """Walk wrapped URL/socket exceptions and return any OS/WinSock errno."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        for attr in ('winerror', 'errno'):
            val = getattr(cur, attr, None)
            if isinstance(val, int) and val != 0:
                return val
        nxt = getattr(cur, 'reason', None)
        if isinstance(nxt, BaseException):
            cur = nxt
            continue
        cause = cur.__cause__ or cur.__context__
        cur = cause if isinstance(cause, BaseException) else None
    return None


def _is_retryable_contrib_error(exc: BaseException) -> bool:
    """Return True only for transient transport/gateway failures worth retrying."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _CONTRIB_RETRYABLE_HTTP_CODES
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, (ssl.SSLCertVerificationError, TimeoutError)):
        return False
    if isinstance(
        reason,
        (
            ssl.SSLEOFError,
            ssl.SSLZeroReturnError,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            http.client.RemoteDisconnected,
            http.client.IncompleteRead,
        ),
    ):
        return True
    err_no = _extract_errno(exc)
    if err_no in _CONTRIB_RETRYABLE_ERRNOS:
        return True
    lower = str(reason).lower()
    if ('certificate' in lower and 'verify' in lower) or 'timed out' in lower or 'timeout' in lower:
        return False
    return any(marker in lower for marker in _CONTRIB_RETRYABLE_MARKERS)


def _is_proxy_fallback_error(exc: BaseException) -> bool:
    """Return True when bypassing a configured HTTP(S) proxy could plausibly succeed."""
    if isinstance(exc, urllib.error.HTTPError):
        msg = f'{exc.reason or ""} {exc}'.lower()
        return exc.code in _CONTRIB_RETRYABLE_HTTP_CODES and ('proxy' in msg or 'tunnel' in msg)
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, (ssl.SSLCertVerificationError, TimeoutError)):
        return False
    if isinstance(reason, ConnectionRefusedError):
        return True
    if _is_retryable_contrib_error(exc):
        return True
    lower = str(reason).lower()
    if ('certificate' in lower and 'verify' in lower) or 'timed out' in lower or 'timeout' in lower:
        return False
    return 'tunnel connection failed' in lower or 'proxy' in lower


def _format_contrib_transport_error(exc: BaseException) -> str:
    """Convert raw socket/TLS errors into clear, cause-explaining messages."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    lower = str(reason).lower()
    err_no = _extract_errno(exc)
    if (
        isinstance(reason, ssl.SSLCertVerificationError)
        or 'certificate_verify_failed' in lower
        or 'certificate verify failed' in lower
    ):
        return (
            'Contribution upload failed: TLS certificate verification failed '
            '(check proxy certificate or system time)'
        )
    if (
        isinstance(
            reason,
            (ssl.SSLEOFError, ssl.SSLZeroReturnError, http.client.RemoteDisconnected),
        )
        or 'unexpected_eof' in lower
        or 'eof occurred in violation of protocol' in lower
        or 'remote end closed' in lower
    ):
        return (
            'Contribution upload failed: TLS connection was closed unexpectedly '
            '(check network or proxy and try again)'
        )
    if (
        isinstance(reason, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError))
        or err_no in _CONTRIB_RETRYABLE_ERRNOS
        or 'connection reset' in lower
        or 'connection aborted' in lower
        or 'software in your host machine' in lower
        or '你的主机中的软件中止' in lower
        or '远程主机强迫关闭' in lower
        or 'broken pipe' in lower
    ):
        return (
            'Contribution upload failed: connection was reset or aborted by the network or proxy '
            '(please try again)'
        )
    if isinstance(reason, TimeoutError) or 'timed out' in lower or 'timeout' in lower:
        return (
            'Contribution upload failed: connection timed out while reaching '
            'the contribution server'
        )
    if (
        isinstance(reason, socket.gaierror)
        or 'nodename nor servname' in lower
        or 'name or service not known' in lower
        or 'getaddrinfo failed' in lower
    ):
        return (
            'Contribution upload failed: could not resolve contribution server hostname '
            '(check internet or DNS)'
        )
    if isinstance(reason, ConnectionRefusedError) or 'connection refused' in lower:
        return 'Contribution upload failed: connection refused by server or proxy'
    cleaned = ' '.join(_CONTRIB_SSL_LINE_RE.sub('', str(reason)).split())
    return f'Contribution upload failed: {cleaned or type(reason).__name__}'


class _ContribHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault('blocksize', CONTRIB_STREAM_BLOCKSIZE)
        super().__init__(*args, **kwargs)


class _ContribHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault('blocksize', CONTRIB_STREAM_BLOCKSIZE)
        super().__init__(*args, **kwargs)


class _ContribHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_ContribHTTPConnection, req)


class _ContribHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_ContribHTTPSConnection, req, context=self._context)


def _open_contrib_request(
    req: urllib.request.Request,
    *,
    timeout: float,
    context: ssl.SSLContext,
    bypass_proxy: bool = False,
) -> Any:
    """Open contribution request with 64 KiB streaming blocks and optional proxy bypass."""
    if urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout, context=context)
    handlers: list[urllib.request.BaseHandler] = []
    if bypass_proxy:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.extend((_ContribHTTPHandler(), _ContribHTTPSHandler(context=context)))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(req, timeout=timeout)


def _url_uses_proxy(url: str) -> bool:
    """Return True when `url` will route through a configured HTTP(S) proxy."""
    proxies = urllib.request.getproxies()
    if not proxies:
        return False
    parsed = urllib.parse.urlsplit(url)
    proxies_lower = {k.lower(): v for k, v in proxies.items() if v}
    scheme = parsed.scheme.lower()
    if scheme and scheme not in proxies_lower and 'all' not in proxies_lower:
        return False
    host = parsed.hostname
    if host and urllib.request.proxy_bypass(host):
        return False
    return True


class _ProgressFileReader:
    """File-like wrapper that reports bytes sent via `read()` without exposing `fileno()`."""

    def __init__(
        self,
        fp: Any,
        total_bytes: int,
        on_bytes: Callable[[int], None] | None = None,
        *,
        on_eof: Callable[[], None] | None = None,
        min_interval: float = 0.12,
        min_step_bytes: int = 131_072,
        deadline: float | None = None,
    ) -> None:
        self._fp = fp
        self._total = max(0, int(total_bytes))
        self._on_bytes = on_bytes
        self._on_eof = on_eof
        self._min_interval = max(0.0, float(min_interval))
        self._min_step_bytes = max(1, int(min_step_bytes))
        self._deadline = deadline
        self._sent = 0
        self._pending = 0
        self._last_reported = -1
        self._last_emit = 0.0

    def _emit(self, *, force: bool = False) -> None:
        if self._sent == self._last_reported and not force:
            return
        now = time.monotonic()
        if (
            not force
            and self._last_reported >= 0
            and (now - self._last_emit) < self._min_interval
            and (self._sent - self._last_reported) < self._min_step_bytes
        ):
            return
        if self._sent != self._last_reported:
            self._last_reported = self._sent
            self._last_emit = now
            if self._on_bytes is not None:
                self._on_bytes(self._sent)

    def read(self, size: int = -1) -> bytes:
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError('upload exceeded total time limit')
        if self._pending > 0:
            self._sent += self._pending
            if self._total > 0 and self._sent > self._total:
                self._sent = self._total
            self._pending = 0
            self._emit(force=False)
        chunk = self._fp.read(size)
        if not chunk:
            self._emit(force=True)
            if self._on_eof is not None:
                self._on_eof()
            return b''
        if size is None or size < 0:
            self._sent += len(chunk)
            if self._total > 0 and self._sent > self._total:
                self._sent = self._total
            self._emit(force=True)
            return chunk
        self._pending = len(chunk)
        return chunk


def _contrib_http_error(exc: urllib.error.HTTPError) -> ContribUploadError:
    msg = f'Contribution upload failed (HTTP {exc.code})'
    try:
        err_payload = exc.read().decode('utf-8', errors='replace')
        parsed = json.loads(err_payload)
        if isinstance(parsed, dict) and parsed.get('error'):
            msg = str(parsed['error'])
    except (OSError, UnicodeDecodeError, ValueError):
        pass
    status = exc.code if 400 <= exc.code < 600 else 502
    return ContribUploadError(msg, status=status)


def upload_contrib_zip(
    zip_path: Path,
    *,
    size_bytes: int,
    sha256_hex: str,
    upload_meta: dict[str, str],
    endpoint: str | None = None,
    timeout: float = CONTRIB_UPLOAD_TIMEOUT_SECONDS,
    max_total_seconds: float | None = CONTRIB_UPLOAD_MAX_SECONDS,
    max_retries: int = 2,
    retry_backoff: float = 0.6,
    allow_direct_fallback: bool = True,
    on_progress: Callable[[int, int, str, int], None] | None = None,
) -> dict[str, Any]:
    """Stream a built contribution ZIP via HTTPS POST with retries and direct fallback."""
    url = (endpoint or active_contrib_endpoint()).strip()
    version = upload_meta.get('version') or _autodrum_version()
    headers = {
        'Content-Type': 'application/zip',
        'Content-Length': str(size_bytes),
        'Connection': 'close',
        'X-Content-SHA256': sha256_hex,
        'X-AutoDrum-Version': version,
        'X-AutoDrum-Title': urllib.parse.quote(upload_meta.get('title') or '', safe=''),
        'User-Agent': f'AutoDrum/{version}',
    }
    contributor = upload_meta.get('contributor') or ''
    if contributor:
        headers['X-AutoDrum-Contributor'] = urllib.parse.quote(contributor, safe='')
    audio_sha = upload_meta.get('audio_sha256') or ''
    if audio_sha:
        headers['X-AutoDrum-Audio-SHA256'] = audio_sha
    verified = upload_meta.get('all_bars_verified')
    if verified in ('true', 'false'):
        headers['X-AutoDrum-All-Bars-Verified'] = verified

    ssl_context = ssl.create_default_context()
    raw_resp: bytes = b''
    total_attempts = max(0, int(max_retries)) + 1

    def _send_once(attempt_num: int, *, bypass_proxy: bool) -> bytes:
        if on_progress is not None:
            on_progress(0, size_bytes, 'uploading', attempt_num)
        deadline = (
            (time.monotonic() + float(max_total_seconds))
            if (max_total_seconds is not None and max_total_seconds > 0)
            else None
        )
        with zip_path.open('rb') as fp:
            body: Any = fp
            if on_progress is not None or deadline is not None:
                body = _ProgressFileReader(
                    fp,
                    size_bytes,
                    on_bytes=(
                        (lambda n, a=attempt_num: on_progress(n, size_bytes, 'uploading', a))
                        if on_progress is not None
                        else None
                    ),
                    on_eof=(
                        (
                            lambda a=attempt_num: on_progress(
                                size_bytes, size_bytes, 'finalizing', a
                            )
                        )
                        if on_progress is not None
                        else None
                    ),
                    deadline=deadline,
                )
            req = urllib.request.Request(url, data=body, headers=headers, method='POST')
            with _open_contrib_request(
                req,
                timeout=timeout,
                context=ssl_context,
                bypass_proxy=bypass_proxy,
            ) as resp:
                return resp.read()

    has_proxy = _url_uses_proxy(url)
    can_fallback = bool(
        allow_direct_fallback
        and has_proxy
        and urllib.request.urlopen is _DEFAULT_URLOPEN
    )
    last_exc: BaseException | None = None
    succeeded = False
    for attempt in range(total_attempts):
        try:
            raw_resp = _send_once(attempt + 1, bypass_proxy=False)
            succeeded = True
            break
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            last_exc = exc
            if _is_retryable_contrib_error(exc) and attempt + 1 < total_attempts:
                if retry_backoff > 0:
                    time.sleep(retry_backoff * (attempt + 1))
                continue
            break

    if (
        not succeeded
        and last_exc is not None
        and can_fallback
        and _is_proxy_fallback_error(last_exc)
    ):
        if retry_backoff > 0:
            time.sleep(min(0.6, retry_backoff))
        try:
            raw_resp = _send_once(total_attempts + 1, bypass_proxy=True)
            succeeded = True
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            last_exc = exc

    if not succeeded and last_exc is not None:
        if isinstance(last_exc, urllib.error.HTTPError):
            raise _contrib_http_error(last_exc) from last_exc
        raise ContribUploadError(
            _format_contrib_transport_error(last_exc), status=502
        ) from last_exc

    try:
        body = json.loads(raw_resp.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ContribUploadError('Invalid response from contribution server', status=502) from exc
    if not isinstance(body, dict) or body.get('ok') is not True or not body.get('id'):
        raise ContribUploadError('Contribution server did not confirm receipt', status=502)

    return {
        'id': str(body['id']),
        'received_at': str(body.get('received_at') or ''),
        'bytes': int(body.get('bytes') or size_bytes),
    }


class ContribSpool:
    """Durable local spool that persists hosted contributions immediately and syncs to R2."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        uploader: Callable[..., dict[str, Any]] | None = None,
        on_event: Callable[..., None] | None = None,
        initial_backoff_seconds: float = 10.0,
        max_backoff_seconds: float = 600.0,
        upload_max_retries: int = 1,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.pending_dir = self.root_dir / 'pending'
        self.uploaded_dir = self.root_dir / 'uploaded'
        self.failed_dir = self.root_dir / 'failed'
        for d in (self.pending_dir, self.uploaded_dir, self.failed_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._uploader = uploader
        self._on_event = on_event
        self._initial_backoff = max(0.0, float(initial_backoff_seconds))
        self._max_backoff = max(self._initial_backoff, float(max_backoff_seconds))
        self._upload_max_retries = max(0, int(upload_max_retries))
        self._drain_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._state_lock = threading.Lock()

    def _emit(self, event: str, **fields: Any) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event, **fields)
            except Exception:
                pass

    def _cleanup_stale_tmps(self) -> None:
        for d in (self.pending_dir, self.uploaded_dir, self.failed_dir):
            if not d.is_dir():
                continue
            for item in d.iterdir():
                if item.name.startswith('.'):
                    item.unlink(missing_ok=True)

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._cleanup_stale_tmps()
            self._wake.set()
            thread = threading.Thread(
                target=self._run,
                name='autodrum-contrib-spool',
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def close(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            thread = self._thread
            self._stop.set()
            self._wake.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._state_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def pending_count(self) -> int:
        if not self.pending_dir.is_dir():
            return 0
        return sum(1 for p in self.pending_dir.glob('*.json') if not p.name.startswith('.'))

    def enqueue(
        self,
        src_zip: Path,
        *,
        size_bytes: int,
        sha256_hex: str,
        upload_meta: dict[str, str],
    ) -> dict[str, Any]:
        """Atomically persist `src_zip` + metadata into `pending/` and wake the sync worker."""
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        spool_id = str(uuid.uuid4())
        created_at = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        stem = f"{stamp}_{spool_id.replace('-', '')[:12]}"
        zip_name = f'{stem}.zip'
        final_zip = self.pending_dir / zip_name
        tmp_zip = self.pending_dir / f'.{stem}-{threading.get_ident()}.zip.tmp'
        try:
            # Copy explicitly (instead of os.replace) so TEMP on C: -> spool on E: works.
            shutil.copyfile(src_zip, tmp_zip)
            os.replace(tmp_zip, final_zip)
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            raise

        sidecar = {
            'spool_id': spool_id,
            'created_at': created_at,
            'zip_name': zip_name,
            'size_bytes': int(size_bytes),
            'sha256_hex': str(sha256_hex),
            'upload_meta': dict(upload_meta),
            'attempts': 0,
            'next_attempt_at': 0.0,
            'last_error': None,
        }
        try:
            atomic_write_json(self.pending_dir / f'{stem}.json', sidecar)
        except Exception:
            final_zip.unlink(missing_ok=True)
            raise

        self._wake.set()
        return {
            'id': spool_id,
            'received_at': created_at,
            'bytes': int(size_bytes),
            'queued': True,
        }

    def _move_to_failed(
        self,
        meta_path: Path,
        zip_path: Path | None,
        sidecar: dict[str, Any],
        *,
        error: str,
        status: int | None = None,
    ) -> None:
        self.failed_dir.mkdir(parents=True, exist_ok=True)
        failed_doc = {
            **sidecar,
            'last_error': error,
            'failed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        if status is not None:
            failed_doc['status'] = int(status)
        atomic_write_json(self.failed_dir / meta_path.name, failed_doc)
        if zip_path is not None and zip_path.is_file():
            dst_zip = self.failed_dir / zip_path.name
            try:
                os.replace(zip_path, dst_zip)
            except OSError:
                shutil.copyfile(zip_path, dst_zip)
                zip_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)

    def drain_once(self, *, now: float | None = None) -> float | None:
        """Process ready items in `pending/` once; return seconds until next scheduled retry."""
        with self._drain_lock:
            if not self.pending_dir.is_dir():
                return None
            min_wait: float | None = None
            meta_files = sorted(
                p for p in self.pending_dir.glob('*.json') if not p.name.startswith('.')
            )
            uploader = self._uploader or upload_contrib_zip
            for meta_path in meta_files:
                if self._stop.is_set():
                    break
                if not meta_path.is_file():
                    continue
                cur_now = time.time() if now is None else float(now)
                try:
                    sidecar = _read_json(meta_path)
                    if not isinstance(sidecar, dict):
                        raise ValueError('corrupt spool sidecar JSON')
                except Exception as exc:
                    self._move_to_failed(
                        meta_path,
                        None,
                        {'spool_id': meta_path.stem},
                        error=str(exc),
                    )
                    self._emit('contrib_spool.failed', id=meta_path.stem[:8], reason='corrupt_meta')
                    continue

                spool_id = str(sidecar.get('spool_id') or meta_path.stem)
                next_at = float(sidecar.get('next_attempt_at') or 0.0)
                if next_at > cur_now:
                    rem = next_at - cur_now
                    min_wait = rem if min_wait is None else min(min_wait, rem)
                    continue

                zip_name = str(sidecar.get('zip_name') or f'{meta_path.stem}.zip')
                zip_path = self.pending_dir / zip_name
                if not zip_path.is_file():
                    self._move_to_failed(
                        meta_path,
                        None,
                        sidecar,
                        error='missing pending zip payload',
                    )
                    self._emit('contrib_spool.missing_zip', id=spool_id[:8])
                    continue

                size_bytes = int(sidecar.get('size_bytes') or zip_path.stat().st_size)
                sha256_hex = str(sidecar.get('sha256_hex') or '')
                if not sha256_hex:
                    sha256_hex = file_sha256(zip_path)
                upload_meta = dict(sidecar.get('upload_meta') or {})
                attempts = int(sidecar.get('attempts') or 0) + 1
                self._emit(
                    'contrib_spool.start',
                    id=spool_id[:8],
                    bytes=size_bytes,
                    attempt=attempts,
                    direct=not _url_uses_proxy(active_contrib_endpoint()),
                )
                t0 = time.perf_counter()

                try:
                    receipt = uploader(
                        zip_path,
                        size_bytes=size_bytes,
                        sha256_hex=sha256_hex,
                        upload_meta=upload_meta,
                        max_retries=self._upload_max_retries,
                    )
                except ContribUploadError as exc:
                    elapsed = f'{time.perf_counter() - t0:.1f}s'
                    err_text = str(exc)
                    if 400 <= exc.status < 500 and exc.status != 429:
                        self._move_to_failed(
                            meta_path,
                            zip_path,
                            {**sidecar, 'attempts': attempts},
                            error=err_text,
                            status=exc.status,
                        )
                        self._emit(
                            'contrib_spool.failed',
                            id=spool_id[:8],
                            status=exc.status,
                            attempts=attempts,
                            elapsed=elapsed,
                            error=err_text,
                        )
                        continue
                    retry_now = time.time() if now is None else float(now)
                    delay = min(
                        self._max_backoff,
                        self._initial_backoff * (2 ** min(attempts - 1, 6)),
                    )
                    updated = {
                        **sidecar,
                        'attempts': attempts,
                        'next_attempt_at': retry_now + delay,
                        'last_error': err_text,
                    }
                    atomic_write_json(meta_path, updated)
                    min_wait = delay if min_wait is None else min(min_wait, delay)
                    self._emit(
                        'contrib_spool.retry',
                        id=spool_id[:8],
                        status=exc.status,
                        attempts=attempts,
                        retry_in=f'{delay:.0f}s',
                        elapsed=elapsed,
                        error=err_text,
                    )
                    continue
                except Exception as exc:
                    elapsed = f'{time.perf_counter() - t0:.1f}s'
                    err_text = str(exc).strip() or type(exc).__name__
                    retry_now = time.time() if now is None else float(now)
                    delay = min(
                        self._max_backoff,
                        self._initial_backoff * (2 ** min(attempts - 1, 6)),
                    )
                    updated = {
                        **sidecar,
                        'attempts': attempts,
                        'next_attempt_at': retry_now + delay,
                        'last_error': err_text,
                    }
                    atomic_write_json(meta_path, updated)
                    min_wait = delay if min_wait is None else min(min_wait, delay)
                    self._emit(
                        'contrib_spool.retry',
                        id=spool_id[:8],
                        attempts=attempts,
                        retry_in=f'{delay:.0f}s',
                        elapsed=elapsed,
                        error=err_text,
                    )
                    continue

                elapsed = f'{time.perf_counter() - t0:.1f}s'
                self.uploaded_dir.mkdir(parents=True, exist_ok=True)
                receipt_doc = {
                    'spool_id': spool_id,
                    'remote_id': str(receipt.get('id') or ''),
                    'received_at': str(receipt.get('received_at') or ''),
                    'uploaded_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'size_bytes': int(receipt.get('bytes') or size_bytes),
                    'sha256_hex': sha256_hex,
                    'title': upload_meta.get('title') or '',
                    'contributor': upload_meta.get('contributor') or '',
                    'all_bars_verified': upload_meta.get('all_bars_verified') == 'true',
                    'attempts': attempts,
                }
                atomic_write_json(self.uploaded_dir / meta_path.name, receipt_doc)
                zip_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                self._emit(
                    'contrib_spool.uploaded',
                    id=spool_id[:8],
                    remote_id=str(receipt_doc['remote_id'])[:8],
                    bytes=receipt_doc['size_bytes'],
                    attempts=attempts,
                    elapsed=elapsed,
                )
            return min_wait

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            next_wait: float | None = None
            try:
                next_wait = self.drain_once()
            except Exception as exc:
                self._emit('contrib_spool.worker_error', error=str(exc))
                next_wait = max(self._initial_backoff, 10.0)
            if self._stop.is_set():
                break
            timeout = min(next_wait, 30.0) if next_wait is not None else 60.0
            self._wake.wait(timeout=max(0.05, timeout))
