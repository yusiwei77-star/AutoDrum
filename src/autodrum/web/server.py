"""HTTP server, job queue and live updates behind `autodrum-web`."""
from __future__ import annotations

import ctypes
import fnmatch
import gc
import gzip
import hashlib
import html
import io
import json
import math
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from ..dynamic_video import (
    AUDIO_TRACKS,
    DEFAULT_VIDEO_FPS,
    VIDEO_MODES,
    VIDEO_RESOLUTIONS,
    export_dynamic_videos,
    resolve_video_capabilities,
)
from ..pipeline import MUSESCORE_FORMATS, STAGES, WARMUP_STEPS, Pipeline, RunOptions
from . import fetch
from .feedback import (
    FEEDBACK_COOKIE,
    FEEDBACK_COOKIE_MAX_AGE,
    FEEDBACK_FILENAME,
    FEEDBACK_MAX_CHARS,
    FeedbackStore,
    generate_feedback_client_id,
    is_valid_feedback_client_id,
    normalize_feedback_text,
)
from .fetch import AUDIO_EXTENSIONS, FetchError
from .revise import (
    ContribSpool,
    ContribUploadError,
    _autodrum_version,
    _load_active_revision,
    _read_json,
    _resolve_header_meta,
    active_header_meta,
    atomic_write_json,
    build_contrib_zip,
    compute_revision_diff,
    get_preview_svg_path,
    load_revision_state,
    normalize_system_breaks,
    re_engrave_revision,
    redact_local_paths,
    render_revision_preview,
    save_revision_draft,
    upload_contrib_zip,
)

STATIC_DIR = Path(__file__).with_name('static')
DONATE_DAILY_FILENAME = 'donate_daily.json'
STATIC_TYPES = {
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/errors.js': ('errors.js', 'text/javascript; charset=utf-8'),
    '/revise.css': ('revise.css', 'text/css; charset=utf-8'),
    '/revise.js': ('revise.js', 'text/javascript; charset=utf-8'),
    '/favicon.svg': ('favicon.svg', 'image/svg+xml'),
    '/favicon.ico': ('favicon.svg', 'image/svg+xml'),
}
_GZIPPABLE_TYPES = (
    'text/',
    'application/json',
    'image/svg+xml',
    'application/vnd.recordare.musicxml+xml',
)
_GZIP_MIN_BYTES = 1024
_STATIC_LOCK = threading.Lock()
_STATIC_VERSION_CACHE: dict[str, tuple[int, int, str]] = {}
_STATIC_BYTES_CACHE: dict[str, tuple[int, int, bytes]] = {}
_STATIC_TEXT_CACHE: dict[str, tuple[int, int, str]] = {}
_DONATE_DAILY_CACHE: tuple[int, int, dict[str, dict[str, str]], str] | None = None


def _read_static_bytes(filename: str) -> bytes:
    """Return cached raw bytes of a static asset, refreshed when mtime or size changes."""
    path = STATIC_DIR / filename
    st = path.stat()
    with _STATIC_LOCK:
        cached = _STATIC_BYTES_CACHE.get(filename)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()[:8]
    with _STATIC_LOCK:
        _STATIC_BYTES_CACHE[filename] = (st.st_mtime_ns, st.st_size, data)
        _STATIC_TEXT_CACHE.pop(filename, None)
        _STATIC_VERSION_CACHE[filename] = (st.st_mtime_ns, st.st_size, digest)
    return data


def _read_static_text(filename: str) -> str:
    """Return cached UTF-8 text of a static asset, refreshed when mtime or size changes."""
    path = STATIC_DIR / filename
    st = path.stat()
    with _STATIC_LOCK:
        cached = _STATIC_TEXT_CACHE.get(filename)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    text = _read_static_bytes(filename).decode('utf-8')
    st_after = path.stat()
    with _STATIC_LOCK:
        _STATIC_TEXT_CACHE[filename] = (st_after.st_mtime_ns, st_after.st_size, text)
    return text


def _static_asset_version(filename: str) -> str:
    """Return a short content hash for a static file, refreshed when mtime or size changes."""
    path = STATIC_DIR / filename
    st = path.stat()
    with _STATIC_LOCK:
        cached = _STATIC_VERSION_CACHE.get(filename)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    data = _read_static_bytes(filename)
    digest = hashlib.sha256(data).hexdigest()[:8]
    with _STATIC_LOCK:
        _STATIC_VERSION_CACHE[filename] = (st.st_mtime_ns, st.st_size, digest)
    return digest


def _with_static_asset_versions(page: str) -> str:
    """Append `?v=<hash>` to CSS/JS URLs in rendered HTML to defeat browser stale script caches."""
    out = page
    for route, (filename, _) in STATIC_TYPES.items():
        if route.endswith(('.css', '.js')):
            ver = _static_asset_version(filename)
            out = out.replace(f'"{route}"', f'"{route}?v={ver}"')
    return out
_RANGE_RE = re.compile(r'^bytes=(\d*)-(\d*)$')
_UNSET: Any = object()
MAX_CACHED_JOBS = 20
HOSTED_MAX_CACHED_JOBS = 100
HOSTED_SESSIONS_FILENAME = 'sessions.json'
JOB_META_FILENAME = 'job_meta.json'
_UNSAFE_NAME_CHARS = str.maketrans({c: '_' for c in '<>:"/\\|?*'})
SESSION_COOKIE = 'autodrum_sid'
DEFAULT_HOSTED_MAX_UPLOAD_BYTES = 30 * 1024 * 1024
DEFAULT_HOSTED_MAX_DURATION_SECONDS = 420.0
HOSTED_JOB_TTL_SECONDS = 3600.0
HOSTED_SESSION_COOKIE_MAX_AGE = 7200
HOSTED_MAX_ACTIVE_JOBS = 3
HOSTED_MAX_QUEUE_JOBS = 10
HOSTED_RATE_WINDOW_SECONDS = 600.0
HOSTED_RATE_MAX_UPLOADS = 6
HOSTED_REVISE_WINDOW_SECONDS = 60.0
HOSTED_REVISE_MAX_RENDERS = 30
HOSTED_VIDEO_WINDOW_SECONDS = 600.0
HOSTED_VIDEO_MAX_EXPORTS = 6
FEEDBACK_BURST_MAX = 3
FEEDBACK_BURST_WINDOW = 600.0
FEEDBACK_DAILY_MAX = 10
FEEDBACK_DAILY_WINDOW = 86400.0
FEEDBACK_MAX_BODY_BYTES = 16384
MAX_HOSTED_SESSIONS = 4096
# Hosts that embed AutoDrum inside cross-site iframes and therefore need SameSite=None cookies.
_EMBEDDED_IFRAME_HOST_PATTERNS: tuple[str, ...] = (
    '*.hf.space',
    'huggingface.co',
    '*.huggingface.co',
    '*.ms.show',
    'modelscope.cn',
    '*.modelscope.cn',
    '*.modelscope.ai',
    '*.modelscope.net',
    '*.data.aliyun.com',
)
_FFMPEG_DURATION_RE = re.compile(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)')
_FFMPEG_AUDIO_STREAM_RE = re.compile(r'Stream\s+#\d+:\d+[^\n]*Audio:')
_FFMPEG_TIME_RE = re.compile(r'time=(\d+):(\d+):(\d+(?:\.\d+)?)')
DOWNLOAD_MIME_TYPES: dict[str, str] = {
    '.pdf': 'application/pdf',
    '.png': 'image/png',
    '.mscz': 'application/octet-stream',
    '.musicxml': 'application/vnd.recordare.musicxml+xml; charset=utf-8',
    '.mid': 'audio/midi',
    '.json': 'application/json; charset=utf-8',
    '.mp4': 'video/mp4',
    '.zip': 'application/zip',
}
_ZIP_STORED_EXTS: frozenset[str] = frozenset({
    '.pdf',
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.mp4',
    '.mscz',
    '.zip',
    '.gz',
})
_GZIP_DOWNLOAD_EXTS: frozenset[str] = frozenset({'.musicxml', '.json'})
DONATE_KEYS: tuple[str, ...] = ('wechat', 'alipay')
DONATE_IMAGE_TYPES: tuple[tuple[str, str], ...] = (
    ('.png', 'image/png'),
    ('.jpg', 'image/jpeg'),
    ('.jpeg', 'image/jpeg'),
    ('.webp', 'image/webp'),
)
# The files each purpose on the page keeps (format names as in autodrum.pipeline).
PURPOSES: dict[str, tuple[str, ...]] = {
    'read': ('pdf', 'png', 'thumbnail'),
    'edit': ('mscz', 'musicxml'),
    'daw': ('mid',),
    'dev': ('json',),
}


def _parse_hms_match(match: tuple[str, str, str]) -> float:
    h, m, s = match
    return int(h) * 3600 + int(m) * 60 + float(s)


def _probe_audio_duration(
    path: Path, *, max_probe_seconds: float | None = None
) -> float | None:
    """Return audio duration via soundfile, ffprobe, or ffmpeg (`ffmpeg -i` fallback)."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.duration > 0:
            return float(info.duration)
    except Exception:
        pass

    ffmpeg: str | None = None
    try:
        from audioprep.decode import find_ffmpeg

        ffmpeg = find_ffmpeg()
    except Exception:
        ffmpeg = shutil.which('ffmpeg')

    ffprobe = shutil.which('ffprobe')
    if ffprobe is None and ffmpeg:
        candidate = Path(ffmpeg).with_name('ffprobe' + Path(ffmpeg).suffix)
        if candidate.is_file():
            ffprobe = str(candidate)
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    '-v',
                    'error',
                    '-show_entries',
                    'format=duration',
                    '-of',
                    'default=noprint_wrappers=1:nokey=1',
                    str(path),
                ],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=10,
                stdin=subprocess.DEVNULL,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                duration = float(proc.stdout.strip())
                if duration > 0:
                    return duration
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, '-hide_banner', '-i', str(path)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=10,
                stdin=subprocess.DEVNULL,
            )
            stderr = proc.stderr or ''
            if _FFMPEG_AUDIO_STREAM_RE.search(stderr) is None:
                return None
            if dur_match := _FFMPEG_DURATION_RE.search(stderr):
                duration = _parse_hms_match(
                    (dur_match.group(1), dur_match.group(2), dur_match.group(3))
                )
                if duration > 0:
                    return duration
            cap = (
                max_probe_seconds + 1.5
                if (max_probe_seconds is not None and max_probe_seconds > 0)
                else 600.0
            )
            proc_null = subprocess.run(
                [
                    ffmpeg,
                    '-hide_banner',
                    '-stats',
                    '-i',
                    str(path),
                    '-vn',
                    '-sn',
                    '-dn',
                    '-t',
                    f'{cap:.3f}',
                    '-f',
                    'null',
                    '-',
                ],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=15,
                stdin=subprocess.DEVNULL,
            )
            times = _FFMPEG_TIME_RE.findall(proc_null.stderr or '')
            if times:
                duration = _parse_hms_match(times[-1])
                if duration > 0:
                    return duration
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return None


def _safe_attachment_name(name: str) -> str:
    """Return an ASCII fallback filename for Content-Disposition headers."""
    cleaned = re.sub(r'[^A-Za-z0-9._-]', '_', name).strip('._')
    return cleaned or 'autodrum-result'


def _content_disposition(filename: str) -> str:
    fallback = _safe_attachment_name(filename)
    return f'attachment; filename="{fallback}"; filename*=UTF-8\'\'{quote(filename)}'


def _clean_text(value: Any) -> str | None:
    """Collapse runs of whitespace in free text and cap at 200 characters."""
    text = ' '.join(str(value or '').split())
    return text[:200] or None


def _short_id(value: str | None) -> str | None:
    return value[:8] if value else None


def _json_for_html_script(payload: dict[str, Any]) -> str:
    """Serialize JSON safely for embedding inside an HTML `<script>` element."""
    return (
        json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        .replace('<', '\\u003c')
        .replace('>', '\\u003e')
        .replace('&', '\\u0026')
        .replace('\u2028', '\\u2028')
        .replace('\u2029', '\\u2029')
    )


def _release_hosted_gpu_cache() -> None:
    """Release unused CUDA allocator slabs so co-resident GPU workloads keep VRAM."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def _load_donate_assets(donate_dir: Path | str | None) -> dict[str, tuple[bytes, str, str]]:
    """Load allowlisted wechat/alipay QR images into memory for --hosted display."""
    if donate_dir is None:
        return {}
    root = Path(donate_dir).expanduser()
    if not root.is_dir():
        return {}
    assets: dict[str, tuple[bytes, str, str]] = {}
    for key in DONATE_KEYS:
        for ext, mime in DONATE_IMAGE_TYPES:
            candidate = root / f'{key}{ext}'
            if not candidate.is_file():
                continue
            try:
                data = candidate.read_bytes()
            except OSError:
                continue
            if data:
                etag = f'"{hashlib.sha256(data).hexdigest()[:12]}"'
                assets[key] = (data, mime, etag)
                break
    return assets


def _load_donate_daily() -> tuple[dict[str, dict[str, str]], str]:
    """Return cached {MM-DD: {'zh': ..., 'en': ...}} entries and base ETag hash."""
    global _DONATE_DAILY_CACHE
    path = STATIC_DIR / DONATE_DAILY_FILENAME
    try:
        st = path.stat()
    except OSError:
        return {}, ''
    with _STATIC_LOCK:
        cached = _DONATE_DAILY_CACHE
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2], cached[3]
    try:
        raw_bytes = path.read_bytes()
        parsed = json.loads(raw_bytes.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError):
        return {}, ''
    if not isinstance(parsed, dict):
        return {}, ''
    entries: dict[str, dict[str, str]] = {}
    for day, item in parsed.items():
        if not isinstance(day, str) or not isinstance(item, dict):
            continue
        zh = item.get('zh')
        en = item.get('en')
        if isinstance(zh, str) and isinstance(en, str) and zh and en:
            entries[day] = {'zh': zh, 'en': en}
    base_tag = hashlib.sha256(raw_bytes).hexdigest()[:12]
    try:
        st_after = path.stat()
    except OSError:
        return entries, base_tag
    with _STATIC_LOCK:
        _DONATE_DAILY_CACHE = (st_after.st_mtime_ns, st_after.st_size, entries, base_tag)
    return entries, base_tag


def _safe_log_path(raw_target: str) -> str:
    """Return URL path with embedded full job IDs shortened to 8 characters."""
    path = urlsplit(raw_target).path or '/'
    parts = path.split('/')
    if len(parts) >= 3 and parts[1] == 'revise' and parts[2]:
        parts[2] = parts[2][:8]
    elif len(parts) >= 4 and parts[1] == 'api' and parts[2] in ('jobs', 'revise') and parts[3]:
        parts[3] = parts[3][:8]
    return '/'.join(parts)


def _safe_log_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.1f}'
    cleaned = re.sub(r'[\r\n\t\x00-\x1f\x7f]+', ' ', str(value))
    collapsed = ' '.join(cleaned.split())[:120]
    if not collapsed:
        return None
    if any(ch in collapsed for ch in (' ', '=', '"')):
        return f'"{collapsed.replace(chr(34), chr(39))}"'
    return collapsed


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f'{size / (1024 * 1024):.1f}MB'
    return f'{max(1, round(size / 1024))}KB'


def _trim_stem_bytes(stem: str, max_bytes: int = 160) -> str:
    """Truncate `stem` on character boundaries so its UTF-8 byte length stays <= `max_bytes`."""
    if len(stem.encode('utf-8')) <= max_bytes:
        return stem
    total = 0
    chars: list[str] = []
    for ch in stem:
        ch_len = len(ch.encode('utf-8'))
        if total + ch_len > max_bytes:
            break
        chars.append(ch)
        total += ch_len
    return ''.join(chars).rstrip(' .')


def _default_revision() -> dict[str, Any]:
    return {
        'revisable': False,
        'modified': 0,
        'added': 0,
        'deleted': 0,
        'layout_changed': False,
        'layout_approved': False,
        'meta_changed': False,
        'updated_at': None,
        'exported_score': False,
        'exported_video': False,
        'exported_contrib': False,
        'latest_contrib_id': None,
        'history': [],
    }


def default_revise_cache() -> Path:
    """Return the platform-appropriate persistent local revision cache directory."""
    env_cache = os.environ.get('AUTODRUM_REVISE_CACHE', '').strip()
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    if sys.platform == 'win32':
        local_app_data = os.environ.get('LOCALAPPDATA')
        if local_app_data:
            return Path(local_app_data).expanduser() / 'AutoDrum' / 'revisions'
        return Path.home() / '.cache' / 'autodrum' / 'revisions'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches' / 'AutoDrum' / 'revisions'
    xdg_cache = os.environ.get('XDG_CACHE_HOME')
    if xdg_cache:
        return Path(xdg_cache).expanduser() / 'autodrum' / 'revisions'
    return Path.home() / '.cache' / 'autodrum' / 'revisions'


def _dir_size_bytes(path: Path | None) -> int:
    """Return total byte size of all files under `path`, ignoring transient OS errors."""
    if path is None or not path.is_dir():
        return 0
    total = 0
    try:
        for entry in path.rglob('*'):
            try:
                if entry.is_file():
                    total += entry.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def _stages_from_raw_doc(
    raw_doc: dict[str, Any], files: Sequence[str] = ()
) -> dict[str, dict[str, Any]]:
    """Build fallback stage metadata from `raw_prediction.json` if `job_meta.json` lacks it."""
    rmeta = raw_doc.get('revision_meta') or {}
    bars = raw_doc.get('bars') or ()
    events = raw_doc.get('events') or ()
    quant = raw_doc.get('quantized') or {}
    q_bars = quant.get('score_bars')
    diag = quant.get('diagnostics') or {}

    dur = rmeta.get('duration_seconds')
    audio_info = {'duration': float(dur)} if isinstance(dur, (int, float)) else {}

    bpm = rmeta.get('bpm') or raw_doc.get('bpm')
    num = rmeta.get('numerator')
    den = rmeta.get('denominator')
    meter = raw_doc.get('meter')
    if (num is None or den is None) and isinstance(meter, list) and len(meter) >= 2:
        num, den = meter[0], meter[1]
    if isinstance(bpm, (int, float)) and isinstance(num, int) and isinstance(den, int):
        bar_info: dict[str, Any] = {
            'meter': [int(num), int(den)],
            'bpm': float(bpm),
            'bars': len(q_bars) if isinstance(q_bars, list) else len(bars),
        }
    else:
        bar_info = {}

    if isinstance(q_bars, list):
        notes_count = sum(
            len(bar.get('events') or ())
            for bar in q_bars
            if isinstance(bar, dict)
        )
    else:
        notes_count = len(events)
    quant_info: dict[str, Any] = {'notes': notes_count}
    raw_swing = diag.get('swing')
    if isinstance(raw_swing, dict):
        if raw_swing.get('mode') is not None:
            quant_info['swing'] = raw_swing['mode']
        if raw_swing.get('swing8_feel_ratio') is not None:
            quant_info['swing8'] = raw_swing['swing8_feel_ratio']
    elif raw_swing is not None:
        quant_info['swing'] = raw_swing

    file_names = [Path(fp).name for fp in files]
    return {
        'AudioPrep': {'state': 'done', 'info': audio_info},
        'BarDecoder': {'state': 'done', 'info': bar_info},
        'DrumUNet': {'state': 'done', 'info': {'hits': len(events)}},
        'RhythmQuant': {'state': 'done', 'info': quant_info},
        'ScoreCraft': {'state': 'done', 'info': {'files': file_names}},
    }


@dataclass
class Job:
    id: str
    name: str
    filename: str
    upload: Path | None
    kind: str
    purposes: tuple[str, ...]
    out_dir: Path
    title: str | None = None
    byline: str | None = None
    source_url: str | None = None
    owner_sid: str | None = None
    expires_at: float | None = None
    status: str = 'queued'
    created: float = field(default_factory=time.time)
    download_started: float | None = None
    started: float | None = None
    finished: float | None = None
    stages: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {stage: {'state': 'waiting'} for stage in STAGES}
    )
    files: list[str] = field(default_factory=list)
    error: str | None = None
    warning: str | None = None
    cache_dir: Path | None = None
    cache_bytes: int = 0
    revision: dict[str, Any] = field(default_factory=_default_revision)

    def public(self, *, hosted: bool = False) -> dict[str, Any]:
        raw_history = self.revision.get('history', ())
        current_names = {Path(p).name for p in self.files}
        history: list[dict[str, Any]] = []
        for item in raw_history:
            entry = dict(item)
            if hosted:
                raw_path = entry.pop('path', None)
                if raw_path:
                    fname = Path(raw_path).name
                    entry['filename'] = fname
                    if fname in current_names:
                        entry['download_url'] = (
                            f'/api/jobs/{quote(self.id)}/download?file={quote(fname)}'
                        )
            history.append(entry)

        if hosted:
            public_files = [Path(p).name for p in self.files]
            download_files = [
                {
                    'name': name,
                    'url': f'/api/jobs/{quote(self.id)}/download?file={quote(name)}',
                }
                for name in public_files
            ]
        else:
            public_files = self.files
            download_files = []

        payload: dict[str, Any] = {
            'id': self.id,
            'name': self.name,
            'filename': self.filename,
            'title': self.title,
            'byline': self.byline,
            'source_url': self.source_url,
            'kind': self.kind,
            'purposes': list(self.purposes),
            'out_dir': '' if hosted else str(self.out_dir),
            'status': self.status,
            'download_started': self.download_started,
            'started': self.started,
            'finished': self.finished,
            'stages': self.stages,
            'files': public_files,
            'error': self.error,
            'warning': self.warning,
            'cache_bytes': 0 if hosted else self.cache_bytes,
            'revision': {
                **self.revision,
                'history': history,
            },
        }
        if hosted and self.status == 'done' and public_files:
            payload['download_url'] = f'/api/jobs/{quote(self.id)}/download'
            payload['download_files'] = download_files
        return payload


class App:
    """State shared by request threads, the downloader thread, and the model worker thread."""

    def __init__(
        self,
        make_pipeline: Callable[[], Pipeline],
        output_dir: Path,
        *,
        offline: bool = False,
        hosted: bool = False,
        allow_url_downloads: bool | None = None,
        max_upload_bytes: int | None = _UNSET,
        max_duration_seconds: float | None = _UNSET,
        allowed_hosts: Sequence[str] = (),
        job_ttl_seconds: float = HOSTED_JOB_TTL_SECONDS,
        rate_max_uploads: int = HOSTED_RATE_MAX_UPLOADS,
        rate_window_seconds: float = HOSTED_RATE_WINDOW_SECONDS,
        max_queue_jobs: int = HOSTED_MAX_QUEUE_JOBS,
        revise_max_renders: int = HOSTED_REVISE_MAX_RENDERS,
        revise_window_seconds: float = HOSTED_REVISE_WINDOW_SECONDS,
        video_max_exports: int = HOSTED_VIDEO_MAX_EXPORTS,
        video_window_seconds: float = HOSTED_VIDEO_WINDOW_SECONDS,
        log_file: Path | str | None = None,
        event_log: Callable[[str], None] | None = None,
        donate_dir: Path | str | None = None,
        revise_dir: Path | str | None = None,
        state_dir: Path | str | None = None,
        contrib_dir: Path | str | None = None,
    ) -> None:
        from scorecraft import find_musescore

        self.make_pipeline = make_pipeline
        self.output_dir = output_dir
        self.offline = offline
        self.hosted = hosted
        self.allow_url_downloads = (
            (not hosted) if allow_url_downloads is None else allow_url_downloads
        )
        if max_upload_bytes is _UNSET:
            self.max_upload_bytes: int | None = DEFAULT_HOSTED_MAX_UPLOAD_BYTES if hosted else None
        elif max_upload_bytes is not None and max_upload_bytes <= 0:
            self.max_upload_bytes = None
        else:
            self.max_upload_bytes = max_upload_bytes

        if max_duration_seconds is _UNSET:
            self.max_duration_seconds: float | None = (
                DEFAULT_HOSTED_MAX_DURATION_SECONDS if hosted else None
            )
        elif max_duration_seconds is not None and max_duration_seconds <= 0:
            self.max_duration_seconds = None
        else:
            self.max_duration_seconds = max_duration_seconds
        self.job_ttl_seconds = job_ttl_seconds
        self.rate_max_uploads = rate_max_uploads
        self.rate_window_seconds = rate_window_seconds
        self.max_queue_jobs = max_queue_jobs
        self.revise_max_renders = revise_max_renders
        self.revise_window_seconds = revise_window_seconds
        self.video_max_exports = video_max_exports
        self.video_window_seconds = video_window_seconds
        self.configured_allowed_hosts = tuple(
            item.strip().lower() for item in allowed_hosts if item.strip()
        )
        self.token = secrets.token_urlsafe(18)
        self.upload_dir = Path(tempfile.mkdtemp(prefix='autodrum-uploads-'))
        if hosted and state_dir is not None:
            self._hosted_state_dir: Path | None = Path(state_dir).expanduser().resolve()
            self._hosted_state_dir.mkdir(parents=True, exist_ok=True)
            self.revise_dir = self._hosted_state_dir / 'revise'
            self.revise_dir.mkdir(parents=True, exist_ok=True)
            self._hosted_out_root: Path | None = self._hosted_state_dir / 'outputs'
            self._hosted_out_root.mkdir(parents=True, exist_ok=True)
            self._hosted_sessions_path: Path | None = (
                self._hosted_state_dir / HOSTED_SESSIONS_FILENAME
            )
            self._persistent_revise_dir = True
        elif revise_dir is not None and not hosted:
            self._hosted_state_dir = None
            self.revise_dir = Path(revise_dir).expanduser().resolve()
            self.revise_dir.mkdir(parents=True, exist_ok=True)
            self._hosted_out_root = None
            self._hosted_sessions_path = None
            self._persistent_revise_dir = True
        else:
            self._hosted_state_dir = None
            self.revise_dir = Path(tempfile.mkdtemp(prefix='autodrum-revise-'))
            self._hosted_out_root = (
                Path(tempfile.mkdtemp(prefix='autodrum-hosted-out-')) if hosted else None
            )
            self._hosted_sessions_path = None
            self._persistent_revise_dir = False
        self.musescore = find_musescore() is not None
        self.allowed_hosts: set[str] = set()
        self.jobs: dict[str, Job] = {}
        self.written: set[Path] = set()
        self.warmup: dict[str, Any] = {
            'state': 'loading',
            'step': None,
            'done': 0,
            'total': len(WARMUP_STEPS),
            'device': None,
            'error': None,
        }
        self._lock = threading.Lock()
        self._revise_locks: dict[str, threading.Lock] = {}
        self.batch_order: list[str] = []
        self.batch_manifest_path: Path | None = None
        self._manifest_lock = threading.Lock()
        self._sessions: dict[str, str] = {}
        self._session_seen: dict[str, float] = {}
        self._sessions_last_saved: dict[str, float] = {}
        self._sessions_save_lock = threading.Lock()
        self._ip_uploads: dict[str, list[float]] = {}
        self._feedback_ip_hits: dict[str, list[float]] = {}
        self._feedback_client_hits: dict[str, list[float]] = {}
        self._session_renders: dict[str, list[float]] = {}
        self._session_videos: dict[str, list[float]] = {}
        self._video_export_sem = threading.Semaphore(1 if hosted else 2)
        self._queue: queue.Queue[str] = queue.Queue()
        self._download_queue: queue.Queue[str] = queue.Queue()
        self._closed = False
        self._listeners: list[tuple[queue.Queue[str], str | None]] = []
        self._log_file = Path(log_file).expanduser() if log_file is not None else None
        self._event_log = event_log
        self._log_lock = threading.Lock()
        self._donate_dir = (
            Path(donate_dir).expanduser() if (hosted and donate_dir is not None) else None
        )
        self._donate_assets: dict[str, tuple[bytes, str, str]] = (
            _load_donate_assets(self._donate_dir) if hosted else {}
        )
        if hosted:
            feedback_path = (
                self._hosted_state_dir / FEEDBACK_FILENAME
                if self._hosted_state_dir is not None
                else self.upload_dir / FEEDBACK_FILENAME
            )
            self._feedback_store: FeedbackStore | None = FeedbackStore(feedback_path)
        else:
            self._feedback_store = None
        if hosted and contrib_dir is not None and not offline:
            self._contrib_dir: Path | None = Path(contrib_dir).expanduser().resolve()
            self._contrib_spool: ContribSpool | None = ContribSpool(
                self._contrib_dir, on_event=self.log_event
            )
        else:
            self._contrib_dir = None
            self._contrib_spool = None
        if self.hosted and self._hosted_sessions_path is not None:
            self._restore_hosted_sessions()
        if self._persistent_revise_dir:
            self._restore_persisted_jobs()

    def log_event(self, event: str, **fields: Any) -> None:
        """Emit one compact key=value line for `--hosted` traffic without holding `_lock`."""
        if not (self.hosted or self._log_file is not None or self._event_log is not None):
            return
        ts = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        mode = 'hosted' if self.hosted else 'local'
        parts = [f'{ts} [{mode}] {event}']
        for key, val in fields.items():
            formatted = _safe_log_value(val)
            if formatted is not None:
                parts.append(f'{key}={formatted}')
        line = ' '.join(parts)
        with self._log_lock:
            if self._event_log is not None:
                self._event_log(line)
            elif self.hosted:
                print(line, flush=True)
            if self._log_file is not None:
                try:
                    self._log_file.parent.mkdir(parents=True, exist_ok=True)
                    with self._log_file.open('a', encoding='utf-8') as fp:
                        fp.write(line + '\n')
                except OSError:
                    pass

    # Sessions & hosted limits ------------------------------------------------------------------

    def _session_ttl_seconds(self) -> float:
        return max(float(HOSTED_SESSION_COOKIE_MAX_AGE), float(self.job_ttl_seconds) * 2.0)

    def _save_hosted_sessions(self) -> None:
        if not self.hosted or self._hosted_sessions_path is None:
            return
        now = time.time()
        with self._lock:
            entries = {
                sid: {
                    'token': tok,
                    'seen_at': self._session_seen.get(sid, now),
                }
                for sid, tok in self._sessions.items()
            }
        with self._sessions_save_lock:
            try:
                atomic_write_json(
                    self._hosted_sessions_path,
                    {'version': 1, 'sessions': entries},
                )
                if os.name == 'posix':
                    try:
                        os.chmod(self._hosted_sessions_path, 0o600)
                    except OSError:
                        pass
            except OSError:
                return

    def _touch_session(self, sid: str | None) -> None:
        if not self.hosted or not sid or self._hosted_sessions_path is None:
            return
        now = time.time()
        should_save = False
        with self._lock:
            if sid in self._sessions:
                self._session_seen[sid] = now
                if now - self._sessions_last_saved.get(sid, 0.0) >= 300.0:
                    self._sessions_last_saved[sid] = now
                    should_save = True
        if should_save:
            self._save_hosted_sessions()

    def _restore_hosted_sessions(self) -> None:
        if (
            not self.hosted
            or self._hosted_sessions_path is None
            or not self._hosted_sessions_path.is_file()
        ):
            return
        try:
            data = _read_json(self._hosted_sessions_path)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        raw_sessions = data.get('sessions')
        if not isinstance(raw_sessions, dict):
            return
        now = time.time()
        ttl = self._session_ttl_seconds()
        valid: list[tuple[float, str, str]] = []
        dropped = False
        for sid, entry in raw_sessions.items():
            if not isinstance(sid, str) or not sid or not isinstance(entry, dict):
                dropped = True
                continue
            tok = entry.get('token')
            seen_at = entry.get('seen_at')
            if (
                not isinstance(tok, str)
                or not tok
                or not isinstance(seen_at, (int, float))
            ):
                dropped = True
                continue
            seen_f = float(seen_at)
            if now - seen_f > ttl:
                dropped = True
                continue
            valid.append((seen_f, sid, tok))
        valid.sort(key=lambda item: item[0], reverse=True)
        if len(valid) > MAX_HOSTED_SESSIONS:
            valid = valid[:MAX_HOSTED_SESSIONS]
            dropped = True
        valid.reverse()
        with self._lock:
            for seen_f, sid, tok in valid:
                self._sessions[sid] = tok
                self._session_seen[sid] = seen_f
                self._sessions_last_saved[sid] = seen_f
        if dropped:
            self._save_hosted_sessions()

    def ensure_session(
        self, candidate_sid: str | None, *, client_ip: str | None = None
    ) -> tuple[str, str]:
        created = False
        sessions_count = 0
        should_save = False
        now = time.time()
        with self._lock:
            if candidate_sid and candidate_sid in self._sessions:
                tok = self._sessions[candidate_sid]
                self._session_seen[candidate_sid] = now
                if now - self._sessions_last_saved.get(candidate_sid, 0.0) >= 300.0:
                    self._sessions_last_saved[candidate_sid] = now
                    should_save = True
                out_sid = candidate_sid
            else:
                sid = secrets.token_urlsafe(18)
                token = secrets.token_urlsafe(18)
                if len(self._sessions) >= MAX_HOSTED_SESSIONS:
                    active_sids = {j.owner_sid for j in self.jobs.values() if j.owner_sid}
                    evict = next(
                        (s for s in self._sessions if s not in active_sids),
                        next(iter(self._sessions)),
                    )
                    self._sessions.pop(evict, None)
                    self._session_seen.pop(evict, None)
                    self._sessions_last_saved.pop(evict, None)
                    self._session_renders.pop(evict, None)
                    self._session_videos.pop(evict, None)
                self._sessions[sid] = token
                self._session_seen[sid] = now
                self._sessions_last_saved[sid] = now
                created = True
                should_save = True
                sessions_count = len(self._sessions)
                out_sid, tok = sid, token
        if should_save:
            self._save_hosted_sessions()
        if created and self.hosted:
            self.log_event(
                'session.new',
                sid=_short_id(out_sid),
                ip=client_ip,
                sessions=sessions_count,
            )
        return out_sid, tok

    def session_token(self, sid: str | None) -> str | None:
        if not sid:
            return None
        with self._lock:
            return self._sessions.get(sid)

    def owns_session(self, owner_sid: str | None, req_sid: str | None) -> bool:
        if not self.hosted:
            return True
        if not owner_sid or not req_sid:
            return False
        with self._lock:
            return secrets.compare_digest(req_sid, owner_sid) and req_sid in self._sessions

    def check_feedback_rate_limit(
        self,
        *,
        client_ip: str,
        client_id: str | None,
    ) -> int | None:
        now = time.time()
        with self._lock:
            ip_hits = [
                ts for ts in self._feedback_ip_hits.get(client_ip, [])
                if now - ts < FEEDBACK_DAILY_WINDOW
            ]
            if ip_hits:
                self._feedback_ip_hits[client_ip] = ip_hits
            else:
                self._feedback_ip_hits.pop(client_ip, None)

            ip_burst = [ts for ts in ip_hits if now - ts < FEEDBACK_BURST_WINDOW]
            if len(ip_burst) >= FEEDBACK_BURST_MAX:
                return max(1, int(math.ceil(FEEDBACK_BURST_WINDOW - (now - ip_burst[0]))))
            if len(ip_hits) >= FEEDBACK_DAILY_MAX:
                return max(1, int(math.ceil(FEEDBACK_DAILY_WINDOW - (now - ip_hits[0]))))

            if client_id:
                c_hits = [
                    ts for ts in self._feedback_client_hits.get(client_id, [])
                    if now - ts < FEEDBACK_BURST_WINDOW
                ]
                if c_hits:
                    self._feedback_client_hits[client_id] = c_hits
                else:
                    self._feedback_client_hits.pop(client_id, None)
                if len(c_hits) >= FEEDBACK_BURST_MAX:
                    return max(1, int(math.ceil(FEEDBACK_BURST_WINDOW - (now - c_hits[0]))))
        return None

    def record_feedback_hit(self, *, client_ip: str, client_id: str | None) -> None:
        now = time.time()
        with self._lock:
            ip_hits = [
                ts for ts in self._feedback_ip_hits.get(client_ip, [])
                if now - ts < FEEDBACK_DAILY_WINDOW
            ]
            ip_hits.append(now)
            self._feedback_ip_hits[client_ip] = ip_hits
            if client_id:
                c_hits = [
                    ts for ts in self._feedback_client_hits.get(client_id, [])
                    if now - ts < FEEDBACK_BURST_WINDOW
                ]
                c_hits.append(now)
                self._feedback_client_hits[client_id] = c_hits

    def recent_session_jobs(self, sid: str | None, limit: int = 3) -> list[dict[str, Any]]:
        if not sid:
            return []
        with self._lock:
            matching = [
                j for j in self.jobs.values()
                if j.status != 'removed' and j.owner_sid == sid
            ]
        matching.sort(key=lambda j: j.created, reverse=True)
        out: list[dict[str, Any]] = []
        for job in matching[:limit]:
            out.append({
                'id': _short_id(job.id),
                'name': (job.name or '')[:80],
                'status': job.status,
                'error': (job.error[:160] if job.error else None),
            })
        return out

    def can_reveal(self, target: Path) -> bool:
        """Return True if `target` matches a known result file or finished job output directory."""
        norm_target = os.path.normcase(str(target))
        with self._lock:
            if any(os.path.normcase(str(p)) == norm_target for p in self.written):
                return True
            if self.hosted:
                return False
            jobs = [j for j in self.jobs.values() if j.status == 'done']
        for job in jobs:
            try:
                if os.path.normcase(str(job.out_dir.resolve())) == norm_target:
                    return True
                for fp in job.files:
                    if os.path.normcase(str(Path(fp).resolve())) == norm_target:
                        return True
            except OSError:
                continue
        return False

    def public_text(self, text: str | None) -> str | None:
        if not self.hosted or text is None:
            return text
        roots: list[Path] = [self.upload_dir, self.revise_dir, self.output_dir]
        if self._hosted_state_dir is not None:
            roots.append(self._hosted_state_dir)
        if self._hosted_out_root is not None:
            roots.append(self._hosted_out_root)
        if self._donate_dir is not None:
            roots.append(self._donate_dir)
        if self._contrib_dir is not None:
            roots.append(self._contrib_dir)
        return redact_local_paths(text, extra_roots=roots)

    def public_error(self, exc: BaseException, *, fallback: str = 'internal error') -> str:
        raw = str(exc).strip() or type(exc).__name__
        if not self.hosted:
            return raw
        return self.public_text(raw) or fallback

    def host_allowed(self, host_header: str) -> bool:
        host = host_header.strip().lower()
        if not host:
            return False
        hostname = host.rsplit(':', 1)[0] if (':' in host and not host.endswith(']')) else host
        for pattern in self.allowed_hosts:
            pat = pattern.lower()
            if pat == '*' or fnmatch.fnmatch(host, pat):
                return True
            if self.hosted and ':' not in pat and fnmatch.fnmatch(hostname, pat):
                return True
        return False

    def check_hosted_quota(
        self, sid: str, client_ip: str
    ) -> tuple[HTTPStatus, str, str, int] | None:
        if not self.hosted:
            return None
        self.prune_expired_jobs()
        now = time.time()
        cutoff = now - self.rate_window_seconds
        with self._lock:
            total_active = sum(
                1
                for j in self.jobs.values()
                if j.status in ('queued', 'downloading', 'running')
            )
            if self.max_queue_jobs > 0 and total_active >= self.max_queue_jobs:
                return (
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    'server is busy; please try again in a minute',
                    'server_busy',
                    15,
                )
            active = sum(
                1
                for j in self.jobs.values()
                if j.owner_sid == sid and j.status in ('queued', 'downloading', 'running')
            )
            if active >= HOSTED_MAX_ACTIVE_JOBS:
                return (
                    HTTPStatus.TOO_MANY_REQUESTS,
                    f'too many active jobs in this session (max {HOSTED_MAX_ACTIVE_JOBS})',
                    'session_active_limit',
                    10,
                )
            recent = [ts for ts in self._ip_uploads.get(client_ip, ()) if ts > cutoff]
            if recent:
                self._ip_uploads[client_ip] = recent
            else:
                self._ip_uploads.pop(client_ip, None)
            if self.rate_max_uploads > 0 and len(recent) >= self.rate_max_uploads:
                oldest = min(recent)
                retry_after = max(1, math.ceil((oldest + self.rate_window_seconds) - now))
                return (
                    HTTPStatus.TOO_MANY_REQUESTS,
                    'upload rate limit exceeded; please wait a few minutes and try again',
                    'rate_limit',
                    retry_after,
                )
        return None

    def check_hosted_revise_quota(self, sid: str | None) -> tuple[HTTPStatus, str] | None:
        if not self.hosted or not sid or self.revise_max_renders <= 0:
            return None
        now = time.time()
        cutoff = now - self.revise_window_seconds
        with self._lock:
            recent = [ts for ts in self._session_renders.get(sid, ()) if ts > cutoff]
            if len(recent) >= self.revise_max_renders:
                self._session_renders[sid] = recent
                return (
                    HTTPStatus.TOO_MANY_REQUESTS,
                    'too many score renders; please wait a few seconds',
                )
            recent.append(now)
            self._session_renders[sid] = recent
        return None

    def check_hosted_video_quota(self, sid: str | None) -> tuple[HTTPStatus, str] | None:
        if not self.hosted or not sid or self.video_max_exports <= 0:
            return None
        now = time.time()
        cutoff = now - self.video_window_seconds
        with self._lock:
            recent = [ts for ts in self._session_videos.get(sid, ()) if ts > cutoff]
            if len(recent) >= self.video_max_exports:
                self._session_videos[sid] = recent
                return (
                    HTTPStatus.TOO_MANY_REQUESTS,
                    'too many video exports; please wait a few minutes and try again',
                )
            recent.append(now)
            self._session_videos[sid] = recent
        return None

    def record_hosted_upload(self, client_ip: str) -> None:
        if not self.hosted:
            return
        with self._lock:
            self._ip_uploads.setdefault(client_ip, []).append(time.time())

    def prune_expired_jobs(self) -> None:
        if not self.hosted or self.job_ttl_seconds <= 0:
            return
        now = time.time()
        expired_events: list[tuple[str, str | None]] = []
        rm_dirs: list[Path] = []
        rm_files: list[Path] = []
        remaining_jobs = 0
        sessions_pruned = False
        session_ttl = self._session_ttl_seconds()
        with self._lock:
            expired_ids = [
                jid
                for jid, job in self.jobs.items()
                if job.status in ('done', 'error', 'removed')
                and job.expires_at is not None
                and now >= job.expires_at
            ]
            for jid in expired_ids:
                job = self.jobs.pop(jid)
                self._revise_locks.pop(jid, None)
                if job.upload is not None:
                    rm_files.append(job.upload)
                if job.cache_dir is not None:
                    rm_dirs.append(job.cache_dir)
                if (
                    self._hosted_out_root is not None
                    and job.out_dir.parent == self._hosted_out_root
                ):
                    rm_dirs.append(job.out_dir)
                for fp in job.files:
                    resolved = Path(fp).resolve()
                    self.written.discard(resolved)
                    rm_files.append(resolved)
                expired_events.append((jid, job.owner_sid))
            remaining_jobs = sum(1 for j in self.jobs.values() if j.status != 'removed')
            if self._hosted_sessions_path is not None and self._sessions:
                active_sids = {
                    j.owner_sid
                    for j in self.jobs.values()
                    if j.status != 'removed' and j.owner_sid
                }
                stale_sids = [
                    sid
                    for sid in list(self._sessions)
                    if sid not in active_sids
                    and now - self._session_seen.get(sid, 0.0) > session_ttl
                ]
                for sid in stale_sids:
                    self._sessions.pop(sid, None)
                    self._session_seen.pop(sid, None)
                    self._sessions_last_saved.pop(sid, None)
                    self._session_renders.pop(sid, None)
                    self._session_videos.pop(sid, None)
                sessions_pruned = bool(stale_sids)
        def _cleanup_expired_io() -> None:
            for fp in rm_files:
                try:
                    fp.unlink(missing_ok=True)
                except OSError:
                    pass
            for directory in rm_dirs:
                shutil.rmtree(directory, ignore_errors=True)
            if sessions_pruned:
                self._save_hosted_sessions()

        if rm_files or rm_dirs or sessions_pruned:
            threading.Thread(
                target=_cleanup_expired_io,
                name='autodrum-prune-io',
                daemon=True,
            ).start()
        for jid, owner_sid in expired_events:
            self._publish({'type': 'remove', 'id': jid}, target_sid=owner_sid)
        if expired_events:
            self.log_event('job.expired', count=len(expired_events), remaining=remaining_jobs)

    def _job_message(self, job: Job) -> dict[str, Any]:
        return {'type': 'job', 'job': job.public(hosted=self.hosted)}

    # Live updates ------------------------------------------------------------------------------

    def subscribe(self, sid: str | None = None) -> queue.Queue[str]:
        listener: queue.Queue[str] = queue.Queue()
        with self._lock:
            self._listeners.append((listener, sid))
        return listener

    def unsubscribe(self, listener: queue.Queue[str]) -> None:
        with self._lock:
            self._listeners = [pair for pair in self._listeners if pair[0] is not listener]

    def _publish(self, message: dict[str, Any], *, target_sid: str | None = None) -> None:
        text = json.dumps(message, ensure_ascii=False)
        with self._lock:
            listeners = list(self._listeners)
        for listener, listener_sid in listeners:
            if self.hosted and target_sid is not None and listener_sid != target_sid:
                continue
            listener.put(text)

    def snapshot(self, sid: str | None = None) -> dict[str, Any]:
        self.prune_expired_jobs()
        with self._lock:
            if self.hosted:
                jobs = (
                    [
                        job.public(hosted=True)
                        for job in self.jobs.values()
                        if job.status != 'removed' and job.owner_sid == sid
                    ]
                    if sid
                    else []
                )
            else:
                jobs = [job.public() for job in self.jobs.values() if job.status != 'removed']
            return {
                'now': time.time(),
                'warmup': dict(self.warmup),
                'musescore': self.musescore,
                'offline': self.offline,
                'hosted': self.hosted,
                'url_downloads': self.allow_url_downloads and not self.offline,
                'max_upload_bytes': self.max_upload_bytes,
                'max_duration_seconds': self.max_duration_seconds,
                'max_active_jobs': HOSTED_MAX_ACTIVE_JOBS if self.hosted else None,
                'session_ok': bool(sid and sid in self._sessions) if self.hosted else True,
                'output_dir': '' if self.hosted else str(self.output_dir),
                'donate': [key for key in DONATE_KEYS if key in self._donate_assets],
                'feedback': bool(self.hosted),
                'jobs': jobs,
            }

    # Jobs --------------------------------------------------------------------------------------

    def add_job(
        self, job_id: str, filename: str, upload: Path, *, kind: str,
        purposes: tuple[str, ...], out_dir: Path, title: str | None = None,
        byline: str | None = None, owner_sid: str | None = None,
        client_ip: str | None = None, size_bytes: int | None = None,
        duration_seconds: float | None = None,
    ) -> Job:
        with self._lock:
            job = Job(
                id=job_id,
                name=self._unique_name(filename, out_dir, title),
                filename=filename,
                upload=upload,
                kind=kind,
                purposes=purposes,
                out_dir=out_dir,
                title=title,
                byline=byline,
                owner_sid=owner_sid,
            )
            self.jobs[job_id] = job
            active_queue = sum(
                1 for j in self.jobs.values() if j.status in ('queued', 'downloading', 'running')
            )
            message = self._job_message(job)
        self._queue.put(job_id)
        self._publish(message, target_sid=owner_sid)
        if self.hosted:
            self.log_event(
                'job.queued',
                job=_short_id(job_id),
                sid=_short_id(owner_sid),
                ip=client_ip,
                kind=kind,
                ext=PurePosixPath(filename).suffix.lower() or None,
                size=_format_bytes(size_bytes) if size_bytes is not None else None,
                duration=f'{round(duration_seconds)}s' if duration_seconds is not None else None,
                purposes=','.join(purposes),
                queue=active_queue,
            )
        return job

    def add_url_job(
        self, job_id: str, url: str, *, kind: str, purposes: tuple[str, ...],
        out_dir: Path, title: str | None = None, byline: str | None = None,
        owner_sid: str | None = None, client_ip: str | None = None,
    ) -> Job:
        display = title or fetch.url_fallback_name(url)
        with self._lock:
            job = Job(
                id=job_id,
                name=self._unique_name(display, out_dir, title),
                filename=display,
                upload=None,
                kind=kind,
                purposes=purposes,
                out_dir=out_dir,
                title=title,
                byline=byline,
                source_url=url,
                owner_sid=owner_sid,
            )
            self.jobs[job_id] = job
            active_queue = sum(
                1 for j in self.jobs.values() if j.status in ('queued', 'downloading', 'running')
            )
            message = self._job_message(job)
        self._download_queue.put(job_id)
        self._publish(message, target_sid=owner_sid)
        if self.hosted:
            self.log_event(
                'job.queued',
                job=_short_id(job_id),
                sid=_short_id(owner_sid),
                ip=client_ip,
                kind=kind,
                source='url',
                purposes=','.join(purposes),
                queue=active_queue,
            )
        return job

    def _unique_name(
        self, filename: str, out_dir: Path, title: str | None = None,
        *, exclude_id: str | None = None,
    ) -> str:
        # Folders often hold many files with the same name (e.g. every song is `audio.mp3`).
        path = PurePosixPath(filename)
        raw_stem = (title or path.stem).translate(_UNSAFE_NAME_CHARS).strip(' .') or 'song'
        stem = _trim_stem_bytes(raw_stem, 160) or 'song'
        taken = {
            job.name for job in self.jobs.values()
            if job.id != exclude_id and job.out_dir == out_dir and job.status != 'removed'
        }
        if stem not in taken:
            return stem
        parent = path.parent.name.translate(_UNSAFE_NAME_CHARS)
        if parent:
            prefixed = _trim_stem_bytes(f'{parent}_{raw_stem}', 160) or stem
            if prefixed not in taken:
                return prefixed
        base = _trim_stem_bytes(stem, 150) or 'song'
        n = 2
        while f'{base}-{n}' in taken:
            n += 1
        return f'{base}-{n}'

    def _is_managed_cache_dir(self, path: Path | None) -> bool:
        if path is None:
            return False
        try:
            return path.resolve().parent == self.revise_dir.resolve()
        except OSError:
            return False

    def _discard_unreferenced_written_locked(self, candidate_files: Sequence[str]) -> None:
        if not candidate_files:
            return
        still_used = {
            Path(p).resolve()
            for j in self.jobs.values()
            if j.status != 'removed'
            for p in j.files
        }
        for fp in candidate_files:
            resolved = Path(fp).resolve()
            if resolved not in still_used:
                self.written.discard(resolved)

    def _save_job_meta(self, job: Job) -> None:
        if not self._persistent_revise_dir:
            return
        with self._lock:
            cache_dir = job.cache_dir
            if (
                job.status == 'removed'
                or cache_dir is None
                or not cache_dir.is_dir()
                or not self._is_managed_cache_dir(cache_dir)
            ):
                return
            revise_lock = self._revise_locks.get(job.id)
            meta = {
                'version': 1,
                'id': job.id,
                'name': job.name,
                'filename': job.filename,
                'kind': job.kind,
                'purposes': list(job.purposes),
                'out_dir': str(job.out_dir),
                'title': job.title,
                'byline': job.byline,
                'source_url': job.source_url,
                'owner_sid': job.owner_sid,
                'expires_at': job.expires_at,
                'created': job.created,
                'started': job.started,
                'finished': job.finished,
                'files': list(job.files),
                'warning': job.warning,
                'stages': job.stages,
                'revision': {
                    'exported_score': bool(job.revision.get('exported_score', False)),
                    'exported_video': bool(job.revision.get('exported_video', False)),
                    'exported_contrib': bool(job.revision.get('exported_contrib', False)),
                    'latest_contrib_id': job.revision.get('latest_contrib_id'),
                    'updated_at': job.revision.get('updated_at'),
                    'history': list(job.revision.get('history') or ())[-50:],
                },
            }
        size = 0
        with revise_lock if revise_lock is not None else nullcontext():
            if not cache_dir.is_dir():
                return
            try:
                atomic_write_json(cache_dir / JOB_META_FILENAME, meta)
            except OSError:
                pass
            size = _dir_size_bytes(cache_dir)
        with self._lock:
            if job.status != 'removed' and job.cache_dir == cache_dir:
                job.cache_bytes = size

    def _restore_persisted_jobs(self) -> None:
        if (self.hosted and self._hosted_state_dir is None) or not self.revise_dir.is_dir():
            return
        now = time.time()
        pruned = 0
        restored: list[Job] = []
        restored_ids: set[str] = set()

        def _cleanup_hosted_orphan(cache_path: Path) -> None:
            if not self.hosted:
                return
            shutil.rmtree(cache_path, ignore_errors=True)
            if self._hosted_out_root is not None:
                shutil.rmtree(self._hosted_out_root / cache_path.name, ignore_errors=True)

        for child in sorted(self.revise_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            if self.hosted and not (
                (child / 'raw_prediction.json').is_file()
                and (child / JOB_META_FILENAME).is_file()
            ):
                _cleanup_hosted_orphan(child)
                pruned += 1
                continue
            if not (child / 'raw_prediction.json').is_file():
                continue
            try:
                meta_path = child / JOB_META_FILENAME
                raw_meta = _read_json(meta_path) if meta_path.is_file() else {}
                meta = raw_meta if isinstance(raw_meta, dict) else {}
                jid = child.name

                owner_sid: str | None = None
                expires_at: float | None = None
                if self.hosted:
                    raw_owner = meta.get('owner_sid')
                    if not isinstance(raw_owner, str) or raw_owner not in self._sessions:
                        _cleanup_hosted_orphan(child)
                        pruned += 1
                        continue
                    owner_sid = raw_owner

                raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, _swing = (
                    _load_active_revision(child)
                )
                fallback_title = meta.get('title') or meta.get('name') or child.name
                orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
                    raw_doc,
                    draft,
                    fallback_title=str(fallback_title) if fallback_title else child.name,
                    fallback_byline=meta.get('byline'),
                )
                meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
                diff = compute_revision_diff(
                    original_bars,
                    bars,
                    auto_breaks,
                    system_breaks,
                    meta_changed=meta_changed,
                )
                rmeta = raw_doc.get('revision_meta') or {}
                raw_kind = str(meta.get('kind') or rmeta.get('kind') or 'song')
                kind = 'drums' if raw_kind == 'drums' else 'song'
                raw_purposes = meta.get('purposes')
                if isinstance(raw_purposes, list):
                    purposes = tuple(
                        str(p) for p in raw_purposes if isinstance(p, str) and p in PURPOSES
                    )
                else:
                    purposes = ()
                if not purposes:
                    purposes = ('read',)
                raw_files = meta.get('files')
                try:
                    mtime = (child / 'raw_prediction.json').stat().st_mtime
                except OSError:
                    mtime = time.time()
                created = (
                    float(meta['created'])
                    if isinstance(meta.get('created'), (int, float))
                    else mtime
                )
                started = (
                    float(meta['started'])
                    if isinstance(meta.get('started'), (int, float))
                    else None
                )
                finished = (
                    float(meta['finished'])
                    if isinstance(meta.get('finished'), (int, float))
                    else mtime
                )
                if self.hosted:
                    raw_exp = meta.get('expires_at')
                    expires_at = (
                        float(raw_exp)
                        if isinstance(raw_exp, (int, float))
                        else (finished + self.job_ttl_seconds)
                    )
                    if self.job_ttl_seconds > 0 and now >= expires_at:
                        _cleanup_hosted_orphan(child)
                        pruned += 1
                        continue
                    assert self._hosted_out_root is not None
                    out_dir = (self._hosted_out_root / jid).resolve()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    files = []
                    for p in raw_files if isinstance(raw_files, list) else ():
                        if not isinstance(p, str) or not p.strip():
                            continue
                        cand = (out_dir / Path(p).name).resolve()
                        if cand.parent == out_dir and cand.is_file():
                            files.append(str(cand))
                else:
                    raw_out = meta.get('out_dir')
                    out_dir = (
                        Path(raw_out).expanduser()
                        if isinstance(raw_out, str) and raw_out.strip()
                        else self.output_dir
                    )
                    files = (
                        [str(p) for p in raw_files if isinstance(p, str) and p.strip()]
                        if isinstance(raw_files, list)
                        else []
                    )
                raw_stages = meta.get('stages')
                if (
                    isinstance(raw_stages, dict)
                    and all(
                        isinstance(raw_stages.get(stage), dict)
                        and isinstance(raw_stages[stage].get('state'), str)
                        for stage in STAGES
                    )
                ):
                    stages = {stage: dict(raw_stages[stage]) for stage in STAGES}
                else:
                    stages = _stages_from_raw_doc(raw_doc, files)
                meta_rev = meta.get('revision') if isinstance(meta.get('revision'), dict) else {}
                ts_candidates = [
                    float(val)
                    for val in (
                        (draft or {}).get('updated_at'),
                        meta_rev.get('updated_at'),
                    )
                    if isinstance(val, (int, float))
                ]
                raw_history = meta_rev.get('history')
                history = (
                    [dict(item) for item in raw_history[-50:] if isinstance(item, dict)]
                    if isinstance(raw_history, list)
                    else []
                )
                rev = {
                    **_default_revision(),
                    'revisable': True,
                    'modified': diff['modified'],
                    'added': diff['added'],
                    'deleted': diff['deleted'],
                    'layout_changed': bool(diff['layout_changed']),
                    'layout_approved': bool((draft or {}).get('layout_approved', False)),
                    'meta_changed': bool(diff.get('meta_changed')),
                    'updated_at': max(ts_candidates) if ts_candidates else None,
                    'exported_score': bool(meta_rev.get('exported_score', False)),
                    'exported_video': bool(meta_rev.get('exported_video', False)),
                    'exported_contrib': bool(meta_rev.get('exported_contrib', False)),
                    'latest_contrib_id': meta_rev.get('latest_contrib_id'),
                    'history': history,
                }
                fallback_name = _trim_stem_bytes(
                    orig_title.translate(_UNSAFE_NAME_CHARS).strip(' .') or jid, 160
                )
                job_name = (
                    str(meta['name']).strip()
                    if isinstance(meta.get('name'), str) and meta['name'].strip()
                    else fallback_name
                )
                job_filename = (
                    str(meta['filename']).strip()
                    if isinstance(meta.get('filename'), str) and meta['filename'].strip()
                    else orig_title
                )
                raw_title = meta.get('title') if 'title' in meta else (orig_title or None)
                raw_byline = meta.get('byline') if 'byline' in meta else (orig_byline or None)
                clean_title = str(raw_title) if isinstance(raw_title, str) and raw_title else None
                clean_byline = (
                    str(raw_byline) if isinstance(raw_byline, str) and raw_byline else None
                )
                src_url = meta.get('source_url')
                warn_text = meta.get('warning')
                restored_ids.add(jid)
                restored.append(
                    Job(
                        id=jid,
                        name=job_name,
                        filename=job_filename,
                        upload=None,
                        kind=kind,
                        purposes=purposes,
                        out_dir=out_dir,
                        title=clean_title,
                        byline=clean_byline,
                        source_url=src_url if isinstance(src_url, str) else None,
                        owner_sid=owner_sid,
                        expires_at=expires_at,
                        status='done',
                        created=created,
                        started=started,
                        finished=finished,
                        stages=stages,
                        files=files,
                        warning=warn_text if isinstance(warn_text, str) else None,
                        cache_dir=child,
                        cache_bytes=_dir_size_bytes(child),
                        revision=rev,
                    )
                )
            except Exception:
                if self.hosted:
                    _cleanup_hosted_orphan(child)
                    pruned += 1
                continue

        if self.hosted and self._hosted_out_root is not None and self._hosted_out_root.is_dir():
            for out_child in list(self._hosted_out_root.iterdir()):
                if out_child.name not in restored_ids:
                    shutil.rmtree(out_child, ignore_errors=True)
                    pruned += 1

        restored.sort(key=lambda item: item.finished or item.created)
        with self._lock:
            for job in restored:
                self.jobs[job.id] = job
                self._revise_locks.setdefault(job.id, threading.Lock())
                for fp in job.files:
                    resolved = Path(fp).resolve()
                    if resolved.exists():
                        self.written.add(resolved)
        if self.hosted and (self._sessions or restored or pruned):
            self.log_event(
                'state.restored',
                sessions=len(self._sessions),
                jobs=len(restored),
                pruned=pruned,
            )

    def remove_job(self, job_id: str, *, owner_sid: str | None = None) -> bool:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None or job.status not in ('queued', 'done', 'error'):
                return False
            if self.hosted and job.owner_sid != owner_sid:
                return False
            job.status = 'removed'
            upload = job.upload
            cache_dir = job.cache_dir
            revise_lock = self._revise_locks.pop(job_id, None)
            job.cache_dir = None
            job.cache_bytes = 0
            job.revision['revisable'] = False
            hosted_out = (
                job.out_dir
                if (
                    self._hosted_out_root is not None
                    and job.out_dir.parent == self._hosted_out_root
                )
                else None
            )
            old_files = list(job.files)
            self._discard_unreferenced_written_locked(old_files)
            if self.hosted:
                job.expires_at = time.time() + self.job_ttl_seconds
            job_owner = job.owner_sid
        if upload is not None:
            upload.unlink(missing_ok=True)
        if self._is_managed_cache_dir(cache_dir):
            with revise_lock if revise_lock is not None else nullcontext():
                assert cache_dir is not None
                shutil.rmtree(cache_dir, ignore_errors=True)
        if hosted_out is not None:
            shutil.rmtree(hosted_out, ignore_errors=True)
        self._publish({'type': 'remove', 'id': job_id}, target_sid=job_owner)
        if self.hosted:
            self.log_event('job.removed', job=_short_id(job_id), sid=_short_id(job_owner))
        return True

    def clear_finished_jobs(self, *, owner_sid: str | None = None) -> tuple[int, int]:
        removals: list[
            tuple[str, str | None, Path | None, Path | None, threading.Lock | None, Path | None]
        ] = []
        freed_bytes = 0
        with self._lock:
            targets = [
                job
                for job in self.jobs.values()
                if job.status in ('done', 'error')
                and (not self.hosted or job.owner_sid == owner_sid)
            ]
            for job in targets:
                if self._is_managed_cache_dir(job.cache_dir):
                    freed_bytes += job.cache_bytes
                job.status = 'removed'
                upload = job.upload
                cache_dir = job.cache_dir
                revise_lock = self._revise_locks.pop(job.id, None)
                job.cache_dir = None
                job.cache_bytes = 0
                job.revision['revisable'] = False
                hosted_out = (
                    job.out_dir
                    if (
                        self._hosted_out_root is not None
                        and job.out_dir.parent == self._hosted_out_root
                    )
                    else None
                )
                self._discard_unreferenced_written_locked(list(job.files))
                if self.hosted:
                    job.expires_at = time.time() + self.job_ttl_seconds
                removals.append((job.id, job.owner_sid, upload, cache_dir, revise_lock, hosted_out))
        for jid, job_owner, upload, cache_dir, revise_lock, hosted_out in removals:
            if upload is not None:
                upload.unlink(missing_ok=True)
            if self._is_managed_cache_dir(cache_dir):
                with revise_lock if revise_lock is not None else nullcontext():
                    assert cache_dir is not None
                    shutil.rmtree(cache_dir, ignore_errors=True)
            if hosted_out is not None:
                shutil.rmtree(hosted_out, ignore_errors=True)
            self._publish({'type': 'remove', 'id': jid}, target_sid=job_owner)
        if self.hosted and removals:
            self.log_event(
                'job.cleared',
                sid=_short_id(owner_sid),
                count=len(removals),
            )
        return len(removals), freed_bytes

    def mount_revision(
        self,
        cache_dir: Path | str,
        *,
        out_dir: Path | None = None,
        name: str | None = None,
        job_id: str | None = None,
        batch: bool = False,
    ) -> Job:
        """Mount a persistent disk revision workspace as a done job without running models."""
        resolved = Path(cache_dir).resolve()
        if not (resolved / 'raw_prediction.json').is_file():
            raise FileNotFoundError(f'missing raw_prediction.json in {resolved}')
        raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, _swing = (
            _load_active_revision(resolved)
        )
        rmeta = raw_doc.get('revision_meta') or {}
        orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
            raw_doc,
            draft,
            fallback_title=name or resolved.stem,
        )
        meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
        diff = compute_revision_diff(
            original_bars,
            bars,
            auto_breaks,
            system_breaks,
            meta_changed=meta_changed,
        )
        raw_stem = (
            (name or active_title or resolved.stem).translate(_UNSAFE_NAME_CHARS).strip(' .')
        )
        job_name = _trim_stem_bytes(raw_stem, 160) or 'score'
        target_out = (out_dir if out_dir is not None else resolved.parent).resolve()
        jid = job_id or uuid.uuid4().hex[:8]
        kind = str(rmeta.get('kind') or 'song')
        rev = {
            **_default_revision(),
            'revisable': True,
            'modified': diff['modified'],
            'added': diff['added'],
            'deleted': diff['deleted'],
            'layout_changed': bool(diff['layout_changed']),
            'layout_approved': bool((draft or {}).get('layout_approved', False)),
            'meta_changed': bool(diff.get('meta_changed')),
            'updated_at': (draft or {}).get('updated_at'),
        }
        job = Job(
            id=jid,
            name=job_name,
            filename=f'{job_name}.json',
            upload=None,
            kind=kind,
            purposes=('read', 'edit', 'daw', 'dev'),
            out_dir=target_out,
            title=orig_title,
            byline=orig_byline or None,
            status='done',
            finished=time.time(),
            stages={stage: {'state': 'done'} for stage in STAGES},
            cache_dir=resolved,
            revision=rev,
        )
        with self._lock:
            self.jobs[jid] = job
            self._revise_locks.setdefault(jid, threading.Lock())
            if batch and jid not in self.batch_order:
                self.batch_order.append(jid)
            if self.warmup.get('state') == 'loading':
                self.warmup.update({'state': 'ready', 'step': None, 'done': len(WARMUP_STEPS)})
        return job

    def batch_summary(self) -> dict[str, Any]:
        """Return ordered metadata and layout approval state for mounted batch workspaces."""
        with self._lock:
            order = list(self.batch_order)
            entries = [
                (jid, self.jobs.get(jid), self._revise_locks.get(jid))
                for jid in order
            ]
            manifest_path = (
                str(self.batch_manifest_path) if self.batch_manifest_path is not None else None
            )

        items: list[dict[str, Any]] = []
        for jid, job, lock in entries:
            if job is None or job.cache_dir is None:
                continue
            cache_dir = job.cache_dir
            raw_path = cache_dir / 'raw_prediction.json'
            if not raw_path.is_file():
                continue

            draft_p = cache_dir / 'draft.json'
            with lock if lock is not None else nullcontext():
                raw_doc = _read_json(raw_path)
                draft = _read_json(draft_p) if draft_p.is_file() else None

            rmeta = raw_doc.get('revision_meta') or {}
            q_bars = (raw_doc.get('quantized') or {}).get('score_bars')
            bar_count = len(
                q_bars
                if isinstance(q_bars, list)
                else (raw_doc.get('bars') or (draft or {}).get('bars') or ())
            )
            auto_breaks = list(rmeta.get('auto_system_breaks') or ())
            sys_breaks = (
                normalize_system_breaks(draft.get('system_breaks'), bar_count)
                if draft is not None
                else None
            )
            eff_breaks = list(auto_breaks) if sys_breaks is None else list(sys_breaks)
            _orig_t, _orig_b, active_title, active_byline = _resolve_header_meta(
                raw_doc,
                draft,
                fallback_title=job.title or job.name,
                fallback_byline=job.byline,
            )
            items.append({
                'id': jid,
                'title': active_title,
                'byline': active_byline,
                'bar_count': bar_count,
                'layout_approved': bool((draft or {}).get('layout_approved', False)),
                'layout_changed': sys_breaks is not None and list(sys_breaks) != auto_breaks,
                'auto_system_breaks': auto_breaks,
                'system_breaks': list(sys_breaks) if sys_breaks is not None else None,
                'effective_system_breaks': eff_breaks,
                'updated_at': (draft or {}).get('updated_at'),
            })
        approved_count = sum(1 for item in items if item['layout_approved'])
        return {
            'items': items,
            'approved_count': approved_count,
            'total_count': len(items),
            'manifest_path': manifest_path,
        }

    def sync_batch_manifest(self) -> dict[str, Any]:
        """Recompute batch summary and atomically persist `layout_ground_truth.json`."""
        with self._manifest_lock:
            summary = self.batch_summary()
            if self.batch_manifest_path is not None and summary['items']:
                atomic_write_json(
                    self.batch_manifest_path,
                    {
                        'version': 1,
                        'updated_at': time.time(),
                        'approved_count': summary['approved_count'],
                        'total_count': summary['total_count'],
                        'songs': {item['id']: item for item in summary['items']},
                    },
                )
            return summary

    def revise_target(self, job_id: str) -> tuple[Job, Path, threading.Lock] | None:
        with self._lock:
            job = self.jobs.get(job_id)
            if (
                job is None
                or job.status != 'done'
                or job.cache_dir is None
                or not (job.cache_dir / 'raw_prediction.json').is_file()
            ):
                return None
            lock = self._revise_locks.setdefault(job_id, threading.Lock())
            return job, job.cache_dir, lock

    def _prune_revise_cache(self) -> None:
        revise_root = self.revise_dir.resolve()
        evictions: list[tuple[Path, str | None, dict[str, Any]]] = []
        max_cached = HOSTED_MAX_CACHED_JOBS if self.hosted else MAX_CACHED_JOBS
        with self._lock:
            cached = [
                j
                for j in self.jobs.values()
                if j.cache_dir is not None
                and j.revision.get('revisable')
                and j.cache_dir.resolve().parent == revise_root
            ]
            if len(cached) <= max_cached:
                return
            candidates = sorted(
                (
                    j
                    for j in cached
                    if j.revision.get('modified', 0) == 0
                    and j.revision.get('added', 0) == 0
                    and j.revision.get('deleted', 0) == 0
                    and not j.revision.get('layout_changed')
                    and not j.revision.get('history')
                ),
                key=lambda item: item.finished or item.created,
            )
            excess = len(cached) - max_cached
            for victim in candidates[:excess]:
                if (
                    victim.cache_dir is not None
                    and victim.cache_dir.resolve().parent == revise_root
                ):
                    victim_dir = victim.cache_dir
                    victim.cache_dir = None
                    victim.cache_bytes = 0
                    victim.revision['revisable'] = False
                    evictions.append(
                        (victim_dir, victim.owner_sid, self._job_message(victim))
                    )
        for directory, owner_sid, msg in evictions:
            shutil.rmtree(directory, ignore_errors=True)
            self._publish(msg, target_sid=owner_sid)

    # Worker ------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._contrib_spool is not None:
            self._contrib_spool.start()
        threading.Thread(target=self._work, name='autodrum-worker', daemon=True).start()
        threading.Thread(
            target=self._download_work, name='autodrum-downloader', daemon=True
        ).start()

    def close(self) -> None:
        self._closed = True
        if self._contrib_spool is not None:
            self._contrib_spool.close()
        if self.hosted:
            self.log_event('server.stop')
        shutil.rmtree(self.upload_dir, ignore_errors=True)
        if not self._persistent_revise_dir:
            shutil.rmtree(self.revise_dir, ignore_errors=True)
        if self._hosted_out_root is not None and self._hosted_state_dir is None:
            shutil.rmtree(self._hosted_out_root, ignore_errors=True)

    def _download_work(self) -> None:
        while True:
            job_id = self._download_queue.get()
            with self._lock:
                job = self.jobs.get(job_id)
                if (
                    self._closed
                    or job is None
                    or job.status != 'queued'
                    or job.source_url is None
                ):
                    continue
                job.status = 'downloading'
                job.download_started = time.time()
                source_url = job.source_url
                owner_sid = job.owner_sid
                message = self._job_message(job)
            self._publish(message, target_sid=owner_sid)

            try:
                media = fetch.download_media(source_url, self.upload_dir, job_id)
            except Exception as exc:
                self._finish(job, error=self.public_error(exc, fallback='download failed'))
                continue

            if self.hosted:
                problem: str | None = None
                try:
                    size = media.path.stat().st_size
                except OSError:
                    size = 0
                if self.max_upload_bytes is not None and size > self.max_upload_bytes:
                    limit_mb = self.max_upload_bytes / (1024 * 1024)
                    problem = f'downloaded media too large (max {limit_mb:g} MB)'
                elif self.max_duration_seconds is not None:
                    duration = _probe_audio_duration(
                        media.path, max_probe_seconds=self.max_duration_seconds
                    )
                    if duration is None:
                        problem = 'could not read audio duration; upload a valid audio file'
                    elif duration > self.max_duration_seconds:
                        problem = (
                            f'audio too long ({duration:.0f}s; '
                            f'max {self.max_duration_seconds:.0f}s)'
                        )
                if problem is not None:
                    media.path.unlink(missing_ok=True)
                    self._finish(job, error=problem)
                    continue

            with self._lock:
                if self._closed or job.status == 'removed':
                    media.path.unlink(missing_ok=True)
                    continue
                job.upload = media.path
                job.download_started = None
                job.status = 'queued'
                if job.title is None and media.title:
                    cleaned_title = _clean_text(media.title)
                    if cleaned_title:
                        job.title = cleaned_title
                        job.filename = cleaned_title
                        job.name = self._unique_name(
                            job.filename, job.out_dir, job.title, exclude_id=job.id
                        )
                message = self._job_message(job)
            self._publish(message, target_sid=owner_sid)
            self._queue.put(job_id)

    def _set_warmup(self, **changes: Any) -> None:
        with self._lock:
            self.warmup.update(changes)
            message = {'type': 'warmup', 'warmup': dict(self.warmup)}
        self._publish(message)

    def _on_warmup(self, step: str, state: str) -> None:
        with self._lock:
            if state == 'running':
                self.warmup['step'] = step
            else:
                self.warmup['done'] += 1
            message = {'type': 'warmup', 'warmup': dict(self.warmup)}
        self._publish(message)

    def _work(self) -> None:
        pipeline: Pipeline | None = None
        t0 = time.perf_counter()
        try:
            pipeline = self.make_pipeline()
            pipeline.warmup(self._on_warmup)
            dev = pipeline.transcriber.device.type
            if self.hosted:
                _release_hosted_gpu_cache()
            self._set_warmup(state='ready', step=None, device=dev)
            if self.hosted:
                self.log_event(
                    'warmup.ready', device=dev, elapsed=f'{time.perf_counter() - t0:.1f}s'
                )
        except Exception as exc:
            pipeline = None
            if self.hosted:
                _release_hosted_gpu_cache()
            err_msg = self.public_error(exc, fallback='models failed to load')
            self._set_warmup(state='error', error=err_msg)
            if self.hosted:
                self.log_event('warmup.error', error=err_msg)
        while True:
            job = self.jobs.get(self._queue.get())
            if job is None or job.status != 'queued':
                continue
            if pipeline is None:
                self._finish(job, error=f"models failed to load: {self.warmup['error']}")
                continue
            self._run(pipeline, job)

    def _run(self, pipeline: Pipeline, job: Job) -> None:
        with self._lock:
            job.status = 'running'
            job.started = time.time()
            wait_s = max(0.0, job.started - job.created)
            owner_sid = job.owner_sid
            message = self._job_message(job)
        self._publish(message, target_sid=owner_sid)
        if self.hosted:
            self.log_event(
                'job.start',
                job=_short_id(job.id),
                sid=_short_id(owner_sid),
                kind=job.kind,
                wait=f'{wait_s:.1f}s',
            )

        def report(stage: str, state: str, info: dict[str, Any]) -> None:
            now = time.time()
            clean_info = info
            if self.hosted and isinstance(info, dict) and isinstance(info.get('warning'), str):
                clean_info = {**info, 'warning': self.public_text(info['warning'])}
            with self._lock:
                prev = job.stages.get(stage, {})
                entry: dict[str, Any] = {'state': state}
                if state == 'running':
                    entry['started'] = prev.get('started') or now
                    if clean_info:
                        entry['info'] = clean_info
                else:
                    started = prev.get('started')
                    entry['info'] = clean_info
                    entry['seconds'] = clean_info.get('seconds') or (
                        now - started if started else None
                    )
                job.stages[stage] = entry
                message = self._job_message(job)
            self._publish(message, target_sid=owner_sid)

        kind = 'drums' if job.kind == 'drums' else 'song'
        formats = frozenset(fmt for purpose in job.purposes for fmt in PURPOSES[purpose])
        job_cache = self.revise_dir / job.id
        options = RunOptions(
            kind=kind,
            formats=formats,
            title=job.title,
            byline=job.byline,
            cache_dir=job_cache,
            scrub_paths=self.hosted,
            copy_source_video=True,
            max_duration_seconds=self.max_duration_seconds if self.hosted else None,
        )
        try:
            assert job.upload is not None
            run = pipeline.run(job.upload, job.out_dir, options, name=job.name, report=report)
        except Exception as exc:
            shutil.rmtree(job_cache, ignore_errors=True)
            self._finish(job, error=self.public_error(exc, fallback='transcription failed'))
        else:
            if not self.musescore:
                from scorecraft import find_musescore

                if find_musescore() is not None:
                    with self._lock:
                        self.musescore = True
            if (job_cache / 'raw_prediction.json').is_file():
                self._finish(job, files=run.files, warning=run.warning, cache_dir=job_cache)
                self._prune_revise_cache()
            else:
                shutil.rmtree(job_cache, ignore_errors=True)
                self._finish(job, files=run.files, warning=run.warning)
        finally:
            if job.upload is not None:
                job.upload.unlink(missing_ok=True)
            if self.hosted:
                _release_hosted_gpu_cache()
        self.prune_expired_jobs()

    def _finish(
        self, job: Job, *, error: str | None = None, files: list[Path] | None = None,
        warning: str | None = None, cache_dir: Path | None = None,
    ) -> None:
        initial_cache_bytes = _dir_size_bytes(cache_dir) if cache_dir is not None else 0
        with self._lock:
            job.status = 'error' if error else 'done'
            job.error = self.public_text(error)
            job.warning = self.public_text(warning)
            job.download_started = None
            job.finished = time.time()
            if self.hosted:
                job.expires_at = job.finished + self.job_ttl_seconds
            job.files = [str(p) for p in files or []]
            job.cache_dir = cache_dir
            job.cache_bytes = initial_cache_bytes
            if cache_dir is not None:
                job.revision['revisable'] = True
            self.written.update(p.resolve() for p in files or [])
            owner_sid = job.owner_sid
            clean_err = job.error
            clean_warn = job.warning
            n_files = len(job.files)
            elapsed_s = max(0.0, job.finished - (job.started or job.created))
            job_id = job.id
        if cache_dir is not None and self._persistent_revise_dir:
            self._save_job_meta(job)
        if self.hosted:
            self._touch_session(owner_sid)
        with self._lock:
            message = self._job_message(job)
        self._publish(message, target_sid=owner_sid)
        if self.hosted:
            if clean_err:
                self.log_event(
                    'job.error',
                    job=_short_id(job_id),
                    sid=_short_id(owner_sid),
                    elapsed=f'{elapsed_s:.1f}s',
                    error=clean_err,
                )
            else:
                self.log_event(
                    'job.done',
                    job=_short_id(job_id),
                    sid=_short_id(owner_sid),
                    elapsed=f'{elapsed_s:.1f}s',
                    files=n_files,
                    warning=clean_warn,
                )


def pick_folder(initial: str | None = None) -> tuple[str, str | None]:
    """Show the system folder dialog on this machine; returns (ok|cancelled|unsupported, path)."""
    start = initial if initial and Path(initial).is_dir() else None
    if sys.platform == 'darwin':
        script = 'POSIX path of (choose folder'
        if start:
            escaped = start.replace('\\', '\\\\').replace('"', '\\"')
            script += f' default location (POSIX file "{escaped}")'
        cmd = ['osascript', '-e', script + ')']
    elif sys.platform == 'win32':
        preset = f"$d.SelectedPath = '{start.replace(chr(39), chr(39) * 2)}';" if start else ''
        cmd = [
            'powershell', '-NoProfile', '-STA', '-Command',
            '[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;'
            'Add-Type -AssemblyName System.Windows.Forms;'
            '$d = New-Object System.Windows.Forms.FolderBrowserDialog;'
            f"{preset}if ($d.ShowDialog() -eq 'OK') {{ $d.SelectedPath }}",
        ]
    elif shutil.which('zenity'):
        cmd = ['zenity', '--file-selection', '--directory']
        if start:
            cmd.append(f'--filename={start}/')
    elif shutil.which('kdialog'):
        cmd = ['kdialog', '--getexistingdirectory', start or str(Path.home())]
    else:
        return 'unsupported', None
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900
        )
    except (OSError, subprocess.TimeoutExpired):
        return 'unsupported', None
    chosen = done.stdout.strip()
    if done.returncode != 0 or not chosen:
        return 'cancelled', None
    return 'ok', chosen.rstrip('/\\') or chosen


def _is_windows_interactive_desktop() -> bool:
    """Return False when running in Windows Session 0 or an isolated non-default desktop."""
    windll = getattr(ctypes, 'windll', None)
    if windll is None:
        return True
    try:
        user32 = windll.user32
        kernel32 = windll.kernel32
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = ctypes.c_uint32
        user32.GetProcessWindowStation.argtypes = []
        user32.GetProcessWindowStation.restype = ctypes.c_void_p
        user32.GetThreadDesktop.argtypes = [ctypes.c_uint32]
        user32.GetThreadDesktop.restype = ctypes.c_void_p
        user32.GetUserObjectInformationW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        user32.GetUserObjectInformationW.restype = ctypes.c_bool

        def _uoi_name(handle: Any) -> str | None:
            if not handle:
                return None
            buf = ctypes.create_unicode_buffer(256)
            needed = ctypes.c_uint32(0)
            ok = user32.GetUserObjectInformationW(
                handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)
            )
            return buf.value if ok else None

        winsta = _uoi_name(user32.GetProcessWindowStation())
        desktop = _uoi_name(user32.GetThreadDesktop(kernel32.GetCurrentThreadId()))
        if winsta is None or desktop is None:
            return True
        return winsta.lower() == 'winsta0' and desktop.lower() == 'default'
    except (AttributeError, OSError):
        return True


def _is_wsl() -> bool:
    if os.environ.get('WSL_DISTRO_NAME') or os.environ.get('WSL_INTEROP'):
        return True
    if not sys.platform.startswith('linux'):
        return False
    try:
        version = Path('/proc/version').read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return False
    return 'microsoft' in version.lower()


def _reveal_wsl(path: Path) -> bool:
    """Open or select `path` in the host Windows Explorer when running under WSL."""
    explorer = shutil.which('explorer.exe')
    wslpath = shutil.which('wslpath')
    if explorer is None or wslpath is None:
        return False
    target = path if path.exists() else path.parent
    if not target.exists():
        return False

    def _to_win(p: Path) -> str | None:
        try:
            done = subprocess.run(
                [wslpath, '-w', str(p)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        out = done.stdout.strip()
        return out if done.returncode == 0 and out else None

    win_target = _to_win(target)
    if not win_target:
        return False
    try:
        if target.is_file() and not any(ch in win_target for ch in (' ', ',', '"')):
            subprocess.Popen([explorer, f'/select,{win_target}'])
            return True
        folder = path if path.is_dir() else path.parent
        win_folder = win_target if target == folder else _to_win(folder)
        if not win_folder:
            return False
        subprocess.Popen([explorer, win_folder])
        return True
    except OSError:
        return False


def _win_shell_path(path: Path | str) -> str:
    """Normalize `path` for Win32 Shell / Explorer (strip `\\\\?\\` extended prefixes)."""
    raw = os.path.normpath(str(path))
    if raw.startswith('\\\\?\\UNC\\'):
        return '\\\\' + raw[8:]
    if raw.startswith('\\\\?\\'):
        return raw[4:]
    return raw


def _allow_windows_foreground() -> None:
    """Permit newly spawned Explorer windows to take foreground focus on Windows."""
    windll = getattr(ctypes, 'windll', None)
    if windll is None:
        return
    try:
        user32 = windll.user32
        user32.AllowSetForegroundWindow.argtypes = [ctypes.c_uint32]
        user32.AllowSetForegroundWindow.restype = ctypes.c_bool
        user32.AllowSetForegroundWindow(0xFFFFFFFF)
    except (AttributeError, OSError):
        pass


def _popen_explorer(args: str | list[str]) -> bool:
    """Spawn Windows `explorer.exe`, falling back to `%SystemRoot%\\explorer.exe`."""
    try:
        subprocess.Popen(args)
        return True
    except FileNotFoundError:
        win_root = os.environ.get('SystemRoot') or os.environ.get('WINDIR') or r'C:\Windows'
        explorer_path = win_root.rstrip('/\\') + '\\explorer.exe'
        if isinstance(args, str):
            if not args.startswith('explorer.exe'):
                return False
            has_ws = any(c in explorer_path for c in ' \t')
            exe_cmd = f'"{explorer_path}"' if has_ws else explorer_path
            fallback: str | list[str] = f'{exe_cmd}{args[len("explorer.exe"):]}'
        elif args and args[0] == 'explorer.exe':
            fallback = [explorer_path, *args[1:]]
        else:
            return False
        try:
            subprocess.Popen(fallback)
            return True
        except OSError:
            return False
    except OSError:
        return False


def _reveal_windows(path: Path) -> bool:
    """Select `path` in Explorer via Win32 Shell API (handles spaces, commas, Unicode)."""
    windll = getattr(ctypes, 'windll', None)
    if windll is None:
        return False
    try:
        ole32 = windll.ole32
        shell32 = windll.shell32
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        shell32.ILCreateFromPathW.argtypes = [ctypes.c_wchar_p]
        shell32.ILCreateFromPathW.restype = ctypes.c_void_p
        shell32.SHOpenFolderAndSelectItems.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
        shell32.ILFree.argtypes = [ctypes.c_void_p]
        shell32.ILFree.restype = None

        coinit_apartmentthreaded = 0x2
        hr_init = int(ole32.CoInitializeEx(None, coinit_apartmentthreaded))
        com_init = hr_init in (0, 1)
        if hr_init < 0:
            return False
        pidl = None
        try:
            pidl = shell32.ILCreateFromPathW(_win_shell_path(path))
            if not pidl:
                return False
            hr_open = int(shell32.SHOpenFolderAndSelectItems(ctypes.c_void_p(pidl), 0, None, 0))
            return hr_open >= 0
        finally:
            if pidl:
                shell32.ILFree(ctypes.c_void_p(pidl))
            if com_init:
                ole32.CoUninitialize()
    except (AttributeError, OSError):
        return False


def reveal(path: Path) -> str:
    """Select `path` in Finder / Explorer, or open its folder; returns `ok` or `unsupported`."""
    if sys.platform == 'darwin':
        if shutil.which('open') is None:
            return 'unsupported'
        if path.exists():
            cmd = ['open', '-R', str(path)]
        elif path.parent.is_dir():
            cmd = ['open', str(path.parent)]
        else:
            return 'unsupported'
        try:
            subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except OSError:
            return 'unsupported'
        except subprocess.TimeoutExpired:
            return 'ok'
        try:
            subprocess.Popen(
                ['open', '-a', 'Finder'],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass
        return 'ok'
    if sys.platform == 'win32':
        if not _is_windows_interactive_desktop():
            return 'unsupported'
        _allow_windows_foreground()
        if path.is_file():
            if _reveal_windows(path):
                return 'ok'
            target = _win_shell_path(path)
            if ',' not in target and '"' not in target:
                if _popen_explorer(f'explorer.exe /select,"{target}"'):
                    return 'ok'
        folder = path if path.is_dir() else path.parent
        if not folder.is_dir():
            return 'unsupported'
        folder_str = _win_shell_path(folder)
        if hasattr(os, 'startfile'):
            try:
                os.startfile(folder_str)
                return 'ok'
            except OSError:
                pass
        if _popen_explorer(['explorer.exe', folder_str]):
            return 'ok'
        return 'unsupported'
    if _is_wsl() and _reveal_wsl(path):
        return 'ok'
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return 'unsupported'
    if shutil.which('xdg-open') is None:
        return 'unsupported'
    folder = path if path.is_dir() else path.parent
    if not folder.is_dir():
        return 'unsupported'
    try:
        subprocess.Popen(['xdg-open', str(folder)])
    except OSError:
        return 'unsupported'
    return 'ok'


class Server(ThreadingHTTPServer):
    daemon_threads = True
    app: App

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(
            sys.exc_info()[1],
            (BrokenPipeError, ConnectionResetError, ConnectionAbortedError),
        ):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = 'AutoDrum'

    def log_message(self, format: str, *args: Any) -> None:
        return None

    # Plumbing ----------------------------------------------------------------------------------

    @property
    def app(self) -> App:
        return self.server.app

    def _accepts_gzip(self) -> bool:
        return 'gzip' in self.headers.get('Accept-Encoding', '').lower()

    def _maybe_gzip(self, body: bytes, content_type: str) -> tuple[bytes, bool]:
        if len(body) < _GZIP_MIN_BYTES or not self._accepts_gzip():
            return body, False
        mime = content_type.split(';', 1)[0].strip().lower()
        if not mime.startswith(_GZIPPABLE_TYPES):
            return body, False
        return gzip.compress(body, compresslevel=5), True

    def _send(
        self,
        status: int,
        body: bytes = b'',
        content_type: str = 'application/json',
        extra_headers: Mapping[str, str | Sequence[str]] | None = None,
    ) -> None:
        try:
            body, compressed = self._maybe_gzip(body, content_type)
            header_keys = {k.lower() for k in extra_headers} if extra_headers else set()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            if compressed:
                self.send_header('Content-Encoding', 'gzip')
                if 'vary' not in header_keys:
                    self.send_header('Vary', 'Accept-Encoding')
            if 'cache-control' not in header_keys:
                self.send_header('Cache-Control', 'no-store')
            if extra_headers:
                for k, v in extra_headers.items():
                    if isinstance(v, (list, tuple)):
                        for item in v:
                            self.send_header(k, item)
                    else:
                        self.send_header(k, v)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: Mapping[str, str | Sequence[str]] | None = None,
    ) -> None:
        self._send(
            status,
            json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            extra_headers=extra_headers,
        )

    def _query_param(self, name: str) -> str | None:
        values = parse_qs(urlsplit(self.path).query).get(name)
        if not values:
            return None
        val = values[0].strip()
        return val or None

    def _cookie_value(self, cookie_name: str) -> str | None:
        raw = self.headers.get('Cookie', '')
        if not raw:
            return None
        for part in raw.split(';'):
            name, sep, val = part.partition('=')
            if not sep:
                continue
            if name.strip() == cookie_name:
                cleaned = val.strip().strip('"').strip()
                if cleaned:
                    return cleaned
        return None

    def _cookie_sid(self) -> str | None:
        return self._cookie_value(SESSION_COOKIE)

    def _cookie_feedback_client(self) -> str | None:
        val = self._cookie_value(FEEDBACK_COOKIE)
        return val if is_valid_feedback_client_id(val) else None

    def _feedback_client_id(self) -> tuple[str | None, bool]:
        from_cookie = self._cookie_feedback_client()
        if from_cookie is not None:
            return from_cookie, True
        hdr = self.headers.get('X-Feedback-Client', '').strip()
        if is_valid_feedback_client_id(hdr):
            return hdr, False
        return None, False

    def _request_sid(self) -> str | None:
        hdr = self.headers.get('X-Session', '').strip()
        if hdr:
            return hdr
        qsid = self._query_param('sid')
        if qsid:
            return qsid
        return self._cookie_sid()

    def _cookie_attrs(self, max_age: int) -> str:
        proto = self.headers.get('X-Forwarded-Proto', '').split(',')[0].strip().lower()
        if proto == 'https':
            host = self.headers.get('Host', '').strip().lower()
            hostname = (
                host.rsplit(':', 1)[0] if (':' in host and not host.endswith(']')) else host
            )
            same_site = (
                'None'
                if any(fnmatch.fnmatch(hostname, pat) for pat in _EMBEDDED_IFRAME_HOST_PATTERNS)
                else 'Lax'
            )
            return f'Path=/; Max-Age={max_age}; HttpOnly; SameSite={same_site}; Secure'
        return f'Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax'

    def _session_cookie_value(self, sid: str) -> str:
        max_age = max(HOSTED_SESSION_COOKIE_MAX_AGE, int(self.app.job_ttl_seconds * 2))
        return f'{SESSION_COOKIE}={sid}; {self._cookie_attrs(max_age)}'

    def _feedback_cookie_value(self, client_id: str) -> str:
        return f'{FEEDBACK_COOKIE}={client_id}; {self._cookie_attrs(FEEDBACK_COOKIE_MAX_AGE)}'

    def _session_cookie_header(self, sid: str) -> dict[str, str]:
        return {'Set-Cookie': self._session_cookie_value(sid)}

    def _client_ip(self) -> str:
        if self.app.hosted:
            cf_ip = self.headers.get('CF-Connecting-IP', '').strip()
            if cf_ip:
                return cf_ip
            forwarded = self.headers.get('X-Forwarded-For', '')
            if forwarded:
                first = forwarded.split(',')[0].strip()
                if first:
                    return first
            real_ip = self.headers.get('X-Real-IP', '').strip()
            if real_ip:
                return real_ip
        return self.client_address[0]

    def _log_hosted(self, event: str, **fields: Any) -> None:
        if self.app.hosted:
            self.app.log_event(event, **fields)

    def _host_ok(self) -> bool:
        # Rejecting foreign Host headers keeps DNS-rebinding pages away from the API.
        if self.app.host_allowed(self.headers.get('Host', '')):
            return True
        self._log_hosted(
            'reject.host',
            host=self.headers.get('Host', ''),
            ip=self._client_ip(),
            path=_safe_log_path(self.path),
        )
        self._json(HTTPStatus.FORBIDDEN, {'error': 'host not allowed'})
        return False

    def _owns_sid(self, owner_sid: str | None) -> bool:
        return self.app.owns_session(owner_sid, self._request_sid())

    def _token_ok(self) -> bool:
        token = self.headers.get('X-Token', '')
        if not self.app.hosted:
            if secrets.compare_digest(token, self.app.token):
                return True
        else:
            expected = self.app.session_token(self._request_sid())
            if expected is not None and secrets.compare_digest(token, expected):
                return True
        self._log_hosted(
            'reject.auth',
            path=_safe_log_path(self.path),
            ip=self._client_ip(),
            status=403,
            reason='token',
        )
        self._json(HTTPStatus.FORBIDDEN, {'error': 'reload the page'})
        return False

    def _text_header(self, name: str) -> str | None:
        # One line of free text such as a score title; line breaks and runs of spaces collapse.
        return _clean_text(unquote(self.headers.get(name, '')))

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get('Content-Length') or 0)
        if not length:
            return {}
        try:
            data = json.loads(self.rfile.read(length) or b'{}')
        except json.JSONDecodeError as exc:
            raise FetchError('invalid JSON payload') from exc
        return data if isinstance(data, dict) else {}

    def _drain(self, length: int) -> None:
        while length > 0:
            chunk = self.rfile.read(min(length, 1 << 20))
            if not chunk:
                break
            length -= len(chunk)

    # Routes ------------------------------------------------------------------------------------

    def _send_head_ok(self, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()

    def do_HEAD(self) -> None:
        path = urlsplit(self.path).path
        if path == '/health':
            self._send_head_ok('application/json; charset=utf-8')
            return
        if not self._host_ok():
            return
        if path in ('/', '/index.html'):
            self._send_head_ok('text/html; charset=utf-8')
            return
        parts = [p for p in path.split('/') if p]
        if len(parts) == 5 and parts[:2] == ['api', 'revise'] and parts[3] == 'audio':
            self._serve_revise_audio(parts[2], parts[4], head_only=True)
        elif len(parts) == 4 and parts[:2] == ['api', 'jobs'] and parts[3] == 'download':
            self._serve_job_download(parts[2], head_only=True)
        else:
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == '/health':
            with self.app._lock:
                warmup = dict(self.app.warmup)
            self._json(
                HTTPStatus.OK,
                {
                    'ok': True,
                    'hosted': self.app.hosted,
                    'ready': warmup.get('state') == 'ready',
                    'warmup': warmup,
                },
            )
            return
        if not self._host_ok():
            return
        parts = [p for p in path.split('/') if p]
        if path in ('/', '/index.html'):
            page = _with_static_asset_versions(_read_static_text('index.html'))
            attrs: list[str] = []
            if self.app.hosted:
                attrs.append('data-hosted="1"')
            if not (self.app.allow_url_downloads and not self.app.offline):
                attrs.append('data-no-url="1"')
            html_attrs = f" {' '.join(attrs)}" if attrs else ''
            if self.app.hosted:
                sid, csrf = self.app.ensure_session(
                    self._request_sid(), client_ip=self._client_ip()
                )
                initial_state = self.app.snapshot(sid)
                cookies = [self._session_cookie_value(sid)]
                fb_cookie = self._cookie_feedback_client()
                if fb_cookie is not None and self.app._feedback_store is not None:
                    cookies.append(self._feedback_cookie_value(fb_cookie))
                    initial_state['feedback_client_id'] = fb_cookie
                    initial_state['feedback_replies'] = (
                        self.app._feedback_store.unread_replies(fb_cookie)
                    )
                body = (
                    page.replace('{{HTML_ATTRS}}', html_attrs)
                    .replace('{{TOKEN}}', html.escape(csrf, quote=True))
                    .replace('{{SESSION}}', html.escape(sid, quote=True))
                    .replace('{{INITIAL_STATE}}', _json_for_html_script(initial_state))
                    .encode('utf-8')
                )
                extra: dict[str, list[str]] | None = {'Set-Cookie': cookies}
            else:
                initial_state = self.app.snapshot(None)
                body = (
                    page.replace('{{HTML_ATTRS}}', html_attrs)
                    .replace('{{TOKEN}}', html.escape(self.app.token, quote=True))
                    .replace('{{SESSION}}', '')
                    .replace('{{INITIAL_STATE}}', _json_for_html_script(initial_state))
                    .encode('utf-8')
                )
                extra = None
            self._send(HTTPStatus.OK, body, 'text/html; charset=utf-8', extra_headers=extra)
        elif path in STATIC_TYPES:
            name, content_type = STATIC_TYPES[path]
            ver = self._query_param('v')
            if ver and ver == _static_asset_version(name):
                extra = {'Cache-Control': 'public, max-age=31536000, immutable'}
            elif path in ('/favicon.svg', '/favicon.ico'):
                extra = {'Cache-Control': 'public, max-age=86400'}
            else:
                extra = None
            self._send(
                HTTPStatus.OK,
                _read_static_bytes(name),
                content_type,
                extra_headers=extra,
            )
        elif path == '/api/state':
            sid = self._request_sid() if self.app.hosted else None
            if self.app.hosted and self.app.session_token(sid) is None:
                sid = None
            extra = self._session_cookie_header(sid) if (self.app.hosted and sid) else None
            self._json(HTTPStatus.OK, self.app.snapshot(sid), extra_headers=extra)
        elif path == '/api/events':
            self._events()
        elif path == '/api/donate/daily':
            self._serve_donate_daily()
        elif path == '/api/feedback/replies':
            self._get_feedback_replies()
        elif len(parts) == 3 and parts[:2] == ['api', 'donate']:
            self._serve_donate_image(parts[2])
        elif len(parts) == 4 and parts[:2] == ['api', 'jobs'] and parts[3] == 'download':
            self._serve_job_download(parts[2])
        elif len(parts) == 2 and parts[0] == 'revise':
            self._serve_revise_page(parts[1])
        elif path == '/api/revise/batch':
            self._get_revise_batch()
        elif len(parts) == 3 and parts[:2] == ['api', 'revise']:
            self._get_revise_state(parts[2])
        elif len(parts) == 5 and parts[:2] == ['api', 'revise'] and parts[3] == 'audio':
            self._serve_revise_audio(parts[2], parts[4], head_only=False)
        elif (
            len(parts) == 5
            and parts[:2] == ['api', 'revise']
            and parts[3] == 'page'
            and parts[4].endswith('.svg')
        ):
            self._serve_revise_page_svg(parts[2], parts[4])
        else:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})

    def do_POST(self) -> None:
        if not self._host_ok() or not self._token_ok():
            return
        path = urlsplit(self.path).path
        parts = [p for p in path.split('/') if p]
        if path == '/api/jobs':
            self._upload()
        elif path == '/api/resolve':
            self._resolve()
        elif path == '/api/jobs/url':
            self._add_url_job()
        elif path == '/api/jobs/clear':
            sid = self._request_sid() if self.app.hosted else None
            removed, freed_bytes = self.app.clear_finished_jobs(owner_sid=sid)
            self._json(HTTPStatus.OK, {'removed': removed, 'freed_bytes': freed_bytes})
        elif path == '/api/feedback':
            self._post_feedback()
        elif path == '/api/feedback/ack':
            self._post_feedback_ack()
        elif path == '/api/pick-folder':
            if self.app.hosted:
                self._log_hosted(
                    'reject.blocked', path=path, ip=self._client_ip(), status=403
                )
                self._json(
                    HTTPStatus.FORBIDDEN, {'error': 'folder picker is disabled in hosted mode'}
                )
                return
            status, chosen = pick_folder(self._read_json().get('initial'))
            self._json(HTTPStatus.OK, {'status': status, 'path': chosen})
        elif path == '/api/reveal':
            if self.app.hosted:
                self._log_hosted(
                    'reject.blocked', path=path, ip=self._client_ip(), status=403
                )
                self._json(
                    HTTPStatus.FORBIDDEN, {'error': 'local file reveal is disabled in hosted mode'}
                )
                return
            raw_path = str(self._read_json().get('path', '')).strip()
            if not raw_path:
                self._json(HTTPStatus.FORBIDDEN, {'error': 'not a result file'})
                return
            target = Path(raw_path).resolve()
            if not self.app.can_reveal(target):
                self._json(HTTPStatus.FORBIDDEN, {'error': 'not a result file'})
                return
            status = reveal(target)
            if status is None:
                status = 'ok'
            parent_or_dir = target if target.is_dir() else target.parent
            self._json(HTTPStatus.OK, {'status': status, 'path': str(parent_or_dir)})
        elif len(parts) == 4 and parts[:2] == ['api', 'revise'] and parts[3] == 'draft':
            self._post_revise_draft(parts[2])
        elif len(parts) == 4 and parts[:2] == ['api', 'revise'] and parts[3] == 'approve':
            self._post_revise_approve(parts[2])
        elif len(parts) == 4 and parts[:2] == ['api', 'revise'] and parts[3] == 'engrave':
            self._post_revise_engrave(parts[2])
        elif len(parts) == 4 and parts[:2] == ['api', 'revise'] and parts[3] == 'video':
            self._post_revise_video(parts[2])
        elif len(parts) == 4 and parts[:2] == ['api', 'revise'] and parts[3] == 'contrib':
            self._post_revise_contrib(parts[2])
        else:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})

    def _send_cached_asset(
        self,
        body: bytes,
        content_type: str,
        etag: str,
        *,
        cache_control: str = 'public, max-age=86400',
    ) -> None:
        if_none_match = self.headers.get('If-None-Match', '').strip()
        if if_none_match and etag in (item.strip() for item in if_none_match.split(',')):
            try:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header('Cache-Control', cache_control)
                self.send_header('ETag', etag)
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            return
        self._send(
            HTTPStatus.OK,
            body,
            content_type,
            extra_headers={'Cache-Control': cache_control, 'ETag': etag},
        )

    def _serve_donate_image(self, key: str) -> None:
        if not self.app.hosted:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        asset = self.app._donate_assets.get(key)
        if asset is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        body, content_type, etag = asset
        self._send_cached_asset(body, content_type, etag)

    def _serve_donate_daily(self) -> None:
        if not self.app.hosted or not self.app._donate_assets:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        day = self._query_param('day') or ''
        entries, base_tag = _load_donate_daily()
        entry = entries.get(day)
        if entry is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        body = json.dumps(
            {'day': day, 'zh': entry['zh'], 'en': entry['en']},
            ensure_ascii=False,
        ).encode('utf-8')
        etag = f'"{base_tag}-{day}"'
        self._send_cached_asset(body, 'application/json; charset=utf-8', etag)

    def _get_feedback_replies(self) -> None:
        if not self.app.hosted or self.app._feedback_store is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        client_id, from_cookie = self._feedback_client_id()
        if not client_id:
            self._json(HTTPStatus.OK, {'replies': [], 'client_id': None})
            return
        known = self.app._feedback_store.has_client(client_id)
        if not from_cookie and not known:
            self._json(HTTPStatus.OK, {'replies': [], 'client_id': None})
            return
        replies = self.app._feedback_store.unread_replies(client_id)
        self._json(
            HTTPStatus.OK,
            {'replies': replies, 'client_id': client_id},
            extra_headers={'Set-Cookie': self._feedback_cookie_value(client_id)},
        )

    def _post_feedback(self) -> None:
        if not self.app.hosted or self.app._feedback_store is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            length = 0
        if length > FEEDBACK_MAX_BODY_BYTES:
            self._drain(min(length, 1 << 20))
            self._json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {'error': 'feedback payload too large'},
            )
            return
        try:
            body = self._read_json()
        except FetchError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        raw_text = body.get('text')
        if not isinstance(raw_text, str):
            self._json(
                HTTPStatus.BAD_REQUEST,
                {'error': 'feedback text is empty', 'code': 'feedback_empty'},
            )
            return
        text = normalize_feedback_text(raw_text)
        if not text:
            self._json(
                HTTPStatus.BAD_REQUEST,
                {'error': 'feedback text is empty', 'code': 'feedback_empty'},
            )
            return
        if len(text) > FEEDBACK_MAX_CHARS:
            self._json(
                HTTPStatus.BAD_REQUEST,
                {
                    'error': 'feedback text is too long',
                    'code': 'feedback_too_long',
                    'max_chars': FEEDBACK_MAX_CHARS,
                },
            )
            return
        client_id, _ = self._feedback_client_id()
        if not client_id:
            client_id = generate_feedback_client_id()
        ip = self._client_ip()
        retry_after = self.app.check_feedback_rate_limit(
            client_ip=ip, client_id=client_id
        )
        if retry_after is not None:
            self._log_hosted(
                'feedback.rate_limit',
                client=_short_id(client_id),
                ip=ip,
                retry_after=retry_after,
            )
            self._json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {
                    'error': 'too many feedback submissions, please try again later',
                    'code': 'feedback_rate_limit',
                    'retry_after': retry_after,
                },
                extra_headers={'Retry-After': str(retry_after)},
            )
            return
        lang = 'en' if body.get('lang') == 'en' else 'zh'
        sid = self._request_sid()
        meta: dict[str, Any] = {
            'lang': lang,
            'version': _autodrum_version(),
            'ua': self.headers.get('User-Agent', '').strip()[:240],
            'ip': ip,
            'sid': _short_id(sid),
            'recent_jobs': self.app.recent_session_jobs(sid, limit=3),
        }
        try:
            item = self.app._feedback_store.submit(
                client_id=client_id, text=text, meta=meta
            )
        except RuntimeError:
            self._json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {'error': 'feedback storage is temporarily full'},
            )
            return
        self.app.record_feedback_hit(client_ip=ip, client_id=client_id)
        self._log_hosted(
            'feedback.submit',
            id=item['id'],
            client=_short_id(client_id),
            ip=ip,
            chars=len(text),
            lang=lang,
        )
        self._json(
            HTTPStatus.OK,
            {
                'ok': True,
                'id': item['id'],
                'client_id': client_id,
                'created_at': item['created_at'],
            },
            extra_headers={'Set-Cookie': self._feedback_cookie_value(client_id)},
        )

    def _post_feedback_ack(self) -> None:
        if not self.app.hosted or self.app._feedback_store is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            length = 0
        if length > 4096:
            self._drain(min(length, 1 << 20))
            self._json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {'error': 'payload too large'},
            )
            return
        try:
            body = self._read_json()
        except FetchError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        fid = str(body.get('id') or '').strip()
        client_id, from_cookie = self._feedback_client_id()
        if not fid or not client_id:
            self._json(HTTPStatus.BAD_REQUEST, {'error': 'missing feedback id'})
            return
        acked = self.app._feedback_store.ack_reply(
            feedback_id=fid, client_id=client_id
        )
        if acked:
            self._log_hosted(
                'feedback.ack',
                id=fid,
                client=_short_id(client_id),
                ip=self._client_ip(),
            )
        extra = (
            {'Set-Cookie': self._feedback_cookie_value(client_id)}
            if (acked or from_cookie)
            else None
        )
        self._json(
            HTTPStatus.OK, {'ok': True, 'acked': acked}, extra_headers=extra
        )

    def _serve_job_download(self, job_id: str, *, head_only: bool = False) -> None:
        self.app.prune_expired_jobs()
        with self.app._lock:
            job = self.app.jobs.get(job_id)
            if job is None or job.status != 'done':
                self._json(HTTPStatus.NOT_FOUND, {'error': 'job results not available'})
                return
            owner_sid = job.owner_sid
            job_name = job.name
            by_name = {
                Path(p).name: Path(p).resolve()
                for p in job.files
                if Path(p).is_file()
            }
        if self.app.hosted and not self._owns_sid(owner_sid):
            self._log_hosted(
                'reject.auth',
                job=_short_id(job_id),
                path=_safe_log_path(self.path),
                ip=self._client_ip(),
                status=403,
                reason='session',
            )
            self._json(HTTPStatus.FORBIDDEN, {'error': 'reload the page'})
            return
        if self.app.hosted:
            save_meta = False
            job_obj: Job | None = None
            with self.app._lock:
                if (job_obj := self.app.jobs.get(job_id)) is not None:
                    now = time.time()
                    new_exp = now + self.app.job_ttl_seconds
                    prev_exp = job_obj.expires_at
                    job_obj.expires_at = new_exp
                    if prev_exp is None or new_exp - prev_exp >= 60.0:
                        save_meta = True
            if save_meta and job_obj is not None:
                self.app._save_job_meta(job_obj)
            self.app._touch_session(owner_sid)
        if not by_name:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'no result files available'})
            return

        non_video = {k: v for k, v in by_name.items() if v.suffix.lower() != '.mp4'}
        videos = {k: v for k, v in by_name.items() if v.suffix.lower() == '.mp4'}

        req_file = self._query_param('file')
        if req_file is not None:
            if '/' in req_file or '\\' in req_file or req_file != Path(req_file).name:
                self._json(HTTPStatus.NOT_FOUND, {'error': 'file not found'})
                return
            file_path = by_name.get(req_file)
            if file_path is None or not file_path.is_file():
                self._json(HTTPStatus.NOT_FOUND, {'error': 'file not found'})
                return
            self._send_single_download(
                file_path,
                file_path.name,
                job_id=job_id,
                owner_sid=owner_sid,
                head_only=head_only,
            )
            return

        req_ext = self._query_param('ext')
        if req_ext is not None:
            ext_clean = req_ext.lstrip('.').lower()
            if (
                not ext_clean
                or not ext_clean.isalnum()
                or f'.{ext_clean}' not in DOWNLOAD_MIME_TYPES
            ):
                self._json(HTTPStatus.NOT_FOUND, {'error': 'file not found'})
                return
            matched = dict(
                sorted(
                    (k, v) for k, v in by_name.items() if v.suffix.lower() == f'.{ext_clean}'
                )
            )
            if not matched:
                self._json(HTTPStatus.NOT_FOUND, {'error': 'file not found'})
                return
            if len(matched) == 1:
                only_name, only_path = next(iter(matched.items()))
                self._send_single_download(
                    only_path,
                    only_name,
                    job_id=job_id,
                    owner_sid=owner_sid,
                    head_only=head_only,
                )
                return
            compress = (
                zipfile.ZIP_STORED if ext_clean in ('mp4', 'png') else zipfile.ZIP_DEFLATED
            )
            self._send_zip_archive(
                matched,
                zip_name=f'{job_name}-{ext_clean}.zip',
                compress_type=compress,
                stream_from_disk=(ext_clean == 'mp4'),
                job_id=job_id,
                owner_sid=owner_sid,
                log_mode='ext_zip',
                log_ext=f'.{ext_clean}',
                head_only=head_only,
            )
            return

        if len(by_name) == 1 or (not non_video and len(videos) == 1):
            only_name, only_path = next(iter((videos if not non_video else by_name).items()))
            self._send_single_download(
                only_path,
                only_name,
                job_id=job_id,
                owner_sid=owner_sid,
                head_only=head_only,
            )
            return

        if non_video:
            self._send_zip_archive(
                non_video,
                zip_name=f'{job_name}.zip',
                compress_type=None,
                stream_from_disk=False,
                job_id=job_id,
                owner_sid=owner_sid,
                log_mode='zip',
                log_ext=None,
                head_only=head_only,
            )
            return

        # Multiple MP4s only: pack with ZIP_STORED in a temporary disk file and stream.
        self._send_zip_archive(
            videos,
            zip_name=f'{job_name}-videos.zip',
            compress_type=zipfile.ZIP_STORED,
            stream_from_disk=True,
            job_id=job_id,
            owner_sid=owner_sid,
            log_mode='zip',
            log_ext=None,
            head_only=head_only,
        )

    def _send_single_download(
        self,
        file_path: Path,
        filename: str,
        *,
        job_id: str,
        owner_sid: str | None,
        head_only: bool,
    ) -> None:
        ext = file_path.suffix.lower()
        mime = DOWNLOAD_MIME_TYPES.get(ext, 'application/octet-stream')
        self._log_hosted(
            'job.download',
            job=_short_id(job_id),
            sid=_short_id(owner_sid),
            ip=self._client_ip(),
            mode='single',
            ext=ext or None,
        )
        if ext in _GZIP_DOWNLOAD_EXTS and not self.headers.get('Range') and self._accepts_gzip():
            self._send(
                HTTPStatus.OK,
                file_path.read_bytes(),
                mime,
                extra_headers={'Content-Disposition': _content_disposition(filename)},
            )
            return
        self._stream_file_with_range(
            file_path,
            mime,
            head_only=head_only,
            extra_headers={'Content-Disposition': _content_disposition(filename)},
        )

    def _send_zip_archive(
        self,
        files: dict[str, Path],
        *,
        zip_name: str,
        compress_type: int | None,
        stream_from_disk: bool,
        job_id: str,
        owner_sid: str | None,
        log_mode: str,
        log_ext: str | None,
        head_only: bool,
    ) -> None:
        log_fields: dict[str, Any] = {
            'job': _short_id(job_id),
            'sid': _short_id(owner_sid),
            'ip': self._client_ip(),
            'mode': log_mode,
            'files': len(files),
        }
        if log_ext is not None:
            log_fields['ext'] = log_ext

        def _entry_compress(fpath: Path) -> int:
            if compress_type is not None:
                return compress_type
            return (
                zipfile.ZIP_STORED
                if fpath.suffix.lower() in _ZIP_STORED_EXTS
                else zipfile.ZIP_DEFLATED
            )

        base_compress = compress_type if compress_type is not None else zipfile.ZIP_DEFLATED
        if not stream_from_disk:
            buf = io.BytesIO()
            with zipfile.ZipFile(
                buf, 'w', compression=base_compress, compresslevel=6
            ) as zf:
                for fname, fpath in files.items():
                    zf.write(fpath, arcname=fname, compress_type=_entry_compress(fpath))
            self._log_hosted('job.download', **log_fields)
            self._send(
                HTTPStatus.OK,
                buf.getvalue(),
                DOWNLOAD_MIME_TYPES['.zip'],
                extra_headers={'Content-Disposition': _content_disposition(zip_name)},
            )
            return

        fd_zip, tmp_zip_name = tempfile.mkstemp(prefix='autodrum-vidzip-', suffix='.zip')
        os.close(fd_zip)
        tmp_zip = Path(tmp_zip_name)
        try:
            with zipfile.ZipFile(
                tmp_zip, 'w', compression=base_compress, compresslevel=6
            ) as zf:
                for fname, fpath in files.items():
                    zf.write(fpath, arcname=fname, compress_type=_entry_compress(fpath))
            self._log_hosted('job.download', **log_fields)
            self._stream_file_with_range(
                tmp_zip,
                DOWNLOAD_MIME_TYPES['.zip'],
                head_only=head_only,
                extra_headers={'Content-Disposition': _content_disposition(zip_name)},
            )
        finally:
            tmp_zip.unlink(missing_ok=True)

    # Revision handlers -------------------------------------------------------------------------

    def _start_revise_preview_prewarm(
        self, job: Job, cache_dir: Path, lock: threading.Lock
    ) -> None:
        if self.command == 'HEAD' or (cache_dir / 'preview' / 'current.txt').is_file():
            return
        raw_path = cache_dir / 'raw_prediction.json'
        try:
            if raw_path.stat().st_size <= 32:
                return
        except OSError:
            return
        with self.app._lock:
            job_meta = job.public(hosted=self.app.hosted)
            offline = self.app.offline
        title = job_meta.get('title') or job_meta.get('name')
        name = str(job_meta.get('name') or title or '')
        byline = job_meta.get('byline') or None

        def _worker() -> None:
            if not lock.acquire(blocking=False):
                return
            try:
                if (cache_dir / 'preview' / 'current.txt').is_file() or not raw_path.is_file():
                    return
                render_revision_preview(
                    cache_dir,
                    name=name,
                    title=title,
                    byline=byline,
                    offline=offline,
                )
            except Exception:
                return
            finally:
                lock.release()

        threading.Thread(
            target=_worker,
            name=f'autodrum-prewarm-{job.id[:8]}',
            daemon=True,
        ).start()

    def _serve_revise_page(self, job_id: str) -> None:
        target = self._revise_owned_target(job_id, html_error=True)
        if target is None:
            return
        job, cache_dir, lock = target
        self._start_revise_preview_prewarm(job, cache_dir, lock)
        if self.app.hosted:
            assert job.owner_sid is not None
            sid = job.owner_sid
            token = self.app.session_token(sid) or ''
            extra = self._session_cookie_header(sid)
        else:
            sid = ''
            token = self.app.token
            extra = None
        page = _with_static_asset_versions(_read_static_text('revise.html'))
        body = (
            page.replace('{{TOKEN}}', html.escape(token, quote=True))
            .replace('{{SESSION}}', html.escape(sid, quote=True))
            .replace('{{JOB_ID}}', html.escape(job_id, quote=True))
            .encode('utf-8')
        )
        self._send(HTTPStatus.OK, body, 'text/html; charset=utf-8', extra_headers=extra)
        self._log_hosted(
            'revise.open', job=_short_id(job_id), sid=_short_id(sid), ip=self._client_ip()
        )

    def _get_revise_batch(self) -> None:
        if self.app.hosted:
            self._json(
                HTTPStatus.OK,
                {'items': [], 'approved_count': 0, 'total_count': 0, 'manifest_path': None},
            )
            return
        self._json(HTTPStatus.OK, self.app.batch_summary())

    def _get_revise_state(self, job_id: str) -> None:
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        with self.app._lock:
            job_meta = job.public(hosted=self.app.hosted)
        try:
            with lock:
                state = load_revision_state(
                    cache_dir,
                    job_meta,
                    offline=self.app.offline,
                    allow_url_downloads=(self.app.allow_url_downloads and not self.app.offline),
                    hosted=self.app.hosted,
                )
        except RuntimeError as exc:
            self._json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {'error': self.app.public_error(exc, fallback='revision preview unavailable')},
            )
            return
        state['hosted'] = self.app.hosted
        if self.app.hosted:
            state['out_dir'] = ''
            state['download_url'] = f'/api/jobs/{quote(job.id)}/download'
        self._json(HTTPStatus.OK, state)

    def _serve_revise_page_svg(self, job_id: str, filename: str) -> None:
        stem = filename[:-4]
        if not stem.isdigit():
            self._json(HTTPStatus.NOT_FOUND, {'error': 'invalid SVG page number'})
            return
        page_num = int(stem)
        if page_num < 1:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'invalid SVG page number'})
            return
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        _job, cache_dir, lock = target
        version = parse_qs(urlsplit(self.path).query).get('v', [None])[0]
        with lock:
            svg_path = get_preview_svg_path(cache_dir, page_num, version)
        if svg_path is None:
            self._json(HTTPStatus.NOT_FOUND, {'error': 'SVG preview page not found'})
            return
        cache_hdr = 'private, max-age=3600' if version else 'no-store'
        self._send(
            HTTPStatus.OK,
            svg_path.read_bytes(),
            'image/svg+xml; charset=utf-8',
            extra_headers={'Cache-Control': cache_hdr},
        )

    def _stream_file_with_range(
        self,
        file_path: Path,
        content_type: str,
        *,
        head_only: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        total = file_path.stat().st_size
        range_hdr = self.headers.get('Range')
        start = 0
        end = total - 1
        status = HTTPStatus.OK
        if range_hdr:
            m = _RANGE_RE.match(range_hdr.strip())
            if m is None or (not m.group(1) and not m.group(2)):
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{total}')
                self.end_headers()
                return
            if not m.group(1):
                suffix = int(m.group(2))
                start = max(0, total - suffix)
                end = total - 1
            else:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else total - 1
            if total == 0 or start >= total or end < start:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{total}')
                self.end_headers()
                return
            end = min(end, total - 1)
            status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header('Content-Range', f'bytes {start}-{end}/{total}')
        self.send_header('Content-Length', str(length))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if head_only or length == 0:
            return
        try:
            with file_path.open('rb') as fp:
                fp.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fp.read(min(remaining, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _serve_revise_audio(self, job_id: str, track: str, *, head_only: bool) -> None:
        if track not in ('mix', 'drums'):
            self._json(HTTPStatus.NOT_FOUND, {'error': 'unknown track'})
            return
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        _job, cache_dir, _lock = target
        audio_path = cache_dir / f'{track}.mp3'
        if not audio_path.is_file():
            self._json(HTTPStatus.NOT_FOUND, {'error': 'audio track not cached'})
            return
        self._stream_file_with_range(audio_path, 'audio/mpeg', head_only=head_only)

    def _update_job_revision(
        self,
        job: Job,
        *,
        diff: dict[str, Any],
        updated_at: float | None = None,
        layout_approved: bool | None = None,
        history_entry: dict[str, Any] | None = None,
        written_files: list[Path] | None = None,
        replace_files: bool = False,
        merge_files: bool = False,
        contrib_id: str | None = None,
    ) -> dict[str, Any]:
        with self.app._lock:
            rev = job.revision
            rev['modified'] = diff['modified']
            rev['added'] = diff['added']
            rev['deleted'] = diff['deleted']
            rev['layout_changed'] = bool(diff['layout_changed'])
            rev['meta_changed'] = bool(diff.get('meta_changed'))
            if layout_approved is not None:
                rev['layout_approved'] = bool(layout_approved)
            if updated_at is not None:
                rev['updated_at'] = updated_at
            if history_entry is not None:
                history = list(rev.get('history') or ())
                history.append(history_entry)
                rev['history'] = history[-50:]
                rev['updated_at'] = history_entry['timestamp']
                if history_entry['action'] == 'engrave':
                    rev['exported_score'] = True
                elif history_entry['action'] == 'video':
                    rev['exported_video'] = True
                elif history_entry['action'] == 'contrib':
                    rev['exported_contrib'] = True
            if written_files:
                resolved_new = [p.resolve() for p in written_files]
                self.app.written.update(resolved_new)
                if replace_files:
                    job.files = [str(p) for p in written_files]
                elif merge_files:
                    merged: list[str] = list(job.files)
                    seen = {Path(p).resolve() for p in merged}
                    for raw_p, res_p in zip(written_files, resolved_new, strict=True):
                        if res_p not in seen:
                            seen.add(res_p)
                            merged.append(str(raw_p))
                    job.files = merged
            if contrib_id is not None:
                rev['latest_contrib_id'] = contrib_id
            if self.app.hosted:
                job.expires_at = time.time() + self.app.job_ttl_seconds
            owner_sid = job.owner_sid
        self.app._save_job_meta(job)
        if self.app.hosted:
            self.app._touch_session(owner_sid)
        with self.app._lock:
            payload = job.public(hosted=self.app.hosted)
        self.app._publish({'type': 'job', 'job': payload}, target_sid=owner_sid)
        return payload['revision']

    def _send_revise_error_page(self, status: HTTPStatus, *, expired_session: bool) -> None:
        if expired_session:
            title = '会话已过期或无访问权限 · AutoDrum'
            heading = '无法打开鼓谱修订页面'
            zh_msg = (
                '当前页面会话已过期或与浏览器记录不一致，无法验证该任务的访问权限。'
                '请返回 AutoDrum 首页刷新后再打开或重新扒谱。'
            )
            en_msg = (
                'This revision session has expired or belongs to another tab. '
                'Return to AutoDrum and refresh the page to reopen or start a new transcription.'
            )
        else:
            title = '鼓谱任务不存在或已过期 · AutoDrum'
            heading = '找不到对应的鼓谱修订页面'
            zh_msg = (
                '该在线任务可能已超过保留期限（1 小时自动清理）或链接已失效，'
                '请返回首页重新上传。'
            )
            en_msg = (
                'This revision session is unavailable or has expired. '
                'Return to AutoDrum to start again.'
            )
        recover_script = (
            '<script>(function(){try{'
            "var p=new URLSearchParams(location.search);"
            "if(p.has('sid'))return;"
            "var sid='';"
            'var stores=[window.sessionStorage,window.localStorage];'
            'for(var i=0;i<stores.length&&!sid;i++){'
            "try{var raw=stores[i]&&stores[i].getItem('autodrum_hosted_session');"
            'var d=raw&&JSON.parse(raw);'
            "if(d&&typeof d.sid==='string'&&d.sid)sid=d.sid;}catch(e){}}"
            'if(!sid)return;'
            "var key='autodrum_revise_retry:'+location.pathname;"
            'try{if(sessionStorage.getItem(key)===sid)return;'
            'sessionStorage.setItem(key,sid);}catch(e){}'
            "p.set('sid',sid);"
            "location.replace(location.pathname+'?'+p.toString()+location.hash);"
            '}catch(e){}})();</script>\n'
            if expired_session
            else ''
        )
        body = (
            '<!doctype html>\n'
            '<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<title>{html.escape(title)}</title>\n'
            '<link rel="icon" type="image/svg+xml" href="/favicon.svg">\n'
            "<script>(function(){try{var m=localStorage.getItem('theme');"
            "if(m==='light'||m==='dark')document.documentElement.dataset.theme=m;"
            '}catch(e){}})();</script>\n'
            f'{recover_script}'
            '<style>\n'
            ':root{--bg:#faf9f6;--text:#1c1b19;--muted:#6d6b65;--rule:#e3e0d9;--accent:#8a6343;color-scheme:light;}\n'
            ':root[data-theme="dark"]{--bg:#161615;--text:#e7e5e0;--muted:#9a978f;--rule:#2c2b28;--accent:#c8a27a;color-scheme:dark;}\n'
            '@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){'
            '--bg:#161615;--text:#e7e5e0;--muted:#9a978f;--rule:#2c2b28;--accent:#c8a27a;color-scheme:dark;}}\n'
            'body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;'
            'padding:24px;background:var(--bg);color:var(--text);'
            'font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",'
            '"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;}\n'
            '.card{max-width:460px;width:100%;padding:28px 26px;'
            'border:1px solid var(--rule);border-radius:10px;}\n'
            'h1{margin:0 0 12px;font-size:19px;font-weight:600;}\n'
            'p{margin:0 0 10px;color:var(--muted);}\n'
            '.en{font-size:13px;margin-bottom:20px;}\n'
            '.btn{display:inline-block;padding:8px 16px;border-radius:6px;background:var(--accent);'
            'color:#fff;text-decoration:none;font-weight:500;}\n'
            '.btn:hover{opacity:.9;}\n'
            '</style>\n</head>\n<body>\n<main class="card">\n'
            f'<h1>{html.escape(heading)}</h1>\n'
            f'<p>{html.escape(zh_msg)}</p>\n'
            f'<p class="en">{html.escape(en_msg)}</p>\n'
            '<a class="btn" href="/">返回 AutoDrum 首页 / Back to AutoDrum</a>\n'
            '</main>\n</body>\n</html>\n'
        ).encode()
        self._send(status, body, 'text/html; charset=utf-8')

    def _revise_owned_target(
        self, job_id: str, *, html_error: bool = False
    ) -> tuple[Job, Path, threading.Lock] | None:
        self.app.prune_expired_jobs()
        target = self.app.revise_target(job_id)
        if target is None:
            if html_error:
                self._send_revise_error_page(HTTPStatus.NOT_FOUND, expired_session=False)
            else:
                self._json(HTTPStatus.NOT_FOUND, {'error': 'revision session not available'})
            return None
        job, cache_dir, lock = target
        if self.app.hosted and not self._owns_sid(job.owner_sid):
            self._log_hosted(
                'reject.auth',
                job=_short_id(job_id),
                path=_safe_log_path(self.path),
                ip=self._client_ip(),
                status=403,
                reason='session',
            )
            if html_error:
                self._send_revise_error_page(HTTPStatus.FORBIDDEN, expired_session=True)
            else:
                self._json(HTTPStatus.FORBIDDEN, {'error': 'reload the page'})
            return None
        return job, cache_dir, lock

    def _post_revise_draft(self, job_id: str) -> None:
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        if quota_err := self.app.check_hosted_revise_quota(job.owner_sid):
            length = int(self.headers.get('Content-Length') or 0)
            if length > 0 and length <= (1 << 20):
                self._drain(length)
            self._log_hosted(
                'reject.quota',
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                status=quota_err[0].value,
                reason='revise rate limit',
            )
            self._json(quota_err[0], {'error': quota_err[1]})
            return
        try:
            data = self._read_json()
            with lock:
                diff, updated_at = save_revision_draft(
                    cache_dir,
                    data,
                    fallback_title=job.title or job.name,
                    fallback_byline=job.byline,
                )
                active_title, active_byline = active_header_meta(
                    cache_dir,
                    fallback_title=job.title or job.name,
                    fallback_byline=job.byline,
                )
                render_info = render_revision_preview(
                    cache_dir,
                    name=job.name,
                    title=job.title,
                    byline=job.byline,
                    offline=self.app.offline,
                )
        except (FetchError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        except RuntimeError as exc:
            self._json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {'error': self.app.public_error(exc, fallback='revision preview unavailable')},
            )
            return
        layout_approved_opt = (
            bool(data['layout_approved']) if 'layout_approved' in data else None
        )
        rev = self._update_job_revision(
            job, diff=diff, updated_at=updated_at, layout_approved=layout_approved_opt
        )
        if self.app.batch_manifest_path is not None:
            self.app.sync_batch_manifest()
        self._json(
            HTTPStatus.OK,
            {
                'diff': diff,
                'updated_at': updated_at,
                'title': active_title,
                'byline': active_byline,
                'revision': rev,
                'render': render_info,
            },
        )

    def _post_revise_approve(self, job_id: str) -> None:
        if self.app.hosted:
            self._json(
                HTTPStatus.FORBIDDEN,
                {'error': 'batch layout approval is disabled in hosted mode'},
            )
            return
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        try:
            data = self._read_json()
            approved = bool(data.get('approved', True))
            with lock:
                diff, updated_at = save_revision_draft(
                    cache_dir,
                    {'layout_approved': approved},
                    fallback_title=job.title or job.name,
                    fallback_byline=job.byline,
                )
        except (FetchError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        rev = self._update_job_revision(
            job, diff=diff, updated_at=updated_at, layout_approved=approved
        )
        summary = self.app.sync_batch_manifest()
        items = summary['items']
        ids = [item['id'] for item in items]
        next_id: str | None = None
        next_unapproved_id: str | None = None
        if job_id in ids:
            idx = ids.index(job_id)
            ordered = items[idx + 1 :] + items[:idx]
            if ordered:
                next_id = ordered[0]['id']
                for item in ordered:
                    if not item['layout_approved']:
                        next_unapproved_id = item['id']
                        break
        self._json(
            HTTPStatus.OK,
            {
                'layout_approved': approved,
                'updated_at': updated_at,
                'revision': rev,
                'approved_count': summary['approved_count'],
                'total_count': summary['total_count'],
                'next_unapproved_id': next_unapproved_id,
                'next_id': next_id,
            },
        )

    def _post_revise_engrave(self, job_id: str) -> None:
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        if quota_err := self.app.check_hosted_revise_quota(job.owner_sid):
            length = int(self.headers.get('Content-Length') or 0)
            if length > 0 and length <= (1 << 20):
                self._drain(length)
            self._log_hosted(
                'reject.quota',
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                status=quota_err[0].value,
                reason='revise rate limit',
            )
            self._json(quota_err[0], {'error': quota_err[1]})
            return
        try:
            data = self._read_json()
            chosen_purposes = job.purposes
            if 'purposes' in data and data['purposes'] is not None:
                raw_purposes = data['purposes']
                if not isinstance(raw_purposes, list) or not raw_purposes:
                    raise ValueError('choose at least one export purpose')
                cleaned = tuple(
                    dict.fromkeys(str(p).strip() for p in raw_purposes if str(p).strip())
                )
                if not cleaned:
                    raise ValueError('choose at least one export purpose')
                if unknown := [p for p in cleaned if p not in PURPOSES]:
                    raise ValueError(f'unknown export purpose: {", ".join(unknown)}')
                chosen_purposes = cleaned
            render_info: dict[str, Any] | None = None
            with lock:
                updated_at: float | None = None
                if 'bars' in data or 'title' in data or 'byline' in data:
                    _diff, updated_at = save_revision_draft(
                        cache_dir,
                        data,
                        fallback_title=job.title or job.name,
                        fallback_byline=job.byline,
                    )
                files, warning, diff = re_engrave_revision(
                    cache_dir,
                    job.out_dir,
                    name=job.name,
                    purposes=chosen_purposes,
                    title=job.title,
                    byline=job.byline,
                    offline=self.app.offline,
                    purpose_formats=PURPOSES,
                    musescore_formats=MUSESCORE_FORMATS,
                    scrub_paths=self.app.hosted,
                )
                try:
                    render_info = render_revision_preview(
                        cache_dir,
                        name=job.name,
                        title=job.title,
                        byline=job.byline,
                        offline=self.app.offline,
                    )
                except RuntimeError:
                    render_info = None
        except (FetchError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        except Exception as exc:
            self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {'error': self.app.public_error(exc, fallback='score export failed')},
            )
            return

        warning = self.app.public_text(warning)

        with self.app._lock:
            job.purposes = chosen_purposes
            new_resolved = {p.resolve() for p in files}
            preserved_mp4s = [
                Path(p)
                for p in job.files
                if Path(p).suffix.lower() == '.mp4'
                and Path(p).is_file()
                and Path(p).resolve() not in new_resolved
            ]
        merged_files = [*files, *preserved_mp4s]
        primary = next((p for p in files if p.suffix == '.pdf'), None) or (
            next((p for p in files if p.suffix != '.json'), files[0]) if files else None
        )
        entry = {
            'action': 'engrave',
            'timestamp': time.time(),
            'purposes': list(chosen_purposes),
            'diff': diff,
            'path': str(primary) if primary else None,
            'warning': warning,
        }
        rev = self._update_job_revision(
            job,
            diff=diff,
            updated_at=updated_at,
            history_entry=entry,
            written_files=merged_files,
            replace_files=True,
        )
        payload: dict[str, Any] = {
            'files': [p.name for p in files] if self.app.hosted else [str(p) for p in files],
            'path': (primary.name if primary else None)
            if self.app.hosted
            else (str(primary) if primary else None),
            'purposes': list(chosen_purposes),
            'warning': warning,
            'diff': diff,
            'revision': rev,
            'render': render_info,
        }
        if self.app.hosted and files:
            payload['download_url'] = f'/api/jobs/{quote(job.id)}/download'
            payload['download_files'] = [
                {
                    'name': p.name,
                    'url': f'/api/jobs/{quote(job.id)}/download?file={quote(p.name)}',
                }
                for p in files
            ]
            if primary is not None:
                payload['primary_download_url'] = (
                    f'/api/jobs/{quote(job.id)}/download?file={quote(primary.name)}'
                )
        self._log_hosted(
            'revise.engrave',
            job=_short_id(job_id),
            sid=_short_id(job.owner_sid),
            ip=self._client_ip(),
            purposes=','.join(chosen_purposes),
            files=len(files),
        )
        self._json(HTTPStatus.OK, payload)

    def _post_revise_video(self, job_id: str) -> None:
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        want_stream = 'text/event-stream' in (self.headers.get('Accept') or '').lower()
        if quota_err := self.app.check_hosted_video_quota(job.owner_sid):
            length = int(self.headers.get('Content-Length') or 0)
            if 0 < length <= (1 << 20):
                self._drain(length)
            self._log_hosted(
                'reject.quota',
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                status=quota_err[0].value,
                reason='video rate limit',
            )
            self._json(quota_err[0], {'error': quota_err[1]})
            return
        try:
            data = self._read_json()
            raw_modes = data.get('modes')
            if not isinstance(raw_modes, list) or not raw_modes:
                raise ValueError('choose at least one dynamic video mode')
            modes = tuple(dict.fromkeys(str(m).strip() for m in raw_modes if str(m).strip()))
            if not modes:
                raise ValueError('choose at least one dynamic video mode')
            if unknown := [m for m in modes if m not in VIDEO_MODES]:
                raise ValueError(f'unknown video mode: {", ".join(unknown)}')
            audio_track = str(data.get('audio_track') or 'mix').strip()
            if audio_track not in AUDIO_TRACKS:
                raise ValueError(f'unknown audio track: {audio_track!r}')
            default_res = '720p' if self.app.hosted else '1080p'
            resolution = str(data.get('resolution') or default_res).strip()
            if resolution not in VIDEO_RESOLUTIONS:
                raise ValueError(f'unsupported video resolution: {resolution!r}')
            raw_fps = data.get('fps', DEFAULT_VIDEO_FPS)
            if isinstance(raw_fps, bool):
                raise ValueError('invalid fps')
            try:
                fps = int(raw_fps)
            except (TypeError, ValueError) as exc:
                raise ValueError('invalid fps') from exc
            if not (24 <= fps <= 30):
                raise ValueError('fps must be between 24 and 30')
            allow_urls = self.app.allow_url_downloads and not self.app.offline
            if 'video_strip' in modes:
                caps = resolve_video_capabilities(
                    cache_dir,
                    source_url=job.source_url,
                    allow_url_downloads=allow_urls,
                    offline=self.app.offline,
                    allow_external_path=not self.app.hosted,
                )
                if not caps['available'] and not caps['can_fetch']:
                    raise ValueError('no source video available for video_strip export')
        except (FetchError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return

        stream_broken = False

        def _send_sse(payload: dict[str, Any]) -> None:
            nonlocal stream_broken
            if not want_stream or stream_broken:
                return
            frame = f'data: {json.dumps(payload, ensure_ascii=False)}\n\n'.encode()
            try:
                self.wfile.write(frame)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                stream_broken = True

        def _send_error(status: int, err_msg: str) -> None:
            if want_stream:
                _send_sse({'type': 'error', 'status': int(status), 'error': err_msg})
            else:
                self._json(status, {'error': err_msg})

        if want_stream:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()

        acquired = self.app._video_export_sem.acquire(blocking=False)
        if not acquired:
            _send_sse({'type': 'progress', 'phase': 'queued', 'percent': 0})
            self.app._video_export_sem.acquire()

        try:
            max_threads = min(4, max(1, (os.cpu_count() or 2) // 2)) if self.app.hosted else None
            with lock:
                updated_at: float | None = None
                if 'bars' in data or 'title' in data or 'byline' in data:
                    _diff, updated_at = save_revision_draft(
                        cache_dir,
                        data,
                        fallback_title=job.title or job.name,
                        fallback_byline=job.byline,
                    )
                raw_doc, draft, original_bars, bars, auto_breaks, system_breaks, _swing = (
                    _load_active_revision(cache_dir)
                )
                orig_title, orig_byline, active_title, active_byline = _resolve_header_meta(
                    raw_doc,
                    draft,
                    fallback_title=job.title or job.name,
                    fallback_byline=job.byline,
                )
                meta_changed = (active_title != orig_title) or (active_byline != orig_byline)
                diff = compute_revision_diff(
                    original_bars,
                    bars,
                    auto_breaks,
                    system_breaks,
                    meta_changed=meta_changed,
                )
                videos = export_dynamic_videos(
                    cache_dir,
                    job.out_dir,
                    name=job.name,
                    modes=modes,
                    audio_track=audio_track,
                    resolution=resolution,
                    fps=fps,
                    title=active_title,
                    byline=active_byline,
                    source_url=job.source_url,
                    allow_url_downloads=allow_urls,
                    allow_external_video_path=not self.app.hosted,
                    offline=self.app.offline,
                    max_threads=max_threads,
                    on_progress=(
                        lambda ev: _send_sse({'type': 'progress', **ev})
                        if want_stream
                        else None
                    ),
                )
                video_caps = resolve_video_capabilities(
                    cache_dir,
                    source_url=job.source_url,
                    allow_url_downloads=allow_urls,
                    offline=self.app.offline,
                    allow_external_path=not self.app.hosted,
                )
        except (FetchError, ValueError) as exc:
            _send_error(int(getattr(exc, 'status', HTTPStatus.BAD_REQUEST)), str(exc))
            return
        except FileNotFoundError as exc:
            _send_error(int(HTTPStatus.BAD_REQUEST), str(exc))
            return
        except Exception as exc:
            err_msg = self.app.public_error(exc, fallback='dynamic video export failed')
            self._log_hosted(
                'revise.video_error',
                job=_short_id(job_id),
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                error=err_msg,
            )
            _send_error(int(HTTPStatus.INTERNAL_SERVER_ERROR), err_msg)
            return
        finally:
            self.app._video_export_sem.release()

        written_paths = [Path(item['path']) for item in videos]
        primary_video = written_paths[0] if written_paths else None
        entry = {
            'action': 'video',
            'timestamp': time.time(),
            'modes': list(modes),
            'audio_track': audio_track,
            'resolution': resolution,
            'diff': diff,
            'path': str(primary_video) if primary_video else None,
        }
        rev = self._update_job_revision(
            job,
            diff=diff,
            updated_at=updated_at,
            history_entry=entry,
            written_files=written_paths,
            merge_files=True,
        )

        public_videos: list[dict[str, Any]] = []
        for item in videos:
            rec = dict(item)
            if self.app.hosted:
                rec['path'] = item['filename']
                rec['download_url'] = (
                    f'/api/jobs/{quote(job.id)}/download?file={quote(item["filename"])}'
                )
            public_videos.append(rec)

        self._log_hosted(
            'revise.video',
            job=_short_id(job_id),
            sid=_short_id(job.owner_sid),
            ip=self._client_ip(),
            modes=','.join(modes),
            track=audio_track,
            res=resolution,
            files=len(public_videos),
        )
        result_payload: dict[str, Any] = {
            'videos': public_videos,
            'diff': diff,
            'revision': rev,
            'video': video_caps,
        }
        if want_stream:
            _send_sse({'type': 'done', 'result': result_payload})
        else:
            self._json(HTTPStatus.OK, result_payload)

    def _post_revise_contrib(self, job_id: str) -> None:
        if self.app.offline:
            self._json(
                HTTPStatus.BAD_REQUEST,
                {'error': 'Contribution upload is disabled in offline mode'},
            )
            return
        target = self._revise_owned_target(job_id)
        if target is None:
            return
        job, cache_dir, lock = target
        want_stream = 'text/event-stream' in (self.headers.get('Accept') or '').lower()
        try:
            data = self._read_json()
        except (FetchError, ValueError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return

        stream_broken = False

        def _send_sse(payload: dict[str, Any]) -> None:
            nonlocal stream_broken
            if not want_stream or stream_broken:
                return
            frame = f'data: {json.dumps(payload, ensure_ascii=False)}\n\n'.encode()
            try:
                self.wfile.write(frame)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                stream_broken = True

        def _send_error(status: int, err_msg: str) -> None:
            if want_stream:
                _send_sse({'type': 'error', 'status': int(status), 'error': err_msg})
            else:
                self._json(status, {'error': err_msg})

        if want_stream:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()

        try:
            contributor = data.get('contributor')
            all_bars_verified = bool(data.get('all_bars_verified', False))
            clean_contrib = ' '.join(str(contributor or '').split())[:120] or None
            with tempfile.TemporaryDirectory(prefix='autodrum-contrib-') as tmp_dir:
                tmp_zip = Path(tmp_dir) / f'{job.name}_autodrum_contrib.zip'
                _send_sse(
                    {'type': 'progress', 'phase': 'packing', 'sent_bytes': 0, 'total_bytes': 0}
                )
                with lock:
                    updated_at: float | None = None
                    if 'bars' in data or 'title' in data or 'byline' in data:
                        _diff, updated_at = save_revision_draft(
                            cache_dir,
                            data,
                            fallback_title=job.title or job.name,
                            fallback_byline=job.byline,
                        )
                    size_bytes, sha256_hex, diff, upload_meta = build_contrib_zip(
                        cache_dir,
                        tmp_zip,
                        name=job.name,
                        title=job.title,
                        byline=job.byline,
                        source_url=job.source_url,
                        contributor=contributor,
                        all_bars_verified=all_bars_verified,
                    )
                if self.app._contrib_spool is not None:
                    submission = self.app._contrib_spool.enqueue(
                        tmp_zip,
                        size_bytes=size_bytes,
                        sha256_hex=sha256_hex,
                        upload_meta=upload_meta,
                    )
                    _send_sse(
                        {
                            'type': 'progress',
                            'phase': 'finalizing',
                            'sent_bytes': size_bytes,
                            'total_bytes': size_bytes,
                            'attempt': 1,
                        }
                    )
                else:
                    _send_sse(
                        {
                            'type': 'progress',
                            'phase': 'uploading',
                            'sent_bytes': 0,
                            'total_bytes': size_bytes,
                            'attempt': 1,
                        }
                    )

                    def _on_progress(sent: int, total: int, phase: str, attempt: int) -> None:
                        _send_sse(
                            {
                                'type': 'progress',
                                'phase': phase,
                                'sent_bytes': int(sent),
                                'total_bytes': int(total),
                                'attempt': int(attempt),
                            }
                        )

                    submission = upload_contrib_zip(
                        tmp_zip,
                        size_bytes=size_bytes,
                        sha256_hex=sha256_hex,
                        upload_meta=upload_meta,
                        on_progress=_on_progress if want_stream else None,
                    )
        except (FetchError, ValueError) as exc:
            _send_error(int(HTTPStatus.BAD_REQUEST), str(exc))
            return
        except ContribUploadError as exc:
            err_msg = self.app.public_error(exc, fallback='contribution upload failed')
            self._log_hosted(
                'revise.contrib_error',
                job=_short_id(job_id),
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                status=exc.status,
                error=err_msg,
            )
            _send_error(int(exc.status), err_msg)
            return
        except Exception as exc:
            err_msg = self.app.public_error(exc, fallback='contribution upload failed')
            self._log_hosted(
                'revise.contrib_error',
                job=_short_id(job_id),
                sid=_short_id(job.owner_sid),
                ip=self._client_ip(),
                status=500,
                error=err_msg,
            )
            _send_error(int(HTTPStatus.INTERNAL_SERVER_ERROR), err_msg)
            return

        entry = {
            'action': 'contrib',
            'timestamp': time.time(),
            'diff': diff,
            'submission_id': submission['id'],
            'size_bytes': size_bytes,
            'contributor': clean_contrib,
            'all_bars_verified': all_bars_verified,
        }
        rev = self._update_job_revision(
            job,
            diff=diff,
            updated_at=updated_at,
            history_entry=entry,
            contrib_id=submission['id'],
        )
        self._log_hosted(
            'revise.contrib',
            job=_short_id(job_id),
            sid=_short_id(job.owner_sid),
            ip=self._client_ip(),
            id=_short_id(submission['id']),
            bytes=size_bytes,
            verified=all_bars_verified,
            spooled=True if submission.get('queued') else None,
        )
        result_payload: dict[str, Any] = {
            'id': submission['id'],
            'received_at': submission['received_at'],
            'size_bytes': size_bytes,
            'diff': diff,
            'all_bars_verified': all_bars_verified,
            'revision': rev,
        }
        if submission.get('queued'):
            result_payload['queued'] = True
        if want_stream:
            _send_sse({'type': 'done', 'result': result_payload})
        else:
            self._json(HTTPStatus.OK, result_payload)

    def do_DELETE(self) -> None:
        if not self._host_ok() or not self._token_ok():
            return
        parts = urlsplit(self.path).path.strip('/').split('/')
        sid = self._request_sid() if self.app.hosted else None
        if (
            len(parts) == 3
            and parts[:2] == ['api', 'jobs']
            and self.app.remove_job(parts[2], owner_sid=sid)
        ):
            self._json(HTTPStatus.OK, {})
        else:
            self._json(HTTPStatus.CONFLICT, {'error': 'running songs cannot be removed'})

    def _validate_job_options(
        self, kind: str, purposes: tuple[str, ...], raw_out_dir: str, *, job_id: str
    ) -> tuple[Path | None, str | None]:
        if kind not in ('song', 'drums'):
            return None, f'unknown input kind: {kind}'
        if not purposes:
            return None, 'choose at least one purpose'
        if unknown := [p for p in purposes if p not in PURPOSES]:
            return None, f'unknown purpose: {", ".join(unknown)}'
        if self.app.hosted:
            assert self.app._hosted_out_root is not None
            out_dir = (self.app._hosted_out_root / job_id).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            return out_dir, None
        out_dir = Path(raw_out_dir.strip() or self.app.output_dir).expanduser()
        if not out_dir.is_absolute():
            return None, f'save folder must be an absolute path: {out_dir}'
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return None, f'cannot use save folder {out_dir}: {exc.strerror or exc}'
        return out_dir.resolve(), None

    def _new_job_id(self) -> str:
        if self.app.hosted:
            return secrets.token_urlsafe(18)
        return uuid.uuid4().hex[:12]

    def _url_downloads_disabled_error(self) -> str | None:
        if self.app.offline:
            return 'offline mode disables URL downloads'
        if not self.app.allow_url_downloads:
            return 'URL downloads are disabled in hosted mode'
        return None

    def _resolve(self) -> None:
        if reason := self._url_downloads_disabled_error():
            self._json(HTTPStatus.BAD_REQUEST, {'error': reason})
            return
        try:
            data = self._read_json()
            media = fetch.resolve_media(str(data.get('url') or ''))
        except FetchError as exc:
            self._json(exc.status, {'error': str(exc)})
            return
        self._json(HTTPStatus.OK, {
            'url': media.url,
            'title': media.title,
            'duration': media.duration,
            'source': media.source,
            'direct': media.direct,
        })

    def _add_url_job(self) -> None:
        if reason := self._url_downloads_disabled_error():
            self._json(HTTPStatus.BAD_REQUEST, {'error': reason})
            return
        try:
            data = self._read_json()
            url = fetch.extract_url(str(data.get('url') or ''))
            fetch.check_public_host(url)
        except FetchError as exc:
            self._json(exc.status, {'error': str(exc)})
            return
        kind = str(data.get('kind') or 'song')
        raw_purposes = data.get('purposes')
        if isinstance(raw_purposes, list):
            purposes = tuple(str(p).strip() for p in raw_purposes if str(p).strip())
        else:
            purposes = tuple(p.strip() for p in str(raw_purposes or '').split(',') if p.strip())
        sid = self._request_sid() if self.app.hosted else None
        client_ip = self._client_ip()
        if self.app.hosted:
            assert sid is not None
            if quota_err := self.app.check_hosted_quota(sid, client_ip):
                status, reason, code, retry_after = quota_err
                self._log_hosted(
                    'reject.quota',
                    sid=_short_id(sid),
                    ip=client_ip,
                    status=status.value,
                    reason=reason,
                )
                self._json(
                    status,
                    {'error': reason, 'code': code, 'retry_after': retry_after},
                    extra_headers={'Retry-After': str(retry_after)},
                )
                return
        job_id = self._new_job_id()
        out_dir, problem = self._validate_job_options(
            kind, purposes, str(data.get('out_dir') or ''), job_id=job_id
        )
        if problem is not None or out_dir is None:
            self._json(HTTPStatus.BAD_REQUEST, {'error': problem})
            return
        self.app.record_hosted_upload(client_ip)
        job = self.app.add_url_job(
            job_id,
            url,
            kind=kind,
            purposes=purposes,
            out_dir=out_dir,
            title=_clean_text(data.get('title')),
            byline=_clean_text(data.get('byline')),
            owner_sid=sid,
            client_ip=client_ip,
        )
        extra = self._session_cookie_header(sid) if (self.app.hosted and sid) else None
        self._json(HTTPStatus.CREATED, {'id': job.id, 'name': job.name}, extra_headers=extra)

    def _reject_oversized_upload(self, length: int) -> None:
        if length <= (1 << 20):
            self._drain(length)
        else:
            self.close_connection = True
        assert self.app.max_upload_bytes is not None
        limit_mb = self.app.max_upload_bytes / (1024 * 1024)
        client_ip = self._client_ip()
        self.app.record_hosted_upload(client_ip)
        raw_name = unquote(self.headers.get('X-File-Name', '')).strip()
        self._log_hosted(
            'reject.upload',
            sid=_short_id(self._request_sid()),
            ip=client_ip,
            status=413,
            ext=PurePosixPath(raw_name).suffix.lower() or None,
            size=_format_bytes(length),
            reason='file too large',
        )
        self._json(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            {'error': f'file too large (max {limit_mb:g} MB)'},
        )

    def _upload(self) -> None:
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            self._log_hosted(
                'reject.upload',
                sid=_short_id(self._request_sid()),
                ip=self._client_ip(),
                status=400,
                reason='invalid Content-Length',
            )
            self._json(HTTPStatus.BAD_REQUEST, {'error': 'invalid Content-Length'})
            return
        if length < 0:
            self._log_hosted(
                'reject.upload',
                sid=_short_id(self._request_sid()),
                ip=self._client_ip(),
                status=400,
                reason='invalid Content-Length',
            )
            self._json(HTTPStatus.BAD_REQUEST, {'error': 'invalid Content-Length'})
            return
        if (
            self.app.hosted
            and self.app.max_upload_bytes is not None
            and length > self.app.max_upload_bytes
        ):
            self._reject_oversized_upload(length)
            return

        sid = self._request_sid() if self.app.hosted else None
        client_ip = self._client_ip()
        if self.app.hosted:
            assert sid is not None
            if quota_err := self.app.check_hosted_quota(sid, client_ip):
                if length <= (1 << 20):
                    self._drain(length)
                else:
                    self.close_connection = True
                status, reason, code, retry_after = quota_err
                self._log_hosted(
                    'reject.quota',
                    sid=_short_id(sid),
                    ip=client_ip,
                    status=status.value,
                    reason=reason,
                )
                self._json(
                    status,
                    {'error': reason, 'code': code, 'retry_after': retry_after},
                    extra_headers={'Retry-After': str(retry_after)},
                )
                return

        filename = unquote(self.headers.get('X-File-Name', '')).strip()
        suffix = PurePosixPath(filename).suffix.lower()
        kind = self.headers.get('X-Kind', 'song')
        purposes = tuple(p for p in self.headers.get('X-Purposes', '').split(',') if p)
        raw_out_dir = unquote(self.headers.get('X-Out-Dir', ''))
        job_id = self._new_job_id()
        if not filename or suffix not in AUDIO_EXTENSIONS:
            out_dir, problem = None, f'not an audio file: {filename}'
            reason_log = 'unsupported file type'
        else:
            out_dir, problem = self._validate_job_options(
                kind, purposes, raw_out_dir, job_id=job_id
            )
            reason_log = problem or 'invalid options'
        if problem is not None or out_dir is None:
            self._drain(length)
            if self.app.hosted:
                self.app.record_hosted_upload(client_ip)
            self._log_hosted(
                'reject.upload',
                sid=_short_id(sid),
                ip=client_ip,
                status=400,
                ext=suffix or None,
                size=_format_bytes(length),
                reason=reason_log,
            )
            self._json(HTTPStatus.BAD_REQUEST, {'error': problem})
            return
        upload = self.app.upload_dir / f'{job_id}{suffix}'
        remaining = length
        written_bytes = 0
        with upload.open('wb') as fp:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                written_bytes += len(chunk)
                if (
                    self.app.hosted
                    and self.app.max_upload_bytes is not None
                    and written_bytes > self.app.max_upload_bytes
                ):
                    fp.close()
                    upload.unlink(missing_ok=True)
                    if remaining - len(chunk) <= (1 << 20):
                        self._drain(remaining - len(chunk))
                    else:
                        self.close_connection = True
                    self.app.record_hosted_upload(client_ip)
                    limit_mb = self.app.max_upload_bytes / (1024 * 1024)
                    self._log_hosted(
                        'reject.upload',
                        sid=_short_id(sid),
                        ip=client_ip,
                        status=413,
                        ext=suffix or None,
                        size=_format_bytes(written_bytes),
                        reason='file too large',
                    )
                    self._json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {'error': f'file too large (max {limit_mb:g} MB)'},
                    )
                    return
                fp.write(chunk)
                remaining -= len(chunk)
        if remaining:
            upload.unlink(missing_ok=True)
            self._log_hosted(
                'reject.upload',
                sid=_short_id(sid),
                ip=client_ip,
                status=400,
                ext=suffix or None,
                reason='upload was cut off',
            )
            self._json(HTTPStatus.BAD_REQUEST, {'error': 'upload was cut off'})
            return
        duration: float | None = None
        if self.app.hosted and self.app.max_duration_seconds is not None:
            duration = _probe_audio_duration(
                upload, max_probe_seconds=self.app.max_duration_seconds
            )
            if duration is None or duration > self.app.max_duration_seconds:
                upload.unlink(missing_ok=True)
                if (
                    self.app._hosted_out_root is not None
                    and out_dir.parent == self.app._hosted_out_root
                ):
                    shutil.rmtree(out_dir, ignore_errors=True)
                self.app.record_hosted_upload(client_ip)
                if duration is None:
                    self._log_hosted(
                        'reject.upload',
                        sid=_short_id(sid),
                        ip=client_ip,
                        status=400,
                        ext=suffix or None,
                        size=_format_bytes(written_bytes),
                        reason='unreadable audio',
                    )
                    self._json(
                        HTTPStatus.BAD_REQUEST,
                        {'error': 'could not read audio duration; upload a valid audio file'},
                    )
                else:
                    self._log_hosted(
                        'reject.upload',
                        sid=_short_id(sid),
                        ip=client_ip,
                        status=400,
                        ext=suffix or None,
                        size=_format_bytes(written_bytes),
                        duration=f'{round(duration)}s',
                        reason='audio too long',
                    )
                    self._json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            'error': (
                                f'audio too long ({duration:.0f}s; '
                                f'max {self.app.max_duration_seconds:.0f}s)'
                            )
                        },
                    )
                return
        self.app.record_hosted_upload(client_ip)
        job = self.app.add_job(
            job_id, filename, upload, kind=kind, purposes=purposes, out_dir=out_dir,
            title=self._text_header('X-Title'), byline=self._text_header('X-Byline'),
            owner_sid=sid, client_ip=client_ip, size_bytes=written_bytes,
            duration_seconds=duration,
        )
        extra = self._session_cookie_header(sid) if (self.app.hosted and sid) else None
        self._json(HTTPStatus.CREATED, {'id': job.id, 'name': job.name}, extra_headers=extra)

    def _events(self) -> None:
        sid = self._request_sid() if self.app.hosted else None
        if self.app.hosted and self.app.session_token(sid) is None:
            sid = None
        listener = self.app.subscribe(sid)
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        if self.app.hosted and sid:
            for k, v in self._session_cookie_header(sid).items():
                self.send_header(k, v)
        self.end_headers()
        try:
            first = json.dumps(
                {'type': 'state', 'state': self.app.snapshot(sid)},
                ensure_ascii=False,
            )
            self.wfile.write(f'data: {first}\n\n'.encode())
            self.wfile.flush()
            while True:
                try:
                    chunk = f'data: {listener.get(timeout=15)}\n\n'
                except queue.Empty:
                    chunk = ': keep-alive\n\n'
                self.wfile.write(chunk.encode('utf-8'))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.app.unsubscribe(listener)


def make_server(app: App, host: str = '127.0.0.1', port: int = 8765, tries: int = 20) -> Server:
    """Bind `host:port`, moving to the next ports while they are taken."""
    error: OSError | None = None
    for candidate in [port] if port == 0 else range(port, port + tries):
        try:
            server = Server((host, candidate), Handler)
        except OSError as exc:
            error = exc
            continue
        server.app = app
        bound = server.server_port
        allowed = {
            f'127.0.0.1:{bound}',
            f'localhost:{bound}',
            f'[::1]:{bound}',
            f'{host}:{bound}',
            *app.configured_allowed_hosts,
        }
        if app.hosted:
            allowed.update(
                {
                    '127.0.0.1',
                    'localhost',
                    '[::1]',
                    *_EMBEDDED_IFRAME_HOST_PATTERNS,
                }
            )
        app.allowed_hosts = allowed
        return server
    raise OSError(f'no free port from {port} to {port + tries - 1}') from error
