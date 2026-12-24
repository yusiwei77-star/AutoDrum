"""Render dynamic drum score MP4 videos (`full_score` and `video_strip`) from revision state."""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from bisect import bisect_right
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from audioprep.decode import find_ffmpeg

VIDEO_EXTENSIONS: frozenset[str] = frozenset({'.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'})
VIDEO_MODES: tuple[str, ...] = ('full_score', 'video_strip')
VIDEO_RESOLUTIONS: dict[str, tuple[int, int]] = {
    '720p': (1280, 720),
    '1080p': (1920, 1080),
}
AUDIO_TRACKS: tuple[str, ...] = ('mix', 'drums')
DEFAULT_VIDEO_FPS = 30
DEFAULT_VIDEO_PNG_DPI = 240

_DURATION_RE = re.compile(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)')
_AUDIO_STREAM_RE = re.compile(r'Stream\s+#\d+:\d+[^\n]*Audio:')
_VIDEO_STREAM_LINE_RE = re.compile(r'Stream\s+#\d+:\d+[^\n]*Video:[^\n]*')
_DIMS_RE = re.compile(r',\s*(\d{2,5})x(\d{2,5})(?:\s*\[|,|\s|$)')
_FPS_RE = re.compile(r'(\d+(?:\.\d+)?)\s*(?:fps|tbr)\b')
_ATTACHED_PIC_RE = re.compile(r'\(attached pic\)|\battached\b', re.IGNORECASE)

ProgressCallback = Callable[[dict[str, Any]], None]


def probe_video_stream(path: Path) -> dict[str, Any] | None:
    """Return video stream dimensions/duration/audio presence, ignoring embedded cover art."""
    target = Path(path)
    if not target.is_file():
        return None
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg, '-hide_banner', '-i', str(target)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=15,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    stderr = proc.stderr or ''
    width = 0
    height = 0
    fps: float | None = None
    for match in _VIDEO_STREAM_LINE_RE.finditer(stderr):
        line = match.group(0)
        if _ATTACHED_PIC_RE.search(line):
            continue
        dims = _DIMS_RE.search(line)
        if dims is None:
            continue
        w_val = int(dims.group(1))
        h_val = int(dims.group(2))
        if w_val <= 0 or h_val <= 0:
            continue
        width, height = w_val, h_val
        fps_match = _FPS_RE.search(line)
        if fps_match:
            try:
                parsed_fps = float(fps_match.group(1))
                if parsed_fps > 0:
                    fps = parsed_fps
            except ValueError:
                pass
        break

    if width <= 0 or height <= 0:
        return None

    duration: float | None = None
    if dur_match := _DURATION_RE.search(stderr):
        h, m, s = dur_match.groups()
        duration_val = int(h) * 3600 + int(m) * 60 + float(s)
        if duration_val > 0:
            duration = duration_val

    return {
        'width': width,
        'height': height,
        'duration': duration,
        'fps': fps,
        'has_audio': _AUDIO_STREAM_RE.search(stderr) is not None,
    }


def probe_media_duration(path: Path) -> float | None:
    """Return audio/media duration in seconds via soundfile or ffmpeg."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        import soundfile as sf

        info = sf.info(str(target))
        if info.duration > 0:
            return float(info.duration)
    except Exception:
        pass
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg, '-hide_banner', '-i', str(target)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=15,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if dur_match := _DURATION_RE.search(proc.stderr or ''):
        h, m, s = dur_match.groups()
        val = int(h) * 3600 + int(m) * 60 + float(s)
        return val if val > 0 else None
    return None


def find_cached_source_video(cache_dir: Path) -> Path | None:
    """Return a cached `source_video.<ext>` file inside `cache_dir` if present."""
    for ext in ('.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'):
        candidate = cache_dir / f'source_video{ext}'
        if candidate.is_file():
            return candidate
    return None


def resolve_source_video(
    cache_dir: Path,
    *,
    allow_external_path: bool = True,
) -> Path | None:
    """Resolve an available local source video for `cache_dir`."""
    cached = find_cached_source_video(cache_dir)
    if cached is not None:
        return cached
    if not allow_external_path:
        return None
    raw_path = cache_dir / 'raw_prediction.json'
    if not raw_path.is_file():
        return None
    try:
        from autodrum.web.revise import _read_json

        raw_doc = _read_json(raw_path)
    except Exception:
        return None
    rmeta = raw_doc.get('revision_meta') or {}
    ext_raw = rmeta.get('source_video_path')
    if isinstance(ext_raw, str) and ext_raw.strip():
        candidate = Path(ext_raw.strip())
        if candidate.is_file():
            return candidate
    return None


def can_fetch_url_video(source_url: str | None) -> bool:
    """Return True if `source_url` points to a supported video platform or video file URL."""
    if not isinstance(source_url, str) or not source_url.strip():
        return False
    from urllib.parse import unquote, urlsplit

    from autodrum.web.fetch import FetchError, _is_platform_host, extract_url

    try:
        cleaned = extract_url(source_url)
    except FetchError:
        return False
    parsed = urlsplit(cleaned)
    if _is_platform_host(parsed.hostname):
        return True
    suffix = Path(unquote(parsed.path)).suffix.lower()
    return suffix in VIDEO_EXTENSIONS


def capture_source_video(
    source: Path,
    cache_dir: Path,
    *,
    copy_file: bool,
    scrub_paths: bool,
) -> dict[str, Any]:
    """Inspect `source` and optionally cache it into `cache_dir/source_video.<ext>`."""
    src = Path(source)
    if not src.is_file() or src.suffix.lower() not in VIDEO_EXTENSIONS:
        return {'has_video': False}

    info = probe_video_stream(src)
    if info is None:
        return {'has_video': False}

    if copy_file:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for existing in cache_dir.glob('source_video.*'):
            existing.unlink(missing_ok=True)
        dst = cache_dir / f'source_video{src.suffix.lower()}'
        try:
            os.link(src, dst)
        except OSError:
            fd, tmp_name = tempfile.mkstemp(
                prefix='.source_video-', suffix=src.suffix.lower(), dir=str(cache_dir)
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                shutil.copy2(src, tmp_path)
                os.replace(tmp_path, dst)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

    meta: dict[str, Any] = {
        'has_video': True,
        'video_width': int(info['width']),
        'video_height': int(info['height']),
    }
    if not scrub_paths and not copy_file:
        meta['source_video_path'] = str(src.resolve())
    return meta


def resolve_video_capabilities(
    cache_dir: Path,
    *,
    source_url: str | None = None,
    allow_url_downloads: bool = False,
    offline: bool = False,
    allow_external_path: bool = True,
) -> dict[str, Any]:
    """Describe whether `video_strip` export is immediately ready or fetchable on demand."""
    src = resolve_source_video(cache_dir, allow_external_path=allow_external_path)
    if src is not None:
        width: int | None = None
        height: int | None = None
        raw_path = cache_dir / 'raw_prediction.json'
        if raw_path.is_file():
            try:
                from autodrum.web.revise import _read_json

                rmeta = _read_json(raw_path).get('revision_meta') or {}
                raw_w = rmeta.get('video_width')
                raw_h = rmeta.get('video_height')
                if isinstance(raw_w, int) and isinstance(raw_h, int) and raw_w > 0 and raw_h > 0:
                    width, height = raw_w, raw_h
            except Exception:
                pass
        if width is None or height is None:
            probed = probe_video_stream(src)
            if probed is not None:
                width = int(probed['width'])
                height = int(probed['height'])
        return {
            'available': True,
            'can_fetch': False,
            'source_kind': 'local',
            'width': width,
            'height': height,
        }

    if allow_url_downloads and not offline and can_fetch_url_video(source_url):
        return {
            'available': False,
            'can_fetch': True,
            'source_kind': 'url',
            'width': None,
            'height': None,
        }

    return {
        'available': False,
        'can_fetch': False,
        'source_kind': None,
        'width': None,
        'height': None,
    }


def _flatten_to_white_rgb(image: Image.Image) -> np.ndarray:
    """Convert any PIL image (including RGBA transparency) into contiguous RGB uint8 ndarray."""
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        rgba = image if image.mode == 'RGBA' else image.convert('RGBA')
        bg = Image.new('RGB', rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel('A'))
        return np.asarray(bg, dtype=np.uint8)
    rgb = image if image.mode == 'RGB' else image.convert('RGB')
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))


def _ensure_bar_timings(
    bars: Sequence[dict[str, Any]],
    bpm: float,
) -> tuple[list[dict[str, Any]], float]:
    """Return copied bars with finite monotonic `start_seconds`/`end_seconds` and total duration."""
    eff_bpm = max(20.0, float(bpm or 120.0))
    sec_per_tick = 60.0 / (eff_bpm * 480.0)
    out: list[dict[str, Any]] = []
    cursor = 0.0
    for bar in bars:
        copied = dict(bar)
        dur_ticks = max(1, int(copied.get('duration_ticks', 1920) or 1920))
        nom_dur = dur_ticks * sec_per_tick
        s0 = copied.get('start_seconds')
        s1 = copied.get('end_seconds')
        try:
            start_s = float(s0) if s0 is not None else cursor
        except (TypeError, ValueError):
            start_s = cursor
        if not math.isfinite(start_s):
            start_s = cursor
        try:
            end_s = float(s1) if s1 is not None else (start_s + nom_dur)
        except (TypeError, ValueError):
            end_s = start_s + nom_dur
        if not math.isfinite(end_s) or end_s <= start_s + 1e-4:
            end_s = start_s + nom_dur
        copied['start_seconds'] = start_s
        copied['end_seconds'] = end_s
        cursor = end_s
        out.append(copied)
    return out, cursor


def ensure_score_png_layout(
    cache_dir: Path,
    *,
    name: str,
    title: str | None = None,
    byline: str | None = None,
    dpi: int = DEFAULT_VIDEO_PNG_DPI,
    offline: bool = False,
) -> tuple[dict[str, Any], list[Path], list[dict[str, Any]], float]:
    """Render (or load cached) high-DPI MuseScore PNGs + `mpos`/`spos` layout for video export."""
    import scorecraft.render as render_mod
    from autodrum.web.revise import (
        _engrave_config,
        _layout_matches_system_breaks,
        _load_active_revision,
        _musicxml_system_breaks,
        _prune_preview_cache,
        _read_json,
        _resolve_header_meta,
        _to_score_bars,
        atomic_write_json,
        parse_musescore_layout,
    )
    from scorecraft import EXTENDED_PERCUSSION_KIT, ScoreMetadata
    from scorecraft.musicxml import _build_musicxml_bytes_with_lock_hint

    if int(dpi) <= 0:
        raise ValueError(f'dpi ({dpi}) must be positive')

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
    bpm = float(meta.get('bpm', 120.0))
    score_meta = ScoreMetadata(
        title=active_title,
        artist=active_byline or None,
        bpm=bpm,
        numerator=int(meta.get('numerator', 4)),
        denominator=int(meta.get('denominator', 4)),
    )
    cfg = _engrave_config(system_breaks)
    xml_bytes, auto_needs_lock = _build_musicxml_bytes_with_lock_hint(
        _to_score_bars(bars),
        metadata=score_meta,
        swing=swing,
        profile=EXTENDED_PERCUSSION_KIT,
        config=cfg,
    )
    expected_breaks = _musicxml_system_breaks(xml_bytes)
    unlocked_ver = hashlib.sha256(
        xml_bytes + f'\n--video-png-{int(dpi)}--'.encode()
    ).hexdigest()[:16]
    locked_ver = hashlib.sha256(
        xml_bytes + f'\n--video-png-locked-{int(dpi)}--'.encode()
    ).hexdigest()[:16]

    video_preview_root = cache_dir / 'preview' / 'video_png'
    video_preview_root.mkdir(parents=True, exist_ok=True)
    auto_lock = system_breaks is None and auto_needs_lock
    breaks_sig = '' if system_breaks is None else ','.join(str(b) for b in system_breaks)
    lock_hint_path = video_preview_root / f'lock_hint_{int(dpi)}.txt'
    hinted_lock = (
        bool(breaks_sig)
        and lock_hint_path.is_file()
        and lock_hint_path.read_text(encoding='utf-8').strip() == breaks_sig
    )
    initial_lock = auto_lock or hinted_lock

    def _try_cached(ver: str) -> tuple[dict[str, Any], list[Path]] | None:
        vdir = video_preview_root / ver
        lpath = vdir / 'layout.json'
        if not lpath.is_file():
            return None
        cached_layout = _read_json(lpath)
        png_names = cached_layout.get('png_files') or []
        png_paths = [vdir / str(fname) for fname in png_names]
        if not png_paths or not all(p.is_file() for p in png_paths):
            return None
        if not _layout_matches_system_breaks(cached_layout, expected_breaks):
            return None
        return cached_layout, png_paths

    timed_bars, bar_duration = _ensure_bar_timings(bars, bpm)
    raw_dur = float(meta.get('duration_seconds') or 0.0)
    duration_seconds = max(bar_duration, raw_dur) if raw_dur > 0 else bar_duration

    if (cached := _try_cached(locked_ver)) is not None:
        return cached[0], cached[1], timed_bars, duration_seconds
    if not initial_lock and (cached := _try_cached(unlocked_ver)) is not None:
        return cached[0], cached[1], timed_bars, duration_seconds

    def _run_pass(target_dir: Path, *, lock_breaks: bool) -> tuple[dict[str, Any], list[Path]]:
        xml_path = target_dir / 'score.musicxml'
        xml_path.write_bytes(xml_bytes)
        report = render_mod.render_with_musescore(
            xml_path,
            target_dir,
            formats=('png', 'svg', 'mpos', 'spos'),
            png_dpi=int(dpi),
            export_thumbnail=False,
            allow_download=not offline,
            lock_system_breaks=lock_breaks,
        )
        png_list = [Path(p) for p in report.pages.get('png', ())]
        svg_list = [Path(p) for p in report.pages.get('svg', ())]
        mpos_str = report.outputs.get('mpos')
        spos_str = report.outputs.get('spos')
        if (
            not report.available
            or not png_list
            or not svg_list
            or not mpos_str
            or not spos_str
            or not Path(mpos_str).is_file()
            or not Path(spos_str).is_file()
        ):
            reason = (
                report.error or '; '.join(report.warnings) or 'MuseScore PNG/SVG render failed'
            )
            raise RuntimeError(f'MuseScore rendering failed: {reason}')
        layout_doc = parse_musescore_layout(
            svg_list,
            Path(mpos_str),
            Path(spos_str),
            bars,
            score_meta.bpm,
            mpos_dpi=float(dpi),
        )
        return layout_doc, png_list

    used_lock = initial_lock
    staging = Path(tempfile.mkdtemp(prefix='.render-video-', dir=video_preview_root))
    try:
        layout_doc, png_list = _run_pass(staging, lock_breaks=initial_lock)
        if not used_lock and not _layout_matches_system_breaks(layout_doc, expected_breaks):
            locked_staging = Path(
                tempfile.mkdtemp(prefix='.render-video-lock-', dir=video_preview_root)
            )
            try:
                layout_doc, png_list = _run_pass(locked_staging, lock_breaks=True)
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
        final_ver = locked_ver if used_lock else unlocked_ver
        ver_dir = video_preview_root / final_ver
        layout_doc['png_files'] = [p.name for p in png_list]
        atomic_write_json(staging / 'layout.json', layout_doc)
        if ver_dir.exists():
            shutil.rmtree(ver_dir, ignore_errors=True)
        staging.rename(ver_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    _prune_preview_cache(video_preview_root, final_ver, max_keep=2)
    final_pngs = [video_preview_root / final_ver / fname for fname in layout_doc['png_files']]
    return layout_doc, final_pngs, timed_bars, duration_seconds


def build_measure_anchors(measure: dict[str, Any]) -> list[tuple[float, float]]:
    """Build sorted monotonic `(frac, x)` pairs matching the web editor playhead mapping."""
    mx = float(measure['x'])
    mw = max(1.0, float(measure['w']))
    segs = measure.get('segments') or []
    if len(segs) > 1 and not measure.get('is_multirest'):
        anchors: list[tuple[float, float]] = []
        first_frac = float(segs[0]['frac'])
        if first_frac > 0.0:
            anchors.append((0.0, mx))
        for seg in segs:
            frac = max(0.0, min(1.0, float(seg['frac'])))
            cx = float(seg['x']) + float(seg.get('w', 0.0)) * 0.5
            if anchors:
                frac = max(anchors[-1][0], frac)
                cx = max(anchors[-1][1], cx)
            anchors.append((frac, cx))
        if anchors[-1][0] < 1.0:
            anchors.append((1.0, max(anchors[-1][1], mx + mw)))
        return anchors
    if measure.get('is_multirest'):
        return [(0.0, mx + mw * 0.06), (1.0, mx + mw * 0.94)]
    return [(0.0, mx + mw * 0.08), (1.0, mx + mw * 0.96)]


def _interpolate_anchors(anchors: Sequence[tuple[float, float]], frac: float) -> float:
    f = max(0.0, min(1.0, float(frac)))
    if not anchors:
        return 0.0
    if f <= anchors[0][0]:
        return anchors[0][1]
    for idx in range(1, len(anchors)):
        f0, x0 = anchors[idx - 1]
        f1, x1 = anchors[idx]
        if f <= f1 or idx == len(anchors) - 1:
            span = f1 - f0
            if span <= 1e-6:
                return x1
            return x0 + ((f - f0) / span) * (x1 - x0)
    return anchors[-1][1]


def find_bar_at_time(
    bar_ends: Sequence[float],
    bars: Sequence[dict[str, Any]],
    t_sec: float,
) -> tuple[int, float]:
    """Locate active `(bar_index, bar_frac)` at timestamp `t_sec` using binary search."""
    if not bars:
        return 0, 0.0
    idx = bisect_right(bar_ends, t_sec)
    if idx >= len(bars):
        idx = len(bars) - 1
    bar = bars[idx]
    s0 = float(bar['start_seconds'])
    s1 = float(bar['end_seconds'])
    frac = max(0.0, min(1.0, (t_sec - s0) / (s1 - s0))) if s1 > s0 else 0.0
    return idx, frac


def build_strip_row_fallback(
    measure_by_bar: Sequence[tuple[int, dict[str, Any]] | None],
    *,
    default_row: int = 0,
) -> tuple[list[int], int]:
    """Map each bar index to a monotonic fallback row index so tails never jump to row 0."""
    first_mapped = next(
        (int(item[0]) for item in measure_by_bar if item is not None), int(default_row)
    )
    row_by_bar: list[int] = []
    last_row: int | None = None
    for item in measure_by_bar:
        if item is not None:
            last_row = int(item[0])
            row_by_bar.append(last_row)
        else:
            row_by_bar.append(last_row if last_row is not None else first_mapped)
    end_row = last_row if last_row is not None else first_mapped
    return row_by_bar, end_row


def _last_mapped_end_seconds(
    measure_by_bar: Sequence[Any],
    bars: Sequence[dict[str, Any]],
) -> float | None:
    """Return `end_seconds` of the final bar covered by engraved measures, if any."""
    for b_idx in range(min(len(measure_by_bar), len(bars)) - 1, -1, -1):
        if measure_by_bar[b_idx] is not None:
            return float(bars[b_idx]['end_seconds'])
    return None


def _ink_profile(page_rgb: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Return per-y average ink intensity across `[x0:x1]` (0 = pure white)."""
    if x1 <= x0:
        x0, x1 = 0, page_rgb.shape[1]
    slab = page_rgb[:, x0:x1, :]
    return np.mean(255.0 - slab.astype(np.float32), axis=(1, 2))


def _white_runs(mask: np.ndarray, offset: int) -> list[tuple[int, int]]:
    """Return inclusive-exclusive `(start, end)` runs of True values shifted by `offset`."""
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_run:
            in_run = True
            start = idx
        elif not val and in_run:
            in_run = False
            runs.append((offset + start, offset + idx))
    if in_run:
        runs.append((offset + start, offset + len(mask)))
    return runs


def find_clean_split_y(
    ink: np.ndarray,
    y_lo: int,
    y_hi: int,
    *,
    preference: str = 'longest',
) -> int:
    """Find a clean horizontal cut line between `y_lo` and `y_hi` avoiding ink strokes."""
    lo = max(0, min(len(ink), int(y_lo)))
    hi = max(0, min(len(ink), int(y_hi)))
    if hi <= lo:
        return lo
    runs = _white_runs(ink[lo:hi] <= 0.15, lo)
    if runs:
        if preference == 'last':
            a, b = runs[-1]
        elif preference == 'first':
            a, b = runs[0]
        else:
            a, b = max(runs, key=lambda pair: pair[1] - pair[0])
        return (a + b) // 2
    return lo + int(np.argmin(ink[lo:hi]))


def _trim_ink_bounds_y(ink: np.ndarray, y0: int, y1: int, *, pad: int = 8) -> tuple[int, int]:
    """Tighten `[y0, y1)` around actual non-white ink rows with a small safety pad."""
    lo = max(0, min(len(ink), int(y0)))
    hi = max(lo + 1, min(len(ink), int(y1)))
    active = np.where(ink[lo:hi] > 0.15)[0]
    if active.size == 0:
        return lo, hi
    top = max(lo, lo + int(active[0]) - pad)
    bot = min(hi, lo + int(active[-1]) + 1 + pad)
    return top, max(top + 1, bot)


def _extract_pages_rows_and_header(
    layout: dict[str, Any],
    page_png_paths: Sequence[Path],
) -> tuple[np.ndarray | None, list[dict[str, Any]], int, int]:
    """Slice page PNGs into clean row strips (plus optional Page-1 header) and map measures."""
    pages_info = {int(p['page']): p for p in (layout.get('pages') or ())}
    rows = list(layout.get('rows') or ())
    measures = list(layout.get('measures') or ())
    if not page_png_paths or not rows:
        raise ValueError('score layout contains no rendered pages or rows')

    page_arrays: dict[int, np.ndarray] = {}
    for idx, png_path in enumerate(page_png_paths, 1):
        with Image.open(png_path) as im:
            page_arrays[idx] = _flatten_to_white_rgb(im)

    # Global horizontal content crop across all pages so left/right staff alignment is preserved.
    min_x_px = float('inf')
    max_x2_px = 0.0
    for m in measures:
        pno = int(m['page'])
        if pno not in page_arrays or pno not in pages_info:
            continue
        sx = page_arrays[pno].shape[1] / max(1.0, float(pages_info[pno]['width']))
        min_x_px = min(min_x_px, float(m['x']) * sx)
        max_x2_px = max(max_x2_px, (float(m['x']) + float(m['w'])) * sx)

    ref_w = page_arrays[1].shape[1]
    if not math.isfinite(min_x_px):
        crop_x0, crop_x1 = 0, ref_w
    else:
        pad_l = max(48, round(0.035 * ref_w))
        pad_r = max(36, round(0.025 * ref_w))
        crop_x0 = max(0, int(math.floor(min_x_px)) - pad_l)
        crop_x1 = min(ref_w, int(math.ceil(max_x2_px)) + pad_r)
        if crop_x1 <= crop_x0:
            crop_x0, crop_x1 = 0, ref_w

    # Expand horizontal crop if any row has ink (bar numbers / clefs) just outside measure boxes.
    rows_by_page: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_page.setdefault(int(row['page']), []).append(row)

    header_rgb: np.ndarray | None = None
    extracted_rows: list[dict[str, Any]] = []

    for pno in sorted(rows_by_page):
        page_rgb = page_arrays[pno]
        img_h, img_w = page_rgb.shape[:2]
        p_info = pages_info[pno]
        sx = img_w / max(1.0, float(p_info['width']))
        sy = img_h / max(1.0, float(p_info['height']))
        p_crop_x0 = max(0, min(img_w - 1, crop_x0))
        p_crop_x1 = max(p_crop_x0 + 1, min(img_w, crop_x1))
        ink = _ink_profile(page_rgb, p_crop_x0, p_crop_x1)

        p_rows = sorted(rows_by_page[pno], key=lambda r: float(r['y']))
        staff_tops = [float(r['y']) * sy for r in p_rows]
        staff_bots = [(float(r['y']) + float(r['h'])) * sy for r in p_rows]
        staff_hs = [max(8.0, float(r['h']) * sy) for r in p_rows]

        # Determine top cut of first row on this page.
        first_top_px = staff_tops[0]
        first_sh = staff_hs[0]
        if pno == 1:
            split_hi = int(round(first_top_px - 1.15 * first_sh))
            if split_hi > 16:
                min_gap = max(12, int(round(0.28 * first_sh)))
                wide_runs = [
                    pair
                    for pair in _white_runs(ink[:split_hi] <= 0.15, 0)
                    if pair[1] - pair[0] >= min_gap
                ]
                if wide_runs:
                    gap_a, gap_b = wide_runs[-1]
                    header_split = (gap_a + gap_b) // 2
                else:
                    header_split = find_clean_split_y(
                        ink, max(0, split_hi - round(first_sh)), split_hi, preference='last'
                    )
                if np.any(ink[:header_split] > 0.15):
                    h_y0, h_y1 = _trim_ink_bounds_y(ink, 0, header_split, pad=10)
                    header_rgb = np.ascontiguousarray(page_rgb[h_y0:h_y1, p_crop_x0:p_crop_x1])
                first_row_y0 = header_split
            else:
                first_row_y0 = 0
        else:
            # Exclude top running page header/number while preserving crash/tempo ink above row 0.
            search_lo = max(int(round(0.03 * img_h)), int(round(first_top_px - 1.6 * first_sh)))
            search_hi = max(search_lo + 2, int(round(first_top_px - 0.85 * first_sh)))
            first_row_y0 = find_clean_split_y(ink, search_lo, search_hi, preference='last')
            if first_row_y0 <= 0:
                first_row_y0 = max(0, int(round(first_top_px - 1.35 * first_sh)))

        # Compute split boundaries between consecutive rows on the same page.
        bounds_y: list[int] = [max(0, min(img_h - 1, first_row_y0))]
        for idx in range(len(p_rows) - 1):
            gap_top = staff_bots[idx]
            gap_bot = staff_tops[idx + 1]
            span = gap_bot - gap_top
            if span > 6.0:
                s_lo = int(round(gap_top + 0.20 * span))
                s_hi = int(round(gap_top + 0.80 * span))
                cut_y = find_clean_split_y(ink, s_lo, s_hi, preference='longest')
            else:
                cut_y = int(round(0.5 * (gap_top + gap_bot)))
            bounds_y.append(max(bounds_y[-1] + 1, min(img_h - 1, cut_y)))

        last_bot_px = staff_bots[-1]
        last_sh = staff_hs[-1]
        bot_lo = min(img_h - 1, int(round(last_bot_px + 0.85 * last_sh)))
        bot_hi = min(img_h, int(round(last_bot_px + 1.60 * last_sh)))
        if bot_hi > bot_lo:
            last_end_y = find_clean_split_y(ink, bot_lo, bot_hi, preference='first')
        else:
            last_end_y = min(img_h, int(round(last_bot_px + 1.15 * last_sh)))
        bounds_y.append(max(bounds_y[-1] + 1, min(img_h, last_end_y)))

        for idx, row in enumerate(p_rows):
            raw_y0 = bounds_y[idx]
            raw_y1 = bounds_y[idx + 1]
            y0, y1 = _trim_ink_bounds_y(ink, raw_y0, raw_y1, pad=10)
            y0 = min(y0, max(0, int(math.floor(staff_tops[idx] - 0.55 * staff_hs[idx]))))
            y1 = max(y1, min(img_h, int(math.ceil(staff_bots[idx] + 0.55 * staff_hs[idx]))))
            strip = np.ascontiguousarray(page_rgb[y0:y1, p_crop_x0:p_crop_x1])

            row_measures: list[dict[str, Any]] = []
            for m in measures:
                if int(m['page']) != pno:
                    continue
                if int(row['bar_start']) <= int(m['bar_start']) < int(row['bar_end']):
                    copied_m = {
                        'bar_start': int(m['bar_start']),
                        'bar_end': int(m['bar_end']),
                        'is_multirest': bool(m.get('is_multirest')),
                        'x_px': float(m['x']) * sx - p_crop_x0,
                        'y_px': float(m['y']) * sy - y0,
                        'w_px': float(m['w']) * sx,
                        'h_px': float(m['h']) * sy,
                        'anchors_px': [
                            (frac, ax * sx - p_crop_x0) for frac, ax in build_measure_anchors(m)
                        ],
                        'segments_px': [
                            {
                                'frac': float(s['frac']),
                                'x_px': float(s['x']) * sx - p_crop_x0,
                                'w_px': float(s.get('w', 0.0)) * sx,
                            }
                            for s in (m.get('segments') or ())
                        ],
                    }
                    row_measures.append(copied_m)

            extracted_rows.append(
                {
                    'row_index': int(row['row_index']),
                    'bar_start': int(row['bar_start']),
                    'bar_end': int(row['bar_end']),
                    'strip_rgb': strip,
                    'staff_y_px': staff_tops[idx] - y0,
                    'staff_h_px': staff_hs[idx],
                    'measures': row_measures,
                }
            )

    extracted_rows.sort(key=lambda r: r['row_index'])
    return header_rgb, extracted_rows, crop_x0, crop_x1


def _resize_rgb(arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    if arr.shape[1] == target_w and arr.shape[0] == target_h:
        return arr
    im = Image.fromarray(arr, mode='RGB')
    resized = im.resize((max(1, target_w), max(1, target_h)), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def _blend_rect_inplace(
    frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    h, w = frame.shape[:2]
    rx0 = max(0, min(w, int(x0)))
    rx1 = max(0, min(w, int(x1)))
    ry0 = max(0, min(h, int(y0)))
    ry1 = max(0, min(h, int(y1)))
    if rx1 <= rx0 or ry1 <= ry0:
        return
    roi = frame[ry0:ry1, rx0:rx1].astype(np.float32)
    col = np.array(color, dtype=np.float32)
    blended = roi * (1.0 - alpha) + col * alpha
    frame[ry0:ry1, rx0:rx1] = np.clip(blended, 0, 255).astype(np.uint8)


def _draw_playhead_and_progress(
    frame: np.ndarray,
    *,
    measure: dict[str, Any] | None,
    bar_idx: int,
    bar_frac: float,
    y_offset: float,
    progress_frac: float,
) -> None:
    fh, fw = frame.shape[:2]
    if measure is not None:
        m_y = float(measure['y_canvas']) - y_offset
        m_h = float(measure['h_canvas'])
        cur_y0 = int(round(m_y - 0.55 * m_h))
        cur_y1 = int(round(m_y + 1.55 * m_h))

        if measure['is_multirest']:
            count = max(1, int(measure['bar_end']) - int(measure['bar_start']))
            offset = max(0, min(count - 1, int(bar_idx) - int(measure['bar_start'])))
            overall_frac = (offset + bar_frac) / float(count)
            cx = _interpolate_anchors(measure['anchors_canvas'], overall_frac)
        else:
            cx = _interpolate_anchors(measure['anchors_canvas'], bar_frac)
            segs = measure.get('segments_canvas') or ()
            active_seg = None
            for seg in segs:
                if seg['frac'] <= bar_frac + 1e-4:
                    active_seg = seg
                else:
                    break
            if active_seg is not None:
                seg_w = max(max(6.0, fw * 0.008), active_seg['w_canvas'])
                sx0 = int(round(active_seg['x_canvas'] - seg_w * 0.15))
                sx1 = int(round(active_seg['x_canvas'] + seg_w * 1.15))
                _blend_rect_inplace(frame, sx0, cur_y0, sx1, cur_y1, (166, 102, 48), 0.11)

        half_glow = max(5, round(fw * 0.0045))
        half_line = 2 if fw >= 1600 else 1
        cx_i = int(round(cx))
        _blend_rect_inplace(
            frame, cx_i - half_glow, cur_y0, cx_i + half_glow + 1, cur_y1, (166, 102, 48), 0.24
        )
        _blend_rect_inplace(
            frame, cx_i - half_line, cur_y0, cx_i + half_line + 1, cur_y1, (138, 78, 30), 0.86
        )

    # Subtle bottom progress hairline across the video frame.
    bar_h = 4 if fw >= 1600 else 3
    py0 = max(0, fh - bar_h)
    frame[py0:fh, :, :] = (232, 229, 223)
    prog_w = max(0, min(fw, int(round(fw * max(0.0, min(1.0, progress_frac))))))
    if prog_w > 0:
        frame[py0:fh, :prog_w, :] = (138, 99, 67)


def compute_camera_timeline(
    row_targets: Sequence[tuple[float, float]],
    duration_seconds: float,
    *,
    transition_seconds: float = 0.45,
) -> Callable[[float], float]:
    """Build smooth cubic ease-in-out vertical camera scroll function `camera_y(t)`."""
    if len(row_targets) <= 1:
        y_const = row_targets[0][1] if row_targets else 0.0
        return lambda _t: y_const

    segments: list[tuple[float, float, float, float]] = []
    for idx in range(len(row_targets) - 1):
        _t_cur, y_cur = row_targets[idx]
        t_next, y_next = row_targets[idx + 1]
        if abs(y_next - y_cur) <= 0.5:
            continue
        prev_t = row_targets[idx][0]
        next_t = row_targets[idx + 2][0] if idx + 2 < len(row_targets) else duration_seconds
        t_start = max(prev_t, t_next - 0.12)
        t_end = min(next_t, t_next + max(0.15, transition_seconds - 0.12))
        if t_end <= t_start + 0.02:
            t_start = max(0.0, t_next - 0.05)
            t_end = min(duration_seconds, t_next + 0.05)
        if t_end > t_start:
            segments.append((t_start, t_end, y_cur, y_next))

    if not segments:
        y_const = row_targets[0][1]
        return lambda _t: y_const

    def _eval(t_sec: float) -> float:
        if t_sec <= segments[0][0]:
            return segments[0][2]
        for s_t0, s_t1, y0, y1 in segments:
            if t_sec < s_t0:
                return y0
            if t_sec <= s_t1:
                u = max(0.0, min(1.0, (t_sec - s_t0) / (s_t1 - s_t0)))
                eased = u * u * (3.0 - 2.0 * u)
                return y0 + (y1 - y0) * eased
        return segments[-1][3]

    return _eval


def _run_ffmpeg_raw_pipe(
    cmd: Sequence[str],
    out_path: Path,
    total_frames: int,
    write_frames: Callable[[Any, Callable[[int], None]], None],
    *,
    phase: str,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Run an ffmpeg rawvideo stdin pipeline with deadlock-free stderr logging and atomic rename."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd_out, tmp_out_name = tempfile.mkstemp(
        prefix=f'.{out_path.stem}-', suffix=out_path.suffix or '.mp4', dir=str(out_path.parent)
    )
    os.close(fd_out)
    tmp_out = Path(tmp_out_name)

    final_cmd = [*cmd, str(tmp_out)]
    last_pct = -1

    def _report_frame(frame_idx: int) -> None:
        nonlocal last_pct
        if on_progress is None:
            return
        pct = min(99, max(0, int(round((frame_idx / max(1, total_frames)) * 100))))
        if pct != last_pct:
            last_pct = pct
            on_progress(
                {
                    'phase': phase,
                    'frame': frame_idx,
                    'total_frames': total_frames,
                    'percent': pct,
                }
            )

    with tempfile.TemporaryFile(mode='w+b') as log_fp:
        proc = subprocess.Popen(
            final_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log_fp,
        )
        assert proc.stdin is not None
        broken_pipe_exc: BaseException | None = None
        try:
            write_frames(proc.stdin, _report_frame)
            proc.stdin.flush()
        except BrokenPipeError as exc:
            broken_pipe_exc = exc
        except Exception:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.kill()
            proc.wait()
            tmp_out.unlink(missing_ok=True)
            raise
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

        rc = proc.wait()
        log_fp.seek(0)
        stderr_tail = log_fp.read().decode('utf-8', errors='replace').strip()
        if (
            rc != 0
            or broken_pipe_exc is not None
            or not tmp_out.is_file()
            or tmp_out.stat().st_size == 0
        ):
            tmp_out.unlink(missing_ok=True)
            lines = [ln.strip() for ln in stderr_tail.splitlines() if ln.strip()]
            detail = lines[-1] if lines else (str(broken_pipe_exc) or f'ffmpeg exited {rc}')
            raise RuntimeError(f'Video encoding failed: {detail}')

        os.replace(tmp_out, out_path)
    return out_path


def render_full_score_video(
    layout: dict[str, Any],
    page_png_paths: Sequence[Path],
    bars: Sequence[dict[str, Any]],
    duration_seconds: float,
    audio_path: Path,
    out_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_VIDEO_FPS,
    max_threads: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Render 16:9 full-score dynamic MP4 displaying 3–4 staves with smooth scrolling."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError('ffmpeg is required to export dynamic score videos')
    if not audio_path.is_file():
        raise FileNotFoundError(f'audio track not found: {audio_path}')

    header_rgb, rows, _crop_x0, _crop_x1 = _extract_pages_rows_and_header(layout, page_png_paths)
    src_w = rows[0]['strip_rgb'].shape[1]
    usable_w = max(64, round(width * 0.92))
    scale = usable_w / max(1, src_w)

    # Ensure 3–4 staves fit vertically in the 16:9 viewport.
    row_heights_raw = [r['strip_rgb'].shape[0] for r in rows]
    med_row_h = float(np.median(row_heights_raw))
    max_allowed_row_h = height / 3.25
    if med_row_h * scale > max_allowed_row_h and med_row_h > 0:
        scale = max_allowed_row_h / med_row_h

    scaled_w = max(1, min(width, int(round(src_w * scale))))
    eff_scale = scaled_w / max(1, src_w)
    offset_x = (width - scaled_w) // 2
    top_margin = max(14, round(height * 0.025))
    bot_margin = max(24, round(height * 0.04))
    scaled_med_h = med_row_h * eff_scale
    row_gap = max(
        max(12, round(height * 0.018)),
        min(round(height * 0.085), round(height / 3.85 - scaled_med_h)),
    )

    total_h = top_margin
    scaled_header: np.ndarray | None = None
    if header_rgb is not None and header_rgb.shape[0] > 0:
        hdr_h = max(1, int(round(header_rgb.shape[0] * eff_scale)))
        scaled_header = _resize_rgb(header_rgb, scaled_w, hdr_h)
        total_h += hdr_h + max(10, round(height * 0.016))

    scaled_rows: list[tuple[int, np.ndarray, dict[str, Any]]] = []
    for row in rows:
        raw_strip = row['strip_rgb']
        sh_scaled = max(1, int(round(raw_strip.shape[0] * eff_scale)))
        scaled_strip = _resize_rgb(raw_strip, scaled_w, sh_scaled)
        scaled_rows.append((total_h, scaled_strip, row))
        total_h += sh_scaled + row_gap
    total_h += bot_margin

    canvas_h = max(height, total_h)
    canvas = np.full((canvas_h, width, 3), 255, dtype=np.uint8)
    y_cursor = top_margin
    if scaled_header is not None:
        hh = scaled_header.shape[0]
        canvas[y_cursor : y_cursor + hh, offset_x : offset_x + scaled_w] = scaled_header

    measure_by_bar: list[dict[str, Any] | None] = [None] * len(bars)
    row_targets: list[tuple[float, float]] = []
    max_cam = float(max(0, canvas_h - height))

    for idx, (row_y0, strip_arr, row_meta) in enumerate(scaled_rows):
        rh = strip_arr.shape[0]
        canvas[row_y0 : row_y0 + rh, offset_x : offset_x + scaled_w] = strip_arr
        for m in row_meta['measures']:
            mapped = {
                'bar_start': m['bar_start'],
                'bar_end': m['bar_end'],
                'is_multirest': m['is_multirest'],
                'x_canvas': offset_x + m['x_px'] * eff_scale,
                'y_canvas': row_y0 + m['y_px'] * eff_scale,
                'w_canvas': m['w_px'] * eff_scale,
                'h_canvas': max(8.0, m['h_px'] * eff_scale),
                'anchors_canvas': [
                    (frac, offset_x + ax * eff_scale) for frac, ax in m['anchors_px']
                ],
                'segments_canvas': [
                    {
                        'frac': s['frac'],
                        'x_canvas': offset_x + s['x_px'] * eff_scale,
                        'w_canvas': s['w_px'] * eff_scale,
                    }
                    for s in m['segments_px']
                ],
            }
            for b_idx in range(mapped['bar_start'], min(len(bars), mapped['bar_end'])):
                measure_by_bar[b_idx] = mapped

        b_start = min(max(0, int(row_meta['bar_start'])), max(0, len(bars) - 1))
        t_start = float(bars[b_start]['start_seconds']) if bars else 0.0
        target_y = 0.0 if idx == 0 else min(max_cam, max(0.0, row_y0 - 0.08 * height))
        row_targets.append((t_start, target_y))

    camera_at = compute_camera_timeline(row_targets, duration_seconds)
    score_end_seconds = _last_mapped_end_seconds(measure_by_bar, bars)
    bar_ends = [float(b['end_seconds']) for b in bars]
    total_frames = max(1, int(math.ceil(duration_seconds * fps)))

    cmd = [
        ffmpeg,
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-s',
        f'{width}x{height}',
        '-r',
        str(fps),
        '-i',
        'pipe:0',
        '-i',
        str(audio_path),
        '-map',
        '0:v:0',
        '-map',
        '1:a:0',
        '-c:v',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '20',
        '-tune',
        'stillimage',
        '-pix_fmt',
        'yuv420p',
        '-profile:v',
        'high',
        '-level',
        '4.1',
        '-c:a',
        'aac',
        '-b:a',
        '192k',
        '-movflags',
        '+faststart',
        '-shortest',
    ]
    if max_threads is not None and max_threads > 0:
        cmd.extend(['-threads', str(int(max_threads))])

    def _write_frames(stdin: Any, report: Callable[[int], None]) -> None:
        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)
            cam_y = int(round(max(0.0, min(max_cam, camera_at(t_sec)))))
            frame = canvas[cam_y : cam_y + height].copy()
            b_idx, b_frac = find_bar_at_time(bar_ends, bars, t_sec)
            past_score_end = score_end_seconds is not None and t_sec > score_end_seconds
            active_measure = (
                measure_by_bar[b_idx]
                if (not past_score_end and b_idx < len(measure_by_bar))
                else None
            )
            _draw_playhead_and_progress(
                frame,
                measure=active_measure,
                bar_idx=b_idx,
                bar_frac=b_frac,
                y_offset=float(cam_y),
                progress_frac=t_sec / max(1e-3, duration_seconds),
            )
            stdin.write(frame.tobytes())
            if f_idx % 10 == 0 or f_idx + 1 == total_frames:
                report(f_idx + 1)

    return _run_ffmpeg_raw_pipe(
        cmd,
        out_path,
        total_frames,
        _write_frames,
        phase='rendering_full_score',
        on_progress=on_progress,
    )


def render_video_strip_video(
    layout: dict[str, Any],
    page_png_paths: Sequence[Path],
    bars: Sequence[dict[str, Any]],
    duration_seconds: float,
    source_video: Path,
    audio_path: Path | None,
    out_path: Path,
    *,
    audio_track: str = 'mix',
    use_video_audio_if_mix: bool = True,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_VIDEO_FPS,
    max_threads: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Render fixed 16:9 MP4 with black-padded top video (75%) and single-line score strip (25%)."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError('ffmpeg is required to export dynamic score videos')
    if not source_video.is_file():
        raise FileNotFoundError(f'source video not found: {source_video}')
    video_info = probe_video_stream(source_video)
    if video_info is None:
        raise ValueError(f'invalid source video file: {source_video}')

    strip_h = (int(height) // 4) & ~1
    top_h = int(height) - strip_h

    _header_rgb, rows, _crop_x0, _crop_x1 = _extract_pages_rows_and_header(layout, page_png_paths)
    usable_w = max(64, round(width * 0.94))
    pad_y = max(10, round(strip_h * 0.06))
    usable_h = max(24, strip_h - 2 * pad_y)
    target_staff_h = strip_h * 0.25

    row_strips: list[np.ndarray] = []
    measure_by_bar: list[tuple[int, dict[str, Any]] | None] = [None] * len(bars)

    for r_idx, row in enumerate(rows):
        raw_strip = row['strip_rgb']
        raw_h, raw_w = raw_strip.shape[:2]
        staff_h_px = max(8.0, float(row['staff_h_px']))
        scale_w = usable_w / max(1, raw_w)
        scale_h = usable_h / max(1, raw_h)
        scale_staff = target_staff_h / staff_h_px
        s_row = min(scale_w, scale_h, scale_staff)

        scaled_w = max(1, min(width, int(round(raw_w * s_row))))
        scaled_h = max(1, min(usable_h, int(round(raw_h * s_row))))
        eff_scale = min(scaled_w / max(1, raw_w), scaled_h / max(1, raw_h))
        scaled_w = max(1, int(round(raw_w * eff_scale)))
        scaled_h = max(1, int(round(raw_h * eff_scale)))
        resized = _resize_rgb(raw_strip, scaled_w, scaled_h)

        # Align 5-line staff center consistently across rows while never clipping top/bottom ink.
        staff_cy = (float(row['staff_y_px']) + 0.5 * staff_h_px) * eff_scale
        ideal_y = int(round(0.52 * strip_h - staff_cy))
        paste_y = max(pad_y, min(strip_h - pad_y - scaled_h, ideal_y))
        offset_x = (width - scaled_w) // 2

        strip_bg = np.full((strip_h, width, 3), 255, dtype=np.uint8)
        strip_bg[0:2, :, :] = (212, 208, 200)
        strip_bg[paste_y : paste_y + scaled_h, offset_x : offset_x + scaled_w] = resized
        row_strips.append(strip_bg)

        for m in row['measures']:
            mapped = {
                'bar_start': m['bar_start'],
                'bar_end': m['bar_end'],
                'is_multirest': m['is_multirest'],
                'x_canvas': offset_x + m['x_px'] * eff_scale,
                'y_canvas': paste_y + m['y_px'] * eff_scale,
                'w_canvas': m['w_px'] * eff_scale,
                'h_canvas': max(8.0, m['h_px'] * eff_scale),
                'anchors_canvas': [
                    (frac, offset_x + ax * eff_scale) for frac, ax in m['anchors_px']
                ],
                'segments_canvas': [
                    {
                        'frac': s['frac'],
                        'x_canvas': offset_x + s['x_px'] * eff_scale,
                        'w_canvas': s['w_px'] * eff_scale,
                    }
                    for s in m['segments_px']
                ],
            }
            for b_idx in range(mapped['bar_start'], min(len(bars), mapped['bar_end'])):
                measure_by_bar[b_idx] = (r_idx, mapped)

    row_by_bar, end_row_idx = build_strip_row_fallback(measure_by_bar, default_row=0)
    score_end_seconds = _last_mapped_end_seconds(measure_by_bar, bars)

    use_embedded_audio = (
        audio_track == 'mix' and use_video_audio_if_mix and bool(video_info.get('has_audio'))
    )
    if not use_embedded_audio:
        if audio_path is None or not audio_path.is_file():
            raise FileNotFoundError(f'audio track {audio_track!r} not available')

    bar_ends = [float(b['end_seconds']) for b in bars]
    total_frames = max(1, int(math.ceil(duration_seconds * fps)))

    filter_complex = (
        f'[0:v]fps={fps},tpad=stop_mode=clone:stop=-1,'
        f'scale={width}:{top_h}:force_original_aspect_ratio=decrease:flags=lanczos,'
        f'pad={width}:{top_h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[top];'
        f'[1:v]setsar=1[bot];'
        f'[top][bot]vstack=inputs=2,format=yuv420p[vout]'
    )

    cmd = [
        ffmpeg,
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        str(source_video),
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-s',
        f'{width}x{strip_h}',
        '-r',
        str(fps),
        '-i',
        'pipe:0',
    ]
    if not use_embedded_audio:
        assert audio_path is not None
        cmd.extend(['-i', str(audio_path)])
    audio_map = '0:a:0' if use_embedded_audio else '2:a:0'

    cmd.extend(
        [
            '-filter_complex',
            filter_complex,
            '-map',
            '[vout]',
            '-map',
            audio_map,
            '-c:v',
            'libx264',
            '-preset',
            'veryfast',
            '-crf',
            '20',
            '-pix_fmt',
            'yuv420p',
            '-profile:v',
            'high',
            '-level',
            '4.1',
            '-c:a',
            'aac',
            '-b:a',
            '192k',
            '-movflags',
            '+faststart',
            '-t',
            f'{duration_seconds:.3f}',
        ]
    )
    if max_threads is not None and max_threads > 0:
        cmd.extend(['-threads', str(int(max_threads))])

    def _write_frames(stdin: Any, report: Callable[[int], None]) -> None:
        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)
            b_idx, b_frac = find_bar_at_time(bar_ends, bars, t_sec)
            past_score_end = score_end_seconds is not None and t_sec > score_end_seconds
            entry = (
                measure_by_bar[b_idx]
                if (not past_score_end and b_idx < len(measure_by_bar))
                else None
            )
            if entry is not None:
                r_idx, meas = entry
            else:
                meas = None
                if past_score_end or b_idx >= len(row_by_bar):
                    r_idx = end_row_idx
                else:
                    r_idx = row_by_bar[b_idx]
            frame = row_strips[r_idx].copy()
            _draw_playhead_and_progress(
                frame,
                measure=meas,
                bar_idx=b_idx,
                bar_frac=b_frac,
                y_offset=0.0,
                progress_frac=t_sec / max(1e-3, duration_seconds),
            )
            stdin.write(frame.tobytes())
            if f_idx % 10 == 0 or f_idx + 1 == total_frames:
                report(f_idx + 1)

    return _run_ffmpeg_raw_pipe(
        cmd,
        out_path,
        total_frames,
        _write_frames,
        phase='rendering_video_strip',
        on_progress=on_progress,
    )


def _select_audio_file(cache_dir: Path, audio_track: str) -> Path:
    mix_path = cache_dir / 'mix.mp3'
    drums_path = cache_dir / 'drums.mp3'
    if audio_track == 'drums':
        if drums_path.is_file():
            return drums_path
        raise FileNotFoundError('isolated drum audio track (drums.mp3) is not cached')
    if mix_path.is_file():
        return mix_path
    if drums_path.is_file():
        return drums_path
    raise FileNotFoundError('no cached audio track (mix.mp3 / drums.mp3) in workspace')


def export_dynamic_videos(
    cache_dir: Path,
    out_dir: Path,
    *,
    name: str,
    modes: Sequence[str] = ('full_score',),
    audio_track: str = 'mix',
    resolution: str = '1080p',
    fps: int = DEFAULT_VIDEO_FPS,
    title: str | None = None,
    byline: str | None = None,
    video_path: Path | None = None,
    source_url: str | None = None,
    allow_url_downloads: bool = False,
    allow_external_video_path: bool = True,
    offline: bool = False,
    max_threads: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Export one or both dynamic drum score MP4s from a revision workspace."""
    cleaned_modes = tuple(dict.fromkeys(str(m).strip() for m in modes if str(m).strip()))
    if not cleaned_modes:
        raise ValueError('choose at least one dynamic video mode')
    if unknown := [m for m in cleaned_modes if m not in VIDEO_MODES]:
        raise ValueError(f'unknown video mode: {", ".join(unknown)}')
    if audio_track not in AUDIO_TRACKS:
        raise ValueError(f'unknown audio track: {audio_track!r}')
    if resolution not in VIDEO_RESOLUTIONS:
        raise ValueError(f'unsupported video resolution: {resolution!r}')
    fps_int = int(fps)
    if not (10 <= fps_int <= 60):
        raise ValueError(f'fps ({fps}) must be between 10 and 60')

    width, height = VIDEO_RESOLUTIONS[resolution]
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    audio_path = _select_audio_file(cache_dir, audio_track)

    src_video: Path | None = None
    fetched_from_url = False
    if 'video_strip' in cleaned_modes:
        if video_path is not None:
            candidate = Path(video_path)
            if probe_video_stream(candidate) is None:
                raise ValueError(f'not a valid video file: {candidate}')
            src_video = candidate
        else:
            src_video = resolve_source_video(
                cache_dir, allow_external_path=allow_external_video_path
            )
            if src_video is None and allow_url_downloads and not offline and can_fetch_url_video(
                source_url
            ):
                if on_progress is not None:
                    on_progress({'phase': 'fetching_video', 'percent': 0})
                from autodrum.web import fetch

                assert source_url is not None
                src_video = fetch.download_video(
                    source_url, cache_dir, 'source_video', max_height=height
                )
                fetched_from_url = True
            if src_video is None:
                raise ValueError('no source video available for video_strip export')

    if on_progress is not None:
        on_progress({'phase': 'engraving_score', 'percent': 0})

    layout, png_paths, timed_bars, bar_duration = ensure_score_png_layout(
        cache_dir,
        name=name,
        title=title,
        byline=byline,
        dpi=DEFAULT_VIDEO_PNG_DPI,
        offline=offline,
    )
    audio_dur = probe_media_duration(audio_path)
    duration_seconds = max(bar_duration, audio_dur or 0.0)

    outputs: list[dict[str, Any]] = []
    for mode in cleaned_modes:
        if mode == 'full_score':
            dst = out_root / f'{name}-dynamic-score.mp4'
            written = render_full_score_video(
                layout,
                png_paths,
                timed_bars,
                duration_seconds,
                audio_path,
                dst,
                width=width,
                height=height,
                fps=fps_int,
                max_threads=max_threads,
                on_progress=on_progress,
            )
        else:
            assert src_video is not None
            dst = out_root / f'{name}-video-score.mp4'
            written = render_video_strip_video(
                layout,
                png_paths,
                timed_bars,
                duration_seconds,
                src_video,
                audio_path,
                dst,
                audio_track=audio_track,
                use_video_audio_if_mix=not fetched_from_url,
                width=width,
                height=height,
                fps=fps_int,
                max_threads=max_threads,
                on_progress=on_progress,
            )
        outputs.append(
            {
                'mode': mode,
                'path': str(written),
                'filename': written.name,
                'size_bytes': int(written.stat().st_size),
                'duration_seconds': round(duration_seconds, 3),
                'width': width,
                'height': height,
            }
        )
    return outputs
