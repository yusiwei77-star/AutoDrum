"""Resolve and download online audio URLs (Bilibili, YouTube, direct links) for `autodrum-web`."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

# Video files are read for their audio track (and optionally kept for video-score export).
VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'})
AUDIO_EXTENSIONS = frozenset({
    '.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.aif', '.aiff', '.wma', '.caf',
    '.mp4', '.mov', '.mkv', '.webm',
})

MAX_DURATION_SECONDS = 20 * 60
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_VIDEO_DOWNLOAD_BYTES = 500 * 1024 * 1024

CONTENT_TYPE_EXTS: dict[str, str] = {
    'audio/mpeg': '.mp3',
    'audio/mp3': '.mp3',
    'audio/mp4': '.m4a',
    'audio/x-m4a': '.m4a',
    'audio/aac': '.m4a',
    'audio/wav': '.wav',
    'audio/x-wav': '.wav',
    'audio/wave': '.wav',
    'audio/flac': '.flac',
    'audio/x-flac': '.flac',
    'audio/ogg': '.ogg',
    'application/ogg': '.ogg',
    'audio/opus': '.opus',
    'audio/webm': '.webm',
    'audio/aiff': '.aiff',
    'audio/x-aiff': '.aiff',
    'video/mp4': '.mp4',
    'video/webm': '.webm',
    'video/quicktime': '.mov',
    'video/x-matroska': '.mkv',
}

PLATFORM_HOSTS: tuple[str, ...] = (
    'youtube.com',
    'youtu.be',
    'music.youtube.com',
    'bilibili.com',
    'b23.tv',
    'soundcloud.com',
    'tiktok.com',
    'douyin.com',
    'vimeo.com',
    'bandcamp.com',
)

_USER_AGENT = 'Mozilla/5.0 (compatible; AutoDrum/0.5)'
_URL_IN_TEXT_RE = re.compile(r'https?://\S+', re.IGNORECASE)
_SCHEME_PREFIX_RE = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*://')
_TRAILING_PUNCT = '）】]>》」』"\'.,;，。；！？'
_ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*[mK]')
_CONTENT_RANGE_TOTAL_RE = re.compile(r'^bytes\s+\d+-\d+/(\d+)$', re.IGNORECASE)
_FAKE_IP_NETWORK = ipaddress.IPv4Network('198.18.0.0/15')
_YTDLP_FORMAT = 'bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio[ext=opus]/bestaudio/best'


class FetchError(RuntimeError):
    """Raised when a media URL is invalid, blocked, unsupported, or cannot be fetched."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ResolvedMedia:
    """Metadata preview returned by `/api/resolve` before queuing a download."""

    url: str
    title: str
    duration: float | None
    source: str
    direct: bool
    ext: str | None = None


@dataclass(frozen=True)
class DownloadedMedia:
    """Temporary audio file downloaded for transcription."""

    path: Path
    title: str | None
    duration: float | None
    source: str


def extract_url(raw: str) -> str:
    """Extract and validate an `http://` or `https://` URL from raw input or share text."""
    if not isinstance(raw, str):
        raise FetchError('please enter a URL')
    text = raw.strip()
    if not text:
        raise FetchError('please enter a URL')
    match = _URL_IN_TEXT_RE.search(text)
    if match is None:
        if _SCHEME_PREFIX_RE.match(text):
            raise FetchError('only http:// and https:// URLs are supported')
        raise FetchError('please enter a valid http:// or https:// URL')
    candidate = match.group(0).rstrip(_TRAILING_PUNCT)
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in candidate):
        raise FetchError('URL contains invalid characters')
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in ('http', 'https') or not parsed.hostname:
        raise FetchError('please enter a valid http:// or https:// URL')
    return candidate


def url_fallback_name(url: str) -> str:
    """Derive a human-readable fallback name from a URL path or hostname."""
    parsed = urlsplit(url)
    parts = [unquote(part) for part in parsed.path.split('/') if part]
    if parts:
        last = parts[-1]
        stem = PurePosixPath(last).stem
        if stem and PurePosixPath(last).suffix.lower() in AUDIO_EXTENSIONS:
            return stem
        return last
    return parsed.hostname or 'audio'


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_fake_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return isinstance(ip, ipaddress.IPv4Address) and ip in _FAKE_IP_NETWORK


def check_public_host(url: str) -> None:
    """Reject local, loopback, link-local, or private network hosts to prevent SSRF."""
    host = urlsplit(url).hostname
    if not host:
        raise FetchError('invalid URL hostname')
    host_lower = host.rstrip('.').lower()
    if (
        host_lower == 'localhost'
        or host_lower.endswith('.localhost')
        or host_lower.endswith('.local')
    ):
        raise FetchError('local or private network URLs are not allowed')
    try:
        literal = ipaddress.ip_address(host_lower)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_blocked_ip(literal):
            raise FetchError('local or private network URLs are not allowed')
        return
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        if urllib.request.getproxies():
            return
        raise FetchError(f'could not resolve host: {host}', status=502) from exc
    if not infos:
        raise FetchError(f'could not resolve host: {host}', status=502)
    for info in infos:
        addr_text = str(info[4][0]).split('%', 1)[0]
        try:
            addr = ipaddress.ip_address(addr_text)
        except ValueError:
            continue
        # Virtual Fake-IP addresses (198.18.0.0/15) are assigned to remote domains by TUN proxies.
        if _is_fake_ip(addr):
            continue
        if _is_blocked_ip(addr):
            raise FetchError('local or private network URLs are not allowed')


def _is_platform_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.rstrip('.').lower()
    return any(host == suffix or host.endswith(f'.{suffix}') for suffix in PLATFORM_HOSTS)


def _normalize_source(extractor: str | None, url: str) -> str:
    lower = (extractor or '').lower()
    host = (urlsplit(url).hostname or '').lower()
    if 'youtube' in lower or 'youtube' in host or host == 'youtu.be':
        return 'youtube'
    if 'bilibili' in lower or 'bilibili' in host or host == 'b23.tv':
        return 'bilibili'
    if lower:
        return lower.split(':', 1)[0]
    return host or 'web'


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate redirect targets against scheme and private-network rules before following."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target = extract_url(urljoin(req.full_url, newurl))
        check_public_host(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _disposition_filename(headers: Any) -> str | None:
    raw = headers.get('Content-Disposition') or ''
    match_ext = re.search(r"filename\*\s*=\s*(?:UTF-8|utf-8)''([^;]+)", raw)
    if match_ext:
        name = PurePosixPath(unquote(match_ext.group(1).strip().strip('"\''))).name
        if name:
            return name
    filename = headers.get_filename()
    if filename:
        name = PurePosixPath(filename.strip()).name
        if name:
            return name
    return None


def _response_total_bytes(headers: Any, status: int) -> int | None:
    if status == 206:
        content_range = (headers.get('Content-Range') or '').strip()
        match = _CONTENT_RANGE_TOTAL_RE.match(content_range)
        if match:
            return int(match.group(1))
        return None
    raw = headers.get('Content-Length')
    if raw is None:
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


def _raw_content_type(headers: Any) -> str:
    raw = headers.get('Content-Type') or ''
    return raw.split(';', 1)[0].strip().lower()


def _infer_direct_ext(ctype: str, url: str, disp_name: str | None) -> str | None:
    if disp_name:
        disp_ext = PurePosixPath(disp_name).suffix.lower()
        if disp_ext in AUDIO_EXTENSIONS:
            return disp_ext
    url_ext = PurePosixPath(unquote(urlsplit(url).path)).suffix.lower()
    if ctype in CONTENT_TYPE_EXTS:
        return url_ext if url_ext in AUDIO_EXTENSIONS else CONTENT_TYPE_EXTS[ctype]
    if ctype.startswith(('audio/', 'video/')):
        return url_ext if url_ext in AUDIO_EXTENSIONS else '.audio'
    if (
        ctype in ('', 'application/octet-stream', 'binary/octet-stream')
        and url_ext in AUDIO_EXTENSIONS
    ):
        return url_ext
    return None


def _open_direct(url: str, *, method: str, extra_headers: dict[str, str] | None = None,
                 timeout: float = 15.0) -> Any:
    headers = {'User-Agent': _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers, method=method)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(req, timeout=timeout)


def _probe_direct(url: str, *, max_bytes: int = MAX_DOWNLOAD_BYTES) -> ResolvedMedia | None:
    if _is_platform_host(urlsplit(url).hostname):
        return None
    check_public_host(url)
    url_ext = PurePosixPath(unquote(urlsplit(url).path)).suffix.lower()

    resp = None
    try:
        try:
            resp = _open_direct(url, method='HEAD', timeout=15.0)
        except urllib.error.HTTPError as exc:
            code, reason = exc.code, exc.reason
            exc.close()
            if code in (403, 405, 501):
                try:
                    resp = _open_direct(
                        url, method='GET', extra_headers={'Range': 'bytes=0-0'}, timeout=15.0
                    )
                except urllib.error.HTTPError as get_exc:
                    get_code, get_reason = get_exc.code, get_exc.reason
                    get_exc.close()
                    if get_code == 403:
                        return None
                    if url_ext in AUDIO_EXTENSIONS:
                        raise FetchError(
                            f'HTTP error {get_code}: {get_reason}', status=502
                        ) from get_exc
                    return None
            elif code == 404 and url_ext in AUDIO_EXTENSIONS:
                raise FetchError(f'audio URL not found (HTTP {code})', status=502) from exc
            elif url_ext in AUDIO_EXTENSIONS:
                raise FetchError(f'HTTP error {code}: {reason}', status=502) from exc
            else:
                return None
    except urllib.error.URLError as exc:
        raise FetchError(f'could not reach URL: {exc.reason}', status=502) from exc

    try:
        final_url = resp.geturl()
        check_public_host(final_url)
        status = getattr(resp, 'status', None) or resp.getcode() or 200
        total_bytes = _response_total_bytes(resp.headers, status)
        if total_bytes is not None and total_bytes > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise FetchError(f'file is too large (maximum is {limit_mb} MB)')
        ctype = _raw_content_type(resp.headers)
        disp_name = _disposition_filename(resp.headers)
        ext = _infer_direct_ext(ctype, final_url, disp_name)
        if ext is None:
            return None
        title = PurePosixPath(disp_name).stem if disp_name else url_fallback_name(final_url)
        return ResolvedMedia(
            url=url,
            title=title or url_fallback_name(final_url),
            duration=None,
            source='direct',
            direct=True,
            ext=ext,
        )
    finally:
        resp.close()


def _download_direct(
    url: str,
    dest_dir: Path,
    stem: str,
    *,
    ext_hint: str | None = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> DownloadedMedia:
    check_public_host(url)
    try:
        resp = _open_direct(url, method='GET', timeout=30.0)
    except urllib.error.HTTPError as exc:
        raise FetchError(f'HTTP error {exc.code}: {exc.reason}', status=502) from exc
    except urllib.error.URLError as exc:
        raise FetchError(f'could not reach URL: {exc.reason}', status=502) from exc

    out_path: Path | None = None
    try:
        final_url = resp.geturl()
        check_public_host(final_url)
        status = getattr(resp, 'status', None) or resp.getcode() or 200
        total_bytes = _response_total_bytes(resp.headers, status)
        if total_bytes is not None and total_bytes > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise FetchError(f'file is too large (maximum is {limit_mb} MB)')
        ctype = _raw_content_type(resp.headers)
        disp_name = _disposition_filename(resp.headers)
        ext = _infer_direct_ext(ctype, final_url, disp_name) or ext_hint
        if ext is None or ctype.startswith('text/html'):
            raise FetchError('URL does not point to a supported audio file')
        out_path = dest_dir / f'{stem}{ext}'
        written = 0
        with out_path.open('wb') as fp:
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    limit_mb = max_bytes // (1024 * 1024)
                    raise FetchError(f'file is too large (maximum is {limit_mb} MB)')
                fp.write(chunk)
        if written == 0:
            raise FetchError('downloaded audio file is empty', status=502)
        title = PurePosixPath(disp_name).stem if disp_name else url_fallback_name(final_url)
        return DownloadedMedia(
            path=out_path,
            title=title or None,
            duration=None,
            source='direct',
        )
    except Exception:
        if out_path is not None:
            out_path.unlink(missing_ok=True)
        raise
    finally:
        resp.close()


class _QuietLogger:
    """Capture `yt-dlp` error output without writing to stdout/stderr."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def debug(self, _msg: str) -> None:
        return None

    def warning(self, _msg: str) -> None:
        return None

    def error(self, msg: str) -> None:
        self.errors.append(msg)


def _friendly_ytdlp_error(raw: str, url: str) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub('', raw).strip()
    lower = cleaned.lower()
    if 'sign in to confirm' in lower or 'not a bot' in lower:
        return (
            'YouTube blocked automated access ("confirm you\'re not a bot"); '
            'try a Bilibili link, update yt-dlp, or upload a local audio file'
        )
    if 'private video' in lower or 'video is unavailable' in lower or 'has been removed' in lower:
        return 'this video is unavailable or private'
    if 'geo' in lower and 'restrict' in lower:
        return 'this video is region-restricted'
    if 'unsupported url' in lower:
        return 'this URL is not supported'
    if 'certificate verify failed' in lower or 'certificateverifyerror' in lower:
        return (
            'TLS certificate verification failed; check your HTTPS proxy certificate '
            'or set SSL_CERT_FILE'
        )
    if any(tok in lower for tok in ('timed out', 'timeout', 'ssl', 'name or service not known',
                                    'nodename nor servname', 'failed to resolve', 'connection')):
        return 'could not reach this URL; check your network or proxy settings'
    if cleaned.startswith('ERROR:'):
        cleaned = cleaned[len('ERROR:'):].strip()
    if not cleaned:
        return f'could not fetch media from {urlsplit(url).hostname or "URL"}'
    first_line = cleaned.splitlines()[0].strip()
    return first_line[:240]


def _unwrap_and_validate_info(info: dict[str, Any], url: str) -> dict[str, Any]:
    if info.get('_type') == 'playlist':
        entries = [entry for entry in (info.get('entries') or []) if isinstance(entry, dict)]
        is_explicit_playlist = '/playlist' in urlsplit(url).path.lower()
        if len(entries) == 1 and not is_explicit_playlist:
            info = entries[0]
        else:
            raise FetchError('please paste a single song or video link, not a playlist')
    if info.get('is_live') or info.get('live_status') == 'is_live':
        raise FetchError('live streams are not supported')
    duration = info.get('duration')
    if duration is not None and float(duration) > MAX_DURATION_SECONDS:
        mins = int(round(float(duration) / 60))
        max_mins = MAX_DURATION_SECONDS // 60
        raise FetchError(f'audio is too long ({mins} min); maximum is {max_mins} min')
    return info


def _import_ytdlp() -> Any | None:
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError:
        return None
    return yt_dlp


def _use_system_ssl_certs() -> bool:
    """Return True when custom CA overrides are configured via SSL_CERT_FILE/SSL_CERT_DIR."""
    ca_file = os.environ.get('SSL_CERT_FILE', '').strip()
    ca_dir = os.environ.get('SSL_CERT_DIR', '').strip()
    return bool((ca_file and Path(ca_file).is_file()) or (ca_dir and Path(ca_dir).is_dir()))


def _ytdlp_resolve(url: str) -> ResolvedMedia:
    use_sys_certs = _use_system_ssl_certs()
    yt_dlp = _import_ytdlp()
    if yt_dlp is not None:
        logger = _QuietLogger()
        opts: dict[str, Any] = {
            'quiet': True,
            'no_warnings': True,
            'noplaylist': True,
            'skip_download': True,
            'socket_timeout': 20,
            'format': 'bestaudio/best',
            'logger': logger,
        }
        if use_sys_certs:
            opts['compat_opts'] = {'no-certifi'}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as exc:
            detail = '\n'.join(logger.errors) or str(exc)
            raise FetchError(_friendly_ytdlp_error(detail, url), status=502) from exc
        if not isinstance(info, dict):
            raise FetchError('could not read media info from URL', status=502)
    else:
        exe = shutil.which('yt-dlp')
        if exe is None:
            raise FetchError(
                "yt-dlp is not installed; install it with 'pip install yt-dlp' "
                '(direct audio URLs still work)'
            )
        cmd = [exe, '--no-playlist', '--dump-single-json', '--no-warnings', '--skip-download']
        if use_sys_certs:
            cmd += ['--compat-options', 'no-certifi']
        cmd += ['--', url]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FetchError(f'could not resolve URL: {exc}', status=502) from exc
        if proc.returncode != 0 or not proc.stdout.strip():
            raise FetchError(_friendly_ytdlp_error(proc.stderr, url), status=502)
        try:
            info = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise FetchError('could not parse media metadata', status=502) from exc

    info = _unwrap_and_validate_info(info, url)
    title = ' '.join(str(info.get('title') or '').split()) or url_fallback_name(url)
    duration = float(info['duration']) if info.get('duration') is not None else None
    source = _normalize_source(info.get('extractor_key') or info.get('extractor'), url)
    return ResolvedMedia(
        url=url,
        title=title,
        duration=duration,
        source=source,
        direct=False,
        ext=f".{info['ext']}" if info.get('ext') else None,
    )


def _cleanup_prefix(dest_dir: Path, stem: str) -> None:
    for candidate in dest_dir.glob(f'{stem}.*'):
        candidate.unlink(missing_ok=True)


def _find_downloaded_file(dest_dir: Path, stem: str, info: dict[str, Any] | None = None,
                          ydl: Any = None) -> Path | None:
    if isinstance(info, dict):
        for item in info.get('requested_downloads') or ():
            filepath = item.get('filepath') if isinstance(item, dict) else None
            if filepath and Path(filepath).is_file():
                return Path(filepath)
        if ydl is not None:
            prepared = Path(ydl.prepare_filename(info))
            if prepared.is_file():
                return prepared
    for candidate in sorted(dest_dir.glob(f'{stem}.*')):
        if candidate.is_file() and candidate.suffix not in ('.part', '.ytdl'):
            return candidate
    return None


def _ytdlp_match_filter(entry: dict[str, Any], *, incomplete: bool = False) -> str | None:
    del incomplete
    if entry.get('is_live') or entry.get('live_status') == 'is_live':
        return 'live streams are not supported'
    dur = entry.get('duration')
    if dur is not None and float(dur) > MAX_DURATION_SECONDS:
        mins = int(round(float(dur) / 60))
        max_mins = MAX_DURATION_SECONDS // 60
        return f'audio is too long ({mins} min); maximum is {max_mins} min'
    return None


def _ytdlp_download(url: str, dest_dir: Path, stem: str) -> DownloadedMedia:
    yt_dlp = _import_ytdlp()
    out_path: Path | None = None
    info: dict[str, Any] | None = None

    try:
        use_sys_certs = _use_system_ssl_certs()
        if yt_dlp is not None:
            logger = _QuietLogger()
            opts: dict[str, Any] = {
                'format': _YTDLP_FORMAT,
                'outtmpl': str(dest_dir / f'{stem}.%(ext)s'),
                'noplaylist': True,
                'max_filesize': MAX_DOWNLOAD_BYTES,
                'socket_timeout': 30,
                'retries': 2,
                'quiet': True,
                'no_warnings': True,
                'match_filter': _ytdlp_match_filter,
                'logger': logger,
            }
            if use_sys_certs:
                opts['compat_opts'] = {'no-certifi'}
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    raw_info = ydl.extract_info(url, download=True)
                    if not isinstance(raw_info, dict):
                        raise FetchError('could not download audio from URL', status=502)
                    info = _unwrap_and_validate_info(raw_info, url)
                    out_path = _find_downloaded_file(dest_dir, stem, info, ydl)
            except FetchError:
                raise
            except Exception as exc:
                detail = '\n'.join(logger.errors) or str(exc)
                raise FetchError(_friendly_ytdlp_error(detail, url), status=502) from exc
        else:
            exe = shutil.which('yt-dlp')
            if exe is None:
                raise FetchError(
                    "yt-dlp is not installed; install it with 'pip install yt-dlp' "
                    '(direct audio URLs still work)'
                )
            cmd = [
                exe,
                '--no-playlist',
                '--no-warnings',
                '--print', 'after_move:filepath',
                '-f', _YTDLP_FORMAT,
                '--max-filesize', str(MAX_DOWNLOAD_BYTES),
                '--match-filter', f'!is_live & duration<={MAX_DURATION_SECONDS}',
                '-o', str(dest_dir / f'{stem}.%(ext)s'),
            ]
            if use_sys_certs:
                cmd += ['--compat-options', 'no-certifi']
            cmd += ['--', url]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=300,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise FetchError(f'download failed: {exc}', status=502) from exc
            if proc.returncode != 0:
                raise FetchError(_friendly_ytdlp_error(proc.stderr, url), status=502)
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines and Path(lines[-1]).is_file():
                out_path = Path(lines[-1])
            else:
                out_path = _find_downloaded_file(dest_dir, stem)

        if out_path is None or not out_path.is_file():
            raise FetchError('audio download produced no file', status=502)
        size = out_path.stat().st_size
        if size == 0:
            raise FetchError('downloaded audio file is empty', status=502)
        if size > MAX_DOWNLOAD_BYTES:
            limit_mb = MAX_DOWNLOAD_BYTES // (1024 * 1024)
            raise FetchError(f'file is too large (maximum is {limit_mb} MB)')
    except Exception:
        _cleanup_prefix(dest_dir, stem)
        raise

    title = ' '.join(str((info or {}).get('title') or '').split()) or None
    duration = (
        float(info['duration']) if info and info.get('duration') is not None else None
    )
    source = _normalize_source(
        (info or {}).get('extractor_key') or (info or {}).get('extractor'), url
    )
    return DownloadedMedia(path=out_path, title=title, duration=duration, source=source)


def resolve_media(raw_url: str) -> ResolvedMedia:
    """Resolve metadata for a Bilibili, YouTube, or direct audio URL without downloading."""
    url = extract_url(raw_url)
    check_public_host(url)
    direct = _probe_direct(url)
    if direct is not None:
        return direct
    return _ytdlp_resolve(url)


def download_media(raw_url: str, dest_dir: Path, stem: str) -> DownloadedMedia:
    """Download audio from a Bilibili, YouTube, or direct audio URL into `dest_dir`."""
    url = extract_url(raw_url)
    check_public_host(url)
    direct = _probe_direct(url)
    if direct is not None:
        return _download_direct(direct.url, dest_dir, stem, ext_hint=direct.ext)
    return _ytdlp_download(url, dest_dir, stem)


def download_video(
    raw_url: str,
    dest_dir: Path,
    stem: str,
    *,
    max_height: int = 1080,
) -> Path:
    """Download video (<= `max_height`p) from a URL into `dest_dir/<stem>.<ext>`."""
    from audioprep.decode import find_ffmpeg
    from autodrum.dynamic_video import probe_video_stream

    url = extract_url(raw_url)
    check_public_host(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f'.{stem}-vid-', dir=str(dest_dir)))

    try:
        direct = _probe_direct(url, max_bytes=MAX_VIDEO_DOWNLOAD_BYTES)
        out_path: Path | None = None
        if direct is not None and direct.ext in VIDEO_EXTENSIONS:
            media = _download_direct(
                direct.url,
                stage_dir,
                stem,
                ext_hint=direct.ext,
                max_bytes=MAX_VIDEO_DOWNLOAD_BYTES,
            )
            out_path = media.path
        else:
            max_h = max(360, int(max_height))
            fmt = (
                f'bestvideo[height<={max_h}][ext=mp4]+bestaudio[ext=m4a]/'
                f'bestvideo[height<={max_h}]+bestaudio/'
                f'best[height<={max_h}][ext=mp4]/'
                f'best[height<={max_h}]/best'
            )
            ffmpeg_bin = find_ffmpeg()
            use_sys_certs = _use_system_ssl_certs()
            yt_dlp = _import_ytdlp()

            if yt_dlp is not None:
                logger = _QuietLogger()
                opts: dict[str, Any] = {
                    'format': fmt,
                    'merge_output_format': 'mp4',
                    'outtmpl': str(stage_dir / f'{stem}.%(ext)s'),
                    'noplaylist': True,
                    'max_filesize': MAX_VIDEO_DOWNLOAD_BYTES,
                    'socket_timeout': 30,
                    'retries': 2,
                    'quiet': True,
                    'no_warnings': True,
                    'match_filter': _ytdlp_match_filter,
                    'logger': logger,
                }
                if ffmpeg_bin:
                    opts['ffmpeg_location'] = ffmpeg_bin
                if use_sys_certs:
                    opts['compat_opts'] = {'no-certifi'}
                try:
                    with yt_dlp.YoutubeDL(opts) as ydl:
                        raw_info = ydl.extract_info(url, download=True)
                        if not isinstance(raw_info, dict):
                            raise FetchError('could not download video from URL', status=502)
                        info = _unwrap_and_validate_info(raw_info, url)
                        out_path = _find_downloaded_file(stage_dir, stem, info, ydl)
                except FetchError:
                    raise
                except Exception as exc:
                    detail = '\n'.join(logger.errors) or str(exc)
                    raise FetchError(_friendly_ytdlp_error(detail, url), status=502) from exc
            else:
                exe = shutil.which('yt-dlp')
                if exe is None:
                    raise FetchError(
                        "yt-dlp is not installed; install it with 'pip install yt-dlp'"
                    )
                cmd = [
                    exe,
                    '--no-playlist',
                    '--no-warnings',
                    '--print',
                    'after_move:filepath',
                    '-f',
                    fmt,
                    '--merge-output-format',
                    'mp4',
                    '--max-filesize',
                    str(MAX_VIDEO_DOWNLOAD_BYTES),
                    '--match-filter',
                    f'!is_live & duration<={MAX_DURATION_SECONDS}',
                    '-o',
                    str(stage_dir / f'{stem}.%(ext)s'),
                ]
                if ffmpeg_bin:
                    cmd += ['--ffmpeg-location', ffmpeg_bin]
                if use_sys_certs:
                    cmd += ['--compat-options', 'no-certifi']
                cmd += ['--', url]
                try:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        encoding='utf-8',
                        errors='replace',
                        timeout=600,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise FetchError(f'video download failed: {exc}', status=502) from exc
                if proc.returncode != 0:
                    raise FetchError(_friendly_ytdlp_error(proc.stderr, url), status=502)
                lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
                if lines and Path(lines[-1]).is_file():
                    out_path = Path(lines[-1])
                else:
                    out_path = _find_downloaded_file(stage_dir, stem)

        if out_path is None or not out_path.is_file():
            raise FetchError('video download produced no file', status=502)
        if out_path.stat().st_size == 0:
            raise FetchError('downloaded video file is empty', status=502)
        if out_path.stat().st_size > MAX_VIDEO_DOWNLOAD_BYTES:
            limit_mb = MAX_VIDEO_DOWNLOAD_BYTES // (1024 * 1024)
            raise FetchError(f'file is too large (maximum is {limit_mb} MB)')
        if probe_video_stream(out_path) is None:
            raise FetchError('downloaded file does not contain a video stream', status=502)

        ext = out_path.suffix.lower() or '.mp4'
        for stale in dest_dir.glob(f'{stem}.*'):
            stale.unlink(missing_ok=True)
        final_path = dest_dir / f'{stem}{ext}'
        os.replace(out_path, final_path)
        return final_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
