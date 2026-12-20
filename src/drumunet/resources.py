"""Cross-platform DrumUNet checkpoint cache, SHA-256 verification, and on-demand downloads."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

DRUMUNET_RELEASE_REPO = 'yusiwei77-star/AutoDrum'
DRUMUNET_RELEASE_TAG = 'v0.1.0'
DRUMUNET_CHECKPOINT_NAME = 'drumunet_20261220.pt'
DRUMUNET_CHECKPOINT_URL = (
    f'https://github.com/{DRUMUNET_RELEASE_REPO}/releases/download/'
    f'{DRUMUNET_RELEASE_TAG}/{DRUMUNET_CHECKPOINT_NAME}'
)
DRUMUNET_CHECKPOINT_SHA256 = (
    'cf6cc5912dafa145de1219377989b07b019313b29ed8a4dbce9d1498da895018'
)
DEFAULT_DRUMUNET_FILENAMES: tuple[str, ...] = (DRUMUNET_CHECKPOINT_NAME,)


class DrumUNetResourceError(RuntimeError):
    """Raised when the DrumUNet checkpoint is missing, corrupted, or cannot be downloaded."""


class _CrossHostAuthStripRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop GitHub `Authorization` header when redirected to signed CDN storage hosts."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        new_host = urllib.parse.urlsplit(newurl).netloc
        if old_host != new_host:
            for hdr in list(redirected.headers):
                if hdr.lower() == 'authorization':
                    del redirected.headers[hdr]
            for hdr in list(redirected.unredirected_hdrs):
                if hdr.lower() == 'authorization':
                    del redirected.unredirected_hdrs[hdr]
        return redirected


def default_model_cache() -> Path:
    """Return the platform-appropriate default offline model cache directory."""
    if sys.platform == 'win32':
        local_app_data = os.environ.get('LOCALAPPDATA')
        if local_app_data:
            return Path(local_app_data).expanduser() / 'AutoDrum' / 'models'
        return Path.home() / '.cache' / 'autodrum' / 'models'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches' / 'AutoDrum' / 'models'
    xdg_cache = os.environ.get('XDG_CACHE_HOME')
    if xdg_cache:
        return Path(xdg_cache).expanduser() / 'autodrum' / 'models'
    return Path.home() / '.cache' / 'autodrum' / 'models'


def resolve_model_cache(model_cache: Path | str | None = None) -> Path:
    """Resolve the model cache directory honoring `model_cache` and `AUTODRUM_MODEL_CACHE`."""
    if model_cache is not None:
        return Path(model_cache).expanduser().resolve()
    env_cache = os.environ.get('AUTODRUM_MODEL_CACHE')
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    return default_model_cache()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using 1 MiB streaming reads."""
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str, label: str) -> Path:
    """Ensure `path` exists and matches `expected_sha256`."""
    if not path.is_file():
        raise DrumUNetResourceError(f'{label} is not available locally at {path}')
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise DrumUNetResourceError(
            f'{label} failed SHA-256 check at {path}: '
            f'expected {expected_sha256}, got {actual_sha256}'
        )
    return path


def _stream_response_to_file(
    resp: Any,
    target: Path,
    progress: Callable[[int, int | None], None] | None = None,
) -> str:
    digest = hashlib.sha256()
    headers = getattr(resp, 'headers', None)
    raw_len = headers.get('Content-Length') if headers is not None else None
    total = int(raw_len) if raw_len and str(raw_len).isdigit() else None
    downloaded = 0
    if progress is not None:
        progress(0, total)
    with target.open('wb') as out_fp:
        while chunk := resp.read(256 * 1024):
            out_fp.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)
            if progress is not None:
                progress(downloaded, total)
    return digest.hexdigest()


def _download_via_github_api(
    repo: str,
    tag: str,
    asset_name: str,
    tmp_path: Path,
    token: str,
    timeout: float,
    progress: Callable[[int, int | None], None] | None = None,
) -> str:
    opener = urllib.request.build_opener(_CrossHostAuthStripRedirectHandler())
    release_req = urllib.request.Request(
        f'https://api.github.com/repos/{repo}/releases/tags/{tag}',
        headers={
            'Accept': 'application/vnd.github+json',
            'Authorization': f'Bearer {token}',
            'User-Agent': 'AutoDrum',
        },
    )
    with opener.open(release_req, timeout=timeout) as resp:
        release_doc = json.loads(resp.read().decode('utf-8'))

    asset_url: str | None = None
    for asset in release_doc.get('assets', ()):
        if asset.get('name') == asset_name:
            asset_url = str(asset['url'])
            break
    if not asset_url:
        raise DrumUNetResourceError(f'Asset {asset_name!r} not found in {repo}@{tag}')

    asset_req = urllib.request.Request(
        asset_url,
        headers={
            'Accept': 'application/octet-stream',
            'Authorization': f'Bearer {token}',
            'User-Agent': 'AutoDrum',
        },
    )
    with opener.open(asset_req, timeout=timeout) as asset_resp:
        return _stream_response_to_file(asset_resp, tmp_path, progress=progress)


def _download_via_gh(
    repo: str,
    tag: str,
    asset_name: str,
    tmp_path: Path,
    timeout: float,
) -> str:
    gh = shutil.which('gh')
    if gh is None:
        raise FileNotFoundError('gh CLI not found on PATH')
    subprocess.run(
        [
            gh,
            'release',
            'download',
            tag,
            '-R',
            repo,
            '-p',
            asset_name,
            '-O',
            str(tmp_path),
            '--clobber',
        ],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )
    return sha256_file(tmp_path)


def _download_drumunet_verified(
    destination: Path,
    *,
    url: str | None = None,
    expected_sha256: str | None = None,
    timeout: float = 180.0,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    resolved_url = url or os.environ.get('DRUMUNET_CHECKPOINT_URL') or DRUMUNET_CHECKPOINT_URL
    expected_digest = expected_sha256 or DRUMUNET_CHECKPOINT_SHA256
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f'.{destination.name}.',
        suffix='.part',
    )
    os.close(fd)
    tmp_path = Path(raw_tmp)

    try:
        actual_sha256: str | None = None
        try:
            with urllib.request.urlopen(resolved_url, timeout=timeout) as resp:
                actual_sha256 = _stream_response_to_file(resp, tmp_path, progress=progress)
        except urllib.error.HTTPError as http_err:
            is_default_gh = resolved_url == DRUMUNET_CHECKPOINT_URL
            if not (is_default_gh and http_err.code in (401, 403, 404)):
                raise

            token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
            if token:
                try:
                    actual_sha256 = _download_via_github_api(
                        DRUMUNET_RELEASE_REPO,
                        DRUMUNET_RELEASE_TAG,
                        DRUMUNET_CHECKPOINT_NAME,
                        tmp_path,
                        token,
                        timeout,
                        progress=progress,
                    )
                except Exception as api_err:
                    if shutil.which('gh') is None:
                        raise DrumUNetResourceError(
                            f'Failed to download {DRUMUNET_CHECKPOINT_NAME} via GitHub API: '
                            f'{api_err}'
                        ) from api_err
            if actual_sha256 is None:
                try:
                    actual_sha256 = _download_via_gh(
                        DRUMUNET_RELEASE_REPO,
                        DRUMUNET_RELEASE_TAG,
                        DRUMUNET_CHECKPOINT_NAME,
                        tmp_path,
                        timeout,
                    )
                except Exception as gh_err:
                    raise DrumUNetResourceError(
                        f'Failed to download {DRUMUNET_CHECKPOINT_NAME} from {resolved_url} '
                        f'(HTTP {http_err.code}). If the repository release is private, set '
                        '`GITHUB_TOKEN`/`GH_TOKEN`, run `gh auth login`, or pass `--weights` / '
                        f'`--offline` with a local file: {gh_err}'
                    ) from http_err

        if actual_sha256 != expected_digest:
            raise DrumUNetResourceError(
                f'DrumUNet checkpoint download failed SHA-256 check from {resolved_url}: '
                f'expected {expected_digest}, got {actual_sha256}'
            )
        os.replace(tmp_path, destination)
        return destination.resolve()
    except DrumUNetResourceError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        tmp_path.unlink(missing_ok=True)
        raise DrumUNetResourceError(
            f'Failed to download {DRUMUNET_CHECKPOINT_NAME} from {resolved_url}: {error}'
        ) from error


def require_drumunet_checkpoint(
    ckpt_path: Path | str | None = None,
    *,
    model_cache: Path | str | None = None,
    allow_download: bool = True,
    verify_cached: bool = True,
    verify_fn: Callable[[Path, str, str], Path] | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Locate, verify, or (when `allow_download=True`) fetch the default DrumUNet checkpoint."""
    if ckpt_path is not None:
        explicit = Path(ckpt_path).expanduser().resolve()
        if not explicit.is_file():
            raise DrumUNetResourceError(f'DrumUNet checkpoint not found at {explicit}')
        return explicit

    env_ckpt = os.environ.get('DRUMUNET_CHECKPOINT')
    if env_ckpt:
        resolved_env = Path(env_ckpt).expanduser().resolve()
        if not resolved_env.is_file():
            raise DrumUNetResourceError(f'DrumUNet checkpoint not found at {resolved_env}')
        return resolved_env

    cache = resolve_model_cache(model_cache)
    primary_cache = cache / DRUMUNET_CHECKPOINT_NAME
    if primary_cache.is_file():
        if verify_cached:
            verifier = verify_fn or verify_file
            return verifier(
                primary_cache, DRUMUNET_CHECKPOINT_SHA256, 'DrumUNet'
            ).resolve()
        return primary_cache.resolve()

    if not allow_download:
        searched = [cache / name for name in DEFAULT_DRUMUNET_FILENAMES]
        raise DrumUNetResourceError(
            'DrumUNet checkpoint not found. Pass `--weights` (`ckpt_path` in Python), set '
            f'`DRUMUNET_CHECKPOINT`, omit `--offline` to auto-download, or place '
            f'`{DRUMUNET_CHECKPOINT_NAME}` inside {cache} (searched: {searched}).'
        )

    return _download_drumunet_verified(primary_cache, progress=progress)
