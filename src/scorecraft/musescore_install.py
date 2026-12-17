"""Zero-admin portable MuseScore Studio 4 cache, download, SHA-256 verification, and unpack."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MUSESCORE_RELEASE_TAG = 'v4.7.7'
MUSESCORE_VERSION = '4.7.7'


@dataclass(frozen=True)
class MuseScoreAssetSpec:
    """Pinned official MuseScore Studio release archive metadata for one target platform."""

    platform_key: str
    filename: str
    url: str
    sha256: str
    kind: Literal['dmg', 'appimage', 'msi']


MUSESCORE_ASSETS: dict[str, MuseScoreAssetSpec] = {
    'darwin': MuseScoreAssetSpec(
        platform_key='darwin',
        filename='MuseScore-Studio-4.7.7.261109195.dmg',
        url=(
            'https://github.com/musescore/MuseScore/releases/download/'
            'v4.7.7/MuseScore-Studio-4.7.7.261109195.dmg'
        ),
        sha256='16a6b33bb12f4a54cd97dfe8e7bc2f21477b9897e4c503e26fa3e332e4ddf8ad',
        kind='dmg',
    ),
    'linux-x86_64': MuseScoreAssetSpec(
        platform_key='linux-x86_64',
        filename='MuseScore-Studio-4.7.7.261109195-x86_64.AppImage',
        url=(
            'https://github.com/musescore/MuseScore/releases/download/'
            'v4.7.7/MuseScore-Studio-4.7.7.261109195-x86_64.AppImage'
        ),
        sha256='8597105814359676483807ce4c4051eaf439bd723ebccaa9160632f56c05a02d',
        kind='appimage',
    ),
    'linux-aarch64': MuseScoreAssetSpec(
        platform_key='linux-aarch64',
        filename='MuseScore-Studio-4.7.7.261109195-aarch64.AppImage',
        url=(
            'https://github.com/musescore/MuseScore/releases/download/'
            'v4.7.7/MuseScore-Studio-4.7.7.261109195-aarch64.AppImage'
        ),
        sha256='39c62201afe179f5d6eed1cf4cc5a7e3431088792421fdf2a1eba4073ce87778',
        kind='appimage',
    ),
    'win32-x86_64': MuseScoreAssetSpec(
        platform_key='win32-x86_64',
        filename='MuseScore-Studio-4.7.7.261109195-x86_64.msi',
        url=(
            'https://github.com/musescore/MuseScore/releases/download/'
            'v4.7.7/MuseScore-Studio-4.7.7.261109195-x86_64.msi'
        ),
        sha256='1e54d88c63c20b348f12d23008b3533fd255e1bc88734a9496a46391c4b072a9',
        kind='msi',
    ),
}


class MuseScoreInstallError(RuntimeError):
    """Raised when portable MuseScore resolution, download, or unpacking fails."""


def default_tool_cache() -> Path:
    """Return the platform-appropriate AutoDrum private tools cache directory."""
    if sys.platform == 'win32':
        local_app_data = os.environ.get('LOCALAPPDATA')
        if local_app_data:
            return Path(local_app_data).expanduser() / 'AutoDrum' / 'tools'
        return Path.home() / '.cache' / 'autodrum' / 'tools'
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Caches' / 'AutoDrum' / 'tools'
    xdg_cache = os.environ.get('XDG_CACHE_HOME')
    if xdg_cache:
        return Path(xdg_cache).expanduser() / 'autodrum' / 'tools'
    return Path.home() / '.cache' / 'autodrum' / 'tools'


def resolve_tool_cache(tool_cache: Path | str | None = None) -> Path:
    """Resolve the AutoDrum tools cache honoring `tool_cache` and `AUTODRUM_TOOL_CACHE`."""
    if tool_cache is not None:
        return Path(tool_cache).expanduser().resolve()
    env_cache = os.environ.get('AUTODRUM_TOOL_CACHE')
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    return default_tool_cache()


def select_musescore_asset(
    plat: str | None = None, machine: str | None = None
) -> MuseScoreAssetSpec:
    """Select the pinned MuseScore Studio 4 release asset matching host OS and CPU architecture."""
    resolved_plat = plat or sys.platform
    arch = (machine or platform.machine()).lower()
    if resolved_plat == 'darwin':
        return MUSESCORE_ASSETS['darwin']
    if resolved_plat.startswith('linux'):
        if arch in ('x86_64', 'amd64'):
            return MUSESCORE_ASSETS['linux-x86_64']
        if arch in ('aarch64', 'arm64'):
            return MUSESCORE_ASSETS['linux-aarch64']
        raise MuseScoreInstallError(f'Unsupported Linux architecture for MuseScore: {arch!r}')
    if resolved_plat == 'win32':
        if arch in ('x86_64', 'amd64', 'arm64', 'aarch64', ''):
            return MUSESCORE_ASSETS['win32-x86_64']
        raise MuseScoreInstallError(f'Unsupported Windows architecture for MuseScore: {arch!r}')
    raise MuseScoreInstallError(f'Unsupported OS platform for MuseScore: {resolved_plat!r}')


def _find_musescore_in_dir(root: Path, plat: str | None = None) -> str | None:
    if not root.is_dir():
        return None
    resolved_plat = plat or sys.platform
    if resolved_plat == 'darwin':
        for application in sorted(root.glob('MuseScore*.app'), reverse=True):
            for binary_name in ('mscore', 'MuseScore', 'MuseScore Studio'):
                binary = application / 'Contents' / 'MacOS' / binary_name
                if binary.is_file():
                    return str(binary)
        return None
    if resolved_plat == 'win32':
        rel_bins = (
            Path('PFiles64') / 'MuseScore 4' / 'bin' / 'MuseScore4.exe',
            Path('PFiles') / 'MuseScore 4' / 'bin' / 'MuseScore4.exe',
            Path('MuseScore 4') / 'bin' / 'MuseScore4.exe',
            Path('MuseScore Studio 4') / 'bin' / 'MuseScore4.exe',
            Path('bin') / 'MuseScore4.exe',
            Path('MuseScore 3') / 'bin' / 'MuseScore3.exe',
        )
        for rel_bin in rel_bins:
            candidate = root / rel_bin
            if candidate.is_file():
                return str(candidate)
        for pattern in ('MuseScore4.exe', 'MuseScore3.exe'):
            matches = sorted(root.rglob(pattern))
            for match in matches:
                if match.is_file():
                    return str(match)
        return None
    if resolved_plat.startswith('linux'):
        candidates = (
            root / 'squashfs-root' / 'AppRun',
            root / 'AppRun',
            root / 'squashfs-root' / 'bin' / 'mscore4portable',
            root / 'squashfs-root' / 'bin' / 'mscore',
            root / 'bin' / 'mscore4portable',
            root / 'bin' / 'mscore',
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        for appimage in sorted(root.glob('MuseScore*.AppImage'), reverse=True):
            if appimage.is_file():
                return str(appimage)
        return None
    return None


def find_cached_musescore(tool_cache: Path | str | None = None) -> str | None:
    """Find an already provisioned portable MuseScore executable inside the tools cache."""
    ms_root = resolve_tool_cache(tool_cache) / 'musescore'
    if not ms_root.is_dir():
        return None
    preferred = ms_root / MUSESCORE_VERSION
    if found := _find_musescore_in_dir(preferred):
        return found
    for entry in sorted(ms_root.iterdir(), reverse=True):
        if entry.name.startswith('.') or entry == preferred or not entry.is_dir():
            continue
        if found := _find_musescore_in_dir(entry):
            return found
    return _find_musescore_in_dir(ms_root)


def _download_verified(
    url: str,
    destination: Path,
    expected_sha256: str,
    *,
    timeout: float,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f'.{destination.name}.',
        suffix='.part',
    )
    os.close(fd)
    part_path = Path(raw_tmp)
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'AutoDrum'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers = getattr(resp, 'headers', None)
            raw_len = headers.get('Content-Length') if headers is not None else None
            total = int(raw_len) if raw_len and str(raw_len).isdigit() else None
            downloaded = 0
            if progress is not None:
                progress(0, total)
            with part_path.open('wb') as out_fp:
                while chunk := resp.read(256 * 1024):
                    out_fp.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, total)
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise MuseScoreInstallError(
                f'MuseScore download failed SHA-256 check from {url}: '
                f'expected {expected_sha256}, got {actual_sha256}'
            )
        os.replace(part_path, destination)
        return destination
    except MuseScoreInstallError:
        part_path.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError, ValueError) as error:
        part_path.unlink(missing_ok=True)
        raise MuseScoreInstallError(f'Failed to download MuseScore from {url}: {error}') from error


def _format_subprocess_error(step: str, error: subprocess.SubprocessError) -> str:
    if isinstance(error, subprocess.TimeoutExpired):
        return f'{step} timed out after {error.timeout}s'
    if isinstance(error, subprocess.CalledProcessError):
        raw = error.stderr or error.stdout or ''
        text = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else str(raw)
        first = next((line.strip() for line in text.splitlines() if line.strip()), '')
        return f'{step} failed (exit {error.returncode}): {first or "no output"}'
    return f'{step} failed: {error}'


def _extract_dmg(
    dmg_path: Path,
    stage_dir: Path,
    work_dir: Path,
    *,
    timeout: float,
) -> None:
    mount_dir = work_dir / 'mnt'
    mount_dir.mkdir(parents=True, exist_ok=True)
    attached = False
    try:
        subprocess.run(
            [
                'hdiutil',
                'attach',
                '-nobrowse',
                '-readonly',
                '-mountpoint',
                str(mount_dir),
                str(dmg_path),
            ],
            input=b'Y\n',
            capture_output=True,
            check=True,
            timeout=timeout,
        )
        attached = True
        apps = sorted(mount_dir.glob('MuseScore*.app'), reverse=True)
        if not apps:
            raise MuseScoreInstallError(
                f'No MuseScore*.app bundle found inside mounted DMG {dmg_path.name}'
            )
        src_app = apps[0]
        dst_app = stage_dir / src_app.name
        if ditto := shutil.which('ditto'):
            subprocess.run(
                [ditto, str(src_app), str(dst_app)],
                check=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
            )
        else:
            shutil.copytree(src_app, dst_app, symlinks=True)
        if xattr := shutil.which('xattr'):
            subprocess.run(
                [xattr, '-dr', 'com.apple.quarantine', str(dst_app)],
                check=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=min(30.0, timeout),
            )
    except subprocess.SubprocessError as error:
        raise MuseScoreInstallError(
            _format_subprocess_error('macOS DMG portable extraction', error)
        ) from error
    finally:
        if attached:
            subprocess.run(
                ['hdiutil', 'detach', str(mount_dir), '-force'],
                check=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=min(60.0, timeout),
            )


def _extract_appimage(
    appimage_path: Path,
    stage_dir: Path,
    *,
    timeout: float,
) -> None:
    try:
        os.chmod(appimage_path, 0o755)
        subprocess.run(
            [str(appimage_path.resolve()), '--appimage-extract'],
            cwd=stage_dir,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        )
        app_run = stage_dir / 'squashfs-root' / 'AppRun'
        if app_run.is_file():
            os.chmod(app_run, 0o755)
    except subprocess.SubprocessError as error:
        raise MuseScoreInstallError(
            _format_subprocess_error('Linux AppImage extraction', error)
        ) from error
    except OSError as error:
        raise MuseScoreInstallError(f'Linux AppImage extraction failed: {error}') from error


def _extract_msi(
    msi_path: Path,
    stage_dir: Path,
    *,
    timeout: float,
) -> None:
    try:
        subprocess.run(
            [
                'msiexec',
                '/a',
                str(msi_path.resolve()),
                f'TARGETDIR={stage_dir.resolve()}',
                '/qn',
            ],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        )
        for leftover_msi in stage_dir.glob('*.msi'):
            leftover_msi.unlink(missing_ok=True)
    except subprocess.SubprocessError as error:
        raise MuseScoreInstallError(
            _format_subprocess_error('Windows MSI portable extraction', error)
        ) from error


def install_portable_musescore(
    *,
    tool_cache: Path | str | None = None,
    url: str | None = None,
    expected_sha256: str | None = None,
    timeout: float = 300.0,
    progress: Callable[[int, int | None], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> str:
    """Download, verify SHA-256, and unpack portable MuseScore Studio 4 without admin rights."""
    spec = select_musescore_asset()
    ms_root = resolve_tool_cache(tool_cache) / 'musescore'
    install_dir = ms_root / MUSESCORE_VERSION
    if existing := _find_musescore_in_dir(install_dir):
        return existing

    ms_root.mkdir(parents=True, exist_ok=True)
    if progress is None and on_stage is None:
        print(
            f'[scorecraft] MuseScore not found locally; downloading portable MuseScore Studio '
            f'{MUSESCORE_VERSION} into {install_dir}...',
            file=sys.stderr,
        )
    resolved_url = url or os.environ.get('AUTODRUM_MUSESCORE_URL') or spec.url
    digest = expected_sha256 or spec.sha256
    work_dir = Path(tempfile.mkdtemp(dir=ms_root, prefix='.install-'))
    try:
        if on_stage is not None:
            on_stage('downloading')
        archive_path = _download_verified(
            resolved_url,
            work_dir / spec.filename,
            digest,
            timeout=timeout,
            progress=progress,
        )
        if on_stage is not None:
            on_stage('extracting')
        stage_dir = work_dir / 'staged'
        stage_dir.mkdir(parents=True, exist_ok=True)
        if spec.kind == 'dmg':
            _extract_dmg(archive_path, stage_dir, work_dir, timeout=timeout)
        elif spec.kind == 'appimage':
            _extract_appimage(archive_path, stage_dir, timeout=timeout)
        else:
            _extract_msi(archive_path, stage_dir, timeout=timeout)

        if _find_musescore_in_dir(stage_dir) is None:
            raise MuseScoreInstallError(
                f'Extracted portable MuseScore archive ({spec.filename}) contains no executable'
            )

        try:
            os.replace(stage_dir, install_dir)
        except OSError as error:
            if install_dir.exists():
                if existing := _find_musescore_in_dir(install_dir):
                    return existing
                shutil.rmtree(install_dir)
                try:
                    os.replace(stage_dir, install_dir)
                except OSError as retry_error:
                    raise MuseScoreInstallError(
                        f'Failed to finalize portable MuseScore in {install_dir}: {retry_error}'
                    ) from retry_error
            else:
                raise MuseScoreInstallError(
                    f'Failed to finalize portable MuseScore in {install_dir}: {error}'
                ) from error

        installed = _find_musescore_in_dir(install_dir)
        if installed is None:
            raise MuseScoreInstallError(
                f'Portable MuseScore installed into {install_dir}, but executable was not found'
            )
        return installed
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
