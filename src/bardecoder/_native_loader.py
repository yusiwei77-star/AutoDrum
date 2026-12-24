"""Cross-platform C11 shared-library compiler, content-hashed cache, and loader."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

_THREADS_CACHE_LOCK = threading.Lock()
_DEFAULT_P_THREADS: dict[int, int] = {}


def _normalize_env_names(env: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(env, str):
        return (env,)
    return tuple(env)


def native_cache_dir(subdir: str) -> Path:
    """Return platform-appropriate cache directory for compiled native shared libraries."""
    override = os.environ.get('AUTODRUM_CACHE_DIR')
    if override:
        return Path(override) / subdir
    if sys.platform == 'win32':
        local_app_data = os.environ.get('LOCALAPPDATA')
        if local_app_data:
            return Path(local_app_data) / 'AutoDrum' / 'cache' / subdir
    return Path.home() / '.cache' / 'autodrum' / subdir


def shared_lib_ext() -> str:
    """Return the dynamic library extension for the current operating system."""
    if sys.platform == 'win32':
        return '.dll'
    if sys.platform == 'darwin':
        return '.dylib'
    return '.so'


def default_cpu_threads(max_threads: int = 4) -> int:
    """Return conservative CPU thread count capped at P-cores / `max_threads`."""
    cap = max(1, int(max_threads))
    with _THREADS_CACHE_LOCK:
        cached = _DEFAULT_P_THREADS.get(cap)
    if cached is not None:
        return cached

    cores = os.cpu_count() or 1
    if sys.platform == 'darwin':
        try:
            out = subprocess.check_output(
                ['sysctl', '-n', 'hw.perflevel0.physicalcpu'],
                text=True,
                encoding='utf-8',
                errors='replace',
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cores = int(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    val = max(1, min(cap, cores))
    with _THREADS_CACHE_LOCK:
        _DEFAULT_P_THREADS[cap] = val
    return val


def _run_compile_cmd(cmd: list[str], cwd: str | None = None) -> bool:
    try:
        proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True)
    except OSError:
        return False
    return proc.returncode == 0


def _atomic_install_lib(tmp_lib: Path, target: Path) -> bool:
    try:
        os.replace(tmp_lib, target)
        return True
    except PermissionError:
        tmp_lib.unlink(missing_ok=True)
        return target.is_file()
    except OSError:
        tmp_lib.unlink(missing_ok=True)
        return target.is_file()


def discover_vcvars_bat() -> Path | None:
    """Locate Visual Studio `vcvars64.bat` / `vcvarsarm64.bat` via `vswhere` or standard paths."""
    if sys.platform != 'win32':
        return None
    arch = (platform.machine() or 'amd64').lower()
    vcvars_name = 'vcvarsarm64.bat' if arch in ('arm64', 'aarch64') else 'vcvars64.bat'
    pf86 = os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')
    vswhere = Path(pf86) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
    if vswhere.is_file():
        try:
            install_dir = subprocess.check_output(
                [
                    str(vswhere),
                    '-latest',
                    '-products',
                    '*',
                    '-requires',
                    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                    '-property',
                    'installationPath',
                ],
                text=True,
                encoding='utf-8',
                errors='replace',
                stderr=subprocess.DEVNULL,
            ).strip()
            if install_dir:
                candidate = Path(install_dir) / 'VC' / 'Auxiliary' / 'Build' / vcvars_name
                if candidate.is_file():
                    return candidate
        except (OSError, subprocess.SubprocessError):
            pass

    pf = os.environ.get('ProgramFiles', r'C:\Program Files')
    for root in (pf, pf86):
        for year in ('2022', '2019'):
            for edition in ('BuildTools', 'Community', 'Professional', 'Enterprise'):
                candidate = (
                    Path(root)
                    / 'Microsoft Visual Studio'
                    / year
                    / edition
                    / 'VC'
                    / 'Auxiliary'
                    / 'Build'
                    / vcvars_name
                )
                if candidate.is_file():
                    return candidate
    return None


def _compile_windows_library(c_source: Path, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    arch = (platform.machine() or 'amd64').lower()
    tmp_path = target.with_name(f'.tmp_{os.getpid()}_{uuid.uuid4().hex}.dll')

    clang = shutil.which('clang')
    if clang is not None:
        for flags in (['-O3', '-march=native', '-shared'], ['-O3', '-shared']):
            if _run_compile_cmd([clang, *flags, str(c_source), '-o', str(tmp_path)]) and (
                tmp_path.is_file()
            ):
                return _atomic_install_lib(tmp_path, target)
        tmp_path.unlink(missing_ok=True)

    gcc = shutil.which('gcc') or shutil.which('cc')
    if gcc is not None:
        for flags in (
            ['-O3', '-march=native', '-shared', '-static-libgcc', '-lm'],
            ['-O3', '-shared', '-static-libgcc', '-lm'],
        ):
            if _run_compile_cmd([gcc, *flags, str(c_source), '-o', str(tmp_path)]) and (
                tmp_path.is_file()
            ):
                return _atomic_install_lib(tmp_path, target)
        tmp_path.unlink(missing_ok=True)

    clang_cl = shutil.which('clang-cl')
    if clang_cl is not None:
        with tempfile.TemporaryDirectory(prefix='bardecoder-cc-') as build_dir:
            tmp_dll = Path(build_dir) / 'native.dll'
            cmd = [clang_cl, '/nologo', '/O2', '/LD', '/MD', str(c_source), f'/Fe:{tmp_dll}']
            if _run_compile_cmd(cmd, cwd=build_dir) and tmp_dll.is_file():
                try:
                    shutil.copy2(tmp_dll, tmp_path)
                    return _atomic_install_lib(tmp_path, target)
                except OSError:
                    tmp_path.unlink(missing_ok=True)

    cl_flag_sets: list[list[str]] = []
    if arch in ('amd64', 'x86_64'):
        cl_flag_sets.append(['/nologo', '/O2', '/Oi', '/Ot', '/arch:AVX2', '/LD', '/MD'])
    cl_flag_sets.append(['/nologo', '/O2', '/Oi', '/Ot', '/LD', '/MD'])

    cl = shutil.which('cl')
    if cl is not None:
        with tempfile.TemporaryDirectory(prefix='bardecoder-msvc-') as build_dir:
            tmp_dll = Path(build_dir) / 'native.dll'
            for flags in cl_flag_sets:
                cmd = [cl, *flags, str(c_source), f'/Fe:{tmp_dll}']
                if _run_compile_cmd(cmd, cwd=build_dir) and tmp_dll.is_file():
                    try:
                        shutil.copy2(tmp_dll, tmp_path)
                        return _atomic_install_lib(tmp_path, target)
                    except OSError:
                        tmp_path.unlink(missing_ok=True)

    vcvars = discover_vcvars_bat()
    if vcvars is not None:
        comspec = os.environ.get('COMSPEC', 'cmd.exe')
        with tempfile.TemporaryDirectory(prefix='bardecoder-vcvars-') as build_dir:
            tmp_dll = Path(build_dir) / 'native.dll'
            for flags in cl_flag_sets:
                joined = ' '.join(flags)
                bat_cmd = (
                    f'call "{vcvars}" >nul 2>&1 && '
                    f'cl {joined} "{c_source}" "/Fe:{tmp_dll}"'
                )
                if _run_compile_cmd([comspec, '/d', '/s', '/c', bat_cmd], cwd=build_dir) and (
                    tmp_dll.is_file()
                ):
                    try:
                        shutil.copy2(tmp_dll, tmp_path)
                        return _atomic_install_lib(tmp_path, target)
                    except OSError:
                        tmp_path.unlink(missing_ok=True)
    return False


def _compile_unix_library(c_source: Path, target: Path) -> bool:
    compiler = shutil.which('clang') or shutil.which('cc') or shutil.which('gcc')
    if compiler is None:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f'.tmp_{os.getpid()}_{uuid.uuid4().hex}{target.suffix}')

    if sys.platform == 'darwin':
        flag_sets = [
            ['-O3', '-mcpu=native', '-shared', '-fPIC'],
            ['-O3', '-shared', '-fPIC'],
        ]
    else:
        flag_sets = [
            ['-O3', '-march=native', '-shared', '-fPIC', '-pthread', '-lm'],
            ['-O3', '-shared', '-fPIC', '-pthread', '-lm'],
        ]

    compiled = False
    for flags in flag_sets:
        cmd = [compiler, *flags, str(c_source), '-o', str(tmp_path)]
        if _run_compile_cmd(cmd) and tmp_path.is_file():
            compiled = True
            break
    if not compiled:
        tmp_path.unlink(missing_ok=True)
        return False

    if sys.platform == 'darwin':
        codesign = shutil.which('codesign')
        if codesign is not None:
            _run_compile_cmd([codesign, '-s', '-', '--force', str(tmp_path)])

    return _atomic_install_lib(tmp_path, target)


def compile_c_library(c_source: Path, target: Path) -> bool:
    """Compile a self-contained C11 source file into a shared library at `target`."""
    if not c_source.is_file():
        return False
    if sys.platform == 'win32':
        return _compile_windows_library(c_source, target)
    return _compile_unix_library(c_source, target)


class NativeLibrary:
    """Thread-safe on-demand native C11 shared-library manager with content-hashed cache."""

    def __init__(
        self,
        name: str,
        c_source: Path,
        *,
        bind_signatures: Callable[[ctypes.CDLL], ctypes.CDLL],
        cache_subdir: str | None = None,
        backend_env: str | Sequence[str] = 'AUTODRUM_NATIVE_BACKEND',
        threads_env: str | Sequence[str] = 'AUTODRUM_NATIVE_THREADS',
        max_default_threads: int = 4,
    ) -> None:
        self.name = name
        self.c_source = c_source
        self.bind_signatures = bind_signatures
        self.cache_subdir = cache_subdir or name
        self.backend_envs = _normalize_env_names(backend_env)
        self.threads_envs = _normalize_env_names(threads_env)
        self.max_default_threads = max(1, int(max_default_threads))
        self._lock = threading.Lock()
        self._cached_lib: ctypes.CDLL | None = None
        self._compile_attempted = False

    def backend_preference(self) -> str:
        """Resolve backend override (`auto`, `native`, `numba`, or `python`)."""
        for env_name in (*self.backend_envs, 'AUTODRUM_NATIVE_BACKEND'):
            raw = os.environ.get(env_name)
            if raw is not None and raw.strip():
                return raw.strip().lower()
        return 'auto'

    def threads(self) -> int:
        """Resolve worker thread count honoring env overrides and P-core caps."""
        for env_name in (*self.threads_envs, 'AUTODRUM_NATIVE_THREADS'):
            raw = os.environ.get(env_name)
            if raw is not None and raw.strip():
                try:
                    return max(1, min(16, int(raw)))
                except ValueError:
                    pass
        return default_cpu_threads(self.max_default_threads)

    def artifact_name(self) -> str:
        """Return platform- and content-hash-tagged filename for the shared library."""
        digest = hashlib.sha256(self.c_source.read_bytes()).hexdigest()[:12]
        arch = (platform.machine() or 'unknown').lower()
        return f'lib{self.name}_{sys.platform}_{arch}_{digest}{shared_lib_ext()}'

    def bundled_path(self) -> Path | None:
        """Return pre-built `_native/<artifact>` path if shipped alongside source."""
        candidate = self.c_source.parent / '_native' / self.artifact_name()
        return candidate if candidate.is_file() else None

    def cache_path(self) -> Path:
        """Return writable per-user cache destination for this library."""
        return native_cache_dir(self.cache_subdir) / self.artifact_name()

    def load(self) -> ctypes.CDLL | None:
        """Load bundled/cached shared library or compile on demand; return None if unavailable."""
        pref = self.backend_preference()
        if pref in ('python', 'numba'):
            return None
        if self._cached_lib is not None:
            return self._cached_lib

        with self._lock:
            if self._cached_lib is not None:
                return self._cached_lib
            if self._compile_attempted and pref != 'native':
                return None
            self._compile_attempted = True
            if not self.c_source.is_file():
                return None

            bundled = self.bundled_path()
            if bundled is not None:
                try:
                    self._cached_lib = self.bind_signatures(ctypes.CDLL(str(bundled)))
                    return self._cached_lib
                except OSError:
                    pass

            lib_path = self.cache_path()
            if not lib_path.is_file() and not compile_c_library(self.c_source, lib_path):
                return None
            try:
                self._cached_lib = self.bind_signatures(ctypes.CDLL(str(lib_path)))
                return self._cached_lib
            except OSError:
                lib_path.unlink(missing_ok=True)
                if compile_c_library(self.c_source, lib_path):
                    try:
                        self._cached_lib = self.bind_signatures(ctypes.CDLL(str(lib_path)))
                        return self._cached_lib
                    except OSError:
                        return None
                return None

    def warmup(self) -> bool:
        """Pre-load or compile the native library and return True if active."""
        return self.load() is not None

    def active_backend(self) -> Literal['native', 'python']:
        """Return `'native'` if loaded/active under current env, else `'python'`."""
        return 'native' if self.load() is not None else 'python'
