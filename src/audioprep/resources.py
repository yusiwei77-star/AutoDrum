"""Cross-platform model cache, SHA-256 verification, and on-demand downloads."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

BS_ROFORMER_SW_REPO = 'lainlives/audio-separator-models'
BS_ROFORMER_SW_CONFIG_NAME = 'BS-Roformer-SW.yaml'
BS_ROFORMER_SW_CONFIG_URL = (
    f'https://huggingface.co/{BS_ROFORMER_SW_REPO}/resolve/main/{BS_ROFORMER_SW_CONFIG_NAME}'
)
BS_ROFORMER_SW_CONFIG_SHA256 = (
    'b558996f1e25eb48798bd6502505a5de94c4f966d6edfb1a0420f06cc40b501a'
)
BS_ROFORMER_SW_CKPT_NAME = 'BS-Roformer-SW.ckpt'
BS_ROFORMER_SW_CKPT_URL = (
    f'https://huggingface.co/{BS_ROFORMER_SW_REPO}/resolve/main/{BS_ROFORMER_SW_CKPT_NAME}'
)
BS_ROFORMER_SW_CKPT_SHA256 = (
    '24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e'
)

BEAT_THIS_CHECKPOINT_NAME = 'beat_this-final0.ckpt'
BEAT_THIS_CHECKPOINT_URL = (
    'https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt'
)
BEAT_THIS_CHECKPOINT_SHA256 = (
    '8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331'
)


class ModelResourceError(RuntimeError):
    """Raised when a pinned model file is missing, fails SHA-256, or cannot be downloaded."""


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


DEFAULT_MODEL_CACHE = default_model_cache()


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
        raise ModelResourceError(f'{label} is not available locally at {path}')
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ModelResourceError(
            f'{label} failed SHA-256 check at {path}: '
            f'expected {expected_sha256}, got {actual_sha256}'
        )
    return path


def _resolve_hf_url(url: str) -> str:
    """Honor `HF_ENDPOINT` mirror override when downloading from Hugging Face."""
    endpoint = os.environ.get('HF_ENDPOINT', '').strip().rstrip('/')
    if endpoint and url.startswith('https://huggingface.co/'):
        return endpoint + url[len('https://huggingface.co') :]
    return url


def _download_file_verified(
    url: str,
    destination: Path,
    expected_sha256: str,
    label: str,
    *,
    timeout: float = 120.0,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    fd, raw_tmp = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f'.{destination.name}.',
        suffix='.part',
    )
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, 'wb') as out_fp:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                headers = getattr(resp, 'headers', None)
                raw_len = headers.get('Content-Length') if headers is not None else None
                total = int(raw_len) if raw_len and str(raw_len).isdigit() else None
                downloaded = 0
                if progress is not None:
                    progress(0, total)
                while chunk := resp.read(256 * 1024):
                    out_fp.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, total)
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ModelResourceError(
                f'{label} download failed SHA-256 check from {url}: '
                f'expected {expected_sha256}, got {actual_sha256}'
            )
        os.replace(tmp_path, destination)
        return destination.resolve()
    except ModelResourceError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as error:
        tmp_path.unlink(missing_ok=True)
        raise ModelResourceError(f'Failed to download {label} from {url}: {error}') from error


def require_beat_this_checkpoint(
    model_cache: Path | str | None = None,
    *,
    checkpoint_path: Path | str | None = None,
    allow_download: bool = True,
    verify_fn: Callable[[Path, str, str], Path] | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Locate, verify, or (when `allow_download=True`) fetch `beat_this-final0.ckpt`."""
    if checkpoint_path is not None:
        explicit = Path(checkpoint_path).expanduser().resolve()
        if not explicit.is_file():
            raise ModelResourceError(f'Beat This! checkpoint not found at {explicit}')
        return explicit

    cache = resolve_model_cache(model_cache)
    raw_candidates = [cache / 'hub' / 'checkpoints' / BEAT_THIS_CHECKPOINT_NAME]
    torch_home = os.environ.get('TORCH_HOME')
    if torch_home:
        raw_candidates.append(
            Path(torch_home).expanduser() / 'hub' / 'checkpoints' / BEAT_THIS_CHECKPOINT_NAME
        )
    raw_candidates.append(
        Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints' / BEAT_THIS_CHECKPOINT_NAME
    )

    candidates: list[Path] = []
    seen: set[Path] = set()
    for cand in raw_candidates:
        if cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    verifier = verify_fn or verify_file
    for candidate in candidates:
        if candidate.is_file():
            return verifier(candidate, BEAT_THIS_CHECKPOINT_SHA256, 'Beat This! final0')

    if not allow_download:
        raise ModelResourceError(
            f'Beat This! checkpoint {BEAT_THIS_CHECKPOINT_NAME} not found under {candidates}'
        )

    return _download_file_verified(
        BEAT_THIS_CHECKPOINT_URL,
        candidates[0],
        BEAT_THIS_CHECKPOINT_SHA256,
        'Beat This! final0',
        progress=progress,
    )


def require_bs_roformer_model(
    model_cache: Path | str | None = None,
    *,
    config_path: Path | str | None = None,
    ckpt_path: Path | str | None = None,
    allow_download: bool = True,
    verify_fn: Callable[[Path, str, str], Path] | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> tuple[Path, Path]:
    """Locate, verify, or fetch `BS-RoFormer-SW` YAML config and checkpoint weights."""
    cache_dir = resolve_model_cache(model_cache) / 'bs_roformer_sw'
    verifier = verify_fn or verify_file

    raw_cfg = config_path or os.environ.get('BS_ROFORMER_SW_CONFIG')
    if raw_cfg is not None:
        resolved_cfg = Path(raw_cfg).expanduser().resolve()
        if not resolved_cfg.is_file():
            raise ModelResourceError(f'BS-RoFormer-SW config not found at {resolved_cfg}')
    else:
        cand_cfg = cache_dir / BS_ROFORMER_SW_CONFIG_NAME
        if cand_cfg.is_file():
            resolved_cfg = verifier(cand_cfg, BS_ROFORMER_SW_CONFIG_SHA256, 'BS-RoFormer-SW config')
        elif allow_download:
            cfg_url = _resolve_hf_url(BS_ROFORMER_SW_CONFIG_URL)
            resolved_cfg = _download_file_verified(
                cfg_url,
                cand_cfg,
                BS_ROFORMER_SW_CONFIG_SHA256,
                'BS-RoFormer-SW config',
            )
        else:
            raise ModelResourceError(
                f'BS-RoFormer-SW config {BS_ROFORMER_SW_CONFIG_NAME} not found under {cache_dir}'
            )

    raw_ckpt = ckpt_path or os.environ.get('BS_ROFORMER_SW_CKPT')
    if raw_ckpt is not None:
        resolved_ckpt = Path(raw_ckpt).expanduser().resolve()
        if not resolved_ckpt.is_file():
            raise ModelResourceError(f'BS-RoFormer-SW weights not found at {resolved_ckpt}')
    else:
        cand_ckpt = cache_dir / BS_ROFORMER_SW_CKPT_NAME
        if cand_ckpt.is_file():
            resolved_ckpt = verifier(
                cand_ckpt, BS_ROFORMER_SW_CKPT_SHA256, 'BS-RoFormer-SW weights'
            )
        elif allow_download:
            ckpt_url = _resolve_hf_url(BS_ROFORMER_SW_CKPT_URL)
            resolved_ckpt = _download_file_verified(
                ckpt_url,
                cand_ckpt,
                BS_ROFORMER_SW_CKPT_SHA256,
                'BS-RoFormer-SW weights',
                timeout=300.0,
                progress=progress,
            )
        else:
            raise ModelResourceError(
                f'BS-RoFormer-SW weights {BS_ROFORMER_SW_CKPT_NAME} not found under {cache_dir}'
            )

    return resolved_cfg, resolved_ckpt


def ensure_audioprep_models(
    model_cache: Path | str | None = None,
    *,
    include_separator: bool = True,
    include_beat_this: bool = True,
    allow_download: bool = True,
    progress: Callable[[int, int | None], None] | None = None,
) -> dict[str, Path]:
    """Ensure pinned BS-RoFormer-SW and Beat This! checkpoints are cached and verified."""
    resolved: dict[str, Path] = {}
    if include_separator:
        cfg, wt = require_bs_roformer_model(
            model_cache, allow_download=allow_download, progress=progress
        )
        resolved['separator_config'] = cfg
        resolved['separator_weights'] = wt
    if include_beat_this:
        resolved['beat_this'] = require_beat_this_checkpoint(
            model_cache, allow_download=allow_download, progress=progress
        )
    return resolved
