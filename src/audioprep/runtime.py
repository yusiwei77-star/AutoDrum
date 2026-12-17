"""Shared cross-platform PyTorch device, precision, and memory policy for `audioprep`."""
from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

VALID_PRECISIONS: tuple[str, ...] = ('auto', 'fp32', 'tf32', 'fp16')


def configure_device(device: Any = None, *, precision: str = 'auto') -> Any:
    """Resolve PyTorch compute device (`cuda > mps > cpu`) and configure CUDA math flags."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(f'Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}')
    import torch

    if isinstance(device, torch.device):
        resolved = device
    elif device is not None:
        resolved = torch.device(device)
    elif torch.cuda.is_available():
        resolved = torch.device('cuda')
    elif torch.backends.mps.is_available():
        resolved = torch.device('mps')
    else:
        resolved = torch.device('cpu')

    if resolved.type == 'cuda':
        allow_tf32 = precision != 'fp32'
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
    return resolved


def supports_cuda_fp16(device: Any, precision: str = 'auto') -> bool:
    """Return True when CUDA float16 autocast is enabled and supported (SM >= 7.0)."""
    import torch

    if getattr(device, 'type', None) != 'cuda':
        return False
    if precision == 'fp16':
        return True
    return precision == 'auto' and torch.cuda.get_device_capability(device)[0] >= 7


def supports_mps_fp16(device: Any, precision: str = 'auto') -> bool:
    """Return True when MPS float16 weights/autocast are enabled."""
    if getattr(device, 'type', None) != 'mps':
        return False
    return precision in ('auto', 'fp16')


def sync_device(device: Any) -> None:
    """Synchronize asynchronous GPU/MPS execution for accurate stage timings."""
    import torch

    dev_type = getattr(device, 'type', None)
    if dev_type == 'cuda':
        torch.cuda.synchronize(device)
    elif dev_type == 'mps':
        torch.mps.synchronize()


def empty_device_cache(device: Any) -> None:
    """Release transient GPU cache on MPS without stalling CUDA allocator streams."""
    import torch

    if getattr(device, 'type', None) == 'mps':
        torch.mps.empty_cache()


def seed_device_rng(device: Any, seed: int) -> None:
    """Seed CPU, CUDA, and MPS random generators deterministically."""
    import torch

    torch.manual_seed(seed)
    if getattr(device, 'type', None) == 'mps':
        torch.mps.manual_seed(seed)


@dataclass(frozen=True, slots=True)
class DeviceRuntime:
    """Resolved cross-platform execution policy for CUDA, MPS, and CPU."""

    device: Any
    precision: str = 'auto'
    use_cuda_fp16: bool = False
    share_mel_on_device: bool = False
    separator_batch_size: int = 1
    use_mps_fp16: bool = False
    beat_this_batch_size: int = 4
    overlap_beat_this_on_cpu: bool = False

    def sync(self) -> None:
        """Synchronize the underlying device."""
        sync_device(self.device)

    def empty_cache(self) -> None:
        """Release backend allocator cache where beneficial."""
        empty_device_cache(self.device)

    def seed_rng(self, seed: int) -> None:
        """Seed PyTorch generators for this device."""
        seed_device_rng(self.device, seed)

    def autocast(self) -> AbstractContextManager[Any]:
        """Return an autocast context manager appropriate for this device."""
        if self.use_cuda_fp16:
            import torch

            return torch.amp.autocast('cuda', dtype=torch.float16)
        return nullcontext()


def resolve_device_runtime(device: Any = None, *, precision: str = 'auto') -> DeviceRuntime:
    """Resolve `DeviceRuntime` (`cuda > mps > cpu`) and apply backend precision flags."""
    resolved = configure_device(device, precision=precision)
    if resolved.type == 'cuda':
        import torch

        use_fp16 = supports_cuda_fp16(resolved, precision)
        mem_bytes = 0
        try:
            mem_bytes = int(torch.cuda.get_device_properties(resolved).total_memory)
        except Exception:
            mem_bytes = 0
        gib = 1024**3
        if use_fp16:
            if mem_bytes >= 16 * gib:
                sep_batch = 4
            elif mem_bytes >= 7 * gib:
                sep_batch = 2
            else:
                sep_batch = 1
        else:
            sep_batch = 2 if mem_bytes >= 12 * gib else 1
        return DeviceRuntime(
            device=resolved,
            precision=precision,
            use_cuda_fp16=use_fp16,
            share_mel_on_device=True,
            separator_batch_size=sep_batch,
            use_mps_fp16=False,
            beat_this_batch_size=16,
            overlap_beat_this_on_cpu=False,
        )
    if resolved.type == 'mps':
        return DeviceRuntime(
            device=resolved,
            precision=precision,
            use_cuda_fp16=False,
            share_mel_on_device=False,
            separator_batch_size=1,
            use_mps_fp16=supports_mps_fp16(resolved, precision),
            beat_this_batch_size=6,
            overlap_beat_this_on_cpu=True,
        )
    return DeviceRuntime(
        device=resolved,
        precision=precision,
        use_cuda_fp16=False,
        share_mel_on_device=False,
        separator_batch_size=1,
        use_mps_fp16=False,
        beat_this_batch_size=4,
        overlap_beat_this_on_cpu=False,
    )
