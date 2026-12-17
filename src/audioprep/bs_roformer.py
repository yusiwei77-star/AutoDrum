"""Resident pure-PyTorch `BS-RoFormer-SW` drums separator with overlap-add inference."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .resources import require_bs_roformer_model
from .runtime import resolve_device_runtime

_BS_ROFORMER_CLASS_CACHE: type[Any] | None = None
DEFAULT_SEPARATOR_OVERLAP: float = 0.15

DEFAULT_FREQS_PER_BANDS: tuple[int, ...] = (
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    12, 12, 12, 12, 12, 12, 12, 12,
    24, 24, 24, 24, 24, 24, 24, 24,
    48, 48, 48, 48, 48, 48, 48, 48,
    128, 129,
)


def _load_bs_roformer_yaml(path: Path) -> dict[str, Any]:
    """Load BS-RoFormer YAML safely while converting `!!python/tuple` tags to tuples."""
    import yaml

    class _TupleSafeLoader(yaml.SafeLoader):
        pass

    def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.Node) -> tuple[Any, ...]:
        return tuple(loader.construct_sequence(node))

    _TupleSafeLoader.add_constructor('tag:yaml.org,2002:python/tuple', _construct_python_tuple)
    data = yaml.load(Path(path).read_text(encoding='utf-8'), Loader=_TupleSafeLoader)
    if not isinstance(data, dict):
        raise ValueError(
            f'Expected mapping in BS-RoFormer config {path}, got {type(data).__name__}'
        )
    return data


def _extract_drums_state_dict(raw_ckpt: Any, drums_index: int) -> dict[str, Any]:
    """Unwrap checkpoint dict, strip training prefixes, and keep only the drums mask head."""
    obj = raw_ckpt
    if isinstance(obj, dict):
        for key in ('state', 'state_dict', 'model_state_dict', 'model'):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
        if isinstance(obj, dict) and 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            obj = obj['state_dict']
    if not isinstance(obj, dict):
        raise TypeError(f'Unsupported BS-RoFormer checkpoint structure: {type(obj).__name__}')

    head_prefix = f'mask_estimators.{int(drums_index)}.'
    cleaned: dict[str, Any] = {}
    for raw_key, tensor in obj.items():
        key = str(raw_key)
        for prefix in ('module.', '_orig_mod.'):
            while key.startswith(prefix):
                key = key[len(prefix) :]
        if key.startswith('mask_estimators.'):
            if key.startswith(head_prefix):
                cleaned['mask_estimator.' + key[len(head_prefix) :]] = tensor
            continue
        cleaned[key] = tensor
    return cleaned


def _rms_norm_fp32(x: Any, weight: Any, eps: float = 1e-12) -> Any:
    """Compute RMSNorm reduction in float32 so `eps=1e-12` cannot underflow in float16."""
    import torch

    x_f32 = x.float()
    normed = x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight


def _get_bs_roformer_drums_class() -> type[Any]:
    """Lazily define and cache the pure-PyTorch drums-only `BSRoformer` nn.Module."""
    global _BS_ROFORMER_CLASS_CACHE
    if _BS_ROFORMER_CLASS_CACHE is not None:
        return _BS_ROFORMER_CLASS_CACHE

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_F_RMS_NORM = hasattr(F, 'rms_norm')

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        _inference_backends = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
    except ImportError:  # pragma: no cover - PyTorch < 2.3 fallback
        sdpa_kernel = None
        _inference_backends = []

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = int(dim)
            self.scale = self.dim**0.5
            self.gamma = nn.Parameter(torch.ones(self.dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            weight = self.gamma if self.gamma.dtype == x.dtype else self.gamma.to(x.dtype)
            if _HAS_F_RMS_NORM:
                return F.rms_norm(x, (self.dim,), weight, eps=1e-12)
            return _rms_norm_fp32(x, weight, eps=1e-12)

    class _RotaryEmbedding(nn.Module):
        def __init__(self, dim: int, theta: float = 10000.0) -> None:
            super().__init__()
            freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
            self.freqs = nn.Parameter(freqs, requires_grad=False)
            self._cos_sin_cache: dict[
                tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]
            ] = {}

        def clear_cache(self) -> None:
            self._cos_sin_cache.clear()

        def _cos_sin(
            self, seq_len: int, device: torch.device, dtype: torch.dtype
        ) -> tuple[torch.Tensor, torch.Tensor]:
            key = (int(seq_len), str(device), dtype)
            cached = self._cos_sin_cache.get(key)
            if cached is not None:
                return cached
            with torch.autocast(device_type=device.type, enabled=False):
                pos = torch.arange(seq_len, device=device, dtype=torch.float32)
                angles = torch.outer(pos, self.freqs.to(device=device, dtype=torch.float32))
                angles = angles.repeat_interleave(2, dim=-1)
                pair = (angles.cos().to(dtype), angles.sin().to(dtype))
            self._cos_sin_cache[key] = pair
            return pair

        def rotate(self, x: torch.Tensor) -> torch.Tensor:
            cos, sin = self._cos_sin(int(x.shape[-2]), x.device, x.dtype)
            rot_pair = x.reshape(*x.shape[:-1], -1, 2)
            x1, x2 = rot_pair.unbind(dim=-1)
            rot_half = torch.stack((-x2, x1), dim=-1).flatten(-2)
            return (x * cos) + (rot_half * sin)

    class _FeedForward(nn.Module):
        def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
            super().__init__()
            dim_inner = int(dim * mult)
            self.net = nn.Sequential(
                _RMSNorm(dim),
                nn.Linear(dim, dim_inner),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_inner, dim),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class _Attention(nn.Module):
        def __init__(
            self,
            dim: int,
            *,
            heads: int = 8,
            dim_head: int = 64,
            dropout: float = 0.0,
            rotary_embed: _RotaryEmbedding | None = None,
        ) -> None:
            super().__init__()
            self.heads = int(heads)
            self.dim_head = int(dim_head)
            dim_inner = self.heads * self.dim_head
            self.rotary_embed = rotary_embed
            self.norm = _RMSNorm(dim)
            self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
            self.to_gates = nn.Linear(dim, self.heads)
            self.to_out = nn.Sequential(
                nn.Linear(dim_inner, dim, bias=False),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            b, n, _ = h.shape
            qkv = (
                self.to_qkv(h)
                .reshape(b, n, 3, self.heads, self.dim_head)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            if self.rotary_embed is not None:
                q = self.rotary_embed.rotate(q)
                k = self.rotary_embed.rotate(k)

            if q.is_cuda and not self.training and sdpa_kernel is not None:
                try:
                    with sdpa_kernel(_inference_backends, set_priority=True):
                        out = F.scaled_dot_product_attention(q, k, v)
                except TypeError:  # pragma: no cover - PyTorch 2.3/2.4 without set_priority
                    with sdpa_kernel(_inference_backends):
                        out = F.scaled_dot_product_attention(q, k, v)
            else:
                out = F.scaled_dot_product_attention(q, k, v)

            gates = self.to_gates(h).transpose(1, 2).unsqueeze(-1).sigmoid()
            out = (out * gates).permute(0, 2, 1, 3).reshape(b, n, self.heads * self.dim_head)
            return self.to_out(out)

    class _Transformer(nn.Module):
        def __init__(
            self,
            *,
            dim: int,
            depth: int,
            dim_head: int = 64,
            heads: int = 8,
            attn_dropout: float = 0.0,
            ff_dropout: float = 0.0,
            ff_mult: int = 4,
            norm_output: bool = False,
            rotary_embed: _RotaryEmbedding | None = None,
        ) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            _Attention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                dropout=attn_dropout,
                                rotary_embed=rotary_embed,
                            ),
                            _FeedForward(dim, mult=ff_mult, dropout=ff_dropout),
                        ]
                    )
                    for _ in range(int(depth))
                ]
            )
            self.norm = _RMSNorm(dim) if norm_output else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for attn, ff in self.layers:
                x = attn(x) + x
                x = ff(x) + x
            return self.norm(x)

    class _BandSplit(nn.Module):
        def __init__(self, dim: int, dim_inputs: tuple[int, ...]) -> None:
            super().__init__()
            self.dim_inputs = tuple(int(d) for d in dim_inputs)
            self.to_features = nn.ModuleList(
                [
                    nn.Sequential(_RMSNorm(dim_in), nn.Linear(dim_in, dim))
                    for dim_in in self.dim_inputs
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            chunks = x.split(self.dim_inputs, dim=-1)
            return torch.stack(
                [net(chunk) for chunk, net in zip(chunks, self.to_features, strict=True)],
                dim=-2,
            )

    def _build_mlp(dim_in: int, dim_out: int, dim_hidden: int, depth: int) -> nn.Sequential:
        dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
        net: list[nn.Module] = []
        for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            net.append(nn.Linear(d_in, d_out))
            if idx < len(dims) - 2:
                net.append(nn.Tanh())
        return nn.Sequential(*net)

    class _MaskEstimator(nn.Module):
        def __init__(
            self,
            dim: int,
            dim_inputs: tuple[int, ...],
            depth: int,
            mlp_expansion_factor: int = 4,
        ) -> None:
            super().__init__()
            self.dim_inputs = tuple(int(d) for d in dim_inputs)
            dim_hidden = int(dim) * int(mlp_expansion_factor)
            self.to_freqs = nn.ModuleList(
                [
                    nn.Sequential(_build_mlp(dim, dim_in * 2, dim_hidden, depth), nn.GLU(dim=-1))
                    for dim_in in self.dim_inputs
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bands = x.unbind(dim=-2)
            return torch.cat(
                [mlp(feat) for feat, mlp in zip(bands, self.to_freqs, strict=True)],
                dim=-1,
            )

    class _BSRoformerDrums(nn.Module):
        """Drums-only `BSRoformer` matching MSST checkpoint parameter names & STFT semantics."""

        def __init__(
            self,
            dim: int,
            *,
            depth: int,
            stereo: bool = True,
            time_transformer_depth: int = 1,
            freq_transformer_depth: int = 1,
            linear_transformer_depth: int = 0,
            freqs_per_bands: tuple[int, ...] = DEFAULT_FREQS_PER_BANDS,
            dim_head: int = 64,
            heads: int = 8,
            attn_dropout: float = 0.0,
            ff_dropout: float = 0.0,
            stft_n_fft: int = 2048,
            stft_hop_length: int = 512,
            stft_win_length: int = 2048,
            stft_normalized: bool = False,
            zero_dc: bool = True,
            mask_estimator_depth: int = 2,
            mlp_expansion_factor: int = 4,
            skip_connection: bool = False,
            use_pope: bool = False,
            **_unused_cfg: Any,
        ) -> None:
            super().__init__()
            if int(linear_transformer_depth) > 0:
                raise ValueError('linear_transformer_depth > 0 is not supported')
            if skip_connection or use_pope:
                raise ValueError('skip_connection and use_pope variants are not supported')

            self.stereo = bool(stereo)
            self.audio_channels = 2 if self.stereo else 1
            self.zero_dc = bool(zero_dc)
            self.stft_n_fft = int(stft_n_fft)
            self.stft_hop_length = int(stft_hop_length)
            self.stft_win_length = int(stft_win_length)
            self.stft_normalized = bool(stft_normalized)
            self._stft_windows: dict[str, torch.Tensor] = {}
            self._compute_dtype = torch.float32

            time_rotary = _RotaryEmbedding(dim_head)
            freq_rotary = _RotaryEmbedding(dim_head)
            tf_kwargs = dict(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                attn_dropout=attn_dropout,
                ff_dropout=ff_dropout,
                norm_output=False,
            )
            self.layers = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            _Transformer(
                                depth=time_transformer_depth,
                                rotary_embed=time_rotary,
                                **tf_kwargs,
                            ),
                            _Transformer(
                                depth=freq_transformer_depth,
                                rotary_embed=freq_rotary,
                                **tf_kwargs,
                            ),
                        ]
                    )
                    for _ in range(int(depth))
                ]
            )
            self.final_norm = _RMSNorm(dim)

            expected_freqs = self.stft_n_fft // 2 + 1
            bands_tuple = tuple(int(f) for f in freqs_per_bands)
            if len(bands_tuple) <= 1 or sum(bands_tuple) != expected_freqs:
                raise ValueError(
                    f'freqs_per_bands must sum to {expected_freqs}, got {sum(bands_tuple)}'
                )
            freqs_with_complex = tuple(2 * f * self.audio_channels for f in bands_tuple)
            self.band_split = _BandSplit(dim=dim, dim_inputs=freqs_with_complex)
            self.mask_estimator = _MaskEstimator(
                dim=dim,
                dim_inputs=freqs_with_complex,
                depth=mask_estimator_depth,
                mlp_expansion_factor=mlp_expansion_factor,
            )

        def enable_native_fp16(self, enabled: bool = True) -> None:
            """Cast transformer/projection weights to float16 while keeping RoPE freqs float32."""
            target_dtype = torch.float16 if enabled else torch.float32
            self.band_split.to(target_dtype)
            self.layers.to(target_dtype)
            self.final_norm.to(target_dtype)
            self.mask_estimator.to(target_dtype)
            for mod in self.modules():
                if isinstance(mod, _RotaryEmbedding):
                    mod.freqs.data = mod.freqs.data.float()
                    mod.clear_cache()
            self._compute_dtype = target_dtype

        def _window(self, device: torch.device) -> torch.Tensor:
            key = str(device)
            win = self._stft_windows.get(key)
            if win is None:
                win = torch.hann_window(self.stft_win_length, device=device, dtype=torch.float32)
                self._stft_windows[key] = win
            return win

        def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
            device = raw_audio.device
            if raw_audio.ndim == 2:
                raw_audio = raw_audio.unsqueeze(1)
            batch, channels, length = raw_audio.shape
            if channels != self.audio_channels:
                raise ValueError(
                    f'Expected {self.audio_channels} channels, got {channels}'
                )

            stft_win = self._window(device)
            raw_flat = raw_audio.reshape(batch * channels, length)
            with torch.autocast(device_type=device.type, enabled=False):
                raw_f32 = raw_flat.float()
                try:
                    stft_c = torch.stft(
                        raw_f32,
                        n_fft=self.stft_n_fft,
                        hop_length=self.stft_hop_length,
                        win_length=self.stft_win_length,
                        normalized=self.stft_normalized,
                        window=stft_win,
                        return_complex=True,
                    )
                except Exception:
                    stft_c = torch.stft(
                        raw_f32.cpu(),
                        n_fft=self.stft_n_fft,
                        hop_length=self.stft_hop_length,
                        win_length=self.stft_win_length,
                        normalized=self.stft_normalized,
                        window=stft_win.cpu(),
                        return_complex=True,
                    ).to(device)
                stft_real = torch.view_as_real(stft_c).reshape(
                    batch, channels, stft_c.shape[-2], stft_c.shape[-1], 2
                )

            n_freqs, n_frames = stft_real.shape[2], stft_real.shape[3]
            stft_fs = stft_real.permute(0, 2, 1, 3, 4).reshape(
                batch, n_freqs * channels, n_frames, 2
            )
            bs_in = stft_fs.permute(0, 2, 1, 3).reshape(batch, n_frames, n_freqs * channels * 2)
            if bs_in.dtype != self._compute_dtype:
                bs_in = bs_in.to(self._compute_dtype)
            x = self.band_split(bs_in)
            n_bands = x.shape[2]

            for time_tf, freq_tf in self.layers:
                x = time_tf(x.permute(0, 2, 1, 3).reshape(batch * n_bands, n_frames, -1)).reshape(
                    batch, n_bands, n_frames, -1
                )
                x = freq_tf(x.permute(0, 2, 1, 3).reshape(batch * n_frames, n_bands, -1)).reshape(
                    batch, n_frames, n_bands, -1
                )

            x = self.final_norm(x)
            mask = (
                self.mask_estimator(x)
                .reshape(batch, n_frames, n_freqs * channels, 2)
                .permute(0, 2, 1, 3)
            )

            with torch.autocast(device_type=device.type, enabled=False):
                masked = torch.view_as_complex(stft_fs.float()) * torch.view_as_complex(
                    mask.float()
                )
                masked = (
                    masked.reshape(batch, n_freqs, channels, n_frames)
                    .permute(0, 2, 1, 3)
                    .reshape(batch * channels, n_freqs, n_frames)
                )
                if self.zero_dc:
                    masked[:, 0] = 0.0
                try:
                    recon = torch.istft(
                        masked,
                        n_fft=self.stft_n_fft,
                        hop_length=self.stft_hop_length,
                        win_length=self.stft_win_length,
                        normalized=self.stft_normalized,
                        window=stft_win,
                        return_complex=False,
                        length=length,
                    )
                except Exception:
                    recon = torch.istft(
                        masked.cpu(),
                        n_fft=self.stft_n_fft,
                        hop_length=self.stft_hop_length,
                        win_length=self.stft_win_length,
                        normalized=self.stft_normalized,
                        window=stft_win.cpu(),
                        return_complex=False,
                        length=length,
                    ).to(device)
            return recon.reshape(batch, channels, length)

    _BS_ROFORMER_CLASS_CACHE = _BSRoformerDrums
    return _BSRoformerDrums


def _build_bs_roformer_drums(**model_cfg: Any) -> Any:
    cls = _get_bs_roformer_drums_class()
    return cls(**model_cfg)


def _overlap_window(window_size: int, fade_size: int) -> Any:
    import torch

    window = torch.ones(window_size, dtype=torch.float32)
    if fade_size > 0 and fade_size * 2 <= window_size:
        window[:fade_size] = torch.linspace(0.0, 1.0, fade_size, dtype=torch.float32)
        window[-fade_size:] = torch.linspace(1.0, 0.0, fade_size, dtype=torch.float32)
    return window


class ResidentBSRoFormerEngine:
    """Keep verified `BS-RoFormer-SW` (drums head only) resident for overlap-add inference."""

    def __init__(
        self,
        device: Any = None,
        *,
        model_cache: Path | str | None = None,
        config_path: Path | str | None = None,
        ckpt_path: Path | str | None = None,
        overlap: float = DEFAULT_SEPARATOR_OVERLAP,
        batch_size: int | None = None,
        precision: str = 'auto',
        allow_download: bool = True,
    ) -> None:
        import torch

        if not (0.0 <= float(overlap) < 1.0):
            raise ValueError(f'overlap must be in [0.0, 1.0), got {overlap!r}')

        self.runtime = resolve_device_runtime(device, precision=precision)
        self.precision = self.runtime.precision
        self.device = self.runtime.device
        self.overlap = float(overlap)
        self._native_fp16 = bool(self.runtime.use_cuda_fp16 or self.runtime.use_mps_fp16)

        if batch_size is not None:
            self.batch_size = max(1, int(batch_size))
        else:
            self.batch_size = self.runtime.separator_batch_size

        cfg_p, ckpt_p = require_bs_roformer_model(
            model_cache,
            config_path=config_path,
            ckpt_path=ckpt_path,
            allow_download=allow_download,
        )
        cfg = _load_bs_roformer_yaml(cfg_p)
        self.config_path = cfg_p
        self.ckpt_path = ckpt_p

        audio_cfg = cfg.get('audio') or {}
        inf_cfg = cfg.get('inference') or {}
        train_cfg = cfg.get('training') or {}
        instruments = list(train_cfg.get('instruments') or ('bass', 'drums', 'other', 'vocals'))
        self.drums_index = instruments.index('drums')
        self.sample_rate = int(audio_cfg.get('sample_rate', 44100))
        self.chunk_size = int(inf_cfg.get('chunk_size', audio_cfg.get('chunk_size', 588800)))
        self.sources = ['drums']

        model_cls = _get_bs_roformer_drums_class()
        model = model_cls(**dict(cfg['model']))
        raw_ckpt = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        sd = _extract_drums_state_dict(raw_ckpt, self.drums_index)
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f'BS-RoFormer-SW state dict mismatch: missing={missing}, unexpected={unexpected}'
            )
        del raw_ckpt, sd
        model = model.float().to(self.device).eval()
        if self._native_fp16:
            model.enable_native_fp16(True)
        self.model = model

    def warmup(self) -> None:
        """Warm up MPS/CUDA kernels with a short pass in the active precision mode."""
        import torch

        if self.device.type == 'mps':
            os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        self.model.eval()
        probe_len = min(self.chunk_size, max(self.sample_rate, self.model.stft_win_length * 4))
        with torch.inference_mode():
            y = self.model(
                torch.zeros(
                    (1, self.model.audio_channels, probe_len),
                    device=self.device,
                    dtype=torch.float32,
                )
            )
        self.runtime.sync()
        if not bool(torch.isfinite(y).all()):
            raise RuntimeError('BS-RoFormer-SW warmup produced non-finite output')

    def separate_drums(
        self,
        mix_stereo: np.ndarray,
        *,
        overlap: float | None = None,
    ) -> np.ndarray:
        """Separate stereo/mono `[2, N]` audio into isolated `[2, N]` `float32` drums."""
        import torch
        import torch.nn.functional as F

        eff_overlap = self.overlap if overlap is None else float(overlap)
        if not (0.0 <= eff_overlap < 1.0):
            raise ValueError(f'overlap must be in [0.0, 1.0), got {eff_overlap!r}')

        arr = np.asarray(mix_stereo, dtype=np.float32)
        if arr.ndim == 1:
            stereo_np = np.ascontiguousarray(np.stack([arr, arr], axis=0))
        elif arr.ndim == 2 and arr.shape[0] == 2:
            stereo_np = np.ascontiguousarray(arr)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            stereo_np = np.ascontiguousarray(arr.T)
        else:
            raise ValueError(f'Expected stereo [2, N] or mono [N] mix array, got shape {arr.shape}')

        if stereo_np.shape[1] == 0:
            return np.zeros((2, 0), dtype=np.float32)

        if self.device.type == 'mps':
            os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

        chunk_size = self.chunk_size
        step = max(1, int(round(chunk_size * (1.0 - eff_overlap))))
        fade_size = chunk_size // 10
        border = chunk_size - step
        base_window = _overlap_window(chunk_size, fade_size)

        mix = torch.from_numpy(stereo_np)
        length_init = int(mix.shape[-1])
        padded_border = length_init > 2 * border and border > 0
        if padded_border:
            mix = F.pad(mix, (border, border), mode='reflect')

        total_len = int(mix.shape[-1])
        result = torch.zeros((2, total_len), dtype=torch.float32)
        counter = torch.zeros(total_len, dtype=torch.float32)
        batch_data: list[torch.Tensor] = []
        batch_locs: list[tuple[int, int]] = []

        self.model.eval()
        with torch.inference_mode():
            pos = 0
            while pos < total_len:
                part = mix[:, pos : pos + chunk_size]
                seg_len = int(part.shape[-1])
                if seg_len < chunk_size:
                    pad_mode = 'reflect' if seg_len > chunk_size // 2 else 'constant'
                    part = F.pad(part, (0, chunk_size - seg_len), mode=pad_mode, value=0.0)
                batch_data.append(part)
                batch_locs.append((pos, seg_len))
                pos += step

                if len(batch_data) >= self.batch_size or pos >= total_len:
                    batch_t = torch.stack(batch_data, dim=0).to(self.device)
                    pred_dev = self.model(batch_t)
                    if self._native_fp16 and not bool(torch.isfinite(pred_dev).all()):
                        self.model.enable_native_fp16(False)
                        self._native_fp16 = False
                        self.runtime.empty_cache()
                        pred_dev = self.model(batch_t)
                    pred = pred_dev.to('cpu', torch.float32)
                    for j, (start, valid_len) in enumerate(batch_locs):
                        first = start == 0
                        last = start + step >= total_len
                        win = (
                            base_window.clone()
                            if fade_size > 0 and (first or last)
                            else base_window
                        )
                        if fade_size > 0 and first:
                            win[:fade_size] = 1.0
                        if fade_size > 0 and last:
                            win[-fade_size:] = 1.0
                        result[:, start : start + valid_len] += (
                            pred[j, :, :valid_len] * win[:valid_len]
                        )
                        counter[start : start + valid_len] += win[:valid_len]
                    batch_data.clear()
                    batch_locs.clear()

        self.runtime.sync()
        est = result / counter.clamp_min(1e-8)
        if padded_border:
            est = est[:, border:-border]
        drums = est.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).numpy().astype(np.float32)
        self.runtime.empty_cache()
        return np.ascontiguousarray(drums, dtype=np.float32)
