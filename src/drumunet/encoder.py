"""2D/1D acoustic encoder blocks, self-attention primitives, and metric bar encodings."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import DrumUNetConfig


class ChannelNorm2d(nn.Module):
    """Channel-last LayerNorm over 2D spectrogram feature maps `[B, C, F, T]`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.norm(value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ChannelNorm1d(nn.Module):
    """Channel-last LayerNorm over 1D temporal sequences `[B, C, T]`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.norm(value.transpose(1, 2)).transpose(1, 2)


class ResidualConv2d(nn.Module):
    """Length-masked 2D residual spectrogram block with optional strided downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int]) -> None:
        super().__init__()
        self.stride = stride
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = ChannelNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = ChannelNorm2d(out_ch)
        self.skip_conv = (
            None
            if in_ch == out_ch and stride == (1, 1)
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )
        self.skip_norm = ChannelNorm2d(out_ch) if self.skip_conv is not None else None
        self.activation = nn.GELU()

    def forward(
        self, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        main = self.activation(self.norm1(self.conv1(value)))
        out_mask: torch.Tensor | None = None
        if mask is not None:
            out_mask = mask[..., :: self.stride[1]]
            main = main * out_mask
        main = self.norm2(self.conv2(main))
        if out_mask is not None:
            main = main * out_mask
        if self.skip_conv is None:
            skip = value
        else:
            assert self.skip_norm is not None
            skip = self.skip_norm(self.skip_conv(value))
            if out_mask is not None:
                skip = skip * out_mask
        out = self.activation(main + skip)
        if out_mask is not None:
            out = out * out_mask
        return out, out_mask


class DilatedTemporalResidual(nn.Module):
    """Length-masked 1D dilated temporal residual block `[B, C, T]`."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.norm1 = ChannelNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.norm2 = ChannelNorm1d(channels)
        self.activation = nn.GELU()

    def forward(self, value: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        main = self.activation(self.norm1(self.conv1(value)))
        if mask is not None:
            main = main * mask
        main = self.norm2(self.conv2(main))
        if mask is not None:
            main = main * mask
        out = self.activation(value + main)
        return out * mask if mask is not None else out


class BandPreservingProjection(nn.Module):
    """Frequency-band-preserving 2D-to-1D projection preserving tonal vs. percussive cues."""

    def __init__(self, in_ch: int, band_proj_ch: int, n_bands: int, d_model: int) -> None:
        super().__init__()
        self.band_conv = nn.Conv2d(in_ch, band_proj_ch, 1, bias=False)
        self.band_norm = ChannelNorm2d(band_proj_ch)
        self.temporal_conv = nn.Conv1d(band_proj_ch * n_bands, d_model, 1, bias=False)
        self.temporal_norm = ChannelNorm1d(d_model)
        self.activation = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
        mask2d: torch.Tensor | None = None,
        mask1d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        band = self.activation(self.band_norm(self.band_conv(x)))
        if mask2d is not None:
            band = band * mask2d
        if not band.is_contiguous():
            band = band.contiguous()
        seq = self.activation(
            self.temporal_norm(self.temporal_conv(band.reshape(x.shape[0], -1, x.shape[-1])))
        )
        return seq * mask1d if mask1d is not None else seq


class GatedSkipFusion(nn.Module):
    """Phase-aligned transposed convolution with zero-initialized tanh-gated residual fusion."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.up_conv = nn.ConvTranspose1d(
            d_model, d_model, kernel_size=4, stride=2, padding=1, bias=False
        )
        self.up_norm = ChannelNorm1d(d_model)
        self.gate = nn.Parameter(torch.zeros(1, d_model, 1))
        self.activation = nn.GELU()

    def forward(
        self, coarse: torch.Tensor, fine_skip: torch.Tensor, fine_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        up_raw = self.up_conv(coarse)[:, :, : fine_skip.shape[-1]]
        up = self.activation(self.up_norm(up_raw))
        gate = torch.tanh(self.gate).to(up.dtype)
        if fine_mask is None:
            return fine_skip + gate * up
        up = up * fine_mask
        return (fine_skip + gate * up) * fine_mask


class MaskedFreqMixStyle(nn.Module):
    """Zero-parameter masked frequency-wise MixStyle across songs during training only."""

    def __init__(self, prob: float = 0.0, alpha: float = 0.3, eps: float = 1e-6) -> None:
        super().__init__()
        self.prob = float(prob)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.register_buffer(
            '_alpha_t', torch.tensor(float(self.alpha), dtype=torch.float32), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        song_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.training or self.prob <= 0.0 or x.shape[0] <= 1:
            return x

        with torch.no_grad():
            bsz, channels, freqs, frames = x.shape
            x32 = x.detach().float()
            alpha_t = (
                self._alpha_t if self._alpha_t.device == x.device else self._alpha_t.to(x.device)
            )

            if song_ids is not None:
                _, inv = torch.unique(
                    song_ids.to(device=x.device, dtype=torch.long), return_inverse=True
                )
                n_songs = int(inv.max().item()) + 1
                if n_songs <= 1:
                    return x
                sum_x = torch.zeros(
                    (n_songs, channels, freqs, 1), device=x.device, dtype=torch.float32
                )
                if mask is not None:
                    m = mask.float()
                    sum_m = torch.zeros(
                        (n_songs, m.shape[1], m.shape[2], 1), device=x.device, dtype=torch.float32
                    )
                    sum_x.index_add_(0, inv, (x32 * m).sum(dim=3, keepdim=True))
                    sum_m.index_add_(0, inv, m.sum(dim=3, keepdim=True))
                    denom_s = sum_m.clamp_min(1.0)
                    mu_s = sum_x / denom_s
                    diff_sq = (x32 - mu_s[inv]).pow(2) * m
                else:
                    sum_x.index_add_(0, inv, x32.sum(dim=3, keepdim=True))
                    cnt_s = torch.zeros((n_songs, 1, 1, 1), device=x.device, dtype=torch.float32)
                    cnt_s.index_add_(
                        0,
                        inv,
                        torch.full(
                            (bsz, 1, 1, 1), float(frames), device=x.device, dtype=torch.float32
                        ),
                    )
                    denom_s = cnt_s.clamp_min(1.0)
                    mu_s = sum_x / denom_s
                    diff_sq = (x32 - mu_s[inv]).pow(2)
                sum_sq = torch.zeros_like(sum_x)
                sum_sq.index_add_(0, inv, diff_sq.sum(dim=3, keepdim=True))
                sig_s = (sum_sq / denom_s + self.eps).sqrt()

                offset = torch.randint(1, n_songs, (n_songs,), device=x.device)
                perm = (torch.arange(n_songs, device=x.device) + offset) % n_songs
                lam = torch.distributions.Beta(alpha_t, alpha_t, validate_args=False).sample(
                    (n_songs, 1, 1, 1)
                )
                mu_mix_s = lam * mu_s + (1.0 - lam) * mu_s[perm]
                sig_mix_s = lam * sig_s + (1.0 - lam) * sig_s[perm]
                apply_s = (torch.rand((n_songs, 1, 1, 1), device=x.device) < self.prob).float()
                ratio_s = sig_mix_s / sig_s
                scale = (apply_s * ratio_s + (1.0 - apply_s))[inv]
                shift = (apply_s * (mu_mix_s - mu_s * ratio_s))[inv]
            else:
                if mask is not None:
                    m = mask.float()
                    denom = m.sum(dim=3, keepdim=True).clamp_min(1.0)
                    mu = (x32 * m).sum(dim=3, keepdim=True) / denom
                    var = ((x32 - mu).pow(2) * m).sum(dim=3, keepdim=True) / denom
                else:
                    mu = x32.mean(dim=3, keepdim=True)
                    var = (x32 - mu).pow(2).mean(dim=3, keepdim=True)
                sig = (var + self.eps).sqrt()

                offset = torch.randint(1, bsz, (bsz,), device=x.device)
                perm = (torch.arange(bsz, device=x.device) + offset) % bsz
                lam = torch.distributions.Beta(alpha_t, alpha_t, validate_args=False).sample(
                    (bsz, 1, 1, 1)
                )
                mu_mix = lam * mu + (1.0 - lam) * mu[perm]
                sig_mix = lam * sig + (1.0 - lam) * sig[perm]
                apply_m = (torch.rand((bsz, 1, 1, 1), device=x.device) < self.prob).float()
                ratio = sig_mix / sig
                scale = apply_m * ratio + (1.0 - apply_m)
                shift = apply_m * (mu_mix - mu * ratio)

        out = x * scale.to(x.dtype) + shift.to(x.dtype)
        return out * mask.to(out.dtype) if mask is not None else out


class NullSinkAttention(nn.Module):
    """Multi-head attention with a learnable zero-value null key sink."""

    def __init__(self, d_model: int, n_heads: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f'd_model ({d_model}) must be divisible by n_heads ({n_heads})')
        self.head_dim = self.d_model // self.n_heads
        self.dropout_p = float(dropout)

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(self.dropout_p)
        self.null_key = nn.Parameter(torch.empty(1, self.n_heads, 1, self.head_dim))
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.normal_(self.null_key, mean=0.0, std=0.02)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, lq, _ = query.shape
        lk = int(key.shape[1])
        q = self.q_proj(query).view(bsz, lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)

        nk = self.null_key.to(dtype=k.dtype).expand(bsz, -1, -1, -1)
        nv = torch.zeros((bsz, self.n_heads, 1, self.head_dim), device=v.device, dtype=v.dtype)
        k = torch.cat((k, nk), dim=2)
        v = torch.cat((v, nv), dim=2)

        mask_b: torch.Tensor | None = None
        if key_padding_mask is not None:
            null_pad = torch.zeros((bsz, 1), device=key_padding_mask.device, dtype=torch.bool)
            kpm = torch.cat((key_padding_mask, null_pad), dim=1)
            mask_b = torch.zeros(
                (bsz, 1, 1, k.shape[2]), device=q.device, dtype=q.dtype
            ).masked_fill(kpm[:, None, None, :], float('-inf'))

        if attn_bias is not None:
            ab = attn_bias.to(dtype=q.dtype)
            ab_null = torch.zeros(
                (ab.shape[0], ab.shape[1], ab.shape[2], 1), device=ab.device, dtype=ab.dtype
            )
            ab = torch.cat((ab, ab_null), dim=-1)
            mask_b = ab if mask_b is None else (mask_b + ab)

        dp = self.dropout_p if self.training else 0.0
        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask_b, dropout_p=dp, is_causal=False
        )
        return self.out_proj(ctx.transpose(1, 2).contiguous().view(bsz, lq, self.d_model))


class DropPath(nn.Module):
    """Stochastic depth per residual path (per-bar or token-level)."""

    def __init__(self, drop_prob: float = 0.0, *, token_level: bool = False) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.token_level = bool(token_level)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        n_lead = 2 if (self.token_level and x.ndim >= 2) else 1
        shape = tuple(x.shape[:n_lead]) + (1,) * (x.ndim - n_lead)
        rand = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * rand


class PreNormSelfAttnBlock(nn.Module):
    """Pre-norm self-attention Transformer block with zero-value null key sink."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = NullSinkAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def reset_special_parameters(self) -> None:
        self.self_attn.reset_special_parameters()

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm1(src)
        sa_out = self.self_attn(q, q, q, key_padding_mask=src_key_padding_mask)
        x = src + self.dropout1(sa_out)
        ff = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
        return x + self.dropout2(ff)


class TFDualAxisBlock(nn.Module):
    """Per-band dilated gated conv + cross-freq attention + FFN over `[B, C, F, T]`."""

    def __init__(
        self,
        channels: int,
        n_heads: int,
        dilation: int,
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm_t = nn.LayerNorm(channels)
        self.pw1 = nn.Linear(channels, channels * 2)
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * int(dilation),
            dilation=int(dilation),
            groups=channels,
            bias=False,
        )
        self.norm_dw = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.pw2 = nn.Sequential(nn.Linear(channels, channels), nn.Dropout(dropout))

        self.norm_f = nn.LayerNorm(channels)
        self.freq_attn = NullSinkAttention(channels, n_heads, dropout=dropout)
        self.drop_f = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )

    def reset_special_parameters(self) -> None:
        self.freq_attn.reset_special_parameters()

    def forward(self, x: torch.Tensor, mask2d: torch.Tensor | None = None) -> torch.Tensor:
        bsz, ch, freqs, frames = x.shape
        mask_f = mask2d.to(x.dtype) if mask2d is not None else None

        x_bf = x.permute(0, 2, 3, 1).contiguous().reshape(bsz * freqs, frames, ch)
        u = self.norm_t(x_bf)
        if mask2d is not None:
            m_bf = (
                mask2d[:, 0, 0, :]
                .unsqueeze(1)
                .expand(bsz, freqs, frames)
                .reshape(bsz * freqs, frames, 1)
                .to(x.dtype)
            )
            m_bfc = m_bf.transpose(1, 2)
            u = u * m_bf
        else:
            m_bfc = None
        u_val, u_gate = self.pw1(u).chunk(2, dim=-1)
        u = (u_val * torch.sigmoid(u_gate)).transpose(1, 2)
        if m_bfc is not None:
            u = u * m_bfc
        u = self.dw_conv(u)
        if m_bfc is not None:
            u = u * m_bfc
        u = self.pw2(self.act(self.norm_dw(u.transpose(1, 2))))
        x = x + u.reshape(bsz, freqs, frames, ch).permute(0, 3, 1, 2)
        if mask_f is not None:
            x = x * mask_f

        x_bt = x.permute(0, 3, 2, 1).contiguous().reshape(bsz * frames, freqs, ch)
        vn = self.norm_f(x_bt)
        v = self.freq_attn(vn, vn, vn)
        x = x + self.drop_f(v).reshape(bsz, frames, freqs, ch).permute(0, 3, 2, 1)
        if mask_f is not None:
            x = x * mask_f

        x_last = x.permute(0, 3, 2, 1)
        x = x + self.ffn(self.norm_ffn(x_last)).permute(0, 3, 2, 1)
        return x * mask_f if mask_f is not None else x


class FineBandOnsetHighway(nn.Module):
    """5.8 ms frequency-grouped temporal conv highway for Low/Mid/High onset heads."""

    def __init__(self, in_ch: int, n_bands: int, onset_band_dim: int) -> None:
        super().__init__()
        f = int(n_bands)
        self.band_slices: tuple[tuple[int, int], ...] = (
            (0, min(f, max(2, round(0.30 * f)))),
            (min(f - 1, max(1, round(0.05 * f))), min(f, max(3, round(0.65 * f)))),
            (max(0, min(f - 2, round(0.40 * f))), f),
        )
        self.onset_band_dim = int(onset_band_dim)
        self.band_reduce = nn.Sequential(
            nn.Conv2d(in_ch, 16, 1, bias=False),
            ChannelNorm2d(16),
            nn.GELU(),
        )
        self.branch_convs = nn.ModuleList(
            [
                nn.Conv1d(16 * (e - s), self.onset_band_dim, kernel_size=3, padding=1, bias=False)
                for s, e in self.band_slices
            ]
        )
        self.branch_norms = nn.ModuleList(
            [ChannelNorm1d(self.onset_band_dim) for _ in self.band_slices]
        )
        self.branch_act = nn.GELU()

    def forward(
        self,
        p1: torch.Tensor,
        mask2d: torch.Tensor | None = None,
        tmask1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r = self.band_reduce(p1)
        if mask2d is not None:
            r = r * mask2d
        bsz, ch, _nb, frames = r.shape
        outs: list[torch.Tensor] = []
        for idx, (s, e) in enumerate(self.band_slices):
            sub = r[:, :, s:e, :].contiguous().reshape(bsz, ch * (e - s), frames)
            y = self.branch_act(self.branch_norms[idx](self.branch_convs[idx](sub)))
            if tmask1 is not None:
                y = y * tmask1
            outs.append(y)
        return torch.cat(outs, dim=1)


class TemporalAcousticUNet(nn.Module):
    """Symmetric 2-scale Temporal Acoustic U-Net (`5.805 ms <-> 11.610 ms`)."""

    def __init__(self, cfg: DrumUNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._channels_last = False
        self._grad_ckpt_tf = False
        self.activation = nn.GELU()

        self.stem_conv = nn.Conv2d(cfg.in_channels, 48, 5, padding=2, bias=False)
        self.stem_norm = ChannelNorm2d(48)
        self.mixstyle = MaskedFreqMixStyle(cfg.mixstyle_prob, cfg.mixstyle_alpha)
        self.stage1 = ResidualConv2d(48, 48, (2, 1))
        self.stage2 = ResidualConv2d(48, 96, (2, 1))
        self.stage3 = ResidualConv2d(
            96, 128, (2, 1) if int(cfg.freq_downsample) == 8 else (1, 1)
        )

        down_mels = cfg.n_mels // int(cfg.freq_downsample)
        self.fine_proj = BandPreservingProjection(
            128, cfg.band_proj_channels, down_mels, cfg.d_model
        )
        self.fine_band_highway = FineBandOnsetHighway(128, down_mels, int(cfg.onset_band_dim))

        tf_ch = int(cfg.tf_channels)
        self.stage4 = ResidualConv2d(128, tf_ch, (1, 2))
        self.freq_pos = nn.Parameter(torch.empty(1, tf_ch, down_mels, 1))
        self.tf_blocks = nn.ModuleList(
            [
                TFDualAxisBlock(tf_ch, int(cfg.tf_heads), d, dropout=cfg.dropout)
                for d in cfg.tf_dilations
            ]
        )
        self.coarse_proj = BandPreservingProjection(
            tf_ch, cfg.band_proj_channels, down_mels, cfg.d_model
        )
        self.coarse_blocks = nn.ModuleList(
            [DilatedTemporalResidual(cfg.d_model, d) for d in cfg.temporal_dilations[:2]]
        )
        self.skip_fusion = GatedSkipFusion(cfg.d_model)
        self.fine_blocks = nn.ModuleList(
            [DilatedTemporalResidual(cfg.d_model, d) for d in cfg.temporal_dilations]
        )

    def reset_gates(self) -> None:
        nn.init.zeros_(self.skip_fusion.gate)
        nn.init.normal_(self.freq_pos, mean=0.0, std=0.02)
        for blk in self.tf_blocks:
            assert isinstance(blk, TFDualAxisBlock)
            blk.reset_special_parameters()

    def enable_channels_last(self, enabled: bool = True) -> None:
        """Convert 2D frontend weights to `channels_last` for zero-copy ChannelNorm2d views."""
        fmt = torch.channels_last if enabled else torch.contiguous_format
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                mod.to(memory_format=fmt)
        self._channels_last = bool(enabled)

    def enable_grad_ckpt_tf(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing on `TFDualAxisBlock` layers during training."""
        self._grad_ckpt_tf = bool(enabled)

    def forward_trunk_unpadded(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask-free unpadded trunk pass stopping before `skip_fusion` -> `(e1, h2, p2_tf, b1)`."""
        x_in = value.to(memory_format=torch.channels_last) if self._channels_last else value
        x = self.activation(self.stem_norm(self.stem_conv(x_in)))
        x, _ = self.stage1(x, None)
        x, _ = self.stage2(x, None)
        p1, _ = self.stage3(x, None)
        e1 = self.fine_proj(p1, None, None)
        b1 = self.fine_band_highway(p1, None, None)

        p2, _ = self.stage4(p1, None)
        p2 = p2 + self.freq_pos.to(p2.dtype)
        for tf_block in self.tf_blocks:
            p2 = tf_block(p2, None)
        h2 = self.coarse_proj(p2, None, None)
        for block in self.coarse_blocks:
            h2 = block(h2, None)
        return e1, h2, p2, b1

    def forward_unpadded(
        self, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mask-free unpadded inference pass -> `(h1, h2, p2_tf, b1)`."""
        e1, h2, p2, b1 = self.forward_trunk_unpadded(value)
        h1 = self.finish_fine_unpadded(h2, e1)
        return h1, h2, p2, b1

    def finish_fine_unpadded(self, h2_in: torch.Tensor, e1: torch.Tensor) -> torch.Tensor:
        """Fuse (optionally song-calibrated) coarse `h2_in` into fine `e1` and run `fine_blocks`."""
        h1 = self.skip_fusion(h2_in, e1, None)
        for block in self.fine_blocks:
            h1 = block(h1, None)
        return h1

    def finish_fine_chunked(
        self,
        h2_in: torch.Tensor,
        e1: torch.Tensor,
        *,
        chunk: int = 4096,
        halo: int = 64,
    ) -> torch.Tensor:
        """Overlap-discard `skip_fusion` + `fine_blocks` matching `finish_fine_unpadded`."""
        if chunk % 2 or halo % 2:
            raise ValueError(f'chunk ({chunk}) and halo ({halo}) must be even')
        total = int(e1.shape[-1])
        if total <= chunk:
            return self.finish_fine_unpadded(h2_in, e1)
        segs: list[torch.Tensor] = []
        for core_start in range(0, total, chunk):
            core_end = min(total, core_start + chunk)
            start = max(0, core_start - halo)
            end = min(total, core_end + halo)
            start2 = start // 2
            end2 = (end + 1) // 2
            h1_seg = self.finish_fine_unpadded(h2_in[:, :, start2:end2], e1[:, :, start:end])
            lo1 = core_start - start
            n1 = core_end - core_start
            segs.append(h1_seg[:, :, lo1 : lo1 + n1])
        return torch.cat(segs, dim=2)

    def _run_trunk(
        self,
        value: torch.Tensor,
        frame_lengths: torch.Tensor,
        song_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        time = torch.arange(value.shape[-1], device=value.device).unsqueeze(0)
        mask1 = (time < frame_lengths.unsqueeze(1)).unsqueeze(1).unsqueeze(1)
        x_in = value.to(memory_format=torch.channels_last) if self._channels_last else value
        x = self.activation(self.stem_norm(self.stem_conv(x_in))) * mask1
        x = self.mixstyle(x, mask1, song_ids=song_ids)
        x, mask1 = self.stage1(x, mask1)
        x = self.mixstyle(x, mask1, song_ids=song_ids)
        x, mask1 = self.stage2(x, mask1)
        p1, mask1 = self.stage3(x, mask1)
        assert mask1 is not None

        tmask1 = mask1[:, 0, 0].unsqueeze(1)
        p2, mask2 = self.stage4(p1, mask1)
        assert mask2 is not None
        tmask2 = mask2[:, 0, 0].unsqueeze(1)
        p2 = (p2 + self.freq_pos.to(p2.dtype)) * mask2
        use_gc = self._grad_ckpt_tf and self.training and torch.is_grad_enabled()
        for tf_block in self.tf_blocks:
            if use_gc:
                p2 = grad_checkpoint(tf_block, p2, mask2, use_reentrant=False)
            else:
                p2 = tf_block(p2, mask2)

        h2 = self.coarse_proj(p2, mask2, tmask2)
        for block in self.coarse_blocks:
            h2 = block(h2, tmask2)
        return p1, mask1, tmask1, p2, h2

    def _run_fine_branch(
        self,
        p1: torch.Tensor,
        mask1: torch.Tensor,
        tmask1: torch.Tensor,
        h2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.fine_proj(p1, mask1, tmask1)
        b1 = self.fine_band_highway(p1, mask1, tmask1)
        h1 = self.skip_fusion(h2, e1, tmask1)
        for block in self.fine_blocks:
            h1 = block(h1, tmask1)
        return h1, b1

    def forward(
        self,
        value: torch.Tensor,
        frame_lengths: torch.Tensor,
        song_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Length-masked encoding -> `(h1, frame_lengths, h2, coarse_lengths, p2_tf, b1)`."""
        p1, mask1, tmask1, p2, h2 = self._run_trunk(value, frame_lengths, song_ids=song_ids)
        h1, b1 = self._run_fine_branch(p1, mask1, tmask1, h2)
        coarse_lengths = torch.div(frame_lengths + 1, 2, rounding_mode='floor')
        return h1, frame_lengths, h2, coarse_lengths, p2, b1


class MetricBarPositionEncoding(nn.Module):
    """Multi-scale absolute-time + bar-phase Fourier positional encoding."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.register_buffer('sec_freqs', 2.0 ** torch.arange(-1, 7, dtype=torch.float32))
        self.register_buffer('bar_harmonics', torch.arange(1, 9, dtype=torch.float32))
        self.proj = nn.Linear(32, d_model, bias=False)

    def forward(self, relative_seconds: torch.Tensor, bar_duration: torch.Tensor) -> torch.Tensor:
        rel = relative_seconds.float().unsqueeze(-1)
        a = (2.0 * math.pi) * rel * self.sec_freqs.float()
        dur = bar_duration.float().clamp_min(1e-3)
        if dur.ndim == 1:
            dur = dur.unsqueeze(1)
        phase = rel / dur.unsqueeze(-1)
        b = (2.0 * math.pi) * phase * self.bar_harmonics.float()
        feats = torch.cat((a.sin(), a.cos(), b.sin(), b.cos()), dim=-1).to(self.proj.weight.dtype)
        return self.proj(feats)


def linear_sample(
    sequence: torch.Tensor, positions: torch.Tensor, valid_lengths: torch.Tensor
) -> torch.Tensor:
    """Continuously interpolate `[B, C, T]` at fractional `[B, N]` positions -> `[B, N, C]`."""
    maximum = (valid_lengths - 1).clamp_min(0).unsqueeze(1)
    clipped = torch.minimum(positions.clamp_min(0), maximum.to(positions.dtype))
    left = torch.floor(clipped).long()
    right = torch.minimum(left + 1, maximum)
    weight = (clipped - left.to(clipped.dtype)).unsqueeze(1)
    left_v = torch.gather(sequence, 2, left.unsqueeze(1).expand(-1, sequence.shape[1], -1))
    right_v = torch.gather(sequence, 2, right.unsqueeze(1).expand(-1, sequence.shape[1], -1))
    return (left_v + weight * (right_v - left_v)).transpose(1, 2)


def noisy_or_union_logit(group_logits: torch.Tensor) -> torch.Tensor:
    """Compute exact log-odds `log(expm1(sum_g softplus(z_g)))` for Noisy-OR over group logits."""
    s = F.softplus(group_logits.float()).sum(dim=-1, keepdim=True).clamp_min(1e-7)
    return torch.where(s > 20.0, s, torch.log(torch.expm1(s).clamp_min(1e-7)))


def init_module_weights(module: nn.Module) -> None:
    """Apply standard convolutional, linear, attention, and normalization initialization."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d)):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.MultiheadAttention):
        module._reset_parameters()
    elif isinstance(module, nn.LayerNorm):
        if module.elementwise_affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
