"""Event-level Transformer decoder with gated 2D spectral-temporal band cross-attention."""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import DrumUNetConfig
from .encoder import NullSinkAttention, linear_sample


def sample_2d_band_patches(
    p2_cal: torch.Tensor,
    query_coarse_pos: torch.Tensor,
    coarse_lengths: torch.Tensor,
    band_offsets: torch.Tensor,
) -> torch.Tensor:
    """Sample `[B, N_ev, K_off, F, C_tf]` continuous 2D patches around each onset."""
    b_src, c_tf, n_bands, total_t = p2_cal.shape
    bsz, max_ev = query_coarse_pos.shape
    offsets = band_offsets.to(device=query_coarse_pos.device, dtype=query_coarse_pos.dtype)
    k_off = int(offsets.numel())
    if max_ev == 0:
        return torch.zeros(
            (bsz, 0, k_off, n_bands, c_tf), device=p2_cal.device, dtype=p2_cal.dtype
        )
    pos_off = query_coarse_pos.unsqueeze(-1) + offsets.view(1, 1, k_off)
    p2_flat = p2_cal.reshape(b_src, c_tf * n_bands, total_t)
    if b_src == 1 and bsz >= 1:
        sampled = linear_sample(p2_flat, pos_off.reshape(1, -1), coarse_lengths[:1]).to(
            p2_cal.dtype
        )
    else:
        assert b_src == bsz, f'Expected p2_cal batch 1 or {bsz}, got {b_src}'
        sampled = linear_sample(p2_flat, pos_off.reshape(bsz, -1), coarse_lengths).to(p2_cal.dtype)
    return sampled.reshape(bsz, max_ev, k_off, c_tf, n_bands).permute(0, 1, 2, 4, 3).contiguous()


class BandResidualEventDecoderLayer(nn.Module):
    """Pre-norm decoder layer with bar memory and zero-init gated 2D band cross-attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.mem_attn = NullSinkAttention(d_model, n_heads, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm_band_q = nn.LayerNorm(d_model)
        self.norm_band_kv = nn.LayerNorm(d_model)
        self.band_attn = NullSinkAttention(d_model, n_heads, dropout=dropout)
        self.drop_band = nn.Dropout(dropout)
        self.band_gate = nn.Parameter(torch.full((1, 1, d_model), 0.15))

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def reset_special_parameters(self) -> None:
        nn.init.constant_(self.band_gate, 0.15)
        self.mem_attn.reset_special_parameters()
        self.band_attn.reset_special_parameters()

    def forward(
        self,
        x: torch.Tensor,
        kv_band: torch.Tensor,
        memory: torch.Tensor,
        tgt_pad_mask: torch.Tensor,
        mem_pad_mask: torch.Tensor,
        ev_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_ev, d_model = x.shape

        q1 = self.norm1(x)
        u1, _ = self.self_attn(q1, q1, q1, key_padding_mask=tgt_pad_mask, need_weights=False)
        x = (x + self.drop1(u1)) * ev_f

        q2 = self.norm2(x)
        u2 = self.mem_attn(q2, memory, memory, key_padding_mask=mem_pad_mask)
        x = (x + self.drop2(u2)) * ev_f

        q_b = self.norm_band_q(x).reshape(bsz * max_ev, 1, d_model)
        kv_b = self.norm_band_kv(kv_band)
        u_b = self.band_attn(q_b, kv_b, kv_b)
        gate_b = torch.tanh(self.band_gate).to(x.dtype)
        x = (x + gate_b * self.drop_band(u_b).reshape(bsz, max_ev, d_model)) * ev_f

        return (x + self.ffn(self.norm3(x))) * ev_f


class BandResidualEventDecoder(nn.Module):
    """Multi-layer event decoder reading bar sequence memory and calibrated 2D band patches."""

    def __init__(self, cfg: DrumUNetConfig, *, dropout: float) -> None:
        super().__init__()
        self.d_model = int(cfg.d_model)
        n_bands = int(cfg.n_mels) // int(cfg.freq_downsample)
        offsets = [float(x) for x in cfg.band_offsets]
        k_tot = len(offsets)

        self.register_buffer('band_offsets', torch.tensor(offsets, dtype=torch.float32))
        self.band_kv_proj = nn.Linear(int(cfg.tf_channels), self.d_model, bias=False)
        self.band_pos = nn.Parameter(torch.empty(1, 1, 1, n_bands, self.d_model))
        self.offset_pos = nn.Parameter(torch.empty(1, 1, k_tot, 1, self.d_model))
        self.layers = nn.ModuleList(
            [
                BandResidualEventDecoderLayer(
                    self.d_model, int(cfg.n_heads), int(cfg.ffn_dim), dropout=dropout
                )
                for _ in range(cfg.decoder_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(self.d_model)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.normal_(self.band_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.offset_pos, mean=0.0, std=0.02)
        for layer in self.layers:
            assert isinstance(layer, BandResidualEventDecoderLayer)
            layer.reset_special_parameters()

    def forward(
        self,
        query: torch.Tensor,
        band_patches: torch.Tensor,
        memory: torch.Tensor,
        safe_ev_valid: torch.Tensor,
        mem_key_pad: torch.Tensor,
    ) -> torch.Tensor:
        bsz, max_ev, k_tot, n_bands, _c_tf = band_patches.shape
        kv_band = (
            self.band_kv_proj(band_patches.to(query.dtype))
            + self.band_pos.to(query.dtype)
            + self.offset_pos.to(query.dtype)
        ).reshape(bsz * max_ev, k_tot * n_bands, self.d_model)
        tgt_pad_mask = ~safe_ev_valid
        ev_f = safe_ev_valid.unsqueeze(-1).to(query.dtype)

        x = query * ev_f
        for layer in self.layers:
            x = layer(x, kv_band, memory, tgt_pad_mask, mem_key_pad, ev_f)
        return self.norm_out(x) * ev_f
