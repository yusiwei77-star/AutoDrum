"""Song-level kit spectral calibration and cross-bar event context modules."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import PreNormSelfAttnBlock


class BandKitCalibrator(nn.Module):
    """Pools per-band song prototypes into FiLM parameters moderating TF feature maps."""

    def __init__(
        self,
        c_tf: int,
        n_bands: int,
        d_model: int,
        n_heads: int,
        *,
        dropout: float,
        n_pool_heads: int = 4,
        gate_init: float = 0.15,
    ) -> None:
        super().__init__()
        self.c_tf = int(c_tf)
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        self.n_pool_heads = int(n_pool_heads)
        self.gate_init = float(gate_init)

        self.norm_kv = nn.LayerNorm(self.c_tf)
        self.attn_score = nn.Linear(self.c_tf, self.n_pool_heads)
        self.pool_proj = nn.Linear(self.c_tf * self.n_pool_heads, self.c_tf)
        self.band_pos = nn.Parameter(torch.empty(1, self.n_bands, self.c_tf))
        self.band_encoder = PreNormSelfAttnBlock(
            self.c_tf, int(n_heads), self.c_tf * 2, dropout=dropout
        )
        self.norm_band = nn.LayerNorm(self.c_tf)
        self.film_head = nn.Linear(self.c_tf, self.c_tf * 2)

        self.cal_band_proj = nn.Sequential(nn.Linear(self.c_tf, 32), nn.GELU())
        self.cal_out_proj = nn.Sequential(
            nn.Linear(self.n_bands * 32, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.cal_gate = nn.Parameter(torch.full((1, self.d_model, 1), self.gate_init))
        self.cal_2d_gate = nn.Parameter(torch.full((1, self.c_tf, 1, 1), self.gate_init))
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.normal_(self.band_pos, mean=0.0, std=0.02)
        nn.init.zeros_(self.film_head.weight)
        nn.init.zeros_(self.film_head.bias)
        nn.init.constant_(self.cal_gate, self.gate_init)
        nn.init.constant_(self.cal_2d_gate, self.gate_init)
        self.band_encoder.reset_special_parameters()

    def pool_band_film(
        self, kv_tf: torch.Tensor, kv_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `[N, L_kv, F, C_tf]` -> `(gamma [N, F, C_tf], beta [N, F, C_tf], has_kv [N])`."""
        has_kv = kv_valid.any(dim=1)
        safe_valid = kv_valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_kv)
        kv_masked = kv_tf * kv_valid[:, :, None, None].to(kv_tf.dtype)
        kv_n = self.norm_kv(kv_masked)
        scores = self.attn_score(kv_n).float().masked_fill(~safe_valid[:, :, None, None], -1e9)
        weights = torch.softmax(scores, dim=1).to(kv_n.dtype)
        pooled = torch.einsum('nlfh,nlfc->nfhc', weights, kv_n).reshape(
            kv_tf.shape[0], self.n_bands, self.c_tf * self.n_pool_heads
        )
        band_proto = self.pool_proj(pooled)
        band_ctx = self.norm_band(
            self.band_encoder(band_proto + self.band_pos.to(band_proto.dtype))
        )
        gamma, beta = self.film_head(band_ctx).chunk(2, dim=-1)
        m = has_kv[:, None, None].to(gamma.dtype)
        return gamma * m, beta * m, has_kv

    def apply_to_tf_and_2d(
        self,
        p2_tf: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply `[B, F, C_tf]` FiLM -> `(delta_h2 [B, D, T_2], p2_cal [B, C_tf, F, T_2])`."""
        bsz, _c_tf, n_bands, total_t = p2_tf.shape
        if total_t == 0:
            zero_delta = torch.zeros(
                (bsz, self.d_model, 0), device=p2_tf.device, dtype=p2_tf.dtype
            )
            return zero_delta, p2_tf

        g_mod = torch.tanh(gamma).transpose(1, 2).unsqueeze(-1).to(p2_tf.dtype)
        b_mod = beta.transpose(1, 2).unsqueeze(-1).to(p2_tf.dtype)
        gate_b = torch.tanh(self.cal_gate).to(p2_tf.dtype)
        g2d = torch.tanh(self.cal_2d_gate).to(p2_tf.dtype)
        if active_mask is not None:
            gate_b = gate_b * active_mask[:, None, None].to(p2_tf.dtype)
            g2d = g2d * active_mask[:, None, None, None].to(p2_tf.dtype)

        chunk_t = 4096
        if total_t <= chunk_t:
            mod = p2_tf * g_mod + b_mod
            cal_tf = p2_tf + mod
            flat = self.cal_band_proj(cal_tf.permute(0, 3, 2, 1)).reshape(
                bsz, total_t, n_bands * 32
            )
            delta_h2 = self.cal_out_proj(flat).transpose(1, 2) * gate_b
            return delta_h2, p2_tf + g2d * mod

        h2_segs: list[torch.Tensor] = []
        p2_segs: list[torch.Tensor] = []
        for s in range(0, total_t, chunk_t):
            e = min(total_t, s + chunk_t)
            sub = p2_tf[:, :, :, s:e]
            mod = sub * g_mod + b_mod
            flat = (
                self.cal_band_proj((sub + mod).permute(0, 3, 2, 1))
                .reshape(bsz, e - s, n_bands * 32)
            )
            h2_segs.append(self.cal_out_proj(flat).transpose(1, 2) * gate_b)
            p2_segs.append(sub + g2d * mod)
        return torch.cat(h2_segs, dim=2), torch.cat(p2_segs, dim=3)


class SongEventContextLayer(nn.Module):
    """Pre-norm self-attention with relative bar bias & null sink + LayerScale gated FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        dropout: float,
        ref_keys: float = 20.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.ref_keys = float(ref_keys)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(dropout)
        self.rel_bar_bias = nn.Parameter(torch.zeros(self.n_heads, 7))
        self.null_key = nn.Parameter(torch.empty(1, self.n_heads, 1, self.head_dim))
        self.attn_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, self.d_model),
            nn.Dropout(dropout),
        )
        self.ffn_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))

    def reset_special_parameters(self) -> None:
        nn.init.zeros_(self.rel_bar_bias)
        nn.init.normal_(self.null_key, mean=0.0, std=0.02)
        nn.init.constant_(self.attn_gate, 0.15)
        nn.init.constant_(self.ffn_gate, 0.15)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        bucket_idx: torch.Tensor,
        ev_f: torch.Tensor,
    ) -> torch.Tensor:
        """Refine `[U, M, D]` event hidden vectors with directional bar bias & null sink."""
        bsz, seq_len, d_model = x.shape
        qkv = (
            self.qkv(self.norm1(x))
            .view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = float(self.head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale
        rel_bias = self.rel_bar_bias[:, bucket_idx].permute(1, 0, 2, 3).float()
        scores = scores + rel_bias + attn_bias.float()

        nk = self.null_key.to(dtype=q.dtype).expand(bsz, -1, -1, -1)
        null_scores = torch.matmul(q, nk.transpose(-2, -1)).float() * scale
        scores = torch.cat((scores, null_scores), dim=-1)
        probs = self.attn_drop(torch.softmax(scores, dim=-1)).to(x.dtype)
        attn_out = torch.matmul(probs[..., :-1], v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        attn_res = self.drop1(self.out_proj(attn_out))
        x = (x + torch.tanh(self.attn_gate).to(x.dtype) * attn_res) * ev_f
        ffn_res = self.ffn(self.norm2(x))
        return (x + torch.tanh(self.ffn_gate).to(x.dtype) * ffn_res) * ev_f


class SongEventContext(nn.Module):
    """Cross-bar and intra-song context over event embeddings with length-invariant distant keys."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        n_layers: int,
        *,
        dropout: float,
        ref_keys: float = 20.0,
    ) -> None:
        super().__init__()
        self.ref_keys = float(ref_keys)
        self.layers = nn.ModuleList(
            [
                SongEventContextLayer(
                    d_model, n_heads, ffn_dim, dropout=dropout, ref_keys=ref_keys
                )
                for _ in range(int(n_layers))
            ]
        )
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, SongEventContextLayer)
            layer.reset_special_parameters()

    @staticmethod
    def _build_bar_bias_and_buckets(
        bar_idx: torch.Tensor,
        valid: torch.Tensor,
        *,
        ref_keys: float,
        cross_bar_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(attn_bias [U, 1, M, M], bucket_idx [U, M, M])` over 7 relative bar buckets."""
        d_bar = bar_idx.unsqueeze(1) - bar_idx.unsqueeze(2)
        buckets = torch.full_like(d_bar, 3)
        buckets = torch.where(d_bar <= -4, 0, buckets)
        buckets = torch.where((d_bar >= -3) & (d_bar <= -2), 1, buckets)
        buckets = torch.where(d_bar == -1, 2, buckets)
        buckets = torch.where(d_bar == 1, 4, buckets)
        buckets = torch.where((d_bar >= 2) & (d_bar <= 3), 5, buckets)
        buckets = torch.where(d_bar >= 4, 6, buckets)

        bsz, seq_len = valid.shape
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~valid.any(dim=1))
        key_allowed = safe_valid.unsqueeze(1).expand(bsz, seq_len, seq_len)
        if cross_bar_keep is not None:
            same_bar = d_bar == 0
            key_allowed = key_allowed & (same_bar | cross_bar_keep.view(bsz, 1, 1))
            diag = torch.eye(seq_len, device=valid.device, dtype=torch.bool).unsqueeze(0)
            key_allowed = key_allowed | (diag & (~key_allowed.any(dim=-1, keepdim=True)))

        distant = (d_bar.abs() >= 4) & key_allowed
        n_glob = distant.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
        log_norm = -torch.log(n_glob.clamp_min(float(ref_keys)) / float(ref_keys))
        zero_t = torch.zeros((), device=valid.device, dtype=torch.float32)
        attn_bias = torch.where(distant, log_norm.expand_as(distant), zero_t)
        attn_bias = attn_bias.masked_fill(~key_allowed, -1e9)
        return attn_bias.unsqueeze(1), buckets

    def forward_packed(
        self,
        x: torch.Tensor,
        bar_idx: torch.Tensor,
        valid: torch.Tensor,
        *,
        song_dropout: float = 0.0,
    ) -> torch.Tensor:
        if x.shape[1] == 0:
            return x
        cross_keep: torch.Tensor | None = None
        if self.training and float(song_dropout) > 0.0:
            cross_keep = torch.rand((x.shape[0],), device=x.device) >= float(song_dropout)
        attn_bias, buckets = self._build_bar_bias_and_buckets(
            bar_idx, valid, ref_keys=self.ref_keys, cross_bar_keep=cross_keep
        )
        ev_f = valid.unsqueeze(-1).to(x.dtype)
        h = x * ev_f
        for layer in self.layers:
            assert isinstance(layer, SongEventContextLayer)
            h = layer(h, attn_bias, buckets, ev_f)
        return h * ev_f
