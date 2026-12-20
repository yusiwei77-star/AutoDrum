"""Song-level kit spectral calibration, metric bar-phase field, and cross-bar event context."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import DropPath, NullSinkAttention, PreNormSelfAttnBlock

_SSMAX_INIT_RAW = math.log(0.3 / 0.7)  # 0.5 * sigmoid(raw) == 0.15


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
        return_2d: bool = True,
        use_ssmax: bool = False,
        ssmax_ref_len: float = 2016.0,
    ) -> None:
        super().__init__()
        self.c_tf = int(c_tf)
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        self.return_2d = bool(return_2d)
        self.n_pool_heads = int(n_pool_heads)
        self.gate_init = float(gate_init)
        self.use_ssmax = bool(use_ssmax)
        self.ssmax_ref_len = float(ssmax_ref_len)

        self.norm_kv = nn.LayerNorm(self.c_tf)
        self.attn_score = nn.Linear(self.c_tf, self.n_pool_heads)
        if self.use_ssmax:
            self.ssmax_raw: nn.Parameter | None = nn.Parameter(
                torch.full((1, 1, 1, self.n_pool_heads), _SSMAX_INIT_RAW)
            )
        else:
            self.register_parameter('ssmax_raw', None)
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
        if self.return_2d:
            self.cal_2d_gate: nn.Parameter | None = nn.Parameter(
                torch.full((1, self.c_tf, 1, 1), self.gate_init)
            )
        else:
            self.register_parameter('cal_2d_gate', None)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.normal_(self.band_pos, mean=0.0, std=0.02)
        nn.init.zeros_(self.film_head.weight)
        nn.init.zeros_(self.film_head.bias)
        nn.init.constant_(self.cal_gate, self.gate_init)
        if self.cal_2d_gate is not None:
            nn.init.constant_(self.cal_2d_gate, self.gate_init)
        if self.ssmax_raw is not None:
            nn.init.constant_(self.ssmax_raw, _SSMAX_INIT_RAW)
        self.band_encoder.reset_special_parameters()

    def _band_film_from_pooled(
        self, pooled: torch.Tensor, has_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        band_proto = self.pool_proj(pooled)
        band_ctx = self.norm_band(
            self.band_encoder(band_proto + self.band_pos.to(band_proto.dtype))
        )
        gamma, beta = self.film_head(band_ctx).chunk(2, dim=-1)
        m = has_kv[:, None, None].to(gamma.dtype)
        return gamma * m, beta * m, has_kv

    def pool_band_film(
        self, kv_tf: torch.Tensor, kv_valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `[N, L_kv, F, C_tf]` -> `(gamma [N, F, C_tf], beta [N, F, C_tf], has_kv [N])`."""
        has_kv = kv_valid.any(dim=1)
        safe_valid = kv_valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_kv)
        kv_masked = kv_tf * kv_valid[:, :, None, None].to(kv_tf.dtype)
        kv_n = self.norm_kv(kv_masked)
        scores = self.attn_score(kv_n).float()
        if self.ssmax_raw is not None:
            s = 0.5 * torch.sigmoid(self.ssmax_raw.float())
            n_valid = kv_valid.sum(dim=1).float().clamp_min(2.0).view(-1, 1, 1, 1)
            ssmax_scale = (1.0 + s * torch.log(n_valid / float(self.ssmax_ref_len))).clamp_min(0.5)
            scores = scores * ssmax_scale
        scores = scores.masked_fill(~safe_valid[:, :, None, None], -1e9)
        weights = torch.softmax(scores, dim=1).to(kv_n.dtype)
        pooled = torch.einsum('nlfh,nlfc->nfhc', weights, kv_n).reshape(
            kv_tf.shape[0], self.n_bands, self.c_tf * self.n_pool_heads
        )
        return self._band_film_from_pooled(pooled, has_kv)

    def pool_band_film_from_tf(
        self, p2_tf: torch.Tensor, *, chunk_t: int = 4096
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Online-softmax pool `[B, C_tf, F, L]` -> `(gamma, beta, has_kv)` without full copy."""
        bsz, c_tf, n_bands, total_t = p2_tf.shape
        if total_t == 0:
            zero_film = torch.zeros(
                (bsz, n_bands, self.c_tf), device=p2_tf.device, dtype=p2_tf.dtype
            )
            no_kv = torch.zeros((bsz,), device=p2_tf.device, dtype=torch.bool)
            return zero_film, zero_film.clone(), no_kv

        ssmax_scale: torch.Tensor | None = None
        if self.ssmax_raw is not None:
            s = 0.5 * torch.sigmoid(self.ssmax_raw.float())
            n_valid = torch.tensor(float(total_t), device=p2_tf.device, dtype=torch.float32)
            n_valid = n_valid.clamp_min(2.0)
            ssmax_scale = (1.0 + s * torch.log(n_valid / float(self.ssmax_ref_len))).clamp_min(0.5)

        c_size = max(1, int(chunk_t))
        n_heads = self.n_pool_heads
        m: torch.Tensor | None = None
        d: torch.Tensor | None = None
        num: torch.Tensor | None = None
        kv_dtype = p2_tf.dtype
        for start in range(0, total_t, c_size):
            end = min(total_t, start + c_size)
            seg_len = end - start
            kv_n = self.norm_kv(p2_tf[:, :, :, start:end].permute(0, 3, 2, 1).contiguous())
            kv_dtype = kv_n.dtype
            sc = self.attn_score(kv_n).float()
            if ssmax_scale is not None:
                sc = sc * ssmax_scale
            m_c = sc.max(dim=1).values
            if m is None:
                m_new = m_c
                w_c = torch.exp(sc - m_new.unsqueeze(1))
                d_c = w_c.sum(dim=1)
                alpha: torch.Tensor | None = None
            else:
                m_new = torch.maximum(m, m_c)
                alpha = torch.exp(m - m_new)
                w_c = torch.exp(sc - m_new.unsqueeze(1))
                d_c = w_c.sum(dim=1)

            w_bmm = w_c.permute(0, 2, 3, 1).reshape(bsz * n_bands, n_heads, seg_len)
            kv_bmm = kv_n.float().permute(0, 2, 1, 3).reshape(bsz * n_bands, seg_len, c_tf)
            chunk_num = torch.bmm(w_bmm, kv_bmm).view(bsz, n_bands, n_heads, c_tf)

            if alpha is None:
                d = d_c
                num = chunk_num
            else:
                assert d is not None and num is not None
                d = d * alpha + d_c
                num = num * alpha.unsqueeze(-1) + chunk_num
            m = m_new

        assert d is not None and num is not None
        pooled = (
            (num / d.clamp_min(1e-12).unsqueeze(-1))
            .to(kv_dtype)
            .reshape(bsz, n_bands, c_tf * n_heads)
        )
        has_kv = torch.ones((bsz,), device=p2_tf.device, dtype=torch.bool)
        return self._band_film_from_pooled(pooled, has_kv)

    @staticmethod
    def _prepare_film_mod(
        gamma: torch.Tensor, beta: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_mod = torch.tanh(gamma).transpose(1, 2).unsqueeze(-1).to(dtype)
        b_mod = beta.transpose(1, 2).unsqueeze(-1).to(dtype)
        return g_mod, b_mod

    @staticmethod
    def _run_t_chunked(
        total_t: int,
        chunk_t: int,
        dim: int,
        fn: Callable[[int, int], torch.Tensor],
    ) -> torch.Tensor:
        if total_t <= chunk_t:
            return fn(0, total_t)
        if not torch.is_grad_enabled():
            out: torch.Tensor | None = None
            for s in range(0, total_t, chunk_t):
                e = min(total_t, s + chunk_t)
                seg = fn(s, e)
                if out is None:
                    shape = list(seg.shape)
                    shape[dim] = total_t
                    out = seg.new_empty(shape)
                out.narrow(dim, s, e - s).copy_(seg)
            assert out is not None
            return out
        return torch.cat(
            [fn(s, min(total_t, s + chunk_t)) for s in range(0, total_t, chunk_t)], dim=dim
        )

    def _apply_tf_with_mod(
        self,
        p2_tf: torch.Tensor,
        g_mod: torch.Tensor,
        b_mod: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, _c_tf, n_bands, total_t = p2_tf.shape
        gate_b = torch.tanh(self.cal_gate).to(p2_tf.dtype)
        if active_mask is not None:
            gate_b = gate_b * active_mask[:, None, None].to(p2_tf.dtype)

        def _proj_slice(s: int, e: int) -> torch.Tensor:
            cal_tf = p2_tf[:, :, :, s:e] * (1.0 + g_mod) + b_mod
            flat = self.cal_band_proj(cal_tf.permute(0, 3, 2, 1)).reshape(
                bsz, e - s, n_bands * 32
            )
            return self.cal_out_proj(flat).transpose(1, 2) * gate_b

        return self._run_t_chunked(total_t, 4096, 2, _proj_slice)

    def apply_to_tf(
        self,
        p2_tf: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply `[B, F, C_tf]` FiLM to `[B, C_tf, F, T_2]` -> `[B, D, T_2]` delta."""
        bsz, _c_tf, _n_bands, total_t = p2_tf.shape
        if total_t == 0:
            return torch.zeros((bsz, self.d_model, 0), device=p2_tf.device, dtype=p2_tf.dtype)
        g_mod, b_mod = self._prepare_film_mod(gamma, beta, p2_tf.dtype)
        return self._apply_tf_with_mod(p2_tf, g_mod, b_mod, active_mask=active_mask)

    def apply_to_tf_and_2d(
        self,
        p2_tf: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply `[B, F, C_tf]` FiLM -> `(delta_h2 [B, D, T_2], p2_cal [B, C_tf, F, T_2])`."""
        bsz, _c_tf, _n_bands, total_t = p2_tf.shape
        if total_t == 0:
            return (
                torch.zeros((bsz, self.d_model, 0), device=p2_tf.device, dtype=p2_tf.dtype),
                p2_tf,
            )
        g_mod, b_mod = self._prepare_film_mod(gamma, beta, p2_tf.dtype)
        delta_h2 = self._apply_tf_with_mod(p2_tf, g_mod, b_mod, active_mask=active_mask)
        if self.cal_2d_gate is None:
            return delta_h2, p2_tf

        g2d = torch.tanh(self.cal_2d_gate).to(p2_tf.dtype)
        if active_mask is not None:
            g2d = g2d * active_mask[:, None, None, None].to(p2_tf.dtype)

        def _cal_2d_slice(s: int, e: int) -> torch.Tensor:
            sub = p2_tf[:, :, :, s:e]
            return sub + g2d * (sub * g_mod + b_mod)

        return delta_h2, self._run_t_chunked(total_t, 4096, 3, _cal_2d_slice)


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
        drop_path: float = 0.0,
        use_ssmax: bool = False,
        ssmax_ref_len: float = 88.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.ref_keys = float(ref_keys)
        self.use_ssmax = bool(use_ssmax)
        self.ssmax_ref_len = float(ssmax_ref_len)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(dropout)
        self.rel_bar_bias = nn.Parameter(torch.zeros(self.n_heads, 7))
        self.null_key = nn.Parameter(torch.empty(1, self.n_heads, 1, self.head_dim))
        if self.use_ssmax:
            self.ssmax_raw: nn.Parameter | None = nn.Parameter(
                torch.full((1, self.n_heads, 1, 1), _SSMAX_INIT_RAW)
            )
        else:
            self.register_parameter('ssmax_raw', None)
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
        self.drop_path = DropPath(drop_path, token_level=True)

    def reset_special_parameters(self) -> None:
        nn.init.zeros_(self.rel_bar_bias)
        nn.init.normal_(self.null_key, mean=0.0, std=0.02)
        if self.ssmax_raw is not None:
            nn.init.constant_(self.ssmax_raw, _SSMAX_INIT_RAW)
        nn.init.constant_(self.attn_gate, 0.15)
        nn.init.constant_(self.ffn_gate, 0.15)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        bucket_idx: torch.Tensor,
        ev_f: torch.Tensor,
        ssmax_n_keys: torch.Tensor | None = None,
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
        ssmax_mult: torch.Tensor | None = None
        if self.ssmax_raw is not None:
            n_k = (
                ssmax_n_keys
                if ssmax_n_keys is not None
                else torch.full(
                    (bsz, 1, seq_len, 1),
                    float(max(seq_len, 2)),
                    device=x.device,
                    dtype=torch.float32,
                )
            )
            s = 0.5 * torch.sigmoid(self.ssmax_raw.float())
            ssmax_mult = (
                1.0 + s * torch.log(n_k.clamp_min(2.0) / float(self.ssmax_ref_len))
            ).clamp_min(0.5)
            scores = scores * ssmax_mult
        rel_bias = self.rel_bar_bias[:, bucket_idx].permute(1, 0, 2, 3).float()
        scores = scores + rel_bias + attn_bias.float()

        nk = self.null_key.to(dtype=q.dtype).expand(bsz, -1, -1, -1)
        null_scores = torch.matmul(q, nk.transpose(-2, -1)).float() * scale
        if ssmax_mult is not None:
            null_scores = null_scores * ssmax_mult
        scores = torch.cat((scores, null_scores), dim=-1)
        probs = self.attn_drop(torch.softmax(scores, dim=-1)).to(x.dtype)
        attn_out = torch.matmul(probs[..., :-1], v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        attn_res = self.drop1(self.out_proj(attn_out))
        x = (x + self.drop_path(torch.tanh(self.attn_gate).to(x.dtype) * attn_res)) * ev_f
        ffn_res = self.ffn(self.norm2(x))
        return (x + self.drop_path(torch.tanh(self.ffn_gate).to(x.dtype) * ffn_res)) * ev_f

    def forward_chunked(
        self,
        x: torch.Tensor,
        bar_idx: torch.Tensor,
        safe_valid: torch.Tensor,
        ev_f: torch.Tensor,
        *,
        ref_keys: float,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """Query-chunked exact inference forward avoiding `[U, H, M, M]` materialization."""
        bsz, seq_len, d_model = x.shape
        qkv = (
            self.qkv(self.norm1(x))
            .view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        kt = k.transpose(-2, -1)
        scale = float(self.head_dim) ** -0.5

        ssmax_mult: torch.Tensor | None = None
        if self.ssmax_raw is not None:
            n_k = safe_valid.sum(dim=1).float().clamp_min(2.0).view(bsz, 1, 1, 1)
            s = 0.5 * torch.sigmoid(self.ssmax_raw.float())
            ssmax_mult = (
                1.0 + s * torch.log(n_k / float(self.ssmax_ref_len))
            ).clamp_min(0.5)

        nk = self.null_key.to(dtype=q.dtype).expand(bsz, -1, -1, -1)
        nkt = nk.transpose(-2, -1)
        attn_out = torch.empty_like(q)
        c_size = max(1, int(q_chunk))
        for qs in range(0, seq_len, c_size):
            qe = min(seq_len, qs + c_size)
            qc = q[:, :, qs:qe]
            scores_c = torch.matmul(qc, kt).float() * scale
            if ssmax_mult is not None:
                scores_c = scores_c * ssmax_mult
            attn_bias_c, buckets_c = SongEventContext._build_bar_bias_and_buckets_chunk(
                bar_idx, safe_valid, qs, qe, ref_keys=ref_keys
            )
            rel_bias_c = self.rel_bar_bias[:, buckets_c].permute(1, 0, 2, 3).float()
            scores_c = scores_c + rel_bias_c + attn_bias_c.float()

            null_scores_c = torch.matmul(qc, nkt).float() * scale
            if ssmax_mult is not None:
                null_scores_c = null_scores_c * ssmax_mult
            probs_c = torch.softmax(torch.cat((scores_c, null_scores_c), dim=-1), dim=-1).to(
                x.dtype
            )
            attn_out[:, :, qs:qe] = torch.matmul(probs_c[..., :-1], v)

        attn_out_cat = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        attn_res = self.drop1(self.out_proj(attn_out_cat))
        x = (x + self.drop_path(torch.tanh(self.attn_gate).to(x.dtype) * attn_res)) * ev_f
        ffn_res = self.ffn(self.norm2(x))
        return (x + self.drop_path(torch.tanh(self.ffn_gate).to(x.dtype) * ffn_res)) * ev_f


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
        drop_path: float = 0.0,
        use_ssmax: bool = False,
        ssmax_ref_len: float = 88.0,
    ) -> None:
        super().__init__()
        self.ref_keys = float(ref_keys)
        self.use_ssmax = bool(use_ssmax)
        n_l = max(1, int(n_layers))
        self.layers = nn.ModuleList(
            [
                SongEventContextLayer(
                    d_model,
                    n_heads,
                    ffn_dim,
                    dropout=dropout,
                    ref_keys=ref_keys,
                    drop_path=float(drop_path) * float(idx + 1) / float(n_l),
                    use_ssmax=use_ssmax,
                    ssmax_ref_len=ssmax_ref_len,
                )
                for idx in range(int(n_layers))
            ]
        )
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, SongEventContextLayer)
            layer.reset_special_parameters()

    @staticmethod
    def _bias_and_buckets_from_diff(
        d_bar: torch.Tensor,
        key_allowed: torch.Tensor,
        *,
        ref_keys: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buckets = torch.full_like(d_bar, 3)
        buckets = torch.where(d_bar <= -4, 0, buckets)
        buckets = torch.where((d_bar >= -3) & (d_bar <= -2), 1, buckets)
        buckets = torch.where(d_bar == -1, 2, buckets)
        buckets = torch.where(d_bar == 1, 4, buckets)
        buckets = torch.where((d_bar >= 2) & (d_bar <= 3), 5, buckets)
        buckets = torch.where(d_bar >= 4, 6, buckets)

        distant = (d_bar.abs() >= 4) & key_allowed
        n_glob = distant.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
        log_norm = -torch.log(n_glob.clamp_min(float(ref_keys)) / float(ref_keys))
        zero_t = torch.zeros((), device=key_allowed.device, dtype=torch.float32)
        attn_bias = torch.where(distant, log_norm.expand_as(distant), zero_t)
        attn_bias = attn_bias.masked_fill(~key_allowed, -1e9)
        return attn_bias.unsqueeze(1), buckets

    @classmethod
    def _build_bar_bias_and_buckets(
        cls,
        bar_idx: torch.Tensor,
        valid: torch.Tensor,
        *,
        ref_keys: float,
        cross_bar_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(attn_bias [U, 1, M, M], bucket_idx [U, M, M])` over 7 relative bar buckets."""
        d_bar = bar_idx.unsqueeze(1) - bar_idx.unsqueeze(2)
        bsz, seq_len = valid.shape
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~valid.any(dim=1))
        key_allowed = safe_valid.unsqueeze(1).expand(bsz, seq_len, seq_len)
        if cross_bar_keep is not None:
            same_bar = d_bar == 0
            key_allowed = key_allowed & (same_bar | cross_bar_keep.view(bsz, 1, 1))
            diag = torch.eye(seq_len, device=valid.device, dtype=torch.bool).unsqueeze(0)
            key_allowed = key_allowed | (diag & (~key_allowed.any(dim=-1, keepdim=True)))
        return cls._bias_and_buckets_from_diff(d_bar, key_allowed, ref_keys=ref_keys)

    @classmethod
    def _build_bar_bias_and_buckets_chunk(
        cls,
        bar_idx: torch.Tensor,
        safe_valid: torch.Tensor,
        qs: int,
        qe: int,
        *,
        ref_keys: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(attn_bias [U, 1, lq, M], bucket_idx [U, lq, M])` for query slice `[qs, qe)`."""
        d_bar = bar_idx.unsqueeze(1) - bar_idx[:, qs:qe].unsqueeze(2)
        bsz, seq_len = safe_valid.shape
        key_allowed = safe_valid.unsqueeze(1).expand(bsz, qe - qs, seq_len)
        return cls._bias_and_buckets_from_diff(d_bar, key_allowed, ref_keys=ref_keys)

    def forward_packed(
        self,
        x: torch.Tensor,
        bar_idx: torch.Tensor,
        valid: torch.Tensor,
        *,
        song_dropout: float = 0.0,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        seq_len = int(x.shape[1])
        if seq_len == 0:
            return x
        ev_f = valid.unsqueeze(-1).to(x.dtype)
        h = x * ev_f
        if (not self.training) and (not torch.is_grad_enabled()) and seq_len > max(1, int(q_chunk)):
            safe_valid = valid.clone()
            safe_valid[:, 0] = safe_valid[:, 0] | (~valid.any(dim=1))
            for layer in self.layers:
                assert isinstance(layer, SongEventContextLayer)
                h = layer.forward_chunked(
                    h, bar_idx, safe_valid, ev_f, ref_keys=self.ref_keys, q_chunk=q_chunk
                )
            return h * ev_f
        cross_keep: torch.Tensor | None = None
        if self.training and float(song_dropout) > 0.0:
            cross_keep = torch.rand((x.shape[0],), device=x.device) >= float(song_dropout)
        attn_bias, buckets = self._build_bar_bias_and_buckets(
            bar_idx, valid, ref_keys=self.ref_keys, cross_bar_keep=cross_keep
        )
        ssmax_n_keys = (
            (attn_bias > -1e8).sum(dim=-1, keepdim=True).float().clamp_min(2.0)
            if self.use_ssmax
            else None
        )
        for layer in self.layers:
            assert isinstance(layer, SongEventContextLayer)
            h = layer(h, attn_bias, buckets, ev_f, ssmax_n_keys=ssmax_n_keys)
        return h * ev_f


class MetricDualAxisBlock(nn.Module):
    """Circular-equivariant Bar x Phase axial block (intra-bar phase + cross-bar same-phase)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_slots: int,
        *,
        dropout: float,
        drop_path: float = 0.0,
        use_bar_affinity: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_slots = int(n_slots)
        self.use_bar_affinity = bool(use_bar_affinity)

        self.norm_c = nn.LayerNorm(self.d_model)
        self.dw_conv = nn.Conv1d(
            self.d_model, self.d_model, 3, padding=0, groups=self.d_model, bias=False
        )
        self.conv_pw = nn.Linear(self.d_model, self.d_model)
        self.conv_drop = nn.Dropout(dropout)
        self.conv_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))

        self.norm_intra = nn.LayerNorm(self.d_model)
        self.intra_attn = NullSinkAttention(self.d_model, self.n_heads, dropout=dropout)
        self.drop_intra = nn.Dropout(dropout)
        n_phase_buckets = self.n_slots // 2 + 1
        self.rel_phase_bias = nn.Parameter(torch.zeros(self.n_heads, n_phase_buckets))
        ar_p = torch.arange(self.n_slots, dtype=torch.long)
        abs_p = (ar_p[:, None] - ar_p[None, :]).abs()
        self.register_buffer(
            'phase_dist_idx', torch.minimum(abs_p, self.n_slots - abs_p), persistent=False
        )
        self.intra_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))

        self.norm_cross = nn.LayerNorm(self.d_model)
        self.cross_qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.cross_out = nn.Linear(self.d_model, self.d_model)
        self.cross_attn_drop = nn.Dropout(dropout)
        self.drop_cross = nn.Dropout(dropout)
        self.rel_bar_bias = nn.Parameter(torch.zeros(self.n_heads, 6))
        self.null_key = nn.Parameter(torch.empty(1, self.n_heads, 1, self.head_dim))
        self.cross_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))
        if self.use_bar_affinity:
            self.norm_bar: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
            self.bar_qk: nn.Linear | None = nn.Linear(self.d_model, self.d_model * 2)
            self.null_bar_key: nn.Parameter | None = nn.Parameter(
                torch.empty(1, self.n_heads, 1, self.head_dim)
            )
            self.bar_aff_gate: nn.Parameter | None = nn.Parameter(
                torch.full((1, self.n_heads, 1, 1), 0.15)
            )
        else:
            self.norm_bar = None
            self.bar_qk = None
            self.register_parameter('null_bar_key', None)
            self.register_parameter('bar_aff_gate', None)

        self.norm_ffn = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(dropout),
        )
        self.ffn_gate = nn.Parameter(torch.full((1, 1, self.d_model), 0.15))
        self.drop_path_bm = DropPath(drop_path, token_level=False)
        self.drop_path_p = DropPath(drop_path, token_level=True)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.zeros_(self.rel_phase_bias)
        nn.init.zeros_(self.rel_bar_bias)
        nn.init.normal_(self.null_key, mean=0.0, std=0.02)
        nn.init.constant_(self.conv_gate, 0.15)
        nn.init.constant_(self.intra_gate, 0.15)
        nn.init.constant_(self.cross_gate, 0.15)
        nn.init.constant_(self.ffn_gate, 0.15)
        if self.null_bar_key is not None:
            nn.init.normal_(self.null_bar_key, mean=0.0, std=0.02)
        if self.bar_aff_gate is not None:
            nn.init.constant_(self.bar_aff_gate, 0.15)
        self.intra_attn.reset_special_parameters()

    def forward(
        self,
        x: torch.Tensor,
        bar_valid: torch.Tensor,
        cross_attn_bias: torch.Tensor,
        cross_bucket_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Transform `[U, M, P, D_m]` metric grid cleanly preserving padded zero bars."""
        u_cnt, m_max, n_p, d_m = x.shape
        bar_f_bm = bar_valid.reshape(u_cnt * m_max, 1, 1).to(x.dtype)
        x_bm = x.reshape(u_cnt * m_max, n_p, d_m)

        h_c = self.norm_c(x_bm).transpose(1, 2)
        h_c = F.pad(h_c, (1, 1), mode='circular')
        h_c = F.gelu(self.dw_conv(h_c)).transpose(1, 2)
        h_c = self.conv_drop(self.conv_pw(h_c))
        x_bm = (
            x_bm + self.drop_path_bm(torch.tanh(self.conv_gate).to(x.dtype) * h_c)
        ) * bar_f_bm

        q_i = self.norm_intra(x_bm)
        phase_bias = (
            self.rel_phase_bias[:, self.phase_dist_idx]
            .unsqueeze(0)
            .expand(u_cnt * m_max, -1, -1, -1)
        )
        u_i = self.intra_attn(q_i, q_i, q_i, attn_bias=phase_bias)
        x_bm = (
            x_bm
            + self.drop_path_bm(torch.tanh(self.intra_gate).to(x.dtype) * self.drop_intra(u_i))
        ) * bar_f_bm

        x_4d = x_bm.view(u_cnt, m_max, n_p, d_m)
        x_p = x_4d.transpose(1, 2).contiguous().reshape(u_cnt * n_p, m_max, d_m)
        bar_f_p = (
            bar_valid[:, None, :, None]
            .expand(u_cnt, n_p, m_max, 1)
            .reshape(u_cnt * n_p, m_max, 1)
            .to(x.dtype)
        )
        qkv = (
            self.cross_qkv(self.norm_cross(x_p))
            .view(u_cnt * n_p, m_max, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = float(self.head_dim) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale
        nk = self.null_key.to(dtype=q.dtype).expand(u_cnt * n_p, -1, -1, -1)
        null_scores = torch.matmul(q, nk.transpose(-2, -1)).float() * scale
        if self.use_bar_affinity:
            assert (
                self.norm_bar is not None
                and self.bar_qk is not None
                and self.null_bar_key is not None
                and self.bar_aff_gate is not None
            )
            bar_vec = x_4d.mean(dim=2) * bar_valid.unsqueeze(-1).to(x.dtype)
            bqk = (
                self.bar_qk(self.norm_bar(bar_vec))
                .view(u_cnt, m_max, 2, self.n_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q_b, k_b = bqk[0], bqk[1]
            bar_g = torch.tanh(self.bar_aff_gate.float())
            bar_scores = torch.matmul(q_b, k_b.transpose(-2, -1)).float() * scale * bar_g
            nbk = self.null_bar_key.to(dtype=q_b.dtype).expand(u_cnt, -1, -1, -1)
            null_bar_scores = torch.matmul(q_b, nbk.transpose(-2, -1)).float() * scale * bar_g
            scores = scores + bar_scores.repeat_interleave(n_p, dim=0)
            null_scores = null_scores + null_bar_scores.repeat_interleave(n_p, dim=0)
        rel_b = (
            self.rel_bar_bias[:, cross_bucket_idx].permute(1, 0, 2, 3).float()
            + cross_attn_bias.float()
        ).repeat_interleave(n_p, dim=0)
        scores = scores + rel_b
        probs = self.cross_attn_drop(
            torch.softmax(torch.cat((scores, null_scores), dim=-1), dim=-1)
        ).to(x.dtype)
        attn_out = (
            torch.matmul(probs[..., :-1], v)
            .transpose(1, 2)
            .contiguous()
            .view(u_cnt * n_p, m_max, d_m)
        )
        cross_res = self.drop_cross(self.cross_out(attn_out))
        x_p = (
            x_p + self.drop_path_p(torch.tanh(self.cross_gate).to(x.dtype) * cross_res)
        ) * bar_f_p

        x_bm = (
            x_p.view(u_cnt, n_p, m_max, d_m)
            .transpose(1, 2)
            .contiguous()
            .reshape(u_cnt * m_max, n_p, d_m)
        )
        x_bm = (
            x_bm
            + self.drop_path_bm(
                torch.tanh(self.ffn_gate).to(x.dtype) * self.ffn(self.norm_ffn(x_bm))
            )
        ) * bar_f_bm
        return x_bm.view(u_cnt, m_max, n_p, d_m)


class BarPhaseMetricField(nn.Module):
    """Deterministic phase-aligned Bar x Phase 2D metric field for cross-bar onset context."""

    def __init__(
        self,
        in_dim: int,
        d_metric: int,
        n_slots: int,
        n_layers: int,
        n_heads: int,
        *,
        dropout: float = 0.20,
        ref_keys: float = 4.0,
        local_heads: int = 0,
        drop_path: float = 0.0,
        use_bar_affinity: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_metric = int(d_metric)
        self.n_slots = int(n_slots)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.local_heads = int(local_heads)
        self.use_bar_affinity = bool(use_bar_affinity)
        if not (0 <= self.local_heads <= self.n_heads):
            raise ValueError(
                f'local_heads ({self.local_heads}) must lie in [0, n_heads ({self.n_heads})]'
            )
        self.ref_keys = float(ref_keys)
        self.song_dropout = float(dropout)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.d_metric),
        )
        self.salience_proj = nn.Linear(self.d_metric, 1)
        self.slot_fuse = nn.Sequential(
            nn.Linear(self.d_metric * 2, self.d_metric),
            nn.LayerNorm(self.d_metric),
        )
        self.dur_proj = nn.Linear(1, self.d_metric)
        self.register_buffer(
            'slot_centers',
            ((torch.arange(self.n_slots, dtype=torch.float32) + 0.5) / float(self.n_slots)).view(
                1, self.n_slots, 1
            ),
            persistent=False,
        )
        n_l = max(1, self.n_layers)
        self.layers = nn.ModuleList(
            [
                MetricDualAxisBlock(
                    self.d_metric,
                    int(n_heads),
                    self.n_slots,
                    dropout=dropout,
                    drop_path=float(drop_path) * float(idx + 1) / float(n_l),
                    use_bar_affinity=self.use_bar_affinity,
                )
                for idx in range(self.n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(self.d_metric)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, MetricDualAxisBlock)
            layer.reset_special_parameters()

    def encode_bars_to_grid(
        self,
        local_fine: torch.Tensor,
        local_band_fine: torch.Tensor | None,
        ctx_valid: torch.Tensor | None,
        fine_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
    ) -> torch.Tensor:
        """Project frame features `[B, L, D]` -> circular metric grid `[B, P, D_m]`."""
        bsz, seq_len, _ = local_fine.shape
        x_in = (
            torch.cat((local_fine, local_band_fine), dim=-1)
            if local_band_fine is not None
            else local_fine
        )
        if ctx_valid is not None:
            x_in = x_in * ctx_valid.unsqueeze(-1).to(x_in.dtype)
        u = self.in_proj(x_in)
        s = self.salience_proj(u).squeeze(-1).float()

        phase = fine_rel_sec.float() / bar_duration.float().clamp_min(1e-3).unsqueeze(1)
        base_valid = (
            torch.ones((bsz, seq_len), device=u.device, dtype=torch.bool)
            if ctx_valid is None
            else ctx_valid
        )
        in_bar = base_valid & (phase >= 0.0) & (phase < 1.0)
        n_inbar = in_bar.sum(dim=1).clamp_min(1).float()
        r = torch.maximum(
            torch.full_like(n_inbar, 1.0 / float(self.n_slots)),
            1.5 / n_inbar,
        ).view(bsz, 1, 1)
        centers = self.slot_centers.to(device=u.device, dtype=torch.float32)
        diff = (phase.unsqueeze(1) - centers).abs()
        d_circ = torch.minimum(diff, 1.0 - diff)
        w = F.relu(1.0 - d_circ / r) * in_bar.unsqueeze(1).float()
        w_sum = w.sum(dim=-1, keepdim=True)
        has_w = w_sum > 1e-12
        w_mean = torch.where(has_w, w / w_sum.clamp_min(1e-12), torch.zeros_like(w))

        pos_mask = w > 1e-5
        safe_pos = pos_mask.clone()
        safe_pos[:, :, 0] = safe_pos[:, :, 0] | (~has_w[:, :, 0])
        w_safe = torch.where(safe_pos, w, torch.ones_like(w))
        log_w = (torch.log(w_safe) + s.unsqueeze(1)).masked_fill(~safe_pos, -1e9)
        w_peak = torch.softmax(log_w, dim=-1) * has_w.to(log_w.dtype)

        g_mean = torch.bmm(w_mean.to(u.dtype), u)
        g_peak = torch.bmm(w_peak.to(u.dtype), u)
        log_dur = torch.log(bar_duration.float().clamp_min(0.1)).unsqueeze(-1).to(u.dtype)
        return self.slot_fuse(torch.cat((g_mean, g_peak), dim=-1)) + (
            self.dur_proj(log_dur).unsqueeze(1)
        )

    @staticmethod
    def _build_cross_bar_bias_and_buckets(
        bar_idx: torch.Tensor,
        bar_valid: torch.Tensor,
        *,
        ref_keys: float,
        n_heads: int = 1,
        n_local_heads: int = 0,
        bar_cross_safe: torch.Tensor | None = None,
        song_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_bar = bar_idx.unsqueeze(1) - bar_idx.unsqueeze(2)
        buckets = torch.zeros_like(d_bar)
        buckets = torch.where((d_bar >= -3) & (d_bar <= -2), 1, buckets)
        buckets = torch.where(d_bar == -1, 2, buckets)
        buckets = torch.where(d_bar == 1, 3, buckets)
        buckets = torch.where((d_bar >= 2) & (d_bar <= 3), 4, buckets)
        buckets = torch.where(d_bar >= 4, 5, buckets)

        u_cnt, m_len = bar_valid.shape
        key_allowed = (
            bar_valid.unsqueeze(1).expand(u_cnt, m_len, m_len)
            & bar_valid.unsqueeze(2).expand(u_cnt, m_len, m_len)
            & (d_bar != 0)
        )
        if bar_cross_safe is not None:
            safe_b = bar_cross_safe.to(device=bar_valid.device, dtype=torch.bool)
            key_allowed = key_allowed & safe_b.unsqueeze(2) & safe_b.unsqueeze(1)
        if song_keep is not None:
            key_allowed = key_allowed & song_keep.view(u_cnt, 1, 1)

        distant = (d_bar.abs() >= 4) & key_allowed
        n_glob = distant.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
        log_norm = -torch.log(n_glob.clamp_min(float(ref_keys)) / float(ref_keys))
        zero_t = torch.zeros((), device=bar_valid.device, dtype=torch.float32)
        global_bias = torch.where(distant, log_norm.expand_as(distant), zero_t)
        global_bias = global_bias.masked_fill(~key_allowed, float('-inf'))
        if int(n_local_heads) <= 0:
            return global_bias.unsqueeze(1), buckets

        local_allowed = key_allowed & (d_bar.abs() == 1)
        local_bias = zero_t.expand_as(global_bias).masked_fill(~local_allowed, float('-inf'))
        h_tot = int(n_heads)
        h_loc = min(int(n_local_heads), h_tot)
        if h_loc >= h_tot:
            attn_bias = local_bias.unsqueeze(1).expand(u_cnt, h_tot, m_len, m_len)
        else:
            attn_bias = torch.cat(
                (
                    local_bias.unsqueeze(1).expand(u_cnt, h_loc, m_len, m_len),
                    global_bias.unsqueeze(1).expand(u_cnt, h_tot - h_loc, m_len, m_len),
                ),
                dim=1,
            )
        return attn_bias, buckets

    def forward_packed(
        self,
        x: torch.Tensor,
        bar_idx: torch.Tensor,
        bar_valid: torch.Tensor,
        *,
        song_dropout: float = 0.0,
        bar_cross_safe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply 2D metric blocks over `[U, M, P, D_m]` song-packed grids."""
        if x.shape[1] == 0:
            return x
        song_keep: torch.Tensor | None = None
        if self.training and float(song_dropout) > 0.0:
            song_keep = torch.rand((x.shape[0],), device=x.device) >= float(song_dropout)
        cross_bias, cross_buckets = self._build_cross_bar_bias_and_buckets(
            bar_idx,
            bar_valid,
            ref_keys=self.ref_keys,
            n_heads=self.n_heads,
            n_local_heads=self.local_heads,
            bar_cross_safe=bar_cross_safe,
            song_keep=song_keep,
        )
        h = x * bar_valid[:, :, None, None].to(x.dtype)
        for layer in self.layers:
            assert isinstance(layer, MetricDualAxisBlock)
            h = layer(h, bar_valid, cross_bias, cross_buckets)
        return self.norm_out(h) * bar_valid[:, :, None, None].to(h.dtype)

    def forward_batch(
        self,
        raw_grid: torch.Tensor,
        *,
        song_ids: torch.Tensor | None = None,
        bar_indices: torch.Tensor | None = None,
        cross_bar_safe: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pack flat batch grids `[B, P, D_m]` by song, run `forward_packed`, and restore order."""
        bsz, n_p, d_m = raw_grid.shape
        if bsz == 0:
            return raw_grid
        sid = (
            torch.arange(bsz, device=raw_grid.device, dtype=torch.long)
            if song_ids is None
            else song_ids.to(device=raw_grid.device, dtype=torch.long)
        )
        bidx = (
            torch.arange(bsz, device=raw_grid.device, dtype=torch.long)
            if bar_indices is None
            else bar_indices.to(device=raw_grid.device, dtype=torch.long)
        )
        _, inv = torch.unique(sid, sorted=True, return_inverse=True)
        n_songs = int(inv.max().item()) + 1
        counts = torch.bincount(inv, minlength=n_songs)
        m_max = int(counts.max().item())
        perm = torch.argsort(inv, stable=True)
        src_sorted = raw_grid[perm]
        bar_sorted = bidx[perm]
        song_sorted = inv[perm]
        offsets = torch.cumsum(counts, dim=0) - counts
        local_bar = (
            torch.arange(bsz, device=raw_grid.device, dtype=torch.long)
            - offsets[song_sorted]
        )

        packed_x = raw_grid.new_zeros((n_songs, m_max, n_p, d_m))
        packed_bar = torch.zeros((n_songs, m_max), device=raw_grid.device, dtype=torch.long)
        packed_val = torch.zeros((n_songs, m_max), device=raw_grid.device, dtype=torch.bool)
        packed_x = packed_x.index_put((song_sorted, local_bar), src_sorted)
        packed_bar = packed_bar.index_put((song_sorted, local_bar), bar_sorted)
        packed_val = packed_val.index_put(
            (song_sorted, local_bar), torch.ones((bsz,), device=raw_grid.device, dtype=torch.bool)
        )
        packed_safe: torch.Tensor | None = None
        if cross_bar_safe is not None:
            safe_sorted = cross_bar_safe.to(device=raw_grid.device, dtype=torch.bool)[perm]
            packed_safe = torch.zeros((n_songs, m_max), device=raw_grid.device, dtype=torch.bool)
            packed_safe = packed_safe.index_put((song_sorted, local_bar), safe_sorted)

        ctx_out = self.forward_packed(
            packed_x,
            packed_bar,
            packed_val,
            song_dropout=self.song_dropout,
            bar_cross_safe=packed_safe,
        )
        updated_sorted = ctx_out[song_sorted, local_bar]
        return raw_grid.new_empty((bsz, n_p, d_m)).index_copy(0, perm, updated_sorted)

    def forward_song(
        self, raw_grid: torch.Tensor, bar_indices: Sequence[int]
    ) -> torch.Tensor:
        """Whole-song inference path `[N_bars, P, D_m]` -> `[N_bars, P, D_m]`."""
        n_bars = int(raw_grid.shape[0])
        if n_bars == 0:
            return raw_grid
        assert len(bar_indices) == n_bars
        bar_t = torch.tensor(
            [int(b) for b in bar_indices], device=raw_grid.device, dtype=torch.long
        ).unsqueeze(0)
        val_t = torch.ones((1, n_bars), device=raw_grid.device, dtype=torch.bool)
        return self.forward_packed(raw_grid.unsqueeze(0), bar_t, val_t, song_dropout=0.0)[0]

    def sample_circular_phase(
        self, grid: torch.Tensor, rel_sec: torch.Tensor, bar_duration: torch.Tensor
    ) -> torch.Tensor:
        """Circularly interpolate `[B, P, D_m]` at `[B, N]` relative seconds -> `[B, N, D_m]`."""
        n_p = self.n_slots
        pos = (
            rel_sec.float() / bar_duration.float().clamp_min(1e-3).unsqueeze(1)
        ).remainder(1.0) * float(n_p) - 0.5
        fl = torch.floor(pos)
        idx0 = fl.long().remainder(n_p)
        idx1 = (idx0 + 1).remainder(n_p)
        alpha = (pos - fl).unsqueeze(-1).to(grid.dtype)
        d_m = grid.shape[-1]
        v0 = torch.gather(grid, 1, idx0.unsqueeze(-1).expand(-1, -1, d_m))
        v1 = torch.gather(grid, 1, idx1.unsqueeze(-1).expand(-1, -1, d_m))
        return v0 + alpha * (v1 - v0)
