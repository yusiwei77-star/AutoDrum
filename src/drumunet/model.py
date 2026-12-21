"""End-to-end DrumUNet architecture, chunked song encoder, and event decoding."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import FPS, DrumUNetConfig
from .context import BandKitCalibrator, BarPhaseMetricField, SongEventContext
from .decoder import BandResidualEventDecoder, sample_2d_band_patches
from .encoder import (
    MetricBarPositionEncoding,
    PreNormSelfAttnBlock,
    TemporalAcousticUNet,
    init_module_weights,
    linear_sample,
    noisy_or_union_logit,
)
from .head import StructuredS59EnergyHead

_SongOnsetBatch = tuple[
    list[tuple[int, int, int, int, int]],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    bool,
]


class DrumUNet(nn.Module):
    """Joint sub-frame drum onset detector and structured S59 polyphonic classifier."""

    def __init__(self, cfg: DrumUNetConfig, candidates: np.ndarray) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = TemporalAcousticUNet(cfg)
        self.position = MetricBarPositionEncoding(cfg.d_model)

        self.onset_encoder = nn.ModuleList(
            [
                PreNormSelfAttnBlock(cfg.d_model, cfg.n_heads, cfg.ffn_dim, dropout=cfg.dropout)
                for _ in range(cfg.encoder_layers)
            ]
        )
        self.onset_encoder_norm = nn.LayerNorm(cfg.d_model)

        in_g_dim = cfg.d_model * 2 + int(cfg.onset_band_dim)
        self.group_onset_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(in_g_dim),
                    nn.Linear(in_g_dim, 96),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(96, 1),
                )
                for _ in range(3)
            ]
        )

        dec_drop = cfg.effective_decoder_dropout
        down_mels = cfg.n_mels // int(cfg.freq_downsample)
        self.band_kit_cal = BandKitCalibrator(
            int(cfg.tf_channels),
            down_mels,
            cfg.d_model,
            int(cfg.tf_heads),
            dropout=cfg.dropout,
            n_pool_heads=int(cfg.band_cal_heads),
            gate_init=float(cfg.band_cal_gate_init),
            return_2d=True,
            use_ssmax=bool(cfg.song_ssmax),
            ssmax_ref_len=float(cfg.song_ssmax_kit_ref),
        )
        self.onset_band_kit_cal: BandKitCalibrator | None = (
            BandKitCalibrator(
                int(cfg.tf_channels),
                down_mels,
                cfg.d_model,
                int(cfg.tf_heads),
                dropout=cfg.dropout,
                n_pool_heads=int(cfg.band_cal_heads),
                gate_init=float(cfg.band_cal_gate_init),
                return_2d=False,
                use_ssmax=bool(cfg.song_ssmax),
                ssmax_ref_len=float(cfg.song_ssmax_kit_ref),
            )
            if bool(cfg.separate_onset_kit_cal)
            else None
        )
        self.band_res_decoder = BandResidualEventDecoder(cfg, dropout=dec_drop)
        self.song_event_ctx = SongEventContext(
            cfg.d_model,
            int(cfg.song_event_heads),
            cfg.d_model * 4,
            int(cfg.song_event_layers),
            dropout=dec_drop,
            ref_keys=float(cfg.song_event_ref_keys),
            drop_path=float(cfg.drop_path),
            use_ssmax=bool(cfg.song_ssmax),
            ssmax_ref_len=float(cfg.song_ssmax_event_ref),
        )
        self.s59_head = StructuredS59EnergyHead(
            cfg.d_model,
            candidates,
            dropout=dec_drop,
            mlp_hidden=int(cfg.head_mlp_hidden),
        )
        if int(cfg.metric_field_layers) > 0:
            mf_in_dim = cfg.d_model + 3 * int(cfg.onset_band_dim)
            d_m = int(cfg.metric_field_dim)
            self.metric_field: BarPhaseMetricField | None = BarPhaseMetricField(
                mf_in_dim,
                d_m,
                int(cfg.metric_field_slots),
                int(cfg.metric_field_layers),
                int(cfg.metric_field_heads),
                dropout=float(cfg.metric_field_dropout),
                ref_keys=float(cfg.metric_field_ref_keys),
                local_heads=int(cfg.metric_field_local_heads),
                drop_path=float(cfg.drop_path),
                use_bar_affinity=bool(cfg.metric_field_bar_affinity),
            )
            self.metric_to_onset: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(d_m),
                nn.Linear(d_m, cfg.d_model),
            )
            self.onset_metric_gate: nn.Parameter | None = nn.Parameter(
                torch.full((1, 1, cfg.d_model), 0.15)
            )
            if bool(cfg.metric_field_ev_gate):
                self.onset_metric_ev_gate: nn.Sequential | None = nn.Sequential(
                    nn.LayerNorm(mf_in_dim),
                    nn.Linear(mf_in_dim, cfg.d_model),
                )
            else:
                self.onset_metric_ev_gate = None
        else:
            self.metric_field = None
            self.metric_to_onset = None
            self.register_parameter('onset_metric_gate', None)
            self.onset_metric_ev_gate = None

        self.apply(init_module_weights)
        self.s59_head.reset_special_parameters()
        self.encoder.reset_gates()
        for layer in self.onset_encoder:
            assert isinstance(layer, PreNormSelfAttnBlock)
            layer.reset_special_parameters()
        self.band_kit_cal.reset_special_parameters()
        if self.onset_band_kit_cal is not None:
            self.onset_band_kit_cal.reset_special_parameters()
        self.band_res_decoder.reset_special_parameters()
        self.song_event_ctx.reset_special_parameters()
        if self.metric_field is not None:
            self.metric_field.reset_special_parameters()
        if self.onset_metric_gate is not None:
            nn.init.constant_(self.onset_metric_gate, 0.15)
        if self.onset_metric_ev_gate is not None:
            ev_lin = self.onset_metric_ev_gate[-1]
            assert isinstance(ev_lin, nn.Linear)
            nn.init.zeros_(ev_lin.weight)
            nn.init.zeros_(ev_lin.bias)

    def set_onset_prior_bias(self, mean_target: float | Sequence[float]) -> None:
        """Initialize the final group onset head biases to match empirical prior rates."""
        if isinstance(mean_target, Sequence) and not isinstance(mean_target, (str, bytes)):
            assert len(mean_target) == len(self.group_onset_heads)
            priors = [float(np.clip(v, 1e-4, 1.0 - 1e-4)) for v in mean_target]
        else:
            p_any = float(np.clip(float(mean_target), 1e-4, 1.0 - 1e-4))
            p_g = float(
                np.clip(
                    1.0 - (1.0 - p_any) ** (1.0 / len(self.group_onset_heads)), 1e-4, 1.0 - 1e-4
                )
            )
            priors = [p_g] * len(self.group_onset_heads)
        for head, val in zip(self.group_onset_heads, priors, strict=True):
            last = head[-1]
            assert isinstance(last, nn.Linear)
            with torch.no_grad():
                last.bias.fill_(math.log(val / (1.0 - val)))

    def enable_channels_last(self, enabled: bool = True) -> None:
        """Toggle `channels_last` layout on the 2D spectrogram frontend."""
        self.encoder.enable_channels_last(enabled)

    def enable_grad_ckpt_tf(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing on time-frequency dual-axis encoder blocks."""
        self.encoder.enable_grad_ckpt_tf(enabled)

    def encode(
        self,
        features: torch.Tensor,
        frame_lengths: torch.Tensor,
        song_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run length-masked encoder -> `(h1, frame_lengths, h2, coarse_lengths, p2_tf, b1)`."""
        return self.encoder(features, frame_lengths, song_ids=song_ids)

    def encode_unpadded(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run mask-free chunk encoder -> `(h1, h2, p2_tf, b1)`."""
        return self.encoder.forward_unpadded(features)

    def encode_trunk_unpadded(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run mask-free chunk trunk encoder -> `(e1, h2, p2_tf, b1)` before `skip_fusion`."""
        return self.encoder.forward_trunk_unpadded(features)

    @torch.inference_mode()
    def finish_song_fine(
        self,
        feat1: torch.Tensor,
        h2_onset: torch.Tensor,
        *,
        chunk: int = 4096,
        halo: int = 64,
    ) -> torch.Tensor:
        """Finalize `[1, D, T]` fine features from bottleneck `(e1, h2_onset)` when enabled."""
        if not bool(self.cfg.bottleneck_kit_cal):
            return feat1
        return self.encoder.finish_fine_chunked(h2_onset, feat1, chunk=chunk, halo=halo)

    def _run_onset_head(
        self,
        local_fine: torch.Tensor,
        h_ctx: torch.Tensor,
        local_band_fine: torch.Tensor,
    ) -> torch.Tensor:
        b_chunks = local_band_fine.split(int(self.cfg.onset_band_dim), dim=-1)
        g_logits = torch.cat(
            [
                head(torch.cat((local_fine, h_ctx, b_g), dim=-1))
                for head, b_g in zip(self.group_onset_heads, b_chunks, strict=True)
            ],
            dim=-1,
        )
        z_any = noisy_or_union_logit(g_logits)
        return torch.cat((z_any, g_logits.float()), dim=-1)

    def decode_onset_bar_frames(
        self,
        local_fine: torch.Tensor,
        ctx_valid: torch.Tensor | None,
        fine_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
        local_band_fine: torch.Tensor,
        *,
        all_valid: bool = False,
        bar_metric: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run bar-local self-attention and Low/Mid/High Noisy-OR onset heads."""
        pos = self.position(fine_rel_sec, bar_duration).to(local_fine.dtype)
        if all_valid:
            valid_f: torch.Tensor | None = None
            local = local_fine
            lbf = local_band_fine
        else:
            assert ctx_valid is not None
            valid_f = ctx_valid.unsqueeze(-1).to(local_fine.dtype)
            local = local_fine * valid_f
            lbf = local_band_fine * valid_f

        metric_inj: torch.Tensor | None = None
        if self.metric_field is not None:
            assert (
                bar_metric is not None
                and self.metric_to_onset is not None
                and self.onset_metric_gate is not None
            ), 'metric_field_layers > 0 requires bar_metric in decode_onset_bar_frames'
            g_f = self.metric_field.sample_circular_phase(
                bar_metric, fine_rel_sec, bar_duration
            )
            raw_inj = self.metric_to_onset(g_f).to(local.dtype)
            if self.onset_metric_ev_gate is not None:
                ev_in = torch.cat((local, lbf), dim=-1)
                ev_gate = torch.sigmoid(self.onset_metric_ev_gate(ev_in).float()).to(local.dtype)
                raw_inj = raw_inj * ev_gate
            metric_inj = torch.tanh(self.onset_metric_gate).to(local.dtype) * raw_inj

        if all_valid:
            ctx = local + pos
            if metric_inj is not None:
                ctx = ctx + metric_inj
            for layer in self.onset_encoder:
                ctx = layer(ctx)
            h_ctx = self.onset_encoder_norm(ctx)
            return self._run_onset_head(local, h_ctx, lbf)

        assert ctx_valid is not None and valid_f is not None
        ctx = local + pos
        if metric_inj is not None:
            ctx = ctx + metric_inj
        ctx = ctx * valid_f
        pad_mask = ~ctx_valid
        for layer in self.onset_encoder:
            ctx = layer(ctx, src_key_padding_mask=pad_mask) * valid_f
        h_ctx = self.onset_encoder_norm(ctx) * valid_f
        logits = self._run_onset_head(local, h_ctx, lbf)
        return logits.masked_fill(~ctx_valid.unsqueeze(-1), 0.0)

    def _compute_batch_metric_field(
        self,
        local_fine: torch.Tensor,
        local_band_fine: torch.Tensor,
        ctx_valid: torch.Tensor,
        fine_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
        *,
        song_ids: torch.Tensor | None = None,
        bar_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.metric_field is None:
            return None
        raw_grid = self.metric_field.encode_bars_to_grid(
            local_fine, local_band_fine, ctx_valid, fine_rel_sec, bar_duration
        )
        return self.metric_field.forward_batch(
            raw_grid, song_ids=song_ids, bar_indices=bar_indices
        )

    def _decode_local_onset(
        self,
        h1: torch.Tensor,
        b1: torch.Tensor,
        ctx_offsets: torch.Tensor,
        ctx_lengths: torch.Tensor,
        fine_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
        *,
        song_ids: torch.Tensor | None = None,
        bar_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        max_ctx = int(fine_rel_sec.shape[1])
        f_idx = torch.arange(max_ctx, device=h1.device).unsqueeze(0)
        ctx_valid = f_idx < ctx_lengths.unsqueeze(1)
        gather_f = (ctx_offsets.unsqueeze(1) + f_idx).clamp_max(h1.shape[-1] - 1)
        local_fine = torch.gather(
            h1, 2, gather_f.unsqueeze(1).expand(-1, h1.shape[1], -1)
        ).transpose(1, 2)
        local_bf = torch.gather(
            b1, 2, gather_f.unsqueeze(1).expand(-1, b1.shape[1], -1)
        ).transpose(1, 2)
        bar_metric = self._compute_batch_metric_field(
            local_fine,
            local_bf,
            ctx_valid,
            fine_rel_sec,
            bar_duration,
            song_ids=song_ids,
            bar_indices=bar_indices,
        )
        return self.decode_onset_bar_frames(
            local_fine,
            ctx_valid,
            fine_rel_sec,
            bar_duration,
            local_bf,
            all_valid=False,
            bar_metric=bar_metric,
        )

    @staticmethod
    def _collect_lobo_siblings(
        mem_valid: torch.Tensor, song_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        if song_ids is None:
            return None
        bsz = int(mem_valid.shape[0])
        if bsz == 0:
            return None
        sid = song_ids.to(device=mem_valid.device, dtype=torch.long)
        same_song = (sid[:, None] == sid[None, :]) & (
            ~torch.eye(bsz, device=mem_valid.device, dtype=torch.bool)
        )
        max_sib = int(same_song.sum(dim=1).max().item())
        if max_sib == 0:
            return None
        sib_sorted, sib_idx = same_song.to(torch.int8).sort(dim=1, descending=True)
        return sib_idx[:, :max_sib], sib_sorted[:, :max_sib].bool(), max_sib

    def compute_batch_band_kit_film(
        self,
        mem_tf: torch.Tensor,
        mem_valid: torch.Tensor,
        song_ids: torch.Tensor | None,
        *,
        calibrator: BandKitCalibrator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Leave-one-bar-out band-wise FiLM `(gamma, beta, has_kv)` across song siblings."""
        cal = self.band_kit_cal if calibrator is None else calibrator
        bsz, mem_len, n_bands, c_tf = mem_tf.shape
        sib = self._collect_lobo_siblings(mem_valid, song_ids)
        if sib is None:
            return (
                torch.zeros((bsz, n_bands, c_tf), device=mem_tf.device, dtype=mem_tf.dtype),
                torch.zeros((bsz, n_bands, c_tf), device=mem_tf.device, dtype=mem_tf.dtype),
                torch.zeros((bsz,), device=mem_tf.device, dtype=torch.bool),
            )
        sib_bar_idx, sib_bar_ok, max_sib = sib
        kv_tf = mem_tf[sib_bar_idx].reshape(bsz, max_sib * mem_len, n_bands, c_tf)
        kv_valid = (sib_bar_ok[:, :, None] & mem_valid[sib_bar_idx]).reshape(bsz, max_sib * mem_len)
        return cal.pool_band_film(kv_tf, kv_valid)

    @torch.inference_mode()
    def prepare_song_kit_state(
        self,
        h2: torch.Tensor,
        spans: Sequence[tuple[int, float, float, int, int, int, int, int, int]],
        p2_tf: torch.Tensor,
        *,
        use_kit_memory: bool = True,
        return_h2_onset: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Compute song-calibrated `h2_cls`, `p2_cal`, and optional `h2_onset`."""
        def _pack(
            h_cls: torch.Tensor, p_cal: torch.Tensor, h_on: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            return (h_cls, p_cal, h_on) if return_h2_onset else (h_cls, p_cal)

        if not use_kit_memory or len(spans) == 0:
            return _pack(h2, p2_tf, h2)
        lo = min(int(sp[7]) for sp in spans)
        hi = max(int(sp[8]) for sp in spans)
        if hi <= lo:
            return _pack(h2, p2_tf, h2)
        p2_span = p2_tf[:, :, :, lo:hi]
        gamma, beta, has_kv = self.band_kit_cal.pool_band_film_from_tf(p2_span)
        delta_h2, p2_cal = self.band_kit_cal.apply_to_tf_and_2d(
            p2_tf, gamma, beta, active_mask=has_kv
        )
        h2_cls = h2 + delta_h2.to(h2.dtype)
        del delta_h2
        if bool(self.cfg.separate_onset_kit_cal):
            assert self.onset_band_kit_cal is not None
            gamma_on, beta_on, has_kv_on = self.onset_band_kit_cal.pool_band_film_from_tf(p2_span)
            delta_on = self.onset_band_kit_cal.apply_to_tf(
                p2_tf, gamma_on, beta_on, active_mask=has_kv_on
            )
            h2_onset = h2 + delta_on.to(h2.dtype)
            del delta_on
        else:
            h2_onset = h2_cls
        return _pack(h2_cls, p2_cal, h2_onset)

    def decode_event_hidden(
        self,
        q_local: torch.Tensor,
        query_rel_sec: torch.Tensor,
        mem_feats: torch.Tensor,
        mem_valid: torch.Tensor,
        mem_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
        event_mask: torch.Tensor,
        band_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Decode bar-level event hidden vectors `[B, N_ev, D]` before song context."""
        bsz, max_ev = event_mask.shape
        if max_ev == 0:
            return torch.zeros(
                (bsz, 0, int(self.cfg.d_model)), device=event_mask.device, dtype=q_local.dtype
            )

        mem_valid_sub = mem_valid
        if self.training and self.cfg.memory_dropout > 0.0:
            keep_prob = 1.0 - float(self.cfg.memory_dropout)
            keep_mask = torch.rand(mem_valid_sub.shape, device=mem_valid_sub.device) < keep_prob
            dropped = mem_valid_sub & keep_mask
            mem_valid_sub = torch.where(dropped.any(dim=1, keepdim=True), dropped, mem_valid_sub)

        safe_mem_valid = mem_valid_sub.clone()
        safe_mem_valid[:, 0] = safe_mem_valid[:, 0] | (~mem_valid_sub.any(dim=1))

        has_ev = event_mask.any(dim=1)
        safe_ev_valid = event_mask.clone()
        safe_ev_valid[:, 0] = safe_ev_valid[:, 0] | (~has_ev)

        query = (q_local + self.position(query_rel_sec, bar_duration).to(q_local.dtype)) * (
            safe_ev_valid.unsqueeze(-1).to(q_local.dtype)
        )
        m_pos = self.position(mem_rel_sec, bar_duration).to(mem_feats.dtype)
        memory = (mem_feats + m_pos) * safe_mem_valid.unsqueeze(-1).to(mem_feats.dtype)
        decoded = self.band_res_decoder(query, band_patches, memory, safe_ev_valid, ~safe_mem_valid)
        return decoded * event_mask.unsqueeze(-1).to(decoded.dtype)

    def apply_song_event_context(
        self,
        hidden: torch.Tensor,
        event_mask: torch.Tensor,
        *,
        song_ids: torch.Tensor | None = None,
        bar_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Group valid bar events by `song_ids` and run cross-bar `SongEventContext`."""
        if hidden.shape[1] == 0 or not bool(event_mask.any()):
            return hidden
        bsz, max_ev, dec_dim = hidden.shape
        sid = (
            torch.arange(bsz, device=hidden.device, dtype=torch.long)
            if song_ids is None
            else song_ids.to(device=hidden.device, dtype=torch.long)
        )
        bidx = (
            torch.arange(bsz, device=hidden.device, dtype=torch.long)
            if bar_indices is None
            else bar_indices.to(device=hidden.device, dtype=torch.long)
        )
        _, inv = torch.unique(sid, sorted=True, return_inverse=True)
        n_songs = int(inv.max().item()) + 1
        pos_flat = torch.nonzero(event_mask.reshape(-1), as_tuple=False).squeeze(-1)
        row_of_ev = pos_flat // max_ev
        song_of_ev = inv[row_of_ev]
        bar_of_ev = bidx[row_of_ev]
        counts = torch.bincount(song_of_ev, minlength=n_songs)
        m_max = int(counts.max().item())
        if m_max == 0:
            return hidden

        perm = torch.argsort(song_of_ev, stable=True)
        pos_sorted = pos_flat[perm]
        src_sorted = hidden.reshape(-1, dec_dim)[pos_sorted]
        bar_sorted = bar_of_ev[perm]
        song_sorted = song_of_ev[perm]
        offsets = torch.cumsum(counts, dim=0) - counts
        local_pos = (
            torch.arange(pos_sorted.numel(), device=hidden.device, dtype=torch.long)
            - offsets[song_sorted]
        )

        packed_x = hidden.new_zeros((n_songs, m_max, dec_dim))
        packed_bar = torch.zeros((n_songs, m_max), device=hidden.device, dtype=torch.long)
        packed_val = torch.zeros((n_songs, m_max), device=hidden.device, dtype=torch.bool)
        packed_x = packed_x.index_put((song_sorted, local_pos), src_sorted)
        packed_bar = packed_bar.index_put((song_sorted, local_pos), bar_sorted)
        packed_val = packed_val.index_put(
            (song_sorted, local_pos), torch.ones_like(local_pos, dtype=torch.bool)
        )

        ctx_out = self.song_event_ctx.forward_packed(
            packed_x, packed_bar, packed_val, song_dropout=float(self.cfg.song_event_dropout)
        )
        updated_tokens = ctx_out[song_sorted, local_pos]
        out_flat = hidden.reshape(-1, dec_dim).index_copy(0, pos_sorted, updated_tokens)
        return out_flat.reshape(bsz, max_ev, dec_dim) * event_mask.unsqueeze(-1).to(hidden.dtype)

    @torch.inference_mode()
    def decode_song_trajectory_from_hiddens(
        self,
        hiddens: Sequence[torch.Tensor],
        bar_indices: Sequence[int],
    ) -> list[np.ndarray]:
        """Run whole-song `SongEventContext` + `s59_head` across `[n_ev, D]` bar hiddens."""
        n_cands = int(self.s59_head.num_classes)
        out: list[np.ndarray] = [np.zeros((0, n_cands), dtype=np.float64) for _ in hiddens]
        non_empty = [idx for idx, h in enumerate(hiddens) if h.shape[0] > 0]
        if not non_empty:
            return out

        cat_h = torch.cat([hiddens[idx] for idx in non_empty], dim=0).unsqueeze(0)
        bar_toks: list[int] = []
        for idx in non_empty:
            bar_toks.extend([int(bar_indices[idx])] * int(hiddens[idx].shape[0]))
        bar_t = torch.tensor(bar_toks, device=cat_h.device, dtype=torch.long).unsqueeze(0)
        valid_t = torch.ones((1, cat_h.shape[1]), device=cat_h.device, dtype=torch.bool)
        cat_h = self.song_event_ctx.forward_packed(cat_h, bar_t, valid_t, song_dropout=0.0)

        u_all, p_all = self.s59_head(cat_h)
        e_all = (
            self.s59_head.candidate_energy(u_all[0], p_all[0])
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        cur = 0
        for idx in non_empty:
            nev = int(hiddens[idx].shape[0])
            out[idx] = e_all[cur : cur + nev]
            cur += nev
        return out

    def _compute_batch_kit_states(
        self,
        p2_tf: torch.Tensor,
        h2: torch.Tensor,
        coarse_lengths: torch.Tensor,
        gather_m: torch.Tensor,
        mem_valid: torch.Tensor,
        song_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, c_tf, n_bands, _ = p2_tf.shape
        flat_tf = p2_tf.reshape(bsz, c_tf * n_bands, -1)
        mem_tf = (
            torch.gather(flat_tf, 2, gather_m.unsqueeze(1).expand(-1, c_tf * n_bands, -1))
            .transpose(1, 2)
            .reshape(bsz, int(mem_valid.shape[1]), c_tf, n_bands)
            .transpose(2, 3)
            .contiguous()
        )
        c_idx = torch.arange(h2.shape[-1], device=h2.device).unsqueeze(0)
        coarse_mask = (c_idx < coarse_lengths.unsqueeze(1)).unsqueeze(1).to(h2.dtype)
        gamma, beta, has_sib = self.compute_batch_band_kit_film(mem_tf, mem_valid, song_ids)
        delta_h2, p2_cal = self.band_kit_cal.apply_to_tf_and_2d(
            p2_tf, gamma, beta, active_mask=has_sib
        )
        p2_cal = p2_cal * coarse_mask.unsqueeze(2).to(p2_cal.dtype)
        h2_cls = h2 + delta_h2.to(h2.dtype) * coarse_mask
        if bool(self.cfg.separate_onset_kit_cal):
            assert self.onset_band_kit_cal is not None
            mem_tf_on = mem_tf.detach() if bool(self.cfg.detach_onset_kit_cal) else mem_tf
            p2_tf_on = p2_tf.detach() if bool(self.cfg.detach_onset_kit_cal) else p2_tf
            gamma_on, beta_on, has_sib_on = self.compute_batch_band_kit_film(
                mem_tf_on, mem_valid, song_ids, calibrator=self.onset_band_kit_cal
            )
            delta_on = self.onset_band_kit_cal.apply_to_tf(
                p2_tf_on, gamma_on, beta_on, active_mask=has_sib_on
            )
            h2_onset = h2 + delta_on.to(h2.dtype) * coarse_mask
        else:
            h2_onset = h2_cls
        return h2_cls, p2_cal, h2_onset

    @staticmethod
    def _build_mem_gather(
        max_mem: int,
        mem_tok_offsets: torch.Tensor,
        mem_tok_lengths: torch.Tensor,
        total_t: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_idx = torch.arange(max_mem, device=device).unsqueeze(0)
        mem_valid = m_idx < mem_tok_lengths.unsqueeze(1)
        gather_m = (mem_tok_offsets.unsqueeze(1) + m_idx).clamp_max(total_t - 1)
        return mem_valid, gather_m

    def forward(
        self,
        features: torch.Tensor,
        frame_lengths: torch.Tensor,
        ctx_offsets: torch.Tensor,
        ctx_lengths: torch.Tensor,
        fine_rel_sec: torch.Tensor,
        mem_tok_offsets: torch.Tensor,
        mem_tok_lengths: torch.Tensor,
        mem_rel_sec: torch.Tensor,
        bar_duration: torch.Tensor,
        query_coarse_pos: torch.Tensor,
        query_rel_sec: torch.Tensor,
        event_mask: torch.Tensor,
        *,
        song_ids: torch.Tensor | None = None,
        bar_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run joint pass -> `(onset_logits [B, L, 4], unary [B, N, 9], pair [B, N, 29])`."""
        max_mem = int(mem_rel_sec.shape[1])
        bsz, max_ev = event_mask.shape

        if bool(self.cfg.bottleneck_kit_cal):
            p1_trunk, mask1, tmask1, p2_tf, h2 = self.encoder._run_trunk(
                features, frame_lengths, song_ids=song_ids
            )
            coarse_lengths = torch.div(frame_lengths + 1, 2, rounding_mode='floor')
            mem_valid, gather_m = self._build_mem_gather(
                max_mem, mem_tok_offsets, mem_tok_lengths, h2.shape[-1], h2.device
            )
            h2_cls, p2_cal, h2_onset = self._compute_batch_kit_states(
                p2_tf, h2, coarse_lengths, gather_m, mem_valid, song_ids
            )
            h1, b1 = self.encoder._run_fine_branch(p1_trunk, mask1, tmask1, h2_onset)
        else:
            h1, _, h2, coarse_lengths, p2_tf, b1 = self.encode(
                features, frame_lengths, song_ids=song_ids
            )

        onset_logits = self._decode_local_onset(
            h1,
            b1,
            ctx_offsets,
            ctx_lengths,
            fine_rel_sec,
            bar_duration,
            song_ids=song_ids,
            bar_indices=bar_indices,
        )
        if max_ev == 0:
            n_pairs = int(self.s59_head.num_pair_outputs)
            return (
                onset_logits,
                torch.zeros((bsz, 0, self.cfg.n_labels), device=h2.device, dtype=torch.float32),
                torch.zeros((bsz, 0, n_pairs), device=h2.device, dtype=torch.float32),
            )

        if not bool(self.cfg.bottleneck_kit_cal):
            mem_valid, gather_m = self._build_mem_gather(
                max_mem, mem_tok_offsets, mem_tok_lengths, h2.shape[-1], h2.device
            )
            h2_cls, p2_cal, _ = self._compute_batch_kit_states(
                p2_tf, h2, coarse_lengths, gather_m, mem_valid, song_ids
            )

        mem_feats = torch.gather(
            h2_cls, 2, gather_m.unsqueeze(1).expand(-1, h2_cls.shape[1], -1)
        ).transpose(1, 2)

        band_patches = sample_2d_band_patches(
            p2_cal, query_coarse_pos, coarse_lengths, self.band_res_decoder.band_offsets
        )
        q_local = linear_sample(h2_cls, query_coarse_pos, coarse_lengths).to(h2_cls.dtype)
        decoded = self.decode_event_hidden(
            q_local,
            query_rel_sec,
            mem_feats,
            mem_valid,
            mem_rel_sec,
            bar_duration,
            event_mask,
            band_patches,
        )
        decoded = self.apply_song_event_context(
            decoded, event_mask, song_ids=song_ids, bar_indices=bar_indices
        )
        u_sub, p_sub = self.s59_head(decoded)
        ev_out_mask = event_mask.unsqueeze(-1).to(torch.float32)
        return onset_logits, u_sub.float() * ev_out_mask, p_sub.float() * ev_out_mask

    def _compute_bar_spans(
        self, h1: torch.Tensor, h2: torch.Tensor, bars: Sequence[Mapping[str, Any]]
    ) -> list[tuple[int, float, float, int, int, int, int, int, int]]:
        total = int(h1.shape[-1])
        total_tok = int(h2.shape[-1])
        spans: list[tuple[int, float, float, int, int, int, int, int, int]] = []
        for idx, bar in enumerate(bars):
            s_sec = float(bar.get('start_seconds', bar.get('audio_start_seconds')))
            e_sec = float(bar.get('end_seconds', bar.get('audio_end_seconds')))
            core_s = max(0, min(total - 1, round(s_sec * FPS)))
            core_e = max(core_s + 1, min(total, round(e_sec * FPS)))
            lead_in_edge = idx == 0 and 0 < core_s <= round(0.15 * FPS)
            ctx_s = 0 if lead_in_edge else max(0, core_s - self.cfg.context_pad_frames)
            ctx_e = min(total, core_e + self.cfg.context_pad_frames)
            owner_s = (
                0
                if lead_in_edge
                else max(ctx_s, core_s - self.cfg.downbeat_shift_frames)
            )
            owner_e = min(ctx_e, max(owner_s + 1, core_e - self.cfg.downbeat_shift_frames))
            mem_lo = min(total_tok - 1, max(0, (ctx_s + 1) // 2))
            mem_hi = min(total_tok, max(mem_lo + 1, (ctx_e + 1) // 2))
            spans.append(
                (
                    idx,
                    s_sec,
                    float(e_sec - s_sec),
                    ctx_s,
                    ctx_e,
                    owner_s - ctx_s,
                    owner_e - ctx_s,
                    mem_lo,
                    mem_hi,
                )
            )
        return spans

    def _iter_song_onset_batches(
        self,
        h1: torch.Tensor,
        b1: torch.Tensor,
        spans: Sequence[tuple[int, float, float, int, int, int, int, int, int]],
        device: torch.device,
        *,
        resolved_mode: str,
    ) -> list[_SongOnsetBatch]:
        batches: list[_SongOnsetBatch] = []
        if resolved_mode == 'serial':
            for idx, s_sec, dur_val, ctx_s, ctx_e, owner_lo, owner_hi, _ml, _mh in spans:
                local_fine = h1[:, :, ctx_s:ctx_e].transpose(1, 2)
                local_bf = b1[:, :, ctx_s:ctx_e].transpose(1, 2)
                fine_rel_arr = ((np.arange(ctx_s, ctx_e, dtype=np.float64) / FPS) - s_sec).astype(
                    np.float32
                )
                fine_rel_t = torch.from_numpy(fine_rel_arr).to(device)[None]
                dur_t = torch.tensor([dur_val], device=device, dtype=torch.float32)
                batches.append(
                    (
                        [(idx, ctx_s, ctx_e, owner_lo, owner_hi)],
                        local_fine,
                        local_bf,
                        fine_rel_t,
                        dur_t,
                        None,
                        True,
                    )
                )
            return batches

        total = int(h1.shape[-1])
        d_model = int(h1.shape[1])
        b1_dim = int(b1.shape[1])
        step_f = 1.0 / FPS
        sorted_spans = sorted(spans, key=lambda sp: sp[4] - sp[3])
        max_bar_batch = 32 if device.type == 'mps' else 64
        for start in range(0, len(sorted_spans), max_bar_batch):
            batch = sorted_spans[start : start + max_bar_batch]
            bsz = len(batch)
            lengths = [sp[4] - sp[3] for sp in batch]
            min_len, max_len = min(lengths), max(lengths)
            dur_t = torch.tensor([sp[2] for sp in batch], device=device, dtype=torch.float32)
            starts_t = torch.tensor([sp[3] for sp in batch], device=device, dtype=torch.long)
            ar = torch.arange(max_len, device=device, dtype=torch.long)
            idx_flat = (starts_t[:, None] + ar[None, :]).clamp_max(total - 1).reshape(-1)
            local_fine = (
                h1[0].index_select(1, idx_flat).view(d_model, bsz, max_len).permute(1, 2, 0)
            )
            local_bf = (
                b1[0].index_select(1, idx_flat).view(b1_dim, bsz, max_len).permute(1, 2, 0)
            )
            off_t = torch.tensor(
                [sp[3] / FPS - sp[1] for sp in batch], device=device, dtype=torch.float32
            )
            fine_rel_t = off_t[:, None] + ar.float()[None, :] * step_f
            if min_len == max_len:
                ctx_valid = None
                all_valid = True
            else:
                lens_t = torch.tensor(lengths, device=device, dtype=torch.long)
                ctx_valid = ar[None, :] < lens_t[:, None]
                all_valid = False
            meta_list = [(sp[0], sp[3], sp[4], sp[5], sp[6]) for sp in batch]
            batches.append(
                (meta_list, local_fine, local_bf, fine_rel_t, dur_t, ctx_valid, all_valid)
            )
        return batches

    @torch.inference_mode()
    def compute_song_metric_field(
        self,
        h1: torch.Tensor,
        b1: torch.Tensor,
        spans: Sequence[tuple[int, float, float, int, int, int, int, int, int]],
        device: torch.device,
        *,
        bar_indices: Sequence[int] | None = None,
        resolved_mode: str = 'batched',
        precomputed_batches: Sequence[_SongOnsetBatch] | None = None,
    ) -> torch.Tensor | None:
        """Compute song-coherent phase-aligned metric grid `[N_bars, P, D_m]`."""
        if self.metric_field is None:
            return None
        n_bars = len(spans)
        if n_bars == 0:
            return torch.zeros(
                (0, self.metric_field.n_slots, self.metric_field.d_metric),
                device=device,
                dtype=h1.dtype,
            )
        bidx_seq = list(range(n_bars)) if bar_indices is None else [int(x) for x in bar_indices]
        assert len(bidx_seq) == n_bars
        batches = (
            self._iter_song_onset_batches(h1, b1, spans, device, resolved_mode=resolved_mode)
            if precomputed_batches is None
            else precomputed_batches
        )
        raw_grid: torch.Tensor | None = None
        for meta_list, local_fine, local_bf, fine_rel_t, dur_t, ctx_valid, _all_valid in batches:
            grid_sub = self.metric_field.encode_bars_to_grid(
                local_fine, local_bf, ctx_valid, fine_rel_t, dur_t
            )
            if raw_grid is None:
                raw_grid = grid_sub.new_zeros((n_bars, grid_sub.shape[1], grid_sub.shape[2]))
            idx_t = torch.tensor([m[0] for m in meta_list], device=device, dtype=torch.long)
            raw_grid.index_copy_(0, idx_t, grid_sub)
        assert raw_grid is not None
        return self.metric_field.forward_song(raw_grid, bidx_seq)

    def _decode_song_peaks(
        self,
        h1: torch.Tensor,
        b1: torch.Tensor,
        spans: list[tuple[int, float, float, int, int, int, int, int, int]],
        *,
        threshold: float,
        min_dist_frames: int,
        device: torch.device,
        resolved_mode: str,
        bar_metric: torch.Tensor | None = None,
        precomputed_batches: Sequence[_SongOnsetBatch] | None = None,
    ) -> list[list[float]]:
        n_bars = len(spans)
        onsets_per_bar: list[list[float]] = [[] for _ in range(n_bars)]
        batches = (
            self._iter_song_onset_batches(h1, b1, spans, device, resolved_mode=resolved_mode)
            if precomputed_batches is None
            else precomputed_batches
        )
        gpu_batches: list[tuple[list[tuple[int, int, int, int, int]], torch.Tensor]] = []
        for meta_list, local_fine, local_bf, fine_rel_t, dur_t, ctx_valid, all_valid in batches:
            bm_batch = (
                bar_metric.index_select(
                    0, torch.tensor([m[0] for m in meta_list], device=device, dtype=torch.long)
                )
                if bar_metric is not None
                else None
            )
            logits = self.decode_onset_bar_frames(
                local_fine,
                ctx_valid,
                fine_rel_t,
                dur_t,
                local_bf,
                all_valid=all_valid,
                bar_metric=bm_batch,
            )
            gpu_batches.append((meta_list, torch.sigmoid(logits[:, :, 0].float())))
        for meta_list, probs_gpu in gpu_batches:
            probs_batch = probs_gpu.cpu().numpy().astype(np.float64)
            for k, (idx, ctx_s, ctx_e, owner_lo, owner_hi) in enumerate(meta_list):
                ts, _ = decode_peaks_with_probs(
                    probs_batch[k, : ctx_e - ctx_s],
                    ctx_s,
                    owner_lo,
                    owner_hi,
                    threshold,
                    min_distance_frames=min_dist_frames,
                )
                onsets_per_bar[idx] = ts
        return onsets_per_bar

    def _decode_event_jobs(
        self,
        h2: torch.Tensor,
        p2_cal: torch.Tensor,
        spans: list[tuple[int, float, float, int, int, int, int, int, int]],
        onsets_per_bar: Sequence[Sequence[float]],
        device: torch.device,
        *,
        resolved_mode: str,
        bar_indices: Sequence[int],
    ) -> list[np.ndarray]:
        n_bars = len(spans)
        d_model = int(self.cfg.d_model)
        total_tok = int(h2.shape[-1])
        h2_len_t = torch.tensor([total_tok], device=device, dtype=torch.long)
        p2_len_t = torch.tensor([int(p2_cal.shape[-1])], device=device, dtype=torch.long)
        offsets = self.band_res_decoder.band_offsets
        bar_hiddens: list[torch.Tensor] = [
            torch.zeros((0, d_model), device=device, dtype=h2.dtype) for _ in range(n_bars)
        ]

        if resolved_mode == 'serial':
            for bar_idx, ts in enumerate(onsets_per_bar):
                if not ts:
                    continue
                _idx, s_sec, dur_val, _cs, _ce, _ol, _oh, mem_lo, mem_hi = spans[bar_idx]
                dur_t = torch.tensor([dur_val], device=device, dtype=torch.float32)
                ts_np = np.asarray(ts, dtype=np.float64)
                q_pos = torch.from_numpy((ts_np * FPS / 2.0).astype(np.float32)).to(device)[None]
                q_rel = torch.from_numpy((ts_np - s_sec).astype(np.float32)).to(device)[None]
                mem_feats = h2[:, :, mem_lo:mem_hi].transpose(1, 2)
                mem_rel_arr = (
                    (np.arange(mem_lo, mem_hi, dtype=np.float64) * 2.0 / FPS) - s_sec
                ).astype(np.float32)
                mem_rel_t = torch.from_numpy(mem_rel_arr).to(device)[None]
                mem_valid = torch.ones((1, mem_hi - mem_lo), device=device, dtype=torch.bool)
                ev_mask = torch.ones((1, len(ts)), device=device, dtype=torch.bool)
                band_patches = sample_2d_band_patches(p2_cal, q_pos, p2_len_t, offsets)
                q_local = linear_sample(h2, q_pos, h2_len_t).to(h2.dtype)
                bar_hiddens[bar_idx] = self.decode_event_hidden(
                    q_local, q_rel, mem_feats, mem_valid, mem_rel_t, dur_t, ev_mask, band_patches
                )[0]
            return self.decode_song_trajectory_from_hiddens(bar_hiddens, bar_indices)

        ev_buckets: dict[int, list[int]] = defaultdict(list)
        for bar_idx, ts in enumerate(onsets_per_bar):
            if ts:
                ev_buckets[(len(ts) + 3) // 4].append(bar_idx)
        if not ev_buckets:
            return self.decode_song_trajectory_from_hiddens(bar_hiddens, bar_indices)

        step_c = 2.0 / FPS
        max_ev_batch = 64
        for _bucket_id, b_indices in ev_buckets.items():
            for start in range(0, len(b_indices), max_ev_batch):
                sub = b_indices[start : start + max_ev_batch]
                bsz = len(sub)
                ev_lens = [len(onsets_per_bar[bi]) for bi in sub]
                min_ev, max_ev = min(ev_lens), max(ev_lens)
                mem_lens = [spans[bi][8] - spans[bi][7] for bi in sub]
                min_m, max_m = min(mem_lens), max(mem_lens)
                qp_np = np.zeros((bsz, max_ev), dtype=np.float32)
                qr_np = np.zeros((bsz, max_ev), dtype=np.float32)
                for k, bi in enumerate(sub):
                    ts_arr = np.asarray(onsets_per_bar[bi], dtype=np.float64)
                    n_ev_k = len(ts_arr)
                    qp_np[k, :n_ev_k] = (ts_arr * FPS / 2.0).astype(np.float32)
                    qr_np[k, :n_ev_k] = (ts_arr - spans[bi][1]).astype(np.float32)
                dur_t = torch.tensor(
                    [spans[bi][2] for bi in sub], device=device, dtype=torch.float32
                )
                qp_t = torch.from_numpy(qp_np).to(device)
                qr_t = torch.from_numpy(qr_np).to(device)
                band_patches = sample_2d_band_patches(p2_cal, qp_t, p2_len_t, offsets)
                q_local = (
                    linear_sample(h2, qp_t.reshape(1, -1), h2_len_t)
                    .to(h2.dtype)
                    .reshape(bsz, max_ev, d_model)
                )

                mstarts = torch.tensor(
                    [spans[bi][7] for bi in sub], device=device, dtype=torch.long
                )
                mar = torch.arange(max_m, device=device, dtype=torch.long)
                midx = (mstarts[:, None] + mar[None, :]).clamp_max(total_tok - 1)
                mem_feats = (
                    h2[0]
                    .index_select(1, midx.reshape(-1))
                    .view(d_model, bsz, max_m)
                    .permute(1, 2, 0)
                )
                moff = torch.tensor(
                    [spans[bi][7] * 2.0 / FPS - spans[bi][1] for bi in sub],
                    device=device,
                    dtype=torch.float32,
                )
                mem_rel_t = moff[:, None] + mar.float()[None, :] * step_c
                if min_m == max_m:
                    mem_valid = torch.ones((bsz, max_m), device=device, dtype=torch.bool)
                else:
                    mem_lens_t = torch.tensor(mem_lens, device=device, dtype=torch.long)
                    mem_valid = mar[None, :] < mem_lens_t[:, None]
                if min_ev == max_ev:
                    ev_mask = torch.ones((bsz, max_ev), device=device, dtype=torch.bool)
                else:
                    ev_lens_t = torch.tensor(ev_lens, device=device, dtype=torch.long)
                    ev_ar = torch.arange(max_ev, device=device, dtype=torch.long)
                    ev_mask = ev_ar[None, :] < ev_lens_t[:, None]

                hid_sub = self.decode_event_hidden(
                    q_local, qr_t, mem_feats, mem_valid, mem_rel_t, dur_t, ev_mask, band_patches
                )
                for k, bar_idx in enumerate(sub):
                    bar_hiddens[bar_idx] = hid_sub[k, : ev_lens[k]]

        return self.decode_song_trajectory_from_hiddens(bar_hiddens, bar_indices)

    @torch.inference_mode()
    def infer_song_bars(
        self,
        h1: torch.Tensor,
        h2: torch.Tensor,
        p2_tf: torch.Tensor,
        b1: torch.Tensor,
        bars: Sequence[Mapping[str, Any]],
        device: torch.device,
        *,
        threshold: float,
        min_dist_frames: int = 4,
        batch_mode: str = 'auto',
        use_kit_memory: bool = True,
    ) -> tuple[list[list[float]], list[np.ndarray]]:
        """Run bar onset detection and whole-song S59 classification across all bars."""
        if batch_mode not in ('auto', 'batched', 'serial'):
            raise ValueError(f'Unsupported batch_mode {batch_mode!r}')
        if len(bars) == 0:
            return [], []

        spans = self._compute_bar_spans(h1, h2, bars)
        bar_indices = [int(b.get('bar_index', idx)) for idx, b in enumerate(bars)]
        resolved = (
            ('batched' if device.type in ('cuda', 'mps') else 'serial')
            if batch_mode == 'auto'
            else batch_mode
        )
        h2_cls, p2_cal, h2_onset = self.prepare_song_kit_state(
            h2, spans, p2_tf, use_kit_memory=use_kit_memory, return_h2_onset=True
        )
        if device.type == 'mps':
            torch.mps.empty_cache()
        h1_use = self.finish_song_fine(h1, h2_onset)
        del h2_onset
        onset_batches = self._iter_song_onset_batches(
            h1_use, b1, spans, device, resolved_mode=resolved
        )
        song_metric = self.compute_song_metric_field(
            h1_use,
            b1,
            spans,
            device,
            bar_indices=bar_indices,
            resolved_mode=resolved,
            precomputed_batches=onset_batches,
        )
        onsets_per_bar = self._decode_song_peaks(
            h1_use,
            b1,
            spans,
            threshold=threshold,
            min_dist_frames=min_dist_frames,
            device=device,
            resolved_mode=resolved,
            bar_metric=song_metric,
            precomputed_batches=onset_batches,
        )
        del onset_batches, h1_use, song_metric
        if device.type == 'mps':
            torch.mps.empty_cache()
        energies_per_bar = self._decode_event_jobs(
            h2_cls,
            p2_cal,
            spans,
            onsets_per_bar,
            device,
            resolved_mode=resolved,
            bar_indices=bar_indices,
        )
        del h2_cls, p2_cal
        return onsets_per_bar, energies_per_bar


@torch.inference_mode()
def encode_song_chunked(
    model: DrumUNet,
    feature: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    chunk: int = 4096,
    halo: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode whole-song `[3, 128, T]` features into `(h1_or_e1, h2, p2_tf, b1)`."""
    if chunk % 2 or halo % 2:
        raise ValueError(f'chunk ({chunk}) and halo ({halo}) must be even')

    use_trunk_split = bool(model.cfg.bottleneck_kit_cal)
    if isinstance(feature, torch.Tensor):
        feat4d = feature[None] if feature.ndim == 3 else feature
        if feat4d.ndim != 4:
            raise ValueError(f'Expected [C, F, T] or [B, C, F, T] tensor, got {feature.shape}')
        if feat4d.device != device:
            feat4d = feat4d.to(device)
        target_dtype = model.encoder.stem_conv.weight.dtype
        if feat4d.dtype != target_dtype:
            feat4d = feat4d.to(dtype=target_dtype)
        total = int(feat4d.shape[3])
        if chunk >= total:
            return (
                model.encode_trunk_unpadded(feat4d)
                if use_trunk_split
                else model.encode_unpadded(feat4d)
            )
        src_is_tensor = True
    elif device.type in ('cuda', 'mps'):
        feat4d = torch.from_numpy(np.ascontiguousarray(feature[None])).to(device)
        return encode_song_chunked(model, feat4d, device, chunk=chunk, halo=halo)
    else:
        total = int(feature.shape[2])
        src_is_tensor = False

    h1_out: torch.Tensor | None = None
    h2_out: torch.Tensor | None = None
    tf_out: torch.Tensor | None = None
    b1_out: torch.Tensor | None = None
    total_c = (total + 1) // 2
    for core_start in range(0, total, chunk):
        core_end = min(total, core_start + chunk)
        start = max(0, core_start - halo)
        end = min(total, core_end + halo)
        x_chunk = (
            feat4d[:, :, :, start:end]
            if src_is_tensor
            else torch.from_numpy(np.ascontiguousarray(feature[:, :, start:end][None])).to(device)
        )
        h1, h2, p2_tf, b1 = (
            model.encode_trunk_unpadded(x_chunk)
            if use_trunk_split
            else model.encode_unpadded(x_chunk)
        )

        lo1 = core_start - start
        n1 = core_end - core_start
        lo2 = lo1 // 2
        c2_start = core_start // 2
        c2_end = (core_end + 1) // 2
        n2 = c2_end - c2_start
        if h1_out is None:
            h1_out = h1.new_empty((h1.shape[0], h1.shape[1], total))
            h2_out = h2.new_empty((h2.shape[0], h2.shape[1], total_c))
            tf_out = p2_tf.new_empty((p2_tf.shape[0], p2_tf.shape[1], p2_tf.shape[2], total_c))
            b1_out = b1.new_empty((b1.shape[0], b1.shape[1], total))
        assert (
            h1_out is not None
            and h2_out is not None
            and tf_out is not None
            and b1_out is not None
        )
        h1_out[:, :, core_start:core_end] = h1[:, :, lo1 : lo1 + n1]
        h2_out[:, :, c2_start:c2_end] = h2[:, :, lo2 : lo2 + n2]
        tf_out[:, :, :, c2_start:c2_end] = p2_tf[:, :, :, lo2 : lo2 + n2]
        b1_out[:, :, core_start:core_end] = b1[:, :, lo1 : lo1 + n1]
        del x_chunk, h1, h2, p2_tf, b1

    assert (
        h1_out is not None
        and h2_out is not None
        and tf_out is not None
        and b1_out is not None
    )
    return h1_out, h2_out, tf_out, b1_out


def decode_peaks_with_probs(
    probs: np.ndarray,
    ctx_start: int,
    owner_lo: int,
    owner_hi: int,
    threshold: float,
    *,
    min_distance_frames: int = 4,
    parabolic: bool = True,
) -> tuple[list[float], list[float]]:
    """Local-max + greedy NMS + 3-point parabolic refinement -> `(times, peak_probs)`."""
    arr = np.asarray(probs, dtype=np.float64)
    n = len(arr)
    lo = max(0, int(owner_lo))
    hi = min(n, int(owner_hi))
    if n == 0 or hi <= lo:
        return [], []

    cand_idxs = np.flatnonzero(arr[lo:hi] >= threshold) + lo
    peaks: list[int] = []
    for i_np in cand_idxs:
        i = int(i_np)
        p = float(arr[i])
        left_ok = i == 0 or p >= float(arr[i - 1])
        right_ok = i == n - 1 or p > float(arr[i + 1])
        if left_ok and right_ok:
            peaks.append(i)
    if not peaks:
        return [], []

    peaks.sort(key=lambda idx: (-float(arr[idx]), idx))
    selected: list[int] = []
    for idx in peaks:
        if all(abs(idx - kept) >= min_distance_frames for kept in selected):
            selected.append(idx)
    selected.sort()

    times: list[float] = []
    peak_probs: list[float] = []
    for i in selected:
        delta = 0.0
        if parabolic and 0 < i < n - 1:
            denom = float(arr[i - 1] - 2.0 * arr[i] + arr[i + 1])
            if denom < -1e-7:
                raw_d = 0.5 * float(arr[i - 1] - arr[i + 1]) / denom
                delta = max(-0.5, min(0.5, raw_d))
        times.append(float((ctx_start + i + delta) / FPS))
        peak_probs.append(float(arr[i]))
    return times, peak_probs


def decode_peaks_from_probs(
    probs: np.ndarray,
    ctx_start: int,
    owner_lo: int,
    owner_hi: int,
    threshold: float,
    *,
    min_distance_frames: int = 4,
    parabolic: bool = True,
) -> list[float]:
    """Local-max + greedy NMS + 3-point parabolic sub-frame refinement within owned bar span."""
    times, _ = decode_peaks_with_probs(
        probs,
        ctx_start,
        owner_lo,
        owner_hi,
        threshold,
        min_distance_frames=min_distance_frames,
        parabolic=parabolic,
    )
    return times


def load_drumunet_checkpoint(
    ckpt_path: Path | str, device: torch.device
) -> tuple[DrumUNet, dict[str, Any]]:
    """Load a `DrumUNet` checkpoint onto `device` in eval mode."""
    ck = torch.load(Path(ckpt_path), map_location='cpu', weights_only=False)
    cfg = DrumUNetConfig(**ck['model_config'])
    cands = np.asarray(ck['candidates'], dtype=np.uint8)
    model = DrumUNet(cfg, cands).to(device).eval()
    model.load_state_dict(ck['model_state_dict'], strict=True)
    return model, ck
