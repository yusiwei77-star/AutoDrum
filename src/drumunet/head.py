"""Structured S59 unary + pairwise co-occurrence energy head."""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn as nn


def build_pair_incidence(candidates: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build `[S, P]` binary matrix of instrument pairs active in the S59 candidate vocabulary."""
    n_labels = candidates.shape[1]
    pairs: list[tuple[int, int]] = []
    cols: list[np.ndarray] = []
    for i, j in itertools.combinations(range(n_labels), 2):
        col = candidates[:, i] & candidates[:, j]
        if np.any(col):
            pairs.append((i, j))
            cols.append(col)
    return np.stack(cols, axis=1).astype(np.float32), pairs


class StructuredS59EnergyHead(nn.Module):
    """Unary + pairwise structured energy head over the 59 canonical drum chords."""

    def __init__(
        self,
        d_model: int,
        candidates: np.ndarray,
        *,
        dropout: float,
        mlp_hidden: int = 256,
    ) -> None:
        super().__init__()
        candidates_arr = np.asarray(candidates, dtype=np.float32)
        pair_inc_arr, active_pairs = build_pair_incidence(np.asarray(candidates, dtype=np.uint8))
        self.register_buffer('candidates', torch.from_numpy(candidates_arr))
        self.register_buffer('pair_incidence', torch.from_numpy(pair_inc_arr))
        self.active_pairs = active_pairs
        self.mlp_hidden = int(mlp_hidden)

        if self.mlp_hidden > 0:
            self.pre_mlp: nn.Module | None = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, self.mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.mlp_hidden, d_model),
                nn.Dropout(dropout),
            )
        else:
            self.pre_mlp = None

        n_labels = candidates_arr.shape[1]
        n_pairs = pair_inc_arr.shape[1]
        self.unary = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_labels))
        self.pair_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_pairs))
        self.pair_bias = nn.Parameter(torch.zeros(n_pairs))
        self.reset_special_parameters()

    @property
    def num_classes(self) -> int:
        return int(self.candidates.shape[0])

    @property
    def num_pair_outputs(self) -> int:
        return len(self.active_pairs)

    def reset_special_parameters(self) -> None:
        linear = self.pair_head[1]
        assert isinstance(linear, nn.Linear)
        nn.init.zeros_(linear.weight)
        nn.init.zeros_(linear.bias)
        nn.init.zeros_(self.pair_bias)
        if self.pre_mlp is not None:
            out_lin = self.pre_mlp[4]
            assert isinstance(out_lin, nn.Linear)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pre_mlp is not None:
            h = h + self.pre_mlp(h)
        unary = self.unary(h)
        pair = self.pair_head(h) + self.pair_bias.to(h.dtype)
        return unary, pair

    def candidate_energy(
        self, unary_logits: torch.Tensor, pair_logits: torch.Tensor | None
    ) -> torch.Tensor:
        """Compute exact linear+pairwise log-unnormalized energies across S59 candidates."""
        energy = unary_logits.float() @ self.candidates.float().T
        if pair_logits is not None:
            energy = energy + pair_logits.float() @ self.pair_incidence.float().T
        return energy
