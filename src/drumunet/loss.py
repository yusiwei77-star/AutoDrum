"""Joint probabilistic multi-task objective for DrumUNet."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import DrumUNet


def support_indices(truth_vectors: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Return index in `[0, S59)` for each multi-hot label vector, or `-1` if outside support."""
    eq = (truth_vectors.unsqueeze(1) == candidates.unsqueeze(0)).all(dim=-1)
    has = eq.any(dim=1)
    idx = eq.long().argmax(dim=1)
    return torch.where(has, idx, torch.full_like(idx, -1))


def joint_probabilistic_loss(
    model: DrumUNet,
    onset_logits: torch.Tensor,
    onset_targets: torch.Tensor,
    owner_mask: torch.Tensor,
    unary: torch.Tensor,
    pair: torch.Tensor,
    truth: torch.Tensor,
    event_mask: torch.Tensor,
    *,
    onset_loss_weight: float = 2.5,
    group_onset_targets: torch.Tensor | None = None,
    group_onset_loss_weight: float = 0.5,
    label_smoothing: float = 0.05,
    marginal_bce_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute union/group onset BCE + S59 factorized NLL + optional marginal BCE."""
    union_bce = F.binary_cross_entropy_with_logits(
        onset_logits[:, :, 0].float(), onset_targets[:, :, 0].float(), reduction='none'
    )
    onset_loss = union_bce[owner_mask].mean()
    if group_onset_targets is not None and float(group_onset_loss_weight) > 0.0:
        grp_bce = F.binary_cross_entropy_with_logits(
            onset_logits[:, :, 1:4].float(), group_onset_targets.float(), reduction='none'
        )
        grp_loss = grp_bce[owner_mask].mean()
        onset_total = (
            float(onset_loss_weight) * onset_loss + float(group_onset_loss_weight) * grp_loss
        )
    else:
        onset_total = float(onset_loss_weight) * onset_loss

    if event_mask.any():
        t32 = truth[event_mask].float()
        target = support_indices(t32, model.s59_head.candidates)
        valid = target >= 0
        if torch.any(valid):
            u_valid = unary[event_mask][valid].float()
            p_valid = pair[event_mask][valid].float()
            energy = model.s59_head.candidate_energy(u_valid, p_valid)
            cls_loss = F.cross_entropy(
                energy, target[valid], label_smoothing=float(label_smoothing)
            )
            if float(marginal_bce_weight) > 0.0:
                probs = torch.softmax(energy, dim=-1)
                p_marg = (probs @ model.s59_head.candidates.float()).clamp(1e-6, 1.0 - 1e-6)
                marg_bce = F.binary_cross_entropy(p_marg, t32[valid])
                cls_loss = cls_loss + float(marginal_bce_weight) * marg_bce
        else:
            cls_loss = onset_logits.float().sum() * 0.0
    else:
        cls_loss = onset_logits.float().sum() * 0.0

    total = onset_total + cls_loss
    return total, onset_loss.detach(), cls_loss.detach()
