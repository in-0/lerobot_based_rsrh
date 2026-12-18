"""GIFT training objectives. Equations follow the paper's no-injection GIFT-VLA."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def geometry_loss(
    pred_dir: torch.Tensor,
    pred_log_scale: torch.Tensor,
    teacher: torch.Tensor,
    lambda_ang: float,
    lambda_scale: float,
) -> torch.Tensor:
    """``pred_dir`` and ``teacher`` are (B, N, Dg). ``pred_log_scale`` is (B, N)."""
    teacher_dir = _unit(teacher)
    pred_unit = _unit(pred_dir)
    lang = (1.0 - (pred_unit * teacher_dir).sum(dim=-1)).mean()
    teacher_scale = torch.log1p(teacher.norm(dim=-1))
    lscale = F.mse_loss(pred_log_scale, teacher_scale)
    return lambda_ang * lang + lambda_scale * lscale


def smooth_l1_mean(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred, target, beta=1.0, reduction="none").mean(dim=-1)


def affordance_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``valid`` is (B, K) in {0, 1}. At least one slot per sample is assumed valid."""
    per_slot = smooth_l1_mean(pred, target)
    return (per_slot * valid).sum() / valid.sum().clamp_min(1.0)


def goal_loss(logits: torch.Tensor, target: torch.Tensor, lambda_bce: float, lambda_dice: float) -> torch.Tensor:
    """``logits`` and ``target`` are (B, H, W). ``target`` is in {0, 1}."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = logits.sigmoid()
    dims = (1, 2)
    inter = (prob * target).sum(dim=dims)
    dice = (2 * inter + 1e-6) / (prob.sum(dim=dims) + target.sum(dim=dims) + 1e-6)
    return lambda_bce * bce + lambda_dice * (1.0 - dice.mean())


def action_l1(pred: torch.Tensor, target: torch.Tensor, pad: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. (16): mean L1 over the action chunk. ``pad`` is 1 where the step is valid."""
    err = (pred - target).abs().mean(dim=-1)
    if pad is None:
        return err.mean()
    return (err * pad).sum() / pad.sum().clamp_min(1.0)
