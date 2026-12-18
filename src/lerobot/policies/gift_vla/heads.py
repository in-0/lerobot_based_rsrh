"""Auxiliary decoders and the BridgeAttention action head for GIFT-VLA."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GeometryHead(nn.Module):
    """Project each shallow visual token to a VGGT direction and a log-scale."""

    def __init__(self, in_dim: int, vggt_dim: int, dropout: float) -> None:
        super().__init__()
        self.direction = MLP(in_dim, in_dim, vggt_dim, dropout)
        self.scale = MLP(in_dim, in_dim, 1, dropout)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        direction = self.direction(tokens)
        log_scale = self.scale(tokens).squeeze(-1)
        return direction, log_scale


class AffordanceHead(nn.Module):
    """Decode each affordance-token hidden state into a 20-D interaction target."""

    def __init__(self, in_dim: int, affordance_dim: int, dropout: float) -> None:
        super().__init__()
        self.decoder = MLP(in_dim, in_dim, affordance_dim, dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(tokens)


class GoalHead(nn.Module):
    """Cross-attend the goal token to visual tokens and emit a low-res mask logit."""

    def __init__(self, dim: int, n_heads: int, grid: int, dropout: float) -> None:
        super().__init__()
        self.grid = grid
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.q_ln = nn.LayerNorm(dim)
        self.kv_ln = nn.LayerNorm(dim)
        self.token_logit = nn.Linear(dim, 1)

    def forward(self, goal: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        # goal: (B, 1, D), visual: (B, N, D)
        out, _ = self.attn(self.q_ln(goal), self.kv_ln(visual), self.kv_ln(visual))
        mixed = visual + out
        logits = self.token_logit(mixed).squeeze(-1)
        side = int(logits.shape[-1] ** 0.5)
        if side * side != logits.shape[-1]:
            logits = torch.nn.functional.interpolate(
                logits[:, None, :], size=self.grid * self.grid, mode="linear", align_corners=False
            ).squeeze(1)
            side = self.grid
        return logits.view(logits.shape[0], side, side)


class BridgeBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.q_ln = nn.LayerNorm(dim)
        self.kv_ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ff_ln = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, latents: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.q_ln(latents), self.kv_ln(context), self.kv_ln(context))
        latents = latents + attn_out
        latents = latents + self.ff(self.ff_ln(latents))
        return latents


class BridgeActionHead(nn.Module):
    """Refine learned action latents against VLM context, then map to an action chunk.

    ``context`` must already exclude affordance and goal tokens (no-injection).
    Proprioception is concatenated onto that context by the caller.
    """

    def __init__(self, dim: int, n_layers: int, n_heads: int, chunk_size: int, action_dim: int, dropout: float) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, chunk_size, dim) * 0.02)
        self.blocks = nn.ModuleList(BridgeBlock(dim, n_heads, dropout) for _ in range(n_layers))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        latents = self.latents.expand(context.shape[0], -1, -1)
        for block in self.blocks:
            latents = block(latents, context)
        return self.out(latents)
