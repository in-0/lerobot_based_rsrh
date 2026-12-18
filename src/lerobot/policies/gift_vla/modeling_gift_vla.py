"""GIFT-VLA policy: Qwen3.5-4B hidden states, three auxiliary heads, BridgeAttention actions.

No-injection: affordance and goal token positions are removed from the action
context. Their losses still backpropagate into the shared VLM features.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from lerobot.policies.gift_vla.configuration_gift_vla import GiftVLAConfig
from lerobot.policies.gift_vla.heads import AffordanceHead, BridgeActionHead, GeometryHead, GoalHead
from lerobot.policies.gift_vla.losses import action_l1, affordance_loss, geometry_loss, goal_loss


class GiftVLAPolicy(nn.Module):
    def __init__(self, config: GiftVLAConfig) -> None:
        super().__init__()
        self.config = config
        self.vlm, hidden = self._load_vlm(config.vlm_model_name)
        if config.freeze_backbone:
            for param in self.vlm.parameters():
                param.requires_grad = False

        self.goal_embed = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.affordance_embed = nn.Parameter(torch.randn(1, config.n_affordance_slots, hidden) * 0.02)
        self.action_query_embed = nn.Parameter(torch.randn(1, config.chunk_size, hidden) * 0.02)
        self.state_proj = nn.Sequential(nn.Linear(config.max_state_dim, hidden), nn.LayerNorm(hidden))

        self.geometry_head = GeometryHead(hidden, config.vggt_dim, config.dropout)
        self.affordance_head = AffordanceHead(hidden, config.affordance_dim, config.dropout)
        self.goal_head = GoalHead(hidden, config.n_heads, config.goal_grid, config.dropout)
        self.action_head = BridgeActionHead(
            hidden,
            config.n_bridge_layers,
            config.n_heads,
            config.chunk_size,
            config.max_action_dim,
            config.dropout,
        )

    @staticmethod
    def _load_vlm(model_name: str) -> tuple[nn.Module, int]:
        from transformers import AutoModelForImageTextToText

        vlm = AutoModelForImageTextToText.from_pretrained(model_name, trust_remote_code=True)
        hidden = int(getattr(vlm.config, "hidden_size", 0) or vlm.config.text_config.hidden_size)
        return vlm, hidden

    def _append_queries(self, inputs_embeds: torch.Tensor) -> tuple[torch.Tensor, int]:
        batch = inputs_embeds.shape[0]
        extra = torch.cat(
            [
                self.goal_embed.expand(batch, -1, -1),
                self.affordance_embed.expand(batch, -1, -1),
                self.action_query_embed.expand(batch, -1, -1),
            ],
            dim=1,
        )
        return torch.cat([inputs_embeds, extra.to(inputs_embeds.dtype)], dim=1), extra.shape[1]

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """``batch`` keys: ``inputs_embeds``, ``attention_mask``, ``visual_token_mask``, ``state``.

        Optional training targets: ``action``, ``action_pad``, ``vggt``, ``affordance``,
        ``affordance_valid``, ``goal_mask``. ``visual_token_mask`` is 1 on image tokens
        of the original (pre-query) sequence.
        """
        cfg = self.config
        embeds, n_extra = self._append_queries(batch["inputs_embeds"])
        attn = batch["attention_mask"]
        extra_attn = torch.ones(attn.shape[0], n_extra, device=attn.device, dtype=attn.dtype)
        attn = torch.cat([attn, extra_attn], dim=1)

        outputs = self.vlm(
            inputs_embeds=embeds,
            attention_mask=attn,
            output_hidden_states=True,
            return_dict=True,
        )
        shallow = outputs.hidden_states[cfg.geometry_layer_index]
        final = outputs.hidden_states[-1]
        n_prefix = embeds.shape[1] - n_extra
        k = cfg.n_affordance_slots
        visual_mask = batch["visual_token_mask"]
        visual_final, visual_shallow_dense = _pack_visual(
            final[:, :n_prefix], shallow[:, :n_prefix], visual_mask
        )

        pred_dir, pred_scale = self.geometry_head(visual_shallow_dense)
        goal_h = final[:, n_prefix : n_prefix + 1]
        aff_h = final[:, n_prefix + 1 : n_prefix + 1 + k]
        affordance = self.affordance_head(aff_h)
        goal_logits = self.goal_head(goal_h, visual_final)

        state = self.state_proj(batch["state"]).unsqueeze(1)
        context = torch.cat([final[:, :n_prefix], state], dim=1)
        actions = self.action_head(context)

        loss = actions.new_zeros(())
        parts: dict[str, torch.Tensor] = {"actions": actions}
        if "action" in batch:
            parts["loss_action"] = action_l1(actions, batch["action"], batch.get("action_pad"))
            loss = loss + parts["loss_action"]
        if "vggt" in batch:
            parts["loss_geo"] = geometry_loss(
                pred_dir, pred_scale, batch["vggt"], cfg.lambda_ang, cfg.lambda_scale
            )
            loss = loss + parts["loss_geo"]
        if "affordance" in batch:
            parts["loss_aff"] = cfg.lambda_aff * affordance_loss(
                affordance, batch["affordance"], batch["affordance_valid"]
            )
            loss = loss + parts["loss_aff"]
        if "goal_mask" in batch:
            parts["loss_goal"] = goal_loss(goal_logits, batch["goal_mask"], cfg.lambda_bce, cfg.lambda_dice)
            loss = loss + parts["loss_goal"]
        parts["loss"] = loss
        return parts


def _pack_visual(final: torch.Tensor, shallow: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep a rectangular (B, N, D) visual tensor by gathering the first N visual tokens."""
    counts = mask.sum(dim=1)
    n = int(counts.min().item())
    if n == 0:
        raise ValueError("visual_token_mask selects no tokens")
    idx = mask.float().argsort(dim=1, descending=True)[:, :n]
    gather = idx.unsqueeze(-1).expand(-1, -1, final.shape[-1])
    return final.gather(1, gather), shallow.gather(1, gather)
