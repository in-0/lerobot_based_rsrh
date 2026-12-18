from __future__ import annotations

import torch

from lerobot.policies.gift_vla.configuration_gift_vla import GiftVLAConfig
from lerobot.policies.gift_vla.modeling_gift_vla import GiftVLAPolicy


def load_policy(model_name: str, checkpoint: str | None, device: str) -> GiftVLAPolicy:
    policy = GiftVLAPolicy(GiftVLAConfig(vlm_model_name=model_name))
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(state)
    return policy.to(device).eval()
