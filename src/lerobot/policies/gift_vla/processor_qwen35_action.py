from typing import Any

import torch

from lerobot.policies.gift_vla.configuration_qwen35_action import Qwen4ActionConfig
from lerobot.processor import PolicyAction, PolicyProcessorPipeline, make_default_pre_post_processors


def make_qwen4_action_pre_post_processors(
    config: Qwen4ActionConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    return make_default_pre_post_processors(config=config, dataset_stats=dataset_stats)
