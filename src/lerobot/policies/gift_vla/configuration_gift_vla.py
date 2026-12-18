from dataclasses import dataclass


@dataclass
class GiftVLAConfig:
    """GIFT-VLA, no-injection variant, on a Qwen3.5-4B backbone.

    The paper builds this on StarVLA-OFT with Qwen3-VL-4B-Instruct. Here the
    same action formulation uses ``vlm_model_name``. Geometry, affordance, and
    goal heads supervise intermediate visual tokens. Their outputs are not fed
    to the action head.
    """

    vlm_model_name: str = "/ckpts/Qwen3.5-4B"
    chunk_size: int = 16
    max_action_dim: int = 7
    max_state_dim: int = 8
    n_affordance_slots: int = 4
    affordance_dim: int = 20
    vggt_dim: int = 1024
    goal_grid: int = 16
    geometry_layer_index: int = 8
    n_bridge_layers: int = 4
    n_heads: int = 8
    dropout: float = 0.1
    freeze_backbone: bool = False
    lambda_ang: float = 0.2
    lambda_scale: float = 0.05
    lambda_aff: float = 1.0
    lambda_bce: float = 1.0
    lambda_dice: float = 1.0
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-6
