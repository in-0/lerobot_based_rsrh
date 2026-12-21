from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("qwen35_action")
@dataclass
class Qwen35ActionConfig(PreTrainedConfig):
    """Qwen3.5-4B with a StarVLA-OFT action head.

    The instruction is extended with ``chunk_size`` copies of ``action_token``.
    An MLP reads the hidden state at those positions and regresses the action
    chunk with L1. Geometry, affordance, and goal heads are not built.

    The pretrained Qwen3.5 backbone and the randomly initialized action head use
    separate learning rates: ``optimizer_lr_backbone`` and ``optimizer_lr``.
    """

    n_obs_steps: int = 1
    chunk_size: int = 16
    n_action_steps: int = 16
    max_state_dim: int = 8
    max_action_dim: int = 7

    vlm_model_name: str = "/ckpts/Qwen3.5-4B"
    freeze_backbone: bool = False
    gradient_checkpointing: bool = False
    action_token: str = "<|quad_start|>"
    tokenizer_max_length: int = 256

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    optimizer_lr: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    optimizer_grad_clip_norm: float = 10.0
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 1e-5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot exceed chunk_size ({self.chunk_size})."
            )

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("qwen35_action expects at least one visual input feature.")
        if self.robot_state_feature is None:
            raise ValueError("qwen35_action expects an observation.state feature.")
        if self.action_feature is None:
            raise ValueError("qwen35_action expects an action output feature.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
