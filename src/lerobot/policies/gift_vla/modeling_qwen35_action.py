"""Qwen3.5-4B action policy in the StarVLA-OFT layout.

The VLM consumes multi-view images and an instruction that ends with one action
placeholder token per future step. An MLP maps those token hidden states to a
continuous action chunk. The loss is masked L1.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from lerobot.policies.gift_vla.configuration_qwen35_action import Qwen35ActionConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

logger = logging.getLogger(__name__)


class MLPActionHead(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def predict_action(self, queries: Tensor) -> Tensor:
        return self.net(queries)


def _checkpoint_forward(module: nn.Module, forward: Callable) -> Callable:
    """Recompute ``forward`` during backward instead of storing its activations."""

    def wrapped(*args, **kwargs):
        if module.training and torch.is_grad_enabled():
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)
        return forward(*args, **kwargs)

    return wrapped


def enable_qwen35_gradient_checkpointing(vlm: nn.Module) -> None:
    """Checkpoint Qwen3.5 vision blocks and decoder layers.

    The installed Qwen3.5 modeling code sets the Hugging Face checkpointing flags
    but does not recompute layer activations, so each block is wrapped directly.
    """
    vlm.config.use_cache = False
    if hasattr(vlm.config, "text_config"):
        vlm.config.text_config.use_cache = False

    wrapped = 0
    for module in vlm.modules():
        if module.__class__.__name__ not in {"Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"}:
            continue
        if getattr(module, "_lerobot_gc_wrapped", False):
            continue
        module.forward = _checkpoint_forward(module, module.forward)
        module._lerobot_gc_wrapped = True
        wrapped += 1
    if wrapped == 0:
        raise RuntimeError("No Qwen3.5 decoder or vision blocks were found for gradient checkpointing.")
    logger.info("Enabled gradient checkpointing on %d Qwen3.5 blocks.", wrapped)


class Qwen35ActionPolicy(PreTrainedPolicy):
    config_class = Qwen35ActionConfig
    name = "qwen35_action"
    supports_gradient_checkpointing = True
    _fsdp_wrap_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]

    def __init__(self, config: Qwen35ActionConfig, dataset_stats=None, dataset_meta=None, **kwargs) -> None:
        super().__init__(config)
        self.config = config
        self.dataset_stats = dataset_stats
        self.dataset_meta = dataset_meta
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(config.vlm_model_name, trust_remote_code=True)
        self.vlm = AutoModelForImageTextToText.from_pretrained(config.vlm_model_name, trust_remote_code=True)
        if config.freeze_backbone:
            for param in self.vlm.parameters():
                param.requires_grad = False
        if config.gradient_checkpointing:
            enable_qwen35_gradient_checkpointing(self.vlm)
        hidden = int(getattr(self.vlm.config, "hidden_size", 0) or self.vlm.config.text_config.hidden_size)
        token_ids = self.processor.tokenizer(config.action_token, add_special_tokens=False)["input_ids"]
        if len(token_ids) != 1:
            raise ValueError(
                f"action_token {config.action_token!r} tokenizes to {token_ids}, expected a single id."
            )
        self.action_token_id = int(token_ids[0])
        self.action_head = MLPActionHead(hidden, config.max_action_dim)
        self._action_queue: deque[Tensor] = deque()

    def get_optim_params(self) -> list[dict]:
        head_params = [
            p for name, p in self.named_parameters() if p.requires_grad and not name.startswith("vlm.")
        ]
        backbone_params = [p for p in self.vlm.parameters() if p.requires_grad]
        param_groups: list[dict] = [{"params": head_params, "name": "action_head"}]
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": self.config.optimizer_lr_backbone,
                    "name": "backbone",
                }
            )
        return param_groups

    def reset(self) -> None:
        self._action_queue.clear()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        pred = self._predict(batch)
        target = batch[ACTION][:, -self.config.chunk_size :]
        if target.shape[-1] < pred.shape[-1]:
            pad = pred.new_zeros(target.shape[0], target.shape[1], pred.shape[-1] - target.shape[-1])
            target = torch.cat([target, pad], dim=-1)
        target = target[..., : pred.shape[-1]]
        mask = None
        if "action_is_pad" in batch:
            valid = ~batch["action_is_pad"][:, -self.config.chunk_size :].bool()
            valid = valid.to(dtype=pred.dtype)
            mask = valid.unsqueeze(-1).expand_as(pred)
        loss = _masked_l1(pred, target, mask)
        return loss, {"loss_action": float(loss.detach())}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        self.eval()
        return self._predict(batch)

    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, **kwargs)[0]
            self._action_queue.extend(chunk[: self.config.n_action_steps])
        return self._action_queue.popleft().unsqueeze(0)

    def _predict(self, batch: dict[str, Tensor]) -> Tensor:
        device = batch[OBS_STATE].device
        inputs = self._build_inputs(batch)
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        outputs = self.vlm(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False if self.config.gradient_checkpointing else None,
        )
        queries = _gather_action_tokens(
            outputs.hidden_states[-1], inputs["input_ids"], self.action_token_id, self.config.chunk_size
        )
        return self.action_head.predict_action(queries.float())

    def _build_inputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        images = _batch_images(batch)
        tasks = batch.get("task")
        if tasks is None:
            tasks = [""] * images[0].shape[0]
        texts = []
        pil_batch = []
        suffix = (
            f" Please predict the next {self.config.chunk_size} robot actions: "
            f"<action>{self.config.action_token * self.config.chunk_size}<action>."
        )
        for i, task in enumerate(tasks):
            state = batch[OBS_STATE][i].detach().float().flatten()[: self.config.max_state_dim].cpu().tolist()
            prompt = f"State: {state}. {task}{suffix}"
            views = [_to_pil(view[i]) for view in images]
            content = [{"type": "image", "image": view} for view in views]
            content.append({"type": "text", "text": prompt})
            texts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            pil_batch.append(views)
        return self.processor(
            text=texts,
            images=pil_batch,
            return_tensors="pt",
            padding=True,
        )


def _masked_l1(pred: Tensor, target: Tensor, mask: Tensor | None) -> Tensor:
    error = (pred - target).abs()
    if mask is None:
        return error.mean()
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def _gather_action_tokens(hidden: Tensor, input_ids: Tensor, token_id: int, chunk_len: int) -> Tensor:
    mask = input_ids == token_id
    counts = mask.sum(dim=1)
    if (counts < chunk_len).any():
        raise RuntimeError(f"Need {chunk_len} action tokens per sample, found {counts.tolist()}.")
    positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand_as(input_ids)
    marked = torch.where(mask, positions, torch.full_like(positions, -1))
    selected = marked.topk(k=chunk_len, dim=-1).values.sort(dim=-1).values
    index = selected.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
    return hidden.gather(1, index)


def _batch_images(batch: dict[str, Tensor]) -> list[Tensor]:
    keys = sorted(
        k
        for k, v in batch.items()
        if k.startswith("observation.images.") and not k.endswith("_is_pad") and torch.is_tensor(v) and v.ndim >= 3
    )
    if not keys:
        raise KeyError("batch has no observation.images.* tensors")
    views = []
    for key in keys:
        image = batch[key]
        if image.ndim == 5:
            image = image[:, -1]
        views.append(image)
    return views


def _to_pil(image: Tensor):
    from PIL import Image

    tensor = image.detach().float().cpu()
    if tensor.ndim == 3 and tensor.shape[0] in (1, 3):
        tensor = tensor.permute(1, 2, 0)
    if tensor.max() <= 1.0:
        tensor = tensor * 255.0
    array = tensor.clamp(0, 255).to(torch.uint8).numpy()
    return Image.fromarray(array)
