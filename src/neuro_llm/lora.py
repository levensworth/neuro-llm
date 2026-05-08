"""LoRA adapter injection for ES fine-tuning.

Inspired by ESSA (Korotyshova et al., arXiv:2507.04453), which restricts ES to
LoRA adapters of attention projections to make black-box search practical on
LLMs. We deliberately omit two ESSA components:

- The SVD-on-LoRA reparameterization: it presupposes a SFT warm-start (without
  it, ``B = 0`` makes the singular bases uninformed). We have no SFT stage.
- CMA-ES: keeping the simple z-scored ES in :mod:`neuro_llm.evolution` is the
  educational point of this package.

LoRA itself drives the bulk of the memory win that makes ES viable on a
personal computer; the omitted pieces are marginal further reductions.
"""

from __future__ import annotations

import math

import torch
from loguru import logger
from torch import Tensor, nn

from neuro_llm.config import LoRAConfig


class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` plus trainable low-rank delta ``(α/r) · B A``.

    Initialization follows Hu et al. (2021): ``A`` Kaiming-uniform, ``B`` zero,
    so the wrapped module's initial forward pass equals the underlying Linear.
    LoRA tensors share dtype/device with the wrapped weight, which keeps the
    forward path single-precision but means bf16 ES updates inherit the same
    rounding drift documented on :class:`~neuro_llm.evolution.EvolutionStrategy`.
    """

    def __init__(self, base: nn.Linear, config: LoRAConfig) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(
            torch.empty(config.rank, base.in_features, device=device, dtype=dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, config.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        self._scaling = config.alpha / config.rank
        self._dropout: nn.Module = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        delta = (self._dropout(x) @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + delta * self._scaling


class LoRAInjector:
    """Wraps target ``nn.Linear`` modules with :class:`LoRALinear` and freezes the rest."""

    def __init__(self, config: LoRAConfig) -> None:
        self._config = config

    def apply(self, model: nn.Module) -> int:
        """Inject LoRA in-place. Returns the count of trainable parameters."""
        for parameter in model.parameters():
            parameter.requires_grad = False

        targets = self._collect_targets(model)
        if not targets:
            raise ValueError(
                f"no nn.Linear submodules matched target_modules={self._config.target_modules}"
            )
        for parent, child_name, child in targets:
            setattr(parent, child_name, LoRALinear(child, self._config))

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            "lora: wrapped {} modules — trainable {:,} / {:,} params ({:.4%})",
            len(targets),
            trainable,
            total,
            trainable / total,
        )
        return trainable

    @staticmethod
    def adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
        """Extract only the trainable (LoRA) tensors, for compact checkpoints."""
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    def _collect_targets(self, model: nn.Module) -> list[tuple[nn.Module, str, nn.Linear]]:
        targets: list[tuple[nn.Module, str, nn.Linear]] = []
        for _, parent in model.named_modules():
            for child_name, child in parent.named_children():
                if isinstance(child, nn.Linear) and child_name in self._config.target_modules:
                    targets.append((parent, child_name, child))
        return targets


__all__ = ["LoRAInjector", "LoRALinear"]
