"""Core ES primitives: in-place perturbation, restoration, weighted update."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch
from torch import Tensor, nn

from neuro_llm.config import ESConfig


class EvolutionStrategy:
    """Stateless ES operations on a single-device ``torch.nn.Module``.

    Each population member is identified by a single integer seed. Noise is
    regenerated from the seed on every access, so memory cost stays O(model)
    instead of O(population * model).

    Correctness depends on parameter iteration order being identical across
    ``perturb``, ``restore``, and ``apply_update`` for the same seed.

    Only parameters with ``requires_grad=True`` are perturbed. This is the
    standard convention for parameter-efficient fine-tuning: callers freeze the
    base model and unfreeze just the trainable subset (e.g. LoRA adapters,
    see :mod:`neuro_llm.lora`). Default HF models load with all params
    trainable, so full-finetune ES still works out of the box.

    Multi-device sharded models are not supported. The class assumes every
    parameter shares the same device — it picks up the device from the first
    parameter and never re-checks.

    Precision note: ``perturb`` then ``restore`` is exact in fp32 but accumulates
    rounding drift in bf16/fp16 on the order of sigma per ~100 cycles. The paper
    accepts this — the drift acts as additional regularization noise.
    """

    def __init__(self, config: ESConfig) -> None:
        self._config = config

    @property
    def config(self) -> ESConfig:
        return self._config

    @torch.no_grad()
    def perturb(self, model: nn.Module, seed: int) -> None:
        """In-place ``θ ← θ + σ · ε`` where ``ε`` is reproducible from ``seed``."""
        device = self._device(model)
        generator = self._generator(device, seed)
        for parameter in self._parameters(model):
            parameter.data.add_(self._sample_noise(parameter, generator), alpha=self._config.sigma)

    @torch.no_grad()
    def restore(self, model: nn.Module, seed: int) -> None:
        """Inverse of :meth:`perturb`. Replays the same noise with negated alpha."""
        device = self._device(model)
        generator = self._generator(device, seed)
        for parameter in self._parameters(model):
            parameter.data.add_(self._sample_noise(parameter, generator), alpha=-self._config.sigma)

    @torch.no_grad()
    def apply_update(
        self,
        model: nn.Module,
        seeds: Sequence[int],
        normalized_rewards: Sequence[float],
    ) -> None:
        """In-place ES gradient step: ``θ_l ← θ_l + (α/N) · Σ_n z_n · ε_{n,l}``.

        Raises:
            ValueError: If ``seeds`` and ``normalized_rewards`` differ in length.
        """
        if len(seeds) != len(normalized_rewards):
            raise ValueError(
                f"seeds/rewards length mismatch: {len(seeds)} vs {len(normalized_rewards)}"
            )
        if not seeds:
            return

        device = self._device(model)
        population_size = len(seeds)
        scale = self._config.alpha / population_size
        generators = [self._generator(device, s) for s in seeds]

        for parameter in self._parameters(model):
            update = torch.zeros_like(parameter.data)
            for weight, generator in zip(normalized_rewards, generators, strict=True):
                update.add_(self._sample_noise(parameter, generator), alpha=float(weight))
            parameter.data.add_(update, alpha=scale)

    @staticmethod
    def normalize_rewards(rewards: Sequence[float]) -> list[float]:
        """Z-score normalization with epsilon-stabilized std (Algorithm 2, line 18)."""
        tensor = torch.tensor(rewards, dtype=torch.float32)
        return ((tensor - tensor.mean()) / (tensor.std() + 1e-8)).tolist()

    @staticmethod
    def _parameters(model: nn.Module) -> Iterator[nn.Parameter]:
        for _, parameter in model.named_parameters():
            if parameter.requires_grad:
                yield parameter

    @classmethod
    def _device(cls, model: nn.Module) -> torch.device:
        try:
            return next(cls._parameters(model)).device
        except StopIteration as exc:
            raise ValueError(
                "no parameters with requires_grad=True — nothing for ES to optimize"
            ) from exc

    @staticmethod
    def _generator(device: torch.device, seed: int) -> torch.Generator:
        return torch.Generator(device=device).manual_seed(int(seed))

    @staticmethod
    def _sample_noise(parameter: nn.Parameter, generator: torch.Generator) -> Tensor:
        return torch.randn(
            parameter.shape,
            generator=generator,
            device=parameter.device,
            dtype=parameter.dtype,
        )
