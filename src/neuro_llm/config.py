"""Configuration models for ES fine-tuning."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt

DType = Literal["fp32", "fp16", "bf16"]
Device = Literal["auto", "cpu", "cuda", "mps"] | str

_DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


class ESConfig(BaseModel):
    """Hyperparameters for the ES outer loop.

    Defaults match the Countdown setup in arXiv:2509.24372 (Section 4.1):
    sigma=0.001, alpha=5e-4, population_size=30. The paper folds 1/sigma into
    alpha, so alpha already accounts for the noise scale.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sigma: PositiveFloat = Field(default=1e-3, description="Gaussian perturbation std-dev.")
    alpha: PositiveFloat = Field(default=5e-4, description="ES learning rate (sigma folded in).")
    population_size: PositiveInt = Field(default=30, description="Members per generation.")
    iterations: PositiveInt = Field(default=500, description="Outer ES iterations.")
    seed: int = Field(default=33, description="Master seed driving per-iteration seed sampling.")


class LoRAConfig(BaseModel):
    """LoRA adapter hyperparameters.

    Restricts ES to a low-rank subspace by injecting ``ΔW = (α/r) · B A`` into
    each target ``nn.Linear`` (Hu et al. 2021). Inspired by ESSA (Korotyshova
    et al. 2025, arXiv:2507.04453) which targets attention projections only.
    The simplified ESSA recipe — without their SVD compression and CMA-ES —
    is the right tradeoff for personal-computer scale.

    ``target_modules`` matches by *suffix* against ``module.named_modules()``
    keys. Defaults to attention projections shared by Llama/Qwen-family models;
    override for other architectures (e.g. ``("c_attn", "c_proj")`` for GPT-2).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: PositiveInt = Field(default=8, description="LoRA rank r.")
    alpha: PositiveFloat = Field(default=16.0, description="LoRA scaling α (effective scale α/r).")
    dropout: NonNegativeFloat = Field(default=0.0, description="Dropout on the LoRA path input.")
    target_modules: tuple[str, ...] = Field(
        default=_DEFAULT_LORA_TARGET_MODULES,
        description="Module-name suffixes to wrap with LoRA. Matched against named_modules().",
    )


class TrainerConfig(BaseModel):
    """Runtime configuration for ``ESTrainer`` (model loading, IO, logging)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str
    device: Device = "auto"
    dtype: DType = "bf16"
    apply_chat_template: bool = True
    cache_dir: str | None = None
    log_every: PositiveInt = 1
    save_every: PositiveInt | None = None
    save_dir: str | None = None
    lora: LoRAConfig | None = Field(
        default=None,
        description="If set, ES optimizes LoRA adapters only; the base model is frozen.",
    )
