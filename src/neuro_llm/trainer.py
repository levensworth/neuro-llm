"""End-to-end ES trainer: load HuggingFace LM, run the outer loop, save checkpoints."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from neuro_llm.config import DType, ESConfig, LoRAConfig, TrainerConfig
from neuro_llm.evolution import EvolutionStrategy
from neuro_llm.lora import LoRAInjector
from neuro_llm.task import GenerateFn, Task

_DTYPE_MAP: dict[DType, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


class TrainHistory(BaseModel):
    """Per-iteration metrics returned by :meth:`ESTrainer.train`."""

    model_config = ConfigDict(extra="forbid")

    iterations: list[int] = Field(default_factory=list)
    mean_reward: list[float] = Field(default_factory=list)
    max_reward: list[float] = Field(default_factory=list)
    min_reward: list[float] = Field(default_factory=list)
    elapsed_seconds: list[float] = Field(default_factory=list)
    rewards_per_iter: list[list[float]] = Field(default_factory=list)


class ESTrainer:
    """Fine-tune a HuggingFace causal LM with the simplified ES from arXiv:2509.24372.

    The outer loop mirrors Algorithm 2: sample N seeds, perturb-evaluate-restore
    per seed, z-score normalize, apply the weighted update. Greedy decoding is
    used so fitness differences come from parameter perturbations alone.
    """

    def __init__(
        self,
        task: Task,
        es_config: ESConfig,
        trainer_config: TrainerConfig,
    ) -> None:
        self._task = task
        self._strategy = EvolutionStrategy(es_config)
        self._trainer_config = trainer_config
        self._device = self._resolve_device(trainer_config.device)
        self._dtype = _DTYPE_MAP[trainer_config.dtype]
        self._model, self._tokenizer = self._load_model_and_tokenizer()
        self._injector = self._maybe_inject_lora(trainer_config.lora)
        self._save_dir = Path(trainer_config.save_dir) if trainer_config.save_dir else None

    @classmethod
    def from_kwargs(
        cls,
        model_name: str,
        task: Task,
        *,
        sigma: float = 1e-3,
        alpha: float = 5e-4,
        population_size: int = 30,
        iterations: int = 500,
        seed: int = 33,
        device: str = "auto",
        dtype: DType = "bf16",
        apply_chat_template: bool = True,
        cache_dir: str | None = None,
        log_every: int = 1,
        save_every: int | None = None,
        save_dir: str | None = None,
        lora: LoRAConfig | None = None,
    ) -> ESTrainer:
        """Convenience constructor for callers that don't want to build configs by hand."""
        es_config = ESConfig(
            sigma=sigma,
            alpha=alpha,
            population_size=population_size,
            iterations=iterations,
            seed=seed,
        )
        trainer_config = TrainerConfig(
            model_name=model_name,
            device=device,
            dtype=dtype,
            apply_chat_template=apply_chat_template,
            cache_dir=cache_dir,
            log_every=log_every,
            save_every=save_every,
            save_dir=save_dir,
            lora=lora,
        )
        return cls(task=task, es_config=es_config, trainer_config=trainer_config)

    def train(self) -> TrainHistory:
        """Run the ES outer loop and return per-iteration metrics."""
        config = self._strategy.config
        seed_rng = random.Random(config.seed)
        generate_fn = self._build_generate_fn()
        history = TrainHistory()

        logger.info(
            "starting ES: pop={} iters={} sigma={} alpha={}",
            config.population_size, config.iterations, config.sigma, config.alpha,
        )

        for iteration in range(1, config.iterations + 1):
            iteration_start = time.time()
            seeds = self._sample_seeds(seed_rng, config.population_size)
            rewards = self._evaluate_population(seeds, generate_fn)
            normalized = self._strategy.normalize_rewards(rewards)
            self._strategy.apply_update(self._model, seeds, normalized)

            elapsed = time.time() - iteration_start
            self._record_iteration(history, iteration, rewards, elapsed)
            self._maybe_log(iteration, rewards, elapsed)
            self._maybe_checkpoint(iteration)

        if self._save_dir is not None:
            self._save_model(self._save_dir / "final")
            self._save_history(history, self._save_dir / "history.json")
        return history

    def evaluate(self) -> float:
        """Score the current (unperturbed) model on the task."""
        return float(self._task.evaluate(self._build_generate_fn()))

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    def _evaluate_population(self, seeds: Sequence[int], generate: GenerateFn) -> list[float]:
        rewards: list[float] = []
        for seed in seeds:
            self._strategy.perturb(self._model, seed)
            try:
                reward = float(self._task.evaluate(generate))
            finally:
                self._strategy.restore(self._model, seed)
            rewards.append(reward)
        return rewards

    def _build_generate_fn(self) -> GenerateFn:
        @torch.inference_mode()
        def generate(prompts: Sequence[str]) -> list[str]:
            formatted = [self._format_prompt(p) for p in prompts]
            encoded = self._tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                truncation=True,
            ).to(self._device)
            output = self._model.generate(
                **encoded,
                max_new_tokens=self._task.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
            new_tokens = output[:, encoded["input_ids"].shape[1]:]
            return self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        return generate

    def _format_prompt(self, prompt: str) -> str:
        if not self._trainer_config.apply_chat_template:
            return prompt
        messages: list[dict[str, str]] = []
        if (system := self._task.system_prompt) is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _load_model_and_tokenizer(self) -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
        config = self._trainer_config
        logger.info("loading {} on {} ({})", config.model_name, self._device, config.dtype)
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, cache_dir=config.cache_dir)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            cache_dir=config.cache_dir,
            dtype=self._dtype,
        ).to(self._device)
        model.eval()
        return model, tokenizer

    def _maybe_inject_lora(self, lora_config: LoRAConfig | None) -> LoRAInjector | None:
        if lora_config is None:
            return None
        injector = LoRAInjector(lora_config)
        injector.apply(self._model)
        return injector

    def _maybe_log(self, iteration: int, rewards: Sequence[float], elapsed: float) -> None:
        if iteration % self._trainer_config.log_every != 0:
            return
        logger.info(
            "iter {:4d}/{} mean={:+.4f} max={:+.4f} min={:+.4f} ({:.1f}s)",
            iteration,
            self._strategy.config.iterations,
            sum(rewards) / len(rewards),
            max(rewards),
            min(rewards),
            elapsed,
        )

    def _maybe_checkpoint(self, iteration: int) -> None:
        save_every = self._trainer_config.save_every
        if save_every is None or self._save_dir is None:
            return
        if iteration % save_every == 0:
            self._save_model(self._save_dir / f"checkpoint-{iteration}")

    def _save_model(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "es_config.json").write_text(self._strategy.config.model_dump_json(indent=2))
        if self._injector is None:
            logger.info("saving model to {}", path)
            self._model.save_pretrained(path)
            self._tokenizer.save_pretrained(path)
            return
        logger.info("saving lora adapter to {}", path)
        torch.save(LoRAInjector.adapter_state_dict(self._model), path / "lora_adapter.pt")
        lora_config = self._trainer_config.lora
        assert lora_config is not None
        (path / "lora_config.json").write_text(lora_config.model_dump_json(indent=2))
        (path / "base_model.txt").write_text(self._trainer_config.model_name)

    @staticmethod
    def _save_history(history: TrainHistory, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(history.model_dump_json(indent=2))

    @staticmethod
    def _record_iteration(
        history: TrainHistory,
        iteration: int,
        rewards: Sequence[float],
        elapsed: float,
    ) -> None:
        history.iterations.append(iteration)
        history.mean_reward.append(sum(rewards) / len(rewards))
        history.max_reward.append(max(rewards))
        history.min_reward.append(min(rewards))
        history.elapsed_seconds.append(elapsed)
        history.rewards_per_iter.append(list(rewards))

    @staticmethod
    def _sample_seeds(rng: random.Random, count: int) -> list[int]:
        return [rng.randrange(0, 2**30) for _ in range(count)]

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device != "auto":
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")


__all__ = ["ESTrainer", "TrainHistory"]
