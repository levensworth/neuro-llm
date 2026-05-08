"""Task interface — what a fine-tuning objective must provide to the trainer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from statistics import mean
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

GenerateFn = Callable[[Sequence[str]], list[str]]
"""Trainer-provided generation callable: prompts in, decoded responses out."""


class Example(BaseModel):
    """One scoring instance for a ``PromptTask``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt: str
    target: Any = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Task(ABC):
    """Base class for ES fine-tuning tasks.

    Subclasses return a scalar fitness for the model that ``generate`` wraps.
    Higher is better. Absolute scale is irrelevant — the trainer z-scores rewards
    across the population before applying the update.
    """

    @abstractmethod
    def evaluate(self, generate: GenerateFn) -> float:
        """Return the mean fitness for the model behind ``generate``."""

    @property
    def max_new_tokens(self) -> int:
        return 128

    @property
    def system_prompt(self) -> str | None:
        return None

    @property
    def name(self) -> str:
        return type(self).__name__


class PromptTask(Task):
    """Convenience base for single-shot tasks scored example-by-example.

    Subclasses provide :meth:`examples` and :meth:`reward`; the default
    :meth:`evaluate` batches all prompts into a single ``generate`` call and
    returns the mean per-example reward.
    """

    @abstractmethod
    def examples(self) -> list[Example]:
        """Evaluation set used in one fitness call.

        Return the same list every call for deterministic ES (the paper's setup);
        return a fresh sample each call for stochastic / curriculum batching.
        """

    @abstractmethod
    def reward(self, example: Example, response: str) -> float:
        """Score one (example, response) pair. Higher is better."""

    def evaluate(self, generate: GenerateFn) -> float:
        examples = self.examples()
        if not examples:
            return 0.0
        responses = generate([example.prompt for example in examples])
        return float(mean(self.reward(e, r) for e, r in zip(examples, responses, strict=True)))
