"""Educational Evolution Strategies fine-tuning for small LLMs.

Implements the algorithm from Qiu et al., *Evolution Strategies at Scale*
(arXiv:2509.24372).
"""

from neuro_llm.config import ESConfig, LoRAConfig
from neuro_llm.evolution import EvolutionStrategy
from neuro_llm.lora import LoRAInjector, LoRALinear
from neuro_llm.task import Example, PromptTask, Task
from neuro_llm.trainer import ESTrainer, TrainHistory

__all__ = [
    "ESConfig",
    "ESTrainer",
    "EvolutionStrategy",
    "Example",
    "LoRAConfig",
    "LoRAInjector",
    "LoRALinear",
    "PromptTask",
    "Task",
    "TrainHistory",
]
