# neuro_llm

Educational implementation of Evolution Strategies for LLM fine-tuning, following
Qiu et al., *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement
Learning* ([arXiv:2509.24372](https://arxiv.org/abs/2509.24372)).

The core algorithm fits in `src/neuro_llm/evolution.py` (~100 lines). Distributed
execution, vLLM acceleration, mirrored sampling, and rank transformation are
intentionally omitted — read the source end to end and modify any piece.

## Algorithm

Per generation, sample N seeds. For each seed: perturb the model's weights
in-place with Gaussian noise derived from the seed (no noise stored), evaluate,
restore by replaying the same noise with negated sign. After N evaluations,
z-score the rewards and apply

```
θ_l ← θ_l + (α / N) · Σ_n  z_n · ε_{n,l}
```

No gradients, no value network, no KL penalty. The only requirement on the
reward is that it's a scalar.

## Install

```bash
uv venv
uv pip install -e .
```

## Quickstart

```bash
uv run python examples/train_tic_tac_toe.py
```

Loads `Qwen/Qwen2.5-0.5B-Instruct`, trains 30 ES iterations with population 12,
prints reward before and after.

## LoRA mode (low-VRAM, personal-computer scale)

```bash
uv run python examples/train_tic_tac_toe.py --lora --lora-rank 8
```

Inspired by ESSA ([arXiv:2507.04453](https://arxiv.org/abs/2507.04453)). The
base model is frozen and ES optimizes only LoRA adapters injected into attention
projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). For a 0.5B model with
rank=8 this leaves ~0.6M trainable parameters out of 500M — small enough to fit
ES updates on a laptop with bf16 and a population of ~30.

The ESSA paper goes further — it SVD-decomposes the LoRA factors and optimizes
just the singular values with CMA-ES. That recipe presupposes a SFT warm-start
(otherwise B=0 makes the singular bases uninformed) and adds significant
machinery; we deliberately stop at LoRA, which captures the bulk of the memory
win.

```python
from neuro_llm import ESTrainer, LoRAConfig

trainer = ESTrainer.from_kwargs(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    task=TicTacToeTask(),
    lora=LoRAConfig(rank=8, alpha=16.0),
    population_size=30,
    iterations=100,
)
```

LoRA checkpoints save just the adapter tensors (`lora_adapter.pt`) plus the
base model name and `LoRAConfig` — typically a few MB instead of GB.

## Loading a trained model

The save layout depends on the training mode.

**Full-finetune** — `--save-dir runs/x` writes a standard HuggingFace
checkpoint at `runs/x/final`. Load it like any other HF model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("runs/x/final")
tokenizer = AutoTokenizer.from_pretrained("runs/x/final")
```

**LoRA** — `runs/x/final` contains only the adapter pieces
(`lora_adapter.pt`, `lora_config.json`, `base_model.txt`, `es_config.json`).
Load the base by name, then replay the injection:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
from neuro_llm import LoRAInjector

adapter_dir = Path("runs/x/final")
base_name = (adapter_dir / "base_model.txt").read_text().strip()

tokenizer = AutoTokenizer.from_pretrained(base_name)
model = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.bfloat16)
LoRAInjector.load_adapter(model, adapter_dir)
model.eval()
```

`load_adapter` reads `lora_config.json`, re-injects the LoRA modules into the
matching attention projections, and copies the trained weights into them. It
raises if the saved adapter doesn't fit the base model — usually a sign that
you pointed it at the wrong checkpoint or changed `target_modules`.

A runnable end-to-end snippet (greedy decode) lives at
`examples/load_adapter.py`:

```bash
uv run python examples/load_adapter.py runs/x/final --prompt "Your move?"
```

## Constraint satisfaction (scheduling, assignment, SAT)

```bash
uv run python examples/train_csp.py
uv run python examples/train_csp.py --problems-path my_schedule.yaml
uv run python examples/train_csp.py --problems-path my_problem.cnf
```

`CspTask` solves problems where the LLM must emit a JSON assignment of values
to named variables. The loader accepts two authoring formats:

- **YAML** — variable domains plus symbolic constraints. Natural for
  scheduling / shift assignment / resource allocation. Constraints support
  arithmetic, comparison, boolean compounds, ternary, and membership; anything
  outside that whitelist is rejected at load time so user files cannot execute
  arbitrary code.

  ```yaml
  - id: shift_assignment
    variables:
      alice: [morning, evening, night]
      bob:   [morning, evening, night]
    constraints:
      - "alice != bob"
      - "alice == 'morning' or bob == 'morning'"
  ```

- **DIMACS CNF** — the standard boolean-SAT format. For non-trivial encodings,
  author your problem with a CNF compiler such as
  [`cnfc`](https://github.com/aaw/cnfc) and load the resulting `.cnf` file.

Reward is dense: a fully-satisfying assignment scores `1.0`, partial
assignments score by fraction of constraints satisfied, malformed output
scores `-0.5`, and unparseable output scores `-1.0`. The partial-credit
gradient is what gives ES a usable signal on hard instances.

## Custom tasks

Implement `Task` (multi-step) or `PromptTask` (single-shot):

```python
from neuro_llm import ESTrainer, Example, PromptTask

class CapitalTask(PromptTask):
    def examples(self) -> list[Example]:
        return [Example(prompt="Capital of France?", target="Paris")]

    def reward(self, example: Example, response: str) -> float:
        return 1.0 if example.target.lower() in response.lower() else 0.0

trainer = ESTrainer.from_kwargs(
    model_name="HuggingFaceTB/SmolLM-135M-Instruct",
    task=CapitalTask(),
    population_size=8,
    iterations=20,
)
trainer.train()
```

## Hyperparameters

Paper defaults work across model sizes — change them only with reason:

| Param             | Default | Notes                                                   |
| ----------------- | ------- | ------------------------------------------------------- |
| `sigma`           | 1e-3    | Larger ⇒ more exploration; too large breaks the model.  |
| `alpha`           | 5e-4    | Keep `alpha ≈ sigma / 2` as a starting point.           |
| `population_size` | 30      | 8–16 for demo runs; 30+ for serious training.           |
| `iterations`      | 500     | Reward usually plateaus before the budget runs out.     |

## Layout

```
src/neuro_llm/
  evolution.py      # EvolutionStrategy: perturb / restore / apply_update / normalize
  config.py         # Pydantic ESConfig + LoRAConfig + TrainerConfig
  lora.py           # LoRAInjector + LoRALinear (ESSA-style adapter mode)
  task.py           # Task / PromptTask / Example
  trainer.py        # ESTrainer: HF model loading + outer loop + checkpoints
  tasks/
    tic_tac_toe.py        # Move-quality task — read this first
    csp.py                # Constraint satisfaction (YAML + DIMACS)
    _expr.py              # Restricted AST evaluator for constraint strings
    data/csp/examples.yaml # Bundled scheduling / assignment / 3-SAT problems
examples/
  train_tic_tac_toe.py
  train_csp.py
  load_adapter.py       # Load a saved LoRA run and run greedy decode
```

## Limitations

Single-device, single-process. No vLLM. For the paper's billion-parameter
results see the authors' [reference repo](https://github.com/VsonicV/es-fine-tuning-paper).
