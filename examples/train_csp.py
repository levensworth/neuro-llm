"""Fine-tune a small LLM on constraint-satisfaction problems via ES.

Defaults to a bundled set of small scheduling / assignment / 3-SAT problems.
Point ``--problems-path`` at your own ``.yaml`` (CSP authoring) or ``.cnf`` /
``.dimacs`` (boolean SAT) file to train on your own data.

Run from repo root::

    uv run python examples/train_csp.py
    uv run python examples/train_csp.py --lora --lora-rank 8
    uv run python examples/train_csp.py --problems-path my_schedule.yaml
    uv run python examples/train_csp.py --problems-path my_problem.cnf
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

from neuro_llm import ESTrainer, LoRAConfig
from neuro_llm.tasks import CspLoader, CspTask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--problems-path",
        type=Path,
        default=None,
        help=(
            "YAML file (.yaml/.yml) or DIMACS CNF (.cnf/.dimacs). "
            "Omit to use the bundled examples."
        ),
    )
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--sigma", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps | cuda:0 ...")
    parser.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--save-dir", default=None, help="If set, save checkpoints/final model.")
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Wrap attention projections with LoRA adapters and freeze the base model.",
    )
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank r (only with --lora).")
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=16.0,
        help="LoRA scaling α; effective scale is α/r (only with --lora).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Decode budget per problem; bigger problems need more tokens.",
    )
    return parser.parse_args()


def _build_lora_config(args: argparse.Namespace) -> LoRAConfig | None:
    if not args.lora:
        return None
    return LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha)


def _build_task(args: argparse.Namespace) -> CspTask:
    problems = (
        CspLoader.auto(args.problems_path) if args.problems_path is not None else None
    )
    return CspTask(problems=problems, max_new_tokens=args.max_new_tokens)


def main() -> None:
    args = parse_args()
    task = _build_task(args)
    logger.info("loaded {} problems", len(task.problems))
    for problem in task.problems:
        logger.info(
            "  - {} ({} vars, {} constraints)",
            problem.id,
            len(problem.variables),
            len(problem.constraints),
        )
    logger.info("oracle ceiling: {:.3f}", task.best_possible_score())

    trainer = ESTrainer.from_kwargs(
        model_name=args.model,
        task=task,
        sigma=args.sigma,
        alpha=args.alpha,
        population_size=args.population,
        iterations=args.iterations,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        save_dir=args.save_dir,
        lora=_build_lora_config(args),
    )

    baseline = trainer.evaluate()
    logger.info("baseline reward: {:+.4f}", baseline)

    trainer.train()

    final = trainer.evaluate()
    logger.info("post-training reward: {:+.4f} (delta {:+.4f})", final, final - baseline)


if __name__ == "__main__":
    main()
