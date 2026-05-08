"""End-to-end example: ES fine-tune a small Qwen on tic-tac-toe move quality.

Run from repo root::

    uv run python examples/train_tic_tac_toe.py
    # full-finetune ES (modest population, demo budget)

    uv run python examples/train_tic_tac_toe.py --lora --lora-rank 8
    # LoRA-only ES — drastically smaller search space, fits on a laptop

    python examples/train_tic_tac_toe.py --population 30 --iterations 200 \\
        --model Qwen/Qwen2.5-1.5B-Instruct --save-dir runs/ttt-1.5B --lora
"""

from __future__ import annotations

import argparse

from loguru import logger

from neuro_llm import ESTrainer, LoRAConfig
from neuro_llm.tasks import TicTacToeTask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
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
    return parser.parse_args()


def _build_lora_config(args: argparse.Namespace) -> LoRAConfig | None:
    if not args.lora:
        return None
    return LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha)


def main() -> None:
    args = parse_args()
    task = TicTacToeTask()
    logger.info("oracle ceiling on default boards: {:.3f}", task.best_possible_score())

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
