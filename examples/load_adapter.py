"""Load a LoRA adapter saved by ``ESTrainer`` and run a single greedy generate.

Run from repo root::

    uv run python examples/load_adapter.py runs/ttt-1.5B/final
    uv run python examples/load_adapter.py runs/ttt-1.5B/final --prompt "Move?"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuro_llm import LoRAInjector

_DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "adapter_dir",
        type=Path,
        help="Directory containing lora_adapter.pt, lora_config.json, base_model.txt.",
    )
    parser.add_argument("--prompt", default="Hello, who are you?")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps | cuda:0 ...")
    parser.add_argument("--dtype", default="bf16", choices=list(_DTYPE_MAP))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser.parse_args()


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    base_name = (args.adapter_dir / "base_model.txt").read_text().strip()
    device = _resolve_device(args.device)
    dtype = _DTYPE_MAP[args.dtype]
    logger.info("base={}  device={}  dtype={}", base_name, device, dtype)

    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype).to(device)
    LoRAInjector.load_adapter(model, args.adapter_dir)
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    print(tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0])


if __name__ == "__main__":
    main()
