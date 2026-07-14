#!/usr/bin/env python
"""Validate external assets before each runnable dccacc stage."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path


STAGES = (
    "check",
    "prepare-sft",
    "train-sft",
    "eval-sft",
    "prepare-rl",
    "train-rl",
    "eval-rl",
)


def require_path(errors: list[str], name: str, *, directory: bool = False) -> Path:
    value = os.environ.get(name, "")
    if not value or value.startswith("/path/to/"):
        errors.append(f"{name} is not configured in .env")
        return Path(value or ".")
    path = Path(value).expanduser()
    if (directory and not path.is_dir()) or (not directory and not path.is_file()):
        errors.append(f"{name} is missing: {path}")
    return path


def require_tensor_set(errors: list[str], root: Path, names: tuple[str, ...], label: str) -> None:
    for name in names:
        if not (root / name).is_file():
            errors.append(f"{label} is missing: {root / name}")


def validate(stage: str) -> list[str]:
    errors: list[str] = []
    for module in ("torch", "transformers", "omegaconf"):
        if importlib.util.find_spec(module) is None:
            errors.append(f"Python dependency missing: {module}")

    if stage in {"check", "prepare-sft"}:
        require_path(errors, "SFT_RAW_DATA")
        require_path(errors, "GPT2_TOKENIZER_DIR", directory=True)
    if stage in {"check", "train-sft", "eval-sft", "train-rl", "eval-rl"}:
        require_path(errors, "SEDD_MODEL_DIR", directory=True)
        if importlib.util.find_spec("flash_attn") is None:
            errors.append("Python dependency missing: flash_attn")
    if stage == "train-sft":
        sft_data = require_path(errors, "SFT_DATA_DIR", directory=True)
        require_tensor_set(errors, sft_data, ("train.pt", "valid.pt", "test.pt"), "SFT tensor")
    if stage in {"check", "eval-sft", "eval-rl"}:
        require_path(errors, "MMLU_FILE")
    if stage in {"check", "prepare-rl"}:
        require_path(errors, "HH_DATA_DIR", directory=True)
        require_path(errors, "GPT2_TOKENIZER_DIR", directory=True)
    if stage in {"check", "train-rl"}:
        require_path(errors, "HELPFUL_RM_DIR", directory=True)
    if stage == "train-rl":
        sepo_data = require_path(errors, "SEPO_DATA_DIR", directory=True)
        require_path(errors, "GPT2_TOKENIZER_DIR", directory=True)
        output_dir = Path(os.environ.get("OUTPUT_DIR", "outputs"))
        actor = output_dir / "sft" / "checkpoints" / "best_step_9000.pt"
        if not actor.is_file():
            errors.append(f"SFT step-9000 actor checkpoint is missing: {actor}")
        for split in ("train", "valid"):
            manifest = sepo_data / "sepo_prompts" / split / "manifest.json"
            if not manifest.is_file():
                errors.append(f"SEPO prompt manifest is missing: {manifest}")
    if stage == "eval-sft":
        output_dir = Path(os.environ.get("OUTPUT_DIR", "outputs"))
        checkpoint = output_dir / "sft" / "checkpoints" / "best_step_9000.pt"
        if not checkpoint.is_file():
            errors.append(f"SFT evaluation checkpoint is missing: {checkpoint}")
    if stage == "eval-rl":
        output_dir = Path(os.environ.get("OUTPUT_DIR", "outputs"))
        checkpoint = output_dir / "rl" / "best.pt"
        if not checkpoint.is_file():
            errors.append(f"SEPO evaluation checkpoint is missing: {checkpoint}")

    if stage in {"train-sft", "train-rl"}:
        import torch
        if not torch.cuda.is_available():
            errors.append("CUDA is unavailable for the requested training stage")
        elif not torch.cuda.is_bf16_supported():
            errors.append("CUDA bfloat16 support is required for the requested training stage")
    if stage in {"train-rl", "eval-rl"} and importlib.util.find_spec("peft") is None:
        errors.append("Python dependency missing: peft")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    errors = validate(args.stage)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print(f"Runtime check passed for stage: {args.stage}")


if __name__ == "__main__":
    main()
