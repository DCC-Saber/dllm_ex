"""
SEDD-SFT interactive evaluation: ask the model 10 questions and see responses.

Usage:
    python sedd_sft/eval_chat.py --config configs/sedd_small_overfit.yaml \
        --checkpoint outputs_overfit/checkpoints/best.pt --steps 256

    # interactive mode
    python sedd_sft/eval_chat.py --config configs/sedd_small_overfit.yaml \
        --checkpoint outputs_overfit/checkpoints/best.pt --steps 256 --interactive
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

if os.environ.get("OMP_NUM_THREADS") in (None, "", "0"):
    os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import GPT2TokenizerFast
from omegaconf import OmegaConf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEDD_ROOT = PROJECT_ROOT / "third_party" / "sedd"
sys.path.insert(0, str(SEDD_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from load_model import load_model
from sampling import get_pc_sampler
from sedd_sft.eval_prompts import SIMPLE_DEMO_CASES
from sedd_sft.generation_utils import (
    build_chat_prompt,
    build_generation_window,
    get_config_max_length,
    load_dataset_eval_cases,
    prompt_seed,
)


def generate_response(model, graph, noise, tokenizer, prompt_text, device,
                      steps=256, max_new_tokens=0, max_length=1024):
    """Generate response for a single prompt using conditional sampling."""
    prompt_ids, prompt_len, total_len = build_generation_window(
        tokenizer.encode(prompt_text),
        max_new_tokens,
        max_length,
    )

    prompt_tensor = torch.tensor(prompt_ids, device=device)[None]  # [1, prompt_len]

    def proj_fun(x):
        x[:, :prompt_len] = prompt_tensor
        return x

    sampling_fn = get_pc_sampler(
        graph, noise, (1, total_len), "analytic", steps,
        device=device, proj_fun=proj_fun,
    )

    start = time.time()
    with torch.no_grad():
        samples = sampling_fn(model)
        samples = proj_fun(samples)
    elapsed = time.time() - start

    # decode answer only
    answer_ids = samples[0, prompt_len:].tolist()
    if tokenizer.eos_token_id in answer_ids:
        eos_pos = answer_ids.index(tokenizer.eos_token_id)
        answer_ids = answer_ids[:eos_pos]
    answer_text = tokenizer.decode(answer_ids)

    return answer_text, len(answer_ids), elapsed


def main():
    parser = argparse.ArgumentParser(description="SEDD-SFT evaluation chat")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=0,
        help="0 uses all context positions remaining under config max_length",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interactive", action="store_true", help="manual input mode")
    parser.add_argument("--output", type=str, default=None, help="save results to json")
    parser.add_argument("--num_cases", type=int, default=10)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_length = get_config_max_length(config)

    print("Loading model...")
    model, graph, noise = load_model(config.model_path, device)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model_state = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        model.load_state_dict(model_state)
        del model_state, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("Using base model (no checkpoint)")
    model.eval()

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    print(f"Model loaded on {device}. Sampling steps: {args.steps}\n")

    if args.interactive:
        # manual input loop
        prompt_index = 0
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input:
                continue

            sample_seed = prompt_seed(args.seed, prompt_index)
            torch.manual_seed(sample_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sample_seed)
            prompt_text = build_chat_prompt(
                user_input,
                template=str(config.get("chat_template", "chat")),
            )
            answer, n_tokens, elapsed = generate_response(
                model, graph, noise, tokenizer, prompt_text, device,
                args.steps, args.max_new_tokens, max_length,
            )
            print(f"Model: {answer}")
            print(f"[{n_tokens} tokens, {elapsed:.1f}s, {n_tokens/elapsed:.1f} tok/s]\n")
            prompt_index += 1
    else:
        cases = load_dataset_eval_cases(
            config.test_data_path,
            limit=args.num_cases,
            seed=args.seed,
        )
        results = []
        for i, case in enumerate(cases):
            instruction = case["instruction"]
            sample_seed = prompt_seed(args.seed, i)
            torch.manual_seed(sample_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sample_seed)
            prompt_text = case["prompt_text"]
            print(f"--- [{i+1}/{len(cases)}] ---")
            print(f"Q: {instruction}")
            print(f"Reference: {case['reference']}")

            answer, n_tokens, elapsed = generate_response(
                model, graph, noise, tokenizer, prompt_text, device,
                args.steps, args.max_new_tokens, max_length,
            )
            print(f"A: {answer}")
            print(f"[{n_tokens} tokens, {elapsed:.1f}s, {n_tokens/elapsed:.1f} tok/s]\n")

            results.append({
                "source_index": case["source_index"],
                "instruction": instruction,
                "reference": case["reference"],
                "generation": answer,
                "n_tokens": n_tokens,
                "time": elapsed,
                "seed": sample_seed,
                "sampling_steps": args.steps,
                "max_new_tokens": args.max_new_tokens,
                "max_length": max_length,
            })

        if args.output:
            import json
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
