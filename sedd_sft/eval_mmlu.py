"""
MMLU generation-based evaluation for SEDD-SFT.

Usage:
    TRANSFORMERS_OFFLINE=1 python sedd_sft/eval_mmlu.py \
        --config configs/sedd_medium_tulu.yaml \
        --checkpoint outputs/checkpoints/best.pt \
        --mmlu_file data/eval/mmlu/mmlu_subset.json \
        --steps 128
"""

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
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
from sedd_sft.generation_utils import build_generation_window, get_config_max_length


def parse_answer(text):
    """Extract first A/B/C/D from model output."""
    match = re.search(r'\b([ABCD])\b', text)
    if match:
        return ord(match.group(1)) - ord('A')  # 0-indexed
    return -1


def generate_answer(model, graph, noise, tokenizer, prompt_text, device, steps, max_new_tokens, max_length):
    prompt_ids, prompt_len, total_len = build_generation_window(
        tokenizer.encode(prompt_text),
        max_new_tokens,
        max_length,
    )

    prompt_tensor = torch.tensor(prompt_ids, device=device)[None]

    def proj_fun(x):
        x[:, :prompt_len] = prompt_tensor
        return x

    sampling_fn = get_pc_sampler(
        graph, noise, (1, total_len), "analytic", steps,
        device=device, proj_fun=proj_fun,
    )

    with torch.no_grad():
        samples = sampling_fn(model)
        samples = proj_fun(samples)

    answer_ids = samples[0, prompt_len:].tolist()
    if tokenizer.eos_token_id in answer_ids:
        eos_pos = answer_ids.index(tokenizer.eos_token_id)
        answer_ids = answer_ids[:eos_pos]

    return tokenizer.decode(answer_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--mmlu_file", type=str, default="data/eval/mmlu/mmlu_subset.json")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_questions", type=int, default=0)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_length = get_config_max_length(config)

    print("Loading model...")
    model, graph, noise = load_model(config.model_path, device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            ckpt = ckpt["model"]
        model.load_state_dict(ckpt)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("Using base model (no checkpoint)")
    model.eval()

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    print(f"Model loaded. Sampling steps: {args.steps}")

    with open(args.mmlu_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if args.max_questions > 0:
        questions = questions[:args.max_questions]

    print(f"Evaluating {len(questions)} questions...\n")

    correct = 0
    invalid = 0
    total = 0
    results = []

    for i, q in enumerate(questions):
        prompt = q["prompt"]
        correct_idx = q["answer"]  # 0=A, 1=B, 2=C, 3=D

        start = time.time()
        generation = generate_answer(model, graph, noise, tokenizer,
                                     prompt, device, args.steps, args.max_new_tokens,
                                     max_length)
        elapsed = time.time() - start

        pred_idx = parse_answer(generation)
        total += 1
        is_correct = (pred_idx == correct_idx)

        if is_correct:
            correct += 1
        if pred_idx == -1:
            invalid += 1

        results.append({
            "subject": q["subject"],
            "prompt": prompt,
            "generation": generation[:200],
            "correct_idx": correct_idx,
            "pred_idx": pred_idx,
            "is_correct": is_correct,
            "time": elapsed,
        })

        acc = 100 * correct / total
        inv = 100 * invalid / total
        print(f"[{i+1}/{len(questions)}] acc={acc:.1f}% invalid={inv:.1f}% "
              f"pred={'ABCD'[pred_idx] if pred_idx>=0 else '?'} "
              f"correct={'ABCD'[correct_idx]} "
              f"[{elapsed:.1f}s]", flush=True)

    # Final stats
    acc = 100 * correct / total
    inv = 100 * invalid / total
    print(f"\n=== Final ===")
    print(f"Total: {total}")
    print(f"Accuracy: {acc:.1f}%")
    print(f"Invalid rate: {inv:.1f}%")
    print(f"Random baseline: 25%")

    # Per-subject breakdown
    subject_stats = {}
    for r in results:
        s = r["subject"]
        if s not in subject_stats:
            subject_stats[s] = {"total": 0, "correct": 0, "invalid": 0}
        subject_stats[s]["total"] += 1
        if r["is_correct"]:
            subject_stats[s]["correct"] += 1
        if r["pred_idx"] == -1:
            subject_stats[s]["invalid"] += 1

    print("\n--- Per Subject ---")
    for s in sorted(subject_stats.keys()):
        st = subject_stats[s]
        print(f"{s}: acc={100*st['correct']/st['total']:.1f}% "
              f"invalid={100*st['invalid']/st['total']:.1f}%")

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({
                "accuracy": acc,
                "invalid_rate": inv,
                "total": total,
                "subject_stats": {s: {
                    "accuracy": 100*st["correct"]/st["total"],
                    "invalid_rate": 100*st["invalid"]/st["total"],
                } for s, st in subject_stats.items()},
                "results": results,
            }, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
