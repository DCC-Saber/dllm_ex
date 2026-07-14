"""
Prepare Alpaca 52K dataset for SEDD-SFT.

Reads raw Alpaca JSON, tokenizes with GPT-2 tokenizer,
constructs input_ids / cond_mask / loss_mask / attention_mask,
and saves as .pt files.

Usage:
    python scripts/prepare_sft_data.py \
        --input-json /path/to/alpaca_data.json \
        --output-dir /path/to/processed/alpaca_legacy_384 \
        --tokenizer-dir /path/to/gpt2-medium \
        --max_length 1024 \
        --max_prompt_len 384
"""

import argparse
import json
import os
import sys
import torch
from transformers import GPT2TokenizerFast

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from sedd_sft.data_utils import save_compact


PROMPT_NO_INPUT = "User:\n{instruction}\n\nAssistant:\n"
PROMPT_WITH_INPUT = "User:\n{instruction}\n\nInput:\n{input}\n\nAssistant:\n"
LEGACY_PROMPT_NO_INPUT = "Instruction:\n{instruction}\n\nResponse:\n"
LEGACY_PROMPT_WITH_INPUT = (
    "Instruction:\n{instruction}\n\nInput:\n{input}\n\nResponse:\n"
)


def build_prompt(example, template="chat"):
    if template == "chat":
        no_input, with_input = PROMPT_NO_INPUT, PROMPT_WITH_INPUT
    elif template == "legacy":
        no_input, with_input = LEGACY_PROMPT_NO_INPUT, LEGACY_PROMPT_WITH_INPUT
    else:
        raise ValueError(f"Unknown Alpaca template: {template}")
    if example.get("input", "").strip():
        return with_input.format(
            instruction=example["instruction"],
            input=example["input"],
        )
    return no_input.format(instruction=example["instruction"])


def tokenize_example(tokenizer, example, max_length, max_prompt_len, template="chat"):
    prompt_text = build_prompt(example, template=template)
    answer_text = example["output"].strip()

    prompt_ids = tokenizer.encode(prompt_text)
    answer_ids = tokenizer.encode(answer_text)

    # truncate prompt if too long
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    # answer takes remaining space
    max_answer_len = max_length - len(prompt_ids)
    if max_answer_len < 1:
        return [], [], [], [], prompt_text, answer_text
    answer_ids = answer_ids[: max_answer_len - 1] + [tokenizer.eos_token_id]

    seq_len = len(prompt_ids) + len(answer_ids)

    # build masks
    input_ids = prompt_ids + answer_ids
    cond_mask = [1] * len(prompt_ids) + [0] * len(answer_ids)
    loss_mask = [0] * len(prompt_ids) + [1] * len(answer_ids)
    attention_mask = [1] * seq_len

    # pad to max_length
    pad_len = max_length - seq_len
    pad_token_id = tokenizer.eos_token_id  # GPT-2 has no pad token
    input_ids += [pad_token_id] * pad_len
    cond_mask += [0] * pad_len
    loss_mask += [0] * pad_len
    attention_mask += [0] * pad_len

    return input_ids, cond_mask, loss_mask, attention_mask, prompt_text, answer_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--max_prompt_len", type=int, default=128)
    parser.add_argument("--template", choices=("chat", "legacy"), default="chat")
    parser.add_argument("--train_size", type=int, default=50000)
    parser.add_argument("--valid_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=1000)
    args = parser.parse_args()

    tokenizer = GPT2TokenizerFast.from_pretrained(
        args.tokenizer_dir,
        local_files_only=True,
    )
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} examples")

    all_input_ids = []
    all_cond_mask = []
    all_loss_mask = []
    all_attention_mask = []
    all_prompt_text = []
    all_answer_text = []

    skipped = 0
    for i, example in enumerate(data):
        input_ids, cond_mask, loss_mask, attention_mask, prompt_text, answer_text = (
            tokenize_example(
                tokenizer,
                example,
                args.max_length,
                args.max_prompt_len,
                template=args.template,
            )
        )
        # skip if answer is too short (less than 3 tokens)
        if sum(loss_mask) < 3:
            skipped += 1
            continue

        all_input_ids.append(input_ids)
        all_cond_mask.append(cond_mask)
        all_loss_mask.append(loss_mask)
        all_attention_mask.append(attention_mask)
        all_prompt_text.append(prompt_text)
        all_answer_text.append(answer_text)

    print(f"Skipped {skipped} examples with short answers")
    print(f"Remaining: {len(all_input_ids)} examples")

    # convert to tensors
    all_input_ids = torch.tensor(all_input_ids, dtype=torch.long)
    all_cond_mask = torch.tensor(all_cond_mask, dtype=torch.long)
    all_loss_mask = torch.tensor(all_loss_mask, dtype=torch.long)
    all_attention_mask = torch.tensor(all_attention_mask, dtype=torch.long)

    # shuffle deterministically
    torch.manual_seed(42)
    perm = torch.randperm(len(all_input_ids))
    all_input_ids = all_input_ids[perm]
    all_cond_mask = all_cond_mask[perm]
    all_loss_mask = all_loss_mask[perm]
    all_attention_mask = all_attention_mask[perm]
    all_prompt_text = [all_prompt_text[i] for i in perm]
    all_answer_text = [all_answer_text[i] for i in perm]

    # split
    n = len(all_input_ids)
    total = args.train_size + args.valid_size + args.test_size
    if total > n:
        print(f"Warning: requested {total} but only have {n}, adjusting splits")
        args.train_size = n - args.valid_size - args.test_size

    train_end = args.train_size
    valid_end = train_end + args.valid_size
    test_end = valid_end + args.test_size

    # save train
    save_compact(
        {
            "input_ids": all_input_ids[:train_end],
            "cond_mask": all_cond_mask[:train_end],
            "loss_mask": all_loss_mask[:train_end],
            "attention_mask": all_attention_mask[:train_end],
        },
        f"{args.output_dir}/train.pt",
    )

    # save valid with text
    save_compact(
        {
            "input_ids": all_input_ids[train_end:valid_end],
            "cond_mask": all_cond_mask[train_end:valid_end],
            "loss_mask": all_loss_mask[train_end:valid_end],
            "attention_mask": all_attention_mask[train_end:valid_end],
            "prompt_text": all_prompt_text[train_end:valid_end],
            "answer_text": all_answer_text[train_end:valid_end],
        },
        f"{args.output_dir}/valid.pt",
    )

    # save test with text
    save_compact(
        {
            "input_ids": all_input_ids[valid_end:test_end],
            "cond_mask": all_cond_mask[valid_end:test_end],
            "loss_mask": all_loss_mask[valid_end:test_end],
            "attention_mask": all_attention_mask[valid_end:test_end],
            "prompt_text": all_prompt_text[valid_end:test_end],
            "answer_text": all_answer_text[valid_end:test_end],
        },
        f"{args.output_dir}/test.pt",
    )

    print(f"Saved: train={train_end}, valid={args.valid_size}, test={args.test_size}")

    # verify a sample
    sample_idx = 0
    print("\n--- Sample verification ---")
    print(f"Prompt: {all_prompt_text[sample_idx][:200]}")
    print(f"Answer: {all_answer_text[sample_idx][:200]}")
    ids = all_input_ids[sample_idx].tolist()
    decoded = tokenizer.decode([t for t in ids if t != tokenizer.eos_token_id])
    print(f"Decoded (first 500): {decoded[:500]}")
    print(f"cond_mask sum: {all_cond_mask[sample_idx].sum().item()}")
    print(f"loss_mask sum: {all_loss_mask[sample_idx].sum().item()}")
    print(f"attention_mask sum: {all_attention_mask[sample_idx].sum().item()}")


if __name__ == "__main__":
    main()
