#!/usr/bin/env python
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sepo_rl.constants import COMPLETION_TOKENS, MAX_PROMPT_TOKENS, MAX_SEQUENCE_TOKENS
from sepo_rl.tokenize_data import prepare_sepo_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse and tokenize fully downloaded HH-RLHF assets."
    )
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard-size", type=int, default=4096)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(
        args.tokenizer_dir,
        local_files_only=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    manifest = prepare_sepo_dataset(
        raw_root=args.raw_dir,
        output_root=args.output_dir,
        tokenizer=tokenizer,
        workers=args.workers,
        shard_size=args.shard_size,
        max_length=MAX_SEQUENCE_TOKENS,
        prompt_limit=MAX_PROMPT_TOKENS,
        answer_limit=COMPLETION_TOKENS,
    )
    print(json_summary(manifest))


def json_summary(manifest):
    import json
    return json.dumps({
        "raw_counts": manifest["raw_counts"],
        "accepted_counts": manifest["accepted_counts"],
        "pool_counts": manifest["pool_counts"],
        "unique_prompt_counts": manifest["unique_prompt_counts"],
        "rejection_counts": manifest["rejection_counts"],
    }, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
