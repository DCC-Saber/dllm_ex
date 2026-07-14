import gzip
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch

from sepo_rl.hh_data import (
    PreferenceParseError,
    assign_source_halves,
    deduplicate_preferences,
    parse_preference,
)
from sepo_rl.manifest import sha256_file, write_json_atomic
from sepo_rl.shards import write_tensor_shard


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def encode_prompt(tokenizer, prompt, max_prompt_tokens):
    token_ids = _encode(tokenizer, prompt)
    return token_ids[-max_prompt_tokens:]


def _encode_answer(tokenizer, answer, answer_limit):
    if answer_limit < 1:
        raise ValueError("answer_limit must be positive")
    answer_ids = _encode(tokenizer, answer)
    return answer_ids[:max(0, answer_limit - 1)] + [tokenizer.eos_token_id]


def _pad_sequence(token_ids, max_length, pad_token_id):
    if len(token_ids) > max_length:
        raise ValueError("token sequence exceeds max_length")
    input_ids = torch.full((max_length,), pad_token_id, dtype=torch.int32)
    attention_mask = torch.zeros((max_length,), dtype=torch.uint8)
    if token_ids:
        input_ids[:len(token_ids)] = torch.tensor(token_ids, dtype=torch.int32)
        attention_mask[:len(token_ids)] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "length": torch.tensor(len(token_ids), dtype=torch.int32),
    }


def encode_sft_example(tokenizer, prompt, answer, max_length=768,
                       prompt_limit=640, answer_limit=128):
    prompt_ids = encode_prompt(tokenizer, prompt, prompt_limit)
    answer_ids = _encode_answer(tokenizer, answer, answer_limit)
    token_ids = prompt_ids + answer_ids
    if len(token_ids) > max_length:
        prompt_ids = prompt_ids[-max(0, max_length - len(answer_ids)):]
        token_ids = prompt_ids + answer_ids
    encoded = _pad_sequence(token_ids, max_length, tokenizer.pad_token_id)
    encoded["prompt_length"] = torch.tensor(len(prompt_ids), dtype=torch.int32)
    return encoded


def encode_reward_pair(tokenizer, prompt, chosen, rejected,
                       prompt_limit=640, answer_limit=128):
    prompt_ids = encode_prompt(tokenizer, prompt, prompt_limit)
    chosen_ids = _encode_answer(tokenizer, chosen, answer_limit)
    rejected_ids = _encode_answer(tokenizer, rejected, answer_limit)
    if chosen_ids == rejected_ids:
        return None

    max_length = prompt_limit + answer_limit
    chosen_encoded = _pad_sequence(
        prompt_ids + chosen_ids,
        max_length,
        tokenizer.pad_token_id,
    )
    rejected_encoded = _pad_sequence(
        prompt_ids + rejected_ids,
        max_length,
        tokenizer.pad_token_id,
    )
    return {
        "chosen_input_ids": chosen_encoded["input_ids"],
        "chosen_attention_mask": chosen_encoded["attention_mask"],
        "chosen_length": chosen_encoded["length"],
        "rejected_input_ids": rejected_encoded["input_ids"],
        "rejected_attention_mask": rejected_encoded["attention_mask"],
        "rejected_length": rejected_encoded["length"],
        "prompt_length": torch.tensor(len(prompt_ids), dtype=torch.int32),
    }


def encode_sepo_prompt(tokenizer, prompt, prompt_limit=640):
    prompt_ids = encode_prompt(tokenizer, prompt, prompt_limit)
    return _pad_sequence(prompt_ids, prompt_limit, tokenizer.pad_token_id)


def _preference_files(raw_root):
    raw_root = Path(raw_root)
    for source_dir in sorted(raw_root.iterdir()):
        if not source_dir.is_dir() or source_dir.name.startswith("."):
            continue
        if source_dir.name == "red-team-attempts":
            continue
        for split in ("train", "test"):
            path = source_dir / f"{split}.jsonl.gz"
            if path.is_file():
                yield source_dir.name, split, path


def _read_preferences(raw_root):
    records = defaultdict(list)
    raw_counts = Counter()
    rejection_counts = Counter()
    for source, split, path in _preference_files(raw_root):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                raw_counts[split] += 1
                try:
                    value = json.loads(line)
                    record = parse_preference(
                        value["chosen"],
                        value["rejected"],
                        source=source,
                        split=split,
                    )
                except (KeyError, json.JSONDecodeError, PreferenceParseError) as error:
                    rejection_counts[f"{type(error).__name__}: {error}"] += 1
                    continue
                records[split].append(record)
                if raw_counts[split] % 2000 == 0:
                    print(
                        f"parsed split={split} rows={raw_counts[split]:,} "
                        f"accepted={len(records[split]):,} file={path.name}:{line_number}",
                        flush=True,
                    )
    return records, raw_counts, rejection_counts


def _prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _deduplicate_prompts(records):
    unique = []
    seen = set()
    for record in records:
        prompt_hash = _prompt_hash(record.prompt)
        if prompt_hash in seen:
            continue
        seen.add(prompt_hash)
        unique.append(record)
    return unique


def _write_encoded_dataset(root, records, encoder, workers, shard_size):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shard_entries = []
    metadata_path = root / "records.jsonl"
    buffer = []
    total_examples = 0
    dropped_examples = 0

    def flush_buffer():
        nonlocal buffer
        if not buffer:
            return
        shard_index = len(shard_entries)
        shard_path = root / f"part-{shard_index:05d}.pt"
        count = write_tensor_shard(shard_path, buffer)
        shard_entries.append({
            "path": shard_path.name,
            "count": count,
            "size": shard_path.stat().st_size,
            "sha256": sha256_file(shard_path),
        })
        buffer = []

    executor = None
    if workers > 1:
        executor = ThreadPoolExecutor(max_workers=workers)
        encoded_values = executor.map(encoder, records)
    else:
        encoded_values = map(encoder, records)

    try:
        with metadata_path.open("w", encoding="utf-8", newline="\n") as metadata:
            for record, encoded in zip(records, encoded_values):
                if encoded is None:
                    dropped_examples += 1
                    continue
                metadata.write(json.dumps({
                    "record_id": record.record_id,
                    "content_hash": record.content_hash,
                    "prompt_hash": _prompt_hash(record.prompt),
                    "source": record.source,
                }, sort_keys=True) + "\n")
                buffer.append(encoded)
                total_examples += 1
                if len(buffer) >= shard_size:
                    flush_buffer()
            flush_buffer()
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    manifest = {
        "format_version": 1,
        "total_examples": total_examples,
        "dropped_examples": dropped_examples,
        "metadata": {
            "path": metadata_path.name,
            "size": metadata_path.stat().st_size,
            "sha256": sha256_file(metadata_path),
        },
        "shards": shard_entries,
    }
    write_json_atomic(root / "manifest.json", manifest)
    return manifest


def prepare_sepo_dataset(raw_root, output_root, tokenizer, workers=12,
                         shard_size=4096, max_length=768, prompt_limit=640,
                         answer_limit=128):
    records, raw_counts, rejection_counts = _read_preferences(raw_root)
    train_records, train_duplicates = deduplicate_preferences(records["train"])
    test_records, test_duplicates = deduplicate_preferences(records["test"])

    train_hashes = {record.content_hash for record in train_records}
    filtered_test = [
        record for record in test_records
        if record.content_hash not in train_hashes
    ]
    cross_split_duplicates = len(test_records) - len(filtered_test)
    test_records = filtered_test

    train_pools = assign_source_halves(train_records)
    test_pools = assign_source_halves(test_records)
    train_prompts = _deduplicate_prompts(train_pools["a"])
    test_prompts = _deduplicate_prompts(test_pools["a"])

    output_root = Path(output_root)
    staging_root = output_root.with_name(f"{output_root.name}.staging")
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True)

    sft_encoder = lambda record: encode_sft_example(
        tokenizer,
        record.prompt,
        record.chosen,
        max_length=max_length,
        prompt_limit=prompt_limit,
        answer_limit=answer_limit,
    )
    reward_encoder = lambda record: encode_reward_pair(
        tokenizer,
        record.prompt,
        record.chosen,
        record.rejected,
        prompt_limit=prompt_limit,
        answer_limit=answer_limit,
    )
    prompt_encoder = lambda record: encode_sepo_prompt(
        tokenizer,
        record.prompt,
        prompt_limit=prompt_limit,
    )

    artifact_manifests = {}
    datasets = (
        ("gpt2_sft", "train", train_pools["a"], sft_encoder),
        ("gpt2_sft", "valid", test_pools["a"], sft_encoder),
        ("reward_model", "train", train_pools["b"], reward_encoder),
        ("reward_model", "valid", test_pools["b"], reward_encoder),
        ("sepo_prompts", "train", train_prompts, prompt_encoder),
        ("sepo_prompts", "valid", test_prompts, prompt_encoder),
    )
    for dataset_name, split, split_records, encoder in datasets:
        print(
            f"encoding dataset={dataset_name} split={split} "
            f"records={len(split_records):,} workers={workers}",
            flush=True,
        )
        artifact_manifests[f"{dataset_name}/{split}"] = _write_encoded_dataset(
            staging_root / dataset_name / split,
            split_records,
            encoder,
            workers=workers,
            shard_size=shard_size,
        )

    manifest = {
        "format_version": 1,
        "configuration": {
            "max_length": max_length,
            "prompt_limit": prompt_limit,
            "answer_limit": answer_limit,
            "shard_size": shard_size,
            "workers": workers,
        },
        "raw_counts": dict(sorted(raw_counts.items())),
        "accepted_counts": {
            "train": len(train_records),
            "test": len(test_records),
        },
        "duplicate_counts": {
            "train": train_duplicates,
            "test": test_duplicates,
            "cross_split": cross_split_duplicates,
        },
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "pool_counts": {
            "train": {"a": len(train_pools["a"]), "b": len(train_pools["b"])},
            "test": {"a": len(test_pools["a"]), "b": len(test_pools["b"])},
        },
        "unique_prompt_counts": {
            "train": len(train_prompts),
            "test": len(test_prompts),
        },
        "record_hashes": {
            "train": sorted(record.content_hash for record in train_records),
            "test": sorted(record.content_hash for record in test_records),
        },
        "artifacts": artifact_manifests,
    }
    write_json_atomic(staging_root / "manifest.json", manifest)

    if output_root.exists():
        shutil.rmtree(output_root)
    os.replace(staging_root, output_root)
    return manifest
