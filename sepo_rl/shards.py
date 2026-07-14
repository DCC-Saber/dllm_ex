import bisect
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class ShardedTensorDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        with (self.root / "manifest.json").open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self.shards = manifest["shards"]
        self.offsets = []
        total = 0
        for shard in self.shards:
            total += int(shard["count"])
            self.offsets.append(total)
        if total != int(manifest["total_examples"]):
            raise ValueError("shard counts do not match total_examples")
        self.total_examples = total
        self._cached_index = None
        self._cached_tensors = None

    def __len__(self):
        return self.total_examples

    def _load_shard(self, shard_index):
        if self._cached_index != shard_index:
            path = self.root / self.shards[shard_index]["path"]
            self._cached_tensors = torch.load(path, map_location="cpu", weights_only=True)
            self._cached_index = shard_index
        return self._cached_tensors

    def __getitem__(self, index):
        if index < 0:
            index += self.total_examples
        if index < 0 or index >= self.total_examples:
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.offsets, index)
        shard_start = 0 if shard_index == 0 else self.offsets[shard_index - 1]
        item_index = index - shard_start
        tensors = self._load_shard(shard_index)
        item = {}
        for name, tensor in tensors.items():
            value = tensor[item_index]
            if name.endswith("attention_mask"):
                value = value.bool()
            elif value.dtype == torch.int32:
                value = value.long()
            item[name] = value
        return item


def stack_examples(examples):
    if not examples:
        raise ValueError("cannot stack an empty shard")
    names = tuple(examples[0])
    if any(tuple(example) != names for example in examples):
        raise ValueError("all examples in a shard must share the same fields")
    return {
        name: torch.stack([example[name] for example in examples])
        for name in names
    }


def write_tensor_shard(path, examples):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stack_examples(examples), path)
    return len(examples)
