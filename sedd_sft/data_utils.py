import torch


def compact_tensor_dict(data):
    """Clone tensor views before torch.save so small splits do not retain huge storage."""
    compact = {}
    for key, value in data.items():
        if torch.is_tensor(value):
            compact[key] = value.contiguous().clone()
        else:
            compact[key] = value
    return compact


def save_compact(data, path):
    torch.save(compact_tensor_dict(data), path)
