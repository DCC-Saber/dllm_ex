import torch
from torch.utils.data import Dataset


class AlpacaSFTDataset(Dataset):
    """
    Loads pre-tokenized Alpaca data with masks.
    Each sample: {input_ids, cond_mask, loss_mask, attention_mask}
    """

    def __init__(self, data_path):
        data = torch.load(data_path)
        self.input_ids = data["input_ids"]        # [N, L]
        self.cond_mask = data["cond_mask"]        # [N, L]
        self.loss_mask = data["loss_mask"]        # [N, L]
        self.attention_mask = data["attention_mask"]  # [N, L]

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "cond_mask": self.cond_mask[idx],
            "loss_mask": self.loss_mask[idx],
            "attention_mask": self.attention_mask[idx],
        }
