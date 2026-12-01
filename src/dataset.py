from __future__ import annotations

import torch
from torch.utils.data import Dataset


def train_val_split(
    token_ids: list[int],
    train_ratio: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split token IDs sequentially into train and validation tensors."""
    data = torch.tensor(token_ids, dtype=torch.long)
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]


class TextDataset(Dataset):
    """PyTorch Dataset that yields shifted (x, y) token sequences."""

    def __init__(self, tokens: torch.Tensor, block_size: int) -> None:
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return x, y