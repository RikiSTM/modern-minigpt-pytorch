from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset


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
        # Ensure we have enough tokens to form at least one (x, y) pair
        if len(tokens) <= block_size:
            raise ValueError(
                f"Token length ({len(tokens)}) must be greater than block_size ({block_size})."
            )
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return x, y
    
    
def create_dataloaders(
    token_ids: list[int],
    block_size: int,
    batch_size: int,
    train_ratio: float = 0.9,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation DataLoaders from raw token IDs."""
    # Split raw token IDs into sequential train and validation tensors
    train_tokens, val_tokens = train_val_split(token_ids, train_ratio=train_ratio)

    # Wrap each split in a sliding-window Dataset
    train_dataset = TextDataset(train_tokens, block_size=block_size)
    val_dataset = TextDataset(val_tokens, block_size=block_size)

    # Shuffle training windows every epoch; keep validation order deterministic
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader