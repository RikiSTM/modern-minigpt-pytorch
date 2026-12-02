from __future__ import annotations

import pytest
import torch

# Adjust the import path if dataset.py lives inside a package (e.g., src.dataset)
from dataset import TextDataset, create_dataloaders, train_val_split


def test_train_val_split() -> None:
    """Verify sequential 90/10 split and int64 tensor dtype."""
    token_ids = list(range(10))
    train_data, val_data = train_val_split(token_ids, train_ratio=0.9)

    # Check split lengths and exact sequential values
    assert len(train_data) == 9
    assert len(val_data) == 1
    assert torch.equal(train_data, torch.arange(0, 9, dtype=torch.long))
    assert torch.equal(val_data, torch.tensor([9], dtype=torch.long))
    assert train_data.dtype == torch.long


def test_text_dataset_shift_and_length() -> None:
    """Verify sliding-window length and 1-token right shift for target y."""
    tokens = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
    dataset = TextDataset(tokens, block_size=3)

    # Length must be len(tokens) - block_size = 2
    assert len(dataset) == 2

    # First window: x = [10, 20, 30], y = [20, 30, 40]
    x, y = dataset[0]
    assert torch.equal(x, torch.tensor([10, 20, 30], dtype=torch.long))
    assert torch.equal(y, torch.tensor([20, 30, 40], dtype=torch.long))


def test_text_dataset_raises_on_short_input() -> None:
    """Verify ValueError is raised when token length is not greater than block_size."""
    short_tokens = torch.tensor([1, 2, 3], dtype=torch.long)

    with pytest.raises(ValueError):
        TextDataset(short_tokens, block_size=3)


def test_create_dataloaders_batch_shapes() -> None:
    """Verify train and validation DataLoaders yield (B, T) tensors."""
    token_ids = list(range(100))
    batch_size = 2
    block_size = 4

    train_loader, val_loader = create_dataloaders(
        token_ids=token_ids,
        block_size=block_size,
        batch_size=batch_size,
        train_ratio=0.9,
    )

    # Pull one batch from each loader and verify (B, T) dimensions
    train_x, train_y = next(iter(train_loader))
    val_x, val_y = next(iter(val_loader))

    assert train_x.shape == (batch_size, block_size)
    assert train_y.shape == (batch_size, block_size)
    assert val_x.shape == (batch_size, block_size)
    assert val_y.shape == (batch_size, block_size)
    assert train_x.dtype == torch.long