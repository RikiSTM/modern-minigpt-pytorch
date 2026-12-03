import pytest
import torch

from src.model import GPTEmbedding


def test_gpt_embedding_output_shape() -> None:
    """Verify GPTEmbedding transforms 2D token IDs (B, T) into 3D vectors (B, T, C)."""
    # Define minimal hyperparameters to keep unit tests fast and deterministic
    vocab_size = 50
    d_model = 16
    block_size = 8
    batch_size = 2
    seq_len = 5  # Valid length since seq_len <= block_size

    # Instantiate the embedding module (allocates token and position lookup tables)
    embedding_layer = GPTEmbedding(
        vocab_size=vocab_size,
        d_model=d_model,
        block_size=block_size,
    )

    # Simulate a 2D batch of token IDs from DataLoader with shape (B, T)
    # PyTorch nn.Embedding strictly requires integer indices (torch.long / int64)
    idx = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        dtype=torch.long,
    )

    # Run forward pass: token lookup + positional lookup via broadcasting
    output = embedding_layer(idx)

    # Assert the output tensor expands from 2D (B, T) to 3D (B, T, C)
    assert output.shape == (batch_size, seq_len, d_model), (
        f"Expected output shape {(batch_size, seq_len, d_model)}, "
        f"but got {tuple(output.shape)}"
    )

    # Assert output values are floating-point vectors, not integer IDs
    assert output.dtype == torch.float32


def test_gpt_embedding_exceeds_block_size() -> None:
    """Verify GPTEmbedding raises ValueError when input seq_len exceeds block_size."""
    # Configure a small context window (block_size = 8)
    vocab_size = 50
    d_model = 16
    block_size = 8
    batch_size = 2
    invalid_seq_len = block_size + 1  # Exceeds the maximum allowed position index

    embedding_layer = GPTEmbedding(
        vocab_size=vocab_size,
        d_model=d_model,
        block_size=block_size,
    )

    # Create an oversized input sequence of shape (2, 9)
    idx = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, invalid_seq_len),
        dtype=torch.long,
    )

    # Confirm the boundary guard catches the oversized sequence before lookup
    with pytest.raises(ValueError):
        embedding_layer(idx)