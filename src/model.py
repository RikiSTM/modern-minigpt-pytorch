from __future__ import annotations

import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):
    """Combines learned token embeddings with learned positional embeddings."""

    def __init__(self, vocab_size: int, d_model: int, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size

        # Lookup table mapping each token ID to a d_model-dimensional vector
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # Lookup table mapping each sequence position (0..block_size-1) to a vector
        self.position_embedding = nn.Embedding(block_size, d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Transform (B, T) token IDs into (B, T, C) embedded representations."""
        _, seq_len = idx.shape

        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
            )

        # Look up semantic vectors: shape (B, T, C)
        tok_emb = self.token_embedding(idx)

        # Create position indices on the same device as input: shape (T,) -> (T, C)
        positions = torch.arange(seq_len, device=idx.device)
        pos_emb = self.position_embedding(positions)

        # Broadcast (T, C) across the batch dimension and sum -> (B, T, C)
        return tok_emb + pos_emb