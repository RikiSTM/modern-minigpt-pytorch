from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    

class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention module for a Decoder-Only Transformer."""

    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()

        # Ensure embedding dimension can be evenly split across all attention heads
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Separate linear projections for Q, K, V, and final output mixing (W_O).
        # bias=False follows modern LLM architectures (e.g., LLaMA, PaLM) for cleaner training.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Precompute the lower-triangular causal mask of shape (1, 1, block_size, block_size)
        # so it broadcasts cleanly across (Batch, Heads, T, T).
        # Registered as a buffer: moves with the model's device, but is NOT updated by gradients.
        causal_mask = torch.tril(torch.ones(block_size, block_size)).view(
            1, 1, block_size, block_size
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Causal Multi-Head Self-Attention.

        Args:
            x: Input tensor of shape (B, T, C) where B is batch size,
            T is sequence length, and C is embedding dimension (d_model).

        Returns:
            Output tensor of shape (B, T, C) after head mixing via W_O.
        """
        B, T, C = x.shape

        # Step 1: Project input into Q, K, V and split C into (n_heads, head_dim).
        # Transpose swaps T and n_heads so each head computes attention independently.
        # Shape: (B, T, C) -> (B, T, H, d_head) -> (B, H, T, d_head)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Step 2: Compute raw attention scores via scaled dot-product.
        # Transpose the last two dims of K to align (T, d_head) @ (d_head, T) -> (T, T).
        # Scale by 1 / sqrt(head_dim) to keep dot-product variance stable before Softmax.
        # Shape: (B, H, T, T)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Step 3: Apply the causal mask to block future tokens.
        # Slice the precomputed mask to the current sequence length T and fill 0s with -inf.
        # Shape: (B, H, T, T)
        scores = scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float("-inf")
        )

        # Step 4: Convert masked scores into probabilities along the last dimension (keys),
        # then compute the weighted sum of Values (V).
        # Shape: (B, H, T, T) @ (B, H, T, d_head) -> (B, H, T, d_head)
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v

        # Step 5: Reassemble all heads (concat) and mix features with output projection (W_O).
        # contiguous() ensures memory layout is aligned before reshaping back to (B, T, C).
        # Shape: (B, H, T, d_head) -> (B, T, H, d_head) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(out)

        return out
    
    
class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network (MLP) applied independently to each token."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        # Standard GPT expansion factor (4x) to give the model higher capacity
        # to process features gathered by the attention layer.
        hidden_dim = 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape: (B, T, C) -> (B, T, 4*C) -> (B, T, C)
        return self.net(x)
    
    
class TransformerBlock(nn.Module):
    """Single Pre-Norm Decoder Block combining CausalSelfAttention and FeedForward."""

    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model, n_heads=n_heads, block_size=block_size
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model=d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm + Residual connection: shift token vectors without erasing original state
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
    
    
class MiniGPT(nn.Module):
    """Decoder-Only Transformer language model assembled from modular blocks."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        block_size: int,
    ) -> None:
        super().__init__()
        self.block_size = block_size

        # 1. Token + Positional Embeddings
        self.embedding = GPTEmbedding(
            vocab_size=vocab_size, d_model=d_model, block_size=block_size
        )

        # 2. Stack of N Pre-Norm Transformer Blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model, n_heads=n_heads, block_size=block_size
                )
                for _ in range(n_layers)
            ]
        )

        # 3. Final LayerNorm before projecting to vocabulary space
        self.ln_f = nn.LayerNorm(d_model)

        # 4. Output head projecting hidden states (d_model) to token scores (vocab_size)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Run a forward pass to produce next-token logits.

        Args:
            idx: Integer token IDs of shape (B, T).

        Returns:
            Raw unnormalized logits of shape (B, T, vocab_size).
        """
        # Shape: (B, T) -> (B, T, C)
        x = self.embedding(idx)

        # Pass sequentially through all Transformer layers: (B, T, C) -> (B, T, C)
        for block in self.blocks:
            x = block(x)

        # Final normalization and projection to vocab logits: (B, T, C) -> (B, T, vocab_size)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Autoregressively generate new token IDs given a conditioning prompt."""
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens to fit positional embeddings
            idx_cond = idx[:, -self.block_size :]

            # Forward pass and take logits from the last time step: (B, vocab_size)
            logits = self(idx_cond)[:, -1, :]

            # Convert logits to probabilities and sample the next token
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append sampled token to the running sequence: (B, T + 1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx