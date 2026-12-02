# Modern Mini-GPT from Scratch (PyTorch)

A from-scratch PyTorch implementation of a modern Decoder-Only Transformer (Pre-Norm, SwiGLU) trained on TinyShakespeare, featuring controlled architectural ablation studies.

## Architecture & Evaluation Plan
- **Core Model:** Decoder-Only Pre-Norm Transformer, Causal Multi-Head Attention, SwiGLU FFN.
- **Evaluation:** Train vs. Val Loss, Perplexity, and Controlled Ablation Study.

# Data & Tokenization
- **Streaming Dataset (`src/prepare_data.py`):** Streams the first 2 MB subset of TinyStories and cleanly truncates at the `<|endoftext|>` boundary, avoiding the need to download the full ~2 GB dataset.
- **Custom `CharTokenizer` (`src/tokenizer.py`):** Built from scratch (~90 tokens) instead of using a pre-built BPE tokenizer like `tiktoken` (~50k tokens) to keep the embedding matrix proportional to the 2 MB corpus and prevent undertrained embeddings.
- **Autoregressive Dataset (`src/dataset.py`):** Splits token sequences sequentially (90/10 train/val) to prevent story leakage across splits, and uses a sliding-window PyTorch `Dataset` to yield 1-step shifted `(x, y)` pairs for next-token prediction.

## Data Pipeline (`src/dataset.py`)

Prepares raw token IDs into PyTorch `(B, T)` batches for causal language modeling:

- **Sequential Split (`train_val_split`):** Splits token IDs into 90% train / 10% validation `torch.long` tensors without data leakage.
- **Sliding Window (`TextDataset`):** Yields shifted `(x, y)` pairs of length `block_size`, where target `y` is offset by `+1` token. Raises a `ValueError` if input length is not greater than `block_size`.
- **Batching (`create_dataloaders`):** Wraps datasets in PyTorch `DataLoader` (`shuffle=True` for training, `shuffle=False` for validation).

#### Running Tests
```bash
PYTHONPATH=src pytest -v


## Quick Setup
```bash
uv sync
```