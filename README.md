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

## Architecture Progress

### 1. Sequential Data Pipeline (`src/dataset.py`)
* **Mechanism:** Uses a sliding-window approach over tokenized sequences to generate `(x, y)` pairs, where target `y` is shifted right by one token for next-token prediction.
* **Batching:** Outputs 2D integer tensors of shape `(B, T)` (`Batch Size`, `Sequence Length`).

### 2. Token & Positional Embedding (`src/model.py` — `GPTEmbedding`)
* **Token Lookup:** Maps each discrete token ID in `(B, T)` to a dense vector of size `C` (`d_model`), expanding the tensor shape to `(B, T, C)`.
* **Positional Encoding:** Generates sequence indices `0..T-1` on the active input device (`idx.device`), maps them to learned positional vectors `(T, C)`, and fuses them via element-wise addition with broadcasting.
* **Boundary Guard:** Enforces a strict `seq_len <= block_size` check, raising a `ValueError` on context-window overflow.

### 3. Verification
* Verified via `pytest` (`uv run python -m pytest -v`) covering sliding-window alignment, `(B, T, C)` output tensor shapes, `float32` dtype integrity, and `block_size` overflow guards.

#### Running Tests
```bash
PYTHONPATH=src pytest -v


#### Running Tests
```bash
uv run python pytest -v
```

## Quick Setup
```bash
uv sync
```