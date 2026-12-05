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


## Model Architecture (`src/model.py`)

`MiniGPT` is a modular, decoder-only Transformer implemented from scratch in PyTorch using modern LLM conventions (Pre-Norm residual blocks and bias-free linear projections).

### Core Components
- **`GPTEmbedding`**: Combines token embeddings and learned positional embeddings into `(B, T, d_model)`.
- **`CausalSelfAttention`**: Multi-head scaled dot-product attention with independent `Q`, `K`, `V`, and `O` projections (`bias=False`) and a registered lower-triangular `causal_mask` buffer to prevent future-token leakage.
- **`FeedForward`**: Position-wise MLP with a `4x` hidden expansion factor and `GELU` activation.
- **`TransformerBlock`**: Pre-Norm decoder block (`LayerNorm -> Attention -> Residual`, followed by `LayerNorm -> FFN -> Residual`).
- **`MiniGPT`**: Stacks `n_layers` Transformer blocks, applies a final `LayerNorm`, and projects hidden states to vocabulary logits via `lm_head`.

### Forward Pass Tensor Flow
| Stage | Operation | Output Shape |
| :--- | :--- | :--- |
| Input | Token IDs | `(B, T)` |
| Embedding | `GPTEmbedding` | `(B, T, C)` |
| Decoder Stack | `n_layers × TransformerBlock` | `(B, T, C)` |
| Output Head | `ln_f` → `lm_head` | `(B, T, vocab_size)` |


## Training, Evaluation & Inference (`src/train.py`)

Verified end-to-end convergence on a character-level sanity corpus (`d_model=64`, `n_heads=4`, `n_layers=2`, `block_size=32`, `AdamW`, `lr=3e-3`):

| Step | Validation Loss | Perplexity |
| :--- | :--- | :--- |
| 0 | 3.2676 | 26.25 |
| 50 | 0.8414 | 2.32 |
| 100 | 0.2048 | 1.23 |
| 200 | 0.1089 | 1.12 |

## Empirical Evaluation & Representation Learning

Instead of treating training as a black box, I trained this MiniGPT incrementally on a **2 MB subset of TinyStories** (`~87` unique characters) using Apple Silicon **MPS**. Watching the generated text evolve across runs turned abstract Transformer theory into something concrete and observable.

| Config | Steps & Data Seen | Val Loss / PPL | Sample Output (Prompt: `"Once "`) | What the Model Learned |
| :--- | :--- | :---: | :--- | :--- |
| `2L, d=64, 4H` | 200 steps (`~0.05` epoch) | `2.09` / `8.10` | `"Once in nagly ay grak tim..."` | Spacing, cadence, and capitalization after periods. |
| `2L, d=64, 4H` | 1,000 steps (`~2.0` epochs) | `1.53` / `4.61` | `"Once must a pup not a bird..."` | Real English words, though grammar still breaks. |
| `4L, d=128, 4H` | 1,000 steps (`~2.0` epochs) | *(insert log)* | `"Once upon a time, there... He were with having and mummy..."` | Story openings, pronouns, and multi-word syntax. |

*(At Step 0, Val Loss started at `4.47` and Perplexity at `87.42`—exactly matching uniform random guessing across the ~87-character vocabulary.)*

### From Babbling to Words: The Data Coverage Trap
At 200 steps, the gibberish output looked like a broken model, yet it was simply under-trained. With `batch_size=16` and `block_size=32`, the model had only seen ~102K characters—barely **5% of the 2 MB dataset**. Scaling the window to `64 × 64` for 1,000 steps (~2 full epochs) gave it enough exposure to lock onto real vocabulary like `pup`, `bird`, and `dog`.

### Why Capacity Matters: Vector Space & Latent Space
Even after reading the dataset twice, the 2-layer `d_model=64` model hit a classic **high-bias (underfitting)** ceiling—producing mangled spellings like `"woith"` and `"qainy"`. Its vector space was too narrow, forcing spelling and grammar features to collide (*feature superposition*). 

Widening the embedding to `d_model=128` (split across 4 attention heads of `head_dim=32`) and doubling the depth to 4 layers unlocked a clear hierarchy in **latent space**: lower layers focused on assembling characters into clean words, while upper layers had room to compose full story phrases like `"Once upon a time, there..."`.

### Staying General & Choosing the Right Tokenizer
On a compact 2 MB corpus, scaling too far carries the opposite risk—**overfitting (high variance)**, where `Train Loss` drops near zero while `Val Loss` climbs as the model memorizes passages verbatim. Keeping a close eye on the train–validation gap ensures the model learns grammar rather than copy-pasting.

That same scale constraint drove the choice of a **character-level tokenizer**. With `~87` characters at `d_model=128`, the embedding table costs only `~11K` parameters, keeping almost the entire parameter budget inside the Transformer blocks. A standard 50K BPE vocabulary would spend `6.4M` parameters on embeddings alone—overwhelming the model and causing instant overfitting on 2 MB of text.


## Quick Setup
```bash
uv sync
```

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

# Flow for training and inference 

Training and text generation are decoupled so you can iterate on prompts without retraining the model:

1. **Train and save checkpoint:**
   ```bash
   uv run python -m src.train

1. **Generate text:**
   Update prompt variable on generate script first, on default it use "Once " , a starting word for stories.

   ```bash
   uv run python -m src.generate


