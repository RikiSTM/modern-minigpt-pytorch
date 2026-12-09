# Modern Mini-GPT from Scratch (PyTorch)

Instead of wrapping an external LLM API, this project builds a modern **Decoder-Only Transformer** from scratch in PyTorch—covering every piece from raw text streaming and tokenization to multi-head causal attention, training, and standalone inference on Apple Silicon (**MPS**).

Trained on a **2 MB subset of TinyStories**, the repository focuses on connecting abstract Transformer theory directly to observable training behavior, latent space geometry, and clean software engineering.

---

## Empirical Evaluation & Representation Learning

Rather than treating training as a black box, I scaled this MiniGPT incrementally across runs (`~87` unique characters). Watching the output evolve from random noise into readable story openings made the mechanics of language modeling concrete.

*(Baseline at Step 0 started at Val Loss `4.47` and Perplexity `87.42`—matching uniform random guessing across the ~87-character vocabulary.)*

| Setup | Sample Output (Prompt: `"Once "`) | What the Model Learned |
| :--- | :--- | :--- |
| `2 Layers, d=64`<br>200 steps (`~5%` data) | `"Once in nagly ay grak tim..."` | Spacing, cadence, and capitalization after periods *(Val Loss `2.09` / PPL `8.10`)*. |
| `2 Layers, d=64`<br>1,000 steps (`~2` epochs) | `"Once must a pup not a bird..."` | Real English words, though sentence grammar still breaks *(Val Loss `1.53` / PPL `4.61`)*. |
| `4 Layers, d=128`<br>1,000 steps (`~2` epochs) | `"Once upon a time, there... He were with having and mummy..."` | Coherent story openings, pronouns, and multi-word syntax. |

### From Babbling to Words: The Data Coverage Trap
At 200 steps, the gibberish output looked like a broken model, yet it was simply under-trained. With `batch_size=16` and `block_size=32`, the model had only seen ~102K characters—barely **5% of the 2 MB dataset**. Scaling the window to `64 × 64` for 1,000 steps (~2 full epochs) gave it enough exposure to lock onto real vocabulary like `pup`, `bird`, and `dog`.

### Why Capacity Matters: Vector Space & Latent Space
Even after reading the dataset twice, the 2-layer `d_model=64` model hit a classic **high-bias (underfitting)** ceiling—producing mangled spellings like `"woith"` and `"qainy"`. Its vector space was too narrow, forcing spelling and grammar features to collide (*feature superposition*).

Widening the embedding to `d_model=128` (split across 4 attention heads of `head_dim=32`) and doubling the depth to 4 layers unlocked a clear hierarchy in **latent space**: lower layers focused on assembling characters into clean words, while upper layers had room to compose full story phrases like `"Once upon a time, there..."`.

### Staying General & Choosing the Right Tokenizer
On a compact 2 MB corpus, scaling too far carries the opposite risk—**overfitting (high variance)**, where `Train Loss` drops near zero while `Val Loss` climbs as the model memorizes passages verbatim. Monitoring the train–validation gap ensures the model learns grammar rather than copy-pasting.

That same scale constraint drove the choice of a **character-level tokenizer**. With `~87` characters at `d_model=128`, the embedding table costs only `~11K` parameters, keeping almost the entire parameter budget inside the Transformer blocks. A standard 50K BPE vocabulary would spend `6.4M` parameters on embeddings alone—overwhelming the model and causing instant overfitting on 2 MB of text.

### Staying General & Choosing the Right Tokenizer
On a compact 2 MB corpus, scaling too far carries the opposite risk—**overfitting (high variance)**, where `Train Loss` drops near zero while `Val Loss` climbs as the model memorizes passages verbatim. Monitoring the train–validation gap ensures the model learns grammar rather than copy-pasting.

That same scale constraint drove the choice of a **character-level tokenizer** over word-level or subword (BPE) approaches. A word-level tokenizer inflates the vocabulary and breaks on unseen words or typos, while a standard 50K BPE vocabulary would spend `6.4M` parameters on embeddings alone (`50K × 128`)—overwhelming a small model and causing instant overfitting on 2 MB of text. Keeping the vocabulary at `~87` characters limits the embedding table to just `~11K` parameters, keeping almost the entire capacity inside the Transformer blocks.

This choice comes with a deliberate **trade-off**: sequences become much longer—a 64-token context window covers only about 10–12 words—and the model must spend extra capacity learning spelling from scratch. For a 2 MB laptop-scale experiment, however, paying that sequence-length cost is far better than starving or overfitting the embedding layer.

---

## Data & Tokenization Pipeline

To keep experiments fast and reproducible on a laptop, `src/prepare_data.py` streams only the first **2 MB** of TinyStories and slices cleanly at the `<|endoftext|>` boundary—avoiding a ~2 GB download while ensuring no story is cut off mid-sentence.

From there, `src/tokenizer.py` converts raw text into integer IDs using a custom character-level vocabulary (`~87` tokens), keeping the embedding matrix lightweight and proportional to the corpus. Finally, `src/dataset.py` prepares training batches cleanly: `train_val_split` separates the sequence chronologically (90% train / 10% validation) to prevent story leakage, `TextDataset` slides a `block_size` window to generate 1-step shifted `(x, y)` next-token pairs (raising a `ValueError` on undersized inputs), and `create_dataloaders` handles shuffled training batches and deterministic validation passes.

---

## Model Architecture (`src/model.py`)

Under the hood, `MiniGPT` mirrors the core building blocks of modern LLMs—combining Pre-Norm residual connections, bias-free attention projections, and causal masking so the model never peeks at future tokens.

*   **`GPTEmbedding`:** Maps token IDs `(B, T)` to dense vectors `(B, T, C)`, adds learned positional embeddings `(T, C)` on the active device, and guards against `seq_len > block_size` overflows.
*   **`CausalSelfAttention`:** Multi-head scaled dot-product attention with independent `Q`, `K`, `V`, and `O` projections (`bias=False`) plus a registered lower-triangular `causal_mask` buffer.
*   **`FeedForward`:** Position-wise MLP with a `4x` hidden expansion factor and `GELU` activation.
*   **`TransformerBlock` & `MiniGPT`:** Stacks `n_layers` Pre-Norm blocks (`LayerNorm → Attention → Residual`, then `LayerNorm → FFN → Residual`), applies a final `LayerNorm`, and projects to vocabulary logits via `lm_head`.

| Stage | Operation | Output Shape |
| :--- | :--- | :--- |
| Input | Token IDs | `(B, T)` |
| Embedding | `GPTEmbedding` | `(B, T, C)` |
| Decoder Stack | `n_layers × TransformerBlock` | `(B, T, C)` |
| Output Head | `ln_f` → `lm_head` | `(B, T, vocab_size)` |

---

## Quick Start

### 1. Setup
```bash
uv sync
```

### 2. Run Unit Tests
Automated `pytest` checks verify sliding-window alignment, `(B, T, C)` tensor shapes, `float32` dtype integrity, and `block_size` overflow guards:
```bash
uv run python -m pytest -v
```

### 3. Train & Save Checkpoint
Automatically selects the best available accelerator (`CUDA` → Apple Silicon `MPS` → `CPU`) and saves weights, architecture `config`, and vocabulary mappings (`stoi`, `itos`) to `checkpoints/minigpt.pt`:
```bash
uv run python -m src.train
```

### 4. Generate Text (Standalone Inference)
Training and inference are decoupled so you can iterate on prompts without retraining. Edit the `prompt` variable inside `src/generate.py` (defaults to `"Once "`), then run:
```bash
uv run python -m src.generate
```

---

## Sanity-Check Convergence Log
Before scaling to TinyStories, end-to-end optimization was verified on a small character-level sanity corpus (`d_model=64`, `n_heads=4`, `n_layers=2`, `block_size=32`, `AdamW`, `lr=3e-3`):

| Step | Validation Loss | Perplexity |
| :---: | :---: | :---: |
| 0 | 3.2676 | 26.25 |
| 50 | 0.8414 | 2.32 |
| 100 | 0.2048 | 1.23 |
| 200 | 0.1089 | 1.12 |

## Dataset & License
Dataset: Trained on a 2 MB subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan & Li, 2023, Microsoft Research), used under the `CDLA-Sharing-1.0` open data license.