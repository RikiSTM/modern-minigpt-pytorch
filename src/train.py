import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import MiniGPT


def load_text(data_path: Path) -> str:
    """Read a raw UTF-8 text dataset from disk and fail fast if missing."""
    # Guard against typos or missing dataset files before starting training
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. Place your text file inside 'data/'."
        )

    # Explicitly use UTF-8 encoding to safely handle special punctuation across macOS and Windows
    return data_path.read_text(encoding="utf-8")


def build_dataset(text: str, train_ratio: float = 0.9):
    """Build character-level vocabulary and split encoded tensor into train/val."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:], len(chars), stoi, itos


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Sample a random batch of input sequences (x) and 1-step shifted targets (y)."""
    max_start = len(data) - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))

    x = torch.stack([data[i : i + block_size] for i in starts]).to(device)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate(
    model: MiniGPT,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: str,
) -> tuple[float, float]:
    """Compute average validation loss and perplexity without tracking gradients."""
    model.eval()
    losses = []

    for _ in range(eval_iters):
        x, y = get_batch(val_data, block_size, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())

    model.train()
    val_loss = sum(losses) / len(losses)
    perplexity = math.exp(val_loss)
    return val_loss, perplexity


def train() -> None:
    """Run training, validation evaluation, and save the trained model checkpoint."""
    torch.manual_seed(42)
    # Automatically select the best available hardware accelerator:
    # CUDA for NVIDIA GPUs, MPS (Metal Performance Shaders) for Apple Silicon Macs, or fallback to CPU.
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Load external TinyStories dataset instead of the old hardcoded sanity-check string
    # Update the filename below to match your exact 2MB file inside data/
    data_path = Path("data/tinystories_2mb.txt")
    text = load_text(data_path)

    train_data, val_data, vocab_size, stoi, itos = build_dataset(text)
    block_size = 32
    batch_size = 16
    max_steps = 1000
    eval_interval = 200

    # Centralize architecture config so inference can reconstruct MiniGPT cleanly
    config = {
        "vocab_size": vocab_size,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "block_size": block_size,
    }
    model = MiniGPT(**config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

# 3. Update the training loop to use max_steps and eval_interval
    for step in range(max_steps + 1):
        if step % eval_interval == 0:
            val_loss, ppl = evaluate(
                model, val_data, block_size, batch_size, eval_iters=10, device=device
            )
            print(f"Step {step:4d} | Val Loss: {val_loss:.4f} | Perplexity: {ppl:.2f}")

        x, y = get_batch(train_data, block_size, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Save weights, config, and vocabulary maps for standalone inference
    checkpoint_path = Path("checkpoints/minigpt.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "stoi": stoi,
            "itos": itos,
        },
        checkpoint_path,
    )
    print(f"\nCheckpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    train()