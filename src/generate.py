import torch
from src.model import MiniGPT


# --- Part 1: Load checkpoint and reconstruct the trained model ---

# Automatically select the best available hardware accelerator:
# CUDA for NVIDIA GPUs, MPS (Metal Performance Shaders) for Apple Silicon Macs, or fallback to CPU.
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# 1. Load the saved checkpoint dictionary from disk onto the active device.
# Setting weights_only=True prevents arbitrary code execution when loading checkpoint files.
ckpt = torch.load("checkpoints/minigpt.pt", map_location=device, weights_only=True)

# 2. Reconstruct an empty MiniGPT architecture using the exact hyperparameters saved during training.
model = MiniGPT(**ckpt["config"]).to(device)

# 3. Populate the model with trained weight tensors and switch to evaluation mode for deterministic inference.
model.load_state_dict(ckpt["model_state_dict"])
model.eval()



# --- Part 2: Validate prompt, run autoregressive generation, and decode output ---

# 1. Retrieve the character-level vocabulary mappings saved alongside the model weights
stoi: dict[str, int] = ckpt["stoi"]
itos: dict[int, str] = ckpt["itos"]

# Example inputs (we will replace these hardcoded values with CLI arguments in Part 3)
prompt = "Once  "
max_new_tokens = 80

# 2. Guard against out-of-vocabulary characters before encoding to prevent cryptic KeyError crashes
unknown_chars = sorted({ch for ch in prompt if ch not in stoi})
if unknown_chars:
    raise ValueError(f"Prompt contains characters not in vocabulary: {unknown_chars}")

# 3. Encode the prompt string into a 2D integer tensor of shape (1, T) where batch_size = 1
prompt_ids = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)

# 4. Generate new token IDs autoregressively, extract the single batch sequence, and convert to a Python list
output_ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens)[0].tolist()

# 5. Decode the generated integer IDs back into a human-readable string and print the result
generated_text = "".join(itos[idx] for idx in output_ids)
print("\n--- Generated Text ---")
print(generated_text)