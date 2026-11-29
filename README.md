# Modern Mini-GPT from Scratch (PyTorch)

A from-scratch PyTorch implementation of a modern Decoder-Only Transformer (Pre-Norm, SwiGLU) trained on TinyShakespeare, featuring controlled architectural ablation studies.

## Architecture & Evaluation Plan
- **Core Model:** Decoder-Only Pre-Norm Transformer, Causal Multi-Head Attention, SwiGLU FFN.
- **Evaluation:** Train vs. Val Loss, Perplexity, and Controlled Ablation Study.

## Quick Setup
```bash
uv sync
```