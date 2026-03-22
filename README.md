# GPT-2 from Scratch

A minimal PyTorch implementation of GPT-2 (124M) built from scratch, trained on the *The Verdict* short story.

## What's implemented

- Multi-head causal self-attention with masking
- Transformer blocks with pre-norm and residual connections
- Custom GELU activation and Layer Normalization
- GPT-2 BPE tokenizer via `tiktoken`
- Training loop with AdamW optimizer and periodic evaluation
- Model saving/loading via `torch.save`

## Architecture

| Parameter | Value |
|---|---|
| Parameters | 124M |
| Layers | 12 |
| Attention heads | 12 |
| Embedding dim | 768 |
| Context length | 256 |
| Vocab size | 50,257 |

## Training

Trained on Kaggle using a **GPU P100** accelerator.

- Dataset: *The Verdict* (~20K chars), 90/10 train/val split
- Optimizer: AdamW (lr=4e-4, weight_decay=0.1)
- Epochs: 10
- Final train loss: ~0.058 | Final val loss: ~6.6

## Running on Kaggle

1. Create a new Kaggle notebook and enable **GPU P100** (Settings > Accelerator)
2. Upload or attach the `the-verdict.txt` dataset under `/kaggle/input/the-verdict/`
3. Copy the notebook cells and run all

## Requirements

```
torch
tiktoken
```
