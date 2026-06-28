# Vision Transformer from Scratch for CIFAR-10

A clean PyTorch implementation of a small Vision Transformer (ViT) built completely from scratch for CIFAR-10 image classification.

## Project Status

🚧 Currently under development.

## Planned Features

- Patch Embedding
- Learnable CLS Token
- Learnable Positional Encoding
- Transformer Encoder
- MLP Classification Head
- Training & Validation
- Inference Script
- Confusion Matrix
- GitHub-ready Code Structure

## Model Design

This project uses a small Vision Transformer designed for CIFAR-10 and laptop-friendly training.

| Component | Value |
|---|---|
| Image Size | 32 × 32 |
| Patch Size | 4 × 4 |
| Number of Patches | 64 |
| Embedding Dimension | 128 |
| Transformer Layers | 4 |
| Attention Heads | 4 |
| MLP Dimension | 256 |
| Dropout | 0.1 |
| Classes | 10 |

The input image has shape `[B, 3, 32, 32]`.  
After patch embedding, the shape becomes `[B, 64, 128]`.  
After adding the learnable CLS token, the shape becomes `[B, 65, 128]`.  
The final classification head outputs logits of shape `[B, 10]`.