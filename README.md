# Vision Transformer from Scratch for CIFAR-10

A clean PyTorch implementation of a lightweight Vision Transformer for CIFAR-10 image classification.

This project was built as a portfolio project to understand Vision Transformer internals, including patch embedding, CLS token, positional encoding, transformer encoder blocks, manual multi-head self-attention, training, evaluation, and inference.

---

## Features

- Patch Embedding
- Learnable CLS Token
- Learnable Positional Embedding
- Manual Multi-Head Self-Attention
- Transformer Encoder Blocks
- MLP Classification Head
- CIFAR-10 Training Pipeline
- Validation Loop
- Test Evaluation
- Confusion Matrix
- Training Curves
- Single Image Inference
- Config-based Project Structure

---

## Results

| Metric | Value |
|---|---:|
| Best Validation Accuracy | 70.67% |
| Test Accuracy | 67.90% |
| Epochs | 20 |
| Batch Size | 64 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |

---

## Training Curves

### Loss Curve

![Loss Curve](images/loss_curve.png)

### Accuracy Curve

![Accuracy Curve](images/accuracy_curve.png)

---

## Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

---

## Model Architecture

```text
Input Image [B, 3, 32, 32]
        ↓
Patch Embedding
        ↓
Patch Tokens [B, 64, 128]
        ↓
Add CLS Token
        ↓
Tokens [B, 65, 128]
        ↓
Add Positional Embedding
        ↓
Transformer Encoder Blocks
        ↓
CLS Token Output [B, 128]
        ↓
MLP Head
        ↓
Class Logits [B, 10]
```

---

## Model Configuration

| Parameter | Value |
|---|---:|
| Image Size | 32 × 32 |
| Patch Size | 4 × 4 |
| Number of Patches | 64 |
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Transformer Layers | 4 |
| MLP Dimension | 256 |
| Dropout | 0.1 |
| Classes | 10 |

---

## Project Structure

```text
vit-cifar10-from-scratch/
│
├── checkpoints/
├── data/
├── images/
│   ├── accuracy_curve.png
│   ├── confusion_matrix.png
│   ├── loss_curve.png
│   └── sample.jpg
│
├── outputs/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── history.csv
│   └── confusion_matrix/
│       └── confusion_matrix.png
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── infer.py
│   ├── model.py
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── train.py
│   ├── utils.py
│   └── visualize.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/Shumitroy/vit-cifar10-from-scratch.git
cd vit-cifar10-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Training

```bash
python src/train.py
```

---

## Evaluation

```bash
python src/evaluate.py
```

---

## Inference

```bash
python src/infer.py --image images/sample.jpg
```

Example output:

```text
Predicted Class: frog
Confidence: 0.9814
```

---

## Generate Training Curves

```bash
python src/visualize.py
```

---

## Key Learning Outcomes

Through this project, I practiced:

- Building a Vision Transformer architecture from scratch
- Implementing manual multi-head self-attention
- Understanding tensor shapes inside ViT
- Training a transformer-based image classifier on CIFAR-10
- Evaluating with test accuracy and confusion matrix
- Building a modular PyTorch project suitable for GitHub portfolio

---

## Future Improvements

- Learning rate scheduler
- Early stopping
- Stronger data augmentation
- Attention map visualization
- CIFAR-100 experiment
- Pretrained ViT comparison
- Hyperparameter tuning

---

# License

This project is released under the MIT License.

---

# Acknowledgements

This project was implemented for educational purposes to better understand Vision Transformers and modern deep learning engineering practices using PyTorch.