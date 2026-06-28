import os
import random

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import csv
def set_seed(seed: int = 42):
    """
    Make training more reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """
    Select GPU if available, otherwise CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def calculate_accuracy(logits, labels):
    """
    Calculate classification accuracy.

    logits: [B, num_classes]
    labels: [B]
    """
    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)

    return correct / total


def save_checkpoint(model, optimizer, epoch, best_val_acc, path):
    """
    Save model checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_acc": best_val_acc,
    }

    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, path, device):
    """
    Load model checkpoint.
    """
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint["epoch"]
    best_val_acc = checkpoint["best_val_acc"]

    return model, optimizer, epoch, best_val_acc

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """
    Create and save confusion matrix image.
    """

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        values_format="d",
    )

    plt.title("CIFAR-10 Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()




def save_history(
    epoch,
    train_loss,
    train_acc,
    val_loss,
    val_acc,
    history_path,
):
    """
    Append one epoch of training history to a CSV file.
    """

    file_exists = os.path.exists(history_path)

    with open(history_path, "a", newline="") as csvfile:

        writer = csv.writer(csvfile)

        if not file_exists:
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_acc",
                    "val_loss",
                    "val_acc",
                ]
            )

        writer.writerow(
            [
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
            ]
        )