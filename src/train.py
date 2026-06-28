import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from dataset import get_dataloaders
from model import VisionTransformer
from utils import (
    calculate_accuracy,
    get_device,
    save_checkpoint,
    set_seed,
)


# ==============================
# Hyperparameters
# ==============================

BATCH_SIZE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

CHECKPOINT_PATH = "checkpoints/best_model.pth"


# ==============================
# Setup
# ==============================

set_seed(42)

device = get_device()

print(f"Using device: {device}")


# ==============================
# Dataset
# ==============================

train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)


# ==============================
# Model
# ==============================

model = VisionTransformer(
    image_size=32,
    patch_size=4,
    in_channels=3,
    num_classes=10,
    embed_dim=128,
    num_layers=4,
    num_heads=4,
    mlp_dim=256,
    dropout=0.1,
)

model = model.to(device)


# ==============================
# Loss Function
# ==============================

criterion = nn.CrossEntropyLoss()


# ==============================
# Optimizer
# ==============================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


best_val_acc = 0.0

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.
    """

    model.train()

    running_loss = 0.0
    running_acc = 0.0

    progress_bar = tqdm(train_loader, desc="Training", leave=False)

    for images, labels in progress_bar:
        # images: [B, 3, 32, 32]
        # labels: [B]

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(images)
        # logits: [B, 10]

        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        acc = calculate_accuracy(logits, labels)

        running_loss += loss.item()
        running_acc += acc

        progress_bar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "acc": f"{acc:.4f}",
            }
        )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = running_acc / len(train_loader)

    return epoch_loss, epoch_acc
def validate_one_epoch(model, val_loader, criterion, device):
    """
    Evaluate the model on the validation set.
    No backpropagation happens here.
    """

    model.eval()

    running_loss = 0.0
    running_acc = 0.0

    progress_bar = tqdm(val_loader, desc="Validation", leave=False)

    with torch.no_grad():
        for images, labels in progress_bar:
            # images: [B, 3, 32, 32]
            # labels: [B]

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            # logits: [B, 10]

            loss = criterion(logits, labels)

            acc = calculate_accuracy(logits, labels)

            running_loss += loss.item()
            running_acc += acc

            progress_bar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{acc:.4f}",
                }
            )

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = running_acc / len(val_loader)

    return epoch_loss, epoch_acc
def main():
    global best_val_acc

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                best_val_acc=best_val_acc,
                path=CHECKPOINT_PATH,
            )

            print(f"Best model saved with Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()