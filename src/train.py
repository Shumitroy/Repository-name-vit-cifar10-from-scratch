import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

import config as cfg
from dataset import get_dataloaders
from model import VisionTransformer
from utils import get_device, save_checkpoint, save_history, set_seed


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(train_loader, desc="Training", leave=False)

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        predictions = torch.argmax(logits, dim=1)
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

        batch_accuracy = (predictions == labels).float().mean().item()

        progress_bar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "acc": f"{batch_accuracy:.4f}",
            }
        )

    epoch_loss = total_loss / total_samples
    epoch_accuracy = total_correct / total_samples

    return epoch_loss, epoch_accuracy


def validate_one_epoch(model, val_loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(val_loader, desc="Validation", leave=False)

    with torch.no_grad():
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            predictions = torch.argmax(logits, dim=1)
            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_samples += batch_size

            batch_accuracy = (predictions == labels).float().mean().item()

            progress_bar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{batch_accuracy:.4f}",
                }
            )

    epoch_loss = total_loss / total_samples
    epoch_accuracy = total_correct / total_samples

    return epoch_loss, epoch_accuracy


def build_model(device):
    model = VisionTransformer(
        image_size=cfg.IMAGE_SIZE,
        patch_size=cfg.PATCH_SIZE,
        in_channels=cfg.IN_CHANNELS,
        num_classes=cfg.NUM_CLASSES,
        embed_dim=cfg.EMBED_DIM,
        num_layers=cfg.NUM_LAYERS,
        num_heads=cfg.NUM_HEADS,
        mlp_dim=cfg.MLP_DIM,
        dropout=cfg.DROPOUT,
    )

    return model.to(device)


def main():
    set_seed(cfg.SEED)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg.DATA_DIR,
        batch_size=cfg.BATCH_SIZE,
        val_split=cfg.VAL_SPLIT,
        num_workers=cfg.NUM_WORKERS,
    )

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )

    best_val_acc = 0.0

    for epoch in range(cfg.NUM_EPOCHS):
        print(f"\nEpoch [{epoch + 1}/{cfg.NUM_EPOCHS}]")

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

        save_history(
            epoch=epoch + 1,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            history_path=cfg.HISTORY_PATH,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                best_val_acc=best_val_acc,
                path=cfg.CHECKPOINT_PATH,
            )

            print(f"Best model saved with Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()