import torch
import torch.nn as nn
from tqdm import tqdm

import config as cfg
from dataset import CIFAR10_CLASSES, get_dataloaders
from model import VisionTransformer
from utils import get_device, load_checkpoint, plot_confusion_matrix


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


def evaluate(model, test_loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    progress_bar = tqdm(test_loader, desc="Testing", leave=False)

    with torch.no_grad():
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            predictions = torch.argmax(logits, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            running_loss += loss.item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    test_loss = running_loss / len(test_loader)
    test_acc = correct / total

    return test_loss, test_acc, all_labels, all_predictions


def main():
    device = get_device()
    print(f"Using device: {device}")

    _, _, test_loader = get_dataloaders(
        data_dir=cfg.DATA_DIR,
        batch_size=cfg.BATCH_SIZE,
        val_split=cfg.VAL_SPLIT,
        num_workers=cfg.NUM_WORKERS,
    )

    model = build_model(device)
    criterion = nn.CrossEntropyLoss()

    model, _, epoch, best_val_acc = load_checkpoint(
        model=model,
        optimizer=None,
        path=cfg.CHECKPOINT_PATH,
        device=device,
    )

    print(f"Loaded checkpoint from epoch: {epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    test_loss, test_acc, y_true, y_pred = evaluate(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_names=CIFAR10_CLASSES,
        save_path=cfg.CONFUSION_MATRIX_PATH,
    )

    print(f"Confusion matrix saved to: {cfg.CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()