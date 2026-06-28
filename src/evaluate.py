import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import CIFAR10_CLASSES, get_dataloaders
from model import VisionTransformer
from utils import get_device, load_checkpoint, plot_confusion_matrix


BATCH_SIZE = 64
CHECKPOINT_PATH = "checkpoints/best_model.pth"
CONFUSION_MATRIX_PATH = "outputs/confusion_matrix/confusion_matrix.png"


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate best model on the CIFAR-10 test set.
    """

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

    _, _, test_loader = get_dataloaders(batch_size=BATCH_SIZE)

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

    criterion = nn.CrossEntropyLoss()

    model, _, epoch, best_val_acc = load_checkpoint(
        model=model,
        optimizer=None,
        path=CHECKPOINT_PATH,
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
        save_path=CONFUSION_MATRIX_PATH,
    )

    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()