import argparse

import torch
from PIL import Image

import config as cfg
from dataset import CIFAR10_CLASSES, get_transforms
from model import VisionTransformer
from utils import get_device, load_checkpoint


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


def load_image(image_path):
    image = Image.open(image_path).convert("RGB")

    transform = get_transforms(train=False)

    image_tensor = transform(image)
    # [3, 32, 32]

    image_tensor = image_tensor.unsqueeze(0)
    # [1, 3, 32, 32]

    return image_tensor


def predict(image_path):
    device = get_device()
    print(f"Using device: {device}")

    model = build_model(device)

    model, _, epoch, best_val_acc = load_checkpoint(
        model=model,
        optimizer=None,
        path=cfg.CHECKPOINT_PATH,
        device=device,
    )

    print(f"Loaded checkpoint from epoch: {epoch}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    image_tensor = load_image(image_path).to(device)

    model.eval()

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)

        predicted_index = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_index].item()

    predicted_class = CIFAR10_CLASSES[predicted_index]

    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference using a trained Vision Transformer model."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image.",
    )

    args = parser.parse_args()

    predict(args.image)


if __name__ == "__main__":
    main()