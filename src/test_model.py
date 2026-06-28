import torch
from model import PatchEmbedding, VisionTransformer


def test_patch_embedding():
    dummy_images = torch.randn(4, 3, 32, 32)

    patch_embedding = PatchEmbedding(
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=128,
    )

    output = patch_embedding(dummy_images)

    print("Patch Embedding")
    print("Input shape :", dummy_images.shape)
    print("Output shape:", output.shape)
    print()


def test_vit_forward():
    dummy_images = torch.randn(4, 3, 32, 32)

    model = VisionTransformer(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
    )

    logits = model(dummy_images)

    print("Vision Transformer Temporary Forward")
    print("Input shape :", dummy_images.shape)
    print("Logits shape:", logits.shape)


def main():
    test_patch_embedding()
    test_vit_forward()


if __name__ == "__main__":
    main()