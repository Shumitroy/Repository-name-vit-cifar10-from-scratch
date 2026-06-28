import torch
from model import PatchEmbedding


def main():
    dummy_images = torch.randn(4, 3, 32, 32)

    patch_embedding = PatchEmbedding(
        image_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=128,
    )

    output = patch_embedding(dummy_images)

    print("Input shape :", dummy_images.shape)
    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()