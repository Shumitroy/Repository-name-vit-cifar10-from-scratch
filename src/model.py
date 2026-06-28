import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Convert an image into a sequence of patch embeddings.

    Input:
        x: [B, C, H, W]

    Output:
        x: [B, num_patches, embed_dim]
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
    ):
        super().__init__()

        assert image_size % patch_size == 0, "Image size must be divisible by patch size."

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        # x: [B, 3, 32, 32]

        x = self.projection(x)
        # x: [B, 128, 8, 8]

        x = x.flatten(2)
        # x: [B, 128, 64]

        x = x.transpose(1, 2)
        # x: [B, 64, 128]

        return x