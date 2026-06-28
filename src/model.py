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
    
class VisionTransformer(nn.Module):
    """
    Small Vision Transformer for CIFAR-10 classification.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 128,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        num_patches = self.patch_embedding.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.position_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )

        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # x: [B, 3, 32, 32]

        x = self.patch_embedding(x)
        # x: [B, 64, 128]

        batch_size = x.shape[0]

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        # cls_tokens: [B, 1, 128]

        x = torch.cat((cls_tokens, x), dim=1)
        # x: [B, 65, 128]

        x = x + self.position_embedding
        # x: [B, 65, 128]

        cls_output = x[:, 0]
        # cls_output: [B, 128]

        logits = self.classifier(cls_output)
        # logits: [B, 10]

        return logits