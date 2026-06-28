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

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, dropout=0.1):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape

        qkv = self.qkv(x)
        # [B, N, 3D]

        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        # [B, N, 3, H, head_dim]

        qkv = qkv.permute(2, 0, 3, 1, 4)
        # [3, B, H, N, head_dim]

        q, k, v = qkv[0], qkv[1], qkv[2]
        # q,k,v: [B, H, N, head_dim]

        attention_scores = (q @ k.transpose(-2, -1)) * self.scale
        # [B, H, N, N]

        attention_probs = attention_scores.softmax(dim=-1)
        attention_probs = self.attn_dropout(attention_probs)

        out = attention_probs @ v
        # [B, H, N, head_dim]

        out = out.transpose(1, 2)
        # [B, N, H, head_dim]

        out = out.reshape(B, N, D)
        # [B, N, D]

        out = self.proj(out)
        out = self.proj_dropout(out)

        return out


class TransformerEncoderBlock(nn.Module):
    """
    One Transformer Encoder block.

    Input:
        x: [B, num_tokens, embed_dim]

    Output:
        x: [B, num_tokens, embed_dim]
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)

        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )


        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, 65, 128]

        norm_x = self.norm1(x)

        attention_output = self.attention(norm_x)

        x = x + attention_output

        norm_x = self.norm2(x)

        mlp_output = self.mlp(norm_x)

        x = x + mlp_output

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
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_dim: int = 256,
        dropout: float = 0.1,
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

        self.dropout = nn.Dropout(dropout)

        self.encoder_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)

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

        x = self.dropout(x)

        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
            # x: [B, 65, 128]

        x = self.norm(x)
        # x: [B, 65, 128]

        cls_output = x[:, 0]
        # cls_output: [B, 128]

        logits = self.classifier(cls_output)
        # logits: [B, 10]

        return logits