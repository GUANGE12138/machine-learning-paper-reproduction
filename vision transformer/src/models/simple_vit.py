import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Split an image into patches and project each patch to a token."""

    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class SimpleViT(nn.Module):
    """A compact Vision Transformer suitable for CIFAR reproduction experiments."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        num_classes: int = 10,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_pos_embed: bool = True,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be cls or mean")

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        self.use_pos_embed = use_pos_embed
        self.pooling = pooling
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                fan_out = module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_tokens(x)
        if self.pooling == "cls":
            x = x[:, 0]
        else:
            x = x[:, 1:].mean(dim=1)
        x = self.norm(x)
        return self.head(x)

    def forward_tokens(self, x: torch.Tensor, stop_before_last: bool = False) -> torch.Tensor:
        batch_size = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        if self.use_pos_embed:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        layers = self.encoder.layers
        layers_to_run = layers[:-1] if stop_before_last and len(layers) > 0 else layers
        for layer in layers_to_run:
            x = layer(x)
        if not stop_before_last and self.encoder.norm is not None:
            x = self.encoder.norm(x)
        return x

    @torch.no_grad()
    def get_last_self_attention(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.encoder.layers) == 0:
            raise RuntimeError("SimpleViT encoder has no layers")

        tokens = self.forward_tokens(x, stop_before_last=True)
        last_layer = self.encoder.layers[-1]
        attn_input = last_layer.norm1(tokens) if last_layer.norm_first else tokens
        attn = last_layer.self_attn
        embed_dim = attn.embed_dim

        qkv = torch.nn.functional.linear(attn_input, attn.in_proj_weight, attn.in_proj_bias)
        q, k, _ = qkv.chunk(3, dim=-1)
        batch_size, seq_len, _ = q.shape
        head_dim = embed_dim // attn.num_heads
        q = q.view(batch_size, seq_len, attn.num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, attn.num_heads, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        return scores.softmax(dim=-1)
