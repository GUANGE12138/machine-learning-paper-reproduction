import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.datasets import build_cifar_loaders
from src.models.factory import build_model
from src.models.simple_vit import SimpleViT


def save_patch_filters(model: SimpleViT, output: Path, max_filters: int = 64) -> None:
    weights = model.patch_embed.proj.weight.detach().cpu()
    filters = weights[:max_filters]
    filters = filters - filters.amin(dim=(1, 2, 3), keepdim=True)
    filters = filters / filters.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    filters = filters.permute(0, 2, 3, 1)

    cols = int(math.ceil(math.sqrt(len(filters))))
    rows = int(math.ceil(len(filters) / cols))
    plt.figure(figsize=(cols * 1.4, rows * 1.4))
    for index, patch_filter in enumerate(filters):
        plt.subplot(rows, cols, index + 1)
        plt.imshow(patch_filter)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def save_position_similarity(model: SimpleViT, output: Path) -> None:
    pos_embed = model.pos_embed.detach().cpu()[0, 1:]
    similarity = torch.nn.functional.cosine_similarity(pos_embed[:, None, :], pos_embed[None, :, :], dim=-1)
    plt.figure(figsize=(8, 7))
    plt.imshow(similarity.numpy(), cmap="viridis", vmin=-1, vmax=1)
    plt.colorbar(label="cosine similarity")
    plt.xlabel("Patch position")
    plt.ylabel("Patch position")
    plt.title("Position Embedding Similarity")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def save_class_attention(model: SimpleViT, images: torch.Tensor, output: Path) -> None:
    attention = model.get_last_self_attention(images[:1])
    class_attention = attention[0, :, 0, 1:].mean(dim=0).detach().cpu()
    grid_size = int(math.sqrt(class_attention.numel()))
    class_attention = class_attention.reshape(grid_size, grid_size)
    plt.figure(figsize=(5, 5))
    plt.imshow(class_attention.numpy(), cmap="magma")
    plt.colorbar(label="attention")
    plt.title("Class Token Attention")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize SimpleViT internals.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["config"]["model"])
    if not isinstance(model, SimpleViT):
        raise TypeError("vit_visualize.py requires a SimpleViT checkpoint")
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    save_patch_filters(model, output_dir / "patch_embedding_filters.png")
    save_position_similarity(model, output_dir / "position_embedding_similarity.png")

    _, val_loader, _ = build_cifar_loaders(checkpoint["config"]["dataset"])
    images, _ = next(iter(val_loader))
    save_class_attention(model, images, output_dir / "class_token_attention.png")
    print(f"saved ViT visualizations to {output_dir}")


if __name__ == "__main__":
    main()
