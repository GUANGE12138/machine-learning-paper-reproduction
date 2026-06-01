import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix

from src.analysis.failure_cases import collect_logits
from src.datasets import build_cifar_loaders
from src.models.factory import build_model


@dataclass(frozen=True)
class ClassAccuracy:
    class_id: int
    class_name: str
    total: int
    correct: int
    accuracy: float


@dataclass(frozen=True)
class ClassConfusion:
    true_id: int
    true_name: str
    predicted_id: int
    predicted_name: str
    count: int


@dataclass(frozen=True)
class ClassErrorSummary:
    per_class: list[ClassAccuracy]
    confusions: list[ClassConfusion]


def compute_class_error_summary(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: list[str],
    top_k: int = 20,
) -> ClassErrorSummary:
    preds = logits.argmax(dim=1).detach().cpu()
    targets = targets.detach().cpu()
    labels = list(range(len(class_names)))
    cm = confusion_matrix(targets.numpy(), preds.numpy(), labels=labels)

    per_class = []
    for class_id, class_name in enumerate(class_names):
        total = int(cm[class_id].sum())
        correct = int(cm[class_id, class_id])
        accuracy = correct / total * 100.0 if total else 0.0
        per_class.append(ClassAccuracy(class_id, class_name, total, correct, accuracy))

    confusions = []
    for true_id in labels:
        for predicted_id in labels:
            if true_id == predicted_id:
                continue
            count = int(cm[true_id, predicted_id])
            if count > 0:
                confusions.append(
                    ClassConfusion(
                        true_id,
                        class_names[true_id],
                        predicted_id,
                        class_names[predicted_id],
                        count,
                    )
                )
    confusions.sort(key=lambda item: item.count, reverse=True)
    return ClassErrorSummary(per_class, confusions[:top_k])


def write_class_error_summary(summary: ClassErrorSummary, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "class_name", "total", "correct", "accuracy"])
        for row in summary.per_class:
            writer.writerow([row.class_id, row.class_name, row.total, row.correct, f"{row.accuracy:.4f}"])

    with (output_dir / "top_confusions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_id", "true_name", "predicted_id", "predicted_name", "count"])
        for row in summary.confusions:
            writer.writerow([row.true_id, row.true_name, row.predicted_id, row.predicted_name, row.count])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export per-class accuracy and top confusion pairs.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    class_names = checkpoint["class_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader, _ = build_cifar_loaders(config["dataset"])
    model = build_model(config["model"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    logits, targets = collect_logits(model, val_loader, device)

    summary = compute_class_error_summary(logits, targets, class_names, args.top_k)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent
    write_class_error_summary(summary, output_dir)
    print(f"saved class error analysis to {output_dir}")


if __name__ == "__main__":
    main()
