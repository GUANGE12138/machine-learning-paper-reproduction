import argparse
import shutil
from pathlib import Path

import torch
from torch import nn

from src.config import load_config
from src.datasets import build_cifar_loaders
from src.engine import evaluate_one_epoch, train_one_epoch
from src.models.factory import build_model
from src.utils.metrics import MetricsLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a compact ViT on CIFAR.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--fast-dev-run", action="store_true", help="Run one epoch for smoke testing.")
    return parser.parse_args()


def build_optimizer(model: nn.Module, training: dict) -> torch.optim.Optimizer:
    optimizer_config = training.get("optimizer", {})
    name = str(optimizer_config.get("name", "adamw")).lower()
    lr = float(training.get("lr", optimizer_config.get("lr", 3e-4)))
    weight_decay = float(training.get("weight_decay", optimizer_config.get("weight_decay", 0.05)))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("optimizer requires at least one trainable parameter")

    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        momentum = float(optimizer_config.get("momentum", training.get("momentum", 0.9)))
        return torch.optim.SGD(parameters, lr=lr, momentum=momentum, weight_decay=weight_decay)

    raise ValueError("training.optimizer.name must be adamw or sgd")


def freeze_backbone_for_head_training(
    model: nn.Module,
    classifier_keywords: tuple[str, ...] = ("head", "fc", "classifier"),
) -> None:
    classifier_param_ids: set[int] = set()
    get_classifier = getattr(model, "get_classifier", None)
    if callable(get_classifier):
        classifier = get_classifier()
        if isinstance(classifier, nn.Module):
            classifier_param_ids = {id(parameter) for parameter in classifier.parameters()}

    for name, parameter in model.named_parameters():
        if classifier_param_ids:
            parameter.requires_grad = id(parameter) in classifier_param_ids
        else:
            parameter.requires_grad = any(
                name == keyword or name.startswith(f"{keyword}.") for keyword in classifier_keywords
            )


def unfreeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def _run_training_phase(
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    run_dir: Path,
    logger: MetricsLogger,
    config: dict,
    class_names: list[str],
    best_acc: float,
    start_epoch: int,
    epochs: int,
    phase: str,
    training: dict,
) -> tuple[float, int]:
    if epochs <= 0:
        return best_acc, start_epoch

    optimizer = build_optimizer(model, training)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for phase_epoch in range(1, epochs + 1):
        epoch = start_epoch + phase_epoch
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()
        is_best = val_acc >= best_acc
        best_acc = max(best_acc, val_acc)
        logger.log(epoch, train_loss, val_loss, val_acc, best_acc, optimizer.param_groups[0]["lr"], phase=phase)

        checkpoint = {
            "epoch": epoch,
            "phase": phase,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_acc": best_acc,
            "class_names": class_names,
            "config": config,
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if is_best:
            torch.save(checkpoint, run_dir / "best.pt")

        print(
            f"epoch={epoch} phase={phase} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f} best_acc={best_acc:.2f}"
        )

    return best_acc, start_epoch + epochs


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, class_names = build_cifar_loaders(config["dataset"])
    model = build_model(config["model"]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(config.get("training", {}).get("label_smoothing", 0.0)))

    training = config.get("training", {})
    run_dir = Path(config.get("output_dir", "runs/vit_experiment"))
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / "config.yaml")
    (run_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    logger = MetricsLogger(run_dir / "metrics.csv")

    best_acc = 0.0
    current_epoch = 0

    if "freeze_epochs" in training:
        freeze_epochs = 1 if args.fast_dev_run else int(training.get("freeze_epochs", 3))
        finetune_epochs = 0 if args.fast_dev_run else int(training.get("finetune_epochs", 10))

        freeze_backbone_for_head_training(model)
        head_training = {
            **training,
            "lr": float(training.get("head_lr", training.get("lr", 1e-3))),
        }
        best_acc, current_epoch = _run_training_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            device,
            run_dir,
            logger,
            config,
            class_names,
            best_acc,
            current_epoch,
            freeze_epochs,
            "head",
            head_training,
        )

        unfreeze_all(model)
        finetune_training = {
            **training,
            "lr": float(training.get("backbone_lr", training.get("lr", 5e-5))),
        }
        _run_training_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            device,
            run_dir,
            logger,
            config,
            class_names,
            best_acc,
            current_epoch,
            finetune_epochs,
            "finetune",
            finetune_training,
        )
        return

    epochs = 1 if args.fast_dev_run else int(training.get("epochs", 50))
    _run_training_phase(
        model,
        train_loader,
        val_loader,
        criterion,
        device,
        run_dir,
        logger,
        config,
        class_names,
        best_acc,
        current_epoch,
        epochs,
        "train",
        training,
    )


if __name__ == "__main__":
    main()
