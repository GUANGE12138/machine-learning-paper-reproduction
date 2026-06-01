import argparse
import csv
from pathlib import Path

import pandas as pd
import torch

from src.models.factory import build_model


def summarize_run(run_dir: Path) -> dict[str, str | int | float]:
    metrics_path = run_dir / "metrics.csv"
    config_path = run_dir / "config.yaml"
    checkpoint_path = run_dir / "best.pt"
    if not metrics_path.exists():
        raise FileNotFoundError(f"missing metrics.csv in {run_dir}")

    metrics = pd.read_csv(metrics_path)
    final = metrics.iloc[-1]
    best_acc = float(metrics["best_acc"].max())
    final_acc = float(final["val_acc"])
    epochs = int(final["epoch"])
    params = ""
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = build_model(checkpoint["config"]["model"])
        params = sum(p.numel() for p in model.parameters())

    return {
        "experiment": run_dir.name,
        "epochs": epochs,
        "best_acc": round(best_acc, 4),
        "final_acc": round(final_acc, 4),
        "num_params": params,
        "config": str(config_path) if config_path.exists() else "",
    }


def write_summary(run_dirs: list[Path], output: Path) -> None:
    rows = [summarize_run(run_dir) for run_dir in run_dirs]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "epochs", "best_acc", "final_acc", "num_params", "config"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment metrics into one CSV table.")
    parser.add_argument("run_dirs", nargs="+", help="Run directories containing metrics.csv.")
    parser.add_argument("--output", default="runs/experiment_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_summary([Path(path) for path in args.run_dirs], Path(args.output))
    print(f"saved experiment summary to {args.output}")


if __name__ == "__main__":
    main()
