# Kaggle Running Guide

## Add Dataset

In the Kaggle Notebook right sidebar, click **Add Input** and add the private dataset:

`llllyu8568/vit-reproduction-kaggle`

The dataset is already expanded by Kaggle. Do not unzip it. Copy it to `/kaggle/working` first because `/kaggle/input` is read-only:

```python
from pathlib import Path
import shutil

matches = list(Path("/kaggle/input").glob("**/requirements.txt"))
assert matches, "Dataset not found. Use Add Input and add llllyu8568/vit-reproduction-kaggle first."

src = matches[0].parent
dst = Path("/kaggle/working/vit_project")
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
print("Copied project from", src, "to", dst)
```

```python
%cd /kaggle/working/vit_project
```

## Install

```bash
!pip install -r requirements.txt
```

## Smoke Test

```bash
!python -m src.train --config configs/cifar10_vit_patch4.yaml --fast-dev-run
```

## Main Experiments

```bash
!python -m src.train --config configs/cifar10_vit_patch4.yaml
!python -m src.train --config configs/cifar10_vit_patch8.yaml
!python -m src.train --config configs/cifar100_vit_patch4.yaml
```

## One-Hour Transfer Learning Experiment

Run this when you want the ImageNet-pretrained ViT comparison:

```bash
!python -m src.train --config configs/cifar10_timm_transfer_tiny.yaml
```

This uses public ImageNet-pretrained `timm` ViT-Tiny weights. The first phase
trains only the CIFAR-10 classification head, and the second phase fine-tunes
the full model with a smaller learning rate. In the report, describe this as a
transfer-learning comparison, not as a full reproduction of the paper's
large-scale pretraining stage.

## Analysis After Training

```bash
!python -m src.analysis.plot_metrics --metrics runs/cifar10_vit_patch4/metrics.csv
!python -m src.analysis.confusion_matrix --checkpoint runs/cifar10_vit_patch4/best.pt
!python -m src.analysis.failure_cases --checkpoint runs/cifar10_vit_patch4/best.pt --top-k 30
!python -m src.analysis.plot_metrics --metrics runs/cifar10_timm_transfer_tiny/metrics.csv
```

## Download Results

After runs finish, download the `runs/` folder from Kaggle. It contains checkpoints, metrics, curves, confusion matrices, and failure case CSV files.
