# ViT Reproduction for Course Project

This folder implements the ViT part of the self-selected course project. It focuses on a compact Vision Transformer for CIFAR-10/100, with CNN baselines, targeted ViT ablations, failure attribution, and optional ImageNet-pretrained `timm` ViT fine-tuning.

## Quick Start on Kaggle GPU

1. Create a Kaggle Notebook and enable GPU.
2. Upload this project folder or pull it from GitHub.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Smoke test:

```bash
python -m src.train --config configs/cifar10_vit_patch4.yaml --fast-dev-run
```

5. Main experiments:

```bash
python -m src.train --config configs/cifar10_vit_patch4.yaml
python -m src.train --config configs/cifar10_vit_patch8.yaml
python -m src.train --config configs/cifar100_vit_patch4.yaml
python -m src.train --config configs/cifar10_simplecnn.yaml
python -m src.train --config configs/cifar10_resnet18.yaml
python -m src.train --config configs/cifar100_simplecnn.yaml
python -m src.train --config configs/cifar100_resnet18.yaml
```

6. Targeted CIFAR-10 ablations:

```bash
python -m src.train --config configs/vit_depth2_patch4.yaml
python -m src.train --config configs/vit_depth8_patch4.yaml
python -m src.train --config configs/vit_embed64_patch4.yaml
python -m src.train --config configs/vit_embed384_patch4.yaml
python -m src.train --config configs/vit_no_pos_embed_patch4.yaml
python -m src.train --config configs/vit_mean_pool_patch4.yaml
python -m src.train --config configs/vit_sgd_patch4.yaml
python -m src.train --config configs/vit_no_regularization_patch4.yaml
```

7. Optional pretrained comparison:

```bash
python -m src.train --config configs/cifar10_timm_pretrained_vit.yaml
```

8. Recommended one-hour transfer-learning comparison:

```bash
python -m src.train --config configs/cifar10_timm_transfer_tiny.yaml
```

This run uses a public ImageNet-pretrained `timm` ViT-Tiny. It first freezes the
backbone and trains the CIFAR-10 classifier head, then briefly fine-tunes the
full model with a smaller learning rate. Treat it as a transfer-learning
comparison, not as a reproduction of the original paper's large-scale
pretraining stage.

## Outputs

Each run writes to `runs/<experiment_name>/`:

- `metrics.csv`: epoch, train loss, validation loss, validation accuracy, best accuracy, learning rate.
- `metrics.csv` includes a `phase` column (`train`, `head`, or `finetune`) so transfer-learning runs can be separated by stage.
- `best.pt`: checkpoint with the best validation accuracy.
- `last.pt`: latest checkpoint.
- `config.yaml`: copied config.
- `classes.txt`: class names.

## Analysis Commands

```bash
python -m src.analysis.plot_metrics --metrics runs/cifar10_vit_patch4/metrics.csv
python -m src.analysis.confusion_matrix --checkpoint runs/cifar10_vit_patch4/best.pt
python -m src.analysis.failure_cases --checkpoint runs/cifar10_vit_patch4/best.pt
python -m src.analysis.class_error_analysis --checkpoint runs/cifar10_vit_patch4/best.pt
python -m src.analysis.vit_visualize --checkpoint runs/cifar10_vit_patch4/best.pt
python -m src.analysis.summarize_experiments runs/cifar10_vit_patch4 runs/cifar10_vit_patch8 runs/cifar10_simplecnn runs/cifar10_resnet18 --output runs/experiment_summary.csv
```

## Suggested Report Tables

| Model | Dataset | Patch | Pretrained | Best Val Acc | Notes |
| --- | --- | --- | --- | --- | --- |
| SimpleViT | CIFAR-10 | 4 | No | Fill after run | Main reproduction |
| SimpleViT | CIFAR-10 | 8 | No | Fill after run | Patch-size ablation |
| SimpleViT | CIFAR-100 | 4 | No | Fill after run | Harder dataset |
| SimpleCNN | CIFAR-10 | N/A | No | Fill after run | Locality-biased baseline |
| ResNet18-CIFAR | CIFAR-10 | N/A | No | Fill after run | Strong CNN baseline |
| timm ViT-Tiny | CIFAR-10 | 16 | ImageNet | Fill after run | Optional transfer |
| timm ViT-Tiny | CIFAR-10 | 16 | ImageNet | Fill after run | Frozen-head + fine-tune transfer |

## Report Argument Structure

- Results: compare SimpleCNN/ResNet18-CIFAR against SimpleViT, then report patch size, depth, embed dim, pooling, position embedding, optimizer, and regularization ablations.
- Failure Analysis: use `per_class_accuracy.csv`, `top_confusions.csv`, and `failure_cases.csv` to explain which classes are confused and whether the errors align with fine-grained visual similarity or small-object detail.
- ViT Internals: use `patch_embedding_filters.png`, `position_embedding_similarity.png`, and `class_token_attention.png` to connect model behavior to the ViT paper's discussion of patch tokens, positional information, and attention.
- Discussion: state that this is a targeted course-scale ablation, not an exhaustive grid search or a full large-scale ViT pretraining reproduction.
- Pretraining Comparison: state that the ImageNet-pretrained `timm` model uses public pretrained weights to test transfer learning under limited compute; it does not mean this project reproduced the original large-scale pretraining process.
