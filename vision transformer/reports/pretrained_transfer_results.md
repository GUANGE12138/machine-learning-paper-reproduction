# ImageNet-Pretrained ViT Transfer Learning Result

This experiment adds a transfer-learning extension to the original clean-room ViT reproduction. Instead of training the ViT from scratch on CIFAR-10 only, it initializes a public `timm` ViT-Tiny model with ImageNet-pretrained weights and then adapts it to CIFAR-10.

## Setup

- Dataset: CIFAR-10
- Model: `vit_tiny_patch16_224`
- Pretraining: ImageNet-pretrained weights loaded through `timm`
- Input size: 224 x 224
- Training schedule: 3 epochs classifier-head training, then 10 epochs full fine-tuning
- Config: `configs/cifar10_timm_transfer_tiny.yaml`
- Metrics artifact: `reports/artifacts/cifar10_timm_transfer_tiny_metrics.csv`

## Result

The best validation accuracy is 97.72%.

The best checkpoint was produced at epoch 12 during the `finetune` phase. The final epoch reached 97.70%, so the best checkpoint is the proper model to report.

## Comparison With From-Scratch Reproduction

The earlier from-scratch CIFAR-10 ViT patch-4 run reached 77.24% validation accuracy. With ImageNet-pretrained ViT transfer learning, the result improves to 97.72%.

For poster plotting, the compact comparison table is available at `reports/artifacts/cifar10_baseline_comparison.csv`.

This supports the extension conclusion that the weak result of the small-scale reproduction is mainly caused by the absence of large-scale pretraining, rather than only by implementation details.

## Checkpoint Handling

The downloaded Kaggle result folder contained `best.pt` and `last.pt`, each about 66 MB. These checkpoint files are intentionally not committed to Git because the repository ignores `*.pt` files and large binary weights are better stored as external artifacts.

Local verified result folder:

`C:\Users\29722\Downloads\results (8)\vit_project\runs\cifar10_timm_transfer_tiny`
