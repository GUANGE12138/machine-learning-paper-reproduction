import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine import evaluate_one_epoch, train_one_epoch
from src.models.simple_vit import SimpleViT
from src.utils.metrics import MetricsLogger


def test_train_and_evaluate_one_epoch_return_metrics():
    dataset = TensorDataset(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 0, 1]))
    loader = DataLoader(dataset, batch_size=2)
    model = SimpleViT(
        image_size=32,
        patch_size=8,
        num_classes=2,
        embed_dim=32,
        depth=1,
        num_heads=4,
        mlp_ratio=2.0,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    train_loss = train_one_epoch(model, loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate_one_epoch(model, loader, criterion, device)

    assert train_loss > 0
    assert val_loss > 0
    assert 0 <= val_acc <= 100


def test_metrics_logger_records_training_phase(tmp_path):
    metrics_path = tmp_path / "metrics.csv"
    logger = MetricsLogger(metrics_path)

    logger.log(
        epoch=1,
        train_loss=1.0,
        val_loss=0.9,
        val_acc=50.0,
        best_acc=50.0,
        lr=0.001,
        phase="head",
    )

    contents = metrics_path.read_text(encoding="utf-8")
    assert contents.splitlines()[0] == "epoch,phase,train_loss,val_loss,val_acc,best_acc,lr"
    assert "1,head,1.0,0.9,50.0,50.0,0.001" in contents
