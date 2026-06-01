from src.train import build_optimizer


def test_build_optimizer_creates_sgd_from_training_config():
    import torch

    model = torch.nn.Linear(2, 2)

    optimizer = build_optimizer(
        model,
        {"optimizer": {"name": "sgd", "momentum": 0.9}, "lr": 0.01, "weight_decay": 0.001},
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.param_groups[0]["momentum"] == 0.9
    assert optimizer.param_groups[0]["weight_decay"] == 0.001
