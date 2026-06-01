from src.train import build_optimizer
from src.train import freeze_backbone_for_head_training, unfreeze_all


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


def test_build_optimizer_uses_only_trainable_parameters():
    import torch

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    for parameter in model[0].parameters():
        parameter.requires_grad = False

    optimizer = build_optimizer(model, {"lr": 0.01, "weight_decay": 0.0})

    optimized_params = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    frozen_params = {id(parameter) for parameter in model[0].parameters()}
    trainable_params = {id(parameter) for parameter in model[1].parameters()}
    assert optimized_params == trainable_params
    assert optimized_params.isdisjoint(frozen_params)


def test_freeze_backbone_keeps_classifier_trainable_then_unfreezes_all():
    import torch

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 2),
    )

    freeze_backbone_for_head_training(model, classifier_keywords=("2",))

    assert all(not parameter.requires_grad for parameter in model[0].parameters())
    assert all(parameter.requires_grad for parameter in model[2].parameters())

    unfreeze_all(model)

    assert all(parameter.requires_grad for parameter in model.parameters())


def test_freeze_backbone_prefers_get_classifier_over_fc_name_matches():
    import torch

    class TinyTimmLike(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Module()
            self.block.fc1 = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 2)

        def get_classifier(self):
            return self.head

    model = TinyTimmLike()

    freeze_backbone_for_head_training(model)

    assert all(not parameter.requires_grad for parameter in model.block.fc1.parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
