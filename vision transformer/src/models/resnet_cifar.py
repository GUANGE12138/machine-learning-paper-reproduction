from torch import nn


def resnet18_cifar(num_classes: int = 10) -> nn.Module:
    try:
        from torchvision.models import resnet18
    except ImportError as exc:
        raise ImportError("Install torchvision to use model.name=resnet18_cifar") from exc

    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
