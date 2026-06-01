from PIL import Image

from src.datasets.cifar import build_cifar_transforms


def test_large_image_size_transform_resizes_cifar_before_training_crop():
    train_transform, eval_transform = build_cifar_transforms("cifar10", image_size=224)
    image = Image.new("RGB", (32, 32))

    train_tensor = train_transform(image)
    eval_tensor = eval_transform(image)

    assert tuple(train_tensor.shape) == (3, 224, 224)
    assert tuple(eval_tensor.shape) == (3, 224, 224)


def test_cifar_native_image_size_transform_keeps_original_crop_recipe():
    train_transform, eval_transform = build_cifar_transforms("cifar10", image_size=32)
    image = Image.new("RGB", (32, 32))

    train_tensor = train_transform(image)
    eval_tensor = eval_transform(image)

    assert tuple(train_tensor.shape) == (3, 32, 32)
    assert tuple(eval_tensor.shape) == (3, 32, 32)
