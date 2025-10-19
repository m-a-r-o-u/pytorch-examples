"""Toy convolutional neural network classifier workload."""

from typing import Tuple

import torch
from torch import nn
from torch.utils.data import TensorDataset


def build_workload(args) -> Tuple[nn.Module, TensorDataset, nn.Module]:
    channels = args.channels
    image_size = args.image_size
    num_classes = args.num_classes
    dataset_size = args.dataset_size

    inputs = torch.randn(dataset_size, channels, image_size, image_size)
    targets = torch.randint(0, num_classes, (dataset_size,))

    dataset = TensorDataset(inputs, targets)

    model = nn.Sequential(
        nn.Conv2d(channels, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, num_classes),
    )
    loss_fn = nn.CrossEntropyLoss()
    return model, dataset, loss_fn
