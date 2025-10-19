"""Simple multi-layer perceptron classifier workload."""

from typing import Tuple

import torch
from torch import nn
from torch.utils.data import TensorDataset


def build_workload(args) -> Tuple[nn.Module, TensorDataset, nn.Module]:
    feature_dim = args.feature_dim
    hidden_dim = args.hidden_dim
    num_classes = args.num_classes
    dataset_size = args.dataset_size

    inputs = torch.randn(dataset_size, feature_dim)
    targets = torch.randint(0, num_classes, (dataset_size,))

    dataset = TensorDataset(inputs, targets)
    model = nn.Sequential(
        nn.Linear(feature_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    )
    loss_fn = nn.CrossEntropyLoss()
    return model, dataset, loss_fn
