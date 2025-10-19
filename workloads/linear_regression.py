"""Lightweight linear regression workload."""

from typing import Tuple

import torch
from torch import nn
from torch.utils.data import TensorDataset


def build_workload(args) -> Tuple[nn.Module, TensorDataset, nn.Module]:
    feature_dim = args.feature_dim
    dataset_size = args.dataset_size

    true_weights = torch.randn(feature_dim, 1)
    true_bias = torch.randn(1)

    inputs = torch.randn(dataset_size, feature_dim)
    noise = 0.01 * torch.randn(dataset_size, 1)
    targets = inputs @ true_weights + true_bias + noise

    dataset = TensorDataset(inputs, targets)
    model = nn.Linear(feature_dim, 1)
    loss_fn = nn.MSELoss()
    return model, dataset, loss_fn
