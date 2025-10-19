"""Synthetic AI/ML workloads for quick PyTorch testing."""

from typing import Callable, Tuple

from torch import nn
from torch.utils.data import TensorDataset

from . import linear_regression, mlp_classifier, cnn_classifier

WorkloadBuilder = Callable[[object], Tuple[nn.Module, TensorDataset, Callable]]

WORKLOADS = {
    "linear_regression": linear_regression.build_workload,
    "mlp_classifier": mlp_classifier.build_workload,
    "cnn_classifier": cnn_classifier.build_workload,
}

__all__ = ["WORKLOADS", "WorkloadBuilder"]
