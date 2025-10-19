import argparse
import os
import time
from dataclasses import dataclass
from typing import Callable, Tuple

import torch
import torch.distributed as dist
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler, TensorDataset

import workloads


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyTorch synthetic workloads for quick benchmarking"
    )
    parser.add_argument(
        "--workload",
        choices=workloads.WORKLOADS.keys(),
        default="linear_regression",
        help="Select the synthetic workload to run.",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size for the DataLoader."
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Optional cap on steps per epoch for even faster runs.",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Optimizer learning rate."
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0, help="Optimizer weight decay (L2)."
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="Momentum factor for SGD. Ignored when using Adam.",
    )
    parser.add_argument(
        "--optimizer",
        choices=["sgd", "adam"],
        default="adam",
        help="Optimizer to use for training.",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=2048,
        help="Number of synthetic samples to generate.",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=128,
        help="Dimensionality of vector inputs for non-image workloads.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden dimension for multilayer perceptron workloads.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of classes for classification workloads.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=28,
        help="Image width/height for convolutional workloads.",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=1,
        help="Number of image channels for convolutional workloads.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Preferred device to use (e.g., 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for random number generators."
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Enable DistributedDataParallel training.",
    )
    parser.add_argument(
        "--backend",
        default="nccl",
        help="Process group backend to use when distributed training is enabled.",
    )
    parser.add_argument(
        "--init-method",
        default="env://",
        help="Initialization method for distributed training (e.g., env:// or tcp://...).",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="World size for distributed training. Defaults to the WORLD_SIZE env var.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Rank for distributed training. Defaults to the RANK env var.",
    )
    args = parser.parse_args()
    return args


def setup_distributed(args: argparse.Namespace) -> Tuple[int, int]:
    if not args.distributed:
        return 0, 1

    rank = args.rank
    world_size = args.world_size
    if rank is None:
        rank = int(os.environ.get("RANK", 0))
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))

    if args.init_method == "env://":
        dist.init_process_group(backend=args.backend)
    else:
        dist.init_process_group(
            backend=args.backend,
            init_method=args.init_method,
            world_size=world_size,
            rank=rank,
        )
    return rank, world_size


def cleanup_distributed(args: argparse.Namespace) -> None:
    if args.distributed and dist.is_initialized():
        dist.destroy_process_group()


def configure_device(args: argparse.Namespace, rank: int) -> torch.device:
    desired_device = args.device
    if args.distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if desired_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested but not available.")
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        if desired_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested but not available.")
            device = torch.device(desired_device)
        else:
            device = torch.device("cpu")
    return device


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloader(
    dataset: TensorDataset,
    batch_size: int,
    distributed: bool,
) -> tuple[DataLoader, Sampler | None]:
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=True)
    else:
        sampler = None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
    )
    return loader, sampler


def select_optimizer(
    optimizer_name: str,
    parameters,
    learning_rate: float,
    weight_decay: float,
    momentum: float,
):
    if optimizer_name == "sgd":
        return optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay, momentum=momentum)
    if optimizer_name == "adam":
        return optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: Callable,
    optimizer: optim.Optimizer,
    device: torch.device,
    steps_per_epoch: int | None,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for steps, (inputs, targets) in enumerate(data_loader, start=1):
        if steps_per_epoch is not None and steps > steps_per_epoch:
            break
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if steps == 0:
        return 0.0
    return total_loss / steps


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
    steps_limit: int | None,
) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for steps, (inputs, targets) in enumerate(data_loader, start=1):
            if steps_limit is not None and steps > steps_limit:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            total_loss += loss.item()
    if steps == 0:
        return 0.0
    return total_loss / steps


@dataclass
class TrainingComponents:
    model: nn.Module
    data_loader: DataLoader
    sampler: Sampler | None
    loss_fn: Callable
    optimizer: optim.Optimizer


def instantiate_workload(args: argparse.Namespace) -> tuple[nn.Module, TensorDataset, Callable]:
    workload_builder = workloads.WORKLOADS[args.workload]
    return workload_builder(args)


def prepare_model(
    model: nn.Module, device: torch.device, distributed: bool
) -> nn.Module:
    model = model.to(device)
    if not distributed:
        return model

    if device.type == "cuda":
        return DDP(model, device_ids=[device.index])
    return DDP(model)


def create_optimizer(args: argparse.Namespace, model: nn.Module) -> optim.Optimizer:
    return select_optimizer(
        args.optimizer,
        model.parameters(),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
    )


def assemble_training_components(
    args: argparse.Namespace, device: torch.device
) -> TrainingComponents:
    model, dataset, loss_fn = instantiate_workload(args)
    model = prepare_model(model, device, args.distributed)
    data_loader, sampler = build_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        distributed=args.distributed,
    )
    optimizer = create_optimizer(args, model)
    return TrainingComponents(model, data_loader, sampler, loss_fn, optimizer)


def run_training(
    args: argparse.Namespace,
    components: TrainingComponents,
    device: torch.device,
    rank: int,
) -> None:
    for epoch in range(1, args.epochs + 1):
        if components.sampler is not None:
            components.sampler.set_epoch(epoch)
        epoch_start = time.time()
        train_loss = train_one_epoch(
            components.model,
            components.data_loader,
            components.loss_fn,
            components.optimizer,
            device,
            args.steps_per_epoch,
        )
        epoch_duration = time.time() - epoch_start
        eval_loss = evaluate(
            components.model,
            components.data_loader,
            components.loss_fn,
            device,
            args.steps_per_epoch,
        )
        if rank == 0:
            print(
                f"Epoch {epoch:02d} | train loss {train_loss:.4f} | "
                f"eval loss {eval_loss:.4f} | {epoch_duration:.2f}s"
            )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rank, world_size = setup_distributed(args)

    try:
        device = configure_device(args, rank)
        if rank == 0:
            print(f"Using device: {device}")
            if args.distributed:
                print(
                    f"Running in distributed mode with world size {world_size}."
                )

        components = assemble_training_components(args, device)
        run_training(args, components, device, rank)
    finally:
        cleanup_distributed(args)


if __name__ == "__main__":
    main()
