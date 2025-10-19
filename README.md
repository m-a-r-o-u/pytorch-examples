# PyTorch Synthetic Workloads

This repository provides a collection of lightweight synthetic machine learning workloads built with [PyTorch](https://pytorch.org/). They are intended for quickly validating hardware or software setups without downloading datasets or running long training jobs. All workloads generate random data and finish within a few seconds by default.

## Features

- Multiple workloads: linear regression, multi-layer perceptron classifier, and convolutional neural network classifier.
- Fast synthetic datasets that keep runtimes short.
- Configurable training hyperparameters exposed through `argparse`.
- Optional distributed execution using PyTorch `DistributedDataParallel`, suitable for scaling from a single GPU to multiple GPUs across nodes.

## Installation

These examples require Python 3.9+ and PyTorch. You can install PyTorch by following the [official instructions](https://pytorch.org/get-started/locally/).

Clone this repository and install the dependencies if necessary:

```bash
pip install torch torchvision
```

## Usage

The entry point is `train.py`. Select a workload and configure the training parameters using command-line arguments:

```bash
python train.py --workload mlp_classifier --epochs 3 --batch-size 128 --learning-rate 0.01
```

Common arguments include:

- `--workload`: `linear_regression`, `mlp_classifier`, or `cnn_classifier`.
- `--epochs`: number of training epochs (default: 2).
- `--batch-size`: batch size for the synthetic DataLoader (default: 64).
- `--steps-per-epoch`: limit the number of steps processed per epoch for extra-fast runs.
- `--learning-rate`, `--weight-decay`, `--momentum`, `--optimizer`: standard optimizer hyperparameters.
- `--dataset-size`, `--feature-dim`, `--hidden-dim`, `--num-classes`, `--image-size`, `--channels`: workload-specific settings.
- `--device`: select `cpu`, `cuda`, or a specific CUDA device like `cuda:0`.
- `--seed`: reproducibility seed.

### Distributed Training

To scale across multiple GPUs or nodes, enable the `--distributed` flag and launch the script with `torchrun` (recommended) or provide the rank information manually. Example with two GPUs on a single node:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 train.py --workload cnn_classifier --distributed --epochs 2
```

The script respects standard distributed environment variables such as `RANK`, `WORLD_SIZE`, and `LOCAL_RANK`. You can customize the backend and initialization method with `--backend` and `--init-method`.

## License

This project is provided under the MIT License.
