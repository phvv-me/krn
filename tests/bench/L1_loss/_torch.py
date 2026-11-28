"""KernelBench level 1, the losses in eager PyTorch: the functions of `torch.nn.functional` where one exists, on
CUDA or MPS."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import Codec, best_device, to_numpy


def mse(codec: Codec, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions, targets = codec.decode(predictions), codec.decode(targets)
    return torch.mean((predictions - targets) ** 2).reshape(1)


def cross_entropy(codec: Codec, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits, targets = codec.decode(logits), codec.decode(targets)
    labels = torch.clamp(torch.floor(targets * logits.shape[1]).long(), max=logits.shape[1] - 1)
    return torch.nn.functional.cross_entropy(logits, labels).reshape(1)


def huber(codec: Codec, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions, targets = codec.decode(predictions), codec.decode(targets)
    return torch.nn.functional.smooth_l1_loss(predictions, targets).reshape(1)


def kl_batchmean(codec: Codec, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions, targets = codec.decode(predictions), codec.decode(targets)
    return torch.nn.functional.kl_div(torch.log(predictions), targets, reduction="batchmean").reshape(1)


LOSS = torch.nn.TripletMarginLoss(margin=1.0)


def triplet(codec: Codec, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """The mean loss of three (batch, features) tensors in the codec's type, as float32 of shape (1,)."""
    anchor, positive, negative = (codec.decode(t).float() for t in (anchor, positive, negative))
    return LOSS(anchor, positive, negative).reshape(1)


def hinge(codec: Codec, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions, targets = codec.decode(predictions), codec.decode(targets)
    return torch.mean(torch.clamp(1 - predictions * targets, min=0)).reshape(1)


VERSIONS = {
    "L1_094_mse_loss": mse,
    "L1_095_cross_entropy_loss": cross_entropy,
    "L1_096_huber_loss": huber,
    "L1_098_kl_div_loss": kl_batchmean,
    "L1_099_triplet_margin_loss": triplet,
    "L1_100_hinge_loss": hinge,
}


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    codec = Codec(name)
    scaled = data.params["loss"] == "kl_div"
    held = (codec.hold(x / x.sum(axis=1, keepdims=True) if scaled else x) for x in data.inputs)
    data.check(to_numpy(bench(partial(VERSIONS[data.problem], codec))(*held)))
