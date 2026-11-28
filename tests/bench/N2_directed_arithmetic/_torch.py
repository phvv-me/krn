"""Correctness folder N2 (directed arithmetic) in eager PyTorch: float32 add and multiply of every pair rounded toward
minus infinity, plus infinity and zero. torch has no directed rounding mode, so the plain idiom stands in for it: the
round-to-nearest result, the exact error of that rounding, and `torch.nextafter` one step to the named side wherever
the error points there. Both errors are exact in float32 alone, so CUDA and MPS run the same path: Knuth's TwoSum for
the sum, and Dekker's TwoProduct for the product, each operand split into two halves of 12 significant bits whose
partial products are exact. The split rounds the operand's bit pattern to its top 12 bits, in place of Veltkamp's
multiply by 4097, which a compiler could contract into a fused multiply-add."""

import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def directions(nearest: torch.Tensor, error: torch.Tensor) -> list[torch.Tensor]:
    """The roundings down, up and toward zero of an exact value, given as its nearest float32 and that rounding's
    error."""
    down = torch.where(error < 0, torch.nextafter(nearest, torch.full_like(nearest, -torch.inf)), nearest)
    up = torch.where(error > 0, torch.nextafter(nearest, torch.full_like(nearest, torch.inf)), nearest)
    return [down, up, torch.where(nearest > 0, down, up)]


def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x as high + low: high is x rounded to 12 significant bits, low the exact rest, of at most 12 bits."""
    high = ((x.view(torch.int32) + 0x800) & -0x1000).view(torch.float32)
    return high, x - high


def directed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    total = a + b
    virtual = total - a
    total_error = (a - (total - virtual)) + (b - virtual)
    product = a * b
    (a_high, a_low), (b_high, b_low) = split(a), split(b)
    product_error = (((a_high * b_high - product) + a_high * b_low) + a_low * b_high) + a_low * b_low
    sums = directions(total, total_error)
    # an exact zero sum rounds down to -0 when either term is negative (IEEE 754, 6.3); nearest gave +0
    sums[0] = torch.where(total == 0, torch.where(a.signbit() | b.signbit(), -0.0, 0.0), sums[0])
    return torch.stack(sums + directions(product, product_error), dim=1)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    a, b = (hold(x, name) for x in data.inputs)
    data.check(to_numpy(bench(directed)(a, b)))
