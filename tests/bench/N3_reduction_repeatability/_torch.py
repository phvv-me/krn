"""Correctness folder N3 in eager PyTorch: float32 row sums by `torch.sum(x, dim=1, keepdim=True)`, within the float32
bound of common.py's float64 sums. torch's CUDA and MPS reductions keep one order for one shape and launch, which
stands in for krn's repeatable mode: two further launches of torch's own kernel must repeat the same bits (the timed
call may be Inductor's kernel under torch.compile, whose order differs, so it is not compared bit for bit)."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def row_sums(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(x, dim=1, keepdim=True)


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    x = hold(data.inputs[0], name)
    sums = to_numpy(bench(row_sums)(x))
    again, once_more = (to_numpy(row_sums(x)).view(np.uint32) for _ in range(2))
    np.testing.assert_array_equal(again, once_more, err_msg="repeated bits of torch.sum")
    data.check(sums)
