"""Correctness folder F7 (packed float words) in eager PyTorch: each 32-bit word of common.py viewed as two float16
lanes and as two bfloat16 lanes and copied with `clone`; torch has no f16x2 type, so the dtype view of the word buffer
stands in for the packed word, its lanes in memory order. The copies leave the device in their own types and are read
back as words on the host; on CUDA or MPS."""

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy


def copy_words(words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return words.view(torch.float16).clone(), words.view(torch.bfloat16).clone()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = hold((codes.astype(np.uint32) | (partners << 16)).view(np.int32), name)
    copies = bench(copy_words)(words)
    data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
