"""The lanes of packed words in eager PyTorch, on CUDA or MPS. torch has no packed types, so its narrowing cast stands
in for the unpack: `.to(torch.int8)` or `.to(torch.int16)` of the word shifted right keeps a lane's bits as two's
complement, the unsigned reading masks them, and the lanes are packed back by shift and sum, in int64 so every word
stays exact. The dtype view of the word buffer stands in for a float word, copied with `clone`."""

from functools import partial

import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import best_device, hold, to_numpy

from tests.bench.packed_words.common import LANES, words_of

NARROW = {4: torch.int8, 2: torch.int16}


def pack(lanes: list[torch.Tensor], bits: int) -> torch.Tensor:
    return torch.stack([(lane & ((1 << bits) - 1)) << bits * k for k, lane in enumerate(lanes)]).sum(dim=0)


def unpack(count: int, words: torch.Tensor) -> torch.Tensor:
    bits = 32 // count
    signed = [(words >> bits * k).to(NARROW[count]).long() for k in range(count)]
    unsigned = [lane & ((1 << bits) - 1) for lane in signed]
    return torch.stack([*unsigned, pack(unsigned, bits), *signed, pack(signed, bits)], dim=1)


def copy_words(words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return words.view(torch.float16).clone(), words.view(torch.bfloat16).clone()


@setup
def check(data, bench):
    if (name := best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    (codes,), kind = data.inputs, data.params["kind"]
    words = hold(words_of(codes, kind).view(np.int32), name)
    if kind == "floats":
        copies = bench(copy_words)(words)
        data.check(np.stack([to_numpy(copy).view(np.uint32) for copy in copies], axis=1).astype(np.float64))
    else:
        data.check(to_numpy(bench(partial(unpack, LANES[kind]))(words)))
