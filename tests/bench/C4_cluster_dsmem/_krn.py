"""Correctness folder C4 (cluster and distributed shared memory) in krn: each pair of rows swapped, against the
partner-row reference of common.py.

The host passes the integer parts, as it does to every other language, and the rows cross as a flip through global
memory in tiles of 16-byte accesses, as the leaders' do: two cluster barriers a row of 512 bytes took six times the
copy on GH200 (anatomy.md, GH200 second part), and tests/hardware/cluster/probe.py keeps the exchange through
distributed shared memory. A packed input is decoded and its integer parts taken on the device, in the timed call.
"""

from functools import partial

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Tensor, Tiles, block, items, kernel, math
from krn import types as T
from tests.bench.C4_cluster_dsmem.common import paired_words
from tests.bench.common.py.block_operands import measure, place_inputs

THREADS = 128
PAIRS = 8


@kernel
def stage_words[E: T.fp](values: Matrix[E], words: Tensor[T.i32, T.L[3]]) -> None:
    for pair, half, col in items(words):
        row = 2 * pair + half
        if row >= values.shape[0]:
            row = values.shape[0] - 1
        words[pair, half, col] = math.floor(values[row, col].to(T.f32)).to(T.i32)


@kernel
def exchange_rows(words: Tensor[T.i32, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    pairs, cols = block.tile(PAIRS, THREADS)
    out[pairs, 0, cols] = words[pairs, 1, cols]
    out[pairs, 1, cols] = words[pairs, 0, cols]


@setup
def check(data, bench, device):
    with device:
        (values,) = data.inputs
        pairs = (values.shape[0] + 1) // 2
        out = krn.empty((pairs, 2, THREADS), dtype=T.i32, device=device)
        if data.encoded:
            (decoded,), unpack = place_inputs(data, device)
            words = krn.empty((pairs, 2, THREADS), dtype=T.i32, device=device)
            stages = (*unpack, partial(stage_words, decoded, words))
        else:
            words, stages = krn.tensor(paired_words(np.asarray(values)).reshape(pairs, 2, THREADS), device=device), ()
        measure(bench, stages, exchange_rows, words, out, launch=Tiles((pairs, THREADS), (PAIRS, THREADS)))
        data.check(out.numpy().reshape(-1)[: values.size])
