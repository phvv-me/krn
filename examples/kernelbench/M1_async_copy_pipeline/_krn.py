"""Correctness folder M1 (async copy pipeline) in krn: the 8 by 8 tile sums of common.py, looped over k as
`pipelined(K, 8)` with no stage count, with `stages=2`, with `stages=3` and with `stages=AUTO`, each checked against the
same reference.

The stage count asks for a copy ring, and a target without ASYNC_COPY refuses an explicit stage count by name (tile's
rule, asserted here). On a target with ASYNC_COPY the staged variants must reproduce the reference, and so must the
unstaged and AUTO variants on every target; a device that refuses the staged variants is unsupported, never a pass.
"""

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

from krn import AUTO, Const, Matrix, Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature


@kernel
def row_sums(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8):
        acc += a[rows, ks]
    out[rows, cols] = acc


@kernel
def row_sums_staged(a: Matrix[T.i32], out: Matrix[T.i32], stages: Const[int]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += a[rows, ks]
    out[rows, cols] = acc


@kernel
def row_sums_auto(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=AUTO):
        acc += a[rows, ks]
    out[rows, cols] = acc


@setup
def check(data, device):
    (values,) = data.inputs
    a = np.floor(values).astype(np.int32)
    launch = Tiles((a.shape[0], 8), (8, 8))
    direct = np.zeros((a.shape[0], 8), np.int32)
    row_sums[device](a, direct, launch=launch)
    data.check(direct.reshape(-1).astype(np.float64))
    refused = []
    for stages in (2, 3):
        staged = np.zeros_like(direct)
        if device.target.has(Feature.ASYNC_COPY):
            row_sums_staged[device](a, staged, stages, launch=launch)
            data.check(staged.reshape(-1).astype(np.float64))
            continue
        try:
            row_sums_staged[device](a, staged, stages, launch=launch)
        except TargetError as error:
            if "ASYNC_COPY" not in str(error):
                raise
            refused.append(f"stages={stages}: {error.reason}")
            continue
        raise AssertionError(f"stages={stages} ran on {device.target.arch}, which has no ASYNC_COPY")
    automatic = np.zeros_like(direct)
    row_sums_auto[device](a, automatic, launch=launch)
    data.check(automatic.reshape(-1).astype(np.float64))
    if refused:
        raise NamedRefusal(
            f"unsupported on {device.target.arch}: krn refuses an explicit stage count by name ({'; '.join(refused)}); "
            "the unstaged and AUTO rings matched the reference"
        )
