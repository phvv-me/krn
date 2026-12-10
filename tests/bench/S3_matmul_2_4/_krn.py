from dataclasses import replace
from functools import partial

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, Vector, items, kernel
from krn.la import N2M4, NM
from krn.la.sparse import Csr, spmm
from krn.lang.nv import nm_matmul, sparse_unit_refusal
from tests.bench.common.py.block_operands import measure, place_inputs
from tests.bench.S3_matmul_2_4.common import pad_tiles


@kernel
def gather_kept(a: Matrix[T.f32], columns: Vector[T.u32], values: Vector[T.f32]) -> None:
    for slot in items(values):
        row = slot // (a.shape[1] // 2)
        values[slot] = a[row, columns[slot]]


def sparse_mma(data, bench, device):
    a, b = data.inputs
    left, right = pad_tiles(a, b, 16, 32, 8)
    packed = NM.prune(krn.tensor(left, device=device), N2M4)
    operand = krn.tensor(right, device=device)
    m, n = left.shape[0], right.shape[1]
    moved = left.nbytes // 2 + left.size // 8 + right.nbytes + 4 * m * n
    data.work = replace(data.work, bytes=moved)
    product = bench(nm_matmul)(packed, operand)
    return product.numpy()[: a.shape[0], : b.shape[1]]


def sparse_rows(data, bench, device):
    a, b = data.inputs
    m, k = a.shape
    kept, positions = N2M4.compress(a)
    cols = (positions + 4 * np.arange(k // 4)[None, :, None]).reshape(-1).astype(np.uint32)
    offsets = np.arange(m + 1, dtype=np.uint32) * (k // 2)
    indices = krn.tensor(cols, device=device)
    stages = ()
    if data.encoded:
        (dense, rhs), unpack = place_inputs(data, device)
        values = krn.empty(kept.size, dtype=T.f32, device=device)
        stages = (*unpack, partial(gather_kept, dense, indices, values))
        # The decoder writes dense A, then the gather reads half its lanes and writes the compressed values.
        moved = data.work.bytes - a.nbytes // 2 + 2 * kept.nbytes + 2 * cols.nbytes + offsets.nbytes
    else:
        values = krn.tensor(kept.reshape(-1), device=device)
        rhs = krn.tensor(b, device=device)
        moved = kept.nbytes + cols.nbytes + offsets.nbytes + b.nbytes + 4 * m * b.shape[1]
    data.work = replace(data.work, bytes=moved)
    matrix = Csr(
        values=values, rows=T.u32(m), columns=T.u32(k), indices=indices, indptr=krn.tensor(offsets, device=device)
    )
    out = krn.empty((m, b.shape[1]), dtype=T.f32, device=device)
    measure(bench, stages, spmm, matrix, rhs, out)
    return out.numpy()


@setup
def check(data, bench, device):
    if data.inputs[0].dtype.name in ("float16", "bfloat16") and sparse_unit_refusal(device.target) is None:
        result = sparse_mma(data, bench, device)
    else:
        result = sparse_rows(data, bench, device)
    data.check(result)
