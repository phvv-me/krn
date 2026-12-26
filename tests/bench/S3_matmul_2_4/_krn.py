from dataclasses import replace

import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

import krn
from krn import T
from krn.la import N2M4, NM
from krn.la.sparse import Csr
from krn.lang.nv import sparse_unit_refusal
from tests.bench.S3_matmul_2_4.common import pad_tiles


def multiply(a, b):
    return a @ b


def sparse_mma(data, bench, device):
    a, b = data.inputs
    left, right = pad_tiles(a, b, 16, 32, 8)
    packed = NM.prune(krn.tensor(left, device=device), N2M4)
    operand = krn.tensor(right, device=device)
    m, n = left.shape[0], right.shape[1]
    moved = left.nbytes // 2 + left.size // 8 + right.nbytes + 4 * m * n
    data.work = replace(data.work, bytes=moved)
    product = bench(multiply)(packed, operand)
    return product.numpy()[: a.shape[0], : b.shape[1]]


def sparse_rows(data, bench, device):
    a, b = data.inputs
    m, k = a.shape
    kept, positions = N2M4.compress(a)
    cols = (positions + 4 * np.arange(k // 4)[None, :, None]).reshape(-1).astype(np.uint32)
    offsets = np.arange(m + 1, dtype=np.uint32) * (k // 2)
    indices = krn.tensor(cols, device=device)
    values = krn.tensor(kept.reshape(-1).astype(np.float32), device=device)
    rhs = krn.tensor(b.astype(np.float32), device=device)
    moved = 4 * (kept.size + b.size + m * b.shape[1]) + cols.nbytes + offsets.nbytes
    data.work = replace(data.work, bytes=moved)
    matrix = Csr(
        values=values, rows=T.u32(m), columns=T.u32(k), indices=indices, indptr=krn.tensor(offsets, device=device)
    )
    return bench(multiply)(matrix, rhs).numpy()


@setup
def check(data, bench, device):
    if data.encoded:
        raise NamedRefusal("unsupported: MXFP8 needs a decoder that reads compressed rows directly")
    if data.inputs[0].dtype.name in ("float16", "bfloat16") and sparse_unit_refusal(device.target) is None:
        result = sparse_mma(data, bench, device)
    else:
        result = sparse_rows(data, bench, device)
    data.check(result)
