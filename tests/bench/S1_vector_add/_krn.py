from dataclasses import replace

from kbench import setup
from packed_rows import check_output
from padded_rows import padded_pack

import krn
from krn import T, Vector, block, kernel, target
from krn.la.sparse import PackedRows


@kernel
def add[E: T.fp](a: PackedRows[E], b: Vector[E], out: Vector[E]) -> None:
    """One block owns a strip, including its implicit zeros."""
    row, lane = T.i64(block.index().x), block.thread_rank()
    first = row * 64
    for j in range(lane, 64, target.warp_size):
        i = first + T.i64(j)
        if i < b.shape[0]:
            out[i] = b[i]
    block.sync()
    for col, value in a.row(row, lane, target.warp_size):
        index = first + T.i64(col)
        if value != 0 and index < b.shape[0]:
            out[index] = value.to(T.f32) + b[index].to(T.f32)


@setup
def check(data, bench, device):
    left, right = data.inputs
    a = padded_pack(data, device, left)
    b = krn.tensor(right, device=device)
    out = krn.empty_like(b, device=device)
    data.product_route = add.name
    data.work = replace(data.work, flop=data.input_nnz, bytes=data.storage_bytes + 2 * right.nbytes)
    grid = krn.Blocks((right.size + 63) // 64, threads=device.target.warp_size)
    bench(add)(a, b, out, launch=grid)
    check_output(data, out.numpy())
