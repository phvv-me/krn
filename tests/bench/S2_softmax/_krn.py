from dataclasses import replace

from kbench import setup
from packed_rows import check_output
from padded_rows import padded_pack

import krn
from krn import Matrix, T, block, kernel, math, target
from krn.la.sparse import PackedRows, lane_sum


@kernel
def normalize[E: T.fp](x: PackedRows[E], out: Matrix[E]) -> None:
    """Normalize bounded positive logits over each row's support."""
    row, lane = T.i64(block.index().x), block.thread_rank()
    total = 0.0
    for j in range(lane, T.u32(out.shape[1]), target.warp_size):
        out[row, j] = 0
    for _, value in x.row(row, lane, target.warp_size):
        if value != 0:
            total += math.exp(value.to(T.f32), method="precise")
    mass = lane_sum(total)
    block.sync()
    for col, value in x.row(row, lane, target.warp_size):
        if value != 0:
            out[row, col] = math.exp(value.to(T.f32), method="precise") / mass


@setup
def check(data, bench, device):
    (values,) = data.inputs
    x = padded_pack(data, device, values)
    out = krn.empty(values.shape, dtype=x.values.dtype, device=device)
    data.product_route = normalize.name
    data.work = replace(data.work, flop=3 * data.input_nnz, bytes=data.storage_bytes + values.nbytes)
    grid = krn.Blocks(len(values), threads=device.target.warp_size)
    bench(normalize)(x, out, launch=grid)
    check_output(data, out.numpy())
