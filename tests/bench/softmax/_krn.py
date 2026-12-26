"""The softmax of each row in krn: the library call (`function`), the callback family from example 293 (`by`, `then`)
and the kernel over a sparse matrix's rows (`stored`)."""

from dataclasses import replace

from kbench import setup
from packed_rows import check_output
from padded_rows import padded_pack

import krn
from krn import Kernel, Matrix, T, Tile, block, items, kernel, math, target
from krn.la.sparse import PackedRows, lane_sum
from tests.bench.common.py.axis_operations import check_axis


@kernel
def soften[E: T.fp](
    x: Matrix[E], y: Matrix[E], by: Kernel[[Tile[T.f32]], Tile[T.f32]], then: Kernel[[Tile[T.f32]], Tile[T.f32]]
) -> None:
    for r in items(x.shape[0]):
        mapped = by(x[r, :].to(T.f32))
        y[r, :] = then(mapped / mapped.sum())


@kernel
def exp_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.exp(v, method="precise")


@kernel
def log_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.log(v, method="precise")


@kernel
def square_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return v * v


@kernel
def root_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.sqrt(v)


@kernel
def same(v: Tile[T.f32]) -> Tile[T.f32]:
    return v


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


def check_stored(data, bench, device):
    (values,) = data.inputs
    x = padded_pack(data, device, values)
    out = krn.empty(values.shape, dtype=x.values.dtype, device=device)
    data.product_route = normalize.name
    data.work = replace(data.work, flop=3 * data.input_nnz, bytes=data.storage_bytes + values.nbytes)
    grid = krn.Blocks(len(values), threads=device.target.warp_size)
    bench(normalize)(x, out, launch=grid)
    check_output(data, out.numpy())


@setup
def check(data, bench, device):
    if "function" in data.params:
        check_axis(data, bench, device, data.params["function"])
        return
    if "stored" in data.params:
        check_stored(data, bench, device)
        return
    (values,) = data.inputs
    x = krn.tensor(values, device=device)
    out = krn.empty(values.shape, dtype=x.dtype, device=device)
    by = {"exp": exp_of, "square": square_of}[data.params["by"]]
    then = {"identity": same, "log": log_of, "sqrt": root_of}[data.params["then"]]
    bench(soften)(x, out, by, then)
    data.check(out.numpy())
