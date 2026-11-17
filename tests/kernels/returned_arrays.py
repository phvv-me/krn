"""Kernels that return arrays and take unannotated parameters: the forms the device tests launch, and the shapes that
the return grammar refuses. Each refused kernel is launched by a test that names the rule it breaks."""

from types import SimpleNamespace

from krn import Const, atomic, block, empty, empty_like, full, grid, items, kernel, pipelined, struct
from krn import types as T

memory = SimpleNamespace(empty=empty)  # the retired spelling: the grammar refuses `memory.empty` before any call


@struct
class Tiles:
    rows: Const[int] = 4
    cols: Const[int] = 8


@kernel
def hash_u32(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = ((x[i] * 40503) >> 4) ^ x[i]
    return out


@kernel
def scaled_simt(a, x, y):
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = a * x[i] + y[i]
    return out


@kernel
def widened(data):
    out = empty_like(data, T.u32)
    for i in items(data.shape[0]):
        out[i] = T.u32(data[i]) + T.u32(i)
    return out


@kernel
def scaled_rows(t: Tiles, x):
    y = empty_like(x)
    rows = block.tile(t.rows)
    for cs in pipelined(x.shape[1], t.cols):
        y[rows, cs] = x[rows, cs] * 2
    return y


@kernel
def halves(x):
    lo = empty_like(x)
    hi = empty_like(x)
    for i in items(x.shape[0]):
        lo[i] = x[i]
        hi[i] = x[i] + 1
    return lo, hi


@kernel
def first_store_types(x):
    out = empty(x.shape)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def total(x):
    acc = full(1, 0, dtype=T.u32)
    for i in items(x.shape[0]):
        atomic.add(acc, 0, x[i])
    return acc


@kernel
def copy_like(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def copy_named(x):
    out = empty_like(x, T.f32)
    for i in items(x.shape[0]):
        out[i] = T.f32(x[i])
    return out


@kernel
def scale_by_integer(x, out, k):
    for i in items(x.shape[0]):
        out[i] = x[i] * k


@kernel
def sized_by_data(x):
    out = empty(x[0], dtype=T.f32)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def read_before_write(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i] + out[0]
    return out


@kernel
def stored_under_branch(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        if x[i] > 0.0:
            out[i] = x[i]
    return out


@kernel
def stored_python_number(x):
    out = empty(x.shape)
    for i in items(x.shape[0]):
        out[i] = 0
    return out


@kernel
def stored_other_type(x):
    out = empty_like(x, T.u32)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def retired_allocation(x):
    out = memory.empty(x.shape, dtype=T.f32, space="global")
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def rank_zero(x):
    out = empty((), dtype=T.f32)
    return out


@kernel
def items_on_rank_two(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out


@kernel
def stored_twice(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
        out[i] = x[i] + 1
    return out


@kernel
def full_without_dtype(x):
    total = full(1, 0)
    for i in items(x.shape[0]):
        atomic.add(total, 0, 1)
    return total


@kernel
def full_of_an_expression(x):
    total = full(1, x[0], dtype=T.f32)
    return total


@kernel
def returns_a_parameter(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return x


@kernel
def allocated_not_returned(x):
    out = empty_like(x)
    spare = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
        spare[i] = x[i]
    return out


@kernel
def pipelined_wrong_extent(t: Tiles, x):
    y = empty_like(x)
    rows = block.tile(t.rows)
    for cs in pipelined(x.shape[0], t.cols):
        y[rows, cs] = x[rows, cs]
    return y


@kernel
def axis_not_covered(t: Tiles, x):
    y = empty_like(x)
    rows = block.tile(t.rows)
    col = 0
    y[rows, col] = x[rows, col]
    return y


@kernel
def tuple_repeats(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
    return out, out


@kernel
def breaks_the_loop(x):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i]
        break
    return out
