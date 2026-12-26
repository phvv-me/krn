"""KernelBench level 1, problem 89 in krn: the running sum along each row, the declared scan `cumsum(1)` over the whole
matrix, which the compiler splits across blocks. The accumulator type is the argument `acc`, f32 here, and the
output's type is its own.

GPU MODE problem 2 is the host call `x.cumsum()` on a device vector, the row scan of `krn.ops.tensor_scan` over one row:
each chunk's total in one launch, then each chunk scanned after the totals before it in a second."""

from kbench import setup

from krn import Matrix, T, empty, kernel
from tests.bench.common.py.block_operands import measure, place_inputs

ACC = T.f32


@kernel
def cumsum_rows[E: T.fp, D: T.fp, A: T.fp](x: Matrix[E], out: Matrix[D], acc: type[A]) -> None:
    out[:, :] = x[:, :].to(acc).cumsum(1)


def prefix_sum(x):
    return x.cumsum(axis=0)


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a running sum below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    with device:
        (held,), unpack = place_inputs(data, device)
        if len(held.shape) == 1:
            data.check(measure(bench, unpack, prefix_sum, held).numpy())
            return
        out = empty(held.shape, dtype=_output_type(data.inputs[0], held.dtype), device=device)
        measure(bench, unpack, cumsum_rows, held, out, acc=ACC)
        data.check(out.numpy())
