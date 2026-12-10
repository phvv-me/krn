"""KernelBench level 1, problem 89 in krn: the running sum along each row, the declared scan `cumsum(1)` over the whole
matrix, which the compiler splits across blocks. The accumulator type is the argument `acc`, f32 here, and the
output's type is its own.
"""

from kbench import setup

from krn import Matrix, T, empty, kernel
from tests.bench.common.py.block_operands import measure, place_inputs

ACC = T.f32


@kernel
def cumsum_rows[E: T.fp, D: T.fp, A: T.fp](x: Matrix[E], out: Matrix[D], acc: type[A]) -> None:
    out[:, :] = x[:, :].to(acc).cumsum(1)


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a running sum below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    with device:
        (held,), unpack = place_inputs(data, device)
        out = empty(held.shape, dtype=_output_type(data.inputs[0], held.dtype), device=device)
        measure(bench, unpack, cumsum_rows, held, out, acc=ACC)
        data.check(out.numpy())
