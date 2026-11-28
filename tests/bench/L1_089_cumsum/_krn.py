"""KernelBench level 1, problem 89 in krn, the written-kernel route: the running sum along each row, the declared scan
`cumsum(1)` over the whole matrix, which the compiler splits across blocks. `_krn_library.py` is the library route,
`x.cumsum(axis=1)`.
The accumulator type is the argument `acc`, f32 here, and the output's type is its own.
"""

from kbench import setup

from krn import Matrix, T, empty, kernel, tensor

ACC = T.f32


@kernel
def cumsum_rows[E: T.fp, D: T.fp, A: T.fp](x: Matrix[E], out: Matrix[D], acc: type[A]) -> None:
    out[:, :] = x[:, :].to(acc).cumsum(1)


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a running sum below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = tensor(x, device=device)
    out = empty(x.shape, dtype=_output_type(x, held.dtype), device=device)
    bench(cumsum_rows[device])(held, out, acc=ACC)
    data.check(out.numpy())
