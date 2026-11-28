"""KernelBench level 1, problem 74 in krn: the convolution family, dilation=3, transposed=True.

`krn.lib.convolution.Conv` sums, over the kernel's taps, matrix products of tiles read straight from the input and the
weights."""

from kbench import setup

import krn
from krn.lib.convolution import Conv


@setup
def check(data, bench, device):
    x, w = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(Conv(dilation=3, transposed=True))(x, w).numpy())
