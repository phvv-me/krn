"""KernelBench level 1, the convolutions in krn: the convolution family.

`krn.lib.convolution.Conv` sums, over the kernel's taps, matrix products of tiles read straight from the input and the
weights."""

from kbench import setup

import krn
from krn.lib.convolution import Conv


@setup
def check(data, bench, device):
    x, w = (krn.tensor(a, device=device) for a in data.inputs)
    padding, dilation = (
        tuple(value) if isinstance(value, list) else value
        for value in (data.params.get("padding", 0), data.params.get("dilation", 1))
    )
    conv = Conv(padding=padding, dilation=dilation, transposed=data.params.get("transposed", False))
    data.check(bench(conv)(x, w).numpy())
