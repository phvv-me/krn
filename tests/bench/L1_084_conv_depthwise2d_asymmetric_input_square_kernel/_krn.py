"""KernelBench level 1, problem 84 in krn: the convolution family, one group per channel (depthwise).

`krn.lib.convolution.Conv` sums, over the taps, each channel's weight times its own shifted input tile."""

from kbench import setup

import krn
from krn.lib.convolution import Conv


@setup
def check(data, bench, device):
    x, w = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(Conv(groups=x.shape[1]))(x, w).numpy())
