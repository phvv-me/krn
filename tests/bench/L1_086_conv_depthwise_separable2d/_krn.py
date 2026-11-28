"""KernelBench level 1, problem 86 in krn: a depthwise convolution (padding 1) then a pointwise one, the family twice.

`krn.lib.convolution.Conv` runs each: one group per channel first, then one product over the channels."""

from kbench import setup

import krn
from krn.lib.convolution import Conv


def separable(x, depthwise, pointwise):
    return Conv()(Conv(padding=1, groups=x.shape[1])(x, depthwise), pointwise)


@setup
def check(data, bench, device):
    x, depthwise, pointwise = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(separable)(x, depthwise, pointwise).numpy())
