"""KernelBench level 1, problem 86 in krn: `krn.lib.convolution.Conv` twice, a depthwise stage of padding 1 with one
group a channel, then a pointwise stage."""

from kbench import setup

import krn
from krn.lib.convolution import Conv


def depthwise_separable(x, depthwise, pointwise):
    return Conv()(Conv(padding=1, groups=x.shape[1])(x, depthwise), pointwise)


@setup
def check(data, bench, device):
    x, depthwise, pointwise = (krn.tensor(a, device=device) for a in data.inputs)
    data.check(bench(depthwise_separable)(x, depthwise, pointwise).numpy())
