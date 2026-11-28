"""KernelBench level 1, problem 26 in krn: the exact GELU as the host method `x.gelu()` on a device tensor."""

from kbench import setup

import krn


def gelu(x):
    return x.gelu()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(gelu)(krn.tensor(x, device=device)).numpy())
