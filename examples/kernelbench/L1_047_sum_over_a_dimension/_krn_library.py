"""KernelBench level 1, problem 47 in krn: `sum` over dimension 1 with keepdims, as a host call on a device tensor."""

from kbench import setup

import krn


def sum_over_dim1(x):
    return x.sum(axis=1, keepdims=True)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(krn.tensor(x, device=device)).numpy())
