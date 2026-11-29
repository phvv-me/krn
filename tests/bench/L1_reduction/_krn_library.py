"""KernelBench level 1, the reductions over dimension 1 through krn's host methods: `x.mean(axis=1)`, `x.max`,
`x.min`, `x.argmax` and `x.argmin`. Each takes the device's vendor graph where it has one (MPSGraph on an Apple GPU)
and krn's own kernels elsewhere."""

from kbench import setup

import krn


def reduced(x, op):
    return getattr(x, op)(axis=1)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(reduced)(krn.tensor(x, device=device), data.params["op"]).numpy())
