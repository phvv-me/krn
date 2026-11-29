"""KernelBench level 1, problem 88 in krn: MinGPT's tanh GELU as host operators and the host method `tanh`.

The constant 0.7978845608028654 is sqrt(2 / pi), as the KernelBench source writes it.
"""

from kbench import setup

import krn


def new_gelu(x):
    return 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x**3)).tanh(method="precise"))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(new_gelu)(krn.tensor(x, device=device)).numpy())
