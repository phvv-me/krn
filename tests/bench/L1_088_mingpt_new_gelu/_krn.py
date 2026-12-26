"""KernelBench level 1, problem 88 in krn: MinGPT's tanh GELU through `each`, the maps' family kernel.

The constant 0.7978845608028654 is sqrt(2 / pi). The tanh is the precise version: the approximate one is an NVIDIA
instruction thousands of ulp from the value near zero, outside the agreement bound of this problem.
"""

from kbench import setup

from krn import T, Tile, kernel, math
from tests.bench.common.py.elementwise import check_each


@kernel
def new_gelu[A: T.fp](v: A | Tile[A]) -> A | Tile[A]:
    return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v), method="precise"))


@setup
def check(data, bench, device):
    check_each(data, bench, device, new_gelu)
