"""KernelBench level 1, the reductions over dimension 1 in NumPy: the function `params.op` names, over axis 1."""

from functools import partial

import numpy as np
from kbench import setup


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(partial(getattr(np, data.params["op"]), axis=1))(x))
