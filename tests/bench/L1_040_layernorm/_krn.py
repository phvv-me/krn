"""KernelBench level 1, problem 40 in krn: LayerNorm over the three trailing axes, as the library call `normalize` with
`center=math.mean` and `scale=partial(math.rms, eps=1e-5)` on a device tensor."""

from functools import partial

from kbench import setup

from krn import math
from krn.la import normalize
from tests.bench.common.py.block_operands import measure, place_inputs


@setup
def check(data, bench, device):
    (held,), unpack = place_inputs(data, device)
    data.check(measure(bench, unpack, normalize, held, 3, center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy())
