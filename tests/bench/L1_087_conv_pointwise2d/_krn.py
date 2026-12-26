"""KernelBench level 1, problem 87 in krn: the convolution family.

`krn.ops.convolution.Conv` sums, over the kernel's taps, matrix products of tiles read straight from the input and the
weights."""

from kbench import setup

from krn.ops.convolution import Conv
from tests.bench.common.py.block_operands import measure, place_inputs


@setup
def check(data, bench, device):
    inputs, unpack = place_inputs(data, device)
    data.check(measure(bench, unpack, Conv(), *inputs).numpy())
