from kbench import setup

from krn import nn
from tests.bench.common.py.block_operands import measure, place_inputs


@setup
def check(data, bench, device):
    operands, unpack = place_inputs(data, device)
    out = measure(bench, unpack, nn.attention, *operands)
    data.check(out.numpy())
