from kbench import setup

from krn.ops.convolution import Conv
from tests.bench.common.py.block_operands import measure, place_inputs
from tests.bench.L1_convolution.common import geometry


@setup
def check(data, bench, device):
    (x, w), unpack = place_inputs(data, device)
    _, stride, padding, dilation, extra, groups, transposed = geometry(x, w, data.params)
    conv = Conv(
        stride=stride, padding=padding, dilation=dilation, groups=groups, transposed=transposed, output_padding=extra
    )
    data.check(measure(bench, unpack, conv, x, w).numpy())
