"""KernelBench level 1, problems 86 and 87 in krn: `krn.ops.convolution.Conv` twice, a depthwise stage of padding 1 with
one group a channel and then a pointwise stage, or the pointwise stage alone."""

from functools import partial

from kbench import setup

from krn import T, empty
from krn.ops.convolution import Conv
from krn.ops.product.kernels import widened
from tests.bench.common.py.block_operands import measure, place_inputs


def depthwise_separable(x, depthwise, pointwise):
    return Conv()(Conv(padding=1, groups=x.shape[1])(x, depthwise), pointwise)


@setup
def check(data, bench, device):
    inputs, unpack = place_inputs(data, device)
    if len(inputs) == 2:
        data.check(measure(bench, unpack, Conv(), *inputs).numpy())
        return
    if inputs[0].dtype != T.f32:
        scratch = tuple(empty(x.shape, dtype=T.f32, device=device) for x in inputs)
        unpack = tuple(
            partial(widened, x.reshape(1, -1), y.reshape(1, -1)) for x, y in zip(inputs, scratch, strict=True)
        )
        inputs = scratch
    data.check(measure(bench, unpack, depthwise_separable, *inputs).numpy())
