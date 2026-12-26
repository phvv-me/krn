"""GPU MODE problem 2 in krn: the inclusive prefix sum as the host call `x.cumsum()` on a device vector, the row scan
of `krn.ops.tensor_scan` over one row: each chunk's total in one launch, then each chunk scanned after the totals
before it in a second."""

from kbench import setup

from tests.bench.common.py.block_operands import measure, place_inputs


def prefix_sum(x):
    return x.cumsum(axis=0)


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    data.check(measure(bench, unpack, prefix_sum, x).numpy())
