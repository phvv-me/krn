from kbench import setup

from krn import math
from tests.bench.common.py.math_accuracy import check_accuracy
from tests.bench.N4_fast_math_bounds.common import STATED_ULP, reference


@setup
def check(data, bench, device):
    check_accuracy(data, bench, device, math.rsqrt, reference, STATED_ULP, margin=0.005)
