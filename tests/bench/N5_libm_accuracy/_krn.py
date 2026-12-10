from kbench import setup

from krn import math
from tests.bench.common.py.math_accuracy import check_accuracy
from tests.bench.N5_libm_accuracy.common import STATED_ULP, reference


@setup
def check(data, bench, device):
    check_accuracy(data, bench, device, math.sin, reference, STATED_ULP)
