from kbench import setup
from kbench.plugin import NamedRefusal

from krn.errors import TargetError
from krn.fast import math as fast
from tests.bench.common.py.math_accuracy import check_accuracy
from tests.bench.N4_fast_math_bounds.common import STATED_ULP, reference


@setup
def check(data, bench, device):
    try:
        check_accuracy(data, bench, device, fast.rsqrt, reference, STATED_ULP, margin=0.005)
    except TargetError as error:
        if "rsqrt" not in error.feature:
            raise
        raise NamedRefusal(f"unsupported on {device.target.arch}: {error.reason}") from error
