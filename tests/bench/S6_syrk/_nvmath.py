from functools import partial
from operator import methodcaller

import pytest
from kbench import setup
from kbench.marker import preparation
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.nvmath_gram import Banded, Dense
from tests.bench.common.py.torch_rows import compressed

from . import common


@preparation
def compare(data, bench, call, route):
    if data.structure == "symmetric":
        product = Dense(dense(data, data.inputs[0], partial(hold, device="cuda")))
    else:
        product = Banded(common.pack(data, compressed))
    data.product_route = route
    common.charge(data)
    common.check(data, to_numpy(bench(methodcaller(call))(product)))


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, "gram", "cublas_ssyrk")
