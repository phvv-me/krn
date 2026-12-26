import pytest
from kbench import setup
from kbench.tensors import to_numpy

from tests.bench.common.py.nvmath_gram import Product
from tests.bench.common.py.torch_rows import compressed

from . import common


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    product = Product(common.pack(data, compressed))
    data.product_route = "cublas_gemm_strided_batched_ex"
    common.charge(data)
    common.check(data, to_numpy(bench(product.batched)()))
