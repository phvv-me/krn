import pytest
from kbench import setup

from ._nvmath import compare


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, "batched", "cublas_gemm_strided_batched_ex")
