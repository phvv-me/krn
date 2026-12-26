import pytest
from kbench import setup

from ._nvmath import compare


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, "syrkx", "cublas_ssyrkx")
