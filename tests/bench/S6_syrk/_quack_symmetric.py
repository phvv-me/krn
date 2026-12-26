"""QuACK triangular GEMM on compressed bands with interval matching."""

import pytest
from kbench import setup

from ._quack import compare


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    compare(data, bench, symmetric=True)
