from importlib.metadata import version

import pytest
from kbench import setup

from tests.bench.common.py.torch_attention import flash_version


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    api = pytest.importorskip(
        "flash_attn",
        reason="unsupported: flash-attn 2.8.3.post2 ships wheels for x86-64, CPython 3.9 to 3.13, CUDA 12 and torch "
        "2.8 at most, none of which this Python 3.14, CUDA 13 environment takes",
    )
    if version("flash-attn").split(".")[0] != "2":
        pytest.skip("unsupported: the installed flash-attn distribution is outside version 2")
    flash_version(data, bench, api)
