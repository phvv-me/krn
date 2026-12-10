import numpy as np
import pytest

import krn
from krn.facts.targets import NV

from .test_route_differential import CASES, integer_product


@pytest.mark.parametrize("case", tuple(CASES))
def test_the_cases_tie_on_every_device_krn_devices_lists(case: str) -> None:
    CASES[case](list(krn.devices()), None)


@pytest.mark.parametrize("case", tuple(CASES))
def test_the_cases_tie_on_every_nvidia_device_listed(case: str) -> None:
    if not (nvidia := [device for device in krn.devices() if isinstance(device.target, NV)]):
        pytest.skip(
            "no NVIDIA device is listed on this machine: the card round runs these rows on silo RTX 5080, "
            "pedro-cvlab RTX 4090 and crimson RTX 3090 GPU 1"
        )
    CASES[case](nvidia, None)


def test_the_integer_tile_product_runs_in_int32_on_every_device() -> None:
    for device in krn.devices():
        with device:
            for n in (1, 17, 33):
                operand = krn.tensor(np.ones((n, n), np.int32), device=device)
                out = integer_product(operand, operand).numpy()
                np.testing.assert_array_equal(out, np.full((n, n), n, np.int32), err_msg=f"{n} on {device}")
