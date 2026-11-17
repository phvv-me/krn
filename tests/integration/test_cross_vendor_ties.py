"""Cross-vendor ties (X1): the X2 cases on every device `krn.devices()` lists, each through its default route.

The cases and kernels are X2's, so the same source runs everywhere. Every device's result must lie within the same
derived band of the Python reference, and so every pair of devices agrees within twice the band (`_tie` asserts both).
Exact where the arithmetic is exact: the affine map, the integer prefix sum and product, and float32 sums of integer
values. A float32 band elsewhere, for random values: `float32_band` in X2, which cites Higham's bound for a recursive
sum and an inner product. On this machine the devices are apple_m4 (metal route) and neon (cpu route).

The NVIDIA rows run the same cases on every NVIDIA device listed. None is listed here, so they skip by name; the card
round runs them on silo RTX 5080, pedro-cvlab RTX 4090 and crimson RTX 3090 GPU 1 (GPU 1 only). The integer tile product
accumulates in int32 and is checked against its exact value on every device, so it is not a float tie.
"""

import numpy as np
import pytest

import krn
from krn.facts.targets import NV
from tests.integration.test_route_differential import CASES, integer_product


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
        for n in (1, 17, 33):
            operand = krn.tensor(np.ones((n, n), np.int32), device=device)
            out = integer_product[device](operand, operand).numpy()
            np.testing.assert_array_equal(out, np.full((n, n), n, np.int32), err_msg=f"{n} on {device}")
