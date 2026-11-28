from functools import partial

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.runtime.host import Device

from ..helpers.named_refusals import ran


@kernel
def divide(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8]) -> None:
    for i in items(a.shape[0]):
        quotient[i] = a[i] // b[i]


def _launch(device: Device, dividend: np.ndarray, divisor: np.ndarray) -> None:
    divide[device](
        krn.tensor(dividend, device=device),
        krn.tensor(divisor, device=device),
        krn.empty(dividend.size, dtype=T.i8, device=device),
    )
    device.sync()


@pytest.mark.parametrize(
    ("dividend", "divisor", "error"),
    [(7, 0, ZeroDivisionError), (-128, -1, OverflowError)],
    ids=["zero-divisor", "minimum-over-minus-one"],
)
def test_the_refused_division_raises_on_every_device(dividend: int, divisor: int, error: type[Exception]) -> None:
    a = np.array([dividend], np.int8)
    b = np.array([divisor], np.int8)
    for device in krn.devices():
        try:
            completed = ran(device, partial(_launch, device, a, b))
        except error:
            continue
        assert not completed, f"{dividend} // {divisor} did not raise {error.__name__} on {device}"
