from functools import partial

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.math import where
from krn.runtime.host import Device

from ..helpers.named_refusals import ran


@kernel
def divide(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8]) -> None:
    for i in items(a):
        quotient[i] = a[i] // b[i]


def _launch(device: Device, dividend: np.ndarray, divisor: np.ndarray) -> None:
    with device:
        divide(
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


@kernel
def guarded(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8], remainder: Vector[T.i8]) -> None:
    for i in items(a):
        refused = (b[i] == 0) | ((a[i] == -128) & (b[i] == -1))
        divisor = where(refused, 1, b[i])
        quotient[i] = a[i] // divisor
        remainder[i] = a[i] % divisor


@kernel
def guarded_against_zero(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8]) -> None:
    for i in items(a):
        divisor = where(b[i] == 0, 1, b[i])
        quotient[i] = a[i] // divisor


@kernel
def guard_read_before_a_store(a: Vector[T.i8], b: Vector[T.i8], quotient: Vector[T.i8]) -> None:
    for i in items(a):
        refused = b[i] == 0
        b[i] = 0
        divisor = where(refused, 1, b[i])
        quotient[i] = a[i] // divisor


def test_a_division_its_own_guard_rules_out_divides_every_pair_on_every_device() -> None:
    pairs = np.arange(65536, dtype=np.uint16).view(np.int8).reshape(-1, 2)
    a, b = np.ascontiguousarray(pairs[:, 1]), np.ascontiguousarray(pairs[:, 0])
    refused = (b == 0) | ((a == -128) & (b == -1))
    divisor = np.where(refused, 1, b).astype(np.int8)
    for device in krn.devices():
        with device:
            quotient, remainder = (krn.empty(a.size, dtype=T.i8, device=device) for _ in range(2))
            guarded(krn.tensor(a, device=device), krn.tensor(b, device=device), quotient, remainder)
            np.testing.assert_array_equal(quotient.numpy(), a // divisor, err_msg=f"quotients on {device}")
            np.testing.assert_array_equal(remainder.numpy(), a % divisor, err_msg=f"remainders on {device}")


def test_a_guard_that_leaves_a_failure_open_still_raises_it_on_every_device() -> None:
    cases = [
        (guarded_against_zero, -128, -1, OverflowError),
        (guard_read_before_a_store, 7, 3, ZeroDivisionError),
    ]
    for device in krn.devices():
        for function, dividend, divisor, error in cases:
            a, b = (krn.tensor(np.array([value], np.int8), device=device) for value in (dividend, divisor))
            quotient = krn.empty(1, dtype=T.i8, device=device)

            def launch(function=function, a=a, b=b, quotient=quotient, device=device) -> None:
                with device:
                    function(a, b, quotient)
                    device.sync()

            try:
                completed = ran(device, launch)
            except error:
                continue
            assert not completed, f"{function.name} did not raise {error.__name__} on {device}"
