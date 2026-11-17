"""Correctness folder N4 in krn: the approximate reciprocal square root, fast.rsqrt, on the device the folder runs on.

A device that prints an approximate form must stay within the ULP bound that form states (common.py). A device with no
approximate form refuses fast.rsqrt by name: that item is skipped as unsupported, a distinct state, and any other
refusal fails. The result is also checked against the float64 reference through the folder's manifest tolerance."""

import numpy as np
import pytest
from kbench import setup

from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Apple
from krn.fast import math as fast

# The stated bounds and the ULP measure mirror common.py, which the harness reads for the expected values; a variant
# does not import its folder's common module, so the two copies are kept in step by hand.
STATED_ULP = {"apple": 0.82}


def reference(x: np.ndarray) -> np.ndarray:
    return 1.0 / np.sqrt(x.astype(np.float64))


def ulp_error(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    _, exponent = np.frexp(np.abs(exact))
    with np.errstate(all="ignore"):
        error = np.abs(got.astype(np.float64) - exact) / np.ldexp(1.0, exponent - 24)
    return np.where(np.isnan(error), np.inf, error)


@kernel
def fast_rsqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.rsqrt(x[i])


@setup
def check(data, device):
    (x,) = data.inputs
    out = np.zeros_like(x)
    try:
        fast_rsqrt[device](x, out, launch=Items(x.size))
    except TargetError as error:
        if "rsqrt" not in str(error) or "Instead:" not in str(error):
            raise
        pytest.skip(f"unsupported on {device.target.arch}: fast.rsqrt is refused by name, with no approximate form")
    vendor = "apple" if isinstance(device.target, Apple) else device.target.vendor
    bound = STATED_ULP.get(vendor)
    if bound is not None:
        worst = float(ulp_error(out, reference(x)).max())
        assert worst <= bound + 0.005, (device.target.arch, worst, bound)
    data.check(out.astype(np.float64))
