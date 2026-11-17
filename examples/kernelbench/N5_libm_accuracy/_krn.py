"""Correctness folder N5 in krn: the libm sine, krn.math.sin, the precise row each device prints, over a normal range.

A device must stay within the ULP bound its sin docstring states (common.py), measured on this folder's inputs, and the
result is checked against the float64 reference through the folder's manifest tolerance."""

import numpy as np
from kbench import setup

from krn import Items, Vector, items, kernel
from krn import math as kmath
from krn import types as T
from krn.facts.targets import CPU, Apple

# The stated bounds and the ULP measure mirror common.py, which the harness reads for the expected values; a variant
# does not import its folder's common module, so the two copies are kept in step by hand.
STATED_ULP = {"apple": 3.455, "cpu": 0.84585, "nv": 1.505}


def reference(x: np.ndarray) -> np.ndarray:
    return np.sin(x.astype(np.float64))


def ulp_error(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    _, exponent = np.frexp(np.abs(exact))
    with np.errstate(all="ignore"):
        error = np.abs(got.astype(np.float64) - exact) / np.ldexp(1.0, exponent - 24)
    return np.where(np.isnan(error), np.inf, error)


@kernel
def strict_sin(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.sin(x[i])


@setup
def check(data, device):
    (x,) = data.inputs
    out = np.zeros_like(x)
    strict_sin[device](x, out, launch=Items(x.size))
    if isinstance(device.target, Apple):
        vendor = "apple"
    elif isinstance(device.target, CPU):
        vendor = "cpu"
    else:
        vendor = device.target.vendor
    bound = STATED_ULP.get(vendor)
    if bound is not None:
        worst = float(ulp_error(out, reference(x)).max())
        assert worst <= bound, (device.target.arch, worst, bound)
    data.check(out.astype(np.float64))
