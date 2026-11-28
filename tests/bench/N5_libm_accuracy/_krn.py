"""Correctness folder N5 in krn: the libm sine, krn.math.sin, the precise row each device prints, over a normal range.

A device must stay within the ULP bound its sin docstring states (common.py), measured on this folder's inputs, and the
result is checked against the float64 reference through the folder's manifest tolerance."""

import numpy as np
from kbench import setup

import krn
from krn import Items, Vector, items, kernel
from krn import math as kmath
from krn import types as T
from krn.facts.targets import CPU, NV, Apple, Target

# The stated bounds mirror common.py, which the harness reads for the expected values; a variant does not import its
# folder's common module, so the two copies are kept in step by hand. Keyed by target class, as N4 keys its bound.
STATED_ULP: dict[type[Target], float] = {Apple: 3.455, CPU: 0.84585, NV: 1.505}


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
def check(data, bench, device):
    (x,) = data.inputs
    held, written = krn.tensor(x, device=device), krn.empty(x.shape, dtype=T.f32, device=device)
    bench(strict_sin[device])(held, written, launch=Items(x.size))
    out = written.numpy()
    bound = STATED_ULP.get(type(device.target))
    if bound is not None:
        worst = float(ulp_error(out, reference(x)).max())
        assert worst <= bound, (device.target.arch, worst, bound)
    data.check(out)  # in float32, so the ulp band reads float32 spacings, as for every other version
