import math
from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T

from ..helpers.exact_grid import ceil_to, floor_to
from ..helpers.named_refusals import admitting

MODES = ("rn", "rd", "ru", "rz")
BF16 = ml_dtypes.bfloat16
type Pair = tuple[type[np.generic], type[np.generic]]
TO_INTEGER: list[Pair] = [
    (np.float32, np.int32),
    (np.float32, np.uint8),
    (np.float16, np.int16),
    (BF16, np.int32),
    (np.float64, np.int64),
]


@kernel
def converted[S: T.Scalar, D: T.Scalar](x: Vector[S], out: Matrix[D]) -> None:
    """Row k of `out` is `x` converted to the type of `out` by mode k of `MODES`."""
    for i in items(x):
        out[0, i] = x[i].to(out.dtype, T.rn)
        out[1, i] = x[i].to(out.dtype, T.rd)
        out[2, i] = x[i].to(out.dtype, T.ru)
        out[3, i] = x[i].to(out.dtype, T.rz)


def named(pair: Pair) -> str:
    return f"{np.dtype(pair[0]).name}-{np.dtype(pair[1]).name}"


def holding(pair: Pair) -> list[krn.host.Device]:
    """The devices that hold both types of a conversion; any other refuses it by name."""
    source, target = pair
    return admitting(lambda: converted(np.ones(1, source), np.zeros((len(MODES), 1), target)))


def launched(device: krn.host.Device, operands: np.ndarray, target: type[np.generic]) -> np.ndarray:
    """The 4 rows of `converted` on a device, of dtype `target` and shape (4, n) for the n operands."""
    with device:
        out = np.zeros((len(MODES), operands.size), target)
        converted(operands, out)
        return out


@pytest.mark.parametrize("pair", TO_INTEGER, ids=named)
def test_a_float_becomes_the_integer_on_the_side_its_mode_names_on_every_device(
    pair: tuple[type[np.floating], type[np.integer]],
) -> None:
    source, target = pair
    info = np.iinfo(target)
    low, high = max(float(info.min), -30000.0), min(float(info.max), 30000.0)
    rng = np.random.default_rng(5)
    special = np.array([0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, 0.75, -0.75, 7.0, 100.25], np.float64)
    operands = np.concatenate([special, rng.uniform(low, high, 500), rng.uniform(-4, 4, 500)])
    operands = np.clip(operands, low, high).astype(source)
    ends = [floor_to(Fraction(int(info.max)), source), ceil_to(Fraction(int(info.min)), source)]
    operands = np.concatenate([operands, np.array([end for end in ends if np.isfinite(end)], source)])
    sides = {"rn": round, "rd": math.floor, "ru": math.ceil, "rz": math.trunc}
    for device in holding(pair):
        out = launched(device, operands, target)
        for row, mode in enumerate(MODES):
            want = np.array([sides[mode](float(value)) for value in operands], target)
            wrong = np.flatnonzero(out[row] != want)[:3]
            assert wrong.size == 0, (device.target.arch, mode, operands[wrong], out[row][wrong], want[wrong])
