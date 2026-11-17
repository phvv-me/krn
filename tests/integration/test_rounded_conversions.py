"""`x.to(T, mode)`: a conversion that must round, rounded toward the side its mode names, on every device.

A conversion rounds where a float becomes an integer, where a float becomes a float that does not hold it, and where an
integer becomes a float with fewer bits. Each is checked for the 4 modes (`T.rn`, `T.rd`, `T.ru`, `T.rz`) against the
exact value as a fraction, placed on the grid of the result by comparing fractions (`tests/helpers/exact_grid.py`). A
float operand of an integer conversion is kept inside the integer's range, since a conversion out of range has no
defined result. A pair that needs `f64` is refused by name where the target has no 64-bit float, and a conversion that
does not round is refused with a mode."""

import math
from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Feature, Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError
from tests.helpers.exact_grid import ceil_to, floor_to, mismatches, nearest

MODES = ("rn", "rd", "ru", "rz")
BF16 = ml_dtypes.bfloat16
type Pair = tuple[type[np.generic], type[np.generic]]  # the type a conversion reads, then the type it gives
TO_INTEGER: list[Pair] = [
    (np.float32, np.int32), (np.float32, np.uint8), (np.float16, np.int16), (BF16, np.int32), (np.float64, np.int64),
]  # fmt: skip
TO_FLOAT: list[Pair] = [
    (np.float32, np.float16), (np.float32, BF16), (np.float16, BF16), (BF16, np.float16), (np.float64, np.float32),
    (np.float64, np.float16),
]  # fmt: skip
FROM_INTEGER: list[Pair] = [
    (np.int32, np.float32), (np.int64, np.float32), (np.uint64, np.float32), (np.int32, np.float16), (np.uint32, BF16),
    (np.int16, np.float16), (np.int64, np.float64), (np.uint64, np.float64),
]  # fmt: skip
NO_FLOAT64 = "64-bit float"


@kernel
def converted[S: T.Scalar, D: T.Scalar](x: Vector[S], out: Matrix[D]) -> None:
    """Row k of `out` is `x` converted to the type of `out` by mode k of `MODES`."""
    for i in items(x.shape[0]):
        out[0, i] = x[i].to(out.dtype, T.rn)
        out[1, i] = x[i].to(out.dtype, T.rd)
        out[2, i] = x[i].to(out.dtype, T.ru)
        out[3, i] = x[i].to(out.dtype, T.rz)


@kernel
def exact(whole: Vector[T.i32], real: Vector[T.f32], wide: Vector[T.i64], kept: Vector[T.f32]) -> None:
    for i in items(whole.shape[0]):
        wide[i] = whole[i].to(T.i64, T.rd)
        kept[i] = real[i].to(T.f32, T.ru)


@kernel
def flagged(x: Vector[T.f32], out: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.u1, T.rz)


def named(pair: Pair) -> str:
    return f"{np.dtype(pair[0]).name}-{np.dtype(pair[1]).name}"


def launched(device: krn.host.Device, operands: np.ndarray, target: type[np.generic]) -> np.ndarray | None:
    """The 4 rows of `converted` on a device, of dtype `target` and shape (4, n) for the n operands.

    It is None where the pair needs `f64` and the target refuses it by name."""
    out = np.zeros((len(MODES), operands.size), target)
    if np.float64 in (operands.dtype.type, target) and Feature.FLOAT64 not in device.target.features:
        with pytest.raises(TargetError, match=NO_FLOAT64):
            converted[device](operands, out)
        return None
    converted[device](operands, out)
    return out


def on_side(exact: Fraction, grid: type[np.floating], mode: str, zero: float) -> np.floating:
    """An exact value on the grid of a float type by a mode; an exact zero keeps the zero it came from."""
    if exact == 0:
        return grid(zero)
    if mode == "rn":
        return nearest(exact, grid)
    down = mode == "rd" or (mode == "rz" and exact > 0)
    return floor_to(exact, grid) if down else ceil_to(exact, grid)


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
    # the 2 ends of the integer type, where the source type holds them: its largest value not above the top
    ends = [floor_to(Fraction(int(info.max)), source), ceil_to(Fraction(int(info.min)), source)]
    operands = np.concatenate([operands, np.array([end for end in ends if np.isfinite(end)], source)])
    sides = {"rn": round, "rd": math.floor, "ru": math.ceil, "rz": math.trunc}
    for device in krn.devices():
        out = launched(device, operands, target)
        if out is None:
            continue
        for row, mode in enumerate(MODES):
            want = np.array([sides[mode](float(value)) for value in operands], target)
            wrong = np.flatnonzero(out[row] != want)[:3]
            assert wrong.size == 0, (device.target.arch, mode, operands[wrong], out[row][wrong], want[wrong])


@pytest.mark.parametrize("pair", TO_FLOAT, ids=named)
def test_a_float_becomes_the_float_on_the_side_its_mode_names_on_every_device(
    pair: tuple[type[np.floating], type[np.floating]],
) -> None:
    source, target = pair
    rng = np.random.default_rng(6)
    top = float(ml_dtypes.finfo(target).max)
    special = np.array(
        [0.0, -0.0, 1.0, -1.0, top, top * 1.0001, -top * 1.0001, 1e-9, np.inf, -np.inf, np.nan], np.float64
    )
    with np.errstate(all="ignore"):
        operands = np.concatenate([special, rng.standard_normal(600) * 10.0 ** rng.uniform(-5, 5, 600)]).astype(source)
    plain = np.array([not np.isfinite(value) for value in operands])
    for device in krn.devices():
        out = launched(device, operands, target)
        if out is None:
            continue
        for row, mode in enumerate(MODES):
            wants = [
                target(value) if plain[i] else on_side(Fraction(float(value)), target, mode, float(value))
                for i, value in enumerate(operands)
            ]
            wrong = mismatches(device, out[row], wants)
            assert not wrong, (device.target.arch, mode, [(operands[i], out[row][i], wants[i]) for i in wrong])


@pytest.mark.parametrize("pair", FROM_INTEGER, ids=named)
def test_an_integer_becomes_the_float_on_the_side_its_mode_names_on_every_device(
    pair: tuple[type[np.integer], type[np.floating]],
) -> None:
    source, target = pair
    info = np.iinfo(source)
    rng = np.random.default_rng(7)
    edges = [0, 1, 5, info.max, info.max - 1, info.min, 2**24 + 1, 2**25 + 3, 2**11 + 1, 65519, 65520, 2**53 + 1]
    # beside a tie of bf16 that a float32 lands on: 2**30 + 2**22 is the tie, and its neighbors are not
    edges += [2**30 + 2**22 + 1, 2**30 + 2**22, 2**30 + 2**22 - 1, 3 * 2**22 + 1]
    special = np.array([value for value in edges if info.min <= value <= info.max], source)
    mirrored = np.array([-int(value) for value in special if info.min <= -int(value) <= info.max], source)
    operands = np.concatenate([special, mirrored, rng.integers(info.min, info.max, 600, dtype=source)])
    for device in krn.devices():
        out = launched(device, operands, target)
        if out is None:
            continue
        for row, mode in enumerate(MODES):
            wants = [on_side(Fraction(int(value)), target, mode, 0.0) for value in operands]
            wrong = mismatches(device, out[row], wants)
            assert not wrong, (device.target.arch, mode, [(operands[i], out[row][i], wants[i]) for i in wrong])


def test_a_mode_changes_nothing_where_a_conversion_is_exact_on_every_device() -> None:
    whole, real = np.array([-7, 0, 5, 2**31 - 1], np.int32), np.array([0.5, -2.5, 1e-3, 7.0], np.float32)
    for device in krn.devices():
        wide, kept = np.zeros(4, np.int64), np.zeros(4, np.float32)
        exact[device](whole, real, wide, kept)
        assert np.array_equal(wide, whole) and np.array_equal(kept, real), (device.target.arch, wide, kept)


def test_a_mode_is_refused_by_name_where_it_names_no_side_on_every_device() -> None:
    real = np.array([0.5, 2.0], np.float32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"f32 to u1 is no such conversion"):
            flagged[device](real, np.zeros(2, np.bool_))
