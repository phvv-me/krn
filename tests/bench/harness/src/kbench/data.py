"""The inputs, oracle and tolerance of one example at one size class: what a version file reads as `data`."""

import importlib.util
import math
import os
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path

import ml_dtypes
import numpy as np

from ._values import value
from .common import Common, Input, Tolerance


@value
class Cost:
    """The operations and bytes of one run at its sizes."""

    bytes: float
    flop: float


# the 8- and 4-bit floats, whose one step is too coarse a tolerance: they are checked against the reference rounded
# into their type, within NARROW_UNITS units of the type, which a version that rounds its float32 result correctly
# meets, a double rounding included
NARROW = frozenset({"float8_e4m3fn", "float8_e5m2", "float4_e2m1fn"})
NARROW_UNITS = 1.0
# the float64 copy of the bytes a run moves that a whole-output check may hold: an eighth of the machine's memory,
# 2 to 8 GiB, since the check holds several arrays of that size; a fixed 2 GiB left a norm or a loss over a 2 GB
# tensor unchecked on hosts of 62 GB (L1_037, L1_098, 2026-11-24)
CHUNK_ROWS = 1024  # the rows of a loss's reference at a time, past the whole-output budget
WHOLE_BYTES = min(max(2 * 2**30, os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 8), 8 * 2**30)
# the spacing of each number type at 1 and its smallest step: what a result rounded to the type may be off by
STEPS = {
    "float32": (2.0**-23, 2.0**-149), "float16": (2.0**-10, 2.0**-24), "bfloat16": (2.0**-7, 2.0**-133),
    "float8_e4m3fn": (2.0**-3, 2.0**-9), "float8_e5m2": (2.0**-2, 2.0**-16), "float4_e2m1fn": (2.0**-1, 2.0**-1),
}  # fmt: skip


class Data:
    """One example's arrays at one size class: `inputs` from its seed, `expected` from its float64 reference over
    `rows`, and the tolerance and `work` of the run. Each size class checks the whole output while the float64 copy
    of the bytes the run moves, its inputs and its output, fits WHOLE_BYTES: the check holds several arrays of the
    output's size. Past that, an example with a `[check]` table checks sampled rows, and one without (a total, a
    loss, a product no row sample has an oracle for) has no oracle, so `checked` stays False. Sampling below the
    budget once checked 8 elements of a million-element vector.

    `check` raises AssertionError outside the tolerance and keeps the largest error as `last_error`, in the output's
    units, and as `last_ulp`, in spacings of the dtype the version returned, which is the dtype it computed in. All
    versions are measured against the one reference on the same elements, so two versions inside the example's `ulp`
    bound differ from each other by at most twice it; `loose` says this version is outside the bound."""

    def __init__(self, common: Common, size_class: str, dtype: str | None = None) -> None:
        self.size_class = size_class
        self.problem = common.problem
        self.params = common.params
        self.sizes = common.at(size_class)
        rng = np.random.default_rng(common.seed)
        drawn = (_draw(rng, spec, self.sizes) for spec in common.inputs.values())
        # at a number type of its own, each float input is rounded to the type before the reference reads it
        self.inputs = tuple(a.astype(np.dtype(dtype)) if dtype and a.dtype.kind == "f" else a for a in drawn)
        self.checked = False
        self.expected: np.ndarray | None = None
        self.rows: slice | np.ndarray = slice(None)
        self.extent: int | None = None  # the sampled axis's length, which the output's leading axis must have
        whole = 2 * common.work.nbytes(self.sizes) <= WHOLE_BYTES
        if size_class == "small" or whole:
            self.expected = _reference(common)(*self.inputs)
        elif common.check is not None and common.check.mean:
            self.expected = _chunked_mean(common, self.inputs, self.sizes[common.check.batch])
        elif common.check is not None:
            batch = common.check.batch
            self.extent = self.sizes[batch]
            self.rows = _sample_rows(rng, self.extent, common.check.samples)
            sampled = [
                array[self.rows] if spec.shape[:1] == (batch,) else array
                for spec, array in zip(common.inputs.values(), self.inputs, strict=True)
            ]
            self.expected = _reference(common)(*sampled)
        self.tolerance: Tolerance = common.tolerance if dtype is None else _rounded(common.tolerance, dtype)
        self.equal_nan = common.check is not None and common.check.equal_nan
        self.work = Cost(flop=common.work.ops(self.sizes), bytes=common.work.moved(self.sizes, dtype))
        self.last_error: float | None = None
        self.last_ulp: float | None = None

    def _check_narrow(self, actual: np.ndarray, expected: np.ndarray) -> None:
        """Check a narrow output against the reference rounded into its type, within one unit of the type.

        A tolerance of a whole step in fp8 or fp4 passed an output of zeros wherever the true values sit below half
        a step (a long row's softmax), so the reference is rounded into the output's type first. Where that rounding
        leaves no nonzero value, no output can be told from one that skipped the work, and the cell stays unchecked:
        its rows read `timed`, never `correct`."""
        rounded = self._reference_in(actual, expected)
        sampled = actual.astype(np.float64)
        finite = np.isfinite(rounded)
        if not np.any(rounded[finite] != 0):
            return
        self.checked = True
        error = np.abs(sampled - rounded)
        magnitude = np.maximum(np.abs(sampled), np.abs(rounded))  # one code across a binade is one unit
        units = _units(error[finite], magnitude[finite], actual.dtype)
        self.last_error = float(np.nanmax(error[finite]))
        self.last_ulp = float(units.max())
        if self.last_ulp > NARROW_UNITS or not np.array_equal(np.isfinite(sampled), finite):
            raise AssertionError(
                f"{actual.dtype.name} output is {self.last_ulp:g} units of its type from the reference rounded into "
                f"it, past {NARROW_UNITS}, or differs in which elements are finite"
            )

    @staticmethod
    def _reference_in(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """`expected` rounded into the narrow type of `actual`, as float64.

        A format with no infinity rounds an infinite reference to NaN, or saturates it (OCP's conversion with
        saturation, NVIDIA's cvt.rn.satfinite): where the output saturated, either is the reference."""
        rounded = expected.astype(actual.dtype).astype(np.float64)
        sampled = actual.astype(np.float64)
        saturated = np.isinf(expected) & np.isnan(rounded)
        saturated &= sampled == np.copysign(float(ml_dtypes.finfo(actual.dtype).max), expected)
        return np.where(saturated, sampled, rounded)

    @property
    def loose(self) -> bool:
        """Whether the checked output is outside the example's agreement bound: right within the tolerance, and
        further from the reference than the versions of the example may differ."""
        bound = self.tolerance.ulp
        return self.checked and bound is not None and self.last_ulp is not None and self.last_ulp > bound

    def check(self, actual: np.ndarray) -> None:
        """Raise AssertionError unless the checked rows of `actual` match `expected` within the tolerance, and keep the
        largest error. NaN matches NaN only when the `[check]` table sets `equal_nan`. An exact tolerance (rtol and
        atol zero) also requires the sign of every zero, which `allclose` ignores. With no oracle at this size class it
        marks nothing."""
        if (expected := self.expected) is None:
            return
        self._require_rows(actual, expected)
        if actual.dtype.name in NARROW:
            self._check_narrow(actual[self.rows], expected)
            return
        self.checked = True
        sampled = actual[self.rows].astype(np.float64)
        self.last_error = float(np.nanmax(np.abs(sampled - expected)))
        self.last_ulp = _ulps(sampled, expected, actual.dtype)
        if not np.allclose(
            sampled, expected, rtol=self.tolerance.rtol, atol=self.tolerance.atol, equal_nan=self.equal_nan
        ):
            raise AssertionError(
                f"max abs error {self.last_error:.3g} is outside rtol {self.tolerance.rtol:g}, "
                f"atol {self.tolerance.atol:g}"
            )
        self._require_signs(sampled, expected, actual.dtype)

    def _require_rows(self, actual: np.ndarray, expected: np.ndarray) -> None:
        """Raise ValueError when a sampled check's rows cannot meet the reference's.

        That is a `[check]` table naming an axis other than the output's leading one."""
        if self.extent is not None and (actual.shape[0] != self.extent or actual[self.rows].shape != expected.shape):
            raise ValueError(
                f"the output of shape {actual.shape} has no rows that meet the reference's {expected.shape}: "
                f"`[check] batch` must name the output's leading axis, of {self.extent} rows"
            )

    def _require_signs(self, sampled: np.ndarray, expected: np.ndarray, dtype: np.dtype) -> None:
        """Raise AssertionError when an exact tolerance meets a float zero of the wrong sign.

        `allclose` passes such a zero; an integer output has no signed zero to hold to the reference's."""
        signed = ~np.isnan(expected)
        exact = self.tolerance.rtol == 0 and self.tolerance.atol == 0
        if (
            exact
            and dtype.kind == "f"
            and not np.array_equal(np.signbit(sampled[signed]), np.signbit(expected[signed]))
        ):
            raise AssertionError("an exact output differs from the reference in the sign of a zero")


def _units(error: np.ndarray, magnitude: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """`error` in units of the last place of `dtype` at each `magnitude`, the smallest normal's below it."""
    limits = ml_dtypes.finfo(dtype)
    exponent = np.maximum(np.frexp(magnitude)[1] - 1, limits.minexp)
    return error / np.ldexp(1.0, exponent - limits.nmant)


def _ulps(sampled: np.ndarray, expected: np.ndarray, dtype: np.dtype) -> float:
    """The largest error of `sampled` in spacings of `dtype` at the reference's magnitude, over the finite elements.

    A value smaller than the root mean square of the reference counts at that magnitude: a difference of two close
    numbers (a centered value, a logit near its row's maximum) is as exact as its operands, not as its own size. The
    spacing is read from the binary exponent, so the largest finite value has one too. The spacing of an integer or
    boolean output is 1, and an ml_dtypes float (bfloat16, the fp8 and fp4 types) has its own spacing."""
    finite = np.isfinite(expected) & np.isfinite(sampled)
    if not finite.any():
        return 0.0
    reference = np.abs(expected[finite])
    error = np.abs(sampled[finite] - expected[finite])
    if dtype.kind not in "fV":
        return float(error.max())
    peak = reference.max()
    typical = peak * np.sqrt(np.mean(np.square(reference / peak))) if peak else 0.0
    limits = ml_dtypes.finfo(dtype)
    exponent = np.maximum(np.frexp(np.maximum(reference, typical))[1] - 1, limits.minexp)
    return float((error / np.ldexp(1.0, exponent - limits.nmant)).max())


def _rounded(tolerance: Tolerance, dtype: str) -> Tolerance:
    """`tolerance` for an output rounded to the number type `dtype`: no tighter than one spacing of the type."""
    spacing, step = STEPS[dtype]
    return Tolerance(atol=max(tolerance.atol, step), rtol=max(tolerance.rtol, spacing), ulp=tolerance.ulp)


def _draw(rng: np.random.Generator, spec: Input, sizes: dict[str, int]) -> np.ndarray:
    """One input drawn at the shape of the size class, from its distribution and range, with its edge values first. The
    `codes` distribution is not drawn: it holds the bit patterns of its dtype in order, every pattern of a dtype of 16
    bits or fewer, or the inclusive `code_range` of the input, so its shape must have as many elements as there are
    patterns."""
    shape = tuple(sizes[name] for name in spec.shape)
    dtype = np.dtype(spec.dtype)
    match spec.distribution:
        case "uniform":
            array = rng.random(shape, dtype=dtype)
            array *= spec.high - spec.low
            array += spec.low
        case "normal":
            array = rng.standard_normal(shape, dtype=dtype)
            np.clip(array, spec.low, spec.high, out=array)
        case "codes":
            if spec.code_range is None and dtype.itemsize > 2:
                raise ValueError(f"codes without a code_range enumerates a dtype of 16 bits or fewer, not {dtype}")
            low, high = spec.code_range or (0, 2 ** (8 * dtype.itemsize) - 1)
            patterns = np.arange(low, high + 1, dtype=f"u{dtype.itemsize}").view(dtype)
            if patterns.size != math.prod(shape):
                raise ValueError(f"codes of {dtype} need the shape {(patterns.size,)}, not {shape}")
            array = patterns.reshape(shape).copy()
        case other:
            raise ValueError(f"unknown distribution {other!r}")
    array.reshape(-1)[: len(spec.edges)] = spec.edges
    return array


def _sample_rows(rng: np.random.Generator, extent: int, samples: int) -> slice | np.ndarray:
    """The rows of a leading axis of `extent` that a sampled check reads.

    They are `samples` rows: the first and the last, and the rest drawn with the seed. An axis of at most `samples`
    rows is checked whole."""
    if extent <= samples:
        return slice(None)
    interior = rng.choice(np.arange(1, extent - 1), size=samples - 2, replace=False)
    return np.sort(np.concatenate(([0, extent - 1], interior)))


def _reference(common: Common) -> Callable[..., np.ndarray]:
    """The `reference` of the common.py beside the toml, with the problem's params as keywords."""
    return partial(_loaded(common.folder), **common.params)


@cache
def _loaded(folder: Path) -> Callable[..., np.ndarray]:
    """The `reference` function of a folder's common.py, imported from its own path, so examples share no module."""
    path = folder / "common.py"
    spec = importlib.util.spec_from_file_location(f"kernelbench_reference_{folder.name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the reference {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reference


def _chunked_mean(common: Common, inputs: tuple[np.ndarray, ...], rows: int) -> np.ndarray:
    """The reference of a mean over the rows of the batch axis, run on CHUNK_ROWS rows at a time and joined by rows.

    Each chunk's result is the mean of its own rows, so the rows weight it; the inputs with no batch axis go whole."""
    reference, batch = _reference(common), (common.check.batch,) if common.check else ()
    leading = [spec.shape[:1] == batch for spec in common.inputs.values()]
    total = 0.0
    for start in range(0, rows, CHUNK_ROWS):
        part = [
            array[start : start + CHUNK_ROWS] if lead else array for lead, array in zip(leading, inputs, strict=True)
        ]
        total += np.asarray(reference(*part), np.float64) * min(CHUNK_ROWS, rows - start)
    return np.asarray(total / rows)
