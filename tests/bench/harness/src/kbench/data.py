"""The inputs, oracle and tolerance of one example at one size class: what a version file reads as `data`."""

import copy
import hashlib
import importlib.util
import math
from collections.abc import Callable, Iterator
from functools import cache, partial
from pathlib import Path
from types import ModuleType

import ml_dtypes
import numpy as np

from ._values import value
from .capacity import host_memory_budget, host_memory_room
from .common import MEMORY_SHARE, Check, Common, Input, Tolerance
from .structure import impose


@value
class Cost:
    """The operations and bytes of one run at its sizes."""

    bytes: float
    flop: float


NARROW = frozenset({"float8_e4m3fn", "float8_e5m2", "float4_e2m1fn"})
NARROW_UNITS = 1.0
CHECK_ELEMENTS = 1 << 24
CHUNK_ROWS = 1024
MAX_WHOLE_BYTES = 8 * 2**30
FINGERPRINT_ELEMENTS = 4096
SETS = 4
LARGE_SETS = 2
LARGE_BYTES = 2**28
STEPS = {
    "float32": (2.0**-23, 2.0**-149),
    "float16": (2.0**-10, 2.0**-24),
    "bfloat16": (2.0**-7, 2.0**-133),
    "float8_e4m3fn": (2.0**-3, 2.0**-9),
    "float8_e5m2": (2.0**-2, 2.0**-16),
    "float4_e2m1fn": (2.0**-1, 2.0**-1),
}


PACKING_FIELDS = ("index", "input_nnz", "input_elements", "storage_bytes", "metadata_bytes", "pack_ns", "product_route")


def input_digest(inputs: tuple[np.ndarray, ...]) -> str:
    """Bind a logical draw to every operand in argument order, before packing."""
    digest = hashlib.sha256()
    for x in inputs:
        digest.update(f"{x.dtype.name}:{x.dtype.str}:{x.shape}:".encode())
        digest.update(np.ascontiguousarray(x).view(np.uint8))
    return digest.hexdigest()


class Data:
    """One input set of an example at one size class: `inputs` drawn from its seed and its set `index` (a run draws
    `sets` of them apart), `expected` from its float64 reference over `rows`, and the tolerance and `work` of the run.
    Each size class checks the whole output while the float64 copy of the bytes the run moves, its inputs and its
    output, fits the host budget: the check holds several arrays of the output's size. Past that, an example with a
    `[check]` table checks sampled rows, drawn with the inputs, and one without (a total, a loss, a product no row
    sample has an oracle for) has no oracle, so `checked` stays False. Sampling below the budget once checked 8 elements
    of a million-element vector.

    `check` raises AssertionError outside the tolerance and keeps the largest error as `last_error`, in the output's
    units, and as `last_ulp`, in spacings of the dtype the version returned, which is the dtype it computed in. All
    versions are measured against the one reference on the same elements, so two versions inside the example's `ulp`
    bound differ from each other by at most twice it; `loose` says this version is outside the bound."""

    def __init__(self, common: Common, size_class: str, dtype: str | None = None, index: int = 0) -> None:
        self.size_class = size_class
        self.index = index
        self.problem = common.problem
        self.params = common.params
        self.sizes = common.at(size_class)
        rng = np.random.default_rng((common.seed, index))

        def draw(name: str, spec: Input) -> np.ndarray:
            array = _draw(rng, spec, self.sizes)
            if name == common.structured_input and common.structure != common.result_structure:
                impose(array, common.structure, common.seed, index, common.sparse_pattern)
            return array

        drawn = (draw(name, spec) for name, spec in common.inputs.items())
        self.encoded = ()
        if dtype in common.encoded:
            self.inputs, self.encoded, moved = _loaded(common.folder).prepare(dtype, tuple(drawn), **common.params)
        else:
            self.inputs = tuple(a.astype(np.dtype(dtype)) if dtype and a.dtype.kind == "f" else a for a in drawn)
            moved = common.work.moved(self.sizes, dtype)
        self.structure = common.structure
        self.storage_bytes: int | None = None
        self.metadata_bytes: int | None = None
        self.pack_ns: int | None = None
        self.product_route: str | None = None
        self.check_schedule: dict | None = None
        self.input_nnz = self.input_elements = 0
        self.input_hash = input_digest(self.inputs) if common.structured_input else None
        if common.structured_input:
            operand = self.inputs[tuple(common.inputs).index(common.structured_input)]
            self.input_nnz = int(np.count_nonzero(operand))
            self.input_elements = int(operand.size)
        self.checked = False
        self.empty_shape: tuple[int, ...] | None = None
        self.expected: np.ndarray | None = None
        self.rows: slice | np.ndarray = slice(None)
        self.extent: int | None = None
        if _whole(common, self.sizes):
            self.expected = _reference(common)(*self.inputs)
        elif common.check is not None and common.check.mean:
            self.expected = _chunked_mean(common, self.inputs, self.sizes[common.check.batch])
        elif (check := common.check) is not None:
            batch = check.batch
            self.extent = self.sizes[batch]
            self.rows = _sample_rows(rng, self.extent, _samples(check, common.work.nbytes(self.sizes) / self.extent))
            reference = _reference(common)
            if check.full_inputs:
                self.expected = reference(*self.inputs, rows=self.rows)
            else:
                sampled = (
                    array[self.rows] if spec.shape[:1] == (batch,) else array
                    for spec, array in zip(common.inputs.values(), self.inputs, strict=True)
                )
                self.expected = reference(*sampled)
        integer_result = self.expected is not None and self.expected.dtype.kind in "iub"
        self.tolerance: Tolerance = (
            common.tolerance.of(None, self.sizes)
            if dtype is None or dtype in common.encoded or integer_result
            else _rounded(common.tolerance.of(dtype, self.sizes), dtype)
        )
        self.equal_nan = common.check is not None and common.check.equal_nan
        self.work = Cost(flop=common.work.ops(self.sizes), bytes=moved)
        self.last_error: float | None = None
        self.last_ulp: float | None = None
        self._drawn = _fingerprint(self.inputs)

    def checked_input_hash(self) -> str:
        """Reject a version that changed the source arrays of a structured operand."""
        if self.input_hash is None or input_digest(self.inputs) != self.input_hash:
            raise ValueError("Logical input changed after generation")
        return self.input_hash

    def packing(self) -> dict[str, int | str | None]:
        """The physical operand and setup cost for this rotation slot."""
        return {name: vars(self)[name] for name in PACKING_FIELDS}

    def reused(self) -> Data | None:
        """This data for the next row of the same cell, or None when the last version wrote into its inputs.

        The next row is another language or another device at the same problem, size class and type: it shares the
        inputs, encoded operands and reference, and the check's findings start clear. A version that wrote into the
        inputs it was handed (an in-place op on an array it shares) has them drawn again.

        A session drew and checked them once a row, so a family of 20 languages and two devices computed each float64
        reference 40 times; for the GH200's depthwise convolution that was 20 of a row's 25 seconds."""
        if _fingerprint(self.inputs) != self._drawn:
            return None
        other = copy.copy(self)
        other.product_route = other.check_schedule = None
        other.storage_bytes = other.metadata_bytes = other.pack_ns = None
        other.checked, other.empty_shape, other.last_error, other.last_ulp = False, None, None, None
        return other

    def _check_narrow(self, actual: np.ndarray, expected: np.ndarray) -> None:
        """Check a narrow output against the reference rounded into its type, within one unit of the type.

        A tolerance of a whole step in fp8 or fp4 passed an output of zeros wherever the true values sit below half
        a step (a long row's softmax). A rounded reference with no finite nonzero value can reject wrong outputs,
        but matching it gives timing evidence only."""
        rounded = self._reference_in(actual, expected)
        sampled = actual.astype(np.float64)
        finite = np.isfinite(rounded)
        both_nan = np.isnan(sampled) & np.isnan(rounded) & (self.equal_nan | np.isinf(expected))
        if not np.array_equal(np.isfinite(sampled), finite) or not ((sampled == rounded) | both_nan)[~finite].all():
            raise AssertionError(f"{actual.dtype.name} output differs from the reference at a nonfinite value")
        if not finite.any():
            return
        observed, wanted = sampled[finite], rounded[finite]
        error = np.abs(observed - wanted)
        magnitude = np.maximum(np.abs(observed), np.abs(wanted))
        self.last_error = float(error.max())
        self.last_ulp = float(_units(error, magnitude, actual.dtype).max())
        if self.last_ulp > NARROW_UNITS:
            raise AssertionError(
                f"{actual.dtype.name} output is {self.last_ulp:g} units of its type from the reference rounded into "
                f"it, past {NARROW_UNITS}"
            )
        self.checked = bool(np.any(wanted != 0))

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
    def empty_work(self) -> bool:
        """The complete oracle expects an empty output and the workload declares zero traffic and operations."""
        return (
            self.expected is not None
            and not self.expected.size
            and self.extent is None
            and self.work.bytes == self.work.flop == 0
        )

    @property
    def loose(self) -> bool:
        """Whether the checked output is outside the example's agreement bound.

        Such an output is right within the tolerance, and further from the reference than the example's versions may
        differ."""
        bound = self.tolerance.ulp
        return self.checked and bound is not None and self.last_ulp is not None and self.last_ulp > bound

    def check(self, actual: np.ndarray) -> None:
        """Raise AssertionError unless the checked rows of `actual` match `expected` within the tolerance, and
        ValueError for an output of another shape, either naming the input set.

        The largest error is kept. NaN matches NaN only when the `[check]` table sets `equal_nan`. An exact tolerance
        (rtol and atol zero) also requires the sign of every zero, which `allclose` ignores. A half whose exact value
        lies within the tolerance of the type's overflow may be infinite or finite. With no oracle at this size class it
        marks nothing.

        actual: the version's output, with the reference's shape and the cell's dtype."""
        try:
            self._compare(actual)
        except (AssertionError, ValueError) as failed:
            raise type(failed)(f"input set {self.index}: {failed}") from failed

    def _compare(self, actual: np.ndarray) -> None:
        if (expected := self.expected) is None:
            return
        sampled = self._sampled(actual, expected)
        self.empty_shape = sampled.shape if self.empty_work else None
        if not sampled.size:
            self.checked = False
            return
        if actual.dtype.name in NARROW:
            self._check_narrow(sampled, expected)
            return
        if actual.dtype.name in ("float16", "bfloat16") and expected.dtype.kind == "f":
            limits = ml_dtypes.finfo(actual.dtype)
            overflow = float(limits.max) + 2.0 ** (limits.maxexp - limits.nmant - 2)
            slack = self.tolerance.rtol * overflow + self.tolerance.atol
            if max(np.fmax.reduce(expected, axis=None), -np.fmin.reduce(expected, axis=None)) >= overflow - slack:
                edge = np.where(np.isinf(sampled), overflow - slack, overflow + slack)
                out_of_range = np.abs(expected.astype(np.float64, copy=False)) >= edge
                expected = np.where(out_of_range, np.copysign(np.inf, expected), expected)
        self.checked = True
        wide = any(t.kind in "iu" and t.itemsize >= 8 for t in (sampled.dtype, expected.dtype))
        if wide and self.tolerance.atol == self.tolerance.rtol == 0:
            _require_exact_words(sampled, expected)
            if sampled.dtype.kind == "f":
                self._require_signs(sampled, expected, actual.dtype)
            self.last_error = self.last_ulp = 0.0
            return
        with np.errstate(invalid="ignore"):
            self.last_error = max(
                float(np.fmax.reduce(np.abs(s.astype(np.float64) - e), axis=None, initial=0.0))
                for s, e in _chunks(sampled, expected)
            )
        self.last_ulp = _ulps(sampled, expected, actual.dtype)
        missed = [
            (float(found), float(right))
            for s, e in _chunks(sampled, expected)
            for wide in (s.astype(np.float64),)
            for far in (~np.isclose(wide, e, self.tolerance.rtol, self.tolerance.atol, equal_nan=self.equal_nan),)
            for found, right in zip(wide[far], e[far], strict=True)
        ]
        if missed:
            found, right = max(missed, key=lambda pair: np.nan_to_num(abs(pair[0] - pair[1]), nan=np.inf))
            raise AssertionError(
                f"max abs error {self.last_error:.3g}: {len(missed)} of {sampled.size} values are outside rtol "
                f"{self.tolerance.rtol:g}, atol {self.tolerance.atol:g}, the farthest {found:.6g} where {right:.6g} "
                "is right"
            )
        for s, e in _chunks(sampled, expected):
            self._require_signs(s.astype(np.float64), e, actual.dtype)

    def _sampled(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """Select the checked rows once and verify all output axes before comparing values."""
        if self.extent is not None and (actual.ndim == 0 or actual.shape[0] != self.extent):
            raise ValueError(f"output shape {actual.shape} needs a leading batch axis of {self.extent} rows")
        sampled = actual if self.extent is None else actual[self.rows]
        if sampled.shape != expected.shape:
            raise ValueError(f"checked output shape {sampled.shape} differs from the reference shape {expected.shape}")
        return sampled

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


def _require_exact_words(actual: np.ndarray, expected: np.ndarray) -> None:
    """Compare every integer bit, including where a mixed-type NumPy comparison would promote to float64."""
    chunks = np.nditer((actual, expected), flags=["buffered", "external_loop", "refs_ok"], buffersize=8192)
    if actual.dtype.kind == expected.dtype.kind:
        equal = all(np.array_equal(a, b) for a, b in chunks)
    else:
        equal = all(np.array_equal(a.astype(object), b.astype(object)) for a, b in chunks)
    if not equal:
        raise AssertionError("the output differs from its exact integer reference")


def _units(error: np.ndarray, magnitude: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """`error` in units of the last place of `dtype` at each `magnitude`, the smallest normal's below it."""
    limits = ml_dtypes.finfo(dtype)
    exponent = np.maximum(np.frexp(magnitude)[1] - 1, limits.minexp)
    return error / np.ldexp(1.0, exponent - limits.nmant)


def _ulps(sampled: np.ndarray, expected: np.ndarray, dtype: np.dtype) -> float:
    """The largest error of `sampled` in spacings of `dtype` at the reference's magnitude.

    Only the finite elements count. A value smaller than the root mean square of the reference counts at that
    magnitude: a difference of two close numbers (a centered value, a logit near its row's maximum) is as exact as its
    operands, not as its own size. The spacing is read from the binary exponent, so the largest finite value has one
    too. The spacing of an integer or boolean output is 1, and an ml_dtypes float (bfloat16, the fp8 and fp4 types)
    has its own spacing."""
    if not (count := sum(e.size for _, e in _finite(sampled, expected))):
        return 0.0
    if dtype.kind not in "fV":
        return float(max(np.abs(s - e).max(initial=0.0) for s, e in _finite(sampled, expected)))
    peak = max(np.abs(e).max(initial=0.0) for _, e in _finite(sampled, expected))
    squares = sum(np.square(np.abs(e) / peak).sum() for _, e in _finite(sampled, expected)) if peak else 0.0
    typical = peak * math.sqrt(squares / count)
    return float(
        max(
            _units(np.abs(s - e), np.maximum(np.abs(e), typical), dtype).max(initial=0.0)
            for s, e in _finite(sampled, expected)
        )
    )


def _finite(sampled: np.ndarray, expected: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Each chunk's elements where the output and the reference are both finite, the output in float64."""
    for s, e in _chunks(sampled, expected):
        kept = np.isfinite(e) & np.isfinite(s)
        yield s[kept].astype(np.float64), e[kept]


def _chunks(sampled: np.ndarray, expected: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """`sampled` and `expected` flattened and cut into runs of `CHECK_ELEMENTS`.

    A comparison's float64 copies of a large output then stay small: a 4-D product at `kb` held 46 GB of them whole
    (silo's OOM kill, 2026-12-01)."""
    flat, wanted = sampled.reshape(-1), expected.reshape(-1)
    return [
        (flat[start : start + CHECK_ELEMENTS], wanted[start : start + CHECK_ELEMENTS])
        for start in range(0, flat.size, CHECK_ELEMENTS)
    ]


def _rounded(tolerance: Tolerance, dtype: str) -> Tolerance:
    """The tolerance an output rounded to the number type `dtype` meets.

    It is `tolerance`, no tighter than one spacing of the type."""
    spacing, step = STEPS[dtype]
    return Tolerance(atol=max(tolerance.atol, step), rtol=max(tolerance.rtol, spacing), ulp=tolerance.ulp)


def _draw(rng: np.random.Generator, spec: Input, sizes: dict[str, int]) -> np.ndarray:
    """One input drawn at the shape of the size class, with its edge values first.

    It follows its distribution and range. The `bits` distribution draws every bit pattern of an integer dtype alike,
    as hash keys and bytes are. The `codes` distribution is not drawn: it holds the bit patterns of its dtype in order,
    every pattern of a dtype of 16 bits or fewer, or the inclusive `code_range` of the input, so its shape must have as
    many elements as there are patterns."""
    shape = tuple(sizes[name] for name in spec.shape)
    dtype = np.dtype(spec.dtype)
    match spec.distribution:
        case "ones":
            array = np.ones(shape, dtype=dtype)
        case "zeros":
            array = np.zeros(shape, dtype=dtype)
        case "uniform" | "symmetric" | "upper_triangular" | "lower_triangular":
            array = rng.random(shape, dtype=dtype)
            array *= spec.high - spec.low
            array += spec.low
        case "normal":
            array = rng.standard_normal(shape, dtype=dtype)
            np.clip(array, spec.low, spec.high, out=array)
        case "bits":
            integer = dtype.type
            if not issubclass(integer, np.integer) or dtype.kind not in "iu":
                raise ValueError(f"bits requires an integer dtype, got {dtype}")
            limits = np.iinfo(integer)
            array = rng.integers(limits.min, limits.max, shape, dtype=dtype, endpoint=True)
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
    array.reshape(-1)[: len(spec.edges)] = spec.edges[: array.size]
    if spec.distribution == "symmetric":
        if array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError(f"symmetric matrices require equal sides, got {array.shape}")
        return (array + array.T) * 0.5
    if spec.distribution == "upper_triangular":
        return np.triu(array)
    if spec.distribution == "lower_triangular":
        return np.tril(array)
    return array


def input_sets(common: Common, sizes: dict[str, int], memory_bytes: int) -> int:
    """The input sets a run draws and takes its timed calls over in turn: `SETS`, `LARGE_SETS` for a size class that
    moves more than `LARGE_BYTES`, fewer where that many sets would pass the share of memory a timed size may move
    (`MEMORY_SHARE` of the device's, or of the host memory free when the cell starts where less), or their float64
    references, whole or sampled, the host's budget of one set's, and at least one. So every set keeps the check one
    set would have, in the memory it had."""
    moved = common.required_bytes(sizes)
    host = host_memory_room()
    budget = MEMORY_SHARE * min(memory_bytes or host, host)
    held = _held(common, sizes)
    limits = (
        SETS if moved <= LARGE_BYTES else LARGE_SETS,
        int(budget // moved) if moved else SETS,
        int(_whole_budget() // held) if held else SETS,
    )
    return max(1, min(limits))


def _held(common: Common, sizes: dict[str, int]) -> float:
    """The bytes a set's float64 reference holds: its whole output's and inputs', a sampled check's rows', or none for
    a mean or no oracle."""
    whole = 2 * common.work.nbytes(sizes)
    if _whole(common, sizes):
        return whole
    if (check := common.check) is None or check.mean:
        return 0
    extent = sizes[check.batch]
    return whole / extent * min(extent, _samples(check, whole / 2 / extent))


def _samples(check: Check, row_bytes: float) -> int:
    """The rows a sampled check reads: the `[check]` table's samples, fewer where the float64 copy of that many rows of
    `row_bytes` passes the budget of a whole check, and at least the first and the last. Eight rows of a batch of ten
    held 16.8 GB of the M4 Pro's 24 at L1_055 in bfloat16, and macOS killed the session (2026-12-06)."""
    return max(2, min(check.samples, int(_whole_budget() // (2 * row_bytes))))


def _whole(common: Common, sizes: dict[str, int]) -> bool:
    """Whether a set at `sizes` checks its whole output: its operations within the `[check]` table's `max_whole_ops`
    and the float64 copy of the bytes it moves within the host's budget of a whole reference."""
    full_ops = common.check.max_whole_ops if common.check else None
    return (full_ops is None or common.work.ops(sizes) <= full_ops) and 2 * common.work.nbytes(sizes) <= _whole_budget()


def _whole_budget() -> int:
    """The bytes the float64 references of a run may hold: an eighth of the host's budget, up to `MAX_WHOLE_BYTES`."""
    return min(MAX_WHOLE_BYTES, host_memory_budget() // 8)


def _sample_rows(rng: np.random.Generator, extent: int, samples: int) -> slice | np.ndarray:
    """The rows of a leading axis of `extent` that a sampled check reads.

    They are `samples` rows: the first and the last, and the rest drawn with the seed. An axis of at most `samples`
    rows is checked whole."""
    if extent <= samples:
        return slice(None)
    interior = 1 + rng.choice(extent - 2, size=samples - 2, replace=False)
    return np.sort(np.concatenate(([0, extent - 1], interior)))


def _fingerprint(inputs: tuple[np.ndarray, ...]) -> tuple[bytes, ...]:
    """The bytes of `FINGERPRINT_ELEMENTS` evenly spaced elements of each input.

    Any write across an array (an in-place op) changes them, NaN payloads and signed zeros included."""
    return tuple(
        np.ascontiguousarray(np.ravel(x)[:: max(1, np.size(x) // FINGERPRINT_ELEMENTS)]).tobytes() for x in inputs
    )


def _reference(common: Common) -> Callable[..., np.ndarray]:
    """The `reference` of the common.py beside the toml, with the problem's params as keywords."""
    return partial(_loaded(common.folder).reference, **common.params)


@cache
def _loaded(folder: Path) -> ModuleType:
    """The module of a folder's common.py, which holds its `reference` function.

    It is imported from its own path, so examples share no module."""
    path = folder / "common.py"
    spec = importlib.util.spec_from_file_location(f"kernelbench_reference_{folder.name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the reference {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chunked_mean(common: Common, inputs: tuple[np.ndarray, ...], rows: int) -> np.ndarray:
    """The reference of a mean over the rows of the batch axis, run on CHUNK_ROWS rows at a time.

    The chunks are joined by rows: each chunk's result is the mean of its own rows, so the rows weight it. The inputs
    with no batch axis go whole."""
    reference, batch = _reference(common), (common.check.batch,) if common.check else ()
    leading = [spec.shape[:1] == batch for spec in common.inputs.values()]
    total = 0.0
    for start in range(0, rows, CHUNK_ROWS):
        part = [
            array[start : start + CHUNK_ROWS] if lead else array for lead, array in zip(leading, inputs, strict=True)
        ]
        total += np.asarray(reference(*part), np.float64) * min(CHUNK_ROWS, rows - start)
    return np.asarray(total / rows)
