"""Measure the accuracy of the most used and the native functions of this machine's devices, per float type.

The priority functions come first, in their order, because other functions are built on them; then the rest of the
native functions, which the compiler lowers to a device instruction or a device library function. Each function of one
operand (and `copysign`) is measured over every bit pattern of f16 and bf16, over the blocks of 2**24 f32 patterns that
`--chunks` spreads across the 256 blocks of the type, and over 4 million seeded uniform f64 patterns. The reference is
the function in float64 from NumPy or SciPy, and an error is the distance from it in units of the last place of the type
at the reference. Each record names the route of the function on its device: native, composed, built or widened.

Run from the root of krn.py:
    python -m tests.integration.math.natives list
    python -m tests.integration.math.natives --out tmp/bench/natives.jsonl --chunks 16 --names exp --names log
"""

import json
import logging
import tempfile
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import ml_dtypes
import numpy as np
import scipy.special
from cyclopts import App

import krn
from krn.debug import capture
from krn.errors import CaptureError, TargetError

from .cells import FLOATS, NUMPY, Cell, Role, Table
from .constants import RESULT
from .measure import FAILURES
from .oracles import NUMPY_NAMES

log = logging.getLogger("krn.math.natives")
app = App(help="Measure the most used and the native functions of this machine's devices, exhaustively per type.")
TYPES = ("f16", "bf16", "f32", "f64")
PRIORITY = (
    "exp", "log", "exp2", "log2", "log1p", "expm1", "sqrt", "sin", "cos", "sinpi", "cospi", "erf", "erfc", "sinh",
    "cosh", "tanh", "floor", "trunc", "abs", "copysign",
)  # fmt: skip
UNSIGNED: dict[str, type[np.unsignedinteger]] = {
    "f16": np.uint16, "bf16": np.uint16, "f32": np.uint32, "f64": np.uint64,
}  # fmt: skip
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)  # the errors in units of the last place that the counts are of
BLOCKS = 256  # the blocks of 2**24 patterns that the 2**32 patterns of f32 hold
BLOCK = 1 << 24
DRAWS = 4_000_000  # the uniform bit patterns of f64
SEED = 2026


def _sinpi(x: np.ndarray) -> np.ndarray:
    """sin(pi x) in float64 from an exact reduction: fmod is exact, so the sine is taken of an argument in [0, pi/2]."""
    magnitude = np.fmod(np.abs(x), 2.0)
    fraction = np.fmod(magnitude, 1.0)
    near = np.minimum(fraction, 1.0 - fraction)  # 1 - fraction is exact for fraction >= 1/2
    value = np.sin(np.pi * near)
    return np.copysign(1.0, x) * np.where(magnitude >= 1.0, -value, value)


def _cospi(x: np.ndarray) -> np.ndarray:
    """cos(pi x) in float64 from an exact reduction, with cos(pi v) = sin(pi (1/2 - v)) so that a zero is exact."""
    magnitude = np.fmod(np.abs(x), 2.0)
    folded = np.minimum(magnitude, 2.0 - magnitude)  # 2 - magnitude is exact for magnitude >= 1
    return np.sin(np.pi * (0.5 - folded))


# the float64 references of the functions that NumPy and SciPy do not name
COMPOSED: dict[str, Callable[..., np.ndarray]] = {
    "sinpi": _sinpi,
    "cospi": _cospi,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "rcbrt": lambda x: 1.0 / np.cbrt(x),
}


@dataclass(frozen=True)
class Lowering:
    """How the compiler lowers the call of a function on a device: its route, or the device's refusal of it."""

    route: str  # native, composed, built or widened; refused where the device refuses the cell
    reason: str = ""


@dataclass(frozen=True)
class Record:
    """One function on one device in one type: its errors over every operand, or why it has none."""

    function: str
    type: str
    target: str
    status: str  # measured, unmeasured (no reference), refused or failed
    route: str = ""  # native, composed, built, widened or refused: the route of the call on the device
    reason: str = ""
    reference: str = ""  # the library the reference is from
    reference_finer: bool = False  # the reference is finer than the type, which every type but f64 has
    operands: int = 0
    with_error: int = 0  # the results of the reference's kind, which each have an error
    largest_units: float | None = None
    largest_operand: str = ""  # the bit patterns of the operands of the largest error
    largest_units_normal_input: float | None = None  # the largest error over the operands that are not subnormal
    over_0_5: int | None = None
    over_1: int | None = None
    over_2: int | None = None
    over_4: int | None = None
    wrong_kinds: int = 0  # results that are a NaN or an infinity on one side only, or an infinity of the other sign
    first_wrong: str = ""
    seconds: float = 0.0


@dataclass
class Accuracy:
    """The errors of one function in one float type on one device, counted block by block."""

    label: str
    operands: int = 0
    with_error: int = 0
    wrong: int = 0
    wrong_at: str = ""
    over: tuple[int, ...] = (0, 0, 0, 0)
    largest: tuple[float, str] | None = None  # the largest error and the bit patterns of its operands
    largest_normal: tuple[float, str] | None = None  # the same over the operands that are not subnormal

    def add(self, operands: tuple[np.ndarray, ...], got: np.ndarray, want: np.ndarray) -> None:
        """Count one block: `got` are the device's results of `operands`, and `want` is the float64 reference of them.

        A result of another kind than the reference is wrong: a NaN or an infinity on one side only, or an infinity of
        the other sign. The reference is rounded to the type first, so a value past its largest finite one is an
        infinity. Every other result has an error in units of the last place of the reference.
        """
        info = ml_dtypes.finfo(FLOATS[self.label])
        with np.errstate(all="ignore"):
            inputs = [operand.astype(np.float64) for operand in operands]
            subnormal = np.zeros(want.shape, np.bool_)
            for value in inputs:
                subnormal |= (value != 0) & (np.abs(value) < float(info.tiny))
            result = got.astype(np.float64)
            rounded = want.astype(FLOATS[self.label]).astype(np.float64)
            wrong = (np.isnan(result) != np.isnan(want)) | (np.isinf(result) != np.isinf(rounded))
            wrong |= np.isinf(result) & np.isinf(rounded) & (np.signbit(result) != np.signbit(rounded))
            counted = np.isfinite(result) & np.isfinite(want) & ~wrong
            units = np.where(counted, np.abs(result - want) / gap(want, self.label), np.nan)
            normal = np.where(subnormal, np.nan, units)
        patterns = [operand.view(UNSIGNED[self.label]) for operand in operands]
        self.operands += want.size
        self.with_error += int(counted.sum())
        self.over = tuple(
            count + int((units > limit).sum()) for count, limit in zip(self.over, THRESHOLDS, strict=True)
        )
        self.largest = self._peak(units, patterns, self.largest)
        self.largest_normal = self._peak(normal, patterns, self.largest_normal)
        if wrong.any():
            self.wrong += int(wrong.sum())
            if not self.wrong_at:
                first = int(np.argmax(wrong))
                given = self._pattern(patterns, first)
                self.wrong_at = f"{given} gave {float(result[first])!r}, reference {float(want[first])!r}"

    def record(self, name: str, target: str, library: str, route: str, seconds: float) -> Record:
        """The record of the function. A float64 reference is no finer than the type, so only its count past 2 units
        is kept."""
        base = Record(
            function=name, type=self.label, target=target, status="measured", route=route, reference=library,
            operands=self.operands, wrong_kinds=self.wrong, first_wrong=self.wrong_at, seconds=round(seconds, 3),
        )  # fmt: skip
        if self.label == "f64":
            return replace(base, over_2=self.over[2])
        largest, normal = self.largest, self.largest_normal
        return replace(
            base, reference_finer=True, with_error=self.with_error,
            largest_units=largest[0] if largest else None, largest_operand=largest[1] if largest else "",
            largest_units_normal_input=normal[0] if normal else None,
            over_0_5=self.over[0], over_1=self.over[1], over_2=self.over[2], over_4=self.over[3],
        )  # fmt: skip

    def _peak(
        self, units: np.ndarray, patterns: list[np.ndarray], held: tuple[float, str] | None
    ) -> tuple[float, str] | None:
        """The larger of `held` and the largest error of one block, with the bit patterns of its operands."""
        if not np.isfinite(units).any():
            return held
        index = int(np.nanargmax(units))
        found = (float(units[index]), self._pattern(patterns, index))
        return found if held is None or found[0] > held[0] else held

    def _pattern(self, patterns: list[np.ndarray], index: int) -> str:
        """The bit patterns of the operands at one element, separated by commas."""
        width = 2 * np.dtype(UNSIGNED[self.label]).itemsize
        return ", ".join(f"0x{int(pattern[index]):0{width}x}" for pattern in patterns)


def gap(value: np.ndarray, label: str) -> np.ndarray:
    """The gap between the floats of the type at each float64 value, which below the least normal is the gap of the
    least normal's binade, zero included."""
    info = ml_dtypes.finfo(FLOATS[label])
    magnitude = np.abs(value)
    exponent = np.where(magnitude < float(info.tiny), info.minexp, np.frexp(magnitude)[1] - 1)
    return np.ldexp(1.0, exponent - info.nmant)


def blocks(label: str, chunks: int) -> Iterator[np.ndarray]:
    """The operands of a type, one array a block: every pattern of a 16-bit type, the f32 blocks `chunks` picks, or the
    seeded uniform f64 patterns."""
    if label in ("f16", "bf16"):
        yield np.arange(1 << 16, dtype=np.uint16).view(FLOATS[label])
    elif label == "f32":
        for block in spread(chunks):
            yield (np.arange(BLOCK, dtype=np.uint32) + np.uint32(block * BLOCK)).view(np.float32)
    else:
        draws = np.random.default_rng(SEED).integers(0, 1 << 64, DRAWS, dtype=np.uint64, endpoint=False)
        yield draws.view(np.float64)


def spread(chunks: int) -> list[int]:
    """The blocks of f32 that a run of `chunks` measures: evenly spread from the first block to the last."""
    if not 1 <= chunks <= BLOCKS:
        raise ValueError(f"--chunks takes 1 to {BLOCKS}, not {chunks}")
    return sorted(set(np.linspace(0, BLOCKS - 1, chunks).round().astype(int).tolist()))


def reference(name: str) -> tuple[str, Callable[..., np.ndarray]] | None:
    """The float64 function of a name, with the library it comes from, or None where no library has it."""
    if name in COMPOSED:
        return "numpy (composed)", COMPOSED[name]
    spelled = NUMPY_NAMES.get(name, name)
    for library in (np, scipy.special):
        function = getattr(library, spelled, None)
        if callable(function):
            return library.__name__, function
    return None


def candidates(table: Table, directory: Path) -> list[Cell]:
    """A cell of each function of one operand, and of the priority functions of two, in each float type."""
    return [
        Cell(signature, label, directory)
        for signature in table.signatures
        if not signature.skipped and not signature.mode and signature.results == 1
        and (len(signature.slots) == 1 or signature.name in PRIORITY)
        and all(slot.role is Role.TYPED for slot in signature.slots)
        for label in TYPES
    ]  # fmt: skip


def selected(cells: list[Cell], names: list[str] | None) -> list[str]:
    """The function names of a run: the priority functions in their order, then the others, or only `names`."""
    everything = list(dict.fromkeys(cell.signature.name for cell in cells))
    unknown = sorted(set(names or ()) - set(everything))
    if unknown:
        raise ValueError(f"no function of one operand is named {', '.join(unknown)}")
    ordered = [name for name in PRIORITY if name in everything]
    ordered += [name for name in everything if name not in ordered]
    return [name for name in ordered if not names or name in names]


def lowering_of(cell: Cell, device: krn.host.Device) -> Lowering:
    """How the compiler lowers the call of `cell` on `device`, read from the routes of its capture.

    The route is widened where a half precision call is computed in f32, native where the call is a printed name, and
    composed where a body of krn code is expanded; a route is named by the first kind found in that order."""
    probe = vars(cell._module(None))["cell"]
    arguments = cell.arguments(tuple(np.zeros(1, NUMPY[cell.label]) for _ in cell.signature.slots))
    try:
        captured = capture(probe, *arguments, target=device)
    except TargetError as error:
        return Lowering("refused", error.reason)
    except CaptureError as error:
        return Lowering("refused", error.message.split("error: ")[-1])
    found = {var.name: str(var.type) for var in captured.locals}.get(f"{RESULT}0")
    if found != cell.label:
        return Lowering("refused", f"the result is {found}, not {cell.label}")
    kinds = [route.kind for route in captured.routes]
    if "widened" in kinds:
        return Lowering("widened")
    if "composed" in kinds:
        return Lowering("composed")
    return Lowering(kinds[0] if kinds else "none")


def measure_cell(cell: Cell, device: krn.host.Device, lowering: Lowering, chunks: int) -> Record:
    """The record of a cell on a device: its errors over every operand of its type, which a route is named in."""
    name, label, target = cell.signature.name, cell.label, device.target.arch
    found = reference(name)
    if found is None:
        reason = "NumPy and SciPy have no function of this name"
        return Record(name, label, target, "unmeasured", lowering.route, reason)
    library, function = found
    accuracy = Accuracy(label)
    started = time.perf_counter()
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for block in blocks(label, chunks):
                args = (block,) if len(cell.signature.slots) == 1 else (block, np.ascontiguousarray(block[::-1]))
                got = cell.run(device, args)[0]
                accuracy.add(args, got, function(*(arg.astype(np.float64) for arg in args)))
    except FAILURES as error:
        return Record(name, label, target, "failed", lowering.route, f"{type(error).__name__}: {error}"[:400])
    return accuracy.record(name, target, library, lowering.route, time.perf_counter() - started)


def refused(cell: Cell, device: krn.host.Device, lowering: Lowering) -> Record:
    """The record of a cell that the device refuses, with the compiler's reason."""
    return Record(cell.signature.name, cell.label, device.target.arch, "refused", "refused", lowering.reason[:400])


@app.command(name="list")
def list_routes(names: list[str] | None = None, types: tuple[str, ...] = TYPES) -> None:
    """Log the route of each function on each device and type: native, composed, built, widened or refused.

    names: the functions to look at; every function that takes one operand when empty.
    types: the number types to look at.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cells = candidates(Table(), Path(tempfile.mkdtemp(prefix="natives-")))
    wanted = set(selected(cells, names))
    for device in krn.devices():
        for label in types:
            routes: dict[str, str] = {
                cell.signature.name: lowering_of(cell, device).route
                for cell in cells
                if cell.label == label and cell.signature.name in wanted
            }
            native = [name for name, route in routes.items() if route == "native"]
            log.info("%s %s: %d native: %s", device.target.arch, label, len(native), ", ".join(native))
            priority = [f"{name}={routes[name]}" for name in PRIORITY if name in routes]
            log.info("%s %s: priority routes: %s", device.target.arch, label, ", ".join(priority))


@app.default
def measure(out: Path, names: list[str] | None = None, types: tuple[str, ...] = TYPES, chunks: int = BLOCKS) -> None:
    """Write a record for each function, type and device to `out`, one JSON object a line; records already there are
    kept.

    The priority functions run first, in their order, then the other native functions. A function that is not native on
    a device is measured only when named. The functions of one operand are measured, and `copysign`.

    out: the file to append to.
    names: the functions to measure, each one given by `--names`; the default run when empty.
    types: the number types to measure, of f16, bf16, f32 and f64.
    chunks: the blocks of 2**24 f32 patterns, spread evenly over the 256 blocks of the type.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(row["function"], row["type"], row["target"]) for row in map(json.loads, out.read_text().splitlines())}
    kernels = out.parent / f"{out.stem}-kernels"
    kernels.mkdir(exist_ok=True)
    cells = candidates(Table(), kernels)
    by_key = {(cell.signature.name, cell.label): cell for cell in cells}
    devices = list(krn.devices())
    with out.open("a") as lines:
        for name in selected(cells, names):
            for label in types:
                for device in devices:
                    arch = device.target.arch
                    if (name, label, arch) in done:
                        continue
                    cell = by_key[(name, label)]
                    lowering = lowering_of(cell, device)
                    if not names and name not in PRIORITY and lowering.route != "native":
                        continue
                    if lowering.route == "refused":
                        record = refused(cell, device, lowering)
                    else:
                        record = measure_cell(cell, device, lowering, chunks)
                    lines.write(json.dumps(asdict(record)) + "\n")
                    lines.flush()
                    log.info(
                        "%s %s %s %s: %s, largest %s units, %d wrong kinds, %.1f s", record.function, record.type,
                        record.target, record.route, record.status, record.largest_units, record.wrong_kinds,
                        record.seconds,
                    )  # fmt: skip


if __name__ == "__main__":
    app()
