"""Measure every cell of the math table on the devices of this machine, and write one record a cell and device.

A record says what the compiler answered (a result, or a refusal with its reason), which library the reference came
from, and the error of the device's result in units of the last place of the result's type: the largest, the 99th
percentile and the median over a seeded sample with the edges of the type. It also holds the seconds of the first
launch (compilation included) and, where it is timed, the speed of a launch over a million elements held on the
device (`readers`): what the function takes beyond a launch that copies the same elements, the 2 medians that
difference is of, each known to half a per cent, and what the profiler saw of the kernel.

A record also holds a key, which the ledger keeps: the key of the cell's program on the device (`Cell.key`)
joined with its references and its operands. A cell whose key is the ledger's computes what was measured,
against what it was measured with, so `changed` lists the cells a change to krn, to a reference or to the
sample reached, and `--changed` measures only those again.

Run from the root of krn.py:
    python -m tests.integration.math.measure --out tmp/bench/math-<host>.jsonl
    python -m tests.integration.math.measure --out tmp/bench/math-<host>.jsonl --changed
    python -m tests.integration.math.measure ledger tmp/bench/math-<host>.jsonl tmp/bench/math-<card>.jsonl
"""

import hashlib
import json
import logging
import math
import re
import signal
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from functools import cache
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType

import ml_dtypes
import mpmath
import numpy as np
from cyclopts import App
from kbench.protocol import Protocol

import krn
from krn.errors import CaptureError
from tests.helpers import byte_types
from tests.helpers.exact_grid import step

from .cells import (
    CALLED_FROM,
    Cell,
    Refused,
    Role,
    Table,
    hosted,
    paired,
)
from .constants import BASIC, BYTES, ELEMENTS, FLOATS, INTEGERS, NARROW, NUMPY, PARTS, RATIONALS, STEADY, VERSION
from .domains import DOMAINS, RANGES, STEPPED, WIDE
from .ledger import CREDIBLE, Ledger, route_of
from .oracles import DEFINED, Reference, reference
from .readers import Speed, measured

log = logging.getLogger("krn.math.table")
app = App(help="Measure the cells of the math table on this machine's devices.")
EDGES = (0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, np.inf, -np.inf, np.nan)
NARROW_DTYPES = frozenset(np.dtype(held) for held in NARROW.values())
# how many times the least normal value a complex result's larger part is before its units count: a half
# has 10 bits after its first, so 2**13 there, as 1e8 is for the wider parts
SMALL: dict[type[np.floating], float] = {np.float16: 2.0**13}
STEPS = re.compile(r"sequence of (\d+) IR operations")
# what a cell or its reference may raise for operands it does not take; a kernel that raises for an element
# (a checked overflow, an integer division by zero) raises a group
FAILURES = (CaptureError, ArithmeticError, LookupError, TypeError, ValueError, RuntimeError, ExceptionGroup)


@dataclass(frozen=True)
class Sample:
    """The operands of a cell: a seeded sample of each operand's type behind the edges of that type."""

    count: int = 256
    seed: int = 2026

    def of(self, label: str, position: int) -> np.ndarray:
        """`count` values and the edges, as an array of the NumPy type of `label` and shape (n,)."""
        rng = np.random.default_rng(self.seed + position)
        dtype = NUMPY.get(label, np.uint32)
        if label in RATIONALS:
            return self._fractions(rng, RATIONALS[label], zero=position == 0)
        with np.errstate(all="ignore"):
            if label[0] == "c":
                parts = rng.standard_normal((2, self.count)) * 10.0 ** rng.uniform(-3, 2, self.count)
                edges = np.array([0, 1, -1, 1j, -1j, 1 + 1j, 0.5 - 2j], np.complex128)
                return hosted(np.concatenate([edges, parts[0] + 1j * parts[1]]), dtype)
            if label in ("f16", "bf16", "f32", "f64"):
                near = rng.uniform(-4, 4, self.count // 2)
                wide = rng.standard_normal(self.count - near.size) * 10.0 ** rng.uniform(-6, 3, self.count - near.size)
                return np.concatenate([np.roll(np.array(EDGES), position), near, wide]).astype(dtype)
            if label == "u1":
                return rng.integers(0, 2, self.count + 4).astype(np.bool_)
            if label in NARROW:
                # every code of the type, then seeded ones: the first operand walks the codes and the others do not
                top = 1 << int(label[1])
                codes = np.arange(256) % top if position == 0 else rng.integers(0, top, 256)
                return np.concatenate([codes, rng.integers(0, top, self.count)]).astype(np.uint8).view(dtype)
            if label not in NUMPY:  # a packed word
                return rng.integers(0, 2**32, self.count + 4, dtype=np.uint32)
            info = np.iinfo(INTEGERS[label])
            edges = np.array([0, 1, info.min, info.max, 7, 2], dtype)
            return np.concatenate(
                [np.roll(edges, position), rng.integers(info.min // 2, info.max // 2, self.count, dtype=dtype)]
            )

    def _fractions(self, rng: np.random.Generator, dtype: np.dtype, *, zero: bool) -> np.ndarray:
        """`count` seeded fractions in lowest terms behind a few edges, as a record array of shape (n,).

        Each part is small enough that a sum or a product of 2 of them stays in the type, and only the first
        operand of a function holds a zero, so that no cell divides by one."""
        top = math.isqrt(int(np.iinfo(dtype["num"]).max) // 2)
        edges = [Fraction(0) if zero else Fraction(2), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-3, 2)]
        nums, dens = rng.integers(-top, top + 1, self.count), rng.integers(1, top + 1, self.count)
        drawn = [Fraction(int(num) or 1, int(den)) for num, den in zip(nums, dens, strict=True)]
        records = np.zeros(len(edges) + self.count, dtype)
        records["num"] = [value.numerator for value in (*edges, *drawn)]
        records["den"] = [value.denominator for value in (*edges, *drawn)]
        return records

    def within(self, label: str, position: int, size: int, kind: str) -> np.ndarray:
        """`size` seeded values of one kind of `domains`: whole numbers times a step, or values of the range the kind
        names."""
        rng = np.random.default_rng(self.seed + 200 + position)
        dtype = NUMPY.get(label, np.uint32)
        if kind in STEPPED:
            low, high, step = STEPPED[kind]
            return (rng.integers(low, high, size) * step).astype(dtype)
        low, high = RANGES[kind]
        return rng.uniform(low, high, size).astype(dtype)

    def small(self, label: str, position: int, size: int) -> np.ndarray:
        """A fixed operand, such as an exponent: `size` small integers, or small values of a float type."""
        rng = np.random.default_rng(self.seed + 100 + position)
        dtype = NUMPY.get(label, np.uint32)
        if label in ("f16", "bf16", "f32", "f64"):
            return rng.uniform(-8, 8, size).astype(dtype)
        low = -8 if np.issubdtype(dtype, np.signedinteger) else 0
        return rng.integers(low, 9, size).astype(dtype)


@dataclass
class Errors:
    """The errors of one cell on one device, in units of the last place of each result's type."""

    units: list[float] = field(default_factory=list)
    relative: float = 0.0  # the largest relative error, as a fraction
    wrong: int = 0  # results of the wrong kind: a number for a NaN, an infinity for a number, a wrong integer
    wrong_at: str = ""  # the first of them: its operands, what came back and what the reference gives
    worst: str = ""

    def add(
        self,
        got: np.ndarray,
        want: np.ndarray,
        operands: tuple[np.ndarray, ...],
        slack: list[mpmath.mpf] | None = None,
    ) -> None:
        """Compare one result array with its reference, element by element.

        got: array of shape (n,) of a NumPy number type. want: array of shape (n,), mpmath numbers or integers.
        slack: for each element, what half a unit of each operand moves the exact result by; an error is then
        counted against the larger of that and one unit of the result."""
        if got.dtype.names == ("num", "den"):
            return self._fraction(got, want, operands)
        part = PARTS.get(got.dtype)
        values = paired(got)
        kind = "c" if part is not None else got.dtype.kind
        for index in range(got.shape[0]):
            exact = want[index]
            if kind in "iub":
                if self._decides(exact):  # a whole result is right or wrong, with no units between
                    bad = not self._is_whole(exact) or int(got[index]) != int(exact)
                    self._count(bad, got[index], exact, operands, index)
                    self.units.extend([] if bad else [0.0])
                continue
            units = (
                self._complex(values[index], exact, part)
                if part is not None
                else self._float(float(got[index]), exact, got.dtype, slack[index] if slack else None)
            )
            if units is None:
                continue
            if units == np.inf:
                self._count(True, got[index], exact, operands, index)
                continue
            if not self.units or units > max(self.units):
                self.worst = ", ".join(repr(operand[index].item()) for operand in operands)
            self.units.append(units)

    def _fraction(self, got: np.ndarray, want: np.ndarray, operands: tuple[np.ndarray, ...]) -> None:
        """Compare a result array of fractions with its reference: each is right or wrong, with no units between.

        got: record array of shape (n,). want: array of shape (n,) of `Fraction`, or None where the function has no
        value. A reference whose parts the type does not hold is left out, since a part past the type wraps."""
        top = int(np.iinfo(got.dtype["num"]).max)
        for index, exact in enumerate(want):
            if exact is None or max(abs(exact.numerator), exact.denominator) > top:
                continue
            bad = (int(got["num"][index]), int(got["den"][index])) != (exact.numerator, exact.denominator)
            self._count(bad, got[index], exact, operands, index)
            self.units.extend([] if bad else [0.0])

    def _count(
        self,
        bad: bool,
        got: np.generic,
        exact: mpmath.mpf | int | Fraction,
        operands: tuple[np.ndarray, ...],
        index: int,
    ) -> None:
        """Count a result of the wrong kind, and keep the first one with its operands."""
        self.wrong += int(bad)
        if bad and not self.wrong_at:
            given = ", ".join(repr(operand[index].item()) for operand in operands)
            self.wrong_at = f"{given} gave {got.item()!r}, not {exact!s}"[:200]

    @staticmethod
    def _is_whole(exact: mpmath.mpf | int) -> bool:
        return isinstance(exact, (bool, int, np.integer, np.bool_)) or (mpmath.isfinite(exact) and exact == int(exact))

    @staticmethod
    def _decides(exact: mpmath.mpf | int) -> bool:
        """Whether a reference value says what an integer result must be: a NaN or an infinity does not."""
        return isinstance(exact, (bool, int, np.integer, np.bool_)) or bool(mpmath.isfinite(exact))

    def _float(self, got: float, exact: mpmath.mpf, dtype: np.dtype, slack: mpmath.mpf | None = None) -> float | None:
        """The error of one float in units of the last place: None where the reference is outside the type's normal
        range and the result is of the right kind, and infinity where it is of the wrong kind."""
        info = ml_dtypes.finfo(dtype)
        if isinstance(exact, mpmath.mpc):
            exact = exact.real if exact.imag == 0 else mpmath.mpf("nan")
        if mpmath.isnan(exact):  # outside the domain, or a pole whose side the reference does not give
            return np.inf if np.isfinite(got) else None
        size = abs(exact)
        if mpmath.isinf(exact) or size > float(info.max):
            right = np.isinf(got) or abs(got) == float(info.max)
            return None if right and (got > 0) == (exact > 0) else np.inf
        if size < float(info.tiny):  # zero and the subnormal range: a target may flush it
            return None if abs(got) <= float(info.tiny) else np.inf
        if not np.isfinite(got):
            return np.inf
        spacing = mpmath.ldexp(1, int(mpmath.floor(mpmath.log(size, 2))) - info.nmant)
        spacing = spacing if slack is None else max(spacing, slack)
        difference = abs(mpmath.mpf(got) - exact)
        self.relative = max(self.relative, float(difference / size))
        return float(difference / spacing)

    def _complex(self, got: complex, exact: mpmath.mpc | mpmath.mpf, part: type[np.floating]) -> float | None:
        """The error of one complex value in units of the last place of its larger part, of the float type `part`.

        None where the reference is no finite value and the result is none either, or where its larger part is
        too near an end of the type to count units: within 2 bits of the largest value, or so small that a
        subnormal smaller part is within a unit of it."""
        info = np.finfo(part)
        exact = mpmath.mpc(exact)
        parts = (exact.real, exact.imag)
        if any(mpmath.isnan(value) or mpmath.isinf(value) for value in parts):
            return None if not (np.isfinite(got.real) and np.isfinite(got.imag)) else np.inf
        size = max(abs(value) for value in parts)
        if size > float(info.max) / 4 or size < float(info.tiny) * SMALL.get(part, 1e8):
            return None
        if not (np.isfinite(got.real) and np.isfinite(got.imag)):
            return np.inf
        spacing = mpmath.ldexp(1, int(mpmath.floor(mpmath.log(size, 2))) - info.nmant)
        difference = max(abs(mpmath.mpf(float(got.real)) - parts[0]), abs(mpmath.mpf(float(got.imag)) - parts[1]))
        self.relative = max(self.relative, float(difference / size))
        return float(difference / spacing)


@dataclass(frozen=True)
class Record:
    """One cell on one device, as a line of the output."""

    function: str
    type: str
    target: str
    status: str  # measured, refused, unmeasured (no reference) or failed
    reason: str = ""
    reference: str = ""
    finer: bool = False  # the reference is finer than float64
    count: int = 0
    worst: float = 0.0
    # the largest error against the larger of one unit of the result and what half a unit of each operand moves
    # it by: measured where `worst` is past what a bound may be, and 0 elsewhere
    conditioned: float = 0.0
    p99: float = 0.0
    median: float = 0.0
    relative_percent: float = 0.0
    wrong: int = 0
    worst_at: str = ""
    wrong_at: str = ""  # the first result of another kind: its operands, the result and the reference
    notes: str = ""  # what the compiler said about the route
    route: str = ""  # those notes in a few words: empty for a route the compiler does not remark on
    steps: int = 0  # the IR operations of a composed route, where the compiler counts them
    first_seconds: float = 0.0
    # a launch over a million elements held on the device, where the cell is timed
    speed: Speed = field(default_factory=Speed)
    key: str = ""  # the cell's key on the device (`Cell.key`): a cell whose key has not changed was measured as it is


class Measurement:
    """Runs cells on devices and turns each run into a record."""

    def __init__(self, sample: Sample, protocol: Protocol = STEADY) -> None:
        self.sample = sample
        self.protocol = protocol

    def operands(self, cell: Cell) -> tuple[np.ndarray, ...]:
        """The operands of a cell: the kind `domains` names for each, else the wide sample of its type.

        A kind applies to an integer cell too, which draws the whole numbers of its range, since an integer operand
        of a float function converts to a float. A complex cell keeps its wide sample everywhere."""
        slots = [slot for slot in cell.signature.slots if slot.role in (Role.TYPED, Role.FIXED)]
        size = self.sample.of(cell.label, 0).shape[0]
        kinds = DOMAINS.get(cell.signature.name, ())
        operands = []
        for position, (slot, label) in enumerate(zip(slots, cell.operand_types(), strict=True)):
            kind = kinds[position] if position < len(kinds) else WIDE
            if kind and cell.label[0] not in "cq":  # an integer cell draws whole numbers of the same range
                operands.append(self.sample.within(label, position, size, kind))
            elif slot.role is Role.TYPED:
                # only the first operand of a rational cell holds a zero, and a reciprocal takes none
                divides = cell.label in RATIONALS and cell.signature.name == "recip"
                operands.append(self.sample.of(label, position + int(divides)))
            else:
                operands.append(self.sample.small(label, position, size))
        defined = DEFINED.get(VERSION.sub("", cell.signature.name)) if cell.label[0] in "iu" else None
        return tuple(operands) if defined is None else self._defined(tuple(operands), defined)

    @staticmethod
    def _defined(operands: tuple[np.ndarray, ...], defined: Callable[..., bool]) -> tuple[np.ndarray, ...]:
        """Integer operands with each row a function is not defined for replaced by the first row it is defined for.

        operands: one array of shape (n,) an operand; `defined` takes a row of them and the ends of the first one's
        type."""
        first = operands[0].dtype
        low, high = (0, 1) if first.kind == "b" else (int(np.iinfo(first).min), int(np.iinfo(first).max))
        rows = list(zip(*[[int(item) for item in operand] for operand in operands], strict=True))
        kept = [defined(*row, low, high) for row in rows]
        source = np.where(kept, np.arange(len(rows)), kept.index(True))
        return tuple(operand[source] for operand in operands)

    def key(self, cell: Cell, device: krn.host.Device) -> str:
        """The key of a record: the cell's program on the device, its references and its operands."""
        return self.joined(cell.key(device), cell)

    def joined(self, program: str, cell: Cell) -> str:
        """`program`, the key of a cell's program on a device, joined with what the cell is measured against: the
        references of its function, in its own type and in the float types (an integer cell of a float function is
        judged by the float reference), and its operands. A change to any of the three has the cell measured again."""
        digest = hashlib.sha256(program.encode())
        for label in dict.fromkeys((cell.label, *FLOATS)):
            source = reference(cell.signature.name, label)
            digest.update(b"" if source is None else source.digest.encode())
        for operand in self.operands(cell):
            digest.update(operand.tobytes())
        return digest.hexdigest()[:16]

    def record(self, cell: Cell, device: krn.host.Device, source: Reference | None, *, timed: bool = True) -> Record:
        """The record of a cell on a device. `timed` adds the launches that measure its speed."""
        operands = self.operands(cell)
        name, label, arch = cell.signature.name, cell.label, device.target.arch
        key = self.key(cell, device)
        if floating := cell.converted(device, operands):
            # an integer converts to a float by a checked cast: the operands are held to the values the float holds
            digits = ml_dtypes.finfo(FLOATS[floating]).nmant + 1
            operands = tuple(self._exact(operand, digits) for operand in operands)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            started = time.perf_counter()
            try:
                got = cell.run(device, operands)
            except Refused as refusal:
                return Record(name, label, arch, "refused", reason=refusal.reason, key=key)
            except FAILURES as error:  # the table records a cell that fails, and the next cell still runs
                return Record(name, label, arch, "failed", reason=f"{type(error).__name__}: {error}"[:400], key=key)
            first = time.perf_counter() - started
        notes = "; ".join(dict.fromkeys(str(warning.message).split(": ", 1)[-1] for warning in seen))[:400]
        lowered = Record(
            name, label, arch, "unmeasured", notes=notes, route=route_of(notes), key=key,
            steps=max((int(found[1]) for found in map(STEPS.search, [notes]) if found), default=0),
            first_seconds=round(first, 4), speed=self.speed(cell, device) if timed else Speed(),
        )  # fmt: skip
        given = operands
        if label in NARROW:  # a narrow float is judged by its code, which is right or wrong with no units between
            got = tuple(result.view(np.uint8) if result.dtype in NARROW_DTYPES else result for result in got)
        if label[0] in "iu" and got[0].dtype.kind == "f":
            # an integer operand of a float function: the function's reference in the float its operand converts to
            floating = next(name for name, dtype in FLOATS.items() if dtype == got[0].dtype.type)
            source = reference(name, floating)
            given = tuple(
                operand.astype(got[0].dtype) if operand.dtype.kind in "iub" else operand for operand in operands
            )
        if source is None:
            return replace(lowered, reason="no library has this function under its name")
        errors = Errors()
        try:
            wants = source.values(*cell.arguments(given))
            for result, want in zip(got, wants, strict=True):
                errors.add(result, want, operands)
        except FAILURES as error:  # a reference that cannot take the operands leaves the cell unmeasured
            return replace(lowered, reason=f"reference: {type(error).__name__}: {error}"[:300])
        units = np.array(errors.units or [0.0])
        conditioned = 0.0
        sure = source.exact or label != "f64"  # a float64 reference says nothing of the neighbors of an f64
        if units.max() > CREDIBLE and not errors.wrong and label in FLOATS and sure:
            eased = Errors()
            for result, want, slack in zip(got, wants, self.slack(cell, source, operands, wants), strict=True):
                eased.add(result, want, operands, slack)
            conditioned = float(max(eased.units or [0.0]))
        return replace(
            lowered, status="measured", reference=source.source, finer=source.exact, count=len(errors.units),
            worst=float(units.max()), conditioned=conditioned, p99=float(np.percentile(units, 99)),
            median=float(np.median(units)),
            relative_percent=100 * errors.relative, wrong=errors.wrong, worst_at=errors.worst, wrong_at=errors.wrong_at,
        )  # fmt: skip

    def slack(
        self, cell: Cell, source: Reference, operands: Sequence[np.ndarray], wants: Sequence[np.ndarray]
    ) -> list[list[mpmath.mpf]]:
        """What half a unit of the last place of each float operand moves each exact result by.

        operands, wants: arrays of shape (n,). The result holds, for each result and element, half the largest change
        of the reference over the 2 neighbors of each operand. A function is no more exact than its operands, so next
        to a zero of the function this, and not a unit of the result, is the scale."""
        moved = [[mpmath.mpf(0)] * want.shape[0] for want in wants]
        neighbors = [
            (position, np.array([value if np.isnan(value) else step(value, up=up) for value in operand], operand.dtype))
            for position, operand in enumerate(operands)
            if operand.dtype.kind in "fV"
            for up in (True, False)
        ]
        for position, near in neighbors:
            shifted = source.values(*cell.arguments((*operands[:position], near, *operands[position + 1 :])))
            for held, want, other in zip(moved, wants, shifted, strict=True):
                self._widen(held, want, other)
        return moved

    @staticmethod
    def _exact(operand: np.ndarray, digits: int) -> np.ndarray:
        """An integer array of shape (n,) held to the whole numbers a float of `digits` significant bits holds."""
        if operand.dtype.kind not in "iu":
            return operand
        info = np.iinfo(operand.dtype)
        high = min(1 << digits, int(info.max))
        return np.clip(operand, max(-high, int(info.min)), high).astype(operand.dtype)

    @staticmethod
    def _widen(held: list[mpmath.mpf], want: np.ndarray, other: np.ndarray) -> None:
        """Raise each element of `held` to half the change from `want` to `other`, where both are finite reals."""
        for index, (exact, beside) in enumerate(zip(want, other, strict=True)):
            if isinstance(exact, mpmath.mpf) and isinstance(beside, mpmath.mpf):
                change = abs(beside - exact) / 2
                held[index] = max(held[index], change) if mpmath.isfinite(change) else held[index]

    def speed(self, cell: Cell, device: krn.host.Device) -> Speed:
        """The speed of a cell over a million seeded operands held on the device, or none where it is refused.

        The operands are a sample of the cell's own kind, drawn as its error's are and as many as `ELEMENTS`,
        so every element is its own value. An integer cell that converts takes only values its float holds."""
        operands = Measurement(replace(self.sample, count=ELEMENTS)).operands(cell)
        if floating := cell.converted(device, operands):
            digits = ml_dtypes.finfo(FLOATS[floating]).nmant + 1
            operands = tuple(self._exact(operand, digits) for operand in operands)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                call = cell.launch(device, operands)
            except (Refused, *FAILURES):
                return Speed()
            return measured(call, cell.floor(device, operands), device, self.protocol)


class Expired(Exception):
    """A cell that took longer than the tool allows one."""


def _expire(signum: int, frame: FrameType | None) -> None:
    raise Expired


@app.command
def ledger(records: list[Path], out: Path | None = None) -> None:
    """Write `bounds.json` from the record files of `measure`, one a machine.

    records: the files `measure` wrote.
    out: where to write; the file the tests read when omitted.
    """
    rows = [json.loads(line) for path in records for line in path.read_text().splitlines()]
    for row in rows:
        row.setdefault("route", route_of(str(row.get("notes", ""))))
        row["reason"] = str(row["reason"]).split(CALLED_FROM)[0]
    built = Ledger.built(rows)
    built.write(*([out] if out is not None else []))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("%d functions on %s", len(built.cells), ", ".join(built.targets))


@cache
def _table() -> Table:
    return Table()


def _devices(targets: Sequence[str]) -> list[krn.host.Device]:
    """The devices of this machine that `targets` names by architecture, and every one when it names none."""
    return [device for device in krn.devices() if not targets or device.target.arch in targets]


def _byte_operands(function: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Every code of a type below a byte whose result the type holds, and the exact result of each.

    The codes are a record of one byte, shape (n,), as the kernel takes them, and the results float64 of shape (n,):
    the nearest integer for an integer type, and mpmath's value for a float, which its grid then rounds."""
    if label in byte_types.WHOLE:
        held = byte_types.held_integers(label)
        wanted = [byte_types.nearest(function, int(value), label) for value in held.view(held.dtype[0])]
        kept = np.array([want is not None for want in wanted])
        return held[kept], np.array([want for want in wanted if want is not None], np.float64)
    exact = byte_types.results(function, byte_types.grid(label))
    return byte_types.codes(label)[np.isfinite(exact)], exact[np.isfinite(exact)]


def _byte_record(cell: Cell, function: str, device: krn.host.Device) -> Record:
    """The record of a cell of a type below a byte on a device: its largest error over every code, and its speed.

    An integer's error is in whole numbers and a float's in steps of its grid. The speed is the reader's over the
    codes repeated to a million elements."""
    label, name, arch = cell.label, cell.signature.name, device.target.arch
    held, exact = _byte_operands(function, label)
    if not held.shape[0]:
        return Record(name, label, arch, "unmeasured", reason="no operand has a result in the type")
    many = np.resize(held, ELEMENTS)
    try:
        got = cell.run(device, (held,))[0]
        speed = measured(cell.launch(device, (many,)), cell.floor(device, (many,)), device)
    except Refused as refusal:
        return Record(name, label, arch, "refused", reason=refusal.reason)
    except FAILURES as error:
        return Record(name, label, arch, "failed", reason=f"{type(error).__name__}: {error}"[:400])
    if label in byte_types.WHOLE:
        worst = float(np.abs(got.view(got.dtype[0]).astype(np.float64) - exact).max())
    else:
        values = byte_types.grid(label)
        worst = byte_types.steps(values[got.view(np.uint8)], exact, values)
    return Record(
        name, label, arch, "measured", reference="mpmath", finer=True, count=held.shape[0], worst=worst, speed=speed
    )


@app.command(name="below-a-byte")
def below_a_byte(out: Path, names: tuple[str, ...] = byte_types.NAMES, targets: tuple[str, ...] = ()) -> None:
    """Write a record for each version of some functions and each number type below a byte, on every device.

    out: the file to append to.
    names: the functions; the 5 that have a body for these types when empty.
    targets: the devices to measure, by the name of their architecture; every device of the machine when empty.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out.parent.mkdir(parents=True, exist_ok=True)
    versions = {signature.name: signature for signature in _table().signatures if not signature.skipped}
    with out.open("a") as lines, TemporaryDirectory(prefix="krn_math_") as kernels, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, signature in versions.items():
            function = VERSION.sub("", name)
            for label in BYTES if function in names else ():
                for device in _devices(targets):
                    record = _byte_record(Cell(signature, label, Path(kernels)), function, device)
                    lines.write(json.dumps(asdict(record)) + "\n")
                    lines.flush()
                    log.info(
                        "%s %s %s: %s %.3g", record.function, record.type, record.target, record.status, record.worst
                    )


VERSIONS = ("native", "precise", "approx")
# the devices of the site's table, in the order of its columns, each with the name a reader knows it by
SITE_DEVICES = {
    "apple_m4": "Apple M4 Pro GPU", "sm_120a": "RTX 5080", "sm_89": "RTX 4090", "sm_86": "RTX 3090",
    "neon": "Apple M4 Pro CPU", "avx2": "Intel i9-13900K",
}  # fmt: skip
type Shown = dict[str, str | float | bool]


def _records(path: Path) -> list[Record]:
    """The records of one file that `measure` or `below-a-byte` wrote."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [Record(**(row | {"speed": Speed(**row["speed"])})) for row in rows]


def _site_cell(record: Record) -> Shown:
    """What the site shows of one record: its cost beyond a copy and its largest error, or why it has none."""
    reason = record.reason.split("error: ")[-1].splitlines()[0][:160] if record.reason else ""
    if record.status == "refused":
        return {"status": "not implemented" if "has no `" in reason else "refused", "reason": reason}
    if not record.speed.samples:
        return {"status": record.status, "reason": reason}
    cost = {"ps": round(1000 * record.speed.alone, 4), "within": round(1000 * record.speed.alone_within, 4)}
    known = {"units": round(record.worst, 3)} if record.status == "measured" else {"reason": reason}
    return {"status": record.status, "settled": record.speed.settled} | cost | known


@app.command(name="site")
def site(out: Path, records: list[Path]) -> None:
    """Write the table of the documentation site: every function, number type, device and version of the records.

    out: the JSON file the site's page reads.
    records: the files `measure` and `below-a-byte` wrote, from every machine.
    """
    cells: dict[str, dict[str, dict[str, dict[str, Shown]]]] = {}
    for record in (found for path in records for found in _records(path) if found.type):
        version = next((name for name in VERSIONS if record.function.endswith(f"_{name}")), "default")
        function = record.function.removesuffix(f"_{version}")
        cells.setdefault(function, {}).setdefault(record.type, {}).setdefault(record.target, {})[version] = _site_cell(
            record
        )
    seen = {target for types in cells.values() for devices in types.values() for target in devices}
    table = {
        "elements": ELEMENTS,
        "versions": VERSIONS,
        "devices": [{"target": target, "name": name} for target, name in SITE_DEVICES.items() if target in seen],
        "functions": [
            {"name": function, "types": [{"type": label, "cells": found} for label, found in types.items()]}
            for function, types in sorted(cells.items(), key=lambda found: (BASIC.index(found[0]), found[0]))
            if function in BASIC
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1) + "\n")


def _function_keys(function: str) -> list[tuple[str, str, str]]:
    """The type, the target and the key of each cell of one function on each device of this machine."""
    with TemporaryDirectory() as directory, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cells = [cell for cell in _table().cells(Path(directory)) if cell.signature.name == function]
        measurement = Measurement(Sample())
        return [
            (cell.label, device.target.arch, measurement.key(cell, device))
            for cell in cells
            for device in krn.devices()
        ]


def stale(names: Sequence[str], jobs: int) -> list[tuple[str, str, str]]:
    """The function, type and target of each cell whose key on a device of this machine is not the ledger's: the cells
    a change to krn reached. A cell the ledger holds no key for on a device counts. The keys are computed in `jobs`
    processes, one function a task, and nothing is compiled or launched."""
    bounds = Ledger.load()
    functions = [
        signature.name
        for signature in _table().signatures
        if not signature.skipped and (not names or signature.name in names)
    ]
    with ProcessPoolExecutor(jobs) as pool:
        keyed = zip(functions, pool.map(_function_keys, functions), strict=True)
        return [
            (function, label, target)
            for function, rows in keyed
            for label, target, key in rows
            if bounds.key(function, label, target) != key
        ]


@app.command(name="changed")
def changed_cells(names: tuple[str, ...] = (), jobs: int = 8) -> None:
    """Print each cell whose key on a device differs from the ledger's, one a line, then the count.

    names: the functions to look at; every public name of krn.math when empty.
    jobs: the processes that compute the keys.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    found = stale(names, jobs)
    for function, label, target in found:
        log.info("%s %s %s", function, label, target)
    log.info("%d changed", len(found))


@app.default
def measure(
    out: Path,
    names: tuple[str, ...] = (),
    types: tuple[str, ...] = (),
    count: int = 256,
    limit: int = 90,
    timed: bool = False,
    changed: bool = False,
    jobs: int = 8,
    targets: tuple[str, ...] = (),
) -> None:
    """Write a record for each cell and device to `out`, one JSON object a line; cells already there are kept.

    out: the file to append to.
    names: the functions to measure; every public name of krn.math when empty.
    types: the number types to measure; every type of the table when empty.
    count: the seeded operands of a cell, beside the edges of its type.
    limit: the seconds one cell may take on one device before it is recorded as failed.
    timed: add the launches over a large array that measure a cell's speed, which the errors do not need.
    changed: first drop from `out` the record of each cell whose key is not the ledger's, so those are measured
        again and every other record is kept.
    jobs: the processes that compute the keys of `changed` and that measure, each a share of the functions; a
        timed measurement runs in one.
    targets: the devices to measure, by the name of their architecture; every device of the machine when empty.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out.parent.mkdir(parents=True, exist_ok=True)
    if changed and out.exists():
        dropped = set(stale(names, jobs))
        rows = [(line, json.loads(line)) for line in out.read_text().splitlines()]
        kept = [line for line, row in rows if (row["function"], row["type"], row["target"]) not in dropped]
        out.write_text("".join(f"{line}\n" for line in kept))
        log.info("%d cells changed since the ledger: measuring them again", len(dropped))
    done = frozenset()
    if out.exists():
        rows = map(json.loads, out.read_text().splitlines())
        done = frozenset((row["function"], row["type"], row["target"]) for row in rows)
    table = _table()
    with out.open("a") as lines:
        for signature in table.signatures:
            if signature.skipped and (not names or signature.name in names):
                for device in krn.devices():
                    if (signature.name, "", device.target.arch) not in done:
                        skipped = Record(signature.name, "", device.target.arch, "unmeasured", reason=signature.skipped)
                        lines.write(json.dumps(asdict(skipped)) + "\n")
    functions = [s.name for s in table.signatures if not s.skipped and (not names or s.name in names)]
    if timed or jobs < 2:  # a timed launch wants the machine to itself
        _measure_shard(out, functions, types, count, limit, timed, done, targets)
        return
    parts = [out.with_name(f"{out.stem}.part{index}{out.suffix}") for index in range(jobs)]
    shards = [functions[index::jobs] for index in range(jobs)]
    with ProcessPoolExecutor(jobs) as pool:
        fixed = (repeat(types), repeat(count), repeat(limit), repeat(timed), repeat(done), repeat(targets))
        list(pool.map(_measure_shard, parts, shards, *fixed))
    with out.open("a") as lines:
        for part in parts:
            lines.write(part.read_text())
            part.unlink()


def _measure_shard(
    out: Path,
    functions: Sequence[str],
    types: Sequence[str],
    count: int,
    limit: int,
    timed: bool,
    done: frozenset[tuple[str, str, str]],
    targets: Sequence[str] = (),
) -> None:
    """Append to `out` the record of each cell of `functions` that `done` lacks: the work of one process."""
    signal.signal(signal.SIGALRM, _expire)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    measurement = Measurement(Sample(count))
    devices = _devices(targets)  # the cells are walked once a device
    # the generated kernels live as long as the shard: a key does not hold their folder, and nothing reads them later
    with out.open("a") as lines, TemporaryDirectory(prefix="krn_math_") as kernels:
        for cell in _table().cells(Path(kernels)):
            if cell.signature.name not in functions or (types and cell.label not in types):
                continue
            source = reference(cell.signature.name, cell.label)
            for device in devices:
                if (cell.signature.name, cell.label, device.target.arch) in done:
                    continue
                signal.alarm(limit)
                try:
                    record = measurement.record(cell, device, source, timed=timed)
                except Expired:
                    record = Record(
                        cell.signature.name, cell.label, device.target.arch, "failed", reason=f"no result in {limit} s"
                    )
                finally:
                    signal.alarm(0)
                lines.write(json.dumps(asdict(record)) + "\n")
                lines.flush()
                log.info("%s %s %s: %s %.3g", record.function, record.type, record.target, record.status, record.worst)


if __name__ == "__main__":
    app()
