"""The problem of a matrix product as its bodies read it, and how a body refuses one."""

from enum import StrEnum, auto
from typing import Literal

from .._internals.dataclass import node
from ..errors import TargetError
from ..frontend.memory import Matrix
from ..types.numbers.floating import (
    FloatingPoint,
    bf16,
    f4e2m1,
    f6e2m3,
    f6e3m2,
    f8e3m4,
    f8e4m3fn,
    f8e4m3fnuz,
    f8e5m2,
    f8e5m2fnuz,
    f16,
    f32,
    f64,
)

NARROW = frozenset({f4e2m1, f6e2m3, f6e3m2})
EIGHT = frozenset({f8e5m2, f8e4m3fn, f8e4m3fnuz, f8e5m2fnuz, f8e3m4})
STACKED = (f16, bf16, f32, f64)


class Compute(StrEnum):
    """How a product multiplies: in its operands' types, or float64 in the fixed-point scheme of cuBLASLt."""

    EXACT = auto()
    EMULATED = auto()


type Precision = Compute | Literal["exact", "emulated"]


@node
class Operands:
    """`out = a @ b` for `a` (m, k) and `b` (k, n)."""

    a: Matrix
    b: Matrix
    out: Matrix


@node
class Problem:
    """What a rule reads of a product: the types of `a`, `b` and the result, its `(m, n, k)`, and its precision."""

    dtypes: tuple[type[FloatingPoint], type[FloatingPoint], type[FloatingPoint]]
    shape: tuple[int, int, int]
    precision: Compute = Compute.EXACT


class NoCandidate(LookupError):
    """Every body refused. The message lists each refusal, so the fix (install a wheel, relax a flag) is in it."""


class LibraryTargetError(TargetError, NoCandidate):
    """An explicit library choice cannot run on this target."""


class Declined(RuntimeError):
    """Raised by a body before it enqueues anything when it cannot take the call after all."""
