"""The compatibility names a capture touches, recorded while a `recording()` block is open. The recorder opens one
around each case; outside one, `note` returns at once and computes nothing."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from .ir import Atomic, Expr, Intrinsic, Kernel, Math
from .numerics import expressions

RENAMED = {"maximum": "max", "minimum": "min"}
_ACTIVE: ContextVar[set[str] | None] = ContextVar("touched", default=None)


@contextmanager
def recording() -> Generator[set[str]]:
    """The names of every kernel captured inside the block, in the spelling of the compatibility matrix."""
    names: set[str] = set()
    token = _ACTIVE.set(names)
    try:
        yield names
    finally:
        _ACTIVE.reset(token)


def note(kernel: Kernel) -> None:
    """Add the names of a captured kernel to the open recording, if there is one."""
    if (names := _ACTIVE.get()) is not None:
        names.update(name for found in expressions(kernel) if (name := _name(found)) is not None)


def _name(found: Expr) -> str | None:
    match found:
        case Math(fn=fn):
            return f"krn.math.{RENAMED.get(fn.value, fn.value)}[{found.dtype}]"
        case Intrinsic(name=name) if name.startswith("libm."):
            return f"krn.math.{RENAMED.get(name.removeprefix('libm.'), name.removeprefix('libm.'))}[{found.dtype}]"
        case Intrinsic(name=name):
            return name
        case Atomic(op=op):
            return f"atomic.{op.value}" if op.value not in ("and", "or") else f"atomic.{op.value}_"
        case _:
            return None
