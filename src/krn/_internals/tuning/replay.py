"""The replay contract of a tunable kernel: which effects a private copy cannot undo, and which memory a replay writes.

A candidate is timed by running the kernel again on the arguments of a real call, so a replay may write only to copies
it owns. `Replay.of` refuses a kernel whose effect a copy cannot undo, names the producer calls the replay waits for,
and groups the tensors that overlap into copies: a copy holds the bytes of every tensor that overlaps a written one, so
each alias still reaches the same memory, at the same offset. The planning reads only the extents it is given, so the
rules hold on every backend.
"""

from collections.abc import Iterable, Iterator, Sequence
from typing import Self

from krn._internals.dataclass import value
from krn.compiler.heuristics import Extent
from krn.compiler.ir import Breakpoint, For, If, Kernel, Print, Stmt, Try, While
from krn.errors import CaptureError


@value
class Alias:
    """A tensor a copy holds: its name, the byte offset of its first byte inside the copy, and its size in bytes."""

    name: str
    offset: int
    nbytes: int


@value
class Copy:
    """Private memory for the bytes [low, high) of the original, which a replay writes. Every alias in `tensors` reads
    and writes this one copy at its own offset, so the aliases of the call stay aliases."""

    low: int
    high: int
    tensors: tuple[Alias, ...]


@value
class Replay:
    """How one call of a tunable kernel repeats: the producer calls it waits for, the copies its writes need, the
    read-only tensors it reads in place, and the seed of its private random stream. `after` is the set `dependencies`
    gives, and the copies are taken only once those calls have finished. `seed` is None while the kernel draws no random
    values, which holds for every kernel today: capture refuses randomness, so the replay never shares one with the
    application."""

    after: frozenset[int]
    copies: tuple[Copy, ...]
    shared: tuple[str, ...]
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.seed is not None and not 0 <= self.seed < 2**64:
            raise ValueError(f"a replay seed must fit a 64-bit stream key, got {self.seed}")

    @classmethod
    def of(
        cls, kernel: Kernel, extents: Sequence[tuple[str, Extent]], after: frozenset[int], seed: int | None = None
    ) -> Self:
        """Refuse the first effect a copy cannot undo, then copy each overlapping group that holds a write."""
        _refuse(kernel)
        copies = _copies(extents)
        copied = {alias.name for copy in copies for alias in copy.tensors}
        shared = tuple(name for name, _ in extents if name not in copied)
        return cls(after=after, copies=copies, shared=shared, seed=seed)


def _refuse(kernel: Kernel) -> None:
    """Raise at the first effect a copy cannot undo: a grid sync waits for blocks that a lone replay never starts, and
    print or breakpoint reach the host output or a debugger, which every replay would repeat."""
    if kernel.cooperative:
        raise CaptureError(
            kernel.span,
            f"kernel `{kernel.name}` synchronizes the grid, which a replay of one candidate cannot complete alone; "
            "move the grid sync out of the tuned kernel",
        )
    for stmt in _statements(kernel.body):
        if isinstance(stmt, Print | Breakpoint):
            name = "print()" if isinstance(stmt, Print) else "breakpoint()"
            raise CaptureError(
                stmt.span,
                f"{name} in a tuned kernel reaches the host output or a debugger, which every replay would repeat; "
                "move it out of the tuned kernel",
            )


def _statements(body: Iterable[Stmt]) -> Iterator[Stmt]:
    """Every statement of `body`, nested ones included, in source order."""
    for stmt in body:
        yield stmt
        yield from _statements(_nested(stmt))


def _nested(stmt: Stmt) -> tuple[Stmt, ...]:
    match stmt:
        case For() | While():
            return stmt.body
        case If():
            return (*stmt.then, *stmt.orelse)
        case Try():
            handled = (inner for handler in stmt.handlers for inner in handler.body)
            return (*stmt.body, *stmt.orelse, *stmt.final, *handled)
        case _:
            return ()


def _copies(extents: Sequence[tuple[str, Extent]]) -> tuple[Copy, ...]:
    """Merge tensors whose byte ranges overlap, transitively, into groups; a group holding a write becomes a copy."""
    groups: list[list[tuple[str, Extent]]] = []
    for item in sorted(extents, key=lambda item: item[1].low):
        if groups and item[1].low < max(extent.high for _, extent in groups[-1]):
            groups[-1].append(item)
        else:
            groups.append([item])
    copies: list[Copy] = []
    for group in groups:
        if any(extent.write for _, extent in group):
            low = min(extent.low for _, extent in group)
            aliases = tuple(
                Alias(name=name, offset=extent.low - low, nbytes=extent.high - extent.low) for name, extent in group
            )
            copies.append(Copy(low=low, high=max(extent.high for _, extent in group), tensors=aliases))
    return tuple(copies)
