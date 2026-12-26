"""A `pipelined` loop as it runs, with the tiles of its later steps read before they are needed."""

import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from ..errors import CaptureError
from ..facts.targets import CPU, Feature
from .dtypes import PY_INT
from .ir import (
    Accumulate,
    Binary,
    Const,
    Expr,
    For,
    HeldLoad,
    Op,
    Space,
    Stmt,
    TileAssign,
    TileLoad,
    Var,
    mentions,
    substitute,
    substitute_statements,
    swapped,
    tile_shape,
)
from .space import expressions, nested
from .validity import walk

if TYPE_CHECKING:
    from .builder.loops import Loops

IN_FLIGHT = {"nv": (8, 32 * 1024), "apple": (4, 16 * 1024)}
IN_FLIGHT_ELSEWHERE = (8, 32 * 1024)
MOST_AHEAD = 32
MOST_STAGES = 2
REGISTER_STAGES = 2


class ReadAhead:
    """The stages of `loop`, `depth` as the loop asks for them, None where it left `stages` out.

    Where its tiles feed a matrix product the loop only carries the count, for the product's operand stages are the
    ring, and `fit` lets the matrix pass lower a count that the compiler chose. Where they feed none, each thread reads
    ahead in its registers."""

    def __init__(self, owner: Loops, loop: For, depth: int | None) -> None:
        self.owner, self.loop, self.depth = owner, loop, depth
        self.loads = list(dict.fromkeys(self._streamed()))

    def _ahead(self) -> int:
        """The steps a loop with no product reads ahead in its registers, which every target has.

        Left out, it is the most steps `IN_FLIGHT` allows the target for the bytes a step loads, and none on a CPU."""
        target, count = self.owner.target, self.depth
        if count is not None and count > MOST_AHEAD:
            raise CaptureError(
                self.loop.span,
                f"pipelined(..., stages={count}) reads {count} steps ahead, past the {MOST_AHEAD} a loop with no "
                "matrix product may: each step ahead is another copy of the loop's body in the kernel, and every "
                f"tile it loads is held in registers; leave stages out, or write at most {MOST_AHEAD}",
            )
        if count is not None:
            return count
        if isinstance(target, CPU):
            return 0
        most, budget = IN_FLIGHT.get(target.vendor, IN_FLIGHT_ELSEWHERE)
        step = sum(math.prod(tile_shape(load.slices)) * load.tensor.type.dtype.storage_bytes for load in self.loads)
        return min(most, budget // max(step, 1))

    def _count(self, value: int) -> Expr:
        span = self.loop.span
        return self.owner.coerce(Const(PY_INT, value, span=span), self.loop.var.dtype, span)

    def _in_flight(self, ahead: int) -> tuple[For, For]:
        """The loop with the tiles of `ahead` steps loaded before any is read, and one for the rest.

        Each thread keeps its own elements in registers, with no shared memory, barrier or asynchronous copy, where the
        plain loop waits for each load (10.1 against 4.5 us on the RTX 5080 for 128 steps of an 8 by 8 tile,
        2026-11-29)."""
        owner, loop, start, span = self.owner, self.loop, self.loop.var, self.loop.span
        held: list[Stmt] = []
        steps: list[Stmt] = []
        for turn in range(ahead):
            place = Binary(start.type, Op.ADD, start, self._count(turn * loop.step), span=span) if turn else start
            tiles = [Var(load.type, owner.fresh("ahead"), span=span) for load in self.loads]
            owner.tiles.update({var.name: var for var in tiles})
            for var, load in zip(tiles, self.loads, strict=True):
                kept = HeldLoad(load.type, tensor=load.tensor, slices=load.slices, span=span)
                held.append(TileAssign(var, substitute(kept, start.name, place), span=span))
            reads = [(substitute(load, start.name, place), var) for load, var in zip(self.loads, tiles, strict=True)]
            steps += swapped(substitute_statements(loop.body, start.name, place), reads)
        group = self._count(loop.step * ahead)
        past = Binary(start.type, Op.MOD, loop.hi, group, span=span)
        whole = Binary(start.type, Op.SUB, loop.hi, past, span=span)
        rest = Var(start.type, owner.fresh(f"{start.name}_rest"), span=span)
        return (
            replace(loop, hi=whole, step=loop.step * ahead, body=(*held, *steps)),
            replace(loop, var=rest, lo=whole, body=tuple(substitute_statements(loop.body, start.name, rest))),
        )

    def _product_stages(self) -> int:
        """The stages of a product's operands, which asynchronous copies fill.

        A target with none holds two when the kernel writes them, takes none when `stages` is left out, and refuses
        more."""
        copies = self.owner.target.has(Feature.ASYNC_COPY)
        if self.depth is None:
            return MOST_STAGES if copies else 0
        if self.depth > REGISTER_STAGES and not copies:
            raise self.owner.lacking(
                f"pipelined(..., stages={self.depth}) over a matrix product",
                f"the stages of a product's operands are filled by asynchronous copies (ASYNC_COPY), which "
                f"{self.owner.target.arch} lacks, and plain loads into registers fill {REGISTER_STAGES}",
                f"leave stages out, or write stages={REGISTER_STAGES} or 1",
                self.loop.span,
            )
        return self.depth

    def _streamed(self) -> Iterator[TileLoad]:
        """The tile reads of device memory in the loop's body whose slices move with its variable."""
        tops = (top for step in walk(self.loop.body) for top in expressions(step))
        for each in (part for top in tops for part in nested(top)):
            moves = isinstance(each, TileLoad) and any(mentions(s.start, self.loop.var.name) for s in each.slices)
            if moves and each.tensor.space is Space.GLOBAL:
                yield each

    def loops(self) -> tuple[For, ...]:
        """The loops that stand for the loop."""
        if not self.loads:
            return (self.loop,)
        product = any(isinstance(each, Accumulate) for each in walk(self.loop.body))
        stages = self._product_stages() if product else self._ahead()
        if stages < 2:
            return (self.loop,)
        return (replace(self.loop, stages=stages, fit=self.depth is None),) if product else self._in_flight(stages)
