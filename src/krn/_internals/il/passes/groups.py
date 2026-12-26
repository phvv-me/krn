"""Several short rows a block, each on a group of lanes of its own.

A device takes 0.2 ns (an R9700) to 3 ns (a Thor) to start a block, whatever the block does, so a launch with a block a
row takes that long a row however short the rows are. An R9700 and an Arc B70 start a block of 4 or 16 groups no sooner
than a block for each, and on the Arc groups of one block that store into one cache line wait for each other: 100,000
sums of 100 halves took it 584 us in shared blocks and 38 with a block each (`Target.packs_groups`, 2026-12-25).

Few rows a unit do not divide evenly once they share blocks: 1,000 queries over 300 keys are 12 rows for each unit of an
RTX 5080, or two blocks of eight for some and one for others, and took it 33 us shared and 26 alone."""

from collections.abc import Mapping
from dataclasses import replace

from ....compiler.heuristics import ELEMENT_THREADS
from ..constants import UNIT_ROWS
from ..context import Context, Pass
from ..host import launch_extents
from ..ops import (
    AllocShared,
    Ballot,
    Barrier,
    BarrierScope,
    Breakpoint,
    CollectiveScope,
    Load,
    Op,
    Print,
    Raise,
    Reduce,
    Scan,
    Store,
    Vote,
)
from ..regions import Decision, Kernel, walk
from ..size import crowding, row_bucket
from ..types import is_shared
from .packer import Packer, padded


class GroupsPass(Pass):
    """Lets the blocks of a launch each hold several of its rows, where the compiler gave a row a block of one group.

    scalars: the launch's entry scalars and tensor extents by ABI name, which the rows are counted from."""

    def __init__(self, scalars: Mapping[str, int | float] | None) -> None:
        self.scalars = scalars

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        lanes, rows = context.target.group_width, self._rows(kernel, context)
        packs = context.target.packs_groups and crowding(row_bucket(rows, context.target), context.target)
        staged = sum(padded(op) * op.dtype.storage_bytes for op in walk(kernel.body) if isinstance(op, AllocShared))
        groups = ELEMENT_THREADS // lanes
        if not packs or groups * staged > context.target.shared_bytes or any(map(_spans_block, walk(kernel.body))):
            return kernel
        why = f"each of the {context.target.units} units of {context.target.arch} has {UNIT_ROWS} rows or more"
        decision = Decision("groups", "rows a block", why, value=str(groups))
        packed = Packer(lanes, groups).run(kernel)
        return replace(packed, decisions=(*packed.decisions, decision))

    def _rows(self, kernel: Kernel, context: Context) -> int:
        """The rows of a launch with a block of one group a row, 0 for any other launch."""
        block, lanes = kernel.launch.block, context.target.group_width
        if self.scalars is None or lanes == 1 or context.threads != lanes or block[0].name != "row_threads":
            return 0
        grid = launch_extents(kernel, self.scalars)[0]
        return grid[0] if all(extent == 1 for extent in grid[1:]) else 0


def _spans_block(op: Op) -> bool:
    """Whether `op` is about its whole block, which several rows cannot share.

    A barrier of a row's block becomes one of its group, and an array it shares a part of a wider one, where the row
    only loads and stores there."""
    if isinstance(op, Barrier):
        return op.scope not in (BarrierScope.BLOCK, BarrierScope.GROUP)
    if isinstance(op, Reduce | Scan | Ballot | Vote):
        return op.scope is not CollectiveScope.GROUP
    shares = any(is_shared(each.type) for each in op.operands())
    return isinstance(op, Raise | Print | Breakpoint) or (shares and not isinstance(op, Load | Store))
