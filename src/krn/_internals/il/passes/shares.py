"""The loops that a thread walks alone, shared out among the threads of a block.

`for i in items(3)` starts three threads and a body with no `items` starts one, so a loop inside takes one thread,
however long it is: a sum of squares over 3 rows of 100,000 differences took an RTX 5080 5,806 us so, and 29 shared out.
A row then becomes a block, whose threads all run its body and divide the trips of each loop whose trips are free of one
another (`Trips`). The first thread makes the stores between those loops."""

from collections.abc import Mapping
from dataclasses import replace

from ....compiler.heuristics import ELEMENT_THREADS
from ....errors import Span
from ....facts.targets import Target
from ....runtime.settings import current_settings
from ...dataclass import node
from ..context import Context, Pass
from ..host import launch_extents
from ..ops import Atomic, Barrier, For, If, Index, Reduce, Store, TileReduce, TileScan, TileStore, Yield
from ..regions import Decision, Kernel, walk
from ..row_walk import RowWalk, chunk_count
from ..verify import divergent_values
from .chunks import pure
from .division import Division
from .exceptions import Kept
from .item_passes import ItemPasses
from .share_costs import ShareCosts
from .sinks import sunk
from .trips import Trips, within

ONE_THREAD = ((1, 1, 1), (1,))


@node
class SharesPass(Pass):
    """Shares out the loops that a thread would walk alone, where its passes leave threads of the device idle.

    scalars: the entry scalars and the extents of the launch, from which the trips of each loop are counted."""

    scalars: Mapping[str, int | float] | None = None

    @staticmethod
    def _admit(trips: Trips, rows: ItemPasses) -> None:
        """Refuse a body that names its thread, or that does what only the thread that runs it may do."""
        for op in within(rows.body):
            known = pure(op) or isinstance(op, Atomic | Store | TileStore | For | If | Yield)
            if not known or (isinstance(op, Index) and rows.index is not None):
                raise Kept(f"its passes hold a {op.head}")
            if isinstance(op, Atomic) and trips.is_read(op.results[0]):
                raise Kept("it reads what an atomic returns, which one thread of a block would get")

    @staticmethod
    def _check(kernel: Kernel) -> None:
        """Every thread of a block must reach each of its meetings."""
        differ = divergent_values(kernel.body, (), block=True, workspaces=())
        for op in walk(kernel.body):
            inside = [each for region in op.regions() for each in walk(region)]
            meets = any(isinstance(each, Barrier | Reduce | TileReduce | TileScan) for each in inside)
            if meets and isinstance(op, For | If) and not differ.isdisjoint(op.operands()):
                raise Kept("a loop or a branch around another depends on what its passes store")

    @staticmethod
    def _folded(kernel: Kernel, scalars: Mapping[str, int | float]) -> tuple[Kernel, ItemPasses, Kernel]:
        """`kernel` with one update for those of many trips, its passes, and what runs undivided."""
        rows = ItemPasses.of(kernel)
        if rows.count is None:
            if launch_extents(kernel, scalars) != ONE_THREAD:
                raise Kept("it has no loop over `items`")
            kernel = sunk(kernel)
            return kernel, ItemPasses((), kernel.body.ops), kernel
        plain = rows.in_one_thread(kernel)
        if plain is not None and (folded := sunk(plain)) is not plain:
            return folded, ItemPasses((), folded.body.ops), kernel
        kernel = sunk(kernel)
        return kernel, ItemPasses.of(kernel), kernel

    @staticmethod
    def _free(rows: ItemPasses, costs: ShareCosts) -> ItemPasses:
        """The passes of a kernel of one thread: the trips of the one loop that has effects, if they are free."""
        match [op for op in rows.body if not pure(op)]:
            case [For(inits=()) as loop] if rows.count is None and costs.may_share(loop):
                before = tuple(op for op in rows.body if op is not loop)
                return ItemPasses(before, loop.body.ops, loop.body.args[0], loop)
        return rows

    @staticmethod
    def _undivided(kernel: Kernel, why: str, span: Span | None) -> Kernel:
        """`kernel` with the reason `why` its loops stay in one thread."""
        decision = Decision("shares", "a loop in one thread", why, span)
        return replace(kernel, decisions=(*kernel.decisions, decision))

    def _shared(self, kernel: Kernel, target: Target, scalars: Mapping[str, int | float]) -> Kernel:
        """`kernel` with a block for each of its passes, or with a thread for each trip of its one free loop."""
        kernel, rows, whole = self._folded(kernel, scalars)
        costs = ShareCosts(kernel, scalars, Trips(kernel))
        self._admit(costs.trips, rows)
        rows = self._free(rows, costs)
        count, alone = costs.passes(rows), costs.walked(rows.body)
        threads = target.block_lanes(RowWalk(again=True).threads(target, count, alone))
        if costs.pays(target, rows.body, count, threads):
            pieces = chunk_count(alone, threads, count, target) if costs.adds_up(rows.body) else 1
            built = Division(kernel, costs, rows, threads, pieces).in_blocks()
            self._check(built)
            return built
        if rows.loop is not None:
            return Division(kernel, costs, rows, ELEMENT_THREADS).over_grid(rows.loop)
        why = "; ".join(dict.fromkeys(costs.kept)) or f"{count} passes of {alone} trips take a thread each"
        return self._undivided(whole, why, kernel.origin.span if kernel.origin else None)

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        loops = [op for op in walk(kernel.body) if isinstance(op, Atomic | For)]
        schedule = current_settings().schedule
        chosen = context.named or schedule.tile_threads or schedule.element_threads
        if not loops or self.scalars is None or kernel.owns_grid or chosen or context.target.group_width == 1:
            return kernel
        try:
            return self._shared(kernel, context.target, self.scalars)
        except Kept as kept:
            return self._undivided(kernel, str(kept), loops[0].span)
