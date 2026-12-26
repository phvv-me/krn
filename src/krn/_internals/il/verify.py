from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, partial
from math import prod
from typing import TYPE_CHECKING

from ...compiler.ir import LANEWISE
from ...errors import Span
from . import ops
from .ops import BarrierScope, Op
from .regions import Kernel, Region, walk
from .types import Level, Space
from .values import Value

if TYPE_CHECKING:
    from ...facts.targets import Target

_SHARED_ALIGN = 16


@dataclass(frozen=True)
class Problem:
    where: str
    message: str
    span: Span | None = None

    def __str__(self) -> str:
        at = f" at {self.span.file}:{self.span.line}:{self.span.col}" if self.span else ""
        return f"{self.where}{at}: {self.message}"


class VerifyError(Exception):
    """No target can run a kernel as it is planned: `problems` lists each reason."""

    def __init__(self, kernel: str, problems: list[Problem]) -> None:
        self.kernel = kernel
        self.problems = tuple(problems)
        shown = "\n".join(f"  - {p}" for p in problems[:12])
        more = f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else ""
        super().__init__(f"the IL verifier rejects kernel {kernel}: {len(problems)} problem(s)\n{shown}{more}")


def planned(kernel: Kernel, target: Target) -> None:
    """Refuse a kernel whose threads can miss a barrier, or that needs more block-shared memory than `target` has. The
    types and the definitions are LLVM's to check, in the text of the kernel."""
    if found := _Checker(kernel, target).run():
        raise VerifyError(kernel.name, found)


_PER_THREAD = (ops.IndexKind.THREAD_ID, ops.IndexKind.LANE_ID, ops.IndexKind.THREAD_RANK)
_PLAIN = (ops.Binary, ops.Cast, ops.Const, ops.Math, ops.Unary)
_STORES = (ops.Atomic, ops.FragStore, ops.Intrinsic, ops.Store, ops.TileStore)


def _has_barrier(op: Op) -> bool:
    return any(isinstance(inner, ops.Barrier) for region in op.regions() for inner in walk(region))


def divergent_values(
    region: Region, seeds: Iterable[Value], *, block: bool, workspaces: Iterable[Value]
) -> frozenset[Value]:
    """The values that may differ between the threads of a block (`block`) or of a group, so a barrier or a leaving
    failure under one of them can strand the threads that did not take it."""
    return _Divergence(seeds, block, workspaces).solve(region)


def _segments(region: Region) -> list[Region]:
    """The spans of `region` between its grid barriers, which stand at the top level only."""
    spans: list[list[Op]] = [[]]
    for op in region.ops:
        if isinstance(op, ops.Barrier) and op.scope is ops.BarrierScope.DEVICE:
            spans.append([])
        else:
            spans[-1].append(op)
    return [Region(region.args, tuple(span)) for span in spans]


class _Divergence:
    """The fixed-point state of `divergent_values`: the values that differ, and the mutable locals (portable stage)
    that do. A local differs when a store to it holds a differing value or stands under differing control.

    One walk in program order finds them, and a loop is walked again only where its own last trip made a carried value
    differ. `relied` holds the locals and tables that a load took to be alike, so that a store found later which says
    otherwise asks for another walk."""

    def __init__(self, seeds: Iterable[Value], block: bool, workspaces: Iterable[Value]) -> None:
        self.found = set(seeds)
        self.locals: set[str] = set()
        self.block = block
        self.workspaces: frozenset[Value] = frozenset(workspaces)
        self.tables: dict[Value, Value] = {w: w for w in self.workspaces}
        self.roots: dict[Value, Value] = {}
        self.defined: set[Value] = set()
        self.shared: set[Value] = set()
        self.settled: set[int] = set()
        self.untrusted: set[Value] = set()
        self.left: dict[int, set[Value]] = {}
        self.touches: dict[int, set[Value]] = {}
        self.relied: set[Value | str] = set()
        self.device: frozenset[Value | Space] = frozenset({Space.GLOBAL, *self.workspaces})
        self.written: frozenset[Value | Space] = frozenset()

    def solve(self, region: Region) -> frozenset[Value]:
        self.index(region)
        for segment in _segments(region):
            stores = (op for op in walk(segment) if isinstance(op, _STORES))
            self.written = frozenset(key for op in stores for key in self.global_writes(op))
            self.sweep(segment, set(), record=True)
        self.region(region, under=False)
        while not self.relied.isdisjoint(self.untrusted) or not self.relied.isdisjoint(self.locals):
            self.relied.clear()
            self.region(region, under=False)
        return frozenset(self.found)

    def index(self, region: Region) -> None:
        """Find the tables (each allocation, and the pointers and views that reach it through `ptr_add` and `view`),
        the operations that touch one, each pointer's root, and every value the region defines."""
        for op in walk(region):
            self.defined.update(op.results)
            for inner in op.regions():
                self.defined.update(inner.args)
            if self.tables and not isinstance(op, _PLAIN) and (touched := self.touched(op)):
                self.touches[id(op)] = touched
            match op:
                case ops.AllocLocal() | ops.AllocShared():
                    self.tables[op.results[0]] = op.results[0]
                    if isinstance(op, ops.AllocShared):
                        self.shared.add(op.results[0])
                case ops.PtrAdd() | ops.MakeView():
                    self.roots[op.results[0]] = self.roots.get(op.ptr, op.ptr)
                    if op.ptr in self.tables:
                        self.tables[op.results[0]] = self.tables[op.ptr]

    def touched(self, op: Op) -> set[Value]:
        """The tables an operation writes or may write: a store, and any operation but a read or a pointer's
        derivation that is handed a pointer into one (an atomic, a fragment or tile store, a call)."""
        if isinstance(op, ops.Load | ops.PtrAdd | ops.MakeView | ops.ViewDim | ops.TileLoad | ops.FragLoad):
            return set()
        if isinstance(op, ops.Store):
            written = {self.tables[op.ptr]} if op.ptr in self.tables else set()
            return written | {self.tables[v] for v in (op.index, op.value) if v in self.tables}
        return {self.tables[v] for v in op.operands() if v in self.tables}

    def global_writes(self, op: Op) -> frozenset[Value | Space]:
        """The global memory `op` may write."""
        match op:
            case ops.Store() | ops.Atomic() | ops.FragStore():
                target = op.ptr
            case ops.TileStore():
                target = op.view
            case ops.Intrinsic() if op.name.startswith(LANEWISE):
                return frozenset()
            case ops.Intrinsic():
                return self.device
            case _:
                return frozenset()
        table = self.tables.get(target)
        if table is not None:
            return frozenset({table, Space.GLOBAL}) if table in self.workspaces else frozenset()
        return frozenset({Space.GLOBAL}) if self.roots.get(target, target) not in self.defined else self.device

    def memory(self, ptr: Value) -> Value | Space | None:
        """What a load through `ptr` reads: a block-shared array, a workspace, the rest of global memory (a pointer
        outside the tables), or None for a per-thread array."""
        table = self.tables.get(ptr)
        if table is None:
            return Space.GLOBAL
        return table if table in self.shared or table in self.workspaces else None

    def sweep(self, region: Region, dirty: set[Value], *, record: bool) -> set[Value]:
        """Walk `region` in program order with the shared arrays written since the last barrier of the scope
        (`dirty`), and give those at its end. `record` settles the loads that no such write can reach."""
        for op in region.ops:
            match op:
                case ops.Barrier():
                    if op.scope in (ops.BarrierScope.BLOCK, ops.BarrierScope.DEVICE) or not self.block:
                        dirty = set()
                case ops.Load():
                    memory = self.memory(op.ptr)
                    stores = dirty if memory in self.shared else self.written
                    if record and memory is not None and memory not in stores:
                        self.settled.add(id(op))
                case ops.For():
                    dirty = self.sweep_loop(dirty, record, (op.body,))
                case ops.While():
                    dirty = self.sweep_loop(dirty, record, (op.cond, op.body))
                case ops.If():
                    dirty = self.sweep(op.then, set(dirty), record=record) | self.sweep(
                        op.orelse, set(dirty), record=record
                    )
                case _:
                    dirty.update(self.touches.get(id(op), ()))
        return dirty

    def sweep_loop(self, dirty: set[Value], record: bool, regions: tuple[Region, ...]) -> set[Value]:
        """A loop's body starts with what was dirty before it and what its own last iteration left dirty.

        What an iteration leaves is found once for each loop, however deep the loops around it are."""
        if (left := self.left.get(id(regions[-1]))) is None:
            left = set()
            for region in regions:
                left = self.sweep(region, left, record=False)
            self.left[id(regions[-1])] = left
        if record:
            end = dirty | left
            for region in regions:
                end = self.sweep(region, end, record=True)
        return dirty | left

    def differs(self, *values: Value) -> bool:
        return not self.found.isdisjoint(values)

    def follows(self, op: Op) -> None:
        """Results that differ where an operand does, and the tables that the operation may write."""
        if not self.found.isdisjoint(op.operands()):
            self.found.update(op.results)
        self.untrusted.update(self.touches.get(id(op), ()))

    def region(self, region: Region, *, under: bool) -> None:
        """`under`: the region runs only for some threads, so a local stored here differs whatever it stores."""
        for op in region.ops:
            self.op(op, under)

    def op(self, op: Op, under: bool) -> None:
        found, results = self.found, op.results
        match op:
            case ops.Binary() | ops.Cast() | ops.Const() | ops.Math() | ops.Select() | ops.Unary():
                self.follows(op)
            case ops.Index():
                if op.kind in _PER_THREAD or (self.block and op.kind is ops.IndexKind.GROUP_ID):
                    found.update(results)
            case ops.Reduce() | ops.Vote() | ops.Ballot():
                if op.scope is not ops.CollectiveScope.BLOCK and self.block:
                    found.update(results)
            case ops.TileReduce():
                pass
            case ops.Shuffle(mode=ops.ShuffleMode.IDX, mask=None) if not self.block and not self.differs(op.lane):
                pass
            case ops.Load():
                if not self.loads_alike(op):
                    found.update(results)
            case ops.Store():
                table = self.tables.get(op.ptr)
                if table is not None and (under or self.differs(op.value, op.index)):
                    self.untrusted.add(table)
                self.untrusted.update(self.touches.get(id(op), set()) - {table})
            case ops.Scan() | ops.Shuffle() | ops.Match() | ops.Atomic():
                found.update(results)
                self.untrusted.update(self.touches.get(id(op), ()))
            case ops.LocalGet():
                if op.name in self.locals:
                    found.update(results)
                else:
                    self.relied.add(op.name)
            case ops.LocalSet():
                if under or self.differs(op.value):
                    self.locals.add(op.name)
            case ops.Intrinsic():
                if not op.name.startswith(LANEWISE) or self.differs(*op.operands()):
                    found.update(results)
            case ops.For():
                self.loop(op, under)
            case ops.If():
                self.branch(op, under)
            case ops.While():
                self.until(op, under)
            case _:
                self.follows(op)

    def loads_alike(self, op: ops.Load) -> bool:
        """Whether every thread of the scope reads the same value: at an index and a pointer they share, from
        block-shared or global memory no store is left unsynchronized against, or from a table whose every store writes
        a value they share, outside control they do not share (a per-thread table obeys only this stricter rule; a
        workspace never, since other blocks store into it)."""
        if self.differs(op.ptr, op.index):
            return False
        if id(op) in self.settled:
            return True
        table = self.tables.get(op.ptr)
        if table is None or table in self.workspaces or table in self.untrusted:
            return False
        self.relied.add(table)
        return True

    def carry(self, given: tuple[Value, ...], *places: tuple[Value, ...]) -> bool:
        """Whether a value of `given` that differs makes one differ that did not, in the same place of `places`."""
        reached = {place[k] for k, each in enumerate(given) if each in self.found for place in places if k < len(place)}
        fresh = not reached <= self.found
        self.found |= reached
        return fresh

    def loop(self, op: ops.For, under: bool) -> None:
        places = op.body.args[1:], op.results
        if bounds := self.differs(op.start, op.stop, op.step):
            self.found.update(op.body.args[:1], op.results)
        self.carry(op.inits, *places)
        self.region(op.body, under=under or bounds)
        while self.carry(ops.yielded(op.body), *places):
            self.region(op.body, under=under or bounds)

    def branch(self, op: ops.If, under: bool) -> None:
        if differing := self.differs(op.cond):
            self.found.update(op.results)
        for region in op.regions():
            self.region(region, under=under or differing)
            self.carry(ops.yielded(region), op.results)

    def until(self, op: ops.While, under: bool) -> None:
        places = op.cond.args, op.body.args, op.results
        end = op.cond.ops[-1] if op.cond.ops else None
        self.carry(op.inits, *places)
        while True:
            self.region(op.cond, under=under)
            differs = isinstance(end, ops.Condition) and self.differs(end.pred)
            if differs and not self.found.issuperset(carried := {each for place in places for each in place}):
                self.found |= carried
                continue
            self.region(op.body, under=under or differs)
            if not self.carry(ops.yielded(op.body), *places):
                return


class _Checker:
    """Walks a planned kernel with the loops and the conditions around each operation."""

    def __init__(self, kernel: Kernel, target: Target) -> None:
        self.kernel = kernel
        self.target = target
        self.found: list[Problem] = []
        self.levels: list[Level] = []
        self.guards: list[tuple[Value, ...]] = []
        self.loops: list[bool] = []
        self.barriers = [at for at, op in enumerate(walk(kernel.body)) if isinstance(op, ops.Barrier)]
        self.position = -1
        workspaces = [workspace.ptr for workspace in kernel.workspaces]
        self.divergent = cache(partial(divergent_values, kernel.body, (), workspaces=workspaces))

    def run(self) -> list[Problem]:
        self.region(self.kernel.body)
        self.shared()
        return self.found

    def shared(self) -> None:
        """Each array of block-shared memory is rounded up to 16 bytes, and nothing else checks their total."""
        arrays = [
            -(-op.count * op.dtype.storage_bytes // _SHARED_ALIGN) * _SHARED_ALIGN
            for op in walk(self.kernel.body)
            if isinstance(op, ops.AllocShared)
        ]
        if (total := sum(arrays)) > self.target.shared_bytes:
            message = (
                f"needs {total} bytes of block-shared memory in {len(arrays)} arrays, and {self.target.arch} gives a "
                f"block {self.target.shared_bytes}. Use a smaller tile or fewer stages"
            )
            self.found.append(Problem(self.kernel.name, message))

    def region(self, region: Region) -> None:
        for op in region.ops:
            self.position += 1
            match op:
                case ops.Barrier():
                    self.barrier(op)
                case ops.Raise():
                    self.failure(op)
                case ops.For():
                    self.inside(op, (op.start, op.stop, op.step), level=op.level)
                case ops.While():
                    end = op.cond.ops[-1]
                    self.inside(op, (*op.inits, *((end.pred,) if isinstance(end, ops.Condition) else ())))
                case ops.If():
                    self.inside(op, (op.cond,))

    def inside(self, op: Op, guard: tuple[Value, ...], level: Level = Level.SERIAL) -> None:
        """The regions of `op`, which run as its `guard` says. A loop is one of `level`."""
        self.guards.append(guard)
        self.levels.append(level)
        self.loops.append(not isinstance(op, ops.If) and _has_barrier(op))
        for region in op.regions():
            self.region(region)
        self.loops.pop()
        self.levels.pop()
        self.guards.pop()

    def barrier(self, op: ops.Barrier) -> None:
        if op.scope is BarrierScope.DEVICE:
            if self.guards:
                message = "a grid barrier stands at the top level of the kernel, where every block reaches it"
                self.found.append(Problem(op.head, message, op.span))
            return
        if Level.ELEMENTS in self.levels:
            message = (
                f"a {op.scope} barrier inside a loop over a thread's elements, which the threads run a different "
                "number of times; hoist it out of the loop"
            )
            self.found.append(Problem(op.head, message, op.span))
        if bad := self.divergent_guard(group=op.scope is BarrierScope.GROUP):
            message = (
                f"a {op.scope} barrier under a condition that differs between threads ({bad}): those that skip it "
                f"leave the rest waiting; branch on a value every thread of the {op.scope} computes alike"
            )
            self.found.append(Problem(op.head, message, op.span))

    def failure(self, op: ops.Raise) -> None:
        barrier_follows = any(at > self.position for at in self.barriers) or any(self.loops)
        if not op.deferred and barrier_follows and (bad := self.divergent_guard(group=False)):
            message = (
                f"an immediate failure under a condition that differs between threads ({bad}), with a barrier after it "
                "or in its loop, strands the block there; make the failure deferred, or branch on a value every thread "
                "computes alike"
            )
            self.found.append(Problem(op.head, message, op.span))

    def divergent_guard(self, *, group: bool) -> Value | None:
        """The first value among the enclosing conditions and loop bounds that may differ between the threads of a
        block (or, with `group` or in a block of one group, of a group)."""
        if not any(self.guards):
            return None
        divergent = self.divergent(block=not group and not self._holds_one_group())
        return next((v for guard in self.guards for v in guard if v in divergent), None)

    def _holds_one_group(self) -> bool:
        """Whether the launch gives a block no more threads than the target has lanes in a group."""
        numbers = {op.results[0]: op.value for op in self.kernel.body.ops if isinstance(op, ops.Const)}
        extents = [numbers.get(extent) for extent in self.kernel.launch.block]
        return prod(each if isinstance(each, int) else 1 << 32 for each in extents) <= self.target.group_width
