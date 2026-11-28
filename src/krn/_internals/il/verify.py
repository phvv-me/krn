"""The verifiers: one a stage, each naming the first nodes that do not belong.

    verify.portable(kernel)
    verify.planned(kernel)
    verify.legal(kernel, direct=dialect_spells)    # `direct`: planned operation classes this target spells itself

A lowering into a stage runs its verifier. A failure is a bug in the lowering, never a fallback: it raises
`VerifyError` listing every problem with the operation, its message and the source span.

What is checked, in every stage: single assignment (each value is defined once, before every read, in a region that
encloses the read), the types each operation requires, region arguments and yields against the operation that owns the
region, calls against the functions of the kernel, the launch, and that barriers stay where all their threads arrive.
By stage: an operation or a type outside its stage is refused (vendor nodes only in legal; tiles, views and locals only
in portable; fragments and group operations only before legal unless the target spells them); planned and legal values
have concrete dtypes; block-scope collectives are expanded before planned.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...compiler.dtypes import Dtype
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from ...errors import Span
from ...frontend.atomic import AtomicOp
from . import ops
from .ops import COMPARISONS, PREDICATES, UNARY, BarrierScope, Op
from .regions import Dispatches, Function, Kernel, Region, kernel_ops, walk
from .types import (
    FactType,
    FragRole,
    FragType,
    Level,
    PtrType,
    Space,
    Stage,
    TileType,
    Type,
    VecType,
    VendorType,
    ViewType,
    element,
)
from .values import ProvenanceKind, Value

if TYPE_CHECKING:
    from ...facts.targets import Target

_FRAG_OPS = (ops.FragZero, ops.FragLoad, ops.FragStore, ops.Mma)
_SHARED_ALIGN = 16  # bytes: each block-shared array starts on this boundary
_MATH_ARITY = {Fn.FMA: 3, Fn.MAXIMUM: 2, Fn.MINIMUM: 2, Fn.COMPLEX: 2}


@dataclass(frozen=True)
class Problem:
    where: str  # the operation's head, or the function or kernel for a structural problem
    message: str
    span: Span | None = None

    def __str__(self) -> str:
        at = f" at {self.span.file}:{self.span.line}:{self.span.col}" if self.span else ""
        return f"{self.where}{at}: {self.message}"


class VerifyError(Exception):
    """A kernel does not belong in its stage: `problems` lists each reason."""

    def __init__(self, kernel: str, stage: Stage, problems: list[Problem]) -> None:
        self.kernel = kernel
        self.stage = stage
        self.problems = tuple(problems)
        shown = "\n".join(f"  - {p}" for p in problems[:12])
        more = f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else ""
        super().__init__(f"IL verifier ({stage}) rejects kernel {kernel}: {len(problems)} problem(s)\n{shown}{more}")


def portable(kernel: Kernel) -> None:
    _raise_on(kernel, Stage.PORTABLE, ())


def planned(kernel: Kernel, target: Target | None = None) -> None:
    """With the `target`, the kernel's block-shared bytes must also fit its `shared_bytes`."""
    _raise_on(kernel, Stage.PLANNED, (), target)


def legal(kernel: Kernel, direct: Collection[type[Op]] = (), target: Target | None = None) -> None:
    """`direct` are the planned operation classes the target's dialect spells itself (a CPU spells `Barrier`, an
    atomic and a `Math` node directly; a group collective only where the dialect has one)."""
    _raise_on(kernel, Stage.LEGAL, tuple(direct), target)


def dispatches(plan: Dispatches, direct: Collection[type[Op]] = (), target: Target | None = None) -> None:
    """The legal stage of a kernel a grid barrier split: each launch is legal and a workspace name means one type."""
    found: list[Problem] = []
    shared: dict[str, Type] = {}
    for launch in plan.launches:
        found.extend(problems(launch, Stage.LEGAL, direct, target))
        for workspace in launch.workspaces:
            name = workspace.ptr.name or str(workspace.ptr.id)
            if shared.setdefault(name, workspace.ptr.type) != workspace.ptr.type:
                found.append(
                    Problem(
                        plan.name,
                        f"workspace {name} is {shared[name]} in one launch and {workspace.ptr.type} in another",
                    )
                )
    if found:
        raise VerifyError(plan.name, Stage.LEGAL, found)


def problems(
    kernel: Kernel, stage: Stage, direct: Collection[type[Op]] = (), target: Target | None = None
) -> list[Problem]:
    """Every problem of a kernel in a stage, without raising."""
    return _Checker(kernel, stage, tuple(direct), target).run()


def _raise_on(kernel: Kernel, stage: Stage, direct: tuple[type[Op], ...], target: Target | None = None) -> None:
    if found := problems(kernel, stage, direct, target):
        raise VerifyError(kernel.name, stage, found)


def _is_int(type_: Type) -> bool:
    dtype = element_of(type_)
    return dtype is not None and dtype.is_int


def element_of(type_: Type) -> Dtype | None:
    return None if isinstance(type_, FactType | VendorType) else element(type_)


def _is_bool(type_: Type) -> bool:
    dtype = element_of(type_)
    return dtype is not None and dtype.one_per_byte


_PURE_PREFIXES = ("libm.", "fast.", "table.", "header.")  # intrinsics that compute from their operands alone
_PER_THREAD = (ops.IndexKind.THREAD_ID, ops.IndexKind.LANE_ID, ops.IndexKind.THREAD_RANK)


def _has_barrier(op: Op) -> bool:
    return any(isinstance(inner, ops.Barrier) for region in op.regions() for inner in walk(region))


def _yielded(region: Region) -> tuple[Value, ...]:
    end = region.ops[-1] if region.ops else None
    return end.values if isinstance(end, ops.Yield) else ()


def divergent_values(
    region: Region, seeds: Iterable[Value], *, block: bool, workspaces: Iterable[Value]
) -> frozenset[Value]:
    """The values that may differ between the threads of a block (`block`) or of a group, so a barrier or a leaving
    failure under one of them can strand the threads that did not take it.

    A value is alike for the threads when it is a constant, a parameter, a coordinate they share (`block.id`,
    `block.dim`, `grid.dim`; `group.id` too for a group) or computed from such values by pure operations. An atomic, a
    shuffle, a call and a prefix scan are treated as differing, and so is a load, unless the threads share its pointer
    and index and it reads a block-shared array that a barrier separates from its stores, or global memory that no
    operation of its grid barrier segment writes, before or after it, in any block: a phase reading back what the phases
    before it left in a workspace. The `workspaces` (a kernel's own, which alias nothing) are tracked one by one, the
    rest of global memory as one. The result is the greatest fixed point: a carried value is alike while its initial
    value and what the loop hands on stay alike."""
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
    that do. A local differs when a store to it holds a differing value or stands under differing control."""

    def __init__(self, seeds: Iterable[Value], block: bool, workspaces: Iterable[Value]) -> None:
        self.found = set(seeds)
        self.locals: set[str] = set()
        self.block = block
        self.workspaces: frozenset[Value] = frozenset(workspaces)
        # a pointer or view into an `alloc_local` or `alloc_shared` array or a workspace, to the array
        self.tables: dict[Value, Value] = {w: w for w in self.workspaces}
        self.roots: dict[Value, Value] = {}  # a pointer or view, to the value `ptr_add` and `view` derive it from
        self.defined: set[Value] = set()  # what an operation or a region defines; the rest are parameters, workspaces
        self.shared: set[Value] = set()  # the arrays that are block-shared
        self.settled: set[int] = set()  # the loads (by `id`) of shared or global memory no unsynchronized store reaches
        self.untrusted: set[Value] = set()  # the tables whose stores differ between threads, or that escape
        self.device: frozenset[Value | Space] = frozenset({Space.GLOBAL, *self.workspaces})
        self.written: frozenset[Value | Space] = frozenset()  # what the grid barrier segment being swept writes

    def solve(self, region: Region) -> frozenset[Value]:
        self.index(region)
        for segment in _segments(region):
            self.written = frozenset(key for op in walk(segment) for key in self.global_writes(op))
            self.sweep(segment, set(), record=True)
        while True:
            before = len(self.found) + len(self.locals) + len(self.untrusted)
            self.region(region, under=False)
            if len(self.found) + len(self.locals) + len(self.untrusted) == before:
                return frozenset(self.found)

    def index(self, region: Region) -> None:
        """Find the tables (each allocation, and the pointers and views that reach it through `ptr_add` and `view`),
        each pointer's root, and every value the region defines."""
        for op in walk(region):
            self.defined.update(op.results)
            self.defined.update(arg for inner in op.regions() for arg in inner.args)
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
        """The global memory `op` may write. A store through a workspace writes it, and the rest of global memory too,
        since a pointer the analysis cannot follow (carried by a loop, say) keys on the rest; a store through a pointer
        or view derived from a parameter writes the rest alone, as a workspace aliases nothing; a store through any
        other pointer, a call, and an intrinsic or vendor operation that does more than compute may write every key. A
        store into a block-shared or per-thread array writes none."""
        match op:
            case ops.Store() | ops.Atomic() | ops.FragStore():
                target = op.ptr
            case ops.TileStore():
                target = op.view
            case ops.Intrinsic() if op.name.startswith(_PURE_PREFIXES):
                return frozenset()
            case ops.Intrinsic() | ops.Call() | ops.VendorOp():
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
        (`dirty`). A load reads the same words in every thread, so it is settled, when it reads a shared array that is
        not dirty, or global memory its grid barrier segment never writes (`written`). Returns the arrays dirty after
        the region."""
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
                    dirty = dirty | self.touched(op)
        return dirty

    def sweep_loop(self, dirty: set[Value], record: bool, regions: tuple[Region, ...]) -> set[Value]:
        """A loop's body starts with what was dirty before it and what its own last iteration left dirty."""
        end = set(dirty)
        for lap in range(2):
            end = dirty | end
            for region in regions:
                end = self.sweep(region, end, record=record and lap == 1)
        return dirty | end

    def differs(self, *values: Value) -> bool:
        return any(v in self.found for v in values)

    def region(self, region: Region, *, under: bool) -> None:
        """`under`: the region runs only for some threads, so a local stored here differs whatever it stores."""
        for op in region.ops:
            self.op(op, under)

    def op(self, op: Op, under: bool) -> None:
        found, results = self.found, op.results
        match op:
            case ops.Index():
                if op.kind in _PER_THREAD or (self.block and op.kind is ops.IndexKind.GROUP_ID):
                    found.update(results)
            case ops.Reduce() | ops.Vote() | ops.Ballot():
                # every thread of the scope gets the one result, whatever its own operand was
                if op.scope is not ops.CollectiveScope.BLOCK and self.block:
                    found.update(results)
            case ops.TileReduce() | ops.TileOnline() | ops.TileFold():
                pass  # a block-wide value
            case ops.Load():
                if not self.loads_alike(op):
                    found.update(results)
            case ops.Store():
                table = self.tables.get(op.ptr)
                if table is not None and (under or self.differs(op.value, op.index)):
                    self.untrusted.add(table)
                self.untrusted.update(self.touched(op) - {table})  # a pointer stored as data escapes
            case ops.Scan() | ops.Shuffle() | ops.Match() | ops.Atomic() | ops.Call():
                found.update(results)
                self.untrusted.update(self.touched(op))
            case ops.LocalGet():
                if op.name in self.locals:
                    found.update(results)
            case ops.LocalSet():
                if under or self.differs(op.value):
                    self.locals.add(op.name)
            case ops.Intrinsic():
                if not op.name.startswith(_PURE_PREFIXES) or self.differs(*op.operands()):
                    found.update(results)
            case ops.For():
                self.loop(op, under)
            case ops.If():
                self.branch(op, under)
            case ops.While():
                self.until(op, under)
            case _:
                if self.differs(*op.operands()):
                    found.update(results)
                self.untrusted.update(self.touched(op))

    def loads_alike(self, op: ops.Load) -> bool:
        """Whether every thread of the scope reads the same value: at an index and a pointer they share, from
        block-shared or global memory no store is left unsynchronized against, or from a table whose every store writes
        a value they share, outside control they do not share (a per-thread table obeys only this stricter rule; a
        workspace never, since other blocks store into it)."""
        if self.differs(op.ptr, op.index):
            return False
        table = self.tables.get(op.ptr)
        if id(op) in self.settled:
            return True
        return table is not None and table not in self.workspaces and table not in self.untrusted

    def loop(self, op: ops.For, under: bool) -> None:
        bounds = self.differs(op.start, op.stop, op.step)
        args = op.body.args
        yields = _yielded(op.body)
        if args and (bounds or op.level in (Level.BLOCK, Level.GROUP)):
            self.found.add(args[0])
        for k, (init, result) in enumerate(zip(op.inits, op.results, strict=False)):
            differs = self.differs(init) or (k < len(yields) and self.differs(yields[k]))
            if differs and k + 1 < len(args):
                self.found.add(args[k + 1])
            if differs or bounds or op.level.distributed:
                self.found.add(result)
        self.region(op.body, under=under or bounds or op.level in (Level.BLOCK, Level.GROUP))

    def branch(self, op: ops.If, under: bool) -> None:
        then, other = _yielded(op.then), _yielded(op.orelse)
        differing = self.differs(op.cond)
        for k, result in enumerate(op.results):
            if differing or (k < len(then) and self.differs(then[k])) or (k < len(other) and self.differs(other[k])):
                self.found.add(result)
        self.region(op.then, under=under or differing)
        self.region(op.orelse, under=under or differing)

    def until(self, op: ops.While, under: bool) -> None:
        end = op.cond.ops[-1] if op.cond.ops else None
        pred_differs = isinstance(end, ops.Condition) and self.differs(end.pred)
        yields = _yielded(op.body)
        for k, init in enumerate(op.inits):
            if self.differs(init) or pred_differs or (k < len(yields) and self.differs(yields[k])):
                self.found.update(
                    arg_set[k] for arg_set in (op.cond.args, op.body.args, op.results) if k < len(arg_set)
                )
        self.region(op.cond, under=under)
        self.region(op.body, under=under or pred_differs)


class _Checker:
    def __init__(self, kernel: Kernel, stage: Stage, direct: tuple[type[Op], ...], target: Target | None) -> None:
        self.kernel = kernel
        self.stage = stage
        self.direct = direct
        self.target = target
        self.found: list[Problem] = []
        self.scopes: list[set[Value]] = []
        self.defined: set[Value] = set()
        self.ids: dict[int, Value] = {}
        self.levels: list[Level] = []
        self.guards: list[tuple[Value, ...]] = []  # the conditions and loop bounds around the operation being checked
        self.loops: list[bool] = []  # per enclosing loop: whether a barrier stands in it
        self.divergent_block: frozenset[Value] = frozenset()
        self.divergent_group: frozenset[Value] = frozenset()
        self.functions = {f.name: f for f in kernel.functions}
        self.top = False
        self.frags_ok = any(cls in direct for cls in _FRAG_OPS)
        # program order, as `kernel_ops` walks it, which is the order operations are checked in
        self.barriers = [at for at, op in enumerate(kernel_ops(kernel)) if isinstance(op, ops.Barrier)]
        self.counter = 0
        self.position = 0

    def run(self) -> list[Problem]:
        kernel = self.kernel
        if kernel.stage is not self.stage:
            self.problem(kernel.name, f"the kernel says stage {kernel.stage} but is checked as {self.stage}")
        self.check_body(kernel.name, kernel.params, kernel.body, (), is_kernel=True)
        self.check_launch()
        self.check_argument_constants()
        self.check_shared()
        for function in kernel.functions:
            self.check_body(function.name, function.params, function.body, function.results, is_kernel=False)
        return self.found

    def check_shared(self) -> None:
        """The block-shared bytes of the kernel (each `alloc_shared` rounded up to 16 bytes, plus the dynamic bytes)
        must fit the target's `shared_bytes`; nothing else checks the total."""
        if self.target is None or self.stage is Stage.PORTABLE:
            return
        arrays = [
            -(-op.count * op.dtype.storage_bytes // _SHARED_ALIGN) * _SHARED_ALIGN
            for op in walk(self.kernel.body)
            if isinstance(op, ops.AllocShared)
        ]
        total = sum(arrays) + self.kernel.dynamic_shared
        if total > self.target.shared_bytes:
            self.problem(
                self.kernel.name,
                f"needs {total} bytes of block-shared memory ({len(arrays)} `alloc_shared` arrays of {sum(arrays)} "
                f"bytes, each rounded up to {_SHARED_ALIGN}, plus {self.kernel.dynamic_shared} dynamic) but "
                f"{self.target.arch} gives a block {self.target.shared_bytes} bytes: the staged tiles or the stages "
                "of a copy ring do not fit. Use a smaller tile or fewer stages",
            )

    def check_argument_constants(self) -> None:
        """An `argument` constant left the entry signature (ruling 2), and one name holds one value."""
        parameters = {p.name for p in self.kernel.params}
        seen: dict[str, ops.Const] = {}
        for op in walk(self.kernel.body):
            if not (isinstance(op, ops.Const) and op.provenance.kind is ProvenanceKind.ARGUMENT):
                continue
            name = op.provenance.detail
            if name in parameters:
                self.problem(
                    op.head,
                    f"`{name}` is an argument constant and also a kernel parameter: a constant keyed by value leaves "
                    "the entry signature",
                    op.span,
                )
            if (first := seen.setdefault(name, op)) is not op and first.value != op.value:
                self.problem(
                    op.head,
                    f"the argument `{name}` is {first.value!r} in one constant and {op.value!r} in another",
                    op.span,
                )

    def problem(self, where: str, message: str, span: Span | None = None) -> None:
        self.found.append(Problem(where, message, span))

    # definitions

    def define(self, where: str, value: Value, span: Span | None = None) -> None:
        if value in self.defined:
            self.problem(where, f"{value} is defined twice; every value has one definition", span)
        elif self.ids.setdefault(value.id, value) != value:
            self.problem(
                where,
                f"value id {value.id} names both {self.ids[value.id]} and {value}: ids are unique in a kernel",
                span,
            )
        self.defined.add(value)
        self.scopes[-1].add(value)
        self.check_type(where, value, span)

    def visible(self, value: Value) -> bool:
        return any(value in scope for scope in self.scopes)

    def check_type(self, where: str, value: Value, span: Span | None) -> None:
        type_ = value.type
        stage = self.stage
        if isinstance(type_, TileType | ViewType) and stage is not Stage.PORTABLE:
            self.problem(
                where, f"{value} has type {type_}, which only the portable stage holds: lower tiles and views", span
            )
        if isinstance(type_, FragType) and stage is Stage.LEGAL and not self.frags_ok:
            self.problem(
                where, f"{value} has type {type_}: the legal stage holds vendor fragment types, not portable ones", span
            )
        if isinstance(type_, VendorType) and stage is not Stage.LEGAL:
            self.problem(where, f"{value} has the vendor type {type_}, which only the legal stage holds", span)
        if isinstance(type_, FactType) and stage is Stage.LEGAL:
            self.problem(where, f"{value} is a compile-time fact ({type_}) that survived into the legal stage", span)
        if isinstance(type_, VecType) and type_.n < 1:
            self.problem(where, f"{value} is a vector of {type_.n} elements", span)
        dtype = element_of(type_)
        if dtype is not None and dtype.is_py and stage is not Stage.PORTABLE:
            self.problem(
                where,
                f"{value} has the Python number type {dtype}: planned and legal values have concrete dtypes",
                span,
            )

    # structure

    def check_body(
        self, name: str, params: tuple[Value, ...], body: Region, results: tuple[Type, ...], *, is_kernel: bool
    ) -> None:
        self.top = is_kernel  # shared memory and a grid barrier belong to the kernel, not to an IL function
        self.scopes = [set()]
        self.levels = []
        self.guards = []
        self.loops = []
        # a function cannot know what its caller passes: its parameters may differ between threads
        seeds = () if is_kernel else params
        workspaces = [w.ptr for w in self.kernel.workspaces] if is_kernel else []
        self.divergent_block = divergent_values(body, seeds, block=True, workspaces=workspaces)
        self.divergent_group = divergent_values(body, seeds, block=False, workspaces=workspaces)
        for parameter in params:
            self.define(name, parameter)
        for workspace in self.kernel.workspaces if is_kernel else ():
            self.define(name, workspace.ptr)
            if not (isinstance(workspace.ptr.type, PtrType) and workspace.ptr.type.space is Space.GLOBAL):
                self.problem(name, f"the workspace {workspace.ptr} has type {workspace.ptr.type}, not a global pointer")
        if body.args:
            self.problem(name, "the entry region takes no region arguments")
        self.check_region(name, body, "return", results, scope_open=False)

    def check_launch(self) -> None:
        launch = self.kernel.launch
        top = {result for op in self.kernel.body.ops for result in op.results} | set(self.kernel.params)
        for what, extents in (("grid", launch.grid), ("block", launch.block)):
            if not 1 <= len(extents) <= 3:
                self.problem(self.kernel.name, f"the launch {what} has {len(extents)} extents, not one to three")
            for extent in extents:
                if extent not in top:
                    self.problem(
                        self.kernel.name, f"the launch {what} extent {extent} is not defined in the top-level region"
                    )
                elif not _is_int(extent.type):
                    self.problem(
                        self.kernel.name, f"the launch {what} extent {extent} has type {extent.type}, not an integer"
                    )
        for workspace in self.kernel.workspaces:
            if workspace.count not in top or not _is_int(workspace.count.type):
                self.problem(
                    self.kernel.name,
                    f"the workspace {workspace.ptr} counts {workspace.count}, which is not an integer defined at "
                    "the top level",
                )

    def check_region(
        self, where: str, region: Region, role: str, expect: tuple[Type, ...], *, scope_open: bool = True
    ) -> None:
        """`role` is the terminator the region ends in: return, yield or condition; `expect` the types it passes."""
        if scope_open:
            self.scopes.append(set())
            for argument in region.args:
                self.define(where, argument)
        saved_top, self.top = self.top, self.top and not scope_open
        last = len(region.ops) - 1
        for position, op in enumerate(region.ops):
            if op.ends_region and position != last:
                self.problem(op.head, "a terminator ends its region, but operations follow it", op.span)
            self.check_op(op)
        self.top = saved_top
        self.check_end(where, region, role, expect)
        if scope_open:
            self.scopes.pop()

    def check_end(self, where: str, region: Region, role: str, expect: tuple[Type, ...]) -> None:
        end = region.ops[-1] if region.ops else None
        wanted = {"return": ops.Return, "yield": ops.Yield, "condition": ops.Condition}[role]
        if isinstance(end, ops.Raise) and not end.deferred:
            return  # the lane fails here and passes nothing on
        if not isinstance(end, wanted):
            if expect or role == "condition":
                self.problem(
                    where,
                    f"the region must end in `{wanted.mnemonic}` of {len(expect)} value(s)",
                    end.span if end else None,
                )
            elif isinstance(end, Op) and end.ends_region:
                self.problem(
                    end.head,
                    f"this region ends in `{end.mnemonic}`, but its operation expects `{wanted.mnemonic}`",
                    end.span,
                )
            return
        types = tuple(v.type for v in end.values)
        if types != expect:
            self.problem(
                end.head, f"passes {[str(t) for t in types]} where {[str(t) for t in expect]} is expected", end.span
            )

    # one operation

    def check_op(self, op: Op) -> None:
        head = op.head
        cls = type(op)
        self.position = self.counter
        self.counter += 1
        if cls not in self.direct and self.stage not in cls.stages:
            self.problem(head, self.misplaced(op), op.span)
        for operand in op.operands():
            if not self.visible(operand):
                self.problem(
                    head,
                    f"reads {operand}, which is not defined at this point (single assignment: defined before use, in "
                    "an enclosing region)",
                    op.span,
                )
        checker = getattr(self, f"op_{cls.__name__}", None)
        if checker is not None:
            checker(op)
        elif cls not in _UNCHECKED and not issubclass(cls, ops.VendorOp):
            self.problem(head, f"the verifier has no rule for {cls.__name__}", op.span)
        for result in op.results:
            self.define(head, result, op.span)

    def misplaced(self, op: Op) -> str:
        allowed = ", ".join(sorted(s for s in Stage if s in type(op).stages))
        if isinstance(op, ops.VendorOp):
            return (
                f"the vendor node {op.mnemonic} stands only in the legal stage; the planned stage holds no vendor name"
            )
        if self.stage is Stage.LEGAL:
            return f"{op.mnemonic} is a planned operation this target does not spell: legalize it to a vendor node"
        return f"{op.mnemonic} stands only in the {allowed} stage, not {self.stage}"

    def one_result(self, op: Op, count: int = 1) -> bool:
        if len(op.results) != count:
            self.problem(op.head, f"defines {len(op.results)} result(s), expected {count}", op.span)
            return False
        return True

    def same_type(self, op: Op, *values: Value) -> None:
        first = values[0].type
        for other in values[1:]:
            if other.type != first and not self.broadcasts(first, other.type) and not self.promotes(first, other.type):
                self.problem(op.head, f"operand types differ: {first} and {other.type}", op.span)

    @staticmethod
    def broadcasts(a: Type, b: Type) -> bool:
        """A scalar that matches the element of the other operand (a tile or vector) broadcasts."""
        return (isinstance(a, Dtype) and element_of(b) == a) or (isinstance(b, Dtype) and element_of(a) == b)

    @staticmethod
    def promotes(a: Type, b: Type) -> bool:
        """A complex or rational value may meet a scalar of exactly its own `part` dtype (c64 with f32, q64 with its
        i32); the result is the complex or rational type. Any other pairing mixes precisions and stays refused."""
        if not (isinstance(a, Dtype) and isinstance(b, Dtype)):
            return False
        return (b.part is not None and a == b.part) or (a.part is not None and b == a.part)

    # operations

    def op_Const(self, op: ops.Const) -> None:
        if not self.one_result(op):
            return
        type_ = op.results[0].type
        if isinstance(type_, FactType):
            if not isinstance(op.value, str):
                self.problem(op.head, f"a fact of type {type_} holds an enum member by name, not {op.value!r}", op.span)
        elif isinstance(type_, Dtype):
            if isinstance(op.value, str):
                self.problem(op.head, f"{op.value!r} is a name, and {type_} takes a number", op.span)
            elif error := (type_.part or type_).literal_error(op.value):
                # a real number is the complex (or rational) value with that real part: the rule of its `part`
                self.problem(op.head, error, op.span)
        else:
            self.problem(op.head, f"a constant has a scalar or fact type, not {type_}", op.span)
        provenance = op.provenance
        if provenance.kind is not ProvenanceKind.LITERAL and not provenance.detail:
            self.problem(
                op.head,
                f"a {provenance.kind} constant names where it comes from",
                op.span,
            )

    def op_Unary(self, op: ops.Unary) -> None:
        if op.op not in UNARY:
            self.problem(op.head, f"{op.op} is not a unary operation", op.span)
        if self.one_result(op):
            want = op.x.type if op.op is not Arith.NOT else op.results[0].type
            if op.results[0].type != want or (op.op is Arith.NOT and not _is_bool(op.x.type)):
                self.problem(op.head, f"{op.x.type} gives {op.results[0].type}", op.span)

    def op_Binary(self, op: ops.Binary) -> None:
        if op.op in UNARY:
            self.problem(op.head, f"{op.op} takes one operand", op.span)
        if op.op in (Arith.SHL, Arith.SHR):
            self.shift(op)
            return
        self.same_type(op, op.lhs, op.rhs)
        if self.one_result(op):
            result = op.results[0].type
            if op.op in PREDICATES and not _is_bool(result):
                self.problem(op.head, f"yields {result}, not booleans", op.span)
            if op.op in ops.LOGICAL and not (_is_bool(op.lhs.type) and _is_bool(op.rhs.type)):
                self.problem(op.head, "takes booleans", op.span)
            if op.op not in PREDICATES and result not in (op.lhs.type, op.rhs.type):
                self.problem(op.head, f"yields {result} from {op.lhs.type} and {op.rhs.type}", op.span)

    def shift(self, op: ops.Binary) -> None:
        """A shift's count may have any integer type (a count at or past the width is defined, so it is never cast);
        the result is the shifted value's type, and a scalar count meets a tile."""
        if not (_is_int(op.lhs.type) and _is_int(op.rhs.type)):
            self.problem(op.head, f"shifts {op.lhs.type} by {op.rhs.type}: both are integers", op.span)
        if self.one_result(op) and op.results[0].type != op.lhs.type:
            self.problem(op.head, f"yields {op.results[0].type} from the shifted {op.lhs.type}", op.span)

    def op_Math(self, op: ops.Math) -> None:
        if len(op.args) != _MATH_ARITY.get(op.fn, 1):
            self.problem(op.head, f"{op.fn} takes {_MATH_ARITY.get(op.fn, 1)} operand(s), not {len(op.args)}", op.span)
        if op.args:
            self.same_type(op, *op.args)
        if (
            self.one_result(op)
            and op.args
            and op.results[0].type not in {a.type for a in op.args}
            and op.fn not in (Fn.REAL, Fn.IMAG, Fn.COMPLEX)
        ):
            self.problem(op.head, f"yields {op.results[0].type} from {op.args[0].type}", op.span)

    def op_Select(self, op: ops.Select) -> None:
        if not _is_bool(op.cond.type):
            self.problem(op.head, f"the condition is {op.cond.type}, not booleans", op.span)
        self.same_type(op, op.then, op.other)
        if self.one_result(op) and op.results[0].type not in (op.then.type, op.other.type):
            self.problem(op.head, f"yields {op.results[0].type} from {op.then.type}", op.span)

    def op_Cast(self, op: ops.Cast) -> None:
        if not self.one_result(op):
            return
        source, target = element_of(op.x.type), element_of(op.results[0].type)
        if op.kind is ops.CastKind.BITCAST and source is not None and target is not None and source.bits != target.bits:
            self.problem(
                op.head,
                f"a bitcast keeps the width: {source} is {source.bits} bits, {target} is {target.bits}",
                op.span,
            )

    def op_Index(self, op: ops.Index) -> None:
        if self.one_result(op) and not _is_int(op.results[0].type):
            self.problem(op.head, f"an index has an integer type, not {op.results[0].type}", op.span)
        if not op.kind.has_axis and op.axis is not ops.Axis.X:
            self.problem(op.head, f"{op.kind} has no axis; leave it x", op.span)

    def op_Pack(self, op: ops.Pack) -> None:
        if op.values:
            self.same_type(op, *op.values)
        if self.one_result(op) and op.results[0].type != VecType(len(op.values), element(op.values[0].type)):
            self.problem(op.head, f"packs {len(op.values)} values into {op.results[0].type}", op.span)

    def op_Extract(self, op: ops.Extract) -> None:
        if not isinstance(op.x.type, VecType) or not 0 <= op.lane < op.x.type.n:
            self.problem(op.head, f"lane {op.lane} of {op.x.type}", op.span)
        elif self.one_result(op) and op.results[0].type != op.x.type.dtype:
            self.problem(op.head, f"yields {op.results[0].type} from {op.x.type}", op.span)

    def op_Insert(self, op: ops.Insert) -> None:
        if not isinstance(op.x.type, VecType) or not 0 <= op.lane < op.x.type.n or op.value.type != op.x.type.dtype:
            self.problem(op.head, f"lane {op.lane} of {op.x.type} takes {op.value.type}", op.span)
        elif self.one_result(op) and op.results[0].type != op.x.type:
            self.problem(op.head, f"yields {op.results[0].type} from {op.x.type}", op.span)

    def pointer(self, op: Op, ptr: Value) -> PtrType | None:
        if isinstance(ptr.type, PtrType):
            return ptr.type
        self.problem(op.head, f"{ptr} has type {ptr.type}, not a pointer", op.span)
        return None

    def op_Load(self, op: ops.Load) -> None:
        pointer = self.pointer(op, op.ptr)
        if not _is_int(op.index.type):
            self.problem(op.head, f"the index {op.index} has type {op.index.type}, not an integer", op.span)
        if pointer and self.one_result(op):
            result = op.results[0].type
            if result != pointer.dtype and not (isinstance(result, VecType) and result.dtype == pointer.dtype):
                self.problem(op.head, f"loads {result} through {pointer}", op.span)

    def op_Store(self, op: ops.Store) -> None:
        pointer = self.pointer(op, op.ptr)
        if not _is_int(op.index.type):
            self.problem(op.head, f"the index {op.index} has type {op.index.type}, not an integer", op.span)
        if pointer is None:
            return
        if pointer.space is Space.CONSTANT:
            self.problem(op.head, "stores through a constant-space pointer", op.span)
        value = op.value.type
        if value != pointer.dtype and not (isinstance(value, VecType) and value.dtype == pointer.dtype):
            self.problem(op.head, f"stores {value} through {pointer}", op.span)
        self.one_result(op, 0)

    def op_PtrAdd(self, op: ops.PtrAdd) -> None:
        pointer = self.pointer(op, op.ptr)
        if not _is_int(op.offset.type):
            self.problem(op.head, f"the offset {op.offset} has type {op.offset.type}, not an integer", op.span)
        if pointer and self.one_result(op) and op.results[0].type != pointer:
            self.problem(op.head, f"yields {op.results[0].type} from {pointer}", op.span)

    def alloc(self, op: ops.AllocShared | ops.AllocLocal, space: Space) -> None:
        if op.count < 1:
            self.problem(op.head, f"allocates {op.count} elements", op.span)
        if self.one_result(op) and op.results[0].type != PtrType(space, op.dtype):
            self.problem(op.head, f"yields {op.results[0].type}, expected {PtrType(space, op.dtype)}", op.span)

    def op_AllocShared(self, op: ops.AllocShared) -> None:
        if not self.top:
            self.problem(
                op.head, "shared memory is allocated at the top level of the kernel, not inside a region", op.span
            )
        self.alloc(op, Space.SHARED)

    def op_AllocLocal(self, op: ops.AllocLocal) -> None:
        self.alloc(op, Space.LOCAL)

    def op_Barrier(self, op: ops.Barrier) -> None:
        divergent = {
            BarrierScope.BLOCK: (Level.BLOCK, Level.GROUP, Level.ELEMENTS),
            BarrierScope.GROUP: (Level.GROUP, Level.ELEMENTS),
            BarrierScope.DEVICE: (),
        }[op.scope]
        if op.scope is BarrierScope.DEVICE:
            if not self.top:
                self.problem(
                    op.head,
                    "a grid barrier stands at the top level of the kernel, not inside a loop or branch: every block "
                    "must reach it",
                    op.span,
                )
            if self.stage is Stage.LEGAL:
                self.problem(
                    op.head,
                    "a grid barrier splits the kernel into launches before the legal stage: legalize it into "
                    "`Dispatches`",
                    op.span,
                )
        for level in self.levels:
            if level in divergent:
                self.problem(
                    op.head,
                    f"a {op.scope} barrier inside a `{level}` loop: the threads of that scope reach it a different "
                    "number of times; hoist it out of the loop or loop at serial level",
                    op.span,
                )
                break
        if op.scope is not BarrierScope.DEVICE and (bad := self.divergent_guard(op.scope is BarrierScope.GROUP)):
            self.problem(
                op.head,
                f"a {op.scope} barrier under a condition that differs between threads ({bad}): the threads that skip "
                f"it leave the rest of the {op.scope} waiting; branch on a value every thread of the {op.scope} "
                "computes alike",
                op.span,
            )

    def divergent_guard(self, group: bool) -> Value | None:
        """The first value among the enclosing conditions and loop bounds that may differ between the threads of a
        block (or, with `group`, of a group)."""
        divergent = self.divergent_group if group else self.divergent_block
        return next((v for guard in self.guards for v in guard if v in divergent), None)

    def op_Atomic(self, op: ops.Atomic) -> None:
        pointer = self.pointer(op, op.ptr)
        if pointer and pointer.space not in (Space.GLOBAL, Space.SHARED):
            self.problem(op.head, f"an atomic needs global or shared memory, not {pointer.space}", op.span)
        if pointer and op.value.type != pointer.dtype:
            self.problem(op.head, f"{op.value.type} to {pointer}", op.span)
        if (op.op is AtomicOp.CAS) != (op.compare is not None):
            self.problem(op.head, "compare-and-swap takes the expected value, and no other atomic does", op.span)
        self.one_result(op)

    # A collective keeps its scope in every stage: one the target spells in a single instruction stays one planned op
    # at its block scope and legal maps it to a row; one no row takes is refused by the legal verifier, which admits
    # no planned collective its dialect does not spell.

    def op_Reduce(self, op: ops.Reduce) -> None:
        wanted = sum(kind.inputs for kind in op.kinds)
        if not op.kinds or wanted != len(op.xs):
            self.problem(
                op.head,
                f"{[str(k) for k in op.kinds]} merge {wanted} value(s), and the reduce has {len(op.xs)}",
                op.span,
            )
            return
        if tuple(r.type for r in op.results) != tuple(x.type for x in op.xs):
            self.problem(
                op.head,
                f"yields {[str(r.type) for r in op.results]} from {[str(x.type) for x in op.xs]}: the merged states "
                "have the types of the states",
                op.span,
            )
        at = 0
        for kind in op.kinds:
            self.state(op, kind, op.xs[at : at + kind.inputs])
            at += kind.inputs

    def state(self, op: Op, kind: ops.FoldKind, values: Sequence[Value]) -> None:
        """The values of one kind's state: a pair of floats of one dtype for SOFTMAX, a count then two floats for
        MOMENTS, a value then an integer index for the argmax kinds."""
        types = [element_of(v.type) for v in values]
        first = types[0]
        match kind:
            case ops.FoldKind.SOFTMAX | ops.FoldKind.MOMENTS:
                floats = types[-2:]
                if not all(t is not None and t.is_float for t in floats) or floats[0] != floats[1]:
                    self.problem(op.head, f"{kind} takes floats of one dtype, not {[str(t) for t in floats]}", op.span)
            case ops.FoldKind.ARGMAX | ops.FoldKind.ARGMIN:
                index = types[1]
                if first is None or index is None or not index.is_int:
                    self.problem(
                        op.head, f"{kind} is a value and an integer index, not {[str(t) for t in types]}", op.span
                    )
            case ops.FoldKind.COUNT:
                if first is None or not first.is_int:
                    self.problem(op.head, f"counts merge as integers, not {first}", op.span)
            case _:
                pass

    def combine(self, op: Op, combine: ops.CombineOp) -> None:
        if combine is ops.CombineOp.COUNT:
            self.problem(
                op.head, "`count` only counts the valid elements of a tile reduce; it combines no values", op.span
            )

    def op_Scan(self, op: ops.Scan) -> None:
        self.combine(op, op.op)
        if self.one_result(op) and op.results[0].type != op.x.type:
            self.problem(op.head, f"yields {op.results[0].type} from {op.x.type}", op.span)

    def op_Shuffle(self, op: ops.Shuffle) -> None:
        if not _is_int(op.lane.type):
            self.problem(op.head, f"the lane {op.lane} has type {op.lane.type}, not an integer", op.span)
        if self.one_result(op) and op.results[0].type != op.x.type:
            self.problem(op.head, f"yields {op.results[0].type} from {op.x.type}", op.span)

    def op_Ballot(self, op: ops.Ballot) -> None:
        if not _is_bool(op.pred.type):
            self.problem(op.head, f"the predicate {op.pred} is {op.pred.type}, not booleans", op.span)
        self.one_result(op)

    def op_Vote(self, op: ops.Vote) -> None:
        if not _is_bool(op.pred.type) and op.kind is not ops.VoteKind.EQ:
            self.problem(op.head, f"the predicate {op.pred} is {op.pred.type}, not booleans", op.span)
        self.one_result(op)

    def op_Match(self, op: ops.Match) -> None:
        self.one_result(op)

    def fragment(self, type_: Type) -> bool:
        """A fragment value: the portable `FragType`, and in the legal stage the target's own spelling of one (a
        `VendorType` such as the Apple simdgroup matrix, or a plain vector of registers)."""
        return isinstance(type_, FragType) or (self.stage is Stage.LEGAL and isinstance(type_, VendorType | VecType))

    def op_FragZero(self, op: ops.FragZero) -> None:
        if self.one_result(op) and not self.fragment(op.results[0].type):
            self.problem(op.head, f"yields {op.results[0].type}, not a fragment", op.span)

    def op_FragLoad(self, op: ops.FragLoad) -> None:
        pointer = self.pointer(op, op.ptr)
        if pointer and self.one_result(op):
            result = op.results[0].type
            if not self.fragment(result) or (isinstance(result, FragType) and result.dtype != pointer.dtype):
                self.problem(op.head, f"yields {result} from {pointer}", op.span)

    def op_FragStore(self, op: ops.FragStore) -> None:
        self.pointer(op, op.ptr)
        if not self.fragment(op.frag.type):
            self.problem(op.head, f"{op.frag} has type {op.frag.type}, not a fragment", op.span)

    def op_Mma(self, op: ops.Mma) -> None:
        a, b, c = op.a.type, op.b.type, op.c.type
        if not (self.fragment(a) and self.fragment(b) and self.fragment(c)):
            self.problem(op.head, f"operands are {a}, {b}, {c}; a product takes three fragments", op.span)
            return
        if not (isinstance(a, FragType) and isinstance(b, FragType) and isinstance(c, FragType)):
            return  # a target's own fragment types: the legal rows own their shapes
        if (a.role, b.role, c.role) != (FragRole.A, FragRole.B, FragRole.C):
            self.problem(op.head, f"operand roles are {a.role}, {b.role}, {c.role}; expected a, b, c", op.span)
        if not (a.rows == c.rows and b.cols == c.cols and a.cols == b.rows):
            self.problem(
                op.head,
                f"shapes do not multiply: ({a.rows}x{a.cols}) @ ({b.rows}x{b.cols}) + ({c.rows}x{c.cols})",
                op.span,
            )
        if self.one_result(op) and op.results[0].type != c:
            self.problem(op.head, f"yields {op.results[0].type}, the accumulator's {c}", op.span)

    def op_Call(self, op: ops.Call) -> None:
        function = self.functions.get(op.callee)
        if function is None:
            self.problem(
                op.head,
                f"calls {op.callee!r}, which is not an IL function of this kernel ({sorted(self.functions)}); a named "
                "primitive is an `intrinsic`",
                op.span,
            )
            return
        want = tuple(p.type for p in function.params)
        if tuple(a.type for a in op.args) != want:
            self.problem(
                op.head, f"{op.callee} takes {[str(t) for t in want]}, not {[str(a.type) for a in op.args]}", op.span
            )
        if tuple(r.type for r in op.results) != function.results:
            self.problem(
                op.head,
                f"{op.callee} returns {[str(t) for t in function.results]}, not {[str(r.type) for r in op.results]}",
                op.span,
            )

    def op_Intrinsic(self, op: ops.Intrinsic) -> None:
        if not op.name:
            self.problem(op.head, "an intrinsic has a name", op.span)
        if len(op.results) > 1:
            self.problem(op.head, f"defines {len(op.results)} results", op.span)

    def op_For(self, op: ops.For) -> None:
        index = op.start.type
        if not (_is_int(index) and op.stop.type == index and op.step.type == index):
            self.problem(
                op.head,
                f"start, stop and step are {op.start.type}, {op.stop.type}, {op.step.type}: one integer type",
                op.span,
            )
        carried = tuple(v.type for v in op.inits)
        if op.level.distributed and self.stage is Stage.LEGAL:
            self.problem(
                op.head,
                f"a `{op.level}` loop is lowered to index arithmetic and a serial loop before the legal stage: the "
                "dialect has no distributed loop",
                op.span,
            )
        if op.level.distributed and op.inits:
            self.problem(
                op.head,
                f"a `{op.level}` loop distributes its iterations and carries no values; reduce with a collective",
                op.span,
            )
        if tuple(r.type for r in op.results) != carried:
            self.problem(
                op.head,
                f"results are {[str(r.type) for r in op.results]}, the carried values' {[str(t) for t in carried]}",
                op.span,
            )
        body = op.body
        if tuple(a.type for a in body.args) != (index, *carried):
            self.problem(
                op.head,
                f"the body takes {[str(a.type) for a in body.args]}, expected the index and the carried values "
                f"{[str(t) for t in (index, *carried)]}",
                op.span,
            )
        self.levels.append(op.level)
        self.guards.append((op.start, op.stop, op.step))
        self.loops.append(_has_barrier(op))
        self.check_region(op.head, body, "yield", carried)
        self.loops.pop()
        self.guards.pop()
        self.levels.pop()

    def op_If(self, op: ops.If) -> None:
        if not _is_bool(op.cond.type):
            self.problem(op.head, f"the condition {op.cond} is {op.cond.type}, not booleans", op.span)
        types = tuple(r.type for r in op.results)
        self.guards.append((op.cond,))
        for region in (op.then, op.orelse):
            if region.args:
                self.problem(op.head, "a branch takes no region arguments", op.span)
            self.check_region(op.head, region, "yield", types)
        self.guards.pop()

    def op_While(self, op: ops.While) -> None:
        carried = tuple(v.type for v in op.inits)
        if tuple(r.type for r in op.results) != carried:
            self.problem(
                op.head,
                f"results are {[str(r.type) for r in op.results]}, the carried values' {[str(t) for t in carried]}",
                op.span,
            )
        end = op.cond.ops[-1] if op.cond.ops else None
        self.loops.append(_has_barrier(op))
        self.guards.append(op.inits + ((end.pred,) if isinstance(end, ops.Condition) else ()))
        for name, region, role in (("cond", op.cond, "condition"), ("body", op.body, "yield")):
            if tuple(a.type for a in region.args) != carried:
                self.problem(
                    op.head,
                    f"the {name} region takes {[str(a.type) for a in region.args]}, expected "
                    f"{[str(t) for t in carried]}",
                    op.span,
                )
            self.check_region(op.head, region, role, carried)
        self.guards.pop()
        self.loops.pop()
        if isinstance(end, ops.Condition) and not _is_bool(end.pred.type):
            self.problem(op.head, f"the condition {end.pred} is {end.pred.type}, not booleans", op.span)

    def op_Yield(self, op: ops.Yield) -> None:
        pass

    def op_Condition(self, op: ops.Condition) -> None:
        pass

    def op_Return(self, op: ops.Return) -> None:
        pass

    def op_Raise(self, op: ops.Raise) -> None:
        if self.one_result(op, 0) and not isinstance(op.site, int):
            self.problem(op.head, f"the failure site is a number, not {op.site!r}", op.span)
        barrier_follows = any(at > self.position for at in self.barriers) or any(self.loops)
        if not op.deferred and barrier_follows and (bad := self.divergent_guard(group=False)):
            self.problem(
                op.head,
                f"an immediate failure under a condition that differs between threads ({bad}), with a barrier after "
                "it or in its loop: the lane that leaves strands the block at that barrier; make the failure "
                "deferred (record it and keep reaching the barriers) or branch on a value every thread computes alike",
                op.span,
            )

    def op_LocalGet(self, op: ops.LocalGet) -> None:
        self.one_result(op)

    def op_LocalSet(self, op: ops.LocalSet) -> None:
        pass

    def op_MakeView(self, op: ops.MakeView) -> None:
        pointer = self.pointer(op, op.ptr)
        if len(op.extents) != len(op.strides):
            self.problem(op.head, f"{len(op.extents)} extents and {len(op.strides)} strides", op.span)
        if (
            pointer
            and self.one_result(op)
            and op.results[0].type != ViewType(pointer.space, pointer.dtype, len(op.extents))
        ):
            self.problem(op.head, f"yields {op.results[0].type} from {pointer} with {len(op.extents)} axes", op.span)

    def view(self, op: Op, view: Value, axes: int | None = None) -> ViewType | None:
        if not isinstance(view.type, ViewType):
            self.problem(op.head, f"{view} has type {view.type}, not a view", op.span)
            return None
        if axes is not None and axes != view.type.rank:
            self.problem(op.head, f"{axes} per-axis entries for a view of rank {view.type.rank}", op.span)
        return view.type

    def op_ViewDim(self, op: ops.ViewDim) -> None:
        view = self.view(op, op.view)
        if view and not 0 <= op.axis < view.rank:
            self.problem(op.head, f"axis {op.axis} of a view of rank {view.rank}", op.span)

    def tile_slice(self, op: ops.TileLoad | ops.TileStore) -> ViewType | None:
        rank = len(op.starts)
        view = self.view(op, op.view, rank)
        if not (len(op.extents) == len(op.squeezed) == len(op.bounds) == rank):
            self.problem(op.head, "starts, extents, squeezed and bounds name different numbers of axes", op.span)
        return view

    def op_TileLoad(self, op: ops.TileLoad) -> None:
        view = self.tile_slice(op)
        if view and self.one_result(op):
            shape = tuple(e for e, s in zip(op.extents, op.squeezed, strict=False) if not s)
            want = (view.dtype, shape)
            result = op.results[0].type
            if not isinstance(result, TileType) or (result.dtype, result.shape) != want:
                self.problem(
                    op.head, f"yields {result}, expected a tile of {view.dtype} and shape {list(shape)}", op.span
                )

    def op_TileStore(self, op: ops.TileStore) -> None:
        self.tile_slice(op)
        self.one_result(op, 0)

    def op_TileRaise(self, op: ops.TileRaise) -> None:
        self.one_result(op, 0)
        condition = op.cond.type
        if not (isinstance(condition, TileType) and _is_bool(condition)):
            self.problem(op.head, f"the condition {op.cond} is {condition}, not a tile of booleans", op.span)
            return
        for value in op.values:
            if isinstance(value.type, TileType) and value.type.shape != condition.shape:
                self.problem(
                    op.head,
                    f"the value {value} has shape {list(value.type.shape)}, not the condition's "
                    f"{list(condition.shape)}",
                    op.span,
                )

    def tile(self, op: Op, value: Value) -> TileType | None:
        if isinstance(value.type, TileType):
            return value.type
        self.problem(op.head, f"{value} has type {value.type}, not a tile", op.span)
        return None

    def op_Fill(self, op: ops.Fill) -> None:
        self.one_result(op)

    def op_Arange(self, op: ops.Arange) -> None:
        if (
            self.one_result(op)
            and isinstance(op.results[0].type, TileType)
            and not 0 <= op.axis < len(op.results[0].type.shape)
        ):
            self.problem(op.head, f"axis {op.axis} of {op.results[0].type}", op.span)

    def op_Transpose(self, op: ops.Transpose) -> None:
        tile = self.tile(op, op.x)
        if tile and sorted(op.perm) != list(range(len(tile.shape))):
            self.problem(op.head, f"{list(op.perm)} is not a permutation of the {len(tile.shape)} axes", op.span)

    def op_Broadcast(self, op: ops.Broadcast) -> None:
        tile = self.tile(op, op.x)
        if not (tile and self.one_result(op)):
            return
        result = op.results[0].type
        if not isinstance(result, TileType) or result.dtype != tile.dtype or len(result.shape) != len(tile.shape):
            self.problem(op.head, f"yields {result} from {tile}: same dtype and rank", op.span)
        elif any(a not in (1, b) for a, b in zip(tile.shape, result.shape, strict=True)):
            self.problem(
                op.head, f"{list(tile.shape)} does not stretch to {list(result.shape)}: each axis equal or 1", op.span
            )

    def op_Reshape(self, op: ops.Reshape) -> None:
        tile = self.tile(op, op.x)
        if tile and self.one_result(op) and isinstance(op.results[0].type, TileType):
            before, after = 1, 1
            for extent in tile.shape:
                before *= extent
            for extent in op.results[0].type.shape:
                after *= extent
            if before != after:
                self.problem(op.head, f"{before} elements reshaped to {after}", op.span)

    def op_Repeat(self, op: ops.Repeat) -> None:
        self.tile(op, op.x)

    def op_Pad(self, op: ops.Pad) -> None:
        self.tile(op, op.x)

    def op_Unfold(self, op: ops.Unfold) -> None:
        self.tile(op, op.x)

    def op_TileReduce(self, op: ops.TileReduce) -> None:
        tile = self.tile(op, op.x)
        if tile and not 0 <= op.axis < len(tile.shape):
            self.problem(op.head, f"axis {op.axis} of {tile}", op.span)
        if op.op is ops.CombineOp.COUNT and self.one_result(op):
            counted = op.results[0].type
            if not _is_int(counted) or (op.acc is not None and not _is_int(op.acc.type)):
                self.problem(
                    op.head,
                    f"a count of valid elements is an integer: yields {counted}"
                    + (f", accumulates onto {op.acc.type}" if op.acc is not None else ""),
                    op.span,
                )

    def op_TileScan(self, op: ops.TileScan) -> None:
        self.combine(op, op.op)
        tile = self.tile(op, op.x)
        if tile and not 0 <= op.axis < len(tile.shape):
            self.problem(op.head, f"axis {op.axis} of {tile}", op.span)

    def op_TileOnline(self, op: ops.TileOnline) -> None:
        tile = self.tile(op, op.x)
        if not tile:
            return
        if not 0 <= op.axis < len(tile.shape):
            self.problem(op.head, f"axis {op.axis} of {tile}", op.span)
            return
        if not self.one_result(op, 2):
            return
        dropped = tuple(e for a, e in enumerate(tile.shape) if a != op.axis)
        kept = tuple(1 if a == op.axis else e for a, e in enumerate(tile.shape))
        allowed = {tile.dtype if not dropped else TileType(tile.dtype, dropped), TileType(tile.dtype, kept)}
        first, second = (r.type for r in op.results)
        if first != second or first not in allowed:
            self.problem(
                op.head,
                f"yields {first} and {second}: the pair is two equal results, a scalar or a tile of {tile.dtype} with "
                f"the axis dropped {list(dropped)} or kept at extent 1 {list(kept)}",
                op.span,
            )

    def op_TileFold(self, op: ops.TileFold) -> None:
        if len(op.kinds) != len(op.xs):
            self.problem(op.head, f"{len(op.kinds)} kinds over {len(op.xs)} operands: one operand a kind", op.span)
            return
        tiles = [t for x in op.xs if (t := self.tile(op, x)) is not None]
        if len(tiles) != len(op.xs):
            return
        shape = tiles[0].shape
        if any(t.shape != shape for t in tiles) or not 1 <= len(shape) <= 3:
            self.problem(
                op.head, f"the operands share one shape of rank 1 to 3, not {[list(t.shape) for t in tiles]}", op.span
            )
            return
        if not op.axes or len(set(op.axes)) != len(op.axes) or not all(0 <= a < len(shape) for a in op.axes):
            self.problem(op.head, f"axes {list(op.axes)} are not distinct axes of {list(shape)}", op.span)
            return
        if len({*zip(op.kinds, op.xs, strict=True)}) != len(op.kinds):
            self.problem(
                op.head, "one statistic of one operand is computed once: a kind repeats for an operand", op.span
            )
        if len(op.results) != sum(kind.outputs for kind in op.kinds):
            self.problem(
                op.head,
                f"{[str(k) for k in op.kinds]} give {sum(k.outputs for k in op.kinds)} result(s), not "
                f"{len(op.results)}",
                op.span,
            )
            return
        at = 0
        for kind, tile in zip(op.kinds, tiles, strict=True):
            for position, result in enumerate(op.results[at : at + kind.outputs]):
                self.fold_result(op, kind, position, tile.dtype, result.type, shape)
            at += kind.outputs
        shaped = {isinstance(r.type, TileType) and len(r.type.shape) == len(shape) for r in op.results}
        if len(shaped) > 1:
            self.problem(op.head, "results mix dropped and kept axes: take one choice for the whole fold", op.span)

    def fold_result(
        self, op: ops.TileFold, kind: ops.FoldKind, position: int, dtype: Dtype, result: Type, shape: tuple[int, ...]
    ) -> None:
        """One result: the operand's dtype (an i32-like integer for a count and for an index), shaped by dropping the
        reduced axes (a scalar when none remain) or keeping them at extent 1."""
        indexed = kind in (ops.FoldKind.ARGMAX, ops.FoldKind.ARGMIN) and position == 1
        counted = kind is ops.FoldKind.COUNT
        got = element_of(result)
        dropped = tuple(e for a, e in enumerate(shape) if a not in op.axes)
        kept = tuple(1 if a in op.axes else e for a, e in enumerate(shape))
        right_shape = (isinstance(result, Dtype) and not dropped) or (
            isinstance(result, TileType) and result.shape in (dropped, kept) and result.shape != ()
        )
        right_dtype = got is not None and (got.is_int if indexed or counted else got == dtype)
        if kind in (ops.FoldKind.SOFTMAX, ops.FoldKind.MOMENTS) and not dtype.is_float:
            self.problem(op.head, f"{kind} folds floats, not {dtype}", op.span)
        if not (right_shape and right_dtype):
            self.problem(
                op.head,
                f"{kind} result {position} is {result}: {'an integer' if indexed or counted else str(dtype)} with the "
                f"axes {list(op.axes)} dropped {list(dropped)} or kept at extent 1 {list(kept)}",
                op.span,
            )

    def op_Dot(self, op: ops.Dot) -> None:
        acc, lhs, rhs = (self.tile(op, v) for v in (op.acc, op.lhs, op.rhs))
        if (
            acc
            and lhs
            and rhs
            and not (
                len(acc.shape) == len(lhs.shape) == len(rhs.shape) == 2
                and lhs.shape[1] == rhs.shape[0]
                and acc.shape == (lhs.shape[0], rhs.shape[1])
            )
        ):
            self.problem(
                op.head,
                f"shapes do not multiply: {list(lhs.shape)} @ {list(rhs.shape)} onto {list(acc.shape)}",
                op.span,
            )
        self.one_result(op)


_UNCHECKED: frozenset[type[Op]] = frozenset()

__all__ = [
    "COMPARISONS",
    "Function",
    "Problem",
    "VerifyError",
    "dispatches",
    "legal",
    "planned",
    "portable",
    "problems",
]
