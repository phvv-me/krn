from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from operator import is_
from types import TracebackType
from typing import TYPE_CHECKING

from ...compiler.dtypes import I32, U1, U32, Dtype
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from ...frontend.atomic import AtomicOp
from ..within import Within
from . import ops
from .ops import (
    ARITH_NAMES,
    PREDICATES,
    Attr,
    Axis,
    BarrierScope,
    CastKind,
    CollectiveScope,
    CombineOp,
    IndexKind,
    Op,
    OpArg,
    ShuffleMode,
    VoteKind,
)
from .regions import Decision, Kernel, Launch, Region, Workspace, max_id
from .types import (
    INDEX,
    FactType,
    FragRole,
    FragType,
    Level,
    PtrType,
    Space,
    TileType,
    Type,
    VecType,
    ViewType,
    element,
    with_dtype,
)
from .values import ConstValue, Ids, Provenance, Value

if TYPE_CHECKING:
    from ...compiler.contract import NumericContract
    from ...compiler.ir import Kernel as CapturedKernel
    from ...errors import Span


class RegionScope:
    """The region a `with builder.region(args)` collected, readable once the block ends."""

    __slots__ = ("_stack", "args", "ops")

    def __init__(self, stack: list[list[Op]], args: Sequence[Value]) -> None:
        self._stack, self.args, self.ops = stack, tuple(args), list[Op]()

    def __enter__(self) -> RegionScope:
        self._stack.append(self.ops)
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._stack.pop()

    @property
    def region(self) -> Region:
        return Region(self.args, tuple(self.ops))


class Loop:
    """What `for_` hands the body: the index, the carried values as the body sees them, and after the block, the
    loop's results."""

    def __init__(self, builder: Builder, index: Value, carried: tuple[Value, ...]) -> None:
        self._builder = builder
        self.index = index
        self.carried = carried
        self.results: tuple[Value, ...] = ()

    def yield_(self, *values: Value) -> None:
        self._builder.yield_(*values)


class Branch:
    """What `if_` hands the body: `with branch.then():` and `with branch.orelse():`, each ending in `branch.yield_`
    when the `if` has results. After the block, `results` holds them."""

    def __init__(self, builder: Builder) -> None:
        self._builder = builder
        self._then = Region()
        self._orelse = Region()
        self.results: tuple[Value, ...] = ()

    @contextmanager
    def then(self) -> Generator[None]:
        with self._builder.region() as scope:
            yield
        self._then = scope.region

    @contextmanager
    def orelse(self) -> Generator[None]:
        with self._builder.region() as scope:
            yield
        self._orelse = scope.region

    def yield_(self, *values: Value) -> None:
        self._builder.yield_(*values)


class Builder:
    """Appends operations to the current region of one kernel and returns the values they define."""

    def __init__(self, ids: Ids | None = None) -> None:
        self.ids = ids or Ids()
        self._stack: list[list[Op]] = [[]]
        self.span: Span | None = None
        self.notes: tuple[Attr, ...] = ()

    def value(self, type_: Type, name: str | None = None) -> Value:
        return self.ids.value(type_, name)

    def at(self, span: Span | None) -> Within[Builder, Span | None]:
        """Stamp `span` on every operation emitted inside the block."""
        return Within(self, "span", span)

    def region(self, args: Sequence[Value] = ()) -> RegionScope:
        """Collect the operations emitted inside the block into a region with arguments `args`."""
        return RegionScope(self._stack, args)

    @property
    def current(self) -> tuple[Op, ...]:
        """The operations of the region being built, so far."""
        return tuple(self._stack[-1])

    @property
    def open(self) -> list[Op]:
        """The list the region being built collects into, whose identity tells one open region from another."""
        return self._stack[-1]

    def noted(self, *notes: Attr) -> Within[Builder, tuple[Attr, ...]]:
        """Add `notes` to every operation emitted inside the block, after the ones it carries.

        They are attrs such as `("row", "reduce add i32 NV>=sm_80")`."""
        return Within(self, "notes", (*self.notes, *notes))

    def emit(self, op: Op) -> Op:
        """Append an operation built by hand, with the builder's notes and its span when it has none.

        A barrier right after an equal one orders nothing more, and is left out."""
        if isinstance(op, ops.Barrier) and self._stack[-1]:
            last = self._stack[-1][-1]
            if isinstance(last, ops.Barrier) and (last.scope, last.mask, last.attrs) == (op.scope, op.mask, op.attrs):
                return last
        if op.span is None and self.span is not None:
            op = replace(op, span=self.span)
        if self.notes:
            op = replace(op, attrs=(*op.attrs, *(n for n in self.notes if n not in op.attrs)))
        self._stack[-1].append(op)
        return op

    def _one(
        self, cls: Callable[..., Op], type_: Type, *args: OpArg, name: str | None = None, attrs: tuple[Attr, ...] = ()
    ) -> Value:
        result = self.value(type_, name)
        self.emit(cls(*args, results=(result,), span=self.span, attrs=attrs))
        return result

    def const(
        self, value: ConstValue, type_: Type, *, name: str | None = None, provenance: Provenance | None = None
    ) -> Value:
        """A constant of `type_`; a literal unless `provenance` says why else."""
        return self._one(ops.Const, type_, value, provenance or Provenance.literal(), name=name)

    def derived(self, expression: str, value: ConstValue, type_: Type, *, name: str | None = None) -> Value:
        """A constant computed from others; `expression` is the text of how (`tile / threads`)."""
        return self.const(value, type_, name=name, provenance=Provenance.derived(expression))

    def fact(self, fact: str, value: ConstValue, type_: Type | str) -> Value:
        """A target fact, such as `group_width` or `matrix_unit`; a str type names an enum (`FactType`)."""
        return self.const(
            value, FactType(type_) if isinstance(type_, str) else type_, name=fact, provenance=Provenance.target(fact)
        )

    def unary(self, op: Arith, x: Value) -> Value:
        return self._one(ops.Unary, with_dtype(x.type, U1) if op is Arith.NOT else x.type, op, x)

    def binary(
        self, op: Arith, lhs: Value, rhs: Value, *, name: str | None = None, attrs: tuple[Attr, ...] = ()
    ) -> Value:
        shape = rhs.type if isinstance(lhs.type, Dtype) else lhs.type
        type_ = with_dtype(shape, U1) if op in PREDICATES else shape
        return self._one(ops.Binary, type_, op, lhs, rhs, name=name, attrs=attrs)

    def add(self, lhs: Value, rhs: Value) -> Value:
        return self.binary(Arith.ADD, lhs, rhs)

    def sub(self, lhs: Value, rhs: Value) -> Value:
        return self.binary(Arith.SUB, lhs, rhs)

    def mul(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.MUL, lhs, rhs, name=name)

    def div(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.DIV, lhs, rhs, name=name)

    def mod(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.MOD, lhs, rhs, name=name)

    def lt(self, lhs: Value, rhs: Value) -> Value:
        return self.binary(Arith.LT, lhs, rhs)

    def eq(self, lhs: Value, rhs: Value) -> Value:
        return self.binary(Arith.EQ, lhs, rhs)

    def ceil_div(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        """`(lhs + rhs - 1) / rhs` for non-negative integers, written as three operations."""
        one = self.const(1, rhs.type)
        return self.div(self.add(lhs, self.sub(rhs, one)), rhs, name=name)

    def math(self, fn: Fn, *args: Value) -> Value:
        return self._one(ops.Math, args[0].type, fn, args)

    def select(self, cond: Value, then: Value, other: Value) -> Value:
        return self._one(ops.Select, then.type, cond, then, other)

    def cast(self, x: Value, type_: Type, kind: CastKind = CastKind.CONVERT, *, name: str | None = None) -> Value:
        return self._one(ops.Cast, type_, x, kind, name=name)

    def pack(self, values: Sequence[Value]) -> Value:
        return self._one(ops.Pack, VecType(len(values), element(values[0].type)), tuple(values))

    def extract(self, x: Value, lane: int) -> Value:
        return self._one(ops.Extract, element(x.type), x, lane)

    def index(self, kind: IndexKind, axis: Axis = Axis.X, type_: Type = INDEX, *, name: str | None = None) -> Value:
        return self._one(ops.Index, type_, kind, axis, name=name)

    def load(self, ptr: Value, index: Value, width: int = 1, *, align: int = 0) -> Value:
        """`ptr[index]`; `width` above 1 loads that many consecutive elements as a vector.

        It starts on a multiple of `align` bytes when that is given."""
        dtype = element(ptr.type)
        result = self.value(dtype if width == 1 else VecType(width, dtype))
        self.emit(ops.Load(ptr, index, results=(result,), attrs=(("align", align),) if align else ()))
        return result

    def store(self, ptr: Value, index: Value, value: Value) -> None:
        self.emit(ops.Store(ptr, index, value))

    def ptr_add(self, ptr: Value, offset: Value) -> Value:
        return self._one(ops.PtrAdd, ptr.type, ptr, offset)

    def alloc_shared(self, dtype: Dtype, count: int, *, name: str | None = None) -> Value:
        return self._one(ops.AllocShared, PtrType(Space.SHARED, dtype), dtype, count, name=name)

    def alloc_local(self, dtype: Dtype, count: int, *, name: str | None = None) -> Value:
        return self._one(ops.AllocLocal, PtrType(Space.LOCAL, dtype), dtype, count, name=name)

    def barrier(self, scope: BarrierScope = BarrierScope.BLOCK, mask: Value | None = None) -> None:
        self.emit(ops.Barrier(scope, mask))

    def atomic(
        self,
        op: AtomicOp,
        ptr: Value,
        index: Value,
        value: Value,
    ) -> Value:
        return self._one(ops.Atomic, value.type, op, ptr, index, value)

    def reduce(
        self,
        op: CombineOp,
        x: Value,
        scope: CollectiveScope = CollectiveScope.GROUP,
    ) -> Value:
        return self._one(ops.Reduce, x.type, op, x, scope)

    def scan(
        self,
        op: CombineOp,
        x: Value,
        scope: CollectiveScope = CollectiveScope.GROUP,
        *,
        exclusive: bool = False,
        identity: Value | None = None,
        width: int | None = None,
        name: str | None = None,
    ) -> Value:
        return self._one(ops.Scan, x.type, op, x, scope, exclusive, identity, width, name=name)

    def shuffle(
        self,
        mode: ShuffleMode,
        x: Value,
        lane: Value,
        width: int | None = None,
        *,
        name: str | None = None,
    ) -> Value:
        return self._one(ops.Shuffle, x.type, mode, x, lane, width, name=name)

    def ballot(self, pred: Value) -> Value:
        return self._one(ops.Ballot, U32, pred)

    def vote(
        self, kind: VoteKind, pred: Value, scope: CollectiveScope = CollectiveScope.GROUP, *, name: str | None = None
    ) -> Value:
        return self._one(ops.Vote, U32 if kind is VoteKind.COUNT else U1, kind, pred, scope, name=name)

    def frag_zero(self, role: FragRole, rows: int, cols: int, dtype: Dtype) -> Value:
        return self._one(ops.FragZero, FragType(role, rows, cols, dtype))

    def frag_load(
        self,
        ptr: Value,
        offset: Value,
        stride: Value,
        role: FragRole,
        rows: int,
        cols: int,
        extents: tuple[Value, ...] = (),
    ) -> Value:
        space = ptr.type.space if isinstance(ptr.type, PtrType) else None
        kind = FragType(role, rows, cols, element(ptr.type), space)
        return self._one(ops.FragLoad, kind, ptr, offset, stride, extents)

    def frag_scale(self, frag: Value, ptr: Value, offset: Value, stride: Value) -> Value:
        return self._one(ops.FragScale, frag.type, frag, ptr, offset, stride)

    def frag_store(self, frag: Value, ptr: Value, offset: Value, stride: Value) -> None:
        self.emit(ops.FragStore(frag, ptr, offset, stride))

    def mma(self, a: Value, b: Value, c: Value, sa: Value | None = None, sb: Value | None = None) -> Value:
        return self._one(ops.Mma, c.type, a, b, c, sa, sb)

    def intrinsic(self, name: str, args: Sequence[Value], type_: Type) -> Value:
        return self._one(ops.Intrinsic, type_, name, tuple(args))

    def yield_(self, *values: Value) -> None:
        self.emit(ops.Yield(values))

    def raise_(self, site: int, *values: Value, deferred: bool = False) -> None:
        """The lane fails at `site` and runs no further, so end an `if`'s then region with it.

        deferred: it records the failure and keeps reaching later barriers with its effects suppressed."""
        self.emit(ops.Raise(site, values, deferred))

    @contextmanager
    def for_(
        self,
        level: Level,
        start: Value,
        stop: Value,
        step: Value | None = None,
        *,
        inits: Sequence[Value] = (),
        name: str = "i",
        notes: tuple[Attr, ...] = (),
    ) -> Generator[Loop]:
        """A loop whose index is `start`'s type; `notes` go to the loop alone.

        Inside the block, `loop.index` and `loop.carried` are defined; end it with `loop.yield_(...)` when it carries
        values."""
        step = step if step is not None else self.const(1, start.type)
        index = self.value(start.type, name)
        carried = tuple(self.value(v.type, v.name) for v in inits)
        loop = Loop(self, index, carried)
        with self.region((index, *carried)) as scope:
            yield loop
        loop.results = tuple(self.value(v.type, v.name) for v in inits)
        self.emit(ops.For(level, start, stop, step, tuple(inits), scope.region, results=loop.results, attrs=notes))

    @contextmanager
    def if_(self, cond: Value, result_types: Sequence[Type] = ()) -> Generator[Branch]:
        """A branch; fill `branch.then()` and, when it has results or an else part, `branch.orelse()`."""
        branch = Branch(self)
        yield branch
        branch.results = tuple(self.value(t) for t in result_types)
        self.emit(ops.If(cond, branch._then, branch._orelse, results=branch.results))

    def local_get(self, name: str, type_: Type) -> Value:
        return self._one(ops.LocalGet, type_, name, name=name)

    def local_set(self, name: str, value: Value) -> None:
        self.emit(ops.LocalSet(name, value))

    def make_view(
        self, ptr: Value, extents: Sequence[Value], strides: Sequence[Value], offset: Value, *, name: str | None = None
    ) -> Value:
        pointer = ptr.type
        assert isinstance(pointer, PtrType), f"a view is built over a pointer, not {pointer}"
        return self._one(
            ops.MakeView,
            ViewType(pointer.space, pointer.dtype, len(extents)),
            ptr,
            tuple(extents),
            tuple(strides),
            offset,
            name=name,
        )

    def tile_load(
        self,
        view: Value,
        starts: Sequence[Value],
        extents: Sequence[int],
        squeezed: Sequence[bool] | None = None,
        bounds: Sequence[Value | None] | None = None,
        *,
        ahead: bool = False,
    ) -> Value:
        """A tile read; `ahead` marks one issued where it is written and kept in registers until read."""
        squeezed = tuple(squeezed or (False,) * len(extents))
        shape = tuple(e for e, s in zip(extents, squeezed, strict=True) if not s)
        bounds = tuple(bounds or (None,) * len(extents))
        return self._one(
            partial(ops.TileLoad, attrs=(("ahead", True),)) if ahead else ops.TileLoad,
            TileType(element(view.type), shape),
            view,
            tuple(starts),
            tuple(extents),
            squeezed,
            bounds,
        )

    def tile_store(
        self,
        view: Value,
        starts: Sequence[Value],
        extents: Sequence[int],
        value: Value,
        squeezed: Sequence[bool] | None = None,
        bounds: Sequence[Value | None] | None = None,
    ) -> None:
        squeezed = tuple(squeezed or (False,) * len(extents))
        bounds = tuple(bounds or (None,) * len(extents))
        self.emit(ops.TileStore(view, tuple(starts), tuple(extents), squeezed, bounds, value))

    def fill(self, value: Value, shape: Sequence[int]) -> Value:
        return self._one(ops.Fill, TileType(element(value.type), tuple(shape)), value)

    def arange(
        self,
        axis: int,
        shape: Sequence[int],
        dtype: Dtype = I32,
    ) -> Value:
        return self._one(ops.Arange, TileType(dtype, tuple(shape)), axis)

    def transpose(self, x: Value, perm: Sequence[int]) -> Value:
        tile = x.type
        assert isinstance(tile, TileType)
        return self._one(ops.Transpose, TileType(tile.dtype, tuple(tile.shape[a] for a in perm)), x, tuple(perm))

    def broadcast(self, x: Value, shape: Sequence[int]) -> Value:
        return self._one(ops.Broadcast, TileType(element(x.type), tuple(shape)), x)

    def reshape(self, x: Value, shape: Sequence[int]) -> Value:
        return self._one(ops.Reshape, TileType(element(x.type), tuple(shape)), x)

    def tile_reduce(
        self,
        op: CombineOp,
        x: Value,
        axes: Sequence[int],
    ) -> Value:
        tile = x.type
        assert isinstance(tile, TileType)
        shape = tuple(extent for axis, extent in enumerate(tile.shape) if axis not in axes)
        dtype = I32 if op is CombineOp.COUNT else tile.dtype
        kind = TileType(dtype, shape) if shape else dtype
        return self._one(ops.TileReduce, kind, op, x, tuple(axes))

    def dot(self, acc: Value, lhs: Value, rhs: Value) -> Value:
        return self._one(ops.Dot, acc.type, acc, lhs, rhs)


class KernelBuilder(Builder):
    """A builder that also owns the kernel's parameters, launch and decisions."""

    def __init__(
        self,
        name: str,
        *,
        target: str | None = None,
        contract: NumericContract | None = None,
        origin: CapturedKernel | None = None,
        ids: Ids | None = None,
    ) -> None:
        super().__init__(ids)
        self.name = name
        self.target = target
        self.contract = contract
        self.origin = origin
        self._params: list[Value] = []
        self._launch: Launch | None = None
        self._decisions: list[Decision] = []

    def param(self, name: str, type_: Type) -> Value:
        """The next parameter in launch-ABI order."""
        parameter = self.value(type_, name)
        self._params.append(parameter)
        return parameter

    def set_launch(self, grid: Sequence[Value], block: Sequence[Value]) -> None:
        """The grid and block extents: values already defined in the top-level region."""
        self._launch = Launch(tuple(grid), tuple(block))

    def decide(self, pass_name: str, what: str, why: str, span: Span | None = None, *, value: str = "") -> None:
        self._decisions.append(Decision(pass_name, what, why, span, value))

    def finish(self) -> Kernel:
        assert self._launch is not None, f"kernel {self.name} has no launch: call set_launch before finish"
        assert len(self._stack) == 1, f"kernel {self.name} is finished inside an open region"
        return Kernel(
            name=self.name,
            params=tuple(self._params),
            launch=self._launch,
            body=Region((), tuple(self._stack[0])),
            target=self.target,
            contract=self.contract,
            decisions=tuple(self._decisions),
            origin=self.origin,
        )


class Rewriter:
    """Rebuilds a kernel operation by operation. A pass subclasses it:"""

    builder: Builder
    kernel: Kernel
    env: dict[Value, Value]

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel = kernel
        self.env = {}
        self.builder = Builder(Ids(max_id(kernel) + 1))
        body = self.rewrite_region(kernel.body)
        launch = Launch(tuple(map(self.lookup, kernel.launch.grid)), tuple(map(self.lookup, kernel.launch.block)))
        workspaces = tuple(Workspace(self.lookup(w.ptr), self.lookup(w.count)) for w in kernel.workspaces)
        return replace(
            kernel,
            params=tuple(map(self.lookup, kernel.params)),
            launch=launch,
            body=body,
            workspaces=workspaces,
        )

    def lookup(self, value: Value) -> Value:
        return self.env.get(value, value)

    def bind(self, old: Value, new: Value) -> None:
        self.env[old] = new

    def fresh(self, value: Value, type_: Type | None = None) -> Value:
        """A new value like `value`, optionally of another type."""
        return self.builder.value(value.type if type_ is None else type_, value.name)

    def renewed(self, olds: Sequence[Value], likes: Sequence[Value] | None = None) -> tuple[Value, ...]:
        """New values bound in place of `olds`, each of the type of its own among `likes` where given."""
        made = tuple(self.fresh(old, like.type) for old, like in zip(olds, likes or olds, strict=True))
        self.env.update(zip(olds, made, strict=True))
        return made

    def rewrite_region(self, region: Region, args: Sequence[Value] | None = None) -> Region:
        with self.builder.region(region.args if args is None else args) as scope:
            for op in region.ops:
                self.visit(op)
        if args is None and len(scope.ops) == len(region.ops) and all(map(is_, scope.ops, region.ops, strict=True)):
            return region
        return scope.region

    def visit(self, op: Op) -> None:
        getattr(self, f"visit_{type(op).__name__}", self.copy)(op)

    def copy(self, op: Op) -> None:
        """Emit `op` over the new values and regions, itself where none of them is new."""
        if not self.env.keys().isdisjoint(op.operands()):
            op = op.map_operands(self.lookup)
        self.builder.emit(op.map_regions(self.rewrite_region))


__all__ = [
    "ARITH_NAMES",
    "Branch",
    "Builder",
    "KernelBuilder",
    "Loop",
    "Rewriter",
]
