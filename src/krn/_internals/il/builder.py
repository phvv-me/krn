"""Building IL, and rebuilding it.

`Builder` appends operations to the current region and returns the value each defines, inferring the result's type
(`load` reads it from the pointer, `lt` makes booleans, `binary` keeps the operands'). Regions are context managers:

    b = KernelBuilder("axpy", Stage.PLANNED)
    x, n = b.param("x", PtrType(Space.GLOBAL, F32)), b.param("n", I32)
    ...
    with b.for_(Level.ELEMENTS, lo, hi, inits=(acc,)) as loop:
        acc2 = b.add(loop.carried[0], b.load(x, loop.index))
        loop.yield_(acc2)
    total = loop.results[0]

`Rewriter` rebuilds a kernel operation by operation: a pass subclasses it and writes one `visit_<Class>` method per
operation it changes. Everything else is copied with its operands renamed through what the pass has bound.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from ...compiler.dtypes import I32, I64, U1, U32, Dtype
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from ...frontend.atomic import AtomicOp, MemoryScope
from ..dataclass import node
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
    MatchKind,
    Op,
    OpArg,
    ShuffleMode,
    VoteKind,
)
from .regions import Decision, Function, Inline, Kernel, Launch, Region, Workspace, max_id
from .types import (
    INDEX,
    FactType,
    FragRole,
    FragType,
    Level,
    PtrType,
    Space,
    Stage,
    TileLayout,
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


@node
class RegionScope:
    """The region a `with builder.region(args)` collected, readable once the block ends."""

    args: tuple[Value, ...]
    ops: list[Op]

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


class Loop2:
    """What `while_` hands the body: `with w.cond() as carried:` ending in `w.condition(pred, *values)`, then
    `with w.body() as carried:` ending in `w.yield_(*values)`. After the block, `results` holds the final values."""

    def __init__(self, builder: Builder, inits: tuple[Value, ...]) -> None:
        self._builder = builder
        self._inits = inits
        self._cond = Region()
        self._body = Region()
        self.results: tuple[Value, ...] = ()

    @contextmanager
    def cond(self) -> Generator[tuple[Value, ...]]:
        args = tuple(self._builder.value(v.type, v.name) for v in self._inits)
        with self._builder.region(args) as scope:
            yield args
        self._cond = scope.region

    @contextmanager
    def body(self) -> Generator[tuple[Value, ...]]:
        args = tuple(self._builder.value(v.type, v.name) for v in self._inits)
        with self._builder.region(args) as scope:
            yield args
        self._body = scope.region

    def condition(self, pred: Value, *values: Value) -> None:
        self._builder.emit(ops.Condition(pred, values))

    def yield_(self, *values: Value) -> None:
        self._builder.yield_(*values)


class Builder:
    """Appends operations to the current region of one kernel and returns the values they define."""

    def __init__(self, ids: Ids | None = None) -> None:
        self.ids = ids or Ids()
        self._stack: list[list[Op]] = [[]]
        self.span: Span | None = None  # stamped on every operation emitted without its own
        self.notes: tuple[Attr, ...] = ()  # appended to the attrs of every operation emitted, as ("row", "...")

    # values and regions

    def value(self, type_: Type, name: str | None = None) -> Value:
        return self.ids.value(type_, name)

    @contextmanager
    def at(self, span: Span | None) -> Generator[None]:
        """Stamp `span` on every operation emitted inside the block."""
        saved, self.span = self.span, span
        try:
            yield
        finally:
            self.span = saved

    @contextmanager
    def region(self, args: Sequence[Value] = ()) -> Generator[RegionScope]:
        """Collect the operations emitted inside the block into a region with arguments `args`."""
        scope = RegionScope(tuple(args), [])
        self._stack.append(scope.ops)
        try:
            yield scope
        finally:
            self._stack.pop()

    @property
    def current(self) -> tuple[Op, ...]:
        """The operations of the region being built, so far."""
        return tuple(self._stack[-1])

    @contextmanager
    def noted(self, *notes: Attr) -> Generator[None]:
        """Add `notes` (attrs such as `("row", "reduce add i32 NV>=sm_80")`) to every operation emitted inside the
        block, after the ones it carries."""
        saved, self.notes = self.notes, (*self.notes, *notes)
        try:
            yield
        finally:
            self.notes = saved

    def emit(self, op: Op) -> Op:
        """Append an operation built by hand; it takes the builder's span when it has none, and the builder's notes."""
        if op.span is None and self.span is not None:
            op = replace(op, span=self.span)
        if self.notes:
            op = replace(op, attrs=(*op.attrs, *(n for n in self.notes if n not in op.attrs)))
        self._stack[-1].append(op)
        return op

    def _one(self, cls: Callable[..., Op], type_: Type, *args: OpArg, name: str | None = None) -> Value:
        result = self.value(type_, name)
        self.emit(cls(*args, results=(result,)))
        return result

    # constants

    def const(
        self, value: ConstValue, type_: Type, *, name: str | None = None, provenance: Provenance | None = None
    ) -> Value:
        """A constant of `type_`; a literal unless `provenance` says why else."""
        return self._one(ops.Const, type_, value, provenance or Provenance.literal(), name=name)

    def argument(self, name: str, value: ConstValue, type_: Type) -> Value:
        """An entry argument fixed by the specialization."""
        return self.const(value, type_, name=name, provenance=Provenance.argument(name))

    def derived(self, expression: str, value: ConstValue, type_: Type, *, name: str | None = None) -> Value:
        """A constant computed from others; `expression` is the text of how (`tile / threads`)."""
        return self.const(value, type_, name=name, provenance=Provenance.derived(expression))

    def fact(self, fact: str, value: ConstValue, type_: Type | str) -> Value:
        """A target fact (`group_width`, `shared_bytes`, `matrix_unit`); a str type names an enum (`FactType`)."""
        return self.const(
            value, FactType(type_) if isinstance(type_, str) else type_, name=fact, provenance=Provenance.target(fact)
        )

    # scalar arithmetic

    def unary(self, op: Arith, x: Value, *, name: str | None = None) -> Value:
        return self._one(ops.Unary, with_dtype(x.type, U1) if op is Arith.NOT else x.type, op, x, name=name)

    def binary(self, op: Arith, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        shape = rhs.type if isinstance(lhs.type, Dtype) else lhs.type
        type_ = with_dtype(shape, U1) if op in PREDICATES else shape
        return self._one(ops.Binary, type_, op, lhs, rhs, name=name)

    def add(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.ADD, lhs, rhs, name=name)

    def sub(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.SUB, lhs, rhs, name=name)

    def mul(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.MUL, lhs, rhs, name=name)

    def div(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.DIV, lhs, rhs, name=name)

    def mod(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.MOD, lhs, rhs, name=name)

    def lt(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.LT, lhs, rhs, name=name)

    def eq(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self.binary(Arith.EQ, lhs, rhs, name=name)

    def ceil_div(self, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        """`(lhs + rhs - 1) / rhs` for non-negative integers, written as three operations."""
        one = self.const(1, rhs.type)
        return self.div(self.add(lhs, self.sub(rhs, one)), rhs, name=name)

    def math(self, fn: Fn, *args: Value, name: str | None = None) -> Value:
        return self._one(ops.Math, args[0].type, fn, args, name=name)

    def select(self, cond: Value, then: Value, other: Value, *, name: str | None = None) -> Value:
        return self._one(ops.Select, then.type, cond, then, other, name=name)

    def cast(self, x: Value, type_: Type, kind: CastKind = CastKind.CONVERT, *, name: str | None = None) -> Value:
        return self._one(ops.Cast, type_, x, kind, name=name)

    def pack(self, values: Sequence[Value], *, name: str | None = None) -> Value:
        return self._one(ops.Pack, VecType(len(values), element(values[0].type)), tuple(values), name=name)

    def extract(self, x: Value, lane: int, *, name: str | None = None) -> Value:
        return self._one(ops.Extract, element(x.type), x, lane, name=name)

    def insert(self, x: Value, value: Value, lane: int, *, name: str | None = None) -> Value:
        return self._one(ops.Insert, x.type, x, value, lane, name=name)

    def index(self, kind: IndexKind, axis: Axis = Axis.X, type_: Type = INDEX, *, name: str | None = None) -> Value:
        return self._one(ops.Index, type_, kind, axis, name=name)

    # memory

    def load(self, ptr: Value, index: Value, width: int = 1, *, name: str | None = None) -> Value:
        """`ptr[index]`; `width` above 1 loads that many consecutive elements as a vector."""
        dtype = element(ptr.type)
        return self._one(ops.Load, dtype if width == 1 else VecType(width, dtype), ptr, index, name=name)

    def store(self, ptr: Value, index: Value, value: Value) -> None:
        self.emit(ops.Store(ptr, index, value))

    def ptr_add(self, ptr: Value, offset: Value, *, name: str | None = None) -> Value:
        return self._one(ops.PtrAdd, ptr.type, ptr, offset, name=name)

    def alloc_shared(self, dtype: Dtype, count: int, *, name: str | None = None) -> Value:
        return self._one(ops.AllocShared, PtrType(Space.SHARED, dtype), dtype, count, name=name)

    def alloc_local(self, dtype: Dtype, count: int, *, name: str | None = None) -> Value:
        return self._one(ops.AllocLocal, PtrType(Space.LOCAL, dtype), dtype, count, name=name)

    def barrier(self, scope: BarrierScope = BarrierScope.BLOCK) -> None:
        self.emit(ops.Barrier(scope))

    def atomic(
        self,
        op: AtomicOp,
        ptr: Value,
        index: Value,
        value: Value,
        *,
        compare: Value | None = None,
        scope: MemoryScope = MemoryScope.DEVICE,
        name: str | None = None,
    ) -> Value:
        return self._one(ops.Atomic, value.type, op, ptr, index, value, compare, scope, name=name)

    # collectives

    def reduce(
        self,
        op: CombineOp,
        x: Value,
        scope: CollectiveScope = CollectiveScope.GROUP,
        width: int | None = None,
        *,
        name: str | None = None,
    ) -> Value:
        result = self.value(x.type, name)
        self.emit(ops.Reduce.of(op, x, scope, width, results=(result,)))
        return result

    def reduce_many(
        self,
        kinds: Sequence[ops.FoldKind],
        xs: Sequence[Value],
        scope: CollectiveScope = CollectiveScope.GROUP,
        width: int | None = None,
    ) -> tuple[Value, ...]:
        """Merge the states `xs` (`sum(kind.inputs)` of them, in the order of `kinds`) in one tree: the merged states
        come back, one per value, of the same types."""
        results = tuple(self.value(x.type, x.name) for x in xs)
        self.emit(ops.Reduce(tuple(kinds), tuple(xs), scope, width, results=results))
        return results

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
        self, mode: ShuffleMode, x: Value, lane: Value, width: int | None = None, *, name: str | None = None
    ) -> Value:
        return self._one(ops.Shuffle, x.type, mode, x, lane, width, name=name)

    def ballot(
        self, pred: Value, scope: CollectiveScope = CollectiveScope.GROUP, type_: Type = U32, *, name: str | None = None
    ) -> Value:
        return self._one(ops.Ballot, type_, pred, scope, name=name)

    def vote(
        self, kind: VoteKind, pred: Value, scope: CollectiveScope = CollectiveScope.GROUP, *, name: str | None = None
    ) -> Value:
        return self._one(ops.Vote, U32 if kind is VoteKind.COUNT else U1, kind, pred, scope, name=name)

    def match(self, kind: MatchKind, x: Value, *, name: str | None = None) -> Value:
        return self._one(ops.Match, U32 if kind is MatchKind.ANY else U1, kind, x, name=name)

    # matrix fragments

    def frag_zero(self, role: FragRole, rows: int, cols: int, dtype: Dtype, *, name: str | None = None) -> Value:
        return self._one(ops.FragZero, FragType(role, rows, cols, dtype), name=name)

    def frag_load(
        self, ptr: Value, offset: Value, stride: Value, role: FragRole, rows: int, cols: int, *, name: str | None = None
    ) -> Value:
        return self._one(ops.FragLoad, FragType(role, rows, cols, element(ptr.type)), ptr, offset, stride, name=name)

    def frag_store(self, frag: Value, ptr: Value, offset: Value, stride: Value) -> None:
        self.emit(ops.FragStore(frag, ptr, offset, stride))

    def mma(self, a: Value, b: Value, c: Value, *, name: str | None = None) -> Value:
        return self._one(ops.Mma, c.type, a, b, c, name=name)

    # calls

    def call(self, callee: str, args: Sequence[Value], result_types: Sequence[Type] = ()) -> tuple[Value, ...]:
        results = tuple(self.value(t) for t in result_types)
        self.emit(ops.Call(callee, tuple(args), results=results))
        return results

    def intrinsic(self, name: str, args: Sequence[Value], type_: Type, *, result_name: str | None = None) -> Value:
        return self._one(ops.Intrinsic, type_, name, tuple(args), name=result_name)

    # terminators

    def yield_(self, *values: Value) -> None:
        self.emit(ops.Yield(values))

    def return_(self, *values: Value) -> None:
        self.emit(ops.Return(values))

    def raise_(self, site: int, *values: Value, deferred: bool = False) -> None:
        """The lane fails at `site`. Immediate (the default): it runs no further, so end an `if`'s then region with it.
        `deferred`: it records the failure and keeps reaching later barriers with its effects suppressed."""
        self.emit(ops.Raise(site, values, deferred))

    # structured control flow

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
    ) -> Generator[Loop]:
        """A loop whose index is `start`'s type. Inside the block, `loop.index` and `loop.carried` are defined; end it
        with `loop.yield_(...)` when it carries values."""
        step = step if step is not None else self.const(1, start.type)
        index = self.value(start.type, name)
        carried = tuple(self.value(v.type, v.name) for v in inits)
        loop = Loop(self, index, carried)
        with self.region((index, *carried)) as scope:
            yield loop
        loop.results = tuple(self.value(v.type, v.name) for v in inits)
        self.emit(ops.For(level, start, stop, step, tuple(inits), scope.region, results=loop.results))

    @contextmanager
    def if_(self, cond: Value, result_types: Sequence[Type] = ()) -> Generator[Branch]:
        """A branch; fill `branch.then()` and, when it has results or an else part, `branch.orelse()`."""
        branch = Branch(self)
        yield branch
        branch.results = tuple(self.value(t) for t in result_types)
        self.emit(ops.If(cond, branch._then, branch._orelse, results=branch.results))

    @contextmanager
    def while_(self, inits: Sequence[Value] = ()) -> Generator[Loop2]:
        loop = Loop2(self, tuple(inits))
        yield loop
        loop.results = tuple(self.value(v.type, v.name) for v in inits)
        self.emit(ops.While(tuple(inits), loop._cond, loop._body, results=loop.results))

    # portable: locals, views, tiles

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

    def view_dim(self, view: Value, axis: int, type_: Type = I64, *, name: str | None = None) -> Value:
        return self._one(ops.ViewDim, type_, view, axis, name=name)

    def tile_load(
        self,
        view: Value,
        starts: Sequence[Value],
        extents: Sequence[int],
        squeezed: Sequence[bool] | None = None,
        bounds: Sequence[Value | None] | None = None,
        *,
        layout: TileLayout = TileLayout.CYCLIC,
        name: str | None = None,
    ) -> Value:
        squeezed = tuple(squeezed or (False,) * len(extents))
        shape = tuple(e for e, s in zip(extents, squeezed, strict=True) if not s)
        bounds = tuple(bounds or (None,) * len(extents))
        return self._one(
            ops.TileLoad,
            TileType(element(view.type), shape, layout),
            view,
            tuple(starts),
            tuple(extents),
            squeezed,
            bounds,
            name=name,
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

    def tile_raise(self, site: int, cond: Value, *values: Value, deferred: bool = False) -> None:
        """Each element of the boolean tile `cond` that is true fails at `site`; the others go on."""
        self.emit(ops.TileRaise(site, cond, values, deferred))

    def tile_online(self, kind: ops.OnlineKind, x: Value, axis: int, *, keepdims: bool = False) -> tuple[Value, Value]:
        """The pair of `kind` over `axis` of the tile `x`, folded in one pass: a scalar of its dtype per result, or a
        tile with the axis dropped (extent 1 on it with `keepdims`)."""
        tile = x.type
        assert isinstance(tile, TileType)
        shape = tuple(1 if a == axis else e for a, e in enumerate(tile.shape) if keepdims or a != axis)
        type_ = TileType(tile.dtype, shape) if shape else tile.dtype
        first, second = self.value(type_), self.value(type_)
        self.emit(ops.TileOnline(kind, x, axis, results=(first, second)))
        return first, second

    def tile_fold(
        self,
        kinds: Sequence[ops.FoldKind],
        xs: Sequence[Value],
        axes: Sequence[int],
        *,
        keepdims: bool = False,
        index: Dtype = I64,
    ) -> tuple[Value, ...]:
        """The statistics `kinds[k]` of the operand tile `xs[k]` over `axes`, in one pass: the results in the order of
        `kinds` (one for a scalar kind, two for SOFTMAX, MOMENTS, ARGMAX and ARGMIN), each a scalar of its operand's
        dtype, or a tile with the axes dropped (kept at extent 1 with `keepdims`). A COUNT is an i32; an index has the
        dtype `index`."""
        results: list[Value] = []
        for kind, x in zip(kinds, xs, strict=True):
            tile = x.type
            assert isinstance(tile, TileType)
            shape = tuple(1 if a in axes else e for a, e in enumerate(tile.shape) if keepdims or a not in axes)
            if kind in (ops.FoldKind.ARGMAX, ops.FoldKind.ARGMIN):
                dtypes = (tile.dtype, index)
            else:
                dtypes = (I32,) if kind is ops.FoldKind.COUNT else (tile.dtype,) * kind.outputs
            results.extend(self.value(TileType(dtype, shape) if shape else dtype) for dtype in dtypes)
        self.emit(ops.TileFold(tuple(kinds), tuple(xs), tuple(axes), results=tuple(results)))
        return tuple(results)

    def fill(self, value: Value, shape: Sequence[int], *, name: str | None = None) -> Value:
        return self._one(ops.Fill, TileType(element(value.type), tuple(shape)), value, name=name)

    def arange(
        self,
        axis: int,
        shape: Sequence[int],
        start: Value | None = None,
        dtype: Dtype = I32,
        *,
        name: str | None = None,
    ) -> Value:
        return self._one(ops.Arange, TileType(dtype, tuple(shape)), axis, start, name=name)

    def transpose(self, x: Value, perm: Sequence[int], *, name: str | None = None) -> Value:
        tile = x.type
        assert isinstance(tile, TileType)
        return self._one(
            ops.Transpose, TileType(tile.dtype, tuple(tile.shape[a] for a in perm)), x, tuple(perm), name=name
        )

    def broadcast(self, x: Value, shape: Sequence[int], *, name: str | None = None) -> Value:
        return self._one(ops.Broadcast, TileType(element(x.type), tuple(shape)), x, name=name)

    def reshape(self, x: Value, shape: Sequence[int], *, name: str | None = None) -> Value:
        return self._one(ops.Reshape, TileType(element(x.type), tuple(shape)), x, name=name)

    def tile_scan(
        self,
        op: CombineOp,
        x: Value,
        axis: int,
        *,
        exclusive: bool = False,
        reverse: bool = False,
        name: str | None = None,
    ) -> Value:
        return self._one(ops.TileScan, x.type, op, x, axis, exclusive, reverse, name=name)

    def flip(self, x: Value, axis: int, *, name: str | None = None) -> Value:
        return self._one(ops.Flip, x.type, x, axis, name=name)

    def tile_reduce(
        self,
        op: CombineOp,
        x: Value,
        axis: int,
        *,
        keepdims: bool = False,
        acc: Value | None = None,
        name: str | None = None,
    ) -> Value:
        tile = x.type
        assert isinstance(tile, TileType)
        shape = (
            tuple(1 if a == axis else e for a, e in enumerate(tile.shape))
            if keepdims
            else tuple(e for a, e in enumerate(tile.shape) if a != axis)
        )
        dtype = I32 if op is CombineOp.COUNT else tile.dtype
        return self._one(
            ops.TileReduce, TileType(dtype, shape) if shape else dtype, op, x, axis, keepdims, acc, name=name
        )

    def dot(self, acc: Value, lhs: Value, rhs: Value, *, name: str | None = None) -> Value:
        return self._one(ops.Dot, acc.type, acc, lhs, rhs, name=name)


class KernelBuilder(Builder):
    """A builder that also owns the kernel's parameters, launch, functions and decisions."""

    def __init__(
        self,
        name: str,
        stage: Stage = Stage.PORTABLE,
        *,
        target: str | None = None,
        contract: NumericContract | None = None,
        origin: CapturedKernel | None = None,
        dynamic_shared: int = 0,
        ids: Ids | None = None,
    ) -> None:
        super().__init__(ids)
        self.name = name
        self.stage = stage
        self.target = target
        self.contract = contract
        self.origin = origin
        self.dynamic_shared = dynamic_shared
        self._params: list[Value] = []
        self._launch: Launch | None = None
        self._functions: list[Function] = []
        self._decisions: list[Decision] = []
        self._workspaces: list[Workspace] = []

    def param(self, name: str, type_: Type) -> Value:
        """The next parameter in launch-ABI order."""
        parameter = self.value(type_, name)
        self._params.append(parameter)
        return parameter

    def set_launch(self, grid: Sequence[Value], block: Sequence[Value]) -> None:
        """The grid and block extents: values already defined in the top-level region."""
        self._launch = Launch(tuple(grid), tuple(block))

    @contextmanager
    def function(
        self, name: str, params: Sequence[tuple[str, Type]], results: Sequence[Type] = (), inline: Inline = Inline.AUTO
    ) -> Generator[tuple[Value, ...]]:
        """An IL function; the block yields its parameters and ends in `return_`. Open it at the top level."""
        values = tuple(self.value(t, n) for n, t in params)
        with self.region(values) as scope:
            yield values
        self._functions.append(Function(name, values, tuple(results), Region((), scope.region.ops), inline))

    def workspace(self, name: str, dtype: Dtype, count: Value) -> Value:
        """Global scratch of `count` elements (a value defined in the top-level region, from the grid and the
        arguments), allocated by the launcher and shared by the launches a grid barrier splits the kernel into."""
        pointer = self.value(PtrType(Space.GLOBAL, dtype), name)
        self._workspaces.append(Workspace(pointer, count))
        return pointer

    def decide(self, pass_name: str, what: str, why: str, span: Span | None = None, *, value: str = "") -> None:
        self._decisions.append(Decision(pass_name, what, why, span, value))

    def finish(self) -> Kernel:
        assert self._launch is not None, f"kernel {self.name} has no launch: call set_launch before finish"
        assert len(self._stack) == 1, f"kernel {self.name} is finished inside an open region"
        return Kernel(
            name=self.name,
            stage=self.stage,
            params=tuple(self._params),
            launch=self._launch,
            body=Region((), tuple(self._stack[0])),
            functions=tuple(self._functions),
            target=self.target,
            contract=self.contract,
            decisions=tuple(self._decisions),
            workspaces=tuple(self._workspaces),
            origin=self.origin,
            dynamic_shared=self.dynamic_shared,
        )


class Rewriter:
    """Rebuilds a kernel operation by operation. A pass subclasses it:

        class Fold(Rewriter):
            def visit_Binary(self, op: Binary) -> None:
                ...                       # emit with self.builder, then self.bind(op.results[0], new_value)

    `visit` dispatches on the class name and falls back to `copy`, which renames the operands through `bind`s and
    rewrites the nested regions. A visit may emit any number of operations before, instead of, and after the one it
    rewrites, in order, through `self.builder`; an operation it replaces must `bind` each old result to its new
    value, or later readers are left undefined (the verifier says so). To change a loop's carried types, override
    `visit_For`, make new arguments, `bind` the old ones, and call `rewrite_region(body, args)`.
    """

    builder: Builder
    kernel: Kernel
    env: dict[Value, Value]

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel = kernel
        self.env = {}
        self.builder = Builder(Ids(max_id(kernel) + 1))
        body = self.rewrite_region(kernel.body)
        functions = tuple(replace(f, body=self.rewrite_region(f.body)) for f in kernel.functions)
        launch = Launch(tuple(map(self.lookup, kernel.launch.grid)), tuple(map(self.lookup, kernel.launch.block)))
        workspaces = tuple(Workspace(self.lookup(w.ptr), self.lookup(w.count)) for w in kernel.workspaces)
        return replace(
            kernel,
            params=tuple(map(self.lookup, kernel.params)),
            launch=launch,
            body=body,
            functions=functions,
            workspaces=workspaces,
        )

    def lookup(self, value: Value) -> Value:
        return self.env.get(value, value)

    def bind(self, old: Value, new: Value) -> None:
        self.env[old] = new

    def fresh(self, value: Value, type_: Type | None = None) -> Value:
        """A new value like `value`, optionally of another type."""
        return self.builder.value(value.type if type_ is None else type_, value.name)

    def rewrite_region(self, region: Region, args: Sequence[Value] | None = None) -> Region:
        with self.builder.region(region.args if args is None else args) as scope:
            for op in region.ops:
                self.visit(op)
        return scope.region

    def visit(self, op: Op) -> None:
        getattr(self, f"visit_{type(op).__name__}", self.copy)(op)

    def copy(self, op: Op) -> None:
        self.builder.emit(op.map_operands(self.lookup).map_regions(self.rewrite_region))


__all__ = [
    "ARITH_NAMES",
    "Branch",
    "Builder",
    "KernelBuilder",
    "Loop",
    "Loop2",
    "Rewriter",
]
