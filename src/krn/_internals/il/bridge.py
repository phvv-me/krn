from collections.abc import Iterable
from dataclasses import replace
from math import prod
from typing import NoReturn

from ...compiler import exits, ir
from ...compiler.dtypes import F32, F64, I32, I64, PY_BOOL, PY_FLOAT, PY_INT, U1, U32, Dtype
from ...compiler.plan import Plan, plan
from ...compiler.space import expressions, joins, nested
from ...compiler.validity import children, walk
from ...errors import Span, TargetError
from ...facts.targets import Dtype as Format
from ...frontend.blocks import BLOCK_TEMPLATES, BlockKind
from ...frontend.geometry import Items, Tiles
from ...frontend.memory import Space as MemorySpace
from . import ops
from .builder import KernelBuilder
from .context import Context, Refusal
from .ops import Axis, BarrierScope, CastKind, CollectiveScope, CombineOp, IndexKind, MatchKind, ShuffleMode, VoteKind
from .regions import Kernel, Region
from .types import INDEX, Level, PtrType, Space, Stage, TileLayout, TileType, Type, VecType
from .values import Provenance, Value

REDUCTIONS = {
    ir.Reduction.MAX: CombineOp.MAX,
    ir.Reduction.MIN: CombineOp.MIN,
    ir.Reduction.SUM: CombineOp.ADD,
    ir.Reduction.PROD: CombineOp.MUL,
    ir.Reduction.COUNT: CombineOp.COUNT,
}
COMBINED = {"max": CombineOp.MAX, "min": CombineOp.MIN, "sum": CombineOp.ADD, "prod": CombineOp.MUL}
AXIS_INDICES = {
    "block.index": IndexKind.BLOCK_ID,
    "thread.index": IndexKind.THREAD_ID,
    "block.dim": IndexKind.BLOCK_DIM,
    "grid.dim": IndexKind.GRID_DIM,
}
RANK_INDICES = {
    "block.thread_rank": IndexKind.THREAD_RANK,
    "grid.block_rank": IndexKind.BLOCK_RANK,
    "warp.lane": IndexKind.LANE_ID,
    "warp.index": IndexKind.GROUP_ID,
}
CLOSED = (ir.Const, ir.Param, ir.Dim, ir.Cast, ir.Unary, ir.Binary, ir.Select)
SHUFFLES = {
    "warp.shfl": ShuffleMode.IDX,
    "warp.shfl_up": ShuffleMode.UP,
    "warp.shfl_down": ShuffleMode.DOWN,
    "warp.shfl_xor": ShuffleMode.XOR,
}
VOTES = {
    "warp.all": (VoteKind.ALL, CollectiveScope.GROUP),
    "warp.any": (VoteKind.ANY, CollectiveScope.GROUP),
    "warp.eq": (VoteKind.EQ, CollectiveScope.GROUP),
    "block.all": (VoteKind.ALL, CollectiveScope.BLOCK),
    "block.any": (VoteKind.ANY, CollectiveScope.BLOCK),
    "block.count": (VoteKind.COUNT, CollectiveScope.BLOCK),
}
GROUP_REDUCTIONS = {
    "warp.reduce_add": CombineOp.ADD,
    "warp.reduce_min": CombineOp.MIN,
    "warp.reduce_max": CombineOp.MAX,
    "warp.reduce_and": CombineOp.AND,
    "warp.reduce_or": CombineOp.OR,
    "warp.reduce_xor": CombineOp.XOR,
}
MATCHES = {"warp.match_any": MatchKind.ANY, "warp.match_all": MatchKind.ALL}
AMONG = {"warp.all": ir.Op.EQ, "warp.any": ir.Op.NE}  # a vote among named lanes, as a test of their ballot
EFFECTFUL_PREFIXES = (
    "warp.",
    "block.",
    "grid.",
    "cluster.",
    "atomic_block.",
    "atomic_system.",
    "cache.st",
    "acopy.",
    "mbarrier.",
    "bulk.",
    "dsmem.",
    "tcgen05.",
)
# The expressions a statement and the checks before it build once where they repeat one (`Bridge._run`).
REPEATED = ir.Load | ir.TileLoad | ir.Unary | ir.Binary | ir.Math | ir.Cast | ir.Bitcast | ir.Select | ir.Local
# The calls of NVIDIA's asynchronous instructions that the legal stage builds by name: for each, the operands that name
# an element, which the instruction takes by address, and whether it defines a value.
NV_ELEMENTS: dict[str, tuple[tuple[int, ...], bool]] = {
    "mbarrier.init": ((0,), False),
    "mbarrier.arrive": ((0,), True),
    "mbarrier.arrive_expect_tx": ((0,), True),
    "mbarrier.wait": ((0,), False),
    "mbarrier.wait_parity": ((0,), False),
    "bulk.copy": ((0, 1, 3), False),
    "dsmem.load": ((0,), True),
    "cluster.sync": ((), False),
    "cluster.block_rank": ((), True),
    "cluster.num_blocks": ((), True),
    "tcgen05.alloc": ((0,), False),
    "tcgen05.relinquish": ((), False),
    "tcgen05.dealloc": ((), False),
    "tcgen05.descriptor": ((0,), True),
    "tcgen05.mma": ((), False),
    "tcgen05.mma_scaled": ((), False),
    "tcgen05.store": ((), False),
    "tcgen05.commit": ((0,), False),
    "tcgen05.load": ((), True),
    "tcgen05.fence_before": ((), False),
    "tcgen05.fence_after": ((), False),
}
REFUSED_PREFIXES = {
    "acopy.": "an asynchronous copy waits for the planned ring and nv.cp_async",
    "mbarrier.": "this transaction barrier call has no legal row yet",
    "bulk.": "a bulk store has no legal row yet",
    "dsmem.": "a store into distributed shared memory has no legal row yet",
    "cluster.": "this cluster call has no legal row yet",
}


REFUSED_KINDS: dict[type[ir.Node], str] = {
    ir.Raise: "a raise `from` another error has no IL form yet",
    ir.Try: "exception regions have no portable form yet",
    ir.Reraise: "exception regions have no portable form yet",
    ir.Breakpoint: "a debug statement is not an IL operation yet",
    ir.Print: "a debug statement is not an IL operation yet",
    ir.Relayout: "a relayout is a planned-stage decision, not a portable tile operation",
    ir.FragmentRead: "a fragment read is a planned-stage decision, not a portable tile operation",
    ir.FromFragment: "a fragment write is a planned-stage decision, not a portable tile operation",
}


def bridge(kernel: ir.Kernel, context: Context) -> Kernel:
    """The captured `kernel` as a portable IL kernel launched as `context` says; refuses by name what it cannot take."""
    return Bridge(kernel, context).run()


class Bridge:
    """One translation of one captured kernel."""

    def __init__(self, kernel: ir.Kernel, context: Context) -> None:
        self.kernel = kernel
        self.context = context
        self.b = KernelBuilder(
            kernel.name, Stage.PORTABLE, target=context.target.arch, contract=kernel.contract, origin=kernel
        )
        self.params: dict[str, Value] = {}
        self.views: dict[str, Value] = {}
        self.shared: dict[str, Value] = {}
        self.bound: dict[str, Value] = {}
        self.items: list[ir.Var] = []
        self.hoisted: dict[ir.Expr, Value] = {}
        self.once: dict[tuple[ir.Expr, frozenset[tuple[str, int]], tuple[str, ...]], Value] = {}
        self.once_in: list[ops.Op] | None = None
        self.parts: dict[tuple[ir.Intrinsic, int], Value] = {}
        self.deferred = (exits.deferred_checks(kernel) | self._stranded(kernel)) if kernel.can_fail else frozenset()
        self.functions = {function.name: function for function in kernel.functions}
        self.impure = _impure_functions(kernel.functions)

    @staticmethod
    def _stranded(kernel: ir.Kernel) -> frozenset[int]:
        """The raise sites of the kernel and of its functions that a barrier can follow."""
        barriers = joins(kernel.body) or any(joins(f.body) for f in kernel.functions)
        return _stranding(kernel.body, False).union(*(_stranding(f.body, barriers) for f in kernel.functions))

    def run(self) -> Kernel:
        self._parameters()
        self._launch()
        self._tensors()
        for route in self.kernel.routes:
            self.b.decide("bridge", f"{route.name} lowers {route.kind}", route.text, route.span)
        for function in self.kernel.functions:
            self._function(function)
        self._statements(self.kernel.body)
        return self.b.finish()

    def _function(self, function: ir.Function) -> None:
        """An operation body or helper as an IL function: its own scope, its parameters held as locals so a body that
        reassigns one stays valid, and its result returned unless the body ended in a raise."""
        params = [(p.name, self._type(p.type, function.span)) for p in function.params]
        results = [] if function.result is None else [self._type(function.result.type, function.span)]
        with self.b.function(function.name, params, results) as values:
            for param, value in zip(function.params, values, strict=True):
                self.b.local_set(param.name, value)
            self._statements(function.body)
            if not (self.b.current and self.b.current[-1].ends_region):
                self.b.return_(*(() if function.result is None else (self._value(function.result),)))

    def _parameters(self) -> None:
        for name, kind in self.kernel.abi:
            for slot in ir.slots(name, kind):
                type_ = PtrType(Space.GLOBAL, slot.dtype) if slot.role == "ptr" else self._scalar(slot.dtype)
                self.params[slot.name] = self.b.param(slot.name, type_)

    def _launch(self) -> None:
        """The block of `context.threads` and the grid, defined at the top of the body. The block is a constant derived
        from the launch, never an argument."""
        planned = plan(self.kernel, self.context.geometry, self.context.target)
        threads = self.b.derived("plan(launch).threads", self.context.threads, INDEX, name="block_threads")
        blocks = self._covering_grid(planned, threads) or tuple(
            self.b.derived(f"plan(launch).grid.{axis}", extent, INDEX, name=f"grid_{axis}")
            for axis, extent in zip("xyz", planned.grid, strict=True)
        )
        self.b.set_launch(blocks, (threads,))
        self.threads = threads

    def _covering_grid(self, planned: Plan, threads: Value) -> tuple[Value, ...] | None:
        """The grid as `space.geometry` reads it from the kernel's loops and tiles, over the entry's parameters:
        `ceil(n, threads * items per thread)` for an `items` loop launched as `Items`, and `ceil(extent, tile)` along
        each grid axis a `block.tile` follows for a `Tiles` launch."""
        space = self.kernel.space
        extents = [each for axis in space for each in axis.extents[:1]]
        if not space or not all(isinstance(n, CLOSED) for each in extents for n in nested(each)):
            return None
        match self.context.geometry:
            case Items() if all(axis.strided and not axis.counts for axis in space):
                per_thread = int(next(value for what, value, _ in planned.rows if what == "items per thread"))
                count = self._widest(extents)
                width = self.b.derived("plan(launch).threads * items per thread", planned.threads * per_thread, I64)
                return (
                    self.b.cast(self.b.ceil_div(count, width), INDEX),
                    *self._unit_axes(planned, "yz"),
                )
            case Tiles() if not any(axis.strided for axis in space):
                return tuple(
                    self._tiled_axis(planned, letter, [axis for axis in space if axis.grid == letter])
                    for letter in "xyz"
                )
        return None

    def _widest(self, extents: list[ir.Expr]) -> Value:
        """The largest of `extents` and 1, in i64: the count an `items` loop covers."""
        widest = self.b.const(1, I64)
        for each in extents:
            value = self._wide(self._value(each))
            widest = self.b.select(self.b.binary(ir.Op.GT, value, widest), value, widest)
        return widest

    def _tiled_axis(self, planned: Plan, letter: str, axes: list[ir.Axis]) -> Value:
        """The blocks along grid axis `letter`: `ceil(extent, tile)` of the axis a `block.tile` follows, else 1."""
        if not axes:
            return self._unit_axes(planned, letter)[0]
        blocks = self.b.ceil_div(self._widest(list(axes[0].extents[:1])), self.b.const(axes[0].tile, I64))
        return self.b.cast(blocks, INDEX, name=f"grid_{letter}")

    def _unit_axes(self, planned: Plan, letters: str) -> tuple[Value, ...]:
        return tuple(
            self.b.derived(
                f"plan(launch).grid.{letter}", planned.grid["xyz".index(letter)], INDEX, name=f"grid_{letter}"
            )
            for letter in letters
        )

    def _tensors(self) -> None:
        """A view for each launch tensor, and the block-shared arrays the kernel declares, at the top of the body."""
        for name, kind in self.kernel.abi:
            for slot in (s for s in ir.slots(name, kind) if s.role == "ptr"):
                rank = sum(f"{slot.name}_n{axis}" in self.params for axis in range(len(self.params)))
                extents = tuple(self.params[f"{slot.name}_n{axis}"] for axis in range(rank))
                strides = tuple(self.params[f"{slot.name}_s{axis}"] for axis in range(rank))
                self.views[slot.name] = self.b.make_view(
                    self.params[slot.name],
                    extents,
                    strides,
                    self.params[f"{slot.name}_off"],
                    name=f"{slot.name.replace('.', '_')}_view",
                )
        for ref in self.kernel.shared:
            self.shared[ir.qualified(ref.path)] = self.b.alloc_shared(ref.type.dtype, ref.extent, name=ref.path[-1])

    def _scalar(self, dtype: Dtype) -> Dtype:
        """The dtype a value has in the IL: a Python int is the i64 every launch integer is, a Python bool a u1, and a
        Python float the widest float the target stores (a double, or a float32 on an Apple GPU, which has none)."""
        wide = F64 if Format.F64 in self.context.target.storage else F32
        return {PY_INT: I64, PY_BOOL: U1, PY_FLOAT: wide}.get(dtype, dtype)

    def _type(self, type_: ir.ValueType, span: Span | None = None) -> Type:
        match type_:
            case Dtype():
                return self._scalar(type_)
            case ir.TileType(dtype=dtype, shape=shape, layout=layout):
                return TileType(self._scalar(dtype), shape, TileLayout(layout.value))
            case ir.SliceType():
                raise Refusal(
                    "a slice used as a value", "a tile slice is only the window of a tile load or store", span
                )

    def _define(self, op: ops.Op, type_: ir.ValueType, span: Span | None = None) -> Value:
        """Emit `op` with one result of the captured `type_` and return that result."""
        result = self.b.value(self._type(type_, span))
        self.b.emit(replace(op, results=(result,)))
        return result

    def _wide(self, value: Value) -> Value:
        """`value` as an i64 cell of an address, as the printer reads every cell."""
        return value if value.type == I64 else self.b.cast(value, I64)

    def _as(self, value: Value, type_: Type) -> Value:
        return value if value.type == type_ else self.b.cast(value, type_)

    def _statements(self, body: Iterable[ir.Stmt]) -> None:
        """The statements in order; an immediate `raise` ends its region, so what follows it is never emitted. A
        deferred one (exits Rule 5) lets its lane go on to the barriers after it."""
        for statement in body:
            self._run(statement)
            with self.b.at(statement.span):
                self._statement(statement)
            if not (isinstance(statement, ir.Raise) and statement.cond is not None):
                self.once_in = None
            if isinstance(statement, ir.Raise) and statement.cond is None and statement.site.id not in self.deferred:
                return

    def _run(self, statement: ir.Stmt) -> None:
        """Start a run of checks and the statement they guard, or go on with it.

        Each builds a repeated part once. A check writes nothing, so a part it built holds the same value in the
        statement after it: a checked conversion's operand is read by two checks and the conversion. A statement whose
        expression updates memory builds every part where it stands."""
        if self.once_in is not self.b.open:
            self.once, self.once_in = {}, self.b.open
        if any(self._updates(e) for e in expressions(statement)):
            self.once_in = None

    def _updates(self, e: ir.Expr) -> bool:
        """Whether `e` holds an atomic, a collective or a call of a function that writes.

        Building such a part twice is not building it once; a load alone reads the same value again."""
        return any(
            isinstance(part, ir.Atomic)
            or (isinstance(part, ir.Intrinsic) and bool(part.args) and part.name.startswith(EFFECTFUL_PREFIXES))
            or (isinstance(part, ir.Call) and part.function in self.impure)
            for part in nested(e)
        )

    @staticmethod
    def _zeros(e: ir.Expr) -> tuple[str, ...]:
        """The float zeros of `e` as written: 0.0 and -0.0 compare equal and are different constants."""
        values = (part.value for part in nested(e) if isinstance(part, ir.Const))
        return tuple(repr(value) for value in values if isinstance(value, float) and value == 0)

    def _region(self, body: Iterable[ir.Stmt], args: tuple[Value, ...] = ()) -> Region:
        with self.b.region(args) as scope:
            self._statements(body)
        return scope.region

    def _statement(self, s: ir.Stmt) -> None:
        match s:
            case ir.Assign(var=var, value=value) | ir.TileAssign(var=var, value=value):
                if var.name in self.bound:
                    raise Refusal(
                        "an assignment to a loop variable",
                        f"`{var.name}` is a loop variable or a helper binding here, which the IL reads as a value",
                        s.span,
                    )
                self.b.local_set(var.name, self._value(value))
            case ir.Store(tensor=tensor, index=index, value=value):
                ptr, offset = self._address(tensor, index, s.span)
                self.b.store(ptr, offset, self._value(value))
            case ir.TileStore(tensor=tensor, slices=slices, value=value):
                starts, extents, squeezed, bounds = self._windows(slices)
                self.b.tile_store(self._view(tensor, s.span), starts, extents, self._value(value), squeezed, bounds)
            case ir.Accumulate(acc=acc, lhs=lhs, rhs=rhs):
                held = self.b.local_get(acc.name, self._type(acc.type, s.span))
                self.b.local_set(acc.name, self.b.dot(held, self._value(lhs), self._value(rhs)))
            case ir.For():
                self._for(s)
            case ir.While():
                self._while(s)
            case ir.If(cond=cond, then=then, orelse=orelse):
                test = self._value(cond)
                self.b.emit(ops.If(test, self._region(then), self._region(orelse)))
            case ir.Sync():
                self.b.barrier(BarrierScope.BLOCK)
            case ir.Raise(site=site, values=values, cond=None, cause=None):
                self.b.raise_(site.id, *self._raised(values), deferred=site.id in self.deferred)
            case ir.Raise(site=site, values=values, cond=ir.Expr() as cond, cause=None):
                self.b.emit(ops.TileRaise(site.id, self._value(cond), self._raised(values), deferred=True))
            case ir.Effect(value=value):
                self._expression(value)
            case _:
                self._refuse(s)

    def _raised(self, values: tuple[ir.Expr, ...]) -> tuple[Value, ...]:
        """The values of a raise: the site's scalar slots in order, then the index variable of the innermost `items`
        loop when one surrounds it, which the record carries as its item."""
        item = (self._value(self.items[-1]),) if self.items else ()
        return (*(self._value(v) for v in values), *item)

    def _for(self, s: ir.For) -> None:
        index = self._type(s.var.type, s.span)
        lo, hi = self._as(self._value(s.lo), index), self._as(self._value(s.hi), index)
        step = self.b.const(s.step, index)
        counter = self.b.value(index, s.var.name)
        saved = self.bound.get(s.var.name)
        self.bound[s.var.name] = counter
        try:
            body = self._region(s.body, (counter,))
        finally:
            self._restore(s.var.name, saved)
        attrs = (("pipelined", True), ("stages", s.stages), ("fit", s.fit)) if s.pipelined else ()
        self.b.emit(ops.For(Level.SERIAL, lo, hi, step, (), body, attrs=attrs))

    def _while(self, s: ir.While) -> None:
        """A loop with its condition region and body. The parts of the condition that read only constants, parameters
        and tensor extents (a stop cast to the index type) are built once before the loop and read by its regions."""
        saved = self.hoisted
        self.hoisted = {**saved, **self._invariants(s.cond)}
        try:
            with self.b.region() as test:
                self.b.emit(ops.Condition(self._value(s.cond)))
            attrs = (("items", s.items.name),) if s.items is not None else ()
            if s.items is not None:
                self.items.append(s.items)
            try:
                body = self._region(s.body)
            finally:
                if s.items is not None:
                    self.items.pop()
        finally:
            self.hoisted = saved
        self.b.emit(ops.While((), test.region, body, attrs=attrs))

    def _invariants(self, e: ir.Expr) -> dict[ir.Expr, Value]:
        """The largest parts of `e` that read only constants, parameters and tensor extents, each built here once. The
        right side of `&&` and `||` and the arms of a select run only where Python runs them, so a part inside stays."""
        if isinstance(e, ir.Cast | ir.Unary | ir.Binary | ir.Select) and all(isinstance(n, CLOSED) for n in nested(e)):
            return {e: self._value(e)}
        match e:
            case ir.Binary(op=ir.Op.LAND | ir.Op.LOR, lhs=lhs):
                return self._invariants(lhs)
            case ir.Select(cond=cond):
                return self._invariants(cond)
        return {key: value for child in children(e) for key, value in self._invariants(child).items()}

    def _restore(self, name: str, saved: Value | None) -> None:
        if saved is None:
            self.bound.pop(name, None)
        else:
            self.bound[name] = saved

    @staticmethod
    def _refuse(node: ir.Node) -> NoReturn:
        raise Refusal(
            type(node).__name__, REFUSED_KINDS.get(type(node), "the bridge has no rule for this kind"), node.span
        )

    def _view(self, ref: ir.TensorRef, span: Span | None) -> Value:
        if ref.extent:
            raise Refusal("a tile of a block-shared array", "a tile access reads launch tensors only", span)
        self._whole_bytes(ref, span)
        return self.views[self._name(ref.path, span)]

    def _name(self, path: tuple[str, ...], span: Span | None) -> str:
        name = ir.qualified(path)
        if name not in self.params and name not in self.shared:
            raise Refusal(f"tensor `{name}`", "it is not a parameter of the kernel's launch", span)
        return name

    def _whole_bytes(self, ref: ir.TensorRef, span: Span | None) -> None:
        """A tile reads whole elements, and a packed element shares its byte; one element at a time loads through the
        packed pointer."""
        if ref.type.dtype.sub_byte:
            raise Refusal(
                f"a tile of {ref.type.dtype}",
                "its elements are packed below a byte, so a tile has no whole elements to read",
                span,
            )

    def _address(self, ref: ir.TensorRef, cells: tuple[ir.Expr, ...], span: Span | None) -> tuple[Value, Value]:
        """The pointer and the element index of `ref[cells]`: a shared array is flat, and a launch tensor is at its
        offset plus each cell times its stride, in i64."""
        name = self._name(ref.path, span)
        if ref.extent:
            if len(cells) != 1:
                raise Refusal(
                    "a block-shared array access", f"the array is flat, and {len(cells)} cells index it", span
                )
            return self.shared[name], self._value(cells[0])
        index = self.params[ir.qualified(ref.offset())]
        for axis, cell in enumerate(cells):
            stride = self.params[ir.qualified(ref.stride(axis))]
            index = self.b.add(index, self.b.mul(self._wide(self._value(cell)), stride))
        return self.params[name], index

    def _windows(
        self, slices: tuple[ir.SliceExpr, ...]
    ) -> tuple[tuple[Value, ...], tuple[int, ...], tuple[bool, ...], tuple[Value | None, ...]]:
        starts = tuple(self._value(s.start) for s in slices)
        bounds = tuple(None if s.stop is None else self._value(s.stop) for s in slices)
        return starts, tuple(s.extent for s in slices), tuple(s.squeeze for s in slices), bounds

    def _value(self, e: ir.Expr) -> Value:
        """The value of `e`; a barrier or another operation with no value is refused where a value is wanted."""
        if (value := self._expression(e)) is None:
            raise Refusal("a value from an operation with none", f"`{type(e).__name__}` defines no value", e.span)
        return value

    def _expression(self, e: ir.Expr) -> Value | None:
        found = (
            self.hoisted.get(e) if self.hoisted and isinstance(e, ir.Cast | ir.Unary | ir.Binary | ir.Select) else None
        )
        if found is not None:
            return found
        if self.once_in is not self.b.open or not isinstance(e, REPEATED):
            with self.b.at(e.span):
                return self._build(e)
        key = (e, frozenset((name, id(value)) for name, value in self.bound.items()), self._zeros(e))
        if key not in self.once:
            with self.b.at(e.span):
                self.once[key] = self._value_of(e)
        return self.once[key]

    def _value_of(self, e: ir.Expr) -> Value:
        if (value := self._build(e)) is None:
            raise Refusal("a value from an operation with none", f"`{type(e).__name__}` defines no value", e.span)
        return value

    def _build(self, e: ir.Expr) -> Value | None:
        match e:
            case ir.Const(argument=argument):
                provenance = Provenance.literal() if argument is None else Provenance.argument(argument)
                return self.b.const(e.value, self._type(e.type, e.span), provenance=provenance)
            case ir.Var(name=name):
                return self.bound.get(name) or self.b.local_get(name, self._type(e.type, e.span))
            case ir.Param(path=path):
                return self._parameter(e, path)
            case ir.Dim(tensor=tensor, axis=axis):
                if tensor.extent:
                    return self.b.const(tensor.extent, self._type(e.type, e.span))
                return self._as(self.params[ir.qualified(tensor.dim(axis))], self._type(e.type, e.span))
            case ir.Load(tensor=tensor, index=index):
                ptr, offset = self._address(tensor, index, e.span)
                return self._define(ops.Load(ptr, offset), e.type, e.span)
            case ir.Intrinsic():
                return self._intrinsic(e)
            case ir.Part():
                return self._part(e)
            case ir.Call():
                return self._call(e)
            case ir.Atomic():
                return self._atomic(e)
            case ir.Unary(op=op, operand=operand):
                return self._define(ops.Unary(op, self._value(operand)), e.type, e.span)
            case ir.Binary(op=ir.Op.LAND | ir.Op.LOR) if _effectful(e.rhs, self.impure):
                return self._lazy_logical(e)
            case ir.Binary(op=ir.Op.SHL | ir.Op.SHR as op, lhs=lhs, rhs=ir.Const(value=count)) if (
                lhs.dtype.is_int and isinstance(count, int) and lhs.dtype.fits(count)
            ):
                (left,) = self._stretched((lhs,), e)
                return self._define(ops.Binary(op, left, self.b.const(count, self._scalar(lhs.dtype))), e.type, e.span)
            case ir.Binary(op=op, lhs=lhs, rhs=rhs):
                left, right = self._stretched((lhs, rhs), e)
                return self._define(ops.Binary(op, left, right), e.type, e.span)
            case ir.Math(fn=fn, args=args):
                return self._define(ops.Math(fn, self._stretched(args, e)), e.type, e.span)
            case ir.Truncate(operand=operand):
                return self._define(ops.Cast(self._value(operand), CastKind.WRAP), e.type, e.span)
            case ir.Cast(operand=operand):
                return self._define(ops.Cast(self._value(operand), CastKind.CONVERT), e.type, e.span)
            case ir.Bitcast(operand=operand):
                return self._define(ops.Cast(self._value(operand), CastKind.BITCAST), e.type, e.span)
            case ir.Select() if _effectful(e.then, self.impure) or _effectful(e.orelse, self.impure):
                return self._lazy_select(e)
            case ir.Select(cond=cond, then=then, orelse=orelse):
                test, chosen, other = self._stretched((cond, then, orelse), e, filled=(then, orelse))
                return self._define(ops.Select(test, chosen, other), e.type, e.span)
            case ir.Local(name=name, value=value, body=body):
                return self._let(name, value, body)
            case ir.TileLoad():
                return self._tile_load(e)
            case ir.Fill():
                return self._fill(e)
            case ir.Arange(axis=axis, start=start):
                return self._define(ops.Arange(axis, self._value(start)), e.type, e.span)
            case ir.Transpose(operand=operand) if len(e.shape) == 2:
                return self._define(ops.Transpose(self._value(operand), (1, 0)), e.type, e.span)
            case ir.ScaledTile(codes=codes, scales=scales):
                return self._define(ops.Scaled(self._value(codes), self._value(scales)), e.type, e.span)
            case ir.Reduce():
                return self._reduce(e)
            case ir.Blocked():
                return self._blocked(e)
            case ir.Conv():
                return self._conv(e)
            case ir.Scan(operand=operand, axis=axis, op=op, exclusive=exclusive):
                combine = CombineOp(op.value)
                return self._define(ops.TileScan(combine, self._value(operand), axis, exclusive), e.type, e.span)
            case ir.Reverse(operand=operand, axis=axis):
                return self._define(ops.Flip(self._value(operand), axis), e.type, e.span)
            case ir.Reshape(operand=operand):
                return self._define(ops.Reshape(self._value(operand)), e.type, e.span)
            case ir.Repeat(operand=operand, factors=factors):
                return self._define(ops.Repeat(self._value(operand), factors), e.type, e.span)
            case ir.Pad(operand=operand, before=before, after=after, fill=fill):
                axes = len(operand.shape)
                filler = self.b.const(fill, self._scalar(operand.dtype))
                return self._define(
                    ops.Pad(self._value(operand), (before,) * axes, (after,) * axes, filler), e.type, e.span
                )
            case ir.Unfold(operand=operand, size=size, step=step):
                return self._define(
                    ops.Unfold(self._value(operand), len(operand.shape) - 1, size, step), e.type, e.span
                )
        self._refuse(e)

    def _call(self, e: ir.Call) -> Value | None:
        """A call of an IL function: each argument takes the callee's parameter type, and a callee that returns nothing
        defines no value. Capture has chosen the route, which is part of the function's name."""
        function = self.functions[e.function]
        args = tuple(
            self._fitted(self._value(arg), self._type(param.type, e.span))
            for arg, param in zip(e.args, function.params, strict=True)
        )
        results = self.b.call(e.function, args, () if function.result is None else (self._type(e.type, e.span),))
        return results[0] if results else None

    def _fitted(self, value: Value, type_: Type) -> Value:
        """`value` as a scalar of `type_` (a Python number or a narrower integer meeting its parameter), else as is."""
        return self._as(value, type_) if isinstance(type_, Dtype) and isinstance(value.type, Dtype) else value

    def _stretched(
        self, operands: Iterable[ir.Expr], e: ir.Expr, *, filled: Iterable[ir.Expr] = ()
    ) -> tuple[Value, ...]:
        """The values of `operands` as the elementwise node `e` reads them: a tile smaller than `e`'s shape is
        stretched to it (the IL's operands match exactly, and only a scalar meets a tile unaided), and a scalar of
        `filled` (an arm of a `select` that yields a tile) becomes a tile of that shape."""
        fills = [id(f) for f in filled]
        values = []
        for operand in operands:
            value = self._value(operand)
            if e.shape and isinstance(value.type, TileType):
                value = self._stretch(value, e.shape)
            elif e.shape and id(operand) in fills:
                value = self.b.fill(value, e.shape)
            values.append(value)
        return tuple(values)

    def _stretch(self, value: Value, shape: tuple[int, ...]) -> Value:
        """The tile `value` in `shape`: padded with leading axes of 1 to its rank, then broadcast along axes of 1."""
        tile = value.type
        if not isinstance(tile, TileType) or tile.shape == shape:
            return value
        if len(tile.shape) < len(shape):
            value = self.b.reshape(value, (1,) * (len(shape) - len(tile.shape)) + tile.shape)
        return self.b.broadcast(value, shape)

    def _parameter(self, e: ir.Param, path: tuple[str, ...]) -> Value:
        """A scalar parameter, or a complex one joined from its two parts."""
        if (found := self.params.get(ir.qualified(path))) is not None:
            return found
        if e.dtype.part is None:
            raise Refusal(f"parameter `{ir.qualified(path)}`", "it is not a parameter of the kernel's launch", e.span)
        parts = tuple(self.params[ir.qualified((*path, part))] for part in e.dtype.parts)
        return self._define(ops.Math(ir.Fn.COMPLEX, parts), e.type, e.span)

    def _let(self, name: str, value: ir.Expr, body: ir.Expr) -> Value:
        """A helper's tile argument used more than once: built once, read by `name` in `body`."""
        saved = self.bound.get(name)
        self.bound[name] = self._value(value)
        try:
            return self._value(body)
        finally:
            self._restore(name, saved)

    def _tile_load(self, e: ir.TileLoad) -> Value:
        starts, extents, squeezed, bounds = self._windows(e.slices)
        layout = TileLayout(e.type.layout.value) if isinstance(e.type, ir.TileType) else TileLayout.CYCLIC
        view, ahead = self._view(e.tensor, e.span), isinstance(e, ir.HeldLoad)
        return self.b.tile_load(view, starts, extents, squeezed, bounds, layout=layout, ahead=ahead)

    def _fill(self, e: ir.Fill) -> Value:
        attrs = () if e.space is MemorySpace.REGISTERS else (("space", str(e.space)),)
        return self._define(ops.Fill(self._value(e.value), attrs=attrs), e.type, e.span)

    def _reduce(self, e: ir.Reduce) -> Value:
        """A declared reduction. A count is the valid lanes as an i32, so its operand's values and its accumulator type
        mean nothing; `serves` names the mean it is the denominator of, so an empty row names its operation."""
        counted = e.op is ir.Reduction.COUNT
        attrs = () if counted or (e.acc == e.operand.dtype and e.acc == e.dtype) else (("acc", str(e.acc)),)
        if e.serves is not None:
            attrs += (("serves", str(e.serves)),)
        op = ops.TileReduce(REDUCTIONS[e.op], self._value(e.operand), e.axis, e.keepdims, attrs=attrs)
        return self._define(op, e.type, e.span)

    def _blocked(self, e: ir.Blocked) -> Value:
        """A block template: the operand's blocks (`tile.windows`) reduced over their elements. A template that keeps
        the tile's shape repeats each block's maximum and sum over the block."""
        template = BLOCK_TEMPLATES[e.template]
        if template.function is not None or template.kind in (BlockKind.WEIGHTED, BlockKind.MAP):
            raise Refusal(
                f"the block template `{e.template}`", "a user, mapped or weighted template has no IL form yet", e.span
            )
        dtype, shape, name = e.operand.dtype, e.operand.shape, e.template
        counts = tuple(
            (extent - spread * (size - 1) - 1) // stride + 1
            for extent, size, stride, spread in zip(shape, e.block, e.step, e.dilation, strict=True)
        )
        blocks = ir.TileType(dtype, (*counts, prod(e.block)))

        def windows(x: Value) -> Value:
            return self._define(ops.Windows(x, e.block, e.step, e.dilation), blocks, e.span)

        def folded(op: CombineOp, x: Value, to: Dtype) -> Value:
            attrs = () if to == dtype or op is CombineOp.COUNT else (("acc", str(to)),)
            return self._define(ops.TileReduce(op, x, len(counts), attrs=attrs), ir.TileType(to, counts), e.span)

        def math(fn: ir.Fn, x: Value, like: ir.ValueType) -> Value:
            return self._define(ops.Math(fn, (x,)), like, e.span)

        def binary(op: ir.Op, lhs: Value, rhs: Value, like: ir.ValueType) -> Value:
            return self._define(ops.Binary(op, lhs, rhs), like, e.span)

        def over_block(x: Value) -> Value:
            return self._define(ops.Repeat(x, e.block), ir.TileType(dtype, shape), e.span)

        operand = self._value(e.operand)
        if name in COMBINED:
            return folded(COMBINED[name], windows(operand), e.dtype)
        held = ir.TileType(e.dtype, counts)
        if name == "mean":
            valid = self._define(ops.Cast(folded(CombineOp.COUNT, windows(operand), I32)), held, e.span)
            return binary(ir.Op.DIV, folded(CombineOp.ADD, windows(operand), e.dtype), valid, held)
        if name == "norm":
            squares = binary(ir.Op.MUL, windows(operand), windows(operand), blocks)
            return math(ir.Fn.SQRT, folded(CombineOp.ADD, squares, e.dtype), held)
        if name == "logsumexp":
            kept = ir.TileType(dtype, (*counts, 1))
            top = self._define(ops.TileReduce(CombineOp.MAX, windows(operand), len(counts), True), kept, e.span)
            shifted = binary(ir.Op.SUB, windows(operand), self._define(ops.Broadcast(top), blocks, e.span), blocks)
            total = math(ir.Fn.LOG, folded(CombineOp.ADD, math(ir.Fn.EXP, shifted, blocks), e.dtype), held)
            return binary(ir.Op.ADD, folded(CombineOp.MAX, windows(operand), e.dtype), total, held)
        if tuple(count * size for count, size in zip(counts, e.block, strict=True)) != shape:
            raise Refusal(f"the block template `{name}`", f"blocks of {e.block} do not tile {shape}", e.span)
        whole = ir.TileType(dtype, shape)
        shifted = binary(ir.Op.SUB, operand, over_block(folded(CombineOp.MAX, windows(operand), dtype)), whole)
        weights = math(ir.Fn.EXP, shifted, whole)
        total = folded(CombineOp.ADD, windows(weights), dtype)
        if name == "softmax":
            return binary(ir.Op.DIV, weights, over_block(total), whole)
        return binary(ir.Op.SUB, shifted, over_block(math(ir.Fn.LOG, total, ir.TileType(dtype, counts))), whole)

    def _conv(self, e: ir.Conv) -> Value:
        """`conv[...](w)`: each window of the operand (`tile.windows`, one element apart) times the weight, summed
        over the window in the result's type."""
        dtype, rank, taps = e.operand.dtype, len(e.block), prod(e.block)
        ones = (1,) * rank
        blocks = ir.TileType(dtype, (*e.shape, taps))
        windows = self._define(ops.Windows(self._value(e.operand), e.block, ones, ones), blocks, e.span)
        flat = self._define(ops.Reshape(self._value(e.weight)), ir.TileType(dtype, (*ones, taps)), e.span)
        products = self._define(
            ops.Binary(ir.Op.MUL, windows, self._define(ops.Broadcast(flat), blocks, e.span)), blocks, e.span
        )
        attrs = () if e.dtype == dtype else (("acc", str(e.dtype)),)
        return self._define(ops.TileReduce(CombineOp.ADD, products, rank, attrs=attrs), e.type, e.span)

    def _lazy_select(self, e: ir.Select) -> Value:
        """`then if cond else orelse` where an arm loads or synchronizes: only the chosen arm runs."""
        return self._branch(e.cond, e.then, e.orelse, e.type, e.span)

    def _lazy_logical(self, e: ir.Binary) -> Value:
        """`lhs && rhs` and `lhs || rhs` where `rhs` loads or synchronizes: it runs only when `lhs` does not decide."""
        decided = ir.Const(e.type, e.op is ir.Op.LOR, span=e.span)
        if e.op is ir.Op.LAND:
            return self._branch(e.lhs, e.rhs, decided, e.type, e.span)
        return self._branch(e.lhs, decided, e.rhs, e.type, e.span)

    def _branch(self, cond: ir.Expr, then: ir.Expr, orelse: ir.Expr, type_: ir.ValueType, span: Span) -> Value:
        test = self._value(cond)
        arms: list[Region] = []
        for arm in (then, orelse):
            with self.b.region() as scope:
                self.b.yield_(self._value(arm))
            arms.append(scope.region)
        return self._define(ops.If(test, arms[0], arms[1]), type_, span)

    def _atomic(self, e: ir.Atomic) -> Value:
        ptr, offset = self._address(e.tensor, e.index, e.span)
        compare = None if e.compare is None else self._value(e.compare)
        return self._define(ops.Atomic(e.op, ptr, offset, self._value(e.value), compare, e.scope), e.type, e.span)

    def _intrinsic(self, e: ir.Intrinsic) -> Value | None:
        name, args = e.name, e.args
        head, _, axis = name.rpartition(".")
        if head in AXIS_INDICES and axis in ("x", "y", "z"):
            return self._define(ops.Index(AXIS_INDICES[head], Axis(axis)), e.type, e.span)
        if name in RANK_INDICES:
            return self._define(ops.Index(RANK_INDICES[name]), e.type, e.span)
        match name:
            case "block.num_threads":
                return self._as(self.threads, self._type(e.type, e.span))
            case "grid.num_threads" | "grid.num_blocks":
                type_ = self._type(e.type, e.span)
                x, y, z = (self._as(self.b.index(IndexKind.GRID_DIM, axis), type_) for axis in Axis)
                blocks = self.b.mul(self.b.mul(x, y), z)
                return self.b.mul(blocks, self._as(self.threads, type_)) if name == "grid.num_threads" else blocks
            case "grid.thread_rank":
                return self._grid_thread_rank(e)
            case "warp.size":
                return self.b.fact("warp_size", self.context.target.warp_size, self._type(e.type, e.span))
            case "grid.sync":
                # every block meets: the launch ends here and the rest of the kernel is the next launch
                self.b.emit(ops.Barrier(BarrierScope.DEVICE))
                return None
            case "warp.sync":
                self.b.barrier(BarrierScope.GROUP, self._members(args[0]))
                return None
        if name in SHUFFLES:
            return self._shuffle(e, SHUFFLES[name])
        if name in VOTES:
            kind, scope = VOTES[name]
            if name in AMONG and not self._full(args[1]):
                votes, members = self._among(e)
                return self.b.binary(AMONG[name], votes, members if kind is VoteKind.ALL else self.b.const(0, U32))
            self._checked_mask(e, args[1:])
            return self._define(ops.Vote(kind, self._value(args[0]), scope), e.type, e.span)
        if name == "warp.ballot":
            if not self._full(args[1]):
                return self._as(self._among(e)[0], self._type(e.type, e.span))
            return self._define(ops.Ballot(self._value(args[0])), e.type, e.span)
        if name in GROUP_REDUCTIONS:
            self._checked_mask(e, args[1:])
            return self._define(
                ops.Reduce.of(GROUP_REDUCTIONS[name], self._value(args[0]), CollectiveScope.GROUP), e.type, e.span
            )
        if name in MATCHES:
            self._checked_mask(e, args[1:])
            return self._define(ops.Match(MATCHES[name], self._value(args[0])), e.type, e.span)
        if name in NV_ELEMENTS:
            return self._by_address(e)
        for prefix, why in REFUSED_PREFIXES.items():
            if name.startswith(prefix):
                raise Refusal(f"the intrinsic `{name}`", why, e.span)
        return self.b.intrinsic(name, self._stretched(args, e), self._type(e.type, e.span))

    def _part(self, e: ir.Part) -> Value:
        """One result of an instruction that returns several: part 0 builds the instruction, whose value is the vector
        of its results, and the parts after it in the same block take theirs from that vector."""
        key = (e.call, id(self.b.open))
        if e.index == 0 or key not in self.parts:
            results = VecType(e.count, self._scalar(e.dtype))
            self.parts[key] = self.b.intrinsic(e.call.name, self._stretched(e.call.args, e.call), results)
        return self.b.extract(self.parts[key], e.index)

    def _by_address(self, e: ir.Intrinsic) -> Value | None:
        """A call of `NV_ELEMENTS` as the pinned call `nv.<name>`, which the legal stage builds: an operand that names
        an element is the address of that element."""
        places, defines = NV_ELEMENTS[e.name]
        args = []
        for place, arg in enumerate(e.args):
            if place not in places:
                args.append(self._value(arg))
                continue
            if not isinstance(arg, ir.Load):
                raise Refusal(f"the intrinsic `{e.name}`", f"its operand {place} is not an element of a tensor", e.span)
            pointer, index = self._address(arg.tensor, arg.index, arg.span)
            args.append(self.b.ptr_add(pointer, index))
        pinned = f"nv.{e.name.replace('.', '_')}"
        if defines:
            return self.b.intrinsic(pinned, args, self._type(e.type, e.span))
        self.b.emit(ops.Intrinsic(pinned, tuple(args)))
        return None

    def _grid_thread_rank(self, e: ir.Intrinsic) -> Value:
        """`block.rank * threads + thread.rank`, in the type the intrinsic has."""
        type_ = self._type(e.type, e.span)
        block = self._as(self.b.index(IndexKind.BLOCK_RANK), type_)
        thread = self._as(self.b.index(IndexKind.THREAD_RANK), type_)
        return self.b.add(self.b.mul(block, self._as(self.threads, type_)), thread)

    def _shuffle(self, e: ir.Intrinsic, mode: ShuffleMode) -> Value:
        """`warp.shfl*(x, lane, width, mask)`: the width a constant, the mask the lanes that take part."""
        x, lane, width, mask = e.args
        if not isinstance(width, ir.Const):
            raise Refusal(
                f"the shuffle `{e.name}`", "its width is computed at run time; the IL takes a constant width", e.span
            )
        shuffle = ops.Shuffle(mode, self._value(x), self._value(lane), int(width.value), self._members(mask))
        return self._define(shuffle, e.type, e.span)

    def _among(self, e: ir.Intrinsic) -> tuple[Value, Value]:
        """The votes of `e` among the lanes its run-time mask names, and that mask, as words of 32 bits. Every lane of
        the group votes and the mask keeps the members' bits, which is what a vote among the members returns to each
        of them; a lane outside the mask receives the same word. A one-lane warp has no lanes for a mask to name, and
        its target refuses the vote by name."""
        if self.context.target.warp_size == 1:
            raise TargetError(
                f"{e.name} under a partial member mask",
                self.context.target.arch,
                "a one-lane warp cannot vote across the lanes named by this mask",
                "use the unmasked vote on this CPU or run the masked vote on a multi-lane warp",
                span=e.span,
            )
        predicate, mask = e.args
        members = self._as(self._value(mask), U32)
        return self.b.binary(ir.Op.AND, self.b.ballot(self._value(predicate)), members), members

    def _full(self, mask: ir.Expr) -> bool:
        """Whether `mask` is a constant that names every lane of a warp, which the IL's group operations assume."""
        full = (1 << self.context.target.warp_size) - 1
        return isinstance(mask, ir.Const) and int(mask.value) in (full, (1 << 64) - 1)

    def _members(self, mask: ir.Expr) -> Value | None:
        """The lanes a shuffle or a warp barrier names: None for every lane, else the run-time mask, which each target
        honors or refuses by name (a tile of a cooperative group narrower than the warp computes its own)."""
        return None if self._full(mask) else self._value(mask)

    def _checked_mask(self, e: ir.Intrinsic, masks: tuple[ir.Expr, ...]) -> None:
        for mask in masks:
            if not self._full(mask):
                raise Refusal(
                    f"the collective `{e.name}`",
                    "it names a subset of the lanes by a run-time mask; the IL's group operations take all lanes",
                    e.span,
                )


def _effectful(e: ir.Expr, impure: frozenset[str]) -> bool:
    """Whether `e` loads, updates, collects or calls a function of `impure`, so that an arm holding it must run only
    where Python runs it."""
    match e:
        case ir.Load() | ir.Atomic():
            return True
        case ir.Intrinsic(name=name, args=args) if args and name.startswith(EFFECTFUL_PREFIXES):
            return True
        case ir.Call(function=name) if name in impure:
            return True
    return any(_effectful(child, impure) for child in children(e))


def _impure_functions(functions: tuple[ir.Function, ...]) -> frozenset[str]:
    """The functions whose body stores, synchronizes, raises or reads effectfully, or calls one that does: a call of
    one is not a pure value, so a branch arm holding it is evaluated lazily."""
    found: frozenset[str] = frozenset()
    while True:
        more = frozenset(f.name for f in functions if f.name not in found and _writes(f, found))
        if not more:
            return found
        found |= more


def _writes(function: ir.Function, impure: frozenset[str]) -> bool:
    return any(
        isinstance(s, ir.Store | ir.TileStore | ir.Sync | ir.Raise | ir.Effect)
        or any(_effectful(x, impure) for x in expressions(s))
        for s in walk(function.body)
    ) or (function.result is not None and _effectful(function.result, impure))


def _stranding(body: tuple[ir.Stmt, ...], after: bool) -> frozenset[int]:
    """The raise sites of `body` that a barrier or collective can follow: later in the body, in a loop that holds one,
    or after the statement that holds them (`after`). Their lanes must keep reaching it, so the bridge defers them."""
    behind = [after] * len(body)
    for index in range(len(body) - 2, -1, -1):
        behind[index] = behind[index + 1] or joins((body[index + 1],))
    found: set[int] = set()
    for statement, later in zip(body, behind, strict=True):
        match statement:
            case ir.Raise(site=site) if later:
                found.add(site.id)
            case ir.If(then=then, orelse=orelse):
                found |= _stranding(then, later) | _stranding(orelse, later)
            case ir.For(body=inner) | ir.While(body=inner):
                found |= _stranding(inner, later or joins(inner))
    return frozenset(found)


__all__ = ["bridge"]
