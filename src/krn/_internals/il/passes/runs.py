"""A thread's run of consecutive loads as one vector load.

A loop of a few constant trips whose trip `i` reads `ptr[first + i]` along a tensor's axis of stride 1 reads one vector
when `first` is a multiple of the trips, and its trips then run one after another over that vector. Whether every run
starts so is checked once, before the serial loop that holds the run's loop when each trip of that loop moves the runs
by a multiple of their trips, or before the run's loop itself when no loop holds it, and the loop checked runs as it was
where they do not. A run's loop held in any other loop is left as it is: a check on each of its passes made the
one-token head of the linear cross entropy folder slower on the GH200 (0.241 ms against 0.212 for four 2-byte loads a
lane), while one 8-byte load a lane in straight code took it to 0.171 (December 7, `tests/hardware/head_words.py`)."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial, reduce

from ....compiler.ir import Op as Arith
from ..builder import Rewriter
from ..context import Context, Pass
from ..ops import Binary, Cast, CastKind, Const, For, If, Load, Math, Op, Select, Unary, While, Yield
from ..regions import Decision, Kernel, kernel_ops, walk
from ..types import Level, PtrType, Space, element
from ..values import Value

TRIPS = (2, 4, 8)  # the trips of a run's loop, each a vector's width
VECTOR_BYTES = (4, 8, 16)  # the bytes of a vector load
ARITHMETIC = (Binary, Cast, Const, Select, Unary)  # what a run's first index is worked out from before a loop
PURE = (*ARITHMETIC, Load, Math, Yield)  # what a run's loop may do
QUIET = (*PURE, For, If)  # what a loop that holds run's loops may do: nothing that writes or waits on other lanes
RUN_OF_LOADS = "a run of loads as one vector"

type Plan = list[tuple[For, list[Load]]]  # run's loops, each with the runs it reads as vectors


class RunsPass(Pass):
    """Reads each run of consecutive elements a thread's loop loads as one vector, on a target that passes every tensor
    on an alignment the vector's bytes divide."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        if not context.target.tensor_alignment:
            return kernel
        runs = _Runs(kernel, context)
        made = runs.run(kernel)
        return replace(made, decisions=(*made.decisions, *runs.decisions)) if runs.decisions else kernel


class _Runs(Rewriter):
    """The rewrite. A loop it checks becomes `if every run starts aligned: the loop with its run's loops unrolled over
    vectors, else: the loop`. A run's loop is serial from 0 by 1 to one of `TRIPS`, carries values and only computes and
    loads."""

    def __init__(self, kernel: Kernel, context: Context) -> None:
        ops = list(kernel_ops(kernel))
        units = {f"{each.name}_s{each.unit}" for each in context.facts if each.unit is not None}
        others = {v for op in ops for v in ((op.index,) if isinstance(op, Load) else op.operands())}
        self.alignment = context.target.tensor_alignment
        self.constants = {op.results[0]: op.value for op in ops if isinstance(op, Const)}
        self.decisions: list[Decision] = []
        self.depth = 0
        self.read_only = {
            param
            for param in kernel.params
            if isinstance(param.type, PtrType) and param.type.space is Space.GLOBAL and param not in others
        }
        self.unit_strides = {param for param in kernel.params if param.name in units}
        self.unrolling: dict[Value, list[Load]] = {}

    def _aligned(self, load: Load, loop: For, around: For | None) -> Value:
        """Whether the run `load` reads starts on a multiple of its trips.

        That is on the first trip of `loop`, and of `around`, the loop that holds it, where given."""
        builder, first, trips = self.builder, self._first(load, loop, around), self._trips(loop)
        return builder.eq(builder.mod(first, builder.const(trips, first.type)), builder.const(0, first.type))

    def _bind_unrolled(self, loop: For, runs: Sequence[Load]) -> None:
        for old, new in zip(loop.results, self._unrolled(loop, runs), strict=True):
            self.bind(old, new)

    def _bytes(self, load: Load, trips: int) -> int:
        return trips * element(load.ptr.type).storage_bytes

    def _clone(self, op: Op, env: dict[Value, Value]) -> None:
        """Emit `op` with fresh results bound in `env`, reading the values `env` or else the rewrite binds."""
        results = tuple(map(self.fresh, op.results))
        self.builder.emit(replace(op.map_operands(partial(self._read, env)), results=results))
        env.update(zip(op.results, results, strict=True))

    def _enter(self, op: Op) -> None:
        """Copy the loop `op`, counting it among the loops around what it holds."""
        self.depth += 1
        self.copy(op)
        self.depth -= 1

    def _first(self, load: Load, loop: For, around: For | None = None) -> Value:
        """`load`'s index on the first trip of `loop`, and of `around` where given.

        It is worked out where the builder is, from the operations of the loops' bodies that the index is made of."""
        env = {loop.body.args[0]: self.builder.const(0, loop.body.args[0].type)}
        ops = loop.body.ops
        if around is not None:
            env[around.body.args[0]] = self.lookup(around.start)
            ops = (*around.body.ops, *ops)
        needed = _made_of(ops, (load.index,), {})
        for op in ops:
            if op.results and op.results[0] in needed:
                self._clone(op, env)
        return self._read(env, load.index)

    def _fresh(self, op: For) -> tuple[Value, ...]:
        """Emit `op` with every value it defines fresh, reading the values the rewrite binds; its results."""
        defined = [*op.results, *op.body.args]
        for each in walk(op.body):
            defined += [*each.results, *(arg for region in each.regions() for arg in region.args)]
        table = {value: self.fresh(value) for value in defined}
        copied = self.builder.emit(op.remap(partial(self._read, table)))
        return copied.results

    def _held(self, op: For) -> Plan:
        """The run's loops among `op`'s operations, each with the runs that `op`'s trips keep aligned.

        Each trip of `op` moves those runs by a multiple of their trips. Only a serial loop of a constant step that
        neither writes nor waits on other lanes holds any."""
        step = self.constants.get(op.step)
        quiet = all(isinstance(each, QUIET) for each in walk(op.body))
        if op.level is not Level.SERIAL or not isinstance(step, int) or not quiet:
            return []
        plan = [(loop, self._held_runs(op, loop, step)) for loop in op.body.ops if isinstance(loop, For)]
        return [(loop, runs) for loop, runs in plan if runs]

    def _held_runs(self, op: For, loop: For, step: int) -> list[Load]:
        """The runs of `loop`, which `op` holds, that each trip of `op` moves by a multiple of the trips.

        Arithmetic alone works each run's first index out before `op`."""
        trips = self._trips(loop)
        ops = (*op.body.ops, *loop.body.ops)
        made = {result: each for each in ops for result in each.results}
        carried = dict.fromkeys((*op.body.args[1:], *loop.body.args[1:]))
        moving = {op.body.args[0]: 1, loop.body.args[0]: 0} | carried
        return [
            load
            for load in self._runs(loop)
            if (slope := self._slope(load.index, ops, moving)) is not None
            and slope * step % trips == 0
            and all(isinstance(made[value], ARITHMETIC) for value in _made_of(ops, (load.index,), {}))
        ]

    def _is_run(self, load: Load, loop: For, trips: int) -> bool:
        """Whether `load` reads the next element each trip, of a tensor the launch passed that only loads use."""
        dtype = element(load.ptr.type)
        whole = load.ptr in self.read_only and not dtype.sub_byte and dtype.part is None
        width = self._bytes(load, trips)
        fits = width in VECTOR_BYTES and width <= self.alignment and load.results[0].type == dtype
        moving = {loop.body.args[0]: 1} | dict.fromkeys(loop.body.args[1:])
        return whole and fits and self._slope(load.index, loop.body.ops, moving) == 1

    def _read(self, env: Mapping[Value, Value], value: Value) -> Value:
        return env.get(value, self.lookup(value))

    def _runs(self, loop: For) -> list[Load]:
        """The loads of `loop` that read a run, when it is a run's loop."""
        trips = self._trips(loop)
        loads = [each for each in loop.body.ops if isinstance(each, Load)] if trips else []
        return [load for load in loads if self._is_run(load, loop, trips)]

    def _slope(self, value: Value, ops: Sequence[Op], moving: Mapping[Value, int | None]) -> int | None:
        """How much `value` grows a trip, None where that is no known number.

        The values of `moving` grow as it says, and those `ops` do not make by 0."""
        made = {result: op for op in ops for result in op.results}
        slopes = dict(moving)

        def slope(v: Value) -> int | None:
            if v not in slopes:
                maker = made.get(v)
                slopes[v] = 0 if maker is None else self._step(maker, [slope(each) for each in maker.operands()])
            return slopes[v]

        return slope(value)

    def _step(self, op: Op, parts: Sequence[int | None]) -> int | None:
        """The slope of `op`'s result from its operands' slopes `parts`.

        Sums and differences add them, a product by a constant or by a unit stride scales them, an integer cast keeps
        them, and anything else that moves grows by no known number."""
        known = [part for part in parts if part is not None]
        if len(known) < len(parts) or not any(known):
            return 0 if len(known) == len(parts) else None
        match op:
            case Cast(kind=CastKind.CONVERT | CastKind.WRAP) if element(op.x.type).is_int:
                return known[0]
            case Binary(op=Arith.ADD | Arith.SUB):
                return known[0] + known[1] * (1 if op.op is Arith.ADD else -1)
            case Binary(op=Arith.MUL):
                moving, fixed = (known[0], op.rhs) if known[0] else (known[1], op.lhs)
                factor = 1 if fixed in self.unit_strides else self.constants.get(fixed)
                return moving * factor if isinstance(factor, int) else None
        return None

    def _trips(self, op: For) -> int:
        """The loop's trips when it may be a run's loop, 0 otherwise."""
        start, stop, step = (self.constants.get(v) for v in (op.start, op.stop, op.step))
        pure = all(isinstance(each, PURE) for each in op.body.ops)
        serial = op.level is Level.SERIAL and bool(op.inits) and start == 0 and step == 1
        return stop if serial and pure and isinstance(stop, int) and stop in TRIPS else 0

    def _unrolled(self, loop: For, runs: Sequence[Load]) -> tuple[Value, ...]:
        """The values the last trip of `loop` hands on, its trips emitted one after another.

        They go where the builder is, each run read as one vector, and nothing only a run's index needed is kept."""
        builder, trips = self.builder, self._trips(loop)
        vectors = {
            load.results[0]: builder.load(load.ptr, self._first(load, loop), trips, align=self._bytes(load, trips))
            for load in runs
        }
        carried = tuple(map(self.lookup, loop.inits))
        handed = next(each.values for each in loop.body.ops if isinstance(each, Yield))
        needed = _made_of(loop.body.ops, handed, vectors)
        kept = [(op, vectors.get(op.results[0])) for op in loop.body.ops if op.results and op.results[0] in needed]
        for trip in range(trips):
            env = dict(zip(loop.body.args, (builder.const(trip, loop.body.args[0].type), *carried), strict=True))
            for op, vector in kept:
                if vector is None:
                    self._clone(op, env)
                else:
                    env[op.results[0]] = builder.extract(vector, trip)
            carried = tuple(self._read(env, value) for value in handed)
        return carried

    def _vectorized(self, op: For, plan: Plan) -> tuple[Value, ...]:
        """Emit `op` with the run's loops of `plan` unrolled over vectors; its results."""
        if plan[0][0] is op:
            return self._unrolled(op, plan[0][1])
        self.unrolling.update((loop.results[0], runs) for loop, runs in plan)
        results = tuple(map(self.fresh, op.results))
        self._enter(replace(op, results=results))
        return results

    def _version(self, op: For, plan: Plan) -> None:
        """`op` as `if every run of `plan` starts aligned: op over vectors, else: op as it was`."""
        builder = self.builder
        around = None if plan[0][0] is op else op
        with builder.at(op.span):
            starts = [self._aligned(load, loop, around) for loop, runs in plan for load in runs]
            with builder.region() as orelse:
                builder.yield_(*self._fresh(op))
            with builder.region() as then:
                builder.yield_(*self._vectorized(op, plan))
            aligned = reduce(lambda lhs, rhs: builder.binary(Arith.LAND, lhs, rhs), starts)
            builder.emit(If(aligned, then.region, orelse.region, results=op.results))
        for loop, runs in plan:
            names, trips = ", ".join(sorted({str(load.ptr.name) for load in runs})), self._trips(loop)
            where = "it" if around is None else "the loop around it, whose trips keep their alignment"
            why = f"each of its {trips} trips reads the next element of {names}, checked aligned before {where}"
            self.decisions.append(Decision("runs", RUN_OF_LOADS, why, loop.span, value=f"{trips} elements"))

    def visit_For(self, op: For) -> None:
        if op.results and op.results[0] in self.unrolling:
            self._bind_unrolled(op, self.unrolling.pop(op.results[0]))
        elif plan := self._held(op):
            self._version(op, plan)
        elif self.depth == 0 and (runs := self._runs(op)):
            self._version(op, [(op, runs)])
        else:
            self._enter(op)

    def visit_While(self, op: While) -> None:
        self._enter(op)


def _made_of(ops: Sequence[Op], values: Iterable[Value], replaced: Mapping[Value, Value]) -> set[Value]:
    """The results of the operations of `ops` that `values` are made of.

    A result `replaced` is one of them, but what its operation reads is not."""
    made = {result: op for op in ops for result in op.results}
    found: set[Value] = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        if value in made and value not in found:
            found.update(made[value].results)
            pending.extend(() if value in replaced else made[value].operands())
    return found
