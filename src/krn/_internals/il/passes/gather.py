"""The reads of several trips of a serial loop, sent together.

A thread that reads one element a trip waits for memory once a trip. Here one trip of the new loop reads what
`Target.reads_ahead` trips of the old one read, then runs those trips in their order, so every result keeps its bits. An
argmax over the middle axis of 100 x 100 x 100 float16 values went from 29.6 to 6.0 us on an M5 Ultra (2026-12-23)."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from ..builder import Rewriter
from ..context import Context, Pass
from ..ops import Binary, Cast, Const, Extract, For, If, Index, Load, Math, Op, Pack, Select, Unary, Yield
from ..regions import Decision, Kernel, Region, walk
from ..types import Level, PtrType, Space
from ..values import ConstValue, Value

COMPUTES = (Binary, Cast, Const, Extract, If, Index, Load, Math, Pack, Select, Unary, Yield)
MOST = 1024
"""The most operations the trips run together may come to."""

type Known = dict[tuple[Op, tuple[str, ...]], tuple[Value, ...]]


class GatherPass(Pass):
    """Rewrites each serial loop by 1 that only reads and computes, and reads launch tensors where its index says."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        rewrite = _Gathered(kernel, context.target.reads_ahead)
        made = rewrite.run(kernel) if context.target.reads_ahead else kernel
        return replace(made, decisions=(*made.decisions, *rewrite.decisions)) if rewrite.decisions else kernel


class _Gathered(Rewriter):
    """The rewrite of one kernel, `ahead` trips at a time."""

    def __init__(self, kernel: Kernel, ahead: int) -> None:
        self.ahead = ahead
        self.constants: dict[Value, ConstValue] = {
            op.results[0]: op.value for op in walk(kernel.body) if isinstance(op, Const)
        }
        self.decisions: list[Decision] = []

    def visit_For(self, op: For) -> None:
        stages, late = self._stages(op)
        trips = min(self.ahead, MOST // max(sum(1 for _ in walk(op.body)), 1))
        reads = sum(map(_reads_tensor, (each for stage in stages for each in stage)))
        if not reads or trips < 2:
            self.copy(op)
            return
        with self.builder.at(op.span):
            self._together(op, stages, late, trips)
        why = f"a thread sends the reads of {trips} trips before it waits for the first, then runs them in order"
        self.decisions.append(Decision("gather", "reads of a serial loop", why, op.span, value=f"{trips} trips"))

    def _stages(self, loop: For) -> tuple[list[list[Op]], list[Op]]:
        """The operations of `loop` that no carried value reaches, by how many reads in turn each waits for, and the
        rest. A loop that may not be taken has none of the first."""
        serial = loop.level is Level.SERIAL and self.constants.get(loop.step) == 1
        if not serial or not all(isinstance(each, COMPUTES) for each in walk(loop.body)):
            return [], []
        waits: dict[Value, int | None] = dict.fromkeys(loop.body.args[1:])
        stages: defaultdict[int, list[Op]] = defaultdict(list)
        late: list[Op] = []
        for op in loop.body.ops:
            before = [waits.get(value, 0) for value in op.operands()]
            known = [each for each in before if each is not None]
            if isinstance(op, If | Yield) or len(known) < len(before):
                waits.update(dict.fromkeys(op.results))
                late.append(op)
                continue
            stage = max(known, default=0)
            stages[stage].append(op)
            waits[op.results[0]] = stage + _reads_tensor(op)
        return [stages[stage] for stage in sorted(stages)], late

    def _together(self, op: For, stages: Sequence[Sequence[Op]], late: Sequence[Op], trips: int) -> None:
        """Emit `op` with `trips` of its trips to one of its own: their stages in turn, then the rest trip by trip.

        A trip past the last reads what the last one reads, and what it computes is dropped."""
        build, index = self.builder, op.body.args[0]
        start, stop = self.lookup(op.start), self.lookup(op.stop)
        inits = tuple(map(self.lookup, op.inits))
        step = build.const(trips, index.type)
        with build.for_(Level.SERIAL, start, stop, step, inits=inits, name=index.name or "i") as loop:
            left = self._left(stop, loop.index, trips)
            end = build.sub(left, build.const(1, index.type))
            known: Known = {}
            inside: list[Value] = []
            copies: list[dict[Value, Value]] = []
            for trip in range(trips):
                offset = build.const(trip, index.type)
                inside.append(build.lt(offset, left))
                copies.append({index: build.add(loop.index, build.select(inside[-1], offset, end))})
            for stage in stages:
                for env in copies:
                    for each in stage:
                        self._clone(each, env, known)
            carried = loop.carried
            for trip, env in enumerate(copies):
                env.update(zip(op.body.args[1:], carried, strict=True))
                for each in late[:-1]:
                    self._clone(each, env, known)
                handed = tuple(self._read(env, value) for value in late[-1].operands())
                carried = tuple(
                    new if trip == 0 or new is old else build.select(inside[trip], new, old)
                    for new, old in zip(handed, carried, strict=True)
                )
            loop.yield_(*carried)
        for old, new in zip(op.results, loop.results, strict=True):
            self.bind(old, new)

    def _left(self, stop: Value, index: Value, trips: int) -> Value:
        """The trips from `index` on, up to `trips`. There is one at least, or the loop would have ended: saying so
        bounds the index of each read for the passes after this one."""
        build = self.builder
        one, most, left = build.const(1, index.type), build.const(trips, index.type), build.sub(stop, index)
        left = build.select(build.lt(left, most), left, most)
        return build.select(build.lt(one, left), left, one)

    def _clone(self, op: Op, env: dict[Value, Value], known: Known) -> None:
        """Emit `op` over the values of `env`, or take the results of an equal operation before it."""
        made = op.map_operands(lambda value: self._read(env, value))
        if isinstance(op, If | Yield):
            made = made.map_regions(lambda region: self._arm(region, env, known))
            results = tuple(map(self.fresh, op.results))
            self.builder.emit(replace(made, results=results))
        else:
            key = replace(made, results=()), tuple(str(value.type) for value in op.results)
            if key not in known:
                known[key] = tuple(map(self.fresh, op.results))
                self.builder.emit(replace(made, results=known[key]))
            results = known[key]
        env.update(zip(op.results, results, strict=True))

    def _arm(self, region: Region, env: dict[Value, Value], known: Known) -> Region:
        """The arm `region` of a branch over the values of `env`, whose own values stay inside it."""
        env, known = dict(env), dict(known)
        with self.builder.region() as scope:
            for op in region.ops:
                self._clone(op, env, known)
        return scope.region

    def _read(self, env: dict[Value, Value], value: Value) -> Value:
        return env.get(value, self.lookup(value))


def _reads_tensor(op: Op) -> bool:
    return isinstance(op, Load) and isinstance(op.ptr.type, PtrType) and op.ptr.type.space is Space.GLOBAL


__all__ = ["GatherPass"]
