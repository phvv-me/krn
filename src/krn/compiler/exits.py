"""Which exits of a kernel can leave a barrier waiting, and which collectives some threads of their group never reach.

An uncaught `raise` ends its lane. The other lanes of the block that still have a barrier ahead, or come back to one
through a loop, then wait for it forever. `check_exits` refuses such an exit at capture, naming the raise and the
barrier it would strand, unless no barrier can follow it, every lane of the block takes it together (its path depends
only on block-uniform values), or the kernel is tiled. A `try` region that contains a barrier is refused as a whole,
since a handler would resume some lanes past it. A compiler-generated check (a checked operation) that would be refused
is deferred instead: its lane records the error and keeps reaching the barriers (`deferred_checks`).

The same walk judges each collective by its path, as `#group-uniform` states: a block operation needs a path that is
block-uniform, a warp operation one that is warp-uniform (the same, plus `warp.index()`). Krn's own code is exempt, and
a tiled kernel is exempt from the warp rule only. A helper call that joins a collective under a runtime `if` is judged
by the conditions around the call, which capture records as a `Join`, so that the refusal names the helper.
"""

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from .._internals import operation
from .._internals.dataclass import value
from ..errors import CaptureError, Span
from .blocks import KRN_PACKAGE
from .ir import (
    Accumulate,
    Assign,
    Binary,
    Blocked,
    Cast,
    Const,
    Conv,
    Dim,
    Expr,
    For,
    Handler,
    If,
    Intrinsic,
    Kernel,
    Local,
    Math,
    Pad,
    Param,
    Raise,
    Reduce,
    Relayout,
    Reraise,
    Select,
    Stmt,
    Sync,
    Transpose,
    Try,
    Unary,
    Var,
    While,
    is_elementwise,
)
from .lanes import keepdims_broadcast
from .signature import GROUPS, group_of
from .space import closed, expressions, nested, single_assignments
from .validity import children, walk

EXIT_REFUSAL = (
    "this raise can end some lanes of a block while the others wait at the barrier at {barrier}; "
    "move the check after the barrier, make its condition block-uniform, or handle the error before the barrier"
)
TRY_REFUSAL = (
    "a barrier inside a try region is not admitted: move the barrier outside the try (the barrier is at {barrier})"
)
TILE_REFUSAL = (
    "a {name} sits under the condition at line {line}, which some lanes of the block may not share, so those lanes "
    "would skip its barriers; hoist the {name} out of the condition, or make the condition uniform (a constant, a "
    "kernel argument or a block index)"
)
UNIFORM_INTRINSICS = (
    "block.index.",
    "block.dim.",
    "grid.dim.",
    "cluster.dim_blocks.",
    "cluster.block_index.",
    "grid.block_rank",
)
WARP_UNIFORM_INTRINSICS = (*UNIFORM_INTRINSICS, "warp.index")  # every lane of a warp shares its index
GRID_UNIFORM_INTRINSICS = ("block.dim.", "grid.dim.", "cluster.dim_blocks.")  # the same in every block of the grid
UNIFORM_FOR_GROUP = {"warp": WARP_UNIFORM_INTRINSICS, "block": UNIFORM_INTRINSICS, "grid": GRID_UNIFORM_INTRINSICS}
PARTICIPANT_SOURCES = frozenset(
    {"warp.active_mask", "warp.ballot", "warp.match_any", "warp.match_all"}
)  # the lanes named
QUERIES = frozenset({"warp.active_mask"})  # the lanes executing now: a query that joins nothing, so it is never refused
JOIN_REFUSAL = "`{name}` joins a barrier or a collective, so every thread of its group must reach it, but this {place}"
BRANCH_PLACE = "call is under a runtime `if` that some threads skip: move the call out of the branch"
GUARD_PLACE = (
    "call is under a runtime `if` or a loop bound that some threads skip: move the call out of the branch or the loop"
)
LOOP_PLACE = "call is in a loop whose trip count some threads do not share: move the call out of the loop"


@value
class Join:
    """A helper call that joins a collective under a runtime `if`, as capture saw it: the conditions around the call.
    Their uniformity is judged once the kernel is complete, since a local they read may be assigned later."""

    site: Span
    name: str
    group: str  # the threads that must all reach it: "warp", "block" or "grid"
    guards: tuple[Expr, ...]


@value
class _Path:
    """Where a statement sits: whether every lane of its block takes that path, whether every lane of its warp does and
    every block of the grid does, whether a loop whose bound some threads do not share encloses it, and the handlers of
    each enclosing `try` whose body holds it, since an error raised there may be caught by one of them. `handled` holds
    the classes of each enclosing handler, outermost first, which a bare `raise` re-raises. `guard` is the outermost
    branch, loop or handler whose condition some lanes of the block may not share; None while every lane takes the path,
    which is exactly when `uniform` holds."""

    uniform: bool
    warp: bool
    grid: bool
    looped: bool
    catchers: tuple[tuple[Handler, ...], ...]
    handled: tuple[tuple[type[BaseException], ...], ...] = ()
    guard: Span | None = None


def check_exits(kernel: Kernel, joins: Sequence[Join] = ()) -> None:
    """Raise CaptureError at the first exit that could strand a barrier, the first `try` region that contains one, or
    the first helper call that joins a collective under a branch its group does not share. A tiled kernel is exempt
    from the warp rule only."""
    definitions = single_assignments(kernel.body)
    if refused := [j for j in joins if not _exempt(kernel, j.group) and not _join_uniform(j, definitions)]:
        first = min(refused, key=lambda join: (join.site.line, join.site.col))
        raise CaptureError(first.site, JOIN_REFUSAL.format(name=first.name, place=GUARD_PLACE))
    _check_participant_masks(kernel, definitions)
    _raise_first(_walk(kernel).failures)


def check_tile_collectives(kernel: Kernel) -> None:
    """Raise CaptureError at the first tile collective that sits under a path some lanes of its block do not take. It
    is a limit of today's lowering, which stages every tile collective through barriers and needs block-uniform paths,
    so only that lowering asks (`compiler.inline.for_lowering`): the IL path places a reduction per thread, group or
    block by the size class of its extent, and its planned verifier owns the uniformity there."""
    _raise_first(_walk(kernel).tiles)


# The participant mask of a warp operation: the fourth argument of the shuffles (the lane mask or delta is the second,
# and stays per lane), the first of the ballot, the second of the reductions.
PARTICIPANT_MASK_ARGUMENT: Mapping[str, int] = {
    "warp.shfl": 3,
    "warp.shfl_up": 3,
    "warp.shfl_down": 3,
    "warp.shfl_xor": 3,
    "warp.ballot": 1,
}
LANE_VARYING = ("warp.lane", "thread.", "block.thread_rank", "grid.thread_rank")  # what differs between the lanes
MASK_REFUSAL = (
    "`{name}` takes a participant mask that the lanes it names must share, but this mask reads the lane index or a "
    "thread index: compute it from values every lane shares, such as a ballot or a constant; for a tile of lanes use "
    "`Tile.mask()`, since a mask made by shifting the lane index (such as lane >> 3) is refused even where it is the "
    "same within a tile"
)


def _participant_mask_index(name: str) -> int | None:
    if name.startswith("warp.reduce_"):
        return 1
    return PARTICIPANT_MASK_ARGUMENT.get(name)


def varies_by_lane(e: Expr, definitions: Mapping[str, Expr], seen: frozenset[str] = frozenset()) -> bool:
    """Whether `e` provably differs between the lanes of a warp: it reads the lane index or a thread index, through the
    locals `definitions` assigns once. A load or a local it does not name is not provably varying, so it is not
    refused."""
    match e:
        case Intrinsic(name=name):
            return name.startswith(LANE_VARYING)
        case Var(name=name) if name in definitions and name not in seen:
            return varies_by_lane(definitions[name], definitions, seen | {name})
        case Unary(operand=inner) | Cast(operand=inner):
            return varies_by_lane(inner, definitions, seen)
        case Binary(lhs=lhs, rhs=rhs):
            return varies_by_lane(lhs, definitions, seen) or varies_by_lane(rhs, definitions, seen)
        case Select(cond=cond, then=then, orelse=orelse):
            return any(varies_by_lane(part, definitions, seen) for part in (cond, then, orelse))
    return False


def _check_participant_masks(kernel: Kernel, definitions: Mapping[str, Expr]) -> None:
    """Refuse, at the first warp operation the user wrote, a participant mask that provably differs between its lanes.
    krn's own library masks are exempt: a sub-warp tile's mask reads the lane index only to take its tile's base, so
    every lane of that tile computes the same mask (`Tile.mask`, frontend/groups/cg.py)."""
    for statement in walk(kernel.body):
        for expression in expressions(statement):
            for found in nested(expression):
                if not isinstance(found, Intrinsic) or (index := _participant_mask_index(found.name)) is None:
                    continue
                if found.span is not None and _in_library(found.span):
                    continue
                if index < len(found.args) and varies_by_lane(found.args[index], definitions):
                    raise CaptureError(found.span, MASK_REFUSAL.format(name=found.name))


def check_collectives(kernel: Kernel, warp_size: int) -> None:
    """Raise CaptureError at the first collective of the body that some threads of its group do not reach. This is a
    backend admission rule, not a capture rule: a divergent collective still captures, and the backend refuses it.
    A tiled kernel is exempt from the warp rule only."""
    _raise_first(_walk(kernel, warp_size).collectives)


def deferred_checks(kernel: Kernel) -> frozenset[int]:
    """The raise sites of the generated checks that Rule 5 defers: a check that Rule 2 would refuse, since a barrier
    follows it on a path not every lane takes. Its failing lane records the error and keeps reaching the barriers,
    with its later stores, atomics and raises suppressed, and leaves at the end of the kernel. Backends read it."""
    return frozenset(_walk(kernel).deferred)


def _walk(kernel: Kernel, warp_size: int = 0) -> _Exits:
    checker = _Exits(kernel, warp_size)
    checker.block(kernel.body, None, _Path(uniform=True, warp=True, grid=True, looped=False, catchers=()))
    return checker


def _single_definitions(body: tuple[Stmt, ...]) -> dict[str, Expr]:
    """The locals assigned exactly once anywhere in the body, nested statements included, with their values. A mask is
    read through them, since a coalesced group's members are assigned inside the branch that forms the group."""
    assigned = Counter(s.var.name for s in walk(body) if isinstance(s, Assign))
    return {s.var.name: s.value for s in walk(body) if isinstance(s, Assign) and assigned[s.var.name] == 1}


def declares_participants(mask: Expr, definitions: Mapping[str, Expr], warp_size: int) -> bool:
    """Whether a warp operation's mask names its participants rather than the warp: an explicit `mask=`, the members of
    a coalesced group, or the lanes a vote selected, even when the vote's predicate reads the lane index. The default
    mask (every lane of the warp) does not, and neither a mask computed from the lane index alone, which is a static
    partition and follows the uniform rule over its own lanes. A mask of unknown provenance does not either, so it is
    refused where a branch leaves some of its lanes out."""
    resolved = closed(mask, definitions)
    found = list(nested(resolved))
    if any(isinstance(node, Intrinsic) and node.name in PARTICIPANT_SOURCES for node in found):
        return True
    if any(isinstance(node, Intrinsic) and node.name == "warp.lane" for node in found):
        return False
    if not isinstance(resolved, Const):
        return False
    if not warp_size:  # no target: any mask but none names participants
        return resolved.value != 0
    full = (1 << warp_size) - 1  # the bits beyond the warp's lanes name no lane, so a 32-bit full mask is full on a CPU
    return int(resolved.value) & full != full


def _raise_first(failures: Sequence[tuple[Span, str]]) -> None:
    if failures:
        span, message = min(failures, key=lambda failure: (failure[0].line, failure[0].col))
        raise CaptureError(span, message)


def _join_uniform(join: Join, definitions: Mapping[str, Expr]) -> bool:
    return all(is_uniform(guard, UNIFORM_FOR_GROUP[join.group], definitions) for guard in join.guards)


def _exempt(kernel: Kernel, group: str) -> bool:
    """Whether a tiled kernel's collective of `group` is exempt: only the warp group, since a block or grid barrier that
    some threads skip strands the others on every target."""
    return kernel.tiled and group == "warp"


def tile_collective(statement: Stmt) -> str | None:
    """The tile collective the statement makes, named for its refusal, or None. A matrix product is one as a statement;
    the others are one in an expression of the statement itself, not in its nested statements. Each one stages or
    exchanges its operands through barriers that every lane must reach: a reduction, block template, relayout,
    transpose, pad or convolution, and a broadcast read of a keepdims tile."""
    if isinstance(statement, Accumulate):
        return "matrix product"
    for expression in expressions(statement):
        for found in nested(expression):
            match found:
                case Reduce(op=op):
                    return f"{op.name.lower()} reduction"
                case Blocked(template=template):
                    return f"`{template}` block"
                case Relayout():
                    return "relayout"
                case Transpose():
                    return "transpose"
                case Pad():
                    return "pad"
                case Conv():
                    return "convolution"
                case Binary() | Cast() | Local() | Math() | Select() | Unary() if _reads_keepdims(found):
                    return "keepdims broadcast"
    return None


def _reads_keepdims(expression: Expr) -> bool:
    """Whether an elementwise expression reads a tile variable of a keepdims shape, spread over the expression's own
    shape: the broadcast the printer stages through shared memory, as `v - m` is once `m` holds a keepdims maximum."""
    return any(
        isinstance(part, Var) and keepdims_broadcast(part.shape, expression.shape) for part in children(expression)
    )


def _in_library(span: Span) -> bool:
    return Path(span.file).resolve().is_relative_to(KRN_PACKAGE)


class _Exits:
    """One walk over the body backwards, so every statement knows the first barrier that follows it in body order."""

    def __init__(self, kernel: Kernel, warp_size: int = 0) -> None:
        self.kernel = kernel
        self.definitions = single_assignments(kernel.body)
        self.anywhere = _single_definitions(kernel.body)
        self.warp_size = warp_size
        self.failures: list[tuple[Span, str]] = []  # the exits and `try` regions that strand a barrier
        self.collectives: list[tuple[Span, str]] = []  # the collectives some threads of their group do not reach
        self.tiles: list[tuple[Span, str]] = []  # the tile collectives under a path some lanes of the block skip
        self.deferred: set[int] = set()  # the raise sites of generated checks that run deferred, Rule 5
        self.barriers: dict[int, bool] = {}  # whether each statement is a barrier, by its identity

    def block(self, body: tuple[Stmt, ...], after: Span | None, path: _Path) -> Span | None:
        """The first barrier reached from the top of `body`; `after` is the first one reached once `body` ends."""
        reach = after
        for statement in reversed(body):
            reach = self.statement(statement, reach, path)
        return reach

    def statement(self, statement: Stmt, after: Span | None, path: _Path) -> Span | None:
        own = statement.span if self.collective(statement) else None
        if own is not None:
            self.join(statement, path)
        self.tile_join(statement, path)
        match statement:
            case Raise() | Reraise():
                self.exit(statement, after, path)
            case If(cond=cond, then=then, orelse=orelse):
                inner = self.enter(path, statement, (cond,))
                then_reach = self.block(then, after or self.first_barrier(orelse), inner)
                else_reach = self.block(orelse, after or self.first_barrier(then), inner)
                return own or then_reach or else_reach
            case For(lo=lo, hi=hi, body=body):
                inner = self.enter(path, statement, (lo, hi), loop=True)
                reached = self.loop(body, after, inner, own)
                return own or reached
            case While(cond=cond, body=body):
                inner = self.enter(path, statement, (cond,), loop=True)
                reached = self.loop(body, after, inner, own)
                return own or reached
            case Try():
                return self.region(statement, after, path)
        return own or after

    def enter(self, path: _Path, construct: Stmt, guards: tuple[Expr, ...], loop: bool = False) -> _Path:
        """The path inside a branch or a loop whose conditions or bounds are `guards`. A branch or loop that krn's own
        code writes does not narrow the warp path: a library span is exempt from the collective rule, so its warp
        operations are judged by the user's branches and loops around the call alone."""
        own_uniform = all(self.uniform(guard) for guard in guards)
        warp = path.warp and (_in_library(construct.span) or all(self.warp_uniform(guard) for guard in guards))
        grid = path.grid and all(is_uniform(guard, GRID_UNIFORM_INTRINSICS, self.definitions) for guard in guards)
        guard = path.guard if path.guard is not None or own_uniform else construct.span
        return dataclasses.replace(
            path,
            uniform=path.uniform and own_uniform,
            warp=warp,
            grid=grid,
            looped=path.looped or (loop and not own_uniform),
            guard=guard,
        )

    def tile_join(self, statement: Stmt, path: _Path) -> None:
        """A tile collective (see `tile_collective`) synchronizes the lanes of its block on NVIDIA, so every lane must
        reach it. It is recorded under a path that some lanes of the block do not take, whatever the target, for the
        lowering that stages it (`check_tile_collectives`). Tiled kernels are not exempt, since every thread computes
        the tiles."""
        if path.guard is None or (name := tile_collective(statement)) is None:
            return
        self.tiles.append((statement.span, TILE_REFUSAL.format(name=name, line=path.guard.line)))

    def join(self, statement: Stmt, path: _Path) -> None:
        """A collective needs every thread of its group to reach it: a warp operation every thread of the warp, a block
        operation every thread of the block, a grid operation every block. A tiled kernel is exempt from the warp rule
        only, so a block.sync under a thread's own branch is refused on every target. Krn's own code is exempt from its
        barriers and from the warp rule for its own branches and loops; a user's branch or loop around a call into
        krn's code still decides which lanes reach its warp operations."""
        library = _in_library(statement.span)
        if (scoped := self.scope(statement, warps_only=library)) is None:
            return
        name, group = scoped
        if _exempt(self.kernel, group):
            return
        reached = {"warp": path.warp, "block": path.uniform, "grid": path.grid}[group]
        if reached:
            return
        place = LOOP_PLACE if path.looped else BRANCH_PLACE
        self.collectives.append((statement.span, JOIN_REFUSAL.format(name=name, place=place)))

    def scope(self, statement: Stmt, *, warps_only: bool = False) -> tuple[str, str] | None:
        """The collective a statement joins, and the widest group it needs; None when every collective it makes names
        its own participants, or is a query. `warps_only` keeps the warp operations, which a static partition makes."""
        # On a one-lane warp a block collective of krn's code has no warp operation to find, so its barrier is the join
        if isinstance(statement, Sync) and (not warps_only or self.warp_size == 1):
            return "block.sync", "block"
        checked = [
            found
            for expression in expressions(statement)
            for found in nested(expression)
            if isinstance(found, Intrinsic)
            and not is_elementwise(found)
            and operation.is_collective(found.name)
            and (group_of(found.name) == "warp" or not warps_only)
            and self.checked(found)
        ]
        if not checked:
            return None
        group = max((group_of(found.name) for found in checked), key=GROUPS.index)
        return next(found.name for found in checked if group_of(found.name) == group), group

    def checked(self, found: Intrinsic) -> bool:
        """Whether an intrinsic must be reached by every thread of its group. A warp operation takes its participants
        from its last operand, the mask, unless that mask is the warp's default."""
        if found.name in QUERIES:
            return False
        if not found.name.startswith("warp.") or not found.args:
            return True
        return not declares_participants(found.args[-1], self.anywhere, self.warp_size)

    def loop(self, body: tuple[Stmt, ...], after: Span | None, path: _Path, head: Span | None) -> Span | None:
        """A loop repeats its body and its condition, so any barrier in them follows an exit in the body."""
        again = head or self.first_barrier(body)
        self.block(body, again or after, path)
        return again or after

    def region(self, node: Try, after: Span | None, path: _Path) -> Span | None:
        """A `try` region: its handlers run for the lanes that raised, its `else` for the lanes that did not, and its
        `final` for all of them. None of its parts may hold a barrier."""
        if (barrier := self.first_barrier((node,))) is not None:
            self.failures.append((node.span, TRY_REFUSAL.format(barrier=barrier)))
            return after
        final = self.block(node.final, after, path)
        lanes_apart = dataclasses.replace(
            path, uniform=False, warp=False, grid=False, guard=node.span if path.guard is None else path.guard
        )
        orelse = self.block(node.orelse, final, lanes_apart)
        for handler in node.handlers:
            self.block(handler.body, final, dataclasses.replace(lanes_apart, handled=(*path.handled, handler.classes)))
        guarded = dataclasses.replace(path, catchers=(*path.catchers, node.handlers))
        return self.block(node.body, orelse, guarded)

    def exit(self, statement: Raise | Reraise, after: Span | None, path: _Path) -> None:
        if isinstance(statement, Raise) and statement.cond is not None:  # a masked raise never ends its lane early
            self.deferred.add(statement.site.id)
            return
        if after is None or path.uniform or self.kernel.tiled or self.caught(statement, path):
            return
        if isinstance(statement, Raise) and statement.generated:  # Rule 5: the lane records and keeps reaching barriers
            self.deferred.add(statement.site.id)
            return
        self.failures.append((statement.span, EXIT_REFUSAL.format(barrier=after)))

    def caught(self, statement: Raise | Reraise, path: _Path) -> bool:
        """Whether an enclosing `try` catches the error. A bare `raise` re-raises the classes of its handler, so an
        outer handler catches it only when it catches each of them. Directly in a finally block the error may be the
        pending one, whose classes are not known here, so it counts as uncaught."""
        outer = [cls for handlers in path.catchers for handler in handlers for cls in handler.classes]
        if isinstance(statement, Reraise):
            if statement.depth is None or statement.empty is not None:
                return False
            return all(any(issubclass(cls, catcher) for catcher in outer) for cls in path.handled[statement.depth - 1])
        assert self.kernel.errors is not None, "a raise is captured only in a kernel with a failure transport"
        classes = self.kernel.errors.classes
        return any(classes.matches(statement.site.class_id, cls) for cls in outer)

    def first_barrier(self, body: tuple[Stmt, ...]) -> Span | None:
        """The first barrier of `body` in source order, the statements nested in it included."""
        return next((statement.span for statement in walk(body) if self.collective(statement)), None)

    def collective(self, statement: Stmt) -> bool:
        """Whether the statement is a barrier or calls a collective operation, not counting nested statements. The
        answer is kept, since `first_barrier` asks it again for each `if` around the statement."""
        if (known := self.barriers.get(id(statement))) is None:
            known = self.barriers[id(statement)] = isinstance(statement, Sync) or any(
                isinstance(found, Intrinsic) and not is_elementwise(found) and operation.is_collective(found.name)
                for expression in expressions(statement)
                for found in nested(expression)
            )
        return known

    def uniform(self, e: Expr) -> bool:
        return is_uniform(e, definitions=self.definitions)

    def warp_uniform(self, e: Expr) -> bool:
        return is_uniform(e, WARP_UNIFORM_INTRINSICS, self.definitions)


def is_uniform(
    e: Expr,
    intrinsics: tuple[str, ...] = UNIFORM_INTRINSICS,
    definitions: Mapping[str, Expr] | None = None,
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Whether every lane of a group computes the same value for `e`: constants, parameters, tensor dimensions, the
    geometry named by `intrinsics`, and the locals `definitions` assigns once from such values. A load, a thread index,
    an atomic and an `items` loop variable are not uniform, and neither is a local that `definitions` does not name."""
    match e:
        case Const() | Param() | Dim():
            return True
        case Intrinsic(name=name):
            return name.startswith(intrinsics)
        case Var(name=name) if definitions and name in definitions and name not in seen:
            return is_uniform(definitions[name], intrinsics, definitions, seen | {name})
        case Unary(operand=inner) | Cast(operand=inner):
            return is_uniform(inner, intrinsics, definitions, seen)
        case Binary(lhs=lhs, rhs=rhs):
            return is_uniform(lhs, intrinsics, definitions, seen) and is_uniform(rhs, intrinsics, definitions, seen)
        case Select(cond=cond, then=then, orelse=orelse):
            return all(is_uniform(part, intrinsics, definitions, seen) for part in (cond, then, orelse))
    return False
