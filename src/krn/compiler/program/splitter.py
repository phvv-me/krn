import ast
import copy
import itertools
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import partial

from ...errors import CaptureError
from ...facts.targets import Target
from ..comprehension import substituted
from ..constants import COMPOSED, LOAD, PRIVATE
from ..dtypes import F32
from ..ir import TensorType
from ..source import Module
from ..whole.arrays import bind_names, is_placed
from ..whole.flow import bound_by, exposed, names, nodes_of, reads_of
from ..whole.spreads import Spreads
from .constants import EMPTY, ONCE
from .errors import StepError
from .folds import Folds
from .keyed import Keyed, Unkeyed
from .parts import Program
from .scope import Scope
from .syntax import assigned, assignment, leaving, looped, needs, placed, spelled
from .writer import Writer

LAUNCH_WALK = 1024
RAISES = (ast.Assert, ast.FloorDiv, ast.Mod, ast.Raise)
HOLDING = (ast.For, ast.FunctionDef, ast.If, ast.While)
FILLED = {"empty": None, "empty_like": None, "full": None, "ones": 1, "ones_like": 1, "zeros": 0, "zeros_like": 0}

type Shared = tuple[ast.expr, Callable[[], None]]


class Splitter:
    """Cuts the body of a kernel into steps.

    A number that costs a few operations stays text, which each step that needs it computes again. Every other value
    that a later step needs is made by a step of its own: an array as it is, a number as an array of one element.

    around: what was text before the innermost loop of Python's, and the names that its next pass or its end needs."""

    def __init__(self, scope: Scope, fresh: Iterator[int]) -> None:
        self.scope, self.writer = scope, Writer(scope, fresh)
        self.folds = Folds(self.writer)
        self.around: tuple[Sequence[ast.stmt], Collection[str]] = ((), ())

    def _alike(self, loop: ast.For, rest: Sequence[ast.stmt]) -> Shared | None:
        """When a loop is faster after what each of its passes does alike, and what adds the steps of that.

        None where none of it goes over an array. It runs once and before the passes, so it holds nothing that an item
        may raise for, and nothing that may raise stands before it."""
        scope, body, again = self.scope, loop.body, True
        moving = {*names(loop.target), *exposed(body, names(loop.target)) & assigned(loop), *scope.stored(loop)}
        once = [
            each
            for each in body
            if isinstance(each, ast.Assign | ast.AugAssign | ast.For | ast.While)
            and not (scope.stored(each) or any(isinstance(own, (*RAISES, ast.Expr)) for own in ast.walk(each)))
        ]
        while again:
            moving = moving.union(*(assigned(each) for each in body if each not in once))
            alike = [each for each in once if (needs(each) | assigned(each)).isdisjoint(moving)]
            again, once = len(alike) < len(once), alike
        last = max(map(body.index, once), default=0)
        before = nodes_of(each for each in body[:last] if each not in once)
        pays = self._repeats(loop, once) if any(map(self._is_long, once)) else None
        if pays is None or any(isinstance(each, RAISES) for each in before):
            return None
        last = copy.copy(loop)
        last.body = [each for each in body if each not in once]
        return pays, partial(self.block, [*once, last], rest)

    def _allocate(self, name: str, how: str, made: ast.Call, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add an array that Python allocates, and the step that fills it where it starts from a number."""
        scope, writer, (shape, *others) = self.scope, self.writer, made.args or [ast.Constant(None)]
        if not made.args or (others and how != "full") or scope.reads_device(shape):
            raise CaptureError(scope.module.span(statement), "no array that a program holds")
        like = ast.unparse(shape).removesuffix(".shape")
        rank = len(shape.elts) if isinstance(shape, ast.Tuple) else getattr(scope.arrays.get(like), "rank", 1)
        writer.settle({name}, rest, own=False)
        writer.host(shape, "it is the size of an array")
        allocation = ast.Call(ast.Name(EMPTY, LOAD), [shape], [each for each in made.keywords if each.arg == "dtype"])
        writer.parts.append(assignment(name, allocation, statement))
        scope.define(name, TensorType(F32, rank))
        if how not in {"empty", "empty_like"}:
            fill = ast.unparse(others[0]) if others else FILLED[how]
            self._statement(spelled(f"{name}[:] = {fill}", statement), rest)

    def _assign(self, name: str, made: ast.expr, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add what gives `name` its value."""
        scope, writer = self.scope, self.writer
        if isinstance(made, ast.Call) and (how := ast.unparse(made.func).removeprefix("krn.")) in FILLED:
            self._allocate(name, how, made, statement, rest)
        elif not scope.shapes.extents(made):
            self._number(name, made, statement, rest)
        elif isinstance(made, ast.Name):
            writer.settle({name}, rest)
            self._rename([name], [made.id], statement)
        elif scope.shapes.views(made):
            scope.forget(name)
            scope.bound.pop(name, None)
            scope.views = {**scope.views, name: made}
        else:
            writer.make(name, self.folds.folded(made, statement, alone=False), statement, rest)

    def _branch(self, statement: ast.If, rest: Sequence[ast.stmt]) -> None:
        """Add a branch: more text of the numbers it gives, a launch, or a branch of Python around steps."""
        scope, writer, within = self.scope, self.writer, [*statement.body, *statement.orelse]
        if all(isinstance(each, ast.Raise) for each in within) and not scope.runs_on_device(statement.test):
            writer.host(statement.test, "it decides whether the kernel raises")
            writer.parts.append(statement)
        elif (
            scope.stored(*within)
            or any(leaving(statement))
            or any(isinstance(each, ast.Expr | ast.Raise) for each in nodes_of(within))
            or any(map(scope.goes_over, within))
            or not assigned(statement).isdisjoint(scope.arrays)
        ):
            self._choose(statement, rest)
        else:
            self._text(statement, rest)

    def _choose(self, statement: ast.If, rest: Sequence[ast.stmt]) -> None:
        """Add a branch around steps, a launch where the device decides it."""
        scope, writer, leaves = self.scope, self.writer, any(leaving(statement))
        chosen, needed = copy.copy(statement), scope.given(statement) & scope.needed(rest)
        chosen.test = test = self.folds.folded(statement.test, statement, alone=False)
        decided = any(map(scope.reads_device, (test, *scope.closure(test)[0])))
        if decided and not (needed or leaves or any(map(scope.makes, (*statement.body, *statement.orelse)))):
            (launched,) = scope.spread(chosen)
            writer.effect(launched, rest)
            return
        writer.settle(assigned(statement) | scope.stored(statement), [statement, *rest])
        if leaves:
            self._end(*self.around)
        writer.host(test, "it decides which steps run")
        self._ways(chosen, rest)
        writer.parts.append(chosen)

    def _end(self, light: Sequence[ast.stmt], needed: Collection[str]) -> None:
        """Have the program hold each number of `needed` that is text now and was not in `light`."""
        self.writer.hold(each for each in self.scope.light if each not in light and assigned(each) & {*needed})

    def _give(self, returned: Sequence[ast.expr], statement: ast.stmt) -> None:
        """Add what the kernel returns, an expression as an array that a step makes."""
        given: list[ast.expr] = []
        for part in returned:
            if not isinstance(part, ast.Name) or part.id not in self.scope.arrays:
                if not self.scope.shapes.extents(part):
                    raise CaptureError(self.scope.module.span(statement), "krn does not return a scalar")
                name = self.writer.name("given")
                self.writer.make(name, self.folds.folded(part, statement, alone=False), statement, [])
                part = ast.Name(name, LOAD)
            given.append(part)
        if len({*map(ast.unparse, given)}) < len(given):
            raise CaptureError(self.scope.module.span(statement), "a name is returned more than once")
        self.writer.parts.append(ast.Return(ast.Tuple(given, LOAD)))

    def _repeats(self, loop: ast.For, once: Sequence[ast.stmt]) -> ast.expr | None:
        """Whether the passes of a loop take longer over `once` than a launch does, None where only the device knows.

        A thread each walks its arrays, one pass after another where the passes are more than the threads."""
        scope, read = self.scope, sorted(set[str]().union(*map(needs, once)) & self.scope.arrays.keys())
        sizes = [" * ".join(f"{each}.shape[{axis}]" for axis in range(scope.arrays[each].rank)) or "1" for each in read]
        match loop.iter:
            case ast.Call(func=ast.Name(id="range")):
                count = f"len({ast.unparse(loop.iter)})"
            case ast.Call(args=[ast.Name(id=whole)]) if whole in scope.arrays:
                count = f"min({whole}.shape[:{len(names(loop.target))}])"
            case ast.Call(args=[*counts]) if counts and scope.is_parallel(loop.iter):
                count = f"min([{', '.join(map(ast.unparse, counts))}])"
            case _:
                return None
        pays, slots = f"{count} > 1", scope.target.thread_slots
        if sizes and scope.is_parallel(loop.iter):
            pays = f"{count} > 0 and max({slots}, {count}) * max([{', '.join(sizes)}]) > {slots * LAUNCH_WALK}"
        test = placed(ast.parse(pays, mode="eval").body, loop)
        on_device = map(scope.runs_on_device, (test, *scope.closure(test)[0]))
        return None if any(on_device) else test

    def _inner(self, add: Callable[[], None], after: Sequence[ast.stmt]) -> list[ast.stmt]:
        """The steps that `add` adds for a loop or a branch, which leave the program each value that `after` needs."""
        scope, writer = self.scope, self.writer
        outer, light = writer.parts, scope.light
        writer.parts = []
        add()
        self._end(light, scope.needed(after))
        found, writer.parts = writer.parts, outer
        scope.light = [each for each in scope.light if each in light]
        return found

    def _is_long(self, statement: ast.stmt) -> bool:
        """Whether a statement goes over an array, and does not only name a part of one."""
        made = statement.value if isinstance(statement, ast.Assign | ast.AugAssign) else statement
        named = isinstance(made, ast.expr) and self.scope.shapes.extents(made) and self.scope.shapes.views(made)
        return self.scope.goes_over(made) and not named

    def _keyed(self, statement: ast.For, rest: Sequence[ast.stmt]) -> Shared | None:
        """When a loop over keys is faster as passes over the items, and what adds those; None for any other loop."""
        try:
            keyed = Keyed(self.writer, statement)
        except Unkeyed:
            return None
        return keyed.pays(), partial(keyed.add, self.block, rest)

    def _loop(self, statement: ast.For, rest: Sequence[ast.stmt]) -> None:
        """Add a loop: one launch, a fold of its passes, or a loop of Python around the steps in it."""
        scope, writer = self.scope, self.writer
        kept = sorted(scope.given(statement) & scope.needed(rest))
        plain = partial(self._plain, statement, kept, rest)
        if kept or (found := self._alike(statement, rest) or self._keyed(statement, rest)) is None:
            plain()
            return
        pays, shared = found
        writer.settle(scope.stored(statement), [statement, *rest])
        writer.host(pays, "it decides whether the passes share their folds")
        then, other = self._inner(shared, rest), self._inner(plain, rest)
        writer.folds = True
        writer.parts.append(ast.copy_location(ast.If(pays, then, other), statement))

    def _plain(self, statement: ast.For, kept: Sequence[str], rest: Sequence[ast.stmt]) -> None:
        """Add a loop as it is written."""
        scope, parallel = self.scope, self.scope.is_parallel(statement.iter)
        if not parallel and (scope.holds_steps(statement) or scope.gives_parts(statement, kept)):
            self._repeat(statement, rest)
        elif kept:
            self.folds.loop(statement, kept, rest, parallel=parallel)
        else:
            if not parallel or not ast.unparse(statement.iter).endswith("(1)"):
                statement = self.folds.lifted(statement)
            apart = not parallel and scope.holds_loops(statement)
            self.writer.effect(statement, rest, self._tried(statement, rest) if apart else ())

    def _number(self, name: str, made: ast.expr, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add a number: a step of its own where it goes over arrays, else text."""
        scope, writer = self.scope, self.writer
        if scope.reads_device(made) and scope.goes_over(made):
            writer.folds = True
            made = self.folds.folded(made, statement, alone=True)
            writer.numbers([name], [assignment(name, made, statement)], rest)
        else:
            self._text(statement, rest)

    def _rename(self, targets: Sequence[str], sources: Sequence[str], statement: ast.stmt) -> None:
        """Have Python give the names `targets` to what `sources` name."""
        self.writer.parts.append(statement)
        held = [(self.scope.arrays.get(each), each in self.scope.device) for each in sources]
        for name, source, (kind, on_device) in zip(targets, sources, held, strict=True):
            self.scope.join(name, source)
            self.scope.define(name, kind, on_device=on_device)

    def _repeat(self, statement: ast.For | ast.While, rest: Sequence[ast.stmt]) -> None:
        """Add a loop of Python around the steps in its body."""
        scope, loop, after = self.scope, copy.copy(statement), [statement, *statement.orelse, *rest]
        over = statement.iter if isinstance(statement, ast.For) else statement.test
        self.writer.settle(assigned(statement) | scope.stored(statement), [statement, *rest])
        self.writer.host(over, "it decides how often the steps of the loop run")
        scope.enter(statement)
        views, around, self.around = scope.views, self.around, (scope.light, scope.needed(after))
        loop.body, self.around = self._inner(partial(self.block, statement.body, after), after), around
        scope.meet(views)
        loop.orelse = self._inner(partial(self.block, statement.orelse, rest), rest)
        scope.meet(views)
        self.writer.parts.append(loop)

    def _shown(self, statement: ast.stmt) -> ast.stmt:
        """A statement with each view that it reads or adds to in place of the name for it."""
        scope = self.scope
        given = scope.given(statement) if isinstance(statement, HOLDING) else set[str]()
        taken = (each.arg for each in ast.walk(statement) if isinstance(each, ast.arg))
        hidden = given.union(names(statement, ast.Store) - assigned(statement), taken)
        read = reads_of(statement) | (bound_by(statement) if isinstance(statement, ast.AugAssign) else set())
        held = {name: scope.views[name] for name in read & scope.views.keys() - hidden}
        views = {name: view for name, view in held.items() if view is not None and given.isdisjoint(names(view))}
        if lost := sorted(held.keys() - views.keys()):
            raise StepError(
                scope.module.span(statement),
                f"which part of an array `{lost[0]}` stands for here depends on the steps before this line. Instead: "
                f"index the array itself, or keep a copy, as `{lost[0]} = {lost[0]} + 0`, where the name is given",
                folds=self.writer.folds,
            )
        shown = substituted(statement, views) if views else statement
        for each in ast.walk(shown):
            match each:
                case ast.AugAssign(target=ast.Name(id=name)) if name in views:
                    each.target = placed(ast.Subscript(views[name], ast.Slice(), ast.Store()), each)
        return shown

    def _spread(
        self, targets: Sequence[ast.expr], made: ast.expr, statement: ast.stmt, rest: Sequence[ast.stmt]
    ) -> None:
        """Add what gives one value to several targets, or the parts of a tuple to names and places."""
        match targets, made:
            case [ast.Tuple(elts=places) | ast.List(elts=places)], ast.Tuple(elts=parts) | ast.List(elts=parts) if len(
                places
            ) == len(parts):
                pass
            case [_, _, *_], _:
                places, parts = targets, [made]
            case _:
                raise CaptureError(self.scope.module.span(statement), "a step gives a name one value")
        own = [ast.Name(self.writer.name("part"), LOAD) for _ in parts]
        lines = [assignment(name.id, each, statement) for name, each in zip(own, parts, strict=True)]
        pairs = zip(places, own * (len(places) // len(own)), strict=True)
        lines += [ast.copy_location(ast.Assign([place], name), statement) for place, name in pairs]
        self.block(lines, rest)

    def _statement(self, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add the steps of one statement."""
        scope, writer = self.scope, self.writer
        match statement:
            case ast.Pass() | ast.Expr(value=ast.Constant()):
                return
            case ast.Assign(targets=[ast.Name(id=name)], value=made):
                self._assign(name, made, statement, rest)
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as made):
                self._assign(name, made, statement, rest)
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=made) if all(
                isinstance(each, ast.Name) for each in targets
            ):
                self._unpack([*map(ast.unparse, targets)], made, statement, rest)
            case ast.AugAssign(target=ast.Name(id=name), op=op, value=change) if name not in scope.arrays:
                made = ast.BinOp(ast.Name(name, LOAD), op, change)
                self._statement(assignment(name, made, statement), rest)
            case ast.Assign(targets=[ast.Subscript() as target]) | ast.AugAssign(target=target):
                self._store(target, statement, rest)
            case ast.For(orelse=[_, *_]) | ast.While(orelse=[_, *_]) if not any(
                isinstance(end, ast.Break) for each in statement.body for end in leaving(each)
            ):
                loop = copy.copy(statement)
                loop.orelse = []
                self.block([loop, *statement.orelse], rest)
            case ast.For():
                self._loop(statement, rest)
            case ast.While() if scope.stored(statement) or scope.holds_steps(statement) or any(leaving(statement)):
                self._repeat(statement, rest)
            case ast.While(test=test, body=body):
                writer.folds |= any(map(scope.goes_over, (test, *body)))
                writer.numbers(sorted(scope.given(statement) & scope.needed(rest)), [statement], rest)
            case ast.If():
                self._branch(statement, rest)
            case ast.Return(value=ast.Constant(value=None) | None):
                self._give([], statement)
            case ast.Return(value=ast.expr() as made):
                self._give(made.elts if isinstance(made, ast.Tuple) else [made], statement)
            case ast.Break() | ast.Continue():
                self._end(*self.around)
                writer.parts.append(statement)
            case ast.FunctionDef():
                self._text(statement, rest)
            case ast.Assign(targets=targets, value=made) if bound_by(statement):
                self._spread(targets, made, statement, rest)
            case _:
                writer.effect(statement, rest)

    def _store(self, target: ast.expr, statement: ast.Assign | ast.AugAssign, rest: Sequence[ast.stmt]) -> None:
        """Add the step that stores into an array, by one thread where the store is of one element."""
        whole = bool(self.scope.shapes.extents(target))
        self.writer.folds |= not whole and self.scope.goes_over(statement.value)
        stored = copy.copy(statement)
        stored.value = self.folds.folded(statement.value, statement, alone=not whole)
        self.writer.settle(self.scope.stored(statement), [statement, *rest])
        once = [looped(ONCE, "items(1)", [stored], statement)]
        self.writer.step(self.scope.spread(stored) if whole else once)

    def _text(self, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Keep what gives numbers their values as text, which each step that needs one computes again."""
        scope, made = self.scope, assigned(statement)
        self.writer.settle(made, rest, own=False)
        on_device = scope.shapes.reads(statement) or not needs(statement).isdisjoint(scope.device)
        light = scope.light
        for name in made:
            scope.forget(name)
        scope.light = [*light, statement]
        scope.device |= made if on_device else set()

    def _tried(self, statement: ast.For, rest: Sequence[ast.stmt]) -> Sequence[ast.stmt]:
        """What runs in place of a loop that no launch holds: its steps, where they can follow each other."""
        trial = Splitter(self.scope.copied(), self.writer.fresh)
        try:
            trial._repeat(statement, rest)
        except CaptureError:
            trial.writer.parts.clear()
        return trial.writer.parts

    def _unpack(self, targets: Sequence[str], made: ast.expr, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add what gives several names their values at once."""
        scope, writer, read = self.scope, self.writer, names(made)
        if not isinstance(made, ast.Tuple) or not (scope.reads_device(made) or read & scope.arrays.keys()):
            self._text(statement, rest)
        elif all(isinstance(each, ast.Name) for each in made.elts):
            writer.settle({*targets, *read}, [statement, *rest])
            self._rename(targets, [*map(ast.unparse, made.elts)], statement)
        else:
            own = targets if read.isdisjoint(targets) else [writer.name("part") for _ in targets]
            pairs = [*zip(own, made.elts, strict=True)]
            pairs += [(name, ast.Name(each, LOAD)) for name, each in zip(targets, own, strict=True) if name != each]
            self.block([assignment(name, each, statement) for name, each in pairs], rest)

    def _ways(self, branch: ast.If, rest: Sequence[ast.stmt]) -> None:
        """Write both ways through a branch as steps, after which a view stands where both leave it."""
        views, branch.body = self.scope.views, self._inner(partial(self.block, branch.body, rest), rest)
        after, self.scope.views = self.scope.views, views
        branch.orelse = self._inner(partial(self.block, branch.orelse, rest), rest)
        self.scope.meet(after)

    def block(self, statements: Sequence[ast.stmt], after: Sequence[ast.stmt] = ()) -> None:
        """Add the steps of `statements`, which `after` follows."""
        for position, statement in enumerate(statements, 1):
            self.folds.found = {}
            self._statement(self._shown(statement), [*statements[position:], *after])


def split(kernel: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType], target: Target) -> Program | None:
    """`kernel` as the steps of a program, None where it places its threads itself or launches nothing."""
    if is_placed(kernel, module):
        return None
    if any(isinstance(each, ast.Attribute) and each.attr in COMPOSED for each in ast.walk(kernel)):
        kernel = Spreads(arrays).visit(copy.deepcopy(kernel))
    splitter = Splitter(Scope(kernel, module, arrays, target), itertools.count(1))
    splitter.block(kernel.body)
    if not splitter.writer.launches:
        return None
    bind_names([f"{PRIVATE}i32", f"{PRIVATE}f32", "empty", "items"], module)
    return Program(fn=kernel, folds=splitter.writer.folds, parts=splitter.writer.parts)
