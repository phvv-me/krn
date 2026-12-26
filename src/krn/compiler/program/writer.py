import ast
from collections.abc import Iterable, Iterator, Sequence

from ..comprehension import substituted
from ..constants import LOAD, PRIVATE
from ..dtypes import F32
from ..ir import TensorType
from ..whole.flow import bound_by, nodes_of
from .errors import StepError
from .parts import Step
from .scope import Scope
from .syntax import assigned, looped, needs, placed, spelled


class Writer:
    """Writes the parts of a program in their order, each value that a later one needs made before it changes.

    folds: whether a part reduces arrays for those after it.
    fresh: the numbers that tell the program's own names apart.
    launches: whether a part is a launch."""

    @staticmethod
    def _kind(name: str, body: Sequence[ast.stmt]) -> str:
        """The element type of an array of the numbers `name`, named where they only count in Python numbers."""
        values = [each.value for each in nodes_of(body) if isinstance(each, ast.AugAssign) and name in bound_by(each)]
        numbers = [each.value for each in values if isinstance(each, ast.Constant)]
        if not numbers or len(numbers) < len(values):
            return ""
        return f", dtype={PRIVATE}{'f32' if any(isinstance(each, float) for each in numbers) else 'i32'}"

    def __init__(self, scope: Scope, fresh: Iterator[int]) -> None:
        self.scope, self.fresh = scope, fresh
        self.folds = self.launches = False
        self.parts: list[ast.stmt] = []

    def effect(self, statement: ast.stmt, rest: Sequence[ast.stmt], parts: Sequence[ast.stmt] = ()) -> None:
        """Add a statement as a step of its own."""
        self.settle(self.scope.stored(statement), [statement, *rest])
        self.step([statement], parts=parts)

    def hold(self, entries: Iterable[ast.stmt]) -> None:
        """Give the numbers that `entries` define, which are text so far, values that the program holds."""
        scope = self.scope
        for made in (sorted(assigned(entry)) for entry in entries if entry in scope.light):
            before, wanted = scope.closure(*(ast.Name(each, LOAD) for each in made))
            if wanted & scope.device or any(map(scope.runs_on_device, before)):
                self.step((), made, once=True)
                scope.device |= {*made}
            else:
                self.parts += before
            scope.light = [each for each in scope.light if not assigned(each) <= {*made}]
            scope.bound |= dict.fromkeys(made)

    def host(self, node: ast.expr, why: str) -> None:
        """Have Python compute what `node` reads before it."""
        before, _ = self.scope.closure(node)
        if any(map(self.scope.runs_on_device, (node, *before))):
            raise StepError(
                self.scope.module.span(node),
                f"`{ast.unparse(node)}` is computed on the device alone, and {why}. Instead: choose each element with "
                "`math.where`, or compute the number on the host and pass it to the kernel",
                folds=self.folds,
            )
        self.parts += before

    def make(self, name: str, made: ast.expr, statement: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Add the step that computes the array `name`."""
        self.settle({name}, [statement, *rest], own=False)
        rank = len(self.scope.shapes.extents(made))
        self.step([ast.copy_location(ast.Return(made), statement)], [name])
        self.scope.define(name, TensorType(F32, rank))

    def name(self, what: str) -> str:
        """A name for a value that the program does not name."""
        return f"_{what}{next(self.fresh)}"

    def numbers(self, made: Sequence[str], body: Sequence[ast.stmt], rest: Sequence[ast.stmt]) -> None:
        """Add the step that computes the numbers `made`, once."""
        self.settle(self.scope.stored(*body), [*body, *rest])
        self.settle(made, [*body, *rest], own=False)
        self.step(body, made, once=True)
        for name in made:
            self.scope.define(name, on_device=True)

    def rows(
        self, index: str, counted: tuple[ast.expr, str], body: Sequence[ast.stmt], kept: Iterable[str], at: ast.AST
    ) -> list[str]:
        """Add the step whose passes run `body`, and which keeps an array of each number of `kept`."""
        start, count = counted
        if ast.unparse(start) != "0":
            place = ast.BinOp(ast.Name(index, LOAD), ast.Add(), start)
            body = [substituted(each, {index: place}) for each in body]
        made = {self.name("rows"): each for each in kept}
        before, later = list[ast.stmt](), {name for own in body for name in assigned(own)}
        for each in self.scope.closure(body=body)[0]:
            if self.scope.reads_device(each) and needs(each).isdisjoint(later):
                before.append(each)
                later -= assigned(each)
        stores = [spelled(f"{own}[{index}] = {each}", at) for own, each in made.items()]
        arrays = [spelled(f"{own} = empty(({count},){self._kind(each, body)})", at) for own, each in made.items()]
        loop = placed(looped(index, f"items({count})", [*before, *body, *stores], at), at)
        self.step([*arrays, loop, spelled(f"return {', '.join(made)}", at)], [*made])
        for name in made:
            self.scope.define(name, TensorType(F32, 1))
        return [*made]

    def settle(self, changed: Iterable[str], later: Sequence[ast.stmt], *, own: bool = True) -> None:
        """Compute now what `later` needs of the text that reads a name of `changed`, or defines it if `own`."""
        light = [(each, assigned(each), needs(each)) for each in self.scope.light]
        needed = self.scope.needed(later).union(*(read for *_, read in light))
        changed = {*changed}
        self.hold(
            each for each, made, read in light if made & needed and changed & (read | made if own else read - made)
        )

    def step(
        self, body: Sequence[ast.stmt], makes: Sequence[str] = (), *, once: bool = False, parts: Sequence[ast.stmt] = ()
    ) -> None:
        """Add the launch of `body`."""
        before, wanted = self.scope.closure(*(ast.Name(each, LOAD) for each in makes if once), body=body)
        takes = tuple(each for each in self.scope.bound if each in wanted)
        self.launches = True
        self.parts.append(Step(before=before, body=body, makes=makes, once=once, parts=parts, takes=takes))
