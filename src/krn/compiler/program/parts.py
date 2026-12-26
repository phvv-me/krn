"""A kernel of several launches, as Python runs it. Each launch is a `Step` among its statements."""

import ast
import copy
import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from ..._internals.dataclass import value
from ..binding import parameters
from ..comprehension import substituted
from ..constants import LOAD
from ..whole.flow import bound_by
from .constants import MADE, ONCE, WRITTEN
from .syntax import assigned, looped, spelled


@dataclass(eq=False, kw_only=True)
class Step(ast.stmt):
    """One launch among the statements of a program: an ordinary kernel.

    before: the definitions of the numbers that it computes again for itself.
    makes: the names of what it returns, arrays or, where it is `once`, numbers.
    parts: what runs in place of it where no single launch holds it.
    takes: the names of the program that it reads or stores into."""

    before: Sequence[ast.stmt]
    body: Sequence[ast.stmt]
    makes: Sequence[str]
    once: bool
    parts: Sequence[ast.stmt]
    takes: Sequence[str]

    def _lines(self, given: Mapping[str, str], held: Collection[str]) -> list[ast.stmt]:
        """The body of the kernel, which returns each number as an array of one element."""
        place = self.body[0] if self.body else self.before[-1]
        renamed = {each: f"{own}[0]" if each in held else own for each, own in given.items() if own != each}
        lines = [*(spelled(f"{each} = {own}", place) for each, own in renamed.items()), *self.before, *self.body]
        if not self.once:
            return lines
        made = {f"{MADE}{position}": each for position, each in enumerate(self.makes)}
        lines += [spelled(f"{own}[{ONCE}] = {each}", place) for own, each in made.items()]
        arrays = [spelled(f"{own} = empty((1,))", place) for own in made]
        return [*arrays, looped(ONCE, "items(1)", lines, place), spelled(f"return {', '.join(made)}", place)]

    def parameter(self, name: str, held: Collection[str]) -> str:
        """The parameter that takes `name`, another one where the step takes a number out of it or changes it."""
        changes = self.once and any(name in assigned(each) for each in (*self.before, *self.body))
        return f"_one_{name}" if name in held or changes else name

    def written(
        self, program: ast.FunctionDef, name: str, held: Collection[str], shared: Mapping[str, str]
    ) -> tuple[str, ast.FunctionDef]:
        """The step as a kernel and the key it is captured by, where the device holds the numbers `held`.

        shared: the name that takes the place of each other name of the same array."""
        given = {each: self.parameter(each, held) for each in self.takes if each not in shared}
        places = {each: ast.Name(own, LOAD) for each, own in shared.items()}
        rebound = {each for node in ast.walk(program) for each in bound_by(node)}
        kinds = {each.arg: each.annotation for each in parameters(program) if each.arg not in rebound}
        arguments = [ast.arg(own, kinds.get(each)) for each, own in given.items()]
        lines = [substituted(each, places) for each in self._lines(given, held)]
        return _keyed(program, name, arguments, lines, None)


def _keyed(
    program: ast.FunctionDef, name: str, arguments: list[ast.arg], body: list[ast.stmt], returns: ast.expr | None
) -> tuple[str, ast.FunctionDef]:
    """A kernel written for `program`, by the key that the capture finds it by."""
    definition = copy.copy(program)
    definition.name, definition.body, definition.returns = name, body, returns
    definition.args = ast.arguments([], arguments, None, [], [], None, [])
    definition = ast.fix_missing_locations(copy.deepcopy(definition))
    key = f"{name}@{hashlib.sha256(ast.dump(definition, include_attributes=True).encode()).hexdigest()[:16]}"
    return key, WRITTEN.setdefault(key, definition)


def declared(program: ast.FunctionDef, name: str, given: Mapping[str, int]) -> tuple[str, ast.FunctionDef]:
    """A kernel with the signature of `program` that returns arrays which it takes, and does nothing else.

    given: the axes of each array that it returns, by a name for it."""
    last = program.body[-1]
    elements = [f"{each}[{', '.join([ONCE] * rank)}]" for each, rank in given.items()]
    stores = [spelled(f"{each} = {each}", last) for each in elements] or [spelled("pass", last)]
    body = [looped(ONCE, "items(1)", stores, last), spelled(f"return {', '.join(given)}", last)]
    return _keyed(program, name, [*parameters(program), *map(ast.arg, given)], body, program.returns)


@value
class Program:
    """A kernel as the statements that Python runs, some of them launches.

    folds: whether it reduces arrays between its loops, which one launch would do again in every block."""

    fn: ast.FunctionDef
    folds: bool
    parts: Sequence[ast.stmt]
