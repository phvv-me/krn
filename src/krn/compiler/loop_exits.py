import ast
import copy
from collections.abc import Iterator, Sequence

from .._internals.dataclass import value
from .syntax import assign_to, located, name_read


def exits(body: Sequence[ast.stmt]) -> Iterator[ast.Break | ast.Continue]:
    """The `break` and `continue` statements that leave the loop whose body this is."""
    for statement in body:
        match statement:
            case ast.Break() | ast.Continue():
                yield statement
            case ast.If(body=then, orelse=orelse):
                yield from exits(then)
                yield from exits(orelse)
            case ast.For(orelse=orelse) | ast.While(orelse=orelse):
                yield from exits(orelse)


@value
class Leaving:
    """The flags of one loop: `skip` ends the current pass and `stop` ends the loop. `breaks` is False when nothing
    sets `stop`, so the loop test and the statements after the loop are left as they are."""

    skip: str
    stop: str
    breaks: bool

    def body(self, body: Sequence[ast.stmt], origin: ast.AST) -> list[ast.stmt]:
        """One pass of the body: `skip` is cleared, then each exit sets its flags and what follows it is guarded."""
        return [located(assign_to(self.skip, ast.Constant(False)), origin), *_rewrite(body, self)]

    def test(self, test: ast.expr) -> ast.expr:
        """The loop test once a `break` may have run: `not stop and test`."""
        return ast.BoolOp(ast.And(), [_not(self.stop), test]) if self.breaks else test

    def unless_stopped(self, statements: Sequence[ast.stmt], origin: ast.AST) -> list[ast.stmt]:
        """Statements that a `break` keeps from running: `if not stop: statements`."""
        if not self.breaks:
            return list(statements)
        return [located(ast.If(_not(self.stop), list(statements), []), origin)]


def _rewrite(body: Sequence[ast.stmt], leaving: Leaving) -> list[ast.stmt]:
    rewritten: list[ast.stmt] = []
    for index, statement in enumerate(body):
        rewritten.extend(_statement(statement, leaving))
        if next(exits([statement]), None) is not None:
            if rest := body[index + 1 :]:
                rewritten.append(located(ast.If(_not(leaving.skip), _rewrite(rest, leaving), []), rest[0]))
            break
    return rewritten


def _statement(statement: ast.stmt, leaving: Leaving) -> list[ast.stmt]:
    match statement:
        case ast.Continue():
            return [located(assign_to(leaving.skip, ast.Constant(True)), statement)]
        case ast.Break():
            return [
                located(assign_to(leaving.stop, ast.Constant(True)), statement),
                located(assign_to(leaving.skip, ast.Constant(True)), statement),
            ]
        case ast.If(test=test, body=then, orelse=orelse):
            return [located(ast.If(test, _rewrite(then, leaving), _rewrite(orelse, leaving)), statement)]
        case ast.For(orelse=orelse) | ast.While(orelse=orelse) if orelse:
            nested = copy.copy(statement)
            nested.orelse = _rewrite(orelse, leaving)
            return [nested]
    return [statement]


def _not(name: str) -> ast.UnaryOp:
    return ast.UnaryOp(ast.Not(), name_read(name))
