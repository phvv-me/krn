"""Loop exits as flags: `break` and `continue` rewritten into assignments and guards before capture.

A `continue` sets `skip`, and a `break` sets `stop` and `skip`. The statements after an exit in its block run under one
`if not skip:`, which an exit among them guards in turn, so an iteration stops where Python stops it and a name bound
after the exit is read in the same guard. The loop tests `not stop` and advances its counter under
`if not stop:`, so the loop variable keeps the value the `break` left. The rewrite adds no IR node: every backend and
see assignments, conditionals and loops. It descends into `if` and `match` statements and into the `else`
of a nested loop, which runs in this loop. A nested loop's body belongs to that loop, and a `try` statement is left
alone, so a `break` inside it is refused where it is captured.
"""

import ast
import copy
from collections.abc import Iterator, Sequence

from krn._internals.dataclass import value


def exits(body: Sequence[ast.stmt]) -> Iterator[ast.Break | ast.Continue]:
    """The `break` and `continue` statements that leave the loop whose body this is."""
    for statement in body:
        match statement:
            case ast.Break() | ast.Continue():
                yield statement
            case ast.If(body=then, orelse=orelse):
                yield from exits(then)
                yield from exits(orelse)
            case ast.Match(cases=cases):
                for case in cases:
                    yield from exits(case.body)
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
        return [_moved(_assign(self.skip, ast.Constant(False)), origin), *_rewrite(body, self)]

    def test(self, test: ast.expr) -> ast.expr:
        """The loop test once a `break` may have run: `not stop and test`."""
        return ast.BoolOp(ast.And(), [_not(self.stop), test]) if self.breaks else test

    def unless_stopped(self, statements: Sequence[ast.stmt], origin: ast.AST) -> list[ast.stmt]:
        """Statements that a `break` keeps from running: `if not stop: statements`."""
        if not self.breaks:
            return list(statements)
        return [_moved(ast.If(_not(self.stop), list(statements), []), origin)]


def _rewrite(body: Sequence[ast.stmt], leaving: Leaving) -> list[ast.stmt]:
    rewritten: list[ast.stmt] = []
    for index, statement in enumerate(body):
        rewritten.extend(_statement(statement, leaving))
        if next(exits([statement]), None) is not None:
            if rest := body[index + 1 :]:
                rewritten.append(_moved(ast.If(_not(leaving.skip), _rewrite(rest, leaving), []), rest[0]))
            break
    return rewritten


def _statement(statement: ast.stmt, leaving: Leaving) -> list[ast.stmt]:
    match statement:
        case ast.Continue():
            return [_moved(_assign(leaving.skip, ast.Constant(True)), statement)]
        case ast.Break():
            return [
                _moved(_assign(leaving.stop, ast.Constant(True)), statement),
                _moved(_assign(leaving.skip, ast.Constant(True)), statement),
            ]
        case ast.If(test=test, body=then, orelse=orelse):
            return [_moved(ast.If(test, _rewrite(then, leaving), _rewrite(orelse, leaving)), statement)]
        case ast.Match(subject=subject, cases=cases):
            arms = [ast.match_case(case.pattern, case.guard, _rewrite(case.body, leaving)) for case in cases]
            return [_moved(ast.Match(subject, arms), statement)]
        case ast.For(orelse=orelse) | ast.While(orelse=orelse) if orelse:
            nested = copy.copy(statement)
            nested.orelse = _rewrite(orelse, leaving)
            return [nested]
    return [statement]


def _assign(name: str, value: ast.expr) -> ast.Assign:
    return ast.Assign([ast.Name(name, ast.Store())], value)


def _not(name: str) -> ast.UnaryOp:
    return ast.UnaryOp(ast.Not(), ast.Name(name, ast.Load()))


def _moved(node: ast.stmt, origin: ast.AST) -> ast.stmt:
    return ast.fix_missing_locations(ast.copy_location(node, origin))
