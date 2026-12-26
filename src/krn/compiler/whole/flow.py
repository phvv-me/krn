"""Which names the statements of a kernel bind and read, one after another."""

import ast
from collections.abc import Iterable


def bound_by(node: ast.AST) -> set[str]:
    """The names that a statement binds itself, not those of a comprehension or of a statement inside it."""
    match node:
        case ast.Assign(targets=targets):
            return {name for target in targets for name in names(target, ast.Store)}
        case ast.AnnAssign(target=target) | ast.AugAssign(target=target) | ast.For(target=target):
            return names(target, ast.Store)
    return set()


def exposed(statements: Iterable[ast.stmt], assigned: set[str]) -> set[str]:
    """The names that `statements` may read before they assign them.

    `assigned` gains the names that they surely assign."""
    found: set[str] = set()
    for statement in statements:
        match statement:
            case ast.If(test=test, body=body, orelse=orelse):
                then, other = {*assigned}, {*assigned}
                found |= (reads_of(test) - assigned) | exposed(body, then) | exposed(orelse, other)
                assigned |= then & other
            case ast.For(iter=header, body=body, orelse=orelse) | ast.While(test=header, body=body, orelse=orelse):
                found |= (reads_of(header) - assigned) | exposed([*body, *orelse], assigned | bound_by(statement))
            case _:
                updated = bound_by(statement) if isinstance(statement, ast.AugAssign) else set()
                found |= (reads_of(statement) | updated) - assigned
                assigned |= bound_by(statement)
    return found


def is_read(name: str, statements: Iterable[ast.stmt]) -> bool:
    """Whether `statements` read `name` but to give it its next value, as `best = max(best, x)`."""
    return any(_uses(name, each) for each in statements)


def _uses(name: str, statement: ast.stmt) -> bool:
    """Whether a statement reads `name` for anything else than its next value."""
    match statement:
        case ast.Assign(targets=[ast.Name(id=target)]) | ast.AugAssign(target=ast.Name(id=target)) if target == name:
            return False
        case (
            ast.If(test=header, body=body, orelse=orelse)
            | ast.For(iter=header, body=body, orelse=orelse)
            | ast.While(test=header, body=body, orelse=orelse)
        ):
            inner = [*body, *orelse]
            own = isinstance(statement, ast.If) and all(bound_by(each) == {name} for each in inner)
            return is_read(name, inner) or (not own and name in reads_of(header))
    return name in reads_of(statement)


def names(node: ast.AST, context: type[ast.expr_context] = ast.expr_context) -> set[str]:
    """Every name that `node` spells, or only those it stores or loads."""
    return {found.id for found in ast.walk(node) if isinstance(found, ast.Name) and isinstance(found.ctx, context)}


def nodes_of(statements: Iterable[ast.stmt]) -> list[ast.AST]:
    """Every node of `statements`."""
    return [node for each in statements for node in ast.walk(each)]


def reads_of(node: ast.AST) -> set[str]:
    """The names that a node reads from outside, not the ones that a comprehension inside it counts with."""
    own = [names(each.target, ast.Store) for each in ast.walk(node) if isinstance(each, ast.comprehension)]
    return names(node, ast.Load).difference(*own)
