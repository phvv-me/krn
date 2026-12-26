import ast
import copy
from collections.abc import Mapping

from ..errors import CaptureError
from ..frontend.iteration import items
from ..frontend.memory import empty_like
from .source import Module

ITEM = "_v"
INDEX, OUT = "_at", "_mapped"
KRN_NAMES = {"items": items, "empty_like": empty_like}


class _Substitute(ast.NodeTransformer):
    """Replace each load of a name with a copy of its value."""

    def __init__(self, values: Mapping[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.expr:
        loaded = isinstance(node.ctx, ast.Load) and node.id in self.values
        return copy.deepcopy(self.values[node.id]) if loaded else node


def renamed(generator: ast.GeneratorExp, names: Mapping[str, str]) -> ast.GeneratorExp:
    """A copy of a generator that spells `names` otherwise, but for what it goes over first."""
    inside = copy.deepcopy(generator)
    for each in ast.walk(inside):
        if isinstance(each, ast.Name):
            each.id = names.get(each.id, each.id)
    inside.generators[0].iter = generator.generators[0].iter
    return inside


def substituted[N: ast.AST](node: N, values: Mapping[str, ast.expr]) -> N:
    """A copy of `node` in which each name of `values` that it loads is written out."""
    return _Substitute(values).visit(copy.deepcopy(node))


def _substitute(node: ast.expr, name: str, value: ast.expr) -> ast.expr:
    return substituted(node, {name: value})


def _apply(function: ast.expr) -> ast.expr:
    """The element of `x.map(function)`, over the item: a lambda's body with its parameter renamed, or a call."""
    if isinstance(function, ast.Lambda) and len(function.args.args) == 1 and not function.args.defaults:
        return _substitute(function.body, function.args.args[0].arg, ast.Name(ITEM, ast.Load()))
    return ast.Call(func=function, args=[ast.Name(ITEM, ast.Load())], keywords=[])


def _elementwise(node: ast.expr) -> tuple[ast.expr, ast.expr] | None:
    """The source array and the element of a comprehension or `map`, the element written over `ITEM`, else None."""
    match node:
        case ast.ListComp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=name), iter=source, ifs=[])]):
            return _fused(source, _substitute(elt, name, ast.Name(ITEM, ast.Load())))
        case ast.Call(func=ast.Attribute(value=source, attr="map"), args=[function], keywords=[]):
            return _fused(source, _apply(function))
    return None


def _fused(source: ast.expr, element: ast.expr) -> tuple[ast.expr, ast.expr]:
    """One step over `source`: when the source is itself elementwise, its element stands for the item of this step."""
    if (inner := _elementwise(source)) is not None:
        inner_source, inner_element = inner
        return inner_source, _substitute(element, ITEM, inner_element)
    return source, element


def _names_used(fn: ast.FunctionDef) -> set[str]:
    return {node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}


def lower_returned_comprehension(fn: ast.FunctionDef, module: Module) -> ast.FunctionDef:
    """`fn` with its final `return` of a comprehension or `map` written out as an elementwise loop; `fn` otherwise."""
    last = fn.body[-1] if fn.body else None
    if not isinstance(last, ast.Return) or last.value is None:
        return fn
    if (lowered := _elementwise(last.value)) is None:
        if isinstance(last.value, ast.ListComp):
            raise CaptureError(
                module.span(last),
                "a comprehension return takes one `for` over one array and no `if`: `return [f(v) for v in x]`; a "
                "filter or a second loop is not elementwise, so write the loop with `items` and store each element",
            )
        return fn
    source, element = lowered
    if not isinstance(source, ast.Name | ast.Attribute):
        raise CaptureError(
            module.span(last),
            f"a comprehension returns an elementwise array over a parameter or a field, not `{ast.unparse(source)}`: "
            "name that array first, then write `return [f(v) for v in name]`",
        )
    if clash := _names_used(fn) & {INDEX, OUT}:
        raise CaptureError(
            module.span(last), f"`{sorted(clash)[0]}` is a name the comprehension return uses; rename it"
        )
    for name, value in KRN_NAMES.items():
        if module.names.setdefault(name, value) is not value:
            raise CaptureError(
                module.span(last),
                f"`{name}` is bound to something else in this file, and a comprehension return needs krn's `{name}`",
            )
    statements = [
        ast.Assign(
            targets=[ast.Name(OUT, ast.Store())],
            value=ast.Call(func=ast.Name("empty_like", ast.Load()), args=[copy.deepcopy(source)], keywords=[]),
        ),
        ast.For(
            target=ast.Name(INDEX, ast.Store()),
            iter=ast.Call(
                func=ast.Name("items", ast.Load()),
                args=[
                    ast.Subscript(
                        value=ast.Attribute(value=copy.deepcopy(source), attr="shape", ctx=ast.Load()),
                        slice=ast.Constant(0),
                        ctx=ast.Load(),
                    )
                ],
                keywords=[],
            ),
            body=[
                ast.Assign(
                    targets=[
                        ast.Subscript(
                            value=ast.Name(OUT, ast.Load()), slice=ast.Name(INDEX, ast.Load()), ctx=ast.Store()
                        )
                    ],
                    value=_substitute(
                        element,
                        ITEM,
                        ast.Subscript(value=copy.deepcopy(source), slice=ast.Name(INDEX, ast.Load()), ctx=ast.Load()),
                    ),
                )
            ],
            orelse=[],
            type_comment=None,
        ),
        ast.Return(value=ast.Name(OUT, ast.Load())),
    ]
    for statement in statements:
        ast.copy_location(statement, last)
    body = [*fn.body[:-1], *statements]
    lowered_fn = copy.copy(fn)
    lowered_fn.body = [ast.fix_missing_locations(statement) for statement in body]
    return lowered_fn
