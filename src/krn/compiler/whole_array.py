"""The whole-array return: `return x + y` and `return x.sqrt()` in an entry kernel are written out before the return
grammar reads the body, as `out = empty_like(x)`, one store per item in an `items` loop, and `return out`, the shape
that `return [f(v) for v in x]` lowers to. The operands read one element type, and each is read at the loop index, so
the loop is exact (`Axis.exact`): a longer or shorter operand is refused by name at launch, with no truncation. Python
numbers adopt the element type. Each refusal names the source, and every lowered statement sits on the user's return
line. Vector operands only so far: a Matrix output needs its block tiles, which are not lowered yet."""

import ast
import copy
from collections.abc import Mapping

from krn._internals import operation_source

from ..errors import CaptureError
from .comprehension import KRN_NAMES
from .dtypes import Sketch
from .ir import TensorType
from .source import Module

WHOLE_ARRAY_INDEX = "_at"  # the index of the loop a whole-array return writes; capture marks loops that use it exact
OUT = "_whole"
ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div)
METHODS = {"sqrt": "_krn_sqrt", "relu": "_krn_relu", "exp": "_krn_exp", "abs": "abs"}  # the unary methods, by name
MATH = {"_krn_sqrt": "krn.math.sqrt", "_krn_relu": "krn.math.relu", "_krn_exp": "krn.math.exp"}


def _reads(node: ast.expr, arrays: Mapping[str, TensorType]) -> bool:
    return any(isinstance(found, ast.Name) and found.id in arrays for found in ast.walk(node))


def _whole(node: ast.expr, arrays: Mapping[str, TensorType]) -> bool:
    """Whether the return value is an elementwise expression over arrays: an operator or a unary method of one."""
    match node:
        case ast.BinOp(op=op) if isinstance(op, ARITHMETIC):
            return _reads(node, arrays)
        case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
            return _reads(node, arrays)
        case ast.Call(func=ast.Attribute(attr=method), args=[], keywords=[]) if method in (*METHODS, "neg"):
            return _reads(node, arrays)
    return False


def _element(node: ast.expr, arrays: Mapping[str, TensorType], module: Module, span: ast.AST) -> ast.expr:
    """The element of `node` at the loop index: each array it reads is indexed, numbers and scalars stay as written."""
    match node:
        case ast.Name(id=name) if name in arrays:
            return ast.Subscript(
                value=ast.Name(name, ast.Load()), slice=ast.Name(WHOLE_ARRAY_INDEX, ast.Load()), ctx=ast.Load()
            )
        case ast.Name() | ast.Constant():
            return copy.deepcopy(node)
        case ast.UnaryOp(op=ast.USub() | ast.UAdd() as op, operand=inner):
            return ast.UnaryOp(op=op, operand=_element(inner, arrays, module, span))
        case ast.BinOp(left=left, op=op, right=right) if isinstance(op, ARITHMETIC):
            return ast.BinOp(
                left=_element(left, arrays, module, span), op=op, right=_element(right, arrays, module, span)
            )
        case ast.Call(func=ast.Attribute(value=receiver, attr="neg"), args=[], keywords=[]) if _reads(receiver, arrays):
            return ast.UnaryOp(op=ast.USub(), operand=_element(receiver, arrays, module, span))
        case ast.Call(func=ast.Attribute(value=receiver, attr=method), args=[], keywords=[]) if method in METHODS:
            if _reads(receiver, arrays):
                element = _element(receiver, arrays, module, span)
                return ast.Call(func=ast.Name(METHODS[method], ast.Load()), args=[element], keywords=[])
    raise CaptureError(
        module.span(span),
        f"a whole-array return takes `+ - * /`, unary minus and the methods sqrt, relu, exp, abs and neg over arrays, "
        f"not `{ast.unparse(node)}`: write the loop with `items` and store each element",
    )


def _names_used(fn: ast.FunctionDef) -> set[str]:
    return {node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}


def _bind(module: Module, span: ast.AST, names: Mapping[str, Sketch]) -> None:
    """Bind each private name the lowered loop calls to its krn object, unless the file binds it to something else."""
    for name, value in names.items():
        if module.names.setdefault(name, value) is not value:
            raise CaptureError(
                module.span(span),
                f"`{name}` is bound to something else in this file, and a whole-array return needs krn's `{name}`",
            )


def lower_whole_array_return(fn: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType]) -> ast.FunctionDef:
    """`fn` with its final `return` of an elementwise expression over arrays written out as a loop; `fn` otherwise."""
    last = fn.body[-1] if fn.body else None
    if not isinstance(last, ast.Return) or last.value is None or not _whole(last.value, arrays):
        return fn
    read = list(
        dict.fromkeys(found.id for found in ast.walk(last.value) if isinstance(found, ast.Name) and found.id in arrays)
    )
    for name in read:
        if arrays[name].rank != 1:
            raise CaptureError(
                module.span(last),
                f"a whole-array return takes Vector operands, and `{name}` has rank {arrays[name].rank}: write the "
                "loop with `items` over one axis, or `block.tile` over each",
            )
    first = read[0]
    for name in read[1:]:
        if arrays[name].dtype != arrays[first].dtype:
            raise CaptureError(
                module.span(last),
                f"`{first}` is {arrays[first].dtype} and `{name}` is {arrays[name].dtype}, and a whole-array return "
                f"takes one element type: convert each element in a loop, as `out[i] = {first}[i].to(T."
                f"{arrays[first].dtype}) ...`, with the other operand converted the same way",
            )
    if clash := _names_used(fn) & {WHOLE_ARRAY_INDEX, OUT}:
        raise CaptureError(module.span(last), f"`{sorted(clash)[0]}` is a name the whole-array return uses; rename it")
    _bind(module, last, KRN_NAMES)
    _bind(module, last, {name: operation_source.named_function(dotted) for name, dotted in MATH.items()})
    element = _element(last.value, arrays, module, last)
    statements = [
        ast.Assign(
            targets=[ast.Name(OUT, ast.Store())],
            value=ast.Call(func=ast.Name("empty_like", ast.Load()), args=[ast.Name(first, ast.Load())], keywords=[]),
        ),
        ast.For(
            target=ast.Name(WHOLE_ARRAY_INDEX, ast.Store()),
            iter=ast.Call(
                func=ast.Name("items", ast.Load()),
                args=[
                    ast.Subscript(
                        value=ast.Attribute(value=ast.Name(first, ast.Load()), attr="shape", ctx=ast.Load()),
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
                            value=ast.Name(OUT, ast.Load()),
                            slice=ast.Name(WHOLE_ARRAY_INDEX, ast.Load()),
                            ctx=ast.Store(),
                        )
                    ],
                    value=element,
                )
            ],
            orelse=[],
            type_comment=None,
        ),
        ast.Return(value=ast.Name(OUT, ast.Load())),
    ]
    for statement in statements:
        ast.copy_location(statement, last)
    lowered_fn = copy.copy(fn)
    lowered_fn.body = [*fn.body[:-1], *(ast.fix_missing_locations(statement) for statement in statements)]
    return lowered_fn
