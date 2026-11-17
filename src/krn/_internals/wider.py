"""Half precision through the wider type.

A float function of `krn.math` called with an `f16` or a `bf16` operand computes in `f32` and rounds once to the
operand's type, as CUDA's half functions do, when it has no form in the type itself: its table refuses the call, it is
a declaration with no row for the type on the target, its body writes a float literal the type cannot hold, or its body
calls a function of which one of these holds. A function with a row written for the type, or whose body reaches only
such rows, computes in the type.

The call's own row is read from its table by its key. The functions its body calls are read from the body's source, so
the answer for them is by type and target family: a call on a value the body converted itself (`sqrt(x.to(f64))`) is
not a call on the half type. `krn.fast` and the group operations never take this route.

A complex value of two half parts, a `c32`, follows the same rule by its rows: a function with a row written for
`c32` computes in half parts, and a function with a row for `c64` alone computes in `c64` and rounds each part once.
"""

import ast
from collections.abc import Iterator
from functools import cache
from types import FunctionType, ModuleType

from ..compiler.dtypes import C32, C64, F32, HALF, Dtype
from ..compiler.source import plain
from ..facts.targets import Target
from ..frontend.declarations import intercepted_by_capture, native_only
from ..frontend.kernel import Kernel
from ..types.numbers.floating import FloatingPoint
from . import operation, operation_source
from .forms import Form

DECLARATIONS = frozenset({intercepted_by_capture, native_only})
# written out at the call as the arithmetic of the calling body, so they have no form of their own to ask about
ARITHMETIC = ("krn.math.polyval", "krn.math.chebval")


def through(key: operation.Key, dtype: Dtype) -> Dtype | None:
    """The wider type the call `key` computes in, or None when it computes in `dtype`.

    `dtype` is the type of the call's half precision operand."""
    table, function = key.table, key.function
    strict = table.numerics is not operation.Numerics.FAST and table.collective is None
    if dtype == C32 and strict:
        return _through_complex(function, type(key.target))
    if dtype not in HALF or not strict or not _is_float_function(function):
        return None
    try:
        row = operation.resolve(key)
    except operation.ShapeError:  # the call itself is malformed, which its own lowering reports
        return None
    match row:
        case operation.Refused():
            return F32
        case operation.Body() if not operation.names_operands(key):
            return F32 if _unformed(function, dtype, type(key.target), ()) else None
    return None


def _through_complex(function: FunctionType, family: type[Target]) -> Dtype | None:
    """`c64` for a function whose complex row was written for the wider parts alone, else None."""
    own = operation.names_type(function, C32, family)
    return C64 if not own and operation.names_type(function, C64, family) else None


def _is_float_function(function: FunctionType) -> bool:
    """Whether a function is about floats alone: a float class bounds one of its type parameters."""
    bounds = (getattr(parameter, "__bound__", None) for parameter in function.__type_params__)
    return any(isinstance(bound, type) and issubclass(bound, FloatingPoint) for bound in bounds)


@cache
def _unformed(function: FunctionType, dtype: Dtype, family: type[Target], callers: tuple[FunctionType, ...]) -> bool:
    """Whether a generic body has no form in `dtype`.

    It has none when it is a declaration, when it writes a float literal that `dtype` cannot hold (a scale of
    float32's range), or when it calls a function that has none."""
    inner = (*callers, function)
    return _has_unheld_literal(function, dtype) or any(
        callee in DECLARATIONS or (callee not in inner and _refuses(callee, dtype, family, inner))
        for callee in _callees(function)
    )


def _has_unheld_literal(function: FunctionType, dtype: Dtype) -> bool:
    """Whether a body writes a float literal past the largest finite value of `dtype`."""
    _, definition = operation_source.definition_of(function)
    nodes = (node for statement in definition.body for node in ast.walk(statement))
    return any(
        isinstance(node, ast.Constant) and isinstance(node.value, float) and not dtype.fits(node.value)
        for node in nodes
    )


def _refuses(function: FunctionType, dtype: Dtype, family: type[Target], callers: tuple[FunctionType, ...]) -> bool:
    """Whether a function a body calls has no form in `dtype`: its rows say, and then its body."""
    if operation.registered(function) and operation.has_row_for(function, dtype, family):
        return False
    if operation.registered(function) and operation.refuses_type(function, dtype, family):
        return True
    return _unformed(function, dtype, family, callers)


def _callees(function: FunctionType) -> Iterator[FunctionType]:
    """The declarations, operations and kernels a body calls on a value that may have the operand's type.

    Each is named at module level or as an attribute of a module."""
    _, definition = operation_source.definition_of(function)
    calls = (node for statement in definition.body for node in ast.walk(statement) if isinstance(node, ast.Call))
    for call in calls:
        callee = _named(function, call.func)
        if callee is not None and (callee in DECLARATIONS or any(not _converted(a) for a in call.args)):
            yield callee


def _named(function: FunctionType, callee: ast.expr) -> FunctionType | None:
    """The declaration, operation or kernel a call names, or None for anything else."""
    match callee:
        case ast.Name(id=name):
            found = function.__globals__.get(name)
        case ast.Attribute(value=ast.Name(id=owner), attr=name) if isinstance(
            module := function.__globals__.get(owner), ModuleType
        ):
            found = getattr(module, name, None)
        case _:
            return None
    behind = found.function if isinstance(found, Form) else plain(found) if isinstance(found, Kernel) else found
    if not isinstance(behind, FunctionType) or behind in map(operation_source.named_function, ARITHMETIC):
        return None
    expanded = isinstance(found, Form | Kernel) or behind in DECLARATIONS or operation.registered(behind)
    return behind if expanded else None


def _converted(argument: ast.expr) -> bool:
    """Whether the body gave an argument its type: it is a literal, or a value converted with `.to`."""
    match argument:
        case ast.Constant() | ast.Call(func=ast.Attribute(attr="to")):
            return True
    return False
