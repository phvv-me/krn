"""The route each number type takes through an operation on a family of targets: the coverage of its declaration.

    routes(exp, CPU)  ->  {u8: Route.ROW, f8e4m3fn: Route.TABLE, c32: Route.NONE, ...}

A type no target of the family has at all (an f64 or a c128 on a Metal device) is left out.

A type outside the domain a function declares is not asked of it: a complex operand of `floor`, which is bound to
the reals, or a float operand of `popc`, which is bound to the integers.

Nothing is compiled or launched: the routes are read from the operation's table and from the tables the compiler
holds for the floats of 8 bits or fewer and for the complex values of 2 of them. `holes` lists the types with no
route, which is what a build-time check of a declaration refuses.
"""

from enum import StrEnum, auto
from types import FunctionType, UnionType
from typing import get_args, get_origin, get_overloads

from krn.compiler import tabled
from krn.compiler.capture import Builder
from krn.compiler.dtypes import C32, C64, F32, HALF, SKETCH, Dtype, from_sketch, is_sketch_type, to_sketch
from krn.facts.targets import Feature, Target, all_targets

from . import annotations, half, operation


class Route(StrEnum):
    """How a call with an operand of one type lowers."""

    ROW = auto()  # a row or a specialization of the operation lowers the type on the target
    TABLE = auto()  # a float of 8 bits or fewer, or a complex value of 2 of them, read from its table
    CONVERTED = auto()  # computed in another type: an integer or a fraction in its float, a half in f32, a c32 in c64
    BODY = auto()  # the operation's own body, which its bound admits the type to
    REFUSED = auto()  # a row refuses the type by name, with the way out
    NONE = auto()  # nothing lowers the type: a hole in the declaration
    OUTSIDE = auto()  # the function's bound admits neither the type nor one it converts to: not asked


def _admits(function: FunctionType, dtype: Dtype) -> bool:
    """Whether the bound of a type parameter of `function` admits `dtype`: `F: fp` admits a float and no other.

    A function typed by overloads, or with no type parameter, admits the types its parameters are annotated
    with."""
    sketch = to_sketch(dtype)
    origin = get_origin(sketch) or sketch
    members = [
        member
        for parameter in function.__type_params__
        for stated in (getattr(parameter, "__bound__", None), *getattr(parameter, "__constraints__", ()))
        for member in (get_args(stated) if isinstance(stated, UnionType) else (stated,))
        if member is not None
    ]
    declared = get_overloads(function) or ([] if function.__type_params__ else [function])
    if declared:  # typed by overloads or with no bound: the types the parameters are annotated with
        stated = [p.annotation for form in declared for p in annotations.signature(form).parameters.values()]
        members = [member for hint in stated for member in (get_args(hint) if isinstance(hint, UnionType) else (hint,))]
    return any(member == sketch or (isinstance(member, type) and issubclass(origin, member)) for member in members)


def _written_out(function: FunctionType) -> bool:
    """Whether a call of `function` takes whatever type its operands have: the arithmetic of its caller written
    out at the call, as a polynomial is; a function that selects or keeps an operand, as `where` does; or a call
    another row answers by a keyword, as `is_` does by its classes."""
    name = f"{function.__module__.rsplit('.core.', 1)[0]}.{function.__name__}"
    selecting = function.__name__ in tabled.SELECTING or operation.selection_of(function) is not None
    return name in half.ARITHMETIC or selecting


def _whole_result(function: FunctionType) -> bool:
    """Whether the result of `function` holds an integer, as `ilogb(x) -> i32` and `isnan(x) -> u1` do: capture
    converts no integer or fraction operand for such a function, and keeps its refusal."""
    result = annotations.signature(function).return_annotation
    return any(is_sketch_type(part) and from_sketch(part).is_int for part in (get_args(result) or (result,)))


def _declared(function: FunctionType, dtype: Dtype, family: type[Target]) -> bool:
    """Whether `function` declares the type: its bound admits it or the type it converts to, or a row names it.

    A complex type converts to `c64`, an integer or a fraction to its float, any other float to f32. So `floor`,
    bound to the reals, declares no complex type, and `popc`, bound to the integers, no float. A function typed
    with no type parameter, or by overloads, takes the types it states and no other, and one whose result holds
    an integer takes no integer or fraction it has no row for."""
    wide = C64 if dtype.is_complex else Builder.float_of(dtype) or F32
    named = operation.has_row_for(function, dtype, family) or operation.refuses_type(function, dtype, family)
    if named or _admits(function, dtype):
        return True
    if not function.__type_params__ or get_overloads(function):  # stated types alone: only a float of 8 bits
        return Builder.is_emulated(dtype) and _admits(function, F32)  # converts, to the f32 it computes in
    if (dtype.is_int or dtype.is_rational) and _whole_result(function):  # refused: its result holds an integer
        return False
    return _admits(function, wide) or operation.names_type(function, wide, family)


def _route(function: FunctionType, dtype: Dtype, family: type[Target], bodied: bool) -> Route:
    """The route of one type: a table first, as capture takes it, then the rows, then what the compiler does."""
    if _written_out(function):
        return Route.BODY
    if not _declared(function, dtype, family):
        return Route.OUTSIDE
    data = tabled.table(tabled.TABLED[dtype], function.__name__) if dtype in tabled.TABLED else None
    if data is not None and len(data) == 1 << dtype.bits:
        return Route.TABLE
    if dtype in tabled.COMPLEX.keys() | tabled.PAIRS.keys():  # a `c8` or a `c16`: a table, or computed in c64
        if function.__name__ in tabled.COMPLEX_UNARY:
            return Route.TABLE
        return Route.CONVERTED if operation.names_type(function, C64, family) else Route.NONE
    if operation.refuses_type(function, dtype, family):
        return Route.REFUSED
    if operation.has_row_for(function, dtype, family):
        return Route.ROW
    if Builder.float_of(dtype) is not None:
        return Route.CONVERTED
    if dtype == C32 and operation.names_type(function, C64, family):  # computed in c64 and rounded once
        return Route.CONVERTED
    if Builder.is_emulated(dtype) or dtype in HALF:  # no table or row: the f32 function, rounded once
        return Route.NONE if _route(function, F32, family, bodied) is Route.NONE else Route.CONVERTED
    return Route.BODY if bodied and dtype.is_float and dtype not in tabled.TABLED else Route.NONE


def routes(function: FunctionType, family: type[Target], *, bodied: bool = True) -> dict[Dtype, Route]:
    """The route of every integer, float, complex and fraction type of `krn.types` through `function` on targets of
    `family`.

    bodied: whether the function has a body of its own that runs a float with no row; a function that only declares
    (its body is a guard that capture intercepts) has none.
    """
    numbers = [d for d in SKETCH if (d.is_int or d.is_float or d.is_complex or d.is_rational) and not d.packed]
    wide = any(isinstance(target, family) and target.has(Feature.FLOAT64) for target in all_targets())
    held = [d for d in numbers if wide or not ((d.is_float or d.is_complex) and (d.part or d).bits == 64)]
    return {dtype: _route(function, dtype, family, bodied) for dtype in held}


def holes(function: FunctionType, family: type[Target], *, bodied: bool = True) -> list[Dtype]:
    """The types with no route through `function` on targets of `family`: what a declaration over every number type
    still owes."""
    return [dtype for dtype, route in routes(function, family, bodied=bodied).items() if route is Route.NONE]
