from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from zlib import crc32

import numpy as np

from .dtypes import Dtype, Kind
from .ir import Binary, Cast, Const, Expr, Fill, Fn, Math, Op, Unary
from .space import BINARY, UNARY

FRACTION, FACTOR, NUMBERS, SHIFT = 1009.0, 741_103_597, (1 << 62) - 1, 29


def _divided(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Whole numbers divided to a whole one, others to a fraction."""
    are_whole = one.dtype.kind in "iub" and other.dtype.kind in "iub"
    return np.floor_divide(one, other) if are_whole else np.divide(one, other)


_WORK: Mapping[Fn | Op, Callable[..., int | bool | np.ndarray]] = {
    **BINARY,
    **UNARY,
    Fn.ABS: np.abs,
    Fn.CEIL: np.ceil,
    Fn.FLOOR: np.floor,
    Fn.MAXIMUM: np.maximum,
    Fn.MINIMUM: np.minimum,
    Fn.ROUND: np.round,
    Fn.SQRT: np.sqrt,
    Fn.TRUNC: np.trunc,
    Op.DIV: _divided,
    Op.NOT: np.logical_not,
    Op.WADD: np.add,
    Op.WMUL: np.multiply,
    Op.WSUB: np.subtract,
}


def _converted(found: np.ndarray, dtype: Dtype, *, is_known: bool) -> np.ndarray:
    """`found` in a dtype of the program, where a whole number wraps.

    One that only stands for what a launch reads does not at 32 bits, or two of many would meet by chance."""
    if dtype.is_float or dtype.kind is Kind.PY_FLOAT:
        return found.astype(np.float64)
    if not dtype.is_int and dtype.kind is not Kind.PY_INT:
        return found
    if not 0 < dtype.bits < (64 if is_known else 32):
        return whole(found)
    low = 1 << (dtype.bits - 1) if dtype.kind is Kind.SINT else 0
    return ((whole(found) + low) & ((1 << dtype.bits) - 1)) - low


def scrambled(salt: str, parts: Sequence[np.ndarray]) -> np.ndarray:
    """Numbers of 62 bits, dtype int64, in the shape of `parts`, another for each other row of them."""
    found = np.array([crc32(salt.encode())])
    for each in (*parts, found, found):
        found = found + whole(each * FRACTION if each.dtype.kind == "f" else each)
        found *= FACTOR
        found &= NUMBERS
        found ^= found >> SHIFT
    return found - NUMBERS // 2 - 1


def whole(found: np.ndarray) -> np.ndarray:
    """`found` cut to the dtype int64, in its shape, 0 for what is not finite."""
    finite = np.nan_to_num(found, posinf=0, neginf=0) if found.dtype.kind == "f" else found
    return finite.astype(np.int64, copy=False)


def worked(node: Expr, parts: Sequence[np.ndarray], *, is_known: bool) -> np.ndarray | None:
    """What `node` makes of its operands, in their shape and its dtype, None where a trial cannot tell."""
    match node:
        case Const(value=found):
            return np.array([found])
        case Cast():
            return _converted(parts[0], node.dtype, is_known=is_known)
        case Fill():
            return parts[0]
        case Binary(op=op) | Math(fn=op) | Unary(op=op) if op in _WORK:
            with suppress(TypeError):
                found = np.asarray(_WORK[op](*parts))
                return _converted(found, node.dtype, is_known=is_known) if found.dtype.kind == "i" else found
    return None
