from collections.abc import Callable, Sequence
from functools import reduce

from ..._internals.operation import compose
from ...compiler.dtypes import U32, Dtype, uint
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Cast, Const, Expr, Intrinsic, Op, Truncate
from ...errors import Span
from ...facts.targets import Target
from ._general import _general
from ._operand_sets import PACKED, PACKED_LANES, Lanes


def _same(dtype: Dtype) -> Dtype:
    return dtype


def _lanewise(scalar: Lanes, packed_dtype: Dtype, result: Dtype) -> Lanes:
    """A packed word computed lane by lane: each lane is cut from its word as the lane type, the scalar operation runs
    on the lanes, and the results are packed into a word of `result`. A target without packed lanes runs it."""
    if packed_dtype.lane is None:
        raise TypeError(f"{packed_dtype} is not a packed word, so it has no lanes to compute")
    lane = packed_dtype.lane
    width = lane.bits

    def build(args: Sequence[Expr], span: Span) -> Expr:
        words = [Cast(U32, arg, span=span) for arg in args]
        placed = []
        for index in range(32 // width):
            shift = Const(U32, index * width, span=span)
            operands = [Truncate(lane, BinaryNode(U32, Op.SHR, word, shift, span=span), span=span) for word in words]
            value = Truncate(uint(width), scalar(operands, span), span=span)
            placed.append(BinaryNode(U32, Op.SHL, Cast(U32, value, span=span), shift, span=span))
        return Cast(result, reduce(lambda a, b: BinaryNode(U32, Op.OR, a, b, span=span), placed), span=span)

    return build


def _native(name: str, result: Dtype) -> Lanes:
    """The packed-lane instruction of a general function, printed under its general name for the operand type."""

    def build(args: Sequence[Expr], span: Span) -> Expr:
        return Intrinsic(result, f"general.{name}.{args[0].dtype}", tuple(args), span=span)

    return build


def packed_rows[R](
    function: Callable[..., R],
    name: str,
    scalar: Lanes,
    *,
    native: frozenset[Dtype],
    result: Callable[[Dtype], Dtype] = _same,
) -> None:
    """The rows of a general function on packed words. Where the target has packed lanes and the operand type is in
    `native`, the lane instruction is the row; every target has the lane-by-lane sequence, which is the fallback.
    `krn.simd` registers its rows through this helper as well, so the lane rules have one copy."""
    for packed_dtype in PACKED:
        if packed_dtype in native:
            lane_instruction = _general(name, _native(name, result(packed_dtype)))
            compose(lane_instruction, Target, requires=PACKED_LANES, operands=frozenset({packed_dtype}))(function)
        lanewise = _general(name, _lanewise(scalar, packed_dtype, result(packed_dtype)))
        compose(lanewise, Target, operands=frozenset({packed_dtype}))(function)
