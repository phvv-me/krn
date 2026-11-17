"""Lane-parallel arithmetic on packed words: four 8-bit or two 16-bit lanes in one 32-bit word, computed in one step.

Every function takes packed words only (`i8x4`, `u8x4`, `i16x2`, `u16x2`) and gives one packed word back, lane by
lane with the same rules as the scalar function of `krn.math` on each lane. The seven functions are the lane operations
of the packed rows: `saturating_add` and `saturating_sub` (`vaddss`, `vaddus`, `vsubss`, `vsubus`), `max` and `min`
(`vmaxs`, `vmaxu`, `vmins`, `vminu`), `abs_diff` (`vabsdiffs`, `vabsdiffu`), `avg` on unsigned lanes (`vavgu`, which
rounds half up) and `neg` (`vneg`, a wrapping negation). Each computes its lanes by the rule above on every target.
On NVIDIA the native row of each is selected (`krn.math` registers it for targets with packed lanes), and the NVVM
printer prints it as the lane sequence of shifts and compares, not as a PTX instruction: the names above are labels of
those sequences, not instruction spellings, and no inline PTX is emitted. The lane sequences are shared with `krn.math`,
not copied.

Scalars and signed averages are refused by name: `krn.math` takes scalars, and its signed average rounds ties away from
zero where the instruction does not, so the signed lanes have no direct form here.
"""

from collections.abc import Sequence
from typing import overload

from krn import math
from krn._internals.operation import FLOAT32_64, operation, refuse
from krn.compiler.dtypes import I8X4, I16X2, INTEGERS, PY_FLOAT, PY_INT, U8X4, U16X2
from krn.compiler.ir import Binary as BinaryNode
from krn.compiler.ir import Const, Expr, Op
from krn.errors import Span
from krn.facts.targets import Target
from krn.frontend.declarations import native_only
from krn.math import absolute_difference, absolute_result, packed_rows
from krn.types.numbers.integer import Packed

from ..types import i8x4, i16x2, u8x4, u16x2

PACKED = frozenset({I8X4, U8X4, I16X2, U16X2})
SIGNED_PACKED = frozenset({I8X4, I16X2})
SCALARS = frozenset(INTEGERS | FLOAT32_64 | {PY_INT, PY_FLOAT})  # what krn.math takes and this module refuses
REFUSE_SCALAR = "krn.simd takes packed words (i8x4, u8x4, i16x2, u16x2), and this operand is a scalar"
INSTEAD_SCALAR = (
    "call krn.math on the scalars, which also computes every lane of a word, or pack the lanes with krn.math.pack"
)


def _negation(args: Sequence[Expr], span: Span) -> Expr:
    """The negation of one lane, wrapping in its type: 0 minus the lane, so -(-128) is -128."""
    (lane,) = args
    return BinaryNode(lane.dtype, Op.SUB, Const(lane.dtype, 0, span=span), lane, span=span)


@operation
def saturating_add[P: Packed](a: P, b: P) -> P:
    """Each lane of `a + b`, clamped to its type's range: a signed lane stops at its minimum or maximum, an unsigned
    lane at 0 or its maximum. Computed lane by lane on every target."""
    return math.saturating_add(a, b)


@operation
def saturating_sub[P: Packed](a: P, b: P) -> P:
    """Each lane of `a - b`, clamped to its type's range, as `saturating_add` clamps a sum."""
    return math.saturating_sub(a, b)


@operation
def max[P: Packed](a: P, b: P) -> P:
    """The larger of each pair of lanes."""
    return math.max(a, b)


@operation
def min[P: Packed](a: P, b: P) -> P:
    """The smaller of each pair of lanes."""
    return math.min(a, b)


@overload
def abs_diff(a: i8x4, b: i8x4) -> u8x4: ...


@overload
def abs_diff(a: u8x4, b: u8x4) -> u8x4: ...


@overload
def abs_diff(a: i16x2, b: i16x2) -> u16x2: ...


@overload
def abs_diff(a: u16x2, b: u16x2) -> u16x2: ...


@operation
def abs_diff[P: Packed](a: P, b: P) -> Packed:
    """The distance `|a - b|` of each pair of lanes, of scalar words. A signed word's distances are unsigned lanes, so
    the result of i8x4 is u8x4 and of i16x2 is u16x2."""
    native_only("simd.abs_diff")


@operation
def avg[P: Packed](a: P, b: P) -> P:
    """The average of each pair of unsigned lanes rounded up, `(a + b + 1) >> 1` (`vavgu`). Signed lanes are refused."""
    return math.avg(a, b)


@operation
def neg[P: Packed](x: P) -> P:
    """Each lane negated, wrapping: the negation of the most negative lane is that lane again (`vneg`)."""
    native_only("simd.neg")


packed_rows(abs_diff, "abs_diff", absolute_difference, native=PACKED, result=absolute_result)
packed_rows(neg, "neg", _negation, native=PACKED)

for _function in (saturating_add, saturating_sub, max, min, abs_diff, avg):
    refuse(_function, Target, operands=SCALARS, reason=REFUSE_SCALAR, instead=INSTEAD_SCALAR)
refuse(neg, Target, operands=SCALARS, reason=REFUSE_SCALAR, instead=INSTEAD_SCALAR)
refuse(
    avg,
    Target,
    operands=SIGNED_PACKED,
    reason="avg takes unsigned lanes: the instruction for a signed average rounds ties away from zero, and krn.math "
    "rounds them half up",
    instead="use krn.math.avg on signed lanes, or convert the lanes to unsigned with .to(...)",
)
