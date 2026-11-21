from typing import overload

from ..._internals.operation import compose, operation
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types import u32
from ...types.numbers.integer import u8, u16, u64
from ._interleave_bits import _interleave_bits
from ._operand_sets import BIT_SPREAD_OPERANDS


@overload
def interleave_bits(even: u8, odd: u8) -> u16: ...


@overload
def interleave_bits(even: u16, odd: u16) -> u32: ...


@overload
def interleave_bits(even: u32, odd: u32) -> u64: ...


@overload
def interleave_bits[D: Rank](even: Tile[u8, D], odd: Tile[u8, D]) -> Tile[u16, D]: ...


@overload
def interleave_bits[D: Rank](even: Tile[u16, D], odd: Tile[u16, D]) -> Tile[u32, D]: ...


@overload
def interleave_bits[D: Rank](even: Tile[u32, D], odd: Tile[u32, D]) -> Tile[u64, D]: ...


@compose(_interleave_bits, Target, operands=BIT_SPREAD_OPERANDS)
@operation
def interleave_bits(
    even: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
    odd: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
) -> u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64]:
    """Bit 2i of the result is bit i of `even`, and bit 2i+1 is bit i of `odd`: the Morton (Z-order) key of two
    coordinates. Each u8 pair gives a u16, each u16 pair a u32 and each u32 pair a u64, on scalars and tiles alike.
    Every bit pattern is in the domain, so there are no ties and no NaN. `deinterleave_bits` is the inverse.

    Supported on:
        every target: each operand is widened and spread with the shift, or and mask steps of Morton codes, and the
        odd one shifts into place. No target has a faster row, since PTX and GCN have no bit-deposit instruction and
        Apple's `air.interleave` is not lowered by the M4 Pro's compiler, so Apple takes this route too

    """
    intercepted_by_capture("math.interleave_bits")
