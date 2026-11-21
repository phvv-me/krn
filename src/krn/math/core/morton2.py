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
def morton2(x: u8, y: u8) -> u16: ...


@overload
def morton2(x: u16, y: u16) -> u32: ...


@overload
def morton2(x: u32, y: u32) -> u64: ...


@overload
def morton2[D: Rank](x: Tile[u8, D], y: Tile[u8, D]) -> Tile[u16, D]: ...


@overload
def morton2[D: Rank](x: Tile[u16, D], y: Tile[u16, D]) -> Tile[u32, D]: ...


@overload
def morton2[D: Rank](x: Tile[u32, D], y: Tile[u32, D]) -> Tile[u64, D]: ...


@compose(_interleave_bits, Target, operands=BIT_SPREAD_OPERANDS)
@operation
def morton2(
    x: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
    y: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
) -> u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64]:
    """The Morton (Z-order) key of the coordinates `x` and `y`: their bits interleaved with `x` in the even bits, so
    keys close in 2-D stay close in memory. The same as `interleave_bits(x, y)`, which it shares its builder with.

    Supported on:
        every target: the same route as `interleave_bits`

    """
    intercepted_by_capture("math.morton2")
