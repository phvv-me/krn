import builtins
from typing import overload

from ..._internals.operation import compose, operation, same_as
from ...compiler.dtypes import HALF
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Packed
from ...types.numbers.scalar import Ordered
from ._extremum import _extremum
from ._operand_sets import NUMBERS


@overload
def max[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: S | float, *more: S | float) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed, D: Rank](a: S | float, b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed](a: S | float, b: S | float, *more: S | float) -> S: ...


@compose(_extremum("max"), Target, operands=NUMBERS | HALF)
@operation
def max[S: Ordered | Packed](a: S | Tile[S] | float, b: S | Tile[S] | float, *more: S | Tile[S] | float) -> S | Tile[S]:
    """Largest of two or more operands, elementwise on tiles: per lane for packed words, NaN-propagating for floats.
    Invalid lanes (outside the tensor) stay invalid and never win. Inside a kernel the builtin `max` is the same
    operation; outside one it is Python's `max`. For two zeros of different sign the sign of the result is unspecified.

    Supported on (generated):
        NVIDIA: sm_80+ native, 8 of 16 operand types composed
        Apple: apple_m1+ composed (2 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types native
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types native
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.max")


same_as(builtins.max, max)
