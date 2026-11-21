from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import F32, F64, I32
from ...compiler.ir import Expr, Intrinsic
from ...errors import CaptureError, Span
from ...facts.targets import NV, Apple
from ...types import i32
from ...types.numbers.floating import fp
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .where import where


def _ldexp(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The rows admit each position's type from one set, so each position is checked here by name."""
    x, exponent = operands
    if x.dtype not in (F32, F64):
        raise CaptureError(span, f"ldexp needs an f32 or f64 x, got {x.dtype}; convert it with .to(T.f32)")
    if exponent.dtype != I32:
        raise CaptureError(span, f"ldexp takes an i32 exponent, got {exponent.dtype}: convert it with .to(T.i32)")
    return Intrinsic(_lanes(x.dtype, shape), "ldexp", (x, exponent), span=span)


@_elementwise
@compose(_ldexp, NV, Apple, operands=frozenset({F32, F64, I32}))
@operation
def ldexp[F: fp](x: F, exponent: i32) -> F:
    """IEEE scaling by a power of two; overflow returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (math predicate or intrinsic needs an f32 or f64 scalar, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    Where no native row exists (the CPU), the body scales by exact powers of two: steps of 2**64 while the exponent is
    large, then 2**32 down to 2**1, so the result is exact in the normal range, and a subnormal result is rounded at
    each step.
    """
    scaled = x
    rest = where(exponent > 2200, 2200, where(exponent < -2200, -2200, exponent))
    for _ in range(35):
        up = rest >= 64
        down = rest <= -64
        scaled = where(up, scaled * 1.8446744073709552e19, where(down, scaled * 5.421010862427522e-20, scaled))
        rest = where(up, rest - 64, where(down, rest + 64, rest))
    up = rest >= 32
    down = rest <= -32
    scaled = where(up, scaled * 4294967296.0, where(down, scaled * 2.3283064365386963e-10, scaled))
    rest = where(up, rest - 32, where(down, rest + 32, rest))
    up = rest >= 16
    down = rest <= -16
    scaled = where(up, scaled * 65536.0, where(down, scaled * 1.52587890625e-05, scaled))
    rest = where(up, rest - 16, where(down, rest + 16, rest))
    up = rest >= 8
    down = rest <= -8
    scaled = where(up, scaled * 256.0, where(down, scaled * 0.00390625, scaled))
    rest = where(up, rest - 8, where(down, rest + 8, rest))
    up = rest >= 4
    down = rest <= -4
    scaled = where(up, scaled * 16.0, where(down, scaled * 0.0625, scaled))
    rest = where(up, rest - 4, where(down, rest + 4, rest))
    up = rest >= 2
    down = rest <= -2
    scaled = where(up, scaled * 4.0, where(down, scaled * 0.25, scaled))
    rest = where(up, rest - 2, where(down, rest + 2, rest))
    up = rest >= 1
    down = rest <= -1
    scaled = where(up, scaled * 2.0, where(down, scaled * 0.5, scaled))
    return scaled
