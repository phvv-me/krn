from ._base import (
    CPU,
    NV,
    Apple,
    Versioned,
    _libm,
    bf16,
    f16,
    f32,
    fp,
    i32,
    intercepted_by_capture,
    kernel,
    math,
    operation,
)
from ._half_exact import _half_exact
from ._half_once import _half_once


@Versioned
@_libm
@operation
def log1p[F: fp](x: F) -> F:
    """log(1 + x), accurate near zero: -infinity at -1, NaN below -1, and infinity at infinity."""
    intercepted_by_capture("math.log1p")


log1p.within(f32, approx={Apple: 2.9}, precise={NV: 0.91, Apple: 0.86, CPU: 0.82})


@kernel
def _reduced[F: fp](x: F) -> tuple[F, F, F]:
    """The exponent k of 1 + x = 2**k m as a float, rest = m - 1, and what the rounding of 1 + x dropped."""
    total = 1.0 + x
    shifted = math.bitcast(total, i32) + 0x004AFB0D
    near = (x > -0.29289323091506958) and (x < 0.41421353816986084)
    k = math.where(near, 0, (shifted >> 23) - 127)
    rest = x if near else math.bitcast((shifted & 0x007FFFFF) + 0x3F3504F3, x.dtype) - 1.0
    dropped = (1.0 - (total - x) if k >= 2 else x - (total - 1.0)) / total
    return k.to(x.dtype), rest, x * 0.0 if near or (k >= 25) else dropped


@log1p.on(Apple)
def _(x: f32):
    """log(1 + x) of an f32 on an Apple GPU, by fdlibm's log1pf; Metal has no function for it."""
    exponent, rest, carry = _reduced(x)
    ratio = rest / (2.0 + rest)
    square = ratio * ratio
    fourth = square * square
    odd = square * math.poly(fourth, (0.66666662693, 0.28498786688))
    series = odd + fourth * math.poly(fourth, (0.40000972152, 0.24279078841))
    half_square = 0.5 * rest * rest
    low = exponent * 9.0580006145e-06 + carry
    value = ratio * (half_square + series) + low - half_square + rest + exponent * 6.9313812256e-01
    value = x if math.abs(x) < 5.9604644775390625e-08 else value
    value = math.log(1.0 + x) if x <= -1.0 else value
    return x if (x != x) or (x > 3.4028234663852886e38) else value


@log1p.on(Apple, method="approx")
def _(x: f32):
    """The approximate log(1 + x) on an Apple GPU: the log of the sum, plus what its rounding dropped."""
    total = 1.0 + x
    value = math.log(total, method="precise")
    carried = value + math.div(x - (total - 1.0), total, method="approx")
    return x if total == 1.0 or total == math.inf else carried if total > 0.0 else value


@log1p.on(CPU)
def _(x: f16 | bf16):
    """log(1 + x) of a half on a CPU, exact on every code."""
    return _half_exact(x, function=log1p)


@log1p.on(Apple)
def _(x: bf16):
    """log(1 + x) of a bf16 on an Apple GPU: the f32 function, rounded once."""
    return _half_once(x, function=log1p)


@log1p.on(NV)
def _(x: f16):
    """log(1 + x) of an f16 on an NVIDIA GPU, exact on every code."""
    return _half_exact(x, function=log1p)
