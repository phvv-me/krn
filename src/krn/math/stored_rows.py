"""The arithmetic of a complex value of 2 narrow floats, a byte each.

`c16` has 65,536 codes, too many for a table of every pair, so its operators are written on its 2 parts, each of which
computes by the tables of its type: every operation of a part rounds once, as the halves of a `c32` do. A function
of one value is 2 tables of the 2 codes of its operand (`krn.compiler.tabled`), so it is the exact result with each
part rounded once. Capture calls each row here for the operator or the function it names.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import cfp


@kernel
def total[C: cfp](x: C, y: C) -> C:
    return x.dtype(x.real + y.real, x.imag + y.imag)


@kernel
def difference[C: cfp](x: C, y: C) -> C:
    return x.dtype(x.real - y.real, x.imag - y.imag)


@kernel
def product[C: cfp](x: C, y: C) -> C:
    return x.dtype(x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real)


@kernel
def quotient[C: cfp](x: C, y: C) -> C:
    """x / y by Smith's method.

    It divides by the larger part of y first, so no square of a part is formed and a part near the end of the type
    does not leave it."""
    by_real = math.abs(y.imag) <= math.abs(y.real)
    ratio = y.imag / y.real if by_real else y.real / y.imag
    scale = y.real + y.imag * ratio if by_real else y.real * ratio + y.imag
    real = (x.real + x.imag * ratio) / scale if by_real else (x.real * ratio + x.imag) / scale
    imag = (x.imag - x.real * ratio) / scale if by_real else (x.imag * ratio - x.real) / scale
    return x.dtype(real, imag)


@kernel
def negative[C: cfp](x: C) -> C:
    return x.dtype(-x.real, -x.imag)


@kernel
def conjugate[C: cfp](x: C) -> C:
    return x.dtype(x.real, -x.imag)


@kernel
def modulus[C: cfp](x: C):
    """|x|, a float of the type of the parts: the length of the 2 parts, rounded once."""
    return math.hypot(x.real, x.imag)
