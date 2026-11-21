"""A constant of `krn.math.cte`: a real number held to 100 digits, given at the precision of the type that asks."""

from fractions import Fraction
from typing import Self

from krn.compiler.dtypes import Dtype, as_dtype
from krn.types.numbers.floating import FloatingPoint


class MathConstant(float):
    """A real constant by its decimal digits, which reads as a float wherever a number is written.

    In a kernel it takes the type of the operand beside it, as a literal does, and is the value rounded once to
    that type: `x * cte.log2e` in f32 multiplies by 1 / ln 2 rounded to f32, not by its float64 rounded again. It
    is a float, so a type checker takes it where it takes a literal, and on the host it is the value rounded to
    float64. Indexed by a float type it is the value in that type, `cte.ln2[T.f32]`, and `scaled(places)` is the
    value times 2**places as an integer, for a kernel that computes on integers."""

    digits: str

    def __getitem__[X: FloatingPoint](self, dtype: type[X]) -> X:
        return dtype(self.rounded(as_dtype(dtype)))

    def __new__(cls, digits: str) -> Self:
        made = super().__new__(cls, float(Fraction(digits)))
        made.digits = digits
        return made

    def rounded(self, dtype: Dtype) -> float:
        """The value rounded once, to nearest with ties to even, to the float type `dtype`."""
        exact = Fraction(self.digits)
        size = abs(exact)
        exponent = size.numerator.bit_length() - size.denominator.bit_length()
        exponent -= int(Fraction(2) ** exponent > size)
        unit = Fraction(2) ** (exponent - dtype.man)
        nearest = float(round(exact / unit) * unit)
        if abs(nearest) > dtype.max_finite:
            raise OverflowError(f"{self.digits[:12]}... is past the largest value of {dtype}, {dtype.max_finite}")
        return nearest

    def scaled(self, places: int) -> int:
        """The value times 2**places, rounded to the nearest integer."""
        return round(Fraction(self.digits) * Fraction(2) ** places)
