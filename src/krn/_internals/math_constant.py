from fractions import Fraction
from typing import Self

from ..compiler.dtypes import Dtype, as_dtype
from ..types.numbers.floating import FloatingPoint


class MathConstant(float):
    """A real constant by its decimal digits, which reads as a float wherever a number is written."""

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
