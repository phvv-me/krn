"""The rounding modes of a conversion: `x.to(T.i32, T.rd)`."""

from enum import StrEnum, auto


class Rounding(StrEnum):
    """The side a conversion that must round sends its value to."""

    NEAREST = auto()  # the nearest value, a tie to the even one
    DOWN = auto()  # toward minus infinity
    UP = auto()  # toward plus infinity
    ZERO = auto()  # toward zero


rn, rd, ru, rz = Rounding.NEAREST, Rounding.DOWN, Rounding.UP, Rounding.ZERO
