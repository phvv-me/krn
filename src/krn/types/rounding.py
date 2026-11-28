from enum import StrEnum, auto


class Rounding(StrEnum):
    """The side a conversion that must round sends its value to."""

    NEAREST = auto()
    DOWN = auto()
    UP = auto()
    ZERO = auto()
    AWAY = auto()


rn, rd, ru, rz, ra = Rounding.NEAREST, Rounding.DOWN, Rounding.UP, Rounding.ZERO, Rounding.AWAY
