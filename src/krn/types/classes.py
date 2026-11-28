import functools
import operator
from enum import Flag, auto


class Class(Flag):
    """The 10 classes IEEE 754 sorts a float into; a test names any union of them."""

    SIGNALING_NAN = auto()
    QUIET_NAN = auto()
    NEGATIVE_INFINITY = auto()
    NEGATIVE_NORMAL = auto()
    NEGATIVE_SUBNORMAL = auto()
    NEGATIVE_ZERO = auto()
    POSITIVE_ZERO = auto()
    POSITIVE_SUBNORMAL = auto()
    POSITIVE_NORMAL = auto()
    POSITIVE_INFINITY = auto()

    def __neg__(self) -> Class:
        """The classes of the negated values: each class of one sign is that of the other, and a NaN stays a NaN."""
        return functools.reduce(operator.or_, (MIRRORED[member] for member in self), Class(0))


MIRRORED = {
    Class.SIGNALING_NAN: Class.SIGNALING_NAN,
    Class.QUIET_NAN: Class.QUIET_NAN,
    Class.NEGATIVE_INFINITY: Class.POSITIVE_INFINITY,
    Class.NEGATIVE_NORMAL: Class.POSITIVE_NORMAL,
    Class.NEGATIVE_SUBNORMAL: Class.POSITIVE_SUBNORMAL,
    Class.NEGATIVE_ZERO: Class.POSITIVE_ZERO,
    Class.POSITIVE_ZERO: Class.NEGATIVE_ZERO,
    Class.POSITIVE_SUBNORMAL: Class.NEGATIVE_SUBNORMAL,
    Class.POSITIVE_NORMAL: Class.NEGATIVE_NORMAL,
    Class.POSITIVE_INFINITY: Class.NEGATIVE_INFINITY,
}
signaling, quiet = Class.SIGNALING_NAN, Class.QUIET_NAN
nan = signaling | quiet
inf = Class.POSITIVE_INFINITY
normal = Class.NEGATIVE_NORMAL | Class.POSITIVE_NORMAL
subnormal = Class.NEGATIVE_SUBNORMAL | Class.POSITIVE_SUBNORMAL
zero = Class.NEGATIVE_ZERO | Class.POSITIVE_ZERO
finite = normal | subnormal | zero
negative = Class.NEGATIVE_INFINITY | Class.NEGATIVE_NORMAL | Class.NEGATIVE_SUBNORMAL | Class.NEGATIVE_ZERO
positive = Class.POSITIVE_INFINITY | Class.POSITIVE_NORMAL | Class.POSITIVE_SUBNORMAL | Class.POSITIVE_ZERO
