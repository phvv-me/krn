"""The classes of a number: `x.is_(T.nan | T.inf)`."""

from enum import Flag, auto


class Class(Flag):
    """The 10 classes IEEE 754 sorts a float into; a test names any union of them.

    The members are joined with `|`, met with `&` and complemented with `~`, so `T.inf & T.negative` is minus infinity
    and `~T.nan` is every number. An integer is zero or normal. A test reads the bits of the value, never its
    arithmetic, so a subnormal is one on a device whose arithmetic reads it as zero."""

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


signaling, quiet = Class.SIGNALING_NAN, Class.QUIET_NAN
nan = signaling | quiet
inf = Class.NEGATIVE_INFINITY | Class.POSITIVE_INFINITY
normal = Class.NEGATIVE_NORMAL | Class.POSITIVE_NORMAL
subnormal = Class.NEGATIVE_SUBNORMAL | Class.POSITIVE_SUBNORMAL
zero = Class.NEGATIVE_ZERO | Class.POSITIVE_ZERO
finite = normal | subnormal | zero
negative = (
    Class.NEGATIVE_INFINITY | Class.NEGATIVE_NORMAL | Class.NEGATIVE_SUBNORMAL | Class.NEGATIVE_ZERO
)  # a NaN has no side
positive = Class.POSITIVE_INFINITY | Class.POSITIVE_NORMAL | Class.POSITIVE_SUBNORMAL | Class.POSITIVE_ZERO
