"""Affine steps h -> a * h + b, the map one term of a linear recurrence applies.

`compose(left, right)` is the step that applies `left` and then `right`, and `IDENTITY` is h -> h. Over int and Fraction
values composition is associative and `IDENTITY` is neutral on both sides, so a scan may regroup its operands. Floating
point results are not claimed associative or shape-invariant: regrouping can change the last bits, so a scan is checked
against the serial recurrence under its numerical contract, never for bitwise equality.
"""

from fractions import Fraction

from krn._internals.dataclass import value


@value
class AffinePair[T: (int, float, Fraction)]:
    """The step h -> a * h + b: `a` scales the state, then `b` is added."""

    a: T
    b: T


def compose[T: (int, float, Fraction)](left: AffinePair[T], right: AffinePair[T]) -> AffinePair[T]:
    """The step that applies `left` first: h -> right.a * (left.a * h + left.b) + right.b."""
    return AffinePair(a=right.a * left.a, b=right.a * left.b + right.b)


IDENTITY = AffinePair(a=1, b=0)
