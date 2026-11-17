"""The serial recurrence h = a * h + b applied one step at a time, the reference that every scan is checked against.

It deliberately does not fold with `compose`: a bug in the composition then shows up as a mismatch rather than being
copied into the oracle. The states are inclusive, one per step, so the initial state is not repeated.
"""

from collections.abc import Sequence
from fractions import Fraction

from .affine import AffinePair

FLOAT32_EPS = 2.0**-23


def serial_recurrence[T: (int, float, Fraction)](h0: T, steps: Sequence[AffinePair[T]]) -> list[T]:
    """The state after each step, starting from `h0`; an empty sequence of steps gives no states."""
    h = h0
    states: list[T] = []
    for step in steps:
        h = step.a * h + step.b
        states.append(h)
    return states


def float32_bound(start: float, steps: Sequence[AffinePair[float]]) -> float:
    """The largest error a float32 scan of `steps` from `start` may show against the exact recurrence: 2 n eps (|start|
    + sum |b|) for n steps. With every |a| <= 1 the states stay within |start| + sum |b|, each of the n steps rounds one
    of them, and the tree order and the serial order each contribute that much; a larger |a| is not covered."""
    return 2 * len(steps) * FLOAT32_EPS * (abs(start) + sum(abs(step.b) for step in steps))
