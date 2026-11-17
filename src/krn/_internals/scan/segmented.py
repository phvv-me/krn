"""Segmented scans: one recurrence per segment of a flat sequence, each started from its own initial state.

A segment is the run of steps between two reset offsets. `combine` is the associative operator a cooperative scan folds:
a flagged step starts a segment and discards everything folded before it, so no prefix reads another sequence. Empty
segments contribute no steps and keep their initial state. `segmented_recurrence` is the reference that the fold is
checked against: it runs the serial oracle on each segment alone.
"""

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise

from krn._internals.dataclass import value

from .affine import AffinePair, compose
from .serial import serial_recurrence


@value
class Flagged[T: (int, float, Fraction)]:
    """A step, flagged when it is the first step of its segment."""

    reset: bool
    step: AffinePair[T]


def combine[T: (int, float, Fraction)](left: Flagged[T], right: Flagged[T]) -> Flagged[T]:
    """Fold `left` then `right`: a flagged `right` replaces the fold, else the steps compose under `left`'s flag."""
    if right.reset:
        return right
    return Flagged(reset=left.reset, step=compose(left.step, right.step))


@value
class SegmentedScan[T: (int, float, Fraction)]:
    """`inclusive[i]` is the state after step i, `exclusive[i]` the state before it, `final[s]` after segment s."""

    inclusive: tuple[T, ...]
    exclusive: tuple[T, ...]
    final: tuple[T, ...]


def segmented_recurrence[T: (int, float, Fraction)](
    initial: Sequence[T], steps: Sequence[AffinePair[T]], offsets: Sequence[int]
) -> SegmentedScan[T]:
    """Run the recurrence on each segment `steps[offsets[s]:offsets[s + 1]]` from `initial[s]`.

    offsets: one entry more than `initial`, starting at 0, ending at len(steps), and never decreasing.
    """
    if len(offsets) != len(initial) + 1 or offsets[0] != 0 or offsets[-1] != len(steps):
        raise ValueError("offsets need one entry more than initial, starting at 0 and ending at len(steps)")
    if any(stop < start for start, stop in pairwise(offsets)):
        raise ValueError(f"offsets {list(offsets)} decrease, so a segment would have negative length")
    inclusive: list[T] = []
    exclusive: list[T] = []
    final: list[T] = []
    for h0, (start, stop) in zip(initial, pairwise(offsets), strict=True):
        states = serial_recurrence(h0, steps[start:stop])
        before = [h0, *states]
        inclusive += states
        exclusive += before[:-1]
        final.append(before[-1])
    return SegmentedScan(inclusive=tuple(inclusive), exclusive=tuple(exclusive), final=tuple(final))
