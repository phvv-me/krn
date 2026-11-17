"""Accumulation trees over input columns, enumerated up to commutativity.

A leaf is its column index and a node sums its two subtrees. IEEE addition commutes, so each unordered split is
kept once: over n leaves there are (2n-3)!! distinct trees, the candidates a recovery compares.
"""

from collections.abc import Sequence
from itertools import combinations

type Tree = int | tuple[Tree, Tree]


def unordered_trees(leaves: Sequence[int]) -> tuple[Tree, ...]:
    """Every accumulation tree over the leaves, each unordered split once."""
    if len(leaves) == 1:
        return (leaves[0],)
    first, rest = leaves[0], leaves[1:]
    return tuple(
        (left, right)
        for size in range(len(rest))
        for chosen in combinations(rest, size)
        for left in unordered_trees((first, *chosen))
        for right in unordered_trees([leaf for leaf in rest if leaf not in chosen])
    )
