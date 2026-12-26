"""Combine compiled predicates and score transformations in argument order."""

from collections.abc import Iterable
from functools import partial

from ... import Kernel, T, kernel
from ..modifiers import Function


@kernel
def intersect[I: T.Integer](left: Kernel[..., bool], right: Kernel[..., bool], *position: I) -> bool:
    if not left(*position):
        return False
    return right(*position)


@kernel
def union[I: T.Integer](left: Kernel[..., bool], right: Kernel[..., bool], *position: I) -> bool:
    if left(*position):
        return True
    return right(*position)


@kernel
def chain[I: T.Integer](first: Kernel[..., T.f32], second: Kernel[..., T.f32], score: T.f32, *position: I) -> T.f32:
    return second(first(score, *position), *position)


def _combine[R](op: Kernel[..., R], left: Function, right: Function, rest: Iterable[Function]) -> partial[R]:
    result = partial(op, left, right)
    for callback in rest:
        result = partial(op, result, callback)
    return result


def and_masks(left: Function, right: Function, *rest: Function) -> partial:
    """Keep keys accepted by every predicate."""
    return _combine(intersect, left, right, rest)


def or_masks(left: Function, right: Function, *rest: Function) -> partial:
    """Keep keys accepted by any predicate."""
    return _combine(union, left, right, rest)


def chain_scores(first: Function, second: Function, *rest: Function) -> partial:
    """Pass each transformed score to the next callback."""
    return _combine(chain, first, second, rest)
