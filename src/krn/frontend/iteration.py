from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, overload
from typing import Literal as L

from ..types.numbers.integer import Integer, i64
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture

if TYPE_CHECKING:
    from .tensor import Tensor
    from .tile import Rank


@overload
def items(count: Integer | int, /) -> Iterator[i64]: ...


@overload
def items(count: Integer | int, other: Integer | int, /, *counts: Integer | int) -> Iterator[tuple[i64, ...]]: ...


@overload
def items[E: Scalar, S](tensor: Tensor[E, L[1], S], /) -> Iterator[i64]: ...


@overload
def items[E: Scalar, R: Rank, S](tensor: Tensor[E, R, S], /) -> Iterator[tuple[i64, ...]]: ...


def items[S](*counts: Integer | int | Tensor[Scalar, Rank, S]) -> Iterator[i64] | Iterator[tuple[i64, ...]]:
    """The items this thread owns out of `count`: thread `t` of `T` gets `t`, `t + T`, `t + 2T` and so on."""
    intercepted_by_capture("items")


def sum[S: Scalar](terms: Iterable[S], /) -> S:
    """The terms added in order, in the type of the terms."""
    intercepted_by_capture("sum")
