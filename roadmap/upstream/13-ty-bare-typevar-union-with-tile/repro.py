# ty error at line 24: no-matching-overload on choose(v, v); pyrefly accepts it.
from typing import Generic, TypeVar, TypeVarTuple, overload


_Item = TypeVar("_Item")
_Dims = TypeVarTuple("_Dims")


class Box(Generic[_Item, *_Dims]): ...


@overload
def choose(x: str, y: str): ...


@overload
def choose[E, *S](x: Box[E, *S], y: Box[E, *S] | E): ...


def choose(x, y): ...


def use(v: Box[int]):
    return choose(v, v)
