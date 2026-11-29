from typing import Generic, TypeVar, TypeVarTuple, overload


_T = TypeVar("_T")
_Shape = TypeVarTuple("_Shape")


class Tile(Generic[_T, *_Shape]): ...


@overload
def pick(x: str, y: str) -> str: ...


@overload
def pick[E, *S](x: Tile[E, *S], y: Tile[E, *S] | E) -> Tile[E, *S]: ...


def pick(x, y):
    raise NotImplementedError


def leaky(v: Tile[int, int, int]) -> Tile[int, int, int]:
    return pick(v, v)
