from typing import overload


class Box[E, *S]:
    _shape: tuple[*S]
    _item: list[E]


@overload
def choose(x: str, y: str): ...


@overload
def choose[E, *S](x: Box[E, *S], y: Box[E, *S] | E): ...


def choose(x, y): ...


def use(v: Box[int]):
    return choose(v, v)
