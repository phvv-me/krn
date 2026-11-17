"""The call forms of `@Unary` and `@Binary` operations, which both checkers must accept with the exact result type: a
float scalar, a Tile and a Tensor keep their type through `tanh`, `atanh` and `cos`, and `copysign` takes the same
kinds of operand beside a literal. `operation_forms_bad.py` holds the rejections."""

from typing import assert_type

from krn import Tensor, Tile
from krn.math import atanh, copysign, cos, exp, floor, fmod, nextafter, relu, sqrt, tanh
from krn.types import f32


def scalars(x: f32, y: f32) -> None:
    assert_type(tanh(x), f32)
    assert_type(atanh(x), f32)
    assert_type(cos(x), f32)
    assert_type(copysign(x, y), f32)
    assert_type(copysign(x, 1.0), f32)
    assert_type(copysign(1.0, y), f32)
    assert_type(exp(x), f32)
    assert_type(sqrt(x), f32)
    assert_type(floor(x), f32)
    assert_type(relu(x), f32)
    assert_type(fmod(x, y), f32)
    assert_type(fmod(x, 1.0), f32)
    assert_type(nextafter(1.0, y), f32)


def tiles(t: Tile[f32], u: Tile[f32]) -> None:
    assert_type(tanh(t), Tile[f32])
    assert_type(atanh(t), Tile[f32])
    assert_type(cos(t), Tile[f32])
    assert_type(copysign(t, u), Tile[f32])
    assert_type(copysign(t, 1.0), Tile[f32])
    assert_type(copysign(t, y=1.0), Tile[f32])
    assert_type(copysign(1.0, t), Tile[f32])
    assert_type(exp(t), Tile[f32])
    assert_type(floor(t), Tile[f32])
    assert_type(fmod(t, u), Tile[f32])
    assert_type(nextafter(1.0, t), Tile[f32])


def tensors(m: Tensor[f32], n: Tensor[f32]) -> None:
    assert_type(tanh(m), Tensor[f32])
    assert_type(atanh(m), Tensor[f32])
    assert_type(cos(m), Tensor[f32])
    assert_type(copysign(m, n), Tensor[f32])
    assert_type(copysign(m, 1.0), Tensor[f32])
    assert_type(copysign(1.0, m), Tensor[f32])
    assert_type(exp(m), Tensor[f32])
    assert_type(sqrt(m), Tensor[f32])
    assert_type(nextafter(m, n), Tensor[f32])
