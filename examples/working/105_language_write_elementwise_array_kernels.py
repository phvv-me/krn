"""Elementwise array kernels: `add` and `square_root` return new arrays, and the inputs keep their storage

Both kernels return an array that the launch fills, so `add` and `square_root` take NumPy arrays and hand back device
tensors, whose `.numpy()` reads them. Each item reads its elements and writes one result, so the body states the
algorithm and nothing else: no pointer, no launch geometry, no mask. The result is sized by the inputs, and the launch
covers the ragged tail. The inputs stay unchanged, and an in-place `sqrt_()` on a tile is the separate, explicit
mutation, shown in example 120. An annotation with a literal length is checked on the host before any device work, so
`square_root_of_three` refuses a length-4 array by name. Not shown: a length shared by two parameters, which no
annotation expresses yet (#api-shapes). The launch checks the extent of the loop instead: `add` with a shorter `y` is
refused at launch with a ShapeError that names `y`. A tile index gets no such check: example 525 shows a short weight
read past its end, since the device does not check indices (math-semantics rule 13), and example 445 shows the sanitizer
that finds such a read.

Milestone: 1
Topics: elementwise arrays, returned arrays, ragged lengths, empty arrays, literal lengths, refusals
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
from typing import Literal

import numpy as np

import krn
from krn import Vector, empty_like, items, kernel, math
from krn import types as T

log = logging.getLogger("105_language_write_elementwise_array_kernels")


@kernel
def add(x: T.vf32, y: T.vf32) -> T.vf32:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[i] + y[i]
    return out


@kernel
def square_root(x: T.vf32) -> T.vf32:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])
    return out


@kernel
def square_root_of_three(x: Vector[T.f32, Literal[3]]) -> T.vf32:
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])
    return out


def main() -> None:
    level = f"[device {krn.device().target.arch}]"

    total = add(np.array([1, 2, 3], np.float32), np.array([4, 5, 6], np.float32)).numpy()
    np.testing.assert_array_equal(total, [5, 7, 9])
    roots_input = np.array([0, 1, 4, 9], np.float32)
    roots = square_root(roots_input).numpy()
    np.testing.assert_array_equal(roots, [0, 1, 2, 3])
    np.testing.assert_array_equal(roots_input, [0, 1, 4, 9])
    log.info("%s add([1, 2, 3], [4, 5, 6]) = %s; square_root([0, 1, 4, 9]) = %s", level, total.tolist(), roots.tolist())

    rng = np.random.default_rng(0)
    n = 1003  # not a multiple of the block, so the last block is ragged
    x, y = rng.random(n, dtype=np.float32), rng.random(n, dtype=np.float32)
    np.testing.assert_array_equal(add(x, y).numpy(), x + y)
    np.testing.assert_array_equal(square_root(x).numpy(), np.sqrt(x))
    log.info("%s add and square_root on %d floats match numpy bit for bit", level, n)

    empty = np.zeros(0, np.float32)
    assert add(empty, empty).numpy().shape == (0,)
    log.info("%s an empty array returns an empty array", level)

    three = square_root_of_three(np.array([0, 4, 9], np.float32)).numpy()
    np.testing.assert_array_equal(three, [0, 2, 3])
    try:
        square_root_of_three(np.zeros(4, np.float32))
    except TypeError as error:
        assert "`x` must have extent 3" in str(error), str(error)
        log.info("%s a length-4 array refused by the literal length 3 before launch: %s", level, error)
    else:
        raise AssertionError("expected TypeError for an array of length 4")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
