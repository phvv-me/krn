"""`math.cdiv` against exact ceiling division on every device `krn.devices()` lists. Hypothesis draws the lanes over the
full 32-bit range of each signedness; the reference is Python's integers, which share no code with the kernel. The one
quotient outside the type, the signed minimum divided by -1, raises OverflowError and is not drawn."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T


@kernel
def ceil_div_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cdiv(a[i], b[i])


@kernel
def ceil_div_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cdiv(a[i], b[i])


def signed_pairs() -> st.SearchStrategy[list[tuple[int, int]]]:
    bound = 2**31
    pair = st.tuples(st.integers(-bound, bound - 1), st.integers(-bound, bound - 1)).filter(
        lambda p: p[1] != 0 and p != (-bound, -1)
    )
    return st.lists(pair, min_size=1, max_size=200)


@settings(max_examples=25, deadline=None)
@given(signed_pairs())
def test_signed_cdiv_equals_exact_ceiling_division_on_every_device(pairs: list[tuple[int, int]]) -> None:
    a = np.array([p[0] for p in pairs], np.int32)
    b = np.array([p[1] for p in pairs], np.int32)
    want = [-((-x) // y) for x, y in pairs]
    for device in krn.devices():
        out = np.zeros(a.size, np.int32)
        ceil_div_i32[device](a, b, out, launch=Items(a.size))
        np.testing.assert_array_equal(out, want)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 2**32 - 1), st.integers(1, 2**32 - 1)), min_size=1, max_size=200))
def test_unsigned_cdiv_equals_exact_ceiling_division_on_every_device(pairs: list[tuple[int, int]]) -> None:
    a = np.array([p[0] for p in pairs], np.uint32)
    b = np.array([p[1] for p in pairs], np.uint32)
    want = [-((-x) // y) for x, y in pairs]
    for device in krn.devices():
        out = np.zeros(a.size, np.uint32)
        ceil_div_u32[device](a, b, out, launch=Items(a.size))
        np.testing.assert_array_equal(out, want)
