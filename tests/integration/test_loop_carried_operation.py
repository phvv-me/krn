"""A range loop that reassigns the parameters of an operation body computes what the same body does without the loop, on
every device `krn.devices()` lists. The body is ten Philox-4x32 rounds, and the reference is the Python-integer
oracle of the Random123 definition, which the published known-answer vectors pin. The union-annotated case reproduces a
miscompile found while building `krn.rng`: with `u32 | Tile[u32]` parameters, as `krn.rng` writes them, the looping body
returned the wrong word on every element, while the same annotations on a body without a loop, and a loop with plain
parameters, were exact."""

from collections.abc import Callable

import numpy as np

import krn
from krn import Items, Kernel, Vector, items, kernel
from krn import types as T
from krn._internals.operation import operation
from krn.frontend.tile import Tile
from krn.types import Integer, u32, u64

MASK = 0xFFFFFFFF
N = 300


@operation
def loop_union(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
) -> u32 | Tile[u32]:
    for _ in range(10):
        p0 = u64(0xD2511F53) * u64(c0)
        p1 = u64(0xCD9E8D57) * u64(c2)
        hi0, lo0 = u32(p0 >> 32), u32(p0)
        hi1, lo1 = u32(p1 >> 32), u32(p1)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    return c0


@operation
def loop_plain[U: Integer](c0: U, c1: U, c2: U, c3: U, k0: U, k1: U) -> U:
    for _ in range(10):
        p0 = u64(0xD2511F53) * u64(c0)
        p1 = u64(0xCD9E8D57) * u64(c2)
        hi0, lo0 = u32(p0 >> 32), u32(p0)
        hi1, lo1 = u32(p1 >> 32), u32(p1)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    return c0


@operation
def one_round_union(
    c0: u32 | Tile[u32],
    c1: u32 | Tile[u32],
    c2: u32 | Tile[u32],
    c3: u32 | Tile[u32],
    k0: u32 | Tile[u32],
    k1: u32 | Tile[u32],
) -> u32 | Tile[u32]:
    p1 = u64(0xCD9E8D57) * u64(c2)
    return u32(p1 >> 32) ^ c1 ^ k0


@kernel
def run_loop_union(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    out: Vector[T.u32],
) -> None:
    for i in items(c0.shape[0]):
        out[i] = loop_union(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i])


@kernel
def run_loop_plain(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    out: Vector[T.u32],
) -> None:
    for i in items(c0.shape[0]):
        out[i] = loop_plain(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i])


@kernel
def run_one_round_union(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    out: Vector[T.u32],
) -> None:
    for i in items(c0.shape[0]):
        out[i] = one_round_union(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i])


def philox_word0(c: list[int], k: list[int], rounds: int) -> int:
    """Word 0 of the Philox-4x32 block after `rounds` rounds, from the Random123 round definition."""
    for _ in range(rounds):
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k[0]) & MASK, p1 & MASK, ((p0 >> 32) ^ c[3] ^ k[1]) & MASK, p0 & MASK]
        k = [(k[0] + 0x9E3779B9) & MASK, (k[1] + 0xBB67AE85) & MASK]
    return c[0]


def one_round_reference(c: list[int], k: list[int]) -> int:
    """The first round's word 0 alone: `hi(M1 * c2) ^ c1 ^ k0`."""
    return ((0xCD9E8D57 * c[2]) >> 32) ^ c[1] ^ k[0]


def _draw() -> tuple[list[np.ndarray], list[list[int]], list[list[int]]]:
    rng = np.random.default_rng(11)
    arrays = [rng.integers(0, 2**32, N, dtype=np.uint32) for _ in range(6)]
    rows = list(zip(*[a.tolist() for a in arrays], strict=True))
    return arrays, [list(r[:4]) for r in rows], [list(r[4:]) for r in rows]


def _check(kernel_fn: Kernel, reference: Callable[[list[int], list[int]], int]) -> None:
    arrays, counters, keys = _draw()
    want = np.array([reference(c, k) for c, k in zip(counters, keys, strict=True)], np.uint32)
    for device in krn.devices():
        out = np.zeros(N, np.uint32)
        kernel_fn[device](*arrays, out, launch=Items(N))
        mismatched = int(np.count_nonzero(out != want))
        assert mismatched == 0, f"{device.target.arch}: {mismatched} of {N} words differ from the reference"


def test_a_loop_reassigning_union_annotated_parameters_matches_the_reference_on_every_device() -> None:
    _check(run_loop_union, lambda c, k: philox_word0(c, k, 10))


def test_a_loop_reassigning_plain_parameters_matches_the_reference_on_every_device() -> None:
    _check(run_loop_plain, lambda c, k: philox_word0(c, k, 10))


def test_a_union_annotated_body_without_a_loop_matches_the_reference_on_every_device() -> None:
    _check(run_one_round_union, one_round_reference)
