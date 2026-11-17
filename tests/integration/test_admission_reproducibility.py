"""Admission checks a kernel under the reproducibility mode it was captured under. A raw symbol that a row restricted to
repeatable prints runs under repeatable on every Apple device `krn.devices()` lists, and is refused by name under
native, where no row prints it. A native-only symbol beside a generic body leaves the body to repeatable, and both modes
return the same bits. The results match numpy on every device.
"""

import numpy as np
import pytest

import krn
from krn import Items, Reproducibility, Vector, configure, grid, kernel
from krn import types as T
from krn._internals.operation import declaration, missing, native, operation
from krn.compiler.dtypes import U32
from krn.debug import capture
from krn.errors import TargetError
from krn.facts.targets import Apple
from krn.math import popc

ONLY_NATIVE = frozenset({Reproducibility.NATIVE})
ONLY_REPEATABLE = frozenset({Reproducibility.REPEATABLE})


@native(Apple, reproducibility=ONLY_NATIVE, air={U32: "air.popcount.i32"})
@operation
def count_bits_when_native(x: T.u32) -> T.u32:
    return popc(x)


@native(Apple, reproducibility=ONLY_REPEATABLE, air={U32: "air.reverse_bits.i32"})
@missing(instead="launch under reproducibility=repeatable, which has the row")
@declaration
def reverse_bits_when_repeatable(x: T.u32) -> T.u32:
    raise NotImplementedError("a repeatable-only row runs through its name")


@kernel
def count_bits_when_native_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = count_bits_when_native(x[i])


@kernel
def reverse_bits_when_repeatable_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = reverse_bits_when_repeatable(x[i])


def _words() -> np.ndarray:
    random = np.random.default_rng(43).integers(0, np.iinfo(np.uint32).max, size=256, dtype=np.uint32, endpoint=True)
    return np.concatenate([random, np.array([0, 1, 0x80000000, 0xFFFFFFFF], np.uint32)])


def test_a_native_symbol_prints_under_native_and_its_body_runs_under_repeatable() -> None:
    x = _words()
    expected = np.bitwise_count(x).astype(np.uint32)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        for mode in (Reproducibility.NATIVE, Reproducibility.REPEATABLE):
            with configure(reproducibility=mode):
                body = repr(capture(count_bits_when_native_entry, target=device.target).body)
                out = np.zeros_like(x)
                count_bits_when_native_entry[device](x, out, launch=Items(x.size))
            assert ("air.popcount.i32" in body) is (mode is Reproducibility.NATIVE), (device, mode)
            assert np.array_equal(out, expected), (device, mode, out[:4], expected[:4])


def test_a_repeatable_only_symbol_admits_under_repeatable_on_every_apple_device() -> None:
    x = _words()
    expected = np.array([int(f"{int(word):032b}"[::-1], 2) for word in x], np.uint32)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        with configure(reproducibility=Reproducibility.REPEATABLE):
            assert "air.reverse_bits.i32" in repr(
                capture(reverse_bits_when_repeatable_entry, target=device.target).body
            )
            out = np.zeros_like(x)
            reverse_bits_when_repeatable_entry[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])


def test_a_repeatable_only_symbol_is_refused_by_name_under_native() -> None:
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        with (
            configure(reproducibility=Reproducibility.NATIVE),
            pytest.raises(TargetError, match="reproducibility=native"),
        ):
            capture(reverse_bits_when_repeatable_entry, target=device.target)
