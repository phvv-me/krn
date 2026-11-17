"""The replay contract of a tunable kernel, device-free: what `Replay.of` refuses by name, how it groups overlapping
tensors into copies, and which tensors a replay may read in place. The copy of the bytes itself is `Snapshot.take`,
which needs a device; its dependency is the byte-copy route each backend has (`copy_bytes`), checked by the backend
rows, not here."""

import numpy as np
import pytest

from krn import Vector, items, kernel
from krn import types as T
from krn._internals.tuning.replay import Replay
from krn.compiler.heuristics import Extent
from krn.debug import capture
from krn.errors import CaptureError


@kernel
def plain(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


@kernel
def printing(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
        print(x[i])  # the device print of krn, which a replay would repeat: the refusal this test checks


def _captured(kernel_fn):
    sample = np.zeros(8, np.float32)
    return capture(kernel_fn, sample, sample.copy(), target=_apple())


def _apple():
    from krn import targets

    return targets.Apple.of("apple_m4")


def test_a_kernel_that_prints_is_refused_by_name_because_every_replay_would_repeat_the_output() -> None:
    with pytest.raises(CaptureError, match="print"):
        Replay.of(_captured(printing), [("x", Extent(0, 32, False)), ("out", Extent(0, 32, True))], frozenset())


def test_a_kernel_without_external_effects_is_admitted() -> None:
    replay = Replay.of(_captured(plain), [("x", Extent(0, 32, False)), ("out", Extent(0, 32, True))], frozenset({3}))
    assert replay.after == frozenset({3})


def test_an_overlapping_write_is_copied_with_each_alias_at_its_distance_from_the_copy_start() -> None:
    kernel = _captured(plain)
    # `out` writes bytes 16 to 48; `x` reads bytes 0 to 32 of another tensor that overlaps it in memory
    replay = Replay.of(kernel, [("x", Extent(0, 32, False)), ("out", Extent(16, 48, True))], frozenset())
    assert len(replay.copies) == 1
    copy = replay.copies[0]
    assert (copy.low, copy.high) == (0, 48)
    offsets = {alias.name: (alias.offset, alias.nbytes) for alias in copy.tensors}
    assert offsets == {"x": (0, 32), "out": (16, 32)}, "each alias keeps its distance inside the copy"
    assert replay.shared == (), "every tensor of the overlap is in the copy, so none is read in place"


def test_a_read_only_tensor_with_no_overlapping_write_is_read_in_place_and_not_copied() -> None:
    kernel = _captured(plain)
    replay = Replay.of(kernel, [("weights", Extent(64, 128, False)), ("out", Extent(0, 32, True))], frozenset())
    assert replay.shared == ("weights",)
    assert [alias.name for copy in replay.copies for alias in copy.tensors] == ["out"]


def test_disjoint_writes_make_separate_copies() -> None:
    kernel = _captured(plain)
    replay = Replay.of(kernel, [("a", Extent(0, 16, True)), ("b", Extent(64, 80, True))], frozenset())
    assert [(copy.low, copy.high) for copy in replay.copies] == [(0, 16), (64, 80)]


def test_a_seed_outside_a_64_bit_stream_key_is_refused() -> None:
    with pytest.raises(ValueError, match="64-bit"):
        Replay(after=frozenset(), copies=(), shared=(), seed=2**64)
    assert Replay(after=frozenset(), copies=(), shared=(), seed=2**64 - 1).seed == 2**64 - 1
