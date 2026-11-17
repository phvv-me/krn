"""Atomics on every device `krn.devices()` lists, proven by behavior against NumPy: many blocks of one launch increment
the same bins at once, so a lost update would show as a wrong count; running extremes, compare-and-swap winners and
the width refusal are exact. Blocks of a CPU launch run on a thread pool, so the races are real."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, atomic, grid, items, kernel
from krn import types as T
from krn.errors import TargetError

BLOCKS, THREADS = 64, 8
N = BLOCKS * THREADS
ROUNDS = 5  # each concurrent case runs several times, so a race that is rare on one run still shows


@kernel
def histogram(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def running_extremes(x: Vector[T.i32], best: Vector[T.i32], worst: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.max(best, 0, x[i])
        atomic.min(worst, 0, x[i])


@kernel
def take_lock(lock: Vector[T.i32], winners: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < winners.shape[0]:
        old = atomic.cas(lock, 0, 0, 1)
        atomic.add(winners, 0, 1 if old == 0 else 0)


@kernel
def half_total(x: Vector[T.f16], total: Vector[T.f16]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.add(total, 0, x[i])


def test_many_blocks_counting_one_histogram_are_exact_on_every_device() -> None:
    rng = np.random.default_rng(3)
    for _ in range(ROUNDS):
        values = rng.integers(0, 16, N).astype(np.int32)
        for device in krn.devices():
            bins = np.zeros(16, np.int32)
            histogram[device](values, bins, launch=Blocks(BLOCKS, threads=THREADS))
            np.testing.assert_array_equal(bins, np.bincount(values, minlength=16), err_msg=str(device.target.arch))


def test_a_running_maximum_and_minimum_across_many_blocks_equal_numpy_on_every_device() -> None:
    rng = np.random.default_rng(4)
    for _ in range(ROUNDS):
        x = rng.integers(-(10**9), 10**9, N).astype(np.int32)
        for device in krn.devices():
            best = np.array([np.iinfo(np.int32).min], np.int32)
            worst = np.array([np.iinfo(np.int32).max], np.int32)
            running_extremes[device](x, best, worst, launch=Blocks(BLOCKS, threads=THREADS))
            assert best[0] == x.max() and worst[0] == x.min(), str(device.target.arch)


def test_exactly_one_compare_and_swap_wins_the_lock_on_every_device() -> None:
    for _ in range(ROUNDS):
        for device in krn.devices():
            lock = np.zeros(1, np.int32)
            winners = np.zeros(N, np.int32)
            take_lock[device](lock, winners, launch=Blocks(BLOCKS, threads=THREADS))
            assert lock[0] == 1 and winners[0] == 1, str(device.target.arch)


def test_a_float16_atomic_sums_exactly_on_every_device() -> None:
    """The atomic table defines float16 adds on every target: eight ones sum to exactly eight."""
    x = np.ones(8, np.float16)
    for device in krn.devices():
        total = np.zeros(1, np.float16)
        half_total[device](x, total, launch=Blocks(1, threads=8))
        assert total[0] == np.float16(8), str(device.target.arch)


def test_a_misaligned_host_array_is_refused_by_name_before_the_atomics_run() -> None:
    """A host array that starts one byte into its buffer is misaligned for int32. The view refuses it at upload with the
    rule and the fix, so no atomic ever sees a misaligned operand, on every device."""
    buffer = np.zeros(4 * N + 1, np.uint8)
    misaligned = np.ndarray(N, np.int32, buffer=buffer, offset=1)
    assert misaligned.ctypes.data % 4 != 0
    for device in krn.devices():
        bins = np.zeros(16, np.int32)
        with pytest.raises(ValueError, match="aligned"):
            histogram[device](misaligned, bins, launch=Blocks(BLOCKS, threads=THREADS))
        assert not bins.any()


@kernel
def add_u8(x: Vector[T.u8], total: Vector[T.u8]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.add(total, 0, x[i])


@kernel
def add_i16(x: Vector[T.i16], total: Vector[T.i16]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.add(total, 0, x[i])


def test_an_atomic_add_on_an_eight_or_sixteen_bit_integer_is_refused_by_name_on_every_device() -> None:
    """The table defines atomic add on 32- and 64-bit integers and on 16-, 32- and 64-bit floats, so an 8-bit or 16-bit
    integer add is refused at capture on every target, naming the operation, the target and the way out."""
    for device in krn.devices():
        with pytest.raises(TargetError, match=r"atomic\.add is not available on .*not defined for u8") as refused:
            add_u8[device](np.ones(8, np.uint8), np.zeros(1, np.uint8), launch=Blocks(1, threads=8))
        assert "Instead" in str(refused.value), str(refused.value)
        with pytest.raises(TargetError, match=r"atomic\.add is not available on .*not defined for i16") as refused:
            add_i16[device](np.ones(8, np.int16), np.zeros(1, np.int16), launch=Blocks(1, threads=8))
        assert "Instead" in str(refused.value), str(refused.value)


@kernel
def half_extremes(x: Vector[T.f16], best: Vector[T.f16], worst: Vector[T.f16]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.max(best, 0, x[i])
        atomic.min(worst, 0, x[i])


def test_float16_running_extremes_across_many_blocks_are_exact_on_every_device() -> None:
    rng = np.random.default_rng(16)
    for _ in range(ROUNDS):
        x = rng.uniform(-6e4, 6e4, N).astype(np.float16)
        for device in krn.devices():
            best = np.array([-np.inf], np.float16)
            worst = np.array([np.inf], np.float16)
            half_extremes[device](x, best, worst, launch=Blocks(BLOCKS, threads=THREADS))
            assert best[0] == x.max() and worst[0] == x.min(), str(device.target.arch)


@kernel
def a1_histogram(codes: Vector[T.u16], counts: Vector[T.u32], halves: Vector[T.f16], brains: Vector[T.bf16]) -> None:
    for i in items(codes.shape[0]):
        bin = codes[i] >> 8
        atomic.add(counts, bin, T.u32(1))
        atomic.add(halves, bin, T.f16(1.0))
        atomic.add(brains, bin, T.bf16(1.0))


def test_the_a1_histogram_shape_counts_exactly_on_every_device_over_ten_runs() -> None:
    """65536 codes binned by their high byte into 256 bins, through an items loop, with a u32, an f16 and a bf16 column
    updated by atomic adds from blocks at once. Each bin holds exactly 256 codes. The bins start zeroed: an atomic adds
    into what is already there, so uninitialized bins (`empty`) would hold the garbage they started with."""
    codes = np.arange(65536, dtype=np.uint16)
    want = np.bincount(codes >> 8, minlength=256)
    for _ in range(10):
        for device in krn.devices():
            counts = krn.zeros(256, dtype=T.u32, device=device)
            halves = krn.zeros(256, dtype=T.f16, device=device)
            brains = krn.zeros(256, dtype=T.bf16, device=device)
            a1_histogram[device](krn.tensor(codes, device=device), counts, halves, brains)
            np.testing.assert_array_equal(counts.numpy().astype(np.int64), want, err_msg=str(device.target.arch))
            np.testing.assert_array_equal(halves.numpy().astype(np.float64), want, err_msg=str(device.target.arch))
            np.testing.assert_array_equal(brains.numpy().astype(np.float64), want, err_msg=str(device.target.arch))
