"""`warp.sum` prints one instruction where the target has it. On every Apple device `krn.devices()` lists, the integers
of 8 to 32 bits are exact against NumPy over full simdgroups. A float of 16 or 32 bits prints
`simd_sum` under reproducibility native, where the hardware adds in the pairwise order of offsets 1 to 16, and keeps the
shuffle butterfly under repeatable, which pins the butterfly's order. Under portable the capture also keeps it, and the
launch refuses its float32 add on Apple by name. A 64-bit total keeps the butterfly.
NVIDIA has no device here, so its rows are read from the NVVM text of a capture: `redux.sync.add` over the active lanes
for 32-bit integers from sm_80, whose mask is a u32 for both signednesses, and the butterfly for 8 and 16-bit integers
and for floats."""

import re

import numpy as np
import pytest

import krn
from krn import Blocks, Portable, Reproducibility, Vector, configure, grid, kernel, warp
from krn import types as T
from krn.debug import capture, emit
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Apple, Target
from tests.helpers.warp_kernels import (
    CASES,
    _warp_totals,
    sum_i8,
    sum_i16,
    sum_i32,
    sum_u8,
    sum_u16,
    sum_u32,
    sum_under_warp_branch,
)

LANES = 256  # eight full simdgroups on Apple, one block of the float order test
SIMDGROUP = 32
GROUPS = 200  # simdgroups of the float order test
NVIDIA_TARGETS = (Target.of("sm_80"), Target.of("sm_86"), Target.of("sm_90a"))
REDUX = re.compile(r"(%[\w.]+) = call i32 @llvm\.nvvm\.redux\.sync\.add\(i32 %[\w.]+, i32 (%[\w.]+)\)")
REDUX_DECLARE = "declare i32 @llvm.nvvm.redux.sync.add(i32, i32)"
REDUX_MASK_U32 = re.compile(  # the NVVM text prints both masks as i32, so the captured IR names the u32 truncation
    r"name='llvm\.nvvm\.redux\.sync\.add', args=\(Var\(.*?\), Truncate\(type=Dtype\(kind=<Kind\.UINT: 'uint'>, bits=32"
)


@kernel
def sum_u64(x: Vector[T.u64], out: Vector[T.u64]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_f16(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def sum_bool(x: Vector[T.u32], out: Vector[T.u1]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(T.u1(x[i] > 3))


@kernel
def sum_u32_under_thread_branch(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if x[i] > 3:
        out[i] = warp.sum(x[i])


def test_warp_sum_is_exact_at_each_integer_width_over_full_simdgroups_on_every_apple_device() -> None:
    rng = np.random.default_rng(53)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        for fn, dtype in CASES:
            info = np.iinfo(dtype)
            values = rng.integers(info.min, info.max, size=LANES, dtype=dtype, endpoint=True)
            out = np.zeros(LANES, dtype)
            fn[device](values, out, launch=Blocks(1, threads=LANES))
            expected = _warp_totals(values, dtype, device.target.warp_size)
            assert np.array_equal(out, expected), (device, dtype, out[:4])


def test_warp_sum_of_u64_keeps_the_butterfly_and_is_exact_on_every_apple_device() -> None:
    rng = np.random.default_rng(59)
    info = np.iinfo(np.uint64)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "simd_sum" not in repr(capture(sum_u64, target=device.target).body), device
        values = rng.integers(info.min, info.max, size=LANES, dtype=np.uint64, endpoint=True)
        out = np.zeros(LANES, np.uint64)
        sum_u64[device](values, out, launch=Blocks(1, threads=LANES))
        expected = _warp_totals(values, np.uint64, device.target.warp_size)
        assert np.array_equal(out, expected), (device, out[:4])


def _simdgroups(seed: int) -> np.ndarray:
    """Float32 values of GROUPS full simdgroups, one per row, with exponents from 2**-8 to 2**8 as in the probe."""
    rng = np.random.default_rng(seed)
    shape = (GROUPS, SIMDGROUP)
    return (rng.standard_normal(shape) * 2.0 ** rng.integers(-8, 9, shape)).astype(np.float32)


def _xor_tree(values: np.ndarray, offsets: tuple[int, ...]) -> np.ndarray:
    """The float32 total each lane holds after a butterfly over `offsets` in that order, one simdgroup per row."""
    total = values.copy()
    for offset in offsets:
        total = total + total[:, np.arange(SIMDGROUP) ^ offset]
    return total


def test_warp_sum_of_f32_prints_the_native_simd_sum_and_matches_the_float64_sum_on_every_apple_device() -> None:
    rng = np.random.default_rng(61)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.simd_sum.f32" in repr(capture(sum_f32, target=device.target).body), device
        values = rng.uniform(-1.0, 1.0, size=LANES).astype(np.float32)
        out = np.zeros(LANES, np.float32)
        sum_f32[device](values, out, launch=Blocks(1, threads=LANES))
        expected = _warp_totals(values.astype(np.float64), np.float64, device.target.warp_size)
        assert np.allclose(out, expected, rtol=1e-5, atol=1e-5), (device, out[:4], expected[:4])


def test_warp_sum_of_f16_prints_the_native_simd_sum_and_matches_the_float64_sum_on_every_apple_device() -> None:
    rng = np.random.default_rng(67)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.simd_sum.f16" in repr(capture(sum_f16, target=device.target).body), device
        values = rng.uniform(-1.0, 1.0, size=LANES).astype(np.float16)
        out = np.zeros(LANES, np.float16)
        sum_f16[device](values, out, launch=Blocks(1, threads=LANES))
        expected = _warp_totals(values.astype(np.float64), np.float64, device.target.warp_size)
        assert np.allclose(out, expected, rtol=1e-2, atol=5e-2), (device, out[:4], expected[:4])


def test_native_warp_sum_of_f32_is_the_pairwise_xor_tree_bit_for_bit_on_every_apple_device() -> None:
    values = _simdgroups(20261111)
    pairwise = _xor_tree(values, (1, 2, 4, 8, 16))
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        out = np.zeros(values.size, np.float32)
        with configure(reproducibility=Reproducibility.NATIVE):
            assert "air.simd_sum.f32" in repr(capture(sum_f32, target=device.target).body), device
            sum_f32[device](values.reshape(-1), out, launch=Blocks(GROUPS * SIMDGROUP // LANES, threads=LANES))
        bits = out.reshape(values.shape).view(np.uint32)
        mismatched = np.any(bits != pairwise[:, :1].view(np.uint32), axis=1)
        assert not mismatched.any(), (device, int(mismatched.sum()), "the float sum is not the pairwise XOR tree here")


def test_repeatable_warp_sum_of_f32_keeps_the_butterfly_bit_for_bit_on_every_apple_device() -> None:
    values = _simdgroups(20261112)
    butterfly = _xor_tree(values, (16, 8, 4, 2, 1))
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        out = np.zeros(values.size, np.float32)
        with configure(reproducibility=Reproducibility.REPEATABLE):
            assert "simd_sum" not in repr(capture(sum_f32, target=device.target).body), device
            sum_f32[device](values.reshape(-1), out, launch=Blocks(GROUPS * SIMDGROUP // LANES, threads=LANES))
        got = out.reshape(values.shape)
        assert np.array_equal(got.view(np.uint32), butterfly.view(np.uint32)), device
        totals = values.astype(np.float64).sum(axis=1, keepdims=True)
        assert np.allclose(got, totals, rtol=1e-5, atol=1e-5), device


def test_portable_warp_sum_of_f32_takes_the_butterfly_and_is_refused_by_name_on_every_apple_device() -> None:
    values = _simdgroups(20261113)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
            assert "simd_sum" not in repr(capture(sum_f32, target=device.target).body), device
            with pytest.raises(TargetError, match="float32 subnormals"):
                sum_f32[device](
                    values.reshape(-1),
                    np.zeros(values.size, np.float32),
                    launch=Blocks(GROUPS * SIMDGROUP // LANES, threads=LANES),
                )


def test_warp_sum_of_bool_is_refused_by_name_on_every_gpu_target() -> None:
    targets = [*NVIDIA_TARGETS, *(device.target for device in krn.devices() if isinstance(device.target, Apple))]
    for target in targets:
        with pytest.raises(CaptureError, match="takes integers and floats, not bool"):
            capture(sum_bool, target=target)


def test_warp_sum_of_32_bit_integers_prints_redux_sync_over_the_active_lanes_from_sm_80() -> None:
    for target in NVIDIA_TARGETS:
        for fn in (sum_i32, sum_u32):
            kernel = capture(fn, target=target)
            text = emit(kernel, target)
            match = REDUX.search(text)
            assert match, (target.arch, fn.name)
            assert re.search(rf"{re.escape(match.group(2))} = trunc i64 %[\w.]+ to i32", text), (target.arch, fn.name)
            assert REDUX_DECLARE in text, (target.arch, fn.name)
            assert REDUX_MASK_U32.search(repr(kernel.body)), (target.arch, fn.name)
            assert "call i32 @llvm.nvvm.activemask(" in text, (target.arch, fn.name)
            assert "llvm.nvvm.shfl" not in text, (target.arch, fn.name)


def test_warp_sum_under_a_thread_branch_is_refused_and_under_a_warp_branch_is_accepted_on_nvidia() -> None:
    for target in NVIDIA_TARGETS:
        with pytest.raises(CaptureError, match=r"`warp.sum` joins a barrier or a collective"):
            capture(sum_u32_under_thread_branch, target=target)
        assert REDUX.search(emit(capture(sum_under_warp_branch, target=target), target)), target.arch


def test_warp_sum_of_8_and_16_bit_integers_keeps_the_shuffle_butterfly_on_nvidia() -> None:
    for target in NVIDIA_TARGETS:
        for fn in (sum_i8, sum_u8, sum_i16, sum_u16):
            text = emit(capture(fn, target=target), target)
            assert "call i32 @llvm.nvvm.shfl.sync.bfly.i32(" in text, (target.arch, fn.name)
            assert "redux" not in text, (target.arch, fn.name)


def test_warp_sum_of_f32_keeps_the_shuffle_butterfly_on_nvidia() -> None:
    for target in NVIDIA_TARGETS:
        text = emit(capture(sum_f32, target=target), target)
        assert "llvm.nvvm.shfl.sync.bfly" in text, target.arch
        assert "air." not in text and "redux" not in text, target.arch
