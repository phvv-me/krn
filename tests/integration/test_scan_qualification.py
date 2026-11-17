"""Scan qualification on every device `krn.devices()` lists, against a serial oracle.

Every size comes from the device's warp size `W`, so a device with a narrower warp checks the same contract. A block
scan of ragged lengths 1 to W+1 leaves the last warp partial at every length that is not a multiple of W, and scans a
noncommuting affine step `h = a * h + b` from a nonzero initial state. The same sequence split over two launches
carries its state from the first into the second. A reset-flag segmented sum restarts at each flag, and tile scans of
width W and W/2 restart at each segment. A tile wider than the warp is refused by name at capture. Integer scans are
exact, so they match the oracle bit for bit.

The admission of each kernel is reported per reproducibility mode. Repeatable and portable admit the integer scans. A
float block scan under portable is admitted where the canonical sum is and refused by name elsewhere, the same
`capture.canonical_refusal` that admits a tile scan, and admitted under native and repeatable."""

import numpy as np
import pytest

import krn
from krn import Blocks, Reproducibility, Vector, cg, configure, grid, kernel, warp
from krn import types as T
from krn.compiler.capture import canonical_refusal
from krn.compiler.dtypes import F32
from krn.debug import capture
from krn.errors import CaptureError, TargetError

H0 = 7


@kernel
def compose(a1, b1, a2, b2):
    return a2 * a1, a2 * b1 + b2


@kernel
def restart_sum(v1, f1, v2, f2):
    return (v2 if f2 != 0 else v1 + v2), f1 | f2


@kernel
def affine_states(a: Vector[T.i32], b: Vector[T.i32], h0: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    total_a, total_b = group.inclusive_scan_pair(a[i], b[i], compose)
    out[i] = total_a * h0[0] + total_b


@kernel
def restart_block(values: Vector[T.i32], starts: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    total, _ = group.inclusive_scan_pair(values[i], starts[i], restart_sum)
    out[i] = total


@kernel
def affine_tile_warp(a: Vector[T.i32], b: Vector[T.i32], h0: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    total_a, total_b = tile.inclusive_scan_pair(a[i], b[i], compose)
    out[i] = total_a * h0[0] + total_b


@kernel
def affine_tile_half_warp(a: Vector[T.i32], b: Vector[T.i32], h0: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size() // 2)
    i = grid.thread_rank()
    total_a, total_b = tile.inclusive_scan_pair(a[i], b[i], compose)
    out[i] = total_a * h0[0] + total_b


@kernel
def affine_tile_wider_than_warp(a: Vector[T.i32], b: Vector[T.i32], h0: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 2 * warp.size())
    i = grid.thread_rank()
    total_a, total_b = tile.inclusive_scan_pair(a[i], b[i], compose)
    out[i] = total_a * h0[0] + total_b


@kernel
def plus_block(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.plus)


ADMISSION = {
    "affine_states": affine_states,
    "restart_block": restart_block,
    "affine_tile_warp": affine_tile_warp,
    "plus_block": plus_block,
}
INTEGER_KERNELS = frozenset({"affine_states", "restart_block", "affine_tile_warp"})


def _i32(value: int) -> int:
    return ((value + 2**31) % 2**32) - 2**31


def _serial_affine(a: np.ndarray, b: np.ndarray, h0: int) -> np.ndarray:
    """The state after each step of h = a * h + b from h0, every step wrapped at 32 bits."""
    h, states = h0, []
    for ai, bi in zip(a.tolist(), b.tolist(), strict=True):
        h = _i32(ai * h + bi)
        states.append(h)
    return np.array(states, np.int32)


def _serial_restart(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """The sum from each segment's start to each position, a start being any position whose flag is set."""
    running, sums = 0, []
    for value, start in zip(values.tolist(), starts.tolist(), strict=True):
        running = _i32(value if start else running + value)
        sums.append(running)
    return np.array(sums, np.int32)


def _affine_inputs(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(-3, 4, n, dtype=np.int32), rng.integers(-9, 10, n, dtype=np.int32)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_block_affine_scan_matches_serial_recurrence_at_every_length(request: pytest.FixtureRequest) -> None:
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        for n in range(1, device.target.warp_size + 2):
            a, b = _affine_inputs(n, seed=n)
            out = np.zeros(n, np.int32)
            affine_states[device](a, b, np.array([H0], np.int32), out, launch=Blocks(1, threads=n))
            np.testing.assert_array_equal(out, _serial_affine(a, b, H0), err_msg=f"length {n} on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_block_affine_scan_carries_state_across_launches(request: pytest.FixtureRequest) -> None:
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        n = device.target.warp_size + 1
        split = n // 2
        a, b = _affine_inputs(n, seed=n)
        first, second = np.zeros(split, np.int32), np.zeros(n - split, np.int32)
        affine_states[device](a[:split], b[:split], np.array([H0], np.int32), first, launch=Blocks(1, threads=split))
        affine_states[device](
            a[split:], b[split:], np.array([first[-1]], np.int32), second, launch=Blocks(1, threads=n - split)
        )
        want = _serial_affine(a, b, H0)
        np.testing.assert_array_equal(np.concatenate([first, second]), want, err_msg=f"carried on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_block_reset_flag_scan_restarts_at_every_flag(request: pytest.FixtureRequest) -> None:
    rng = np.random.default_rng(29)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        for n in range(1, device.target.warp_size + 2):
            values = rng.integers(-5, 6, n, dtype=np.int32)
            starts = (rng.random(n) < 0.3).astype(np.int32)
            out = np.zeros(n, np.int32)
            restart_block[device](values, starts, out, launch=Blocks(1, threads=n))
            np.testing.assert_array_equal(out, _serial_restart(values, starts), err_msg=f"length {n} on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_tile_affine_scan_restarts_each_segment(request: pytest.FixtureRequest) -> None:
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        threads = 2 * device.target.warp_size
        a, b = _affine_inputs(threads, seed=threads)
        widths = [(affine_tile_warp, device.target.warp_size)]
        if device.target.warp_size > 1:  # a warp of one lane has no half
            widths.append((affine_tile_half_warp, device.target.warp_size // 2))
        for kernel_, width in widths:
            out = np.zeros(threads, np.int32)
            kernel_[device](a, b, np.array([H0], np.int32), out, launch=Blocks(1, threads=threads))
            want = np.concatenate(
                [_serial_affine(a[s : s + width], b[s : s + width], H0) for s in range(0, threads, width)]
            )
            np.testing.assert_array_equal(out, want, err_msg=f"tile {width} on {device}")


def test_a_tile_wider_than_the_warp_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="power of two up to the target warp size"):
            capture(affine_tile_wider_than_warp, target=device.target)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_float_block_scan_of_integers_is_exact_under_native_and_repeatable(request: pytest.FixtureRequest) -> None:
    rng = np.random.default_rng(31)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        for mode in (Reproducibility.NATIVE, Reproducibility.REPEATABLE):
            for n in range(1, device.target.warp_size + 2):
                x = rng.integers(-4, 5, n).astype(np.float32)
                out = np.zeros(n, np.float32)
                with configure(reproducibility=mode):
                    plus_block[device](x, out, launch=Blocks(1, threads=n))
                want = np.cumsum(x.astype(np.float64)).astype(np.float32)
                np.testing.assert_array_equal(out, want, err_msg=f"{mode} length {n} on {device}")


def test_scan_admission_is_reported_per_reproducibility_mode_on_every_device(request: pytest.FixtureRequest) -> None:
    """Admits each kernel under each mode and records the outcome per device, mode and kernel. Repeatable must admit
    every kernel, and portable must admit the integer scans, whose bits do not depend on the order. The float scan's
    portable outcome is recorded as the admission it gets, with no bit promise attached."""
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        for mode in Reproducibility:
            for name, entry in ADMISSION.items():
                try:
                    with configure(reproducibility=mode):
                        capture(entry, target=device.target)
                    outcome = "admitted"
                except (CaptureError, TargetError) as refusal:
                    outcome = f"refused: {str(refusal).splitlines()[0]}"
                request.node.user_properties.append(("krn.admission", f"{device.target.arch} {mode} {name} {outcome}"))
                if mode is Reproducibility.REPEATABLE:
                    assert outcome == "admitted", (device, name, outcome)
                if mode is Reproducibility.PORTABLE and name in INTEGER_KERNELS:
                    assert outcome == "admitted", (device, name, outcome)
                if mode is Reproducibility.PORTABLE and name == "plus_block":
                    admitted = canonical_refusal(device.target, F32, "cg.plus") is None
                    assert (outcome == "admitted") is admitted, (device, name, outcome)
