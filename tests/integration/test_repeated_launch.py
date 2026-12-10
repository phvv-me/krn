import inspect
from functools import partial

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, items, kernel, math, struct

from ..helpers.example_kernels import saxpy

LAUNCHES = 50


@pytest.mark.hardware
def test_repeated_launch_reuses_the_plan_its_first_call_compiled() -> None:
    for device in krn.devices():
        with device:
            n = 64
            x = np.arange(n, dtype=np.float32)
            dx = krn.tensor(x, device=device)
            dy = krn.tensor(np.ones(n, dtype=np.float32), device=device)
            launcher = device.launcher(saxpy, Items(n))
            first_ir, first_lowered = launcher.plan(launcher.arguments(T.f32(2.0), dx, dy))
            for _ in range(LAUNCHES):
                saxpy(T.f32(2.0), dx, dy, launch=Items(n))
                ir, lowered = launcher.plan(launcher.arguments(T.f32(2.0), dx, dy))
                assert device.launcher(saxpy, Items(n)) is launcher, f"{device.token} built a second launcher for saxpy"
                assert ir is first_ir and lowered is first_lowered, (
                    f"{device.token} captured or compiled saxpy again on a repeated launch"
                )
            device.sync()
            np.testing.assert_allclose(dy.numpy(), 1.0 + LAUNCHES * 2.0 * x, rtol=1e-5, atol=1e-5)


@struct
class Pair:
    """Two vectors a kernel adds."""

    left: Vector[T.f32]
    right: Vector[T.f32]
    count: T.u32


@kernel
def add_pair(pair: Pair, out: Vector[T.f32]) -> None:
    for i in items(pair.count):
        out[i] = pair.left[i] + pair.right[i]


@pytest.mark.hardware
def test_a_struct_of_device_tensors_launches_again_and_another_struct_reads_its_own_tensors() -> None:
    n = 64
    for device in krn.devices():
        pairs = [
            Pair(
                krn.tensor(np.full(n, base, np.float32), device=device),
                krn.tensor(np.arange(n, dtype=np.float32), device=device),
                T.u32(n),
            )
            for base in (1.0, 100.0)
        ]
        outs = [krn.empty(n, dtype=T.f32, device=device) for _ in pairs]
        for _ in range(LAUNCHES):
            for pair, out in zip(pairs, outs, strict=True):
                add_pair(pair, out)
        for _ in range(LAUNCHES):
            add_pair(pairs[0], outs[1])
        device.sync()
        want = np.arange(n, dtype=np.float32)
        np.testing.assert_array_equal(outs[0].numpy(), 1.0 + want, err_msg=f"the first struct on {device}")
        np.testing.assert_array_equal(outs[1].numpy(), 1.0 + want, err_msg=f"the first struct, second out on {device}")
        add_pair(pairs[1], outs[0])
        np.testing.assert_array_equal(outs[0].numpy(), 100.0 + want, err_msg=f"the second struct on {device}")


@kernel
def plus_table(v: T.f32, i, table) -> T.f32:
    return v + table[i]


@kernel
def map_into(x: Vector[T.f32], out: Vector[T.f32], fn) -> None:
    for i in items(x):
        out[i] = fn(x[i], i)


@pytest.mark.hardware
def test_a_partial_that_binds_a_device_tensor_launches_again_and_another_tensor_is_read_as_its_own() -> None:
    n = 64
    want = np.arange(n, dtype=np.float32)
    for device in krn.devices():
        x = krn.tensor(want, device=device)
        tables = [krn.tensor(np.full(n, base, np.float32), device=device) for base in (1.0, 100.0)]
        outs = [krn.empty(n, dtype=T.f32, device=device) for _ in tables]
        bound = [partial(plus_table, table=table) for table in tables]
        for _ in range(LAUNCHES):
            for fn, out in zip(bound, outs, strict=True):
                map_into(x, out, fn=fn)
        device.sync()
        for base, out in zip((1.0, 100.0), outs, strict=True):
            np.testing.assert_array_equal(out.numpy(), base + want, err_msg=f"the table of {base} on {device}")
        for _ in range(LAUNCHES):
            map_into(x, outs[0], fn=partial(plus_table, table=tables[1]))
        np.testing.assert_array_equal(outs[0].numpy(), 100.0 + want, err_msg=f"a new partial, same table on {device}")
        map_into(x, tables[1], fn=bound[0])
        map_into(x, outs[0], fn=bound[1])
        np.testing.assert_array_equal(outs[0].numpy(), 1.0 + 2 * want, err_msg=f"the table's new contents on {device}")


@kernel
def scaled_by(x, out, factor) -> None:
    for i in items(x):
        out[i] = x[i] * factor


def test_a_kept_launch_does_not_serve_a_zero_of_the_other_sign_on_every_device() -> None:
    """Three calls with 0.0 make a kept launch; the call with -0.0 that follows must take its own value."""
    for device in krn.devices():
        with device:
            x, out = krn.tensor(np.ones(4, np.float32)), krn.empty(4)
            for factor in (0.0, 0.0, 0.0, -0.0):
                scaled_by(x, out, factor)
            assert np.signbit(out.numpy()).all(), (device, out.numpy())


@kernel
def floor_ints(x: Vector[T.f32], out: Vector[T.i32]) -> None:
    for i in items(x):
        out[i] = math.floor(x[i]).to(T.i32)


def test_a_repeated_launch_of_a_failing_kernel_raises_each_failure_at_the_next_marker_on_every_device() -> None:
    """Quiet launches of a kernel that can fail raise nothing; each failing launch raises at the next marker, naming its
    own line; launches after the failure are quiet again."""
    for device in krn.devices():
        with device:
            good = krn.tensor(np.arange(8, dtype=np.float32), device=device)
            bad = krn.tensor(np.array([0, 1, np.nan, 3, 4, 5, 6, 7], np.float32), device=device)
            out = krn.empty(8, dtype=T.i32, device=device)
            for _ in range(LAUNCHES):
                floor_ints(good, out)
            device.sync()
            lines = []
            for _ in range(2):
                frame = inspect.currentframe()
                assert frame is not None
                lines.append(frame.f_lineno + 1)
                floor_ints(bad, out)
            with pytest.raises(ExceptionGroup, match="2 launches failed") as failed:
                device.sync()
            notes = [" ".join(member.__notes__) for member in failed.value.exceptions]
            assert all(f"{__file__}:{line} " in note for line, note in zip(lines, notes, strict=True)), (device, notes)
            for _ in range(LAUNCHES):
                floor_ints(good, out)
            device.sync()
            np.testing.assert_array_equal(
                out.numpy(), np.arange(8), err_msg=f"the launches after a failure on {device}"
            )
