from functools import partial

import numpy as np
import pytest

import krn
from krn import Items, T, Vector, items, kernel, struct

from ..helpers.example_kernels import saxpy

LAUNCHES = 50


@pytest.mark.hardware
def test_repeated_launch_reuses_the_plan_its_first_call_compiled() -> None:
    for device in krn.devices():
        n = 64
        x = np.arange(n, dtype=np.float32)
        dx = krn.tensor(x, device=device)
        dy = krn.tensor(np.ones(n, dtype=np.float32), device=device)
        launcher = device.launcher(saxpy, Items(n))
        first_ir, first_lowered = launcher.plan(launcher.arguments(T.f32(2.0), dx, dy))
        for _ in range(LAUNCHES):
            saxpy[device](T.f32(2.0), dx, dy, launch=Items(n))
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
                add_pair[device](pair, out)
        for _ in range(LAUNCHES):
            add_pair[device](pairs[0], outs[1])
        device.sync()
        want = np.arange(n, dtype=np.float32)
        np.testing.assert_array_equal(outs[0].numpy(), 1.0 + want, err_msg=f"the first struct on {device}")
        np.testing.assert_array_equal(outs[1].numpy(), 1.0 + want, err_msg=f"the first struct, second out on {device}")
        add_pair[device](pairs[1], outs[0])
        np.testing.assert_array_equal(outs[0].numpy(), 100.0 + want, err_msg=f"the second struct on {device}")


@kernel
def plus_table(v: T.f32, i, table) -> T.f32:
    return v + table[i]


@kernel
def map_into(x: Vector[T.f32], out: Vector[T.f32], fn) -> None:
    for i in items(x.shape[0]):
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
                map_into[device](x, out, fn=fn)
        device.sync()
        for base, out in zip((1.0, 100.0), outs, strict=True):
            np.testing.assert_array_equal(out.numpy(), base + want, err_msg=f"the table of {base} on {device}")
        for _ in range(LAUNCHES):
            map_into[device](x, outs[0], fn=partial(plus_table, table=tables[1]))
        np.testing.assert_array_equal(outs[0].numpy(), 100.0 + want, err_msg=f"a new partial, same table on {device}")
        map_into[device](x, tables[1], fn=bound[0])
        map_into[device](x, outs[0], fn=bound[1])
        np.testing.assert_array_equal(outs[0].numpy(), 1.0 + 2 * want, err_msg=f"the table's new contents on {device}")
