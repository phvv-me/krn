"""Repeatable numerics refuse the constructs whose bits depend on completion order, on every device `krn.devices()`
lists: a float32 atomic add under `reproducibility="repeatable"` is refused by name, while the integer add of the same
shape is exact under repeatable and the float32 add still runs under the native default."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, atomic, configure, grid, kernel
from krn import types as T
from krn.errors import TargetError


@kernel
def add_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.add(out, 0, x[i])


@kernel
def add_u32(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.add(out, 0, x[i])


def test_a_float32_atomic_add_is_refused_by_name_under_repeatable_on_every_device() -> None:
    for device in krn.devices():
        x = krn.tensor(np.ones(8, np.float32), device=device)
        out = krn.tensor(np.zeros(1, np.float32), device=device)
        refusal = (
            rf"atomic\.add on f32 is not available on {device.target.arch}:.*Instead: accumulate in an integer type"
        )
        with configure(reproducibility="repeatable"), pytest.raises(TargetError, match=refusal):
            add_f32[device](x, out, launch=Items(8))


def test_an_integer_atomic_add_is_exact_under_repeatable_and_a_float_one_runs_under_native() -> None:
    for device in krn.devices():
        out = krn.tensor(np.zeros(1, np.uint32), device=device)
        with configure(reproducibility="repeatable"):
            add_u32[device](krn.tensor(np.ones(8, np.uint32), device=device), out, launch=Items(8))
            device.sync()
        assert out.numpy().tolist() == [8], str(device.target.arch)
        out_f32 = krn.tensor(np.zeros(1, np.float32), device=device)
        add_f32[device](krn.tensor(np.ones(8, np.float32), device=device), out_f32, launch=Items(8))
        device.sync()
        assert out_f32.numpy().tolist() == [8.0], str(device.target.arch)
