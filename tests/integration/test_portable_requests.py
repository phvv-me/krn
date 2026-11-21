"""A portable request names its targets, and each device refuses what its own target or a named target cannot repeat: an
f32 add is portable where the named target measures and does not flush its subnormals (the Apple GPU flushes them, so a
request naming it is refused), `exp` has no shared algorithm, and a portable request without a named set is refused by
name. Each case runs on every device `krn.devices()` lists."""

import numpy as np
import pytest

import krn
import krn.math
from krn import Portable, Reproducibility, Vector, configure, items, kernel
from krn import types as T
from krn.errors import SettingError, TargetError


@kernel
def add_one(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1.0


@kernel
def exp_of(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = krn.math.exp(x[i], method="native")


def test_an_f32_add_under_a_portable_request_naming_its_own_target_emits_or_is_refused_by_name() -> None:
    x = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        arch = str(device.target.arch)
        out = krn.empty(4, dtype=T.f32, device=device)
        portable = Portable(targets=(arch,), dtypes=(T.f32,))
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
            if arch == "apple_m4":
                with pytest.raises(TargetError, match="add on float32 subnormals is not available on apple_m4"):
                    add_one[device](krn.tensor(x, device=device), out)
                continue
            add_one[device](krn.tensor(x, device=device), out)
            device.sync()
        np.testing.assert_array_equal(out.numpy(), x + np.float32(1.0), err_msg=arch)


def test_a_portable_request_naming_apple_m4_refuses_the_f32_add_on_every_device() -> None:
    for device in krn.devices():
        out = krn.empty(4, dtype=T.f32, device=device)
        portable = Portable(targets=("apple_m4",), dtypes=(T.f32,))
        with (
            configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
            pytest.raises(TargetError, match="add on float32 subnormals is not available on apple_m4"),
        ):
            add_one[device](krn.tensor(np.arange(4, dtype=np.float32), device=device), out)


def test_exp_has_no_shared_algorithm_so_a_portable_request_refuses_it_on_every_device() -> None:
    for device in krn.devices():
        out = krn.empty(4, dtype=T.f32, device=device)
        portable = Portable(targets=(str(device.target.arch),), dtypes=(T.f32,))
        with (
            configure(reproducibility=Reproducibility.PORTABLE, portable=portable),
            pytest.raises(TargetError, match="exp has no shared algorithm across targets"),
        ):
            exp_of[device](krn.tensor(np.arange(4, dtype=np.float32), device=device), out)


def test_a_portable_request_without_a_named_set_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        out = krn.empty(4, dtype=T.f32, device=device)
        with (
            configure(reproducibility=Reproducibility.PORTABLE),
            pytest.raises(SettingError, match=r"numerics\.portable"),
        ):
            add_one[device](krn.tensor(np.arange(4, dtype=np.float32), device=device), out)
