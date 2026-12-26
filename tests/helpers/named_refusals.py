"""The devices that run a launch, for tests of forms that some target refuses by name."""

from collections.abc import Callable

import numpy as np

import krn
from krn import T, Vector, items, kernel, math
from krn.errors import TargetError
from krn.runtime.host import Device


@kernel
def _roots[E: T.fp](x: Vector[E], out: Vector[E]) -> None:
    for i in items(x):
        out[i] = math.sqrt(x[i])


def _admits(device: Device, launch: Callable[[], object]) -> bool:
    """Whether `device` runs `launch`. One that refuses it must name itself."""
    try:
        with device:
            launch()
    except TargetError as refused:
        assert refused.target == device.target.arch, str(refused)
        return False
    return True


def admitting(launch: Callable[[], object]) -> list[Device]:
    """The devices of this machine on which `launch` runs."""
    return [device for device in krn.devices() if _admits(device, launch)]


def computing(kind: type[np.generic]) -> list[Device]:
    """The devices of this machine that compute in the element type `kind`, as a square root in it shows."""
    one = np.ones(1, kind)
    return admitting(lambda: _roots(one, np.zeros_like(one)))
