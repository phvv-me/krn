from collections import Counter
from collections.abc import Callable

import numpy as np

import krn
from krn.errors import TargetError
from krn.runtime.host import Device

from ..kernels.elementary_callers import sqrt_each

CPU_FEATURES = ("error record transport", "block barrier", "block-shared array")
OUTCOMES: Counter[tuple[str, str]] = Counter()


def checked(device: Device) -> None:
    """Count one launch that ran and was checked on `device`."""
    OUTCOMES[(device.target.arch, "checked")] += 1


def not_run(device: Device, feature: str) -> None:
    """Count one launch on `device` that a named refusal kept from running."""
    OUTCOMES[(device.target.arch, f"not run: {feature}")] += 1


def ran(device: Device, launch: Callable[[], object]) -> bool:
    """Whether `launch` ran on `device`. A refusal by the CPU backend names a feature in CPU_FEATURES and returns False;
    any other refusal propagates."""
    try:
        launch()
    except TargetError as error:
        message = str(error)
        feature = next((name for name in CPU_FEATURES if name in message), None)
        assert "cpu backend" in message and feature is not None, message
        not_run(device, feature)
        return False
    checked(device)
    return True


def admitting(launch: Callable[[], object]) -> list[Device]:
    """The devices of this machine on which `launch` runs.

    One that refuses it must name itself, and is counted."""
    return [device for device in krn.devices() if _admits(device, launch)]


def computing(kind: type[np.generic]) -> list[Device]:
    """The devices of this machine that compute in the element type `kind`, as a square root in it shows."""
    one = np.ones(1, kind)
    return admitting(lambda: sqrt_each(one, np.zeros_like(one)))


def _admits(device: Device, launch: Callable[[], object]) -> bool:
    try:
        with device:
            launch()
    except TargetError as refused:
        assert refused.target == device.target.arch, str(refused)
        not_run(device, refused.feature)
        return False
    return True
