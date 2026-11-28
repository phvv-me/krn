"""The CPU backend's named refusals, counted as not run rather than as a pass.

The CPU backend runs each thread alone and has no error transport yet, so it refuses by name a kernel that can fail on a
lane, a block barrier and a block-shared array. Until those exist, a launch on that device raises `TargetError` naming
the backend and the feature; an integration case counts that launch as not run and never as checked. Every launch that
goes through `ran` or `record` is counted per device, and `tests.helpers.refusal_summary` prints the counts at the end
of the session, so a case that did not run never reads as one that passed.
"""

from collections import Counter
from collections.abc import Callable

from krn.errors import TargetError
from krn.runtime.host import Device

CPU_FEATURES = ("error record transport", "block barrier", "block-shared array")
OUTCOMES: Counter[tuple[str, str]] = Counter()  # (target architecture, "checked" or "not run: <feature>")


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
