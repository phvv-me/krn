"""Which device runs a launch: explicit launch, device scope, the one device the arguments live on, then the default.

Pure over devices, so it never builds or opens one and never copies memory.
"""

from collections.abc import Iterable
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from krn._internals.dataclass import value

from ..errors import DeviceLookupError, PlacementError
from .session import DeviceSession

if TYPE_CHECKING:
    from ..runtime.api import Device


class Source(StrEnum):
    LAUNCH = auto()
    SCOPE = auto()
    RESIDENT = auto()
    DEFAULT = auto()


@value
class Selection:
    device: Device
    source: Source


@value
class Placement:
    """The choice a launch would make, as text, for an explanation. `refusal` is set when no device may run it."""

    owners: tuple[str, ...]
    default: str
    winner: str = ""
    source: str = ""
    stream: str = ""
    backend: str = ""
    refusal: str = ""

    def rows(self) -> tuple[tuple[str, str, str], ...]:
        head = (
            ("owners", ", ".join(self.owners) or "none", "the devices the argument memory lives on"),
            (
                "default",
                self.default or "unresolved",
                "the startup default, which only applies when no input or scope chooses",
            ),
        )
        if self.refusal:
            return (*head, ("refused", self.refusal, ""))
        return (*head, ("winner", self.winner, self.source), ("stream", self.stream, ""), ("backend", self.backend, ""))


def select(*, launch: Device | None, scope: Device | None, residents: Iterable[Device], default: Device) -> Selection:
    """The executing device. A launch may read memory of another device only where that device's `reads` admits it. A
    launch that names no device and holds no device tensor runs on the `default`, the device `krn.device()` returns."""
    owners = tuple(dict.fromkeys(residents))
    if launch is not None:
        choice = Selection(device=launch, source=Source.LAUNCH)
    elif scope is not None:
        choice = Selection(device=scope, source=Source.SCOPE)
    elif len(owners) == 1:
        return Selection(device=owners[0], source=Source.RESIDENT)
    elif owners:
        raise PlacementError(
            f"cannot infer the device: the arguments live on {_describe_all(owners)}, and a launch runs on one device",
            "Launch on one device explicitly, or copy the arguments to one device with "
            "krn.tensor(x.numpy(), device=device)",
        )
    else:
        return Selection(device=default, source=Source.DEFAULT)
    for owner in owners:
        if not choice.device.reads(owner):
            raise PlacementError(
                f"memory of {_describe(owner)} cannot be used by a launch on {_describe(choice.device)}",
                "copy explicitly with krn.tensor(x.numpy(), device=device); krn never copies for you",
            )
    return choice


def startup_default(session: DeviceSession, run_target: str | None, run_device: int | str | None = None) -> Device:
    """The device a run starts on: the `run_device` pin when set, which must be a GPU that serves the run target, else
    the usable GPU of the lowest ordinal that serves it. Any device of the target's architecture serves it, so every
    card of one model stays pinnable."""
    if run_device is None:
        return _target_device(session, run_target)
    pinned = session.device(run_device)
    if run_target is not None and not _serves(pinned, run_target):
        raise DeviceLookupError(
            f"run.device={run_device} is {pinned.token}, which does not serve run.target={run_target}",
            "unset run.device, or pin a device of the architecture that run.target names",
        )
    return pinned


def _target_device(session: DeviceSession, run_target: str | None) -> Device:
    if run_target is None:
        if session.default is None:
            raise _no_device(session)
        return session.default
    for device in session.devices:
        if _serves(device, run_target):
            return device
    architectures = sorted({d.adapter.architecture for d in session.devices if d.adapter.architecture is not None})
    raise DeviceLookupError(
        f"no visible device has architecture {run_target}",
        f"visible architectures are {', '.join(architectures) or 'none'}; set KRN_TARGET to one of them or unset it",
    )


def _no_device(session: DeviceSession) -> DeviceLookupError:
    """The named refusal of a launch with no device to run on: each GPU of this host and why none of them launches."""
    why = "; ".join(str(device.refusal) for device in session.devices)
    return DeviceLookupError(
        f"no device to launch on: {why or 'no device is visible'}",
        "capture, print and emit need no device; launch on a device that krn.devices() lists",
    )


def _serves(device: Device, run_target: str) -> bool:
    """A GPU run target is served by any GPU of its architecture."""
    return device.adapter.target is not None and device.adapter.target.arch == run_target


def _describe(device: Device) -> str:
    return f"{device.token} (generation {device.generation})"


def _describe_all(devices: tuple[Device, ...]) -> str:
    return "; ".join(_describe(device) for device in devices)
