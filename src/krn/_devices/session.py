from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from ..errors import BackendUnavailable, DeviceLookupError

if TYPE_CHECKING:
    from ..hw.devices.base import Adapter
    from ..hw.system import System
    from ..runtime.api import Device


@value
class DeviceSession:
    """The devices of this machine that krn launches on: each visible GPU in alias order, then the host CPU.

    The GPUs count their aliases from 1 in probe order, and the host CPU is alias 0.
    refused: why krn launches on none of the others, by token."""

    devices: tuple[Device, ...]
    refused: Mapping[str, str]
    default: Device | None

    @classmethod
    def discover(cls, system: System, build: Callable[[Adapter, int], Device]) -> DeviceSession:
        """`build(adapter, alias)` makes the device of an adapter, or raises a `BackendUnavailable`."""
        devices, refused = [], {}
        for alias, adapter in (*enumerate(_ordered_gpus(system), 1), (0, system.cpu_adapter)):
            try:
                devices.append(build(adapter, alias))
            except BackendUnavailable as error:
                refused[adapter.token] = str(error)
        return cls(devices=tuple(devices), refused=refused, default=_default(devices))

    def device(self, selector: int | str) -> Device:
        """The device at an index of `krn.devices()`, or the one of a token."""
        if isinstance(selector, int) and 0 <= selector < len(self.devices):
            return self.devices[selector]
        if (reason := self.refused.get(str(selector))) is not None:
            raise BackendUnavailable(reason)
        named = [device for device in self.devices if device.token == selector]
        if len(named) != 1:
            raise self._missing(f"index {selector}" if isinstance(selector, int) else f"token {selector!r}")
        return named[0]

    def _missing(self, what: str) -> DeviceLookupError:
        listing = "; ".join(f"{index}={device.token}" for index, device in enumerate(self.devices))
        return DeviceLookupError(
            f"{what} names no device",
            f"Use an index of krn.devices() ({listing or 'none: no usable device here'}) or a device token",
        )


def _ordered_gpus(system: System) -> tuple[Adapter, ...]:
    """Visible GPU adapters in alias order: integrated last, then vendor groups in probe order, then the runtime
    ordinal (the CUDA_VISIBLE_DEVICES order)."""
    vendors = [adapter.vendor for adapter in system.adapters]
    return tuple(sorted(system.adapters, key=lambda d: (d.integrated is True, vendors.index(d.vendor), d.ordinal or 0)))


def _default(devices: list[Device]) -> Device | None:
    """The GPU of the lowest runtime ordinal, else the CPU, or None when krn launches on nothing here."""
    return min(devices, key=lambda device: (device.ordinal is None, device.ordinal or 0), default=None)
