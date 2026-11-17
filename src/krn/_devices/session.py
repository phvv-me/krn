"""The GPUs of one discovery generation: each at its alias, the ones a backend launches on, and the lookups by index or
token. A session is handed the devices it holds, so this module imports no runtime."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from krn._internals.dataclass import value
from krn.hw.enums import DeviceKind, Vendor

from ..errors import DeviceLookupError

if TYPE_CHECKING:
    from ..hw.devices.base import Adapter
    from ..hw.system import System
    from ..runtime.api import Device


@value
class DeviceSession:
    """The devices of one discovery generation: each visible GPU in alias order, then the host CPU. The GPUs keep the
    aliases they have always had, counting from 1 in probe order; the host CPU is alias 0 and is listed after them."""

    generation: int
    devices: tuple[Device, ...]  # every visible GPU and the host CPU, whether or not a backend launches on it
    usable: tuple[Device, ...]  # the devices a backend launches on here: what `krn.devices()` lists
    default: Device | None  # the usable device a run starts on; None when no device launches here

    @classmethod
    def discover(
        cls,
        system: System,
        *,
        generation: int,
        build: Callable[[Adapter, int, int], Device],
        host: Callable[[Adapter, int, int], Device],
    ) -> DeviceSession:
        """`build(adapter, alias, generation)` makes each GPU: the one of a runtime that launches on it, else an
        unlaunched device that says why. `host` makes the host CPU's device the same way, from the CPU adapter."""
        gpus = tuple(build(adapter, alias, generation) for alias, adapter in enumerate(_ordered_gpus(system), 1))
        devices = (*gpus, host(system.cpu_adapter, 0, generation))
        usable = tuple(device for device in devices if device.launches)
        return cls(generation=generation, devices=devices, usable=usable, default=_default(usable))

    def device(self, selector: int | str) -> Device:
        """The usable device at an index of `krn.devices()`, or the device of a token among every visible GPU; the
        selector must name exactly one."""
        if isinstance(selector, int):
            if 0 <= selector < len(self.usable):
                return self.usable[selector]
            raise self._missing(f"index {selector}")
        matches = [device for device in self.devices if device.token == selector]
        if len(matches) != 1:
            raise self._missing(f"token {selector!r}")
        return matches[0]

    def _missing(self, what: str) -> DeviceLookupError:
        listing = "; ".join(f"{index}={device.token}" for index, device in enumerate(self.usable))
        return DeviceLookupError(
            f"{what} names no device in generation {self.generation}",
            f"Use an index of krn.devices() ({listing or 'none: no usable device here'}) or a device token",
        )


def _ordered_gpus(system: System) -> tuple[Adapter, ...]:
    """Visible GPU adapters in alias order: integrated last, then vendor groups in probe order, then the runtime
    ordinal (the CUDA_VISIBLE_DEVICES order), then the PCI bus id, then the probe's own index."""
    groups: dict[Vendor, int] = {}
    for adapter in system.adapters:
        groups.setdefault(adapter.vendor, len(groups))
    gpus = [adapter for adapter in system.visible_adapters if adapter.kind == DeviceKind.GPU]
    return tuple(
        sorted(
            gpus,
            key=lambda d: (
                d.integrated is True,
                groups[d.vendor],
                d.ordinal is None,
                d.ordinal or 0,
                d.pci_bus_id is None,
                d.pci_bus_id or "",
                d.index,
            ),
        )
    )


def _default(usable: tuple[Device, ...]) -> Device | None:
    """The usable GPU of the lowest runtime ordinal, or None when no GPU launches here."""
    return min(usable, key=lambda device: (device.ordinal is None, device.ordinal or 0), default=None)
