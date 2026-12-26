from enum import IntEnum, auto
from typing import TYPE_CHECKING

from ..errors import OwnershipError
from ..hw.enums import Vendor
from .session import DeviceSession

if TYPE_CHECKING:
    from ..runtime.api import Device


class DLDevice(IntEnum):
    """The DLPack device types krn places. The values are the ones the DLPack standard fixes."""

    CPU = auto()
    CUDA = auto()
    ROCM = 10


_VENDORS = {DLDevice.CUDA: Vendor.NV, DLDevice.ROCM: Vendor.AMD}


def dlpack_owner(session: DeviceSession, device_type: int, device_id: int) -> Device:
    """The owner of an array from its exporter's `__dlpack_device__()` pair: the GPU of that vendor whose runtime
    ordinal is the id."""
    vendor = next((vendor for kind, vendor in _VENDORS.items() if kind == device_type), None)
    for device in session.devices:
        if device.adapter.vendor is vendor and device.ordinal == device_id:
            return device
    raise OwnershipError(
        f"no device krn launches on owns DLPack memory of type {device_type} on device {device_id}",
        "Copy the array to such a device or to host memory first, as torch does with tensor.to('cuda') or tensor.cpu()",
    )
