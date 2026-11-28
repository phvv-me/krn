"""The physical owner of a foreign array and the stream it is exchanged on, both read from the device its exporter
names. The owner is never guessed from the pointer."""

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


_FOREIGN_POOLS = {3: "CUDA pinned host", 11: "ROCm pinned host", 13: "CUDA managed"}


def _kind(device_type: int) -> DLDevice:
    try:
        return DLDevice(device_type)
    except ValueError:
        if device_type in _FOREIGN_POOLS:
            raise OwnershipError(
                f"the array is {_FOREIGN_POOLS[device_type]} memory (DLPack type {device_type}), which lives in a "
                "pool krn cannot free into",
                "Copy it into device memory the exporter owns, for example tensor.to('cuda') in torch, then export "
                "that, or copy it with krn.tensor(x)",
            ) from None
        raise OwnershipError(
            f"DLPack device type {device_type} is not one krn places (CPU 1, CUDA 2, ROCm 10)",
            "Copy the array with krn.tensor(np.asarray(x), device=device) and launch on that device explicitly",
        ) from None


def dlpack_owner(session: DeviceSession, device_type: int, device_id: int) -> Device:
    """The owner of an array from its exporter's `__dlpack_device__()` pair: a GPU is the device of its vendor whose
    runtime ordinal is the id. Host memory has no device, and a type krn does not place, or an ordinal no device has,
    refuses."""
    kind = _kind(device_type)
    if kind is DLDevice.CPU:
        raise OwnershipError(
            "a CPU array is host memory, which no device owns",
            "Copy the array with krn.tensor(np.asarray(x), device=device) and launch on that device explicitly",
        )
    vendor = _VENDORS[kind]
    owners = [device for device in session.devices if device.adapter.vendor is vendor and device.ordinal == device_id]
    if len(owners) != 1:
        raise OwnershipError(
            f"no visible {vendor.name.lower()} device has runtime ordinal {device_id}",
            "Export the array from a device this process can see, or copy it with krn.tensor(x, device=device)",
        )
    return owners[0]


def negotiate_stream(device_type: int, stream: int | None) -> int | None:
    """The `stream` to pass the exporter's `__dlpack__()`. A CPU array has no stream, so the answer is None. A CUDA or
    ROCm array takes the consumer's own stream, so the producer orders its writes before the first read: a handoff with
    no stream would have no ordering event, so it refuses."""
    kind = _kind(device_type)
    if kind is DLDevice.CPU:
        if stream is not None:
            raise OwnershipError(
                f"a CPU array has no stream, got stream={stream}",
                "Import it with stream=None: stream handling applies to CUDA and ROCm arrays",
            )
        return None
    if stream is None:
        raise OwnershipError(
            f"a {kind.name} array needs the consumer's stream, got none",
            "Pass the stream the kernel launches on, so the producer's writes are ordered before the first read",
        )
    return stream
