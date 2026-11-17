"""Stream and argument access: a launch submits only its own device's work and reads only memory its device owns, both
refused before any driver call."""

from typing import TYPE_CHECKING

from ..errors import AccessError, StreamOwnerError

if TYPE_CHECKING:
    from ..runtime.api import Device


def require_argument_access(executing: Device, owner: Device) -> None:
    """Refuse a launch that reads argument memory another device owns. `Device.reads` admits only the executing device's
    own memory until a peer route is measured and verified."""
    if executing.reads(owner):
        return
    raise AccessError(
        f"argument memory of {owner.token} generation {owner.generation} cannot be read by launches on "
        f"{executing.token} generation {executing.generation}: no verified peer-access contract",
        f"copy it with krn.tensor(x.numpy(), device=device) or run the launch on {owner.token}",
    )


def require_stream_owner(stream_device: Device, executing: Device) -> None:
    """Refuse a stream of another opened device. Identity is the opened object, so a stream of an older generation of
    the same physical device is refused too."""
    if stream_device is executing:
        return
    raise StreamOwnerError(
        f"the stream belongs to another device, {stream_device.token} generation {stream_device.generation}, "
        f"but the launch runs on {executing.token} generation {executing.generation}",
        "Create the stream with `device.stream()` of the executing device",
    )
