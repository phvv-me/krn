"""The DLPack import the tests drive, with the write and copy grants each test states. A host producer imports on the
default device and a device producer on the device that owns it, as `krn.tensor` routes it. The public `krn.tensor` is
the route programs use; these tests exercise the backend's import contract directly."""

import krn
from krn import SupportsDLPack, Tensor
from krn._devices.owner import DLDevice, dlpack_owner
from krn.runtime import api
from krn.types import Scalar


def import_dlpack[E: Scalar](
    source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
) -> Tensor[E]:
    """A tensor over the memory of `source`, with no copy where the device can share it."""
    device_type, device_id = source.__dlpack_device__()
    if device_type == DLDevice.CPU:
        return krn.device()._import_dlpack(source, dtype, write=write, copy=copy)
    owner = dlpack_owner(api.device_session(), device_type, device_id)
    return owner._import_dlpack(source, dtype, write=write, copy=copy)
