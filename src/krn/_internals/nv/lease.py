"""Own a CUDA tensor consumed through DLPack."""

import numpy as np

from ..dlpack_abi import DLDataType, DLManagedTensor
from .constants import KDL_CUDA, KINDS

_CODES = {code: kind for kind, code in KINDS.items()}


class Lease:
    """Keep imported storage alive until the last view releases its lease."""

    def __init__(self, managed: int) -> None:
        self._managed = managed
        self._record = DLManagedTensor.from_address(managed)

    def __del__(self) -> None:
        if deleter := self._record.deleter:
            deleter(self._managed)

    @property
    def address(self) -> int:
        """The address of the first element: the data pointer moved by the tensor's byte offset."""
        tensor = self._record.dl_tensor
        return tensor.data + tensor.byte_offset

    @property
    def byte_strides(self) -> tuple[int, ...] | None:
        """The strides in bytes, or None for dense row-major memory, which DLPack says with a null strides pointer."""
        tensor = self._record.dl_tensor
        if not tensor.strides:
            return None
        itemsize = self.dtype.itemsize
        return tuple(tensor.strides[axis] * itemsize for axis in range(tensor.ndim))

    @property
    def device(self) -> int:
        """The ordinal of the CUDA device the memory lives on; any other device type is refused."""
        device = self._record.dl_tensor.device
        if device.device_type != KDL_CUDA:
            raise TypeError(f"DLPack device type {device.device_type} is not CUDA device memory")
        return device.device_id

    @property
    def dtype(self) -> np.dtype:
        return _numpy_type(self._record.dl_tensor.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        tensor = self._record.dl_tensor
        return tuple(tensor.shape[axis] for axis in range(tensor.ndim))


def _numpy_type(dtype: DLDataType) -> np.dtype:
    if dtype.code not in _CODES or dtype.lanes != 1:
        raise TypeError(f"DLPack type code {dtype.code} with {dtype.lanes} lanes has no numpy dtype")
    return np.dtype(f"{_CODES[dtype.code]}{dtype.bits // 8}")
