"""Import buffers and modern DLPack producers: `krn.tensor` reads the buffer protocol and the NumPy array protocol, and
asks a DLPack producer for the newest version it reads, with the device and the copy it wants.

The buffer protocol (`bytes`, `array.array`, a `memoryview`) and `__array_interface__` or `__array__` are copied to the
device. A NumPy array and a torch tensor reach a device that reads host memory in place through DLPack: `krn.asarray`
views them with no copy, `krn.tensor` copies them, and a read-only array is viewed read-only. A producer from before
`max_version` gets the call it understands. An element type that DLPack cannot describe, such as bfloat16 in NumPy, is
copied by `krn.asarray` and refused by name under `copy=False`; a torch float8 tensor is copied in its float8 type, and
the float8 types krn stores no element for, `float8_e4m3` and `float8_e4m3b11fnuz` in ml_dtypes, are refused by name.
Each read is checked against NumPy on every device.

Milestone: 8
Topics: host tensors, buffer protocol, DLPack versions, read-only imports, element types, refusals
Needs: 813_launch_read_objects_through_the_interop_registry
"""

import array
import logging
from collections.abc import Callable
from types import CapsuleType

import numpy as np

import krn
from krn import types as T
from krn.errors import TargetError
from krn.runtime.host import Device

try:
    import torch
except ImportError:
    torch = None

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

log = logging.getLogger("823_launch_import_buffers_and_modern_dlpack")


class OldProducer:
    """A DLPack producer from before `max_version`: asked for it, its `__dlpack__` refuses the keyword with a TypeError,
    which the consumer answers by calling it the way DLPack 0.x did, with no keyword arguments."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        if max_version is not None:
            raise TypeError("__dlpack__() got an unexpected keyword argument 'max_version'")
        return self.array.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.array.__dlpack_device__()


class ArrayInterfaceOnly:
    """An object that exposes NumPy's `__array_interface__` and nothing else, and keeps the array it describes."""

    def __init__(self, array: np.ndarray) -> None:
        self.__array_interface__ = array.__array_interface__
        self._array = array


class ArrayMethod:
    """An object whose `__array__` takes the `dtype` and `copy` NumPy passes it."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self.array, dtype=dtype)


def refused(call: Callable[[], object], error: type[Exception]) -> str:
    """The message of the `error` that `call` raises; a call that returns instead fails the example."""
    try:
        call()
    except error as caught:
        return str(caught)
    raise AssertionError(f"{call} did not raise {error.__name__}")


def check(level: str, name: str, tensor: krn.Tensor, want: np.ndarray, route: str) -> None:
    got = tensor.numpy()
    np.testing.assert_array_equal(got, want)
    assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
    assert tensor.allocation.route == route, (name, tensor.allocation.route, route)
    log.info("%s %s: %s via %s", level, name, got.dtype, tensor.allocation.route)


def _viewed_route(device: Device) -> str:
    """The route of a small host array given to `asarray`.

    It is a view where the device reads host memory in place, which Metal does in whole pages only, else a copy."""
    in_place = device.shares_host and device.target.vendor != "apple"
    return "view" if in_place else "dlpack"


def main(device: Device) -> None:
    level = f"[device {device.target.arch}]"
    shared = _viewed_route(device)
    a = np.arange(6, dtype=np.float32).reshape(2, 3)

    raw = b"\x01\x02\x03\x04"
    check(level, "bytes", krn.tensor(raw, device=device), np.frombuffer(raw, np.uint8), "buffer")
    check(
        level,
        "array.array",
        krn.tensor(array.array("f", [1.0, 2.0, 3.0]), device=device),
        np.array([1.0, 2.0, 3.0], np.float32),
        "buffer",
    )
    check(level, "__array_interface__", krn.tensor(ArrayInterfaceOnly(a), device=device), a, "array")
    half = krn.tensor(ArrayMethod(a), dtype=T.f16, device=device)
    check(level, "__array__ with dtype=", half, a.astype(np.float16), "array")
    check(level, "DLPack producer before max_version", krn.asarray(OldProducer(a), device=device), a, shared)

    readonly = a.copy()
    readonly.flags.writeable = False
    viewed = krn.asarray(readonly, device=device)
    if viewed.allocation.route == "view" and viewed.__dlpack_device__() == readonly.__dlpack_device__():
        assert not np.from_dlpack(viewed).flags.writeable, "a read-only DLPack import cannot be stored to"
    np.testing.assert_array_equal(viewed.numpy(), a)
    log.info("%s read-only NumPy array: route %s", level, viewed.allocation.route)

    if ml_dtypes is not None:
        bf16 = np.array([0.5, 1.0, -2.0], dtype=ml_dtypes.bfloat16)
        check(level, "bfloat16 NumPy array", krn.tensor(bf16, device=device), bf16, "dlpack")
        cannot = refused(lambda: krn.tensor(bf16, device=device, copy=False), TargetError)
        assert "copy=None or copy=True" in cannot, cannot
        log.info("%s bfloat16 with copy=False: %s", level, cannot)
        unknown = np.zeros(2, ml_dtypes.float8_e4m3b11fnuz)
        unstored = refused(lambda: krn.tensor(unknown, device=device), TargetError)
        assert "float8_e4m3b11fnuz" in unstored, unstored
        log.info("%s float8_e4m3b11fnuz, which krn stores no element for: %s", level, unstored)

    if torch is not None:
        f8 = torch.tensor([0.5, 1.0, -2.0]).to(torch.float8_e4m3fn)
        float8 = krn.tensor(f8, device=device)
        assert float8.dtype == T.f8e4m3fn, float8.dtype
        np.testing.assert_array_equal(float8.numpy().astype(np.float32), f8.float().numpy())
        assert float8.allocation.route == "dlpack", float8.allocation.route
        log.info("%s torch float8_e4m3fn: %s", level, float8.numpy().dtype)
        fnuz = krn.tensor(torch.tensor([0.5, -2.0]).to(torch.float8_e4m3fnuz), device=device)
        assert fnuz.dtype == T.f8e4m3fnuz, fnuz.dtype
        np.testing.assert_array_equal(fnuz.numpy().astype(np.float32), np.array([0.5, -2.0], np.float32))
        log.info("%s torch float8_e4m3fnuz is stored too: %s", level, fnuz.numpy().dtype)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device in krn.devices():
        main(device)
