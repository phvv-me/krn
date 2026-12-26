"""Read objects through the interop registry: `krn.tensor` asks each standard in a fixed order, and the first one that
claims an object reads it into an export that the target places.

The order is DLPack, the CUDA array interface (refused by name), the NumPy array protocol, the buffer protocol, then
nested sequences and Python scalars. Each read is checked against NumPy on every device, and the log names the route the
allocation record took: `krn.tensor` copies a NumPy array or a torch tensor through DLPack, `krn.asarray` views it on a
device that reads host memory in place, an object with only `__array__` takes the array route, a `memoryview` the buffer
route and a Python list the sequence route. An object that no standard claims is refused with the protocols it was tried
against, and a CUDA array is refused by name with the route that imports the same memory.

Milestone: 8
Topics: host tensors, interop registry, DLPack, routes, refusals
Needs: 825_launch_create_tensors_like_torch
"""

import logging
from collections.abc import Callable, Mapping

import numpy as np

import krn
from krn.errors import TargetError
from krn.runtime import interop
from krn.runtime.host import Device

try:
    import torch
except ImportError:
    torch = None

log = logging.getLogger("813_launch_read_objects_through_the_interop_registry")


class ArrayOnly:
    """An object that exposes NumPy's `__array__` and no DLPack producer, as a list-backed library does."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self.array, dtype=dtype)


class CUDAArray:
    """An object that exposes only a CUDA array interface, as a CUDA array does."""

    @property
    def __cuda_array_interface__(self) -> Mapping[str, object]:
        return {"version": 3, "shape": (2,), "typestr": "<f4", "data": (1, False), "strides": None}


def _refused(call: Callable[..., object], error: type[Exception], *args, **kwargs) -> str:
    """The message of the `error` that `call(*args, **kwargs)` raises.

    A call that returns instead fails the example. The arguments travel apart from the call, so one a type checker
    refuses reaches krn, which refuses it too."""
    try:
        call(*args, **kwargs)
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
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    shared = _viewed_route(device)
    check(level, "NumPy array copied", krn.tensor(a, device=device), a, "dlpack")
    check(level, "NumPy array viewed", krn.asarray(a, device=device), a, shared)
    if torch is not None:
        check(level, "torch tensor copied", krn.tensor(torch.from_numpy(a.copy()), device=device), a, "dlpack")
        check(level, "torch tensor viewed", krn.asarray(torch.from_numpy(a.copy()), device=device), a, shared)
    strided = krn.tensor(a[:, ::2], device=device)
    np.testing.assert_array_equal(strided.numpy(), a[:, ::2])
    assert strided.allocation.normalized, "a strided view is normalized into dense storage, and the record says so"
    log.info("%s strided NumPy view: normalized %s", level, strided.allocation.normalized)
    check(level, "__array__ only", krn.tensor(ArrayOnly(a), device=device), a, "array")
    check(
        level,
        "memoryview",
        krn.tensor(memoryview(np.arange(4, dtype=np.int32)), device=device),
        np.arange(4, dtype=np.int32),
        "buffer",
    )
    check(
        level,
        "nested list",
        krn.tensor([[1.0, 2.0], [3.0, 4.0]], device=device),
        np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        "sequence",
    )
    readonly = a.copy()
    readonly.flags.writeable = False
    viewed = krn.asarray(readonly, device=device)
    if viewed.allocation.route == "view" and viewed.__dlpack_device__() == readonly.__dlpack_device__():
        assert not np.from_dlpack(viewed).flags.writeable, "a read-only export is imported read-only"
    np.testing.assert_array_equal(viewed.numpy(), a)
    log.info("%s read-only NumPy array: route %s", level, viewed.allocation.route)

    no_protocol = _refused(krn.tensor, TypeError, object(), device=device)
    assert "__dlpack__" in no_protocol and "the buffer protocol" in no_protocol, no_protocol
    log.info("%s an object no standard claims: %s", level, no_protocol)
    cuda = _refused(lambda: krn.tensor(CUDAArray(), device=device), TargetError)
    assert "__cuda_array_interface__" in cuda and "__dlpack__" in cuda, cuda
    log.info("%s a CUDA array: %s", level, cuda)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    names = [standard.name for standard in interop.Standard.implementations()]
    assert names == ["dl-pack", "cuda-array-interface", "array-protocol", "buffer-protocol", "nested-sequence"], names
    log.info("registry order: %s", ", ".join(names))
    for device in krn.devices():
        main(device)
