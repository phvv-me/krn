"""Create tensors like torch: `krn.tensor` reads any object that implements an interop protocol, and the factories take
`dtype=` and `device=` as keywords

`krn.tensor(obj, dtype=None, device=None, copy=None)` copies a nested list, a NumPy array, a strided or Fortran-ordered
view, an object with `__dlpack__`, or a buffer, as `torch.tensor` does, and `krn.asarray(obj, dtype=None, device=None)`
views the memory where the device can share it, as `torch.as_tensor` does. The factories `krn.zeros`, `krn.ones`,
`krn.full`, `krn.eye`, `krn.arange` and the `*_like` forms build a tensor on a device. Each result is checked against
NumPy, and the log names the route the allocation record took: a view of the host memory, a copy, or a factory fill.
`copy=False` refuses a copy and names why a view is impossible, and an object with no protocol is refused by name. The
host form of an in-kernel name is refused with the form to call instead.

Milestone: 8
Topics: host tensors, interop protocols, factories, allocation routes, refusals
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging
from collections.abc import Callable
from types import CapsuleType

import numpy as np

import krn
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("825_launch_create_tensors_like_torch")


class ArrayProducer:
    """An object that implements the DLPack protocol, as torch and NumPy's own arrays do."""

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
        return self.array.__dlpack__(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.array.__dlpack_device__()


def _refused(call: Callable[..., object], error: type[Exception], *args, **kwargs) -> str:
    """The message of the `error` that `call(*args, **kwargs)` raises.

    A call that returns instead fails the example. The arguments travel apart from the call, so one a type checker
    refuses reaches krn, which refuses it too."""
    try:
        call(*args, **kwargs)
    except error as caught:
        return str(caught)
    raise AssertionError(f"{call} did not raise {error.__name__}")


def check(level: str, name: str, tensor: krn.Tensor, want: np.ndarray) -> None:
    got = tensor.numpy()
    np.testing.assert_array_equal(got, want)
    assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
    log.info("%s %s: %s via %s", level, name, got.dtype, tensor.allocation.route)


def main(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    check(
        level,
        "nested list",
        krn.tensor([[1.0, 2.0], [3.0, 4.0]], device=device),
        np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
    )
    check(level, "NumPy array copied", krn.tensor(a, device=device), a)
    check(level, "NumPy array viewed", krn.asarray(a, device=device), a)
    check(level, "strided view", krn.tensor(a[:, ::2], device=device), a[:, ::2])
    check(level, "Fortran-ordered view", krn.tensor(np.asfortranarray(a), device=device), a)
    check(level, "__dlpack__ producer", krn.tensor(ArrayProducer(a), device=device), a)
    check(
        level,
        "memoryview",
        krn.tensor(memoryview(np.arange(4, dtype=np.int32)), device=device),
        np.arange(4, dtype=np.int32),
    )
    check(level, "tensor with dtype=", krn.tensor(a, dtype=T.f16, device=device), a.astype(np.float16))
    check(level, "zeros", krn.zeros((2, 3), device=device), np.zeros((2, 3), np.float32))
    check(level, "zeros with dtype=", krn.zeros(4, dtype=T.i32, device=device), np.zeros(4, np.int32))
    check(level, "ones on the default device", krn.ones(3), np.ones(3, np.float32))
    check(
        level,
        "full with a float fill",
        krn.full((2, 2), 1.5, dtype=T.f32, device=device),
        np.full((2, 2), 1.5, np.float32),
    )
    check(level, "full with an int fill", krn.full((2,), 7, device=device), np.full((2,), 7, np.int64))
    check(level, "eye", krn.eye(2, 3, device=device), np.eye(2, 3, dtype=np.float32))
    check(level, "arange", krn.arange(5, device=device), np.arange(5, dtype=np.int64))
    check(
        level,
        "arange with a step",
        krn.arange(0.0, 1.0, 0.25, dtype=T.f32, device=device),
        np.arange(0.0, 1.0, 0.25, dtype=np.float32),
    )
    check(level, "zeros_like", krn.zeros_like(krn.tensor(a, device=device)), np.zeros_like(a))
    check(level, "full_like", krn.full_like(a, 2, device=device), np.full_like(a, 2))

    strided = _refused(lambda: krn.tensor(a[:, ::2], device=device, copy=False), TargetError)
    log.info("%s copy=False on a strided view: %s", level, strided)
    no_protocol = _refused(krn.tensor, TypeError, object(), device=device)
    log.info("%s an object with no protocol: %s", level, no_protocol)
    host_form = _refused(lambda: krn.zeros(T.f32, 3), TypeError)
    log.info("%s the device-first form on the host: %s", level, host_form)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device in krn.devices():
        main(device)
