"""Export host tensors through the protocols: a krn tensor on the CPU or the Apple GPU is read by NumPy, torch,
`memoryview` and the NumPy array interface, and by any DLPack consumer, from the memory it lives in. CUDA card memory is
not host memory: those protocols refuse it by name with the copy to take, and DLPack exports it to the card's own device
or a stream as a capsule.

The memory of a CPU tensor and of an Apple GPU tensor is host memory: unified memory on the GPU's shared storage. Each
protocol reads one export of the tensor, so a NumPy view, a torch tensor, a `memoryview` and an array interface are the
same bytes, and a write through any of them shows through the others, after the launch that wrote them has settled.
On host memory a DLPack consumer asks for the CPU and no stream; a request for another device or a stream is refused by
name. NumPy refuses a card capsule. Each host read is checked against NumPy, and each card refusal is checked by name.

Milestone: 8
Topics: host tensors, export protocols, DLPack producers, shared writes, refusals
Needs: 813_launch_read_objects_through_the_interop_registry
"""

import logging
from collections.abc import Callable
from types import CapsuleType

import numpy as np

import krn
from krn import Items, items, kernel
from krn.errors import TargetError
from krn.facts.targets import CPU
from krn.runtime.host import Device

try:
    import torch
except ImportError:
    torch = None  # the torch rows are skipped where torch is not installed, as on the card environments

log = logging.getLogger("833_launch_export_host_tensors_through_the_protocols")
DLPACK_CPU = 1  # kDLCPU: the tensor's memory is host memory


@kernel
def double(x) -> None:
    for i in items(x):
        x[i] = x[i] * 2.0


def refused(call: Callable[[], object], error: type[Exception] | tuple[type[Exception], ...]) -> str:
    """The message of the `error` that `call` raises; a call that returns instead fails the example."""
    try:
        call()
    except error as caught:
        return str(caught)
    raise AssertionError(f"{call} did not raise {error}")


def main(device: Device) -> None:
    if krn.tensor(np.zeros(1, np.float32), device=device).__dlpack_device__()[0] == DLPACK_CPU:
        host(device)
    else:
        card(device)


def host(device: Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        a = np.arange(6, dtype=np.float32)
        x = krn.asarray(a)  # a view on the CPU, so the writes below reach `a`; the Apple GPU copies it

        np.testing.assert_array_equal(np.from_dlpack(x), a)
        assert np.from_dlpack(x).flags.writeable, "the export of a writable tensor is writable"
        np.testing.assert_array_equal(np.asarray(x), a)
        np.testing.assert_array_equal(np.frombuffer(memoryview(x), np.float32), a)
        log.info("%s NumPy and memoryview read the tensor's memory", level)

        if torch is not None:
            view = torch.from_dlpack(x)
            np.testing.assert_array_equal(view.numpy(), a)
            log.info("%s torch.from_dlpack reads it as %s", level, view.dtype)
        else:
            log.info("%s torch rows skipped: torch does not import here", level)

        doubled = (
            2.0 * a
        )  # the CPU tensor views `a`, so the kernel's write reaches `a` too: keep the expected values first
        double(x, launch=Items(x.shape[0]))
        np.testing.assert_array_equal(np.from_dlpack(x), doubled)
        log.info("%s a kernel write shows through the DLPack export after its launch settles", level)

        if torch is not None:
            torch.from_dlpack(x)[0] = 99.0
            assert x.numpy()[0] == 99.0, "a torch write lands in the krn tensor's memory"
            log.info("%s a torch write shows through the krn tensor", level)

        stored = krn.tensor(np.zeros(4, np.float32))
        cannot_device = refused(lambda: stored.__dlpack__(dl_device=(2, 0)), BufferError)
        assert "host memory" in cannot_device, cannot_device
        cannot_stream = refused(lambda: stored.__dlpack__(stream=1), BufferError)
        assert "stream" in cannot_stream, cannot_stream
        log.info("%s a DLPack request for a device or a stream is refused: %s", level, cannot_device)

        if isinstance(device.target, CPU):
            readonly = a.copy()
            readonly.flags.writeable = False
            imported = krn.asarray(readonly)
            assert imported.allocation.route == "view" and not np.from_dlpack(imported).flags.writeable
            log.info("%s a read-only import is exported read-only", level)
        no_copy = refused(lambda: np.asarray(x, dtype=np.float64, copy=False), ValueError)
        assert "copy" in no_copy, no_copy
        log.info("%s a copy NumPy asks to refuse is refused: %s", level, no_copy)


def card(device: Device) -> None:
    level = f"[device {device.target.arch}]"
    stored = krn.tensor(np.arange(4, dtype=np.float32), device=device)
    own = stored.__dlpack_device__()

    cannot_array = refused(lambda: np.asarray(stored), TargetError)
    assert "card memory" in cannot_array, cannot_array
    cannot_buffer = refused(lambda: memoryview(stored), TargetError)
    assert "card memory" in cannot_buffer, cannot_buffer
    log.info("%s NumPy and memoryview refuse card memory by name: %s", level, cannot_array)

    cannot_host = refused(lambda: stored.__dlpack__(dl_device=(1, 0)), BufferError)
    assert "CUDA device" in cannot_host, cannot_host
    on_card = stored.__dlpack__(dl_device=own)
    assert isinstance(on_card, CapsuleType), type(on_card)
    on_stream = stored.__dlpack__(stream=1)
    assert isinstance(on_stream, CapsuleType), type(on_stream)
    log.info(
        "%s DLPack exports card memory to its own device and to a stream, and refuses the CPU: %s", level, cannot_host
    )

    numpy_refusal = refused(lambda: np.from_dlpack(stored), BufferError)
    log.info("%s np.from_dlpack refuses the card capsule: %s", level, numpy_refusal)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device in krn.devices():
        main(device)
