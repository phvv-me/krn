"""
An aliased write, a read-only output and a wrong dtype are refused, and every launch route refuses them alike

Four launch routes share one validator: the kernel call, a launcher built from the device, the launcher's bind, and its
submit. A written argument that is also read, a read-only output and a float64 array passed to a float32 parameter are
each refused with a TypeError that names the argument, and the routes give the same message for the same defect. A good
launch gives the same bytes on every route. Not shown: a strided argument, which the launch accepts instead of refusing
(recorded as a finding), a device mismatch and the wrong arity, which need a second device on silo and a separate table.

Milestone: 1
Topics: launch-time validation, aliasing, read-only outputs, dtype refusal, launch routes
Needs: 105_language_write_elementwise_array_kernels
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("107_language_refuse_bad_arguments_on_every_route")


@kernel
def copy_matrix(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 8)
    out[rows, cols] = x[rows, cols]


def refusal(call: Callable[[], None]) -> str:
    try:
        call()
    except TypeError as error:
        return str(error)
    raise AssertionError("the launch was accepted")


def routes(device: krn.host.Device, x: np.ndarray, out: np.ndarray) -> dict[str, Callable[[], None]]:
    with device:
        launcher = device.launcher(copy_matrix)

        def call() -> None:
            copy_matrix(x, out)

        def launch() -> None:
            launcher(x, out)

        def bind() -> None:
            launcher.bind(x, out)()

        def submit() -> None:
            launcher.submit(x, out).wait()

        return {"call": call, "launcher": launch, "bind": bind, "submit": submit}


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        buffer = np.arange(16, dtype=np.float32).reshape(2, 8)
        defects = {
            "aliased": (buffer, buffer),
            "read-only": (buffer, _read_only(np.zeros((2, 8), np.float32))),
            "float64": (buffer.astype(np.float64), np.zeros((2, 8), np.float32)),
        }
        for name, (x, out) in defects.items():
            messages = {route: refusal(call) for route, call in routes(device, x, out).items()}
            if name == "aliased":
                assert "overlaps" in messages["call"], messages["call"]
            if name == "read-only":
                assert "read-only" in messages["call"], messages["call"]
            assert len(set(messages.values())) == 1, messages
            log.info("%s %s is refused on every route: %s", level, name, messages["call"])

        good_in = np.arange(16, dtype=np.float32).reshape(2, 8)
        results = []
        for route in ("call", "launcher", "bind", "submit"):
            out = np.zeros((2, 8), np.float32)
            routes(device, good_in, out)[route]()
            results.append(out.tobytes())
        assert len(set(results)) == 1, "the routes disagree on the bytes"
        np.testing.assert_array_equal(np.frombuffer(results[0], np.float32).reshape(2, 8), good_in)
        log.info("%s a good launch gives the same bytes on every route", level)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
