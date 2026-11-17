"""A repeated call is one dispatch, and a call with any other argument is launched as a first call is

The first call of a kernel checks its arguments, plans the launch and encodes it: the pipeline or the function, each
tensor's buffer, the block of its numbers and the grid. A device keeps that encoded launch, so the next call that passes
the same tensors and the same numbers submits it again and reads nothing from them, which is why a kernel called in a
loop costs a few tens of microseconds a call and not a hundred. The encoded launch is matched by the identity of each
tensor and by the type and value of each number, so nothing stale is ever launched: this example calls one kernel with
the same arguments, then with another number, another output, a view of the same storage, a tensor of another shape and
a tensor that replaced one that died, and checks every result against NumPy. `bind` keeps the same encoded launch for
arguments the caller holds, and `rebind` encodes the next ones. The times describe this machine and this run, so they
are logged as observations.

Milestone: 7
Topics: launch overhead, repeated call, bind, argument block, views
Needs: 815_launch_keep_python_out_of_the_launch_loop
"""

import logging
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import Matrix, Vector, host, items, kernel
from krn import types as T

CALLS = 200
MICRO = 1e6
SIDE = 64
SIZE = SIDE * SIDE
log = logging.getLogger("843_launch_repeat_a_call_with_the_same_and_with_other_arguments")


@kernel
def scale(a: T.f32, x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = a * x[i]


@kernel
def scale_grid(a: T.f32, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(x.shape[0], x.shape[1]):
        out[i, j] = a * x[i, j]


def _mean_us(call: Callable[[], None], sync: Callable[[], None]) -> float:
    """The mean host time of one call over `CALLS` calls queued back to back, in microseconds."""
    sync()
    start = time.perf_counter()
    for _ in range(CALLS):
        call()
    spent = time.perf_counter() - start
    sync()
    return spent / CALLS * MICRO


def _repeats(device: host.Device, data: np.ndarray) -> None:
    """The same call three times, then other numbers: each launch computes its own arguments."""
    x = krn.tensor(data, device=device)
    out = krn.empty((SIZE,), dtype=T.f32, device=device)
    for _ in range(3):  # the first call encodes the launch, the next two submit it again
        scale(2.0, x, out)
    np.testing.assert_array_equal(out.numpy(), np.float32(2.0) * data)
    scale(3.0, x, out)  # another number: a new launch, not the one encoded for 2.0
    np.testing.assert_array_equal(out.numpy(), np.float32(3.0) * data)
    scale(0.0, x, out)
    scale(-0.0, x, out)  # negative zero is not zero
    np.testing.assert_array_equal(np.signbit(out.numpy()), np.signbit(np.float32(-0.0) * data))


def _outputs(device: host.Device, data: np.ndarray) -> None:
    """Another output is another launch, and the first output keeps what its own call wrote."""
    x = krn.tensor(data, device=device)
    out, other = (krn.empty((SIZE,), dtype=T.f32, device=device) for _ in range(2))
    scale(3.0, x, out)
    scale(2.0, x, other)
    np.testing.assert_array_equal(other.numpy(), np.float32(2.0) * data)
    np.testing.assert_array_equal(out.numpy(), np.float32(3.0) * data)


def _views(device: host.Device, data: np.ndarray) -> None:
    """A view of the same storage is another tensor, with its own launch."""
    grid = krn.tensor(data.reshape(SIDE, SIDE), device=device)
    turned = grid.transpose()
    square = krn.empty((SIDE, SIDE), dtype=T.f32, device=device)
    for _ in range(2):
        scale_grid(2.0, grid, square)
    np.testing.assert_array_equal(square.numpy(), np.float32(2.0) * data.reshape(SIDE, SIDE))
    for _ in range(2):
        scale_grid(2.0, turned, square)
    np.testing.assert_array_equal(square.numpy(), np.float32(2.0) * data.reshape(SIDE, SIDE).T)


def _lifetimes(device: host.Device, rng: np.random.Generator) -> None:
    """Each pass drops the last input, so an encoded launch never outlives its tensors."""
    out = krn.empty((SIZE,), dtype=T.f32, device=device)
    for step in range(4):
        fresh = rng.standard_normal(SIZE).astype(np.float32)
        x = krn.tensor(fresh, device=device)
        scale(2.0, x, out)
        scale(2.0, x, out)
        np.testing.assert_array_equal(out.numpy(), np.float32(2.0) * fresh, err_msg=f"pass {step}")


def _bound(device: host.Device, data: np.ndarray) -> None:
    """A bound launch submits its encoded arguments, and a rebind encodes the next ones."""
    x = krn.tensor(data, device=device)
    out, other = (krn.empty((SIZE,), dtype=T.f32, device=device) for _ in range(2))
    bound = scale[device].bind(T.f32(2.0), x, out)
    bound()
    bound()
    np.testing.assert_array_equal(out.numpy(), np.float32(2.0) * data)
    bound.rebind(T.f32(4.0), x, other)
    bound()
    np.testing.assert_array_equal(other.numpy(), np.float32(4.0) * data)


def _times(device: host.Device, data: np.ndarray) -> tuple[float, float, float]:
    """The microseconds of one call: repeated, bound, and with two outputs that take turns."""
    x = krn.tensor(data, device=device)
    out, other = (krn.empty((SIZE,), dtype=T.f32, device=device) for _ in range(2))
    bound = scale[device].bind(T.f32(2.0), x, out)
    repeated = _mean_us(lambda: scale(2.0, x, out), device.sync)
    alternating = _mean_us(lambda: (scale(2.0, x, out), scale(2.0, x, other))[0], device.sync) / 2
    held = _mean_us(bound, device.sync)
    np.testing.assert_array_equal(out.numpy(), np.float32(2.0) * data)
    np.testing.assert_array_equal(other.numpy(), np.float32(2.0) * data)
    return repeated, held, alternating


def main() -> None:
    device = krn.device()
    rng = np.random.default_rng(0)  # seed 0
    data = rng.standard_normal(SIZE).astype(np.float32)
    _repeats(device, data)
    _outputs(device, data)
    _views(device, data)
    _lifetimes(device, rng)
    _bound(device, data)
    repeated, held, alternating = _times(device, data)
    log.info(
        "[device %s] one call: %.1f us repeated, %.1f us bound, %.1f us when two outputs alternate (observations, "
        "not a claim)",
        device.target.arch,
        repeated,
        held,
        alternating,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
