"""The snapshot of a replay's buffers on every device `krn.devices()` lists: each copy holds its aliases at their
offsets, and the aliases that overlap are written in the order the replay names them, so the later alias keeps the
bytes it wrote.

The copy of the bytes is `device.copy_bytes`: the CPU copies in place, and the Apple GPU waits for the device to settle
and moves the bytes through the shared buffer, since no blit is built. A device without a byte copy refuses it by name.
"""

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn._internals.tuning.replay import Replay
from krn._internals.tuning.snapshot import Snapshot
from krn.compiler.heuristics import Extent
from krn.debug import capture


@kernel
def plain(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


def test_a_snapshot_holds_each_alias_at_its_offset_on_every_device() -> None:
    x_host = np.arange(1, 9, dtype=np.float32)  # 32 bytes
    out_host = np.arange(101, 109, dtype=np.float32)  # 32 bytes, overlapping x in the copy at bytes 16 to 32
    for device in krn.devices():
        captured = capture(plain, x_host, out_host.copy(), target=device.target)
        replay = Replay.of(captured, [("x", Extent(0, 32, False)), ("out", Extent(16, 48, True))], frozenset())
        tensors = {"x": krn.tensor(x_host, device=device), "out": krn.tensor(out_host, device=device)}
        snapshot = Snapshot.take(device, replay, tensors, after=device.record())
        snapshot.ready.wait()
        assert len(snapshot.buffers) == 1
        buffer = snapshot.buffers[0].numpy()
        assert buffer.dtype == np.uint8 and buffer.size == 48, (device.target.arch, buffer.dtype, buffer.size)
        np.testing.assert_array_equal(buffer[:16], x_host.view(np.uint8)[:16], err_msg=device.target.arch)
        np.testing.assert_array_equal(buffer[16:48], out_host.view(np.uint8), err_msg=device.target.arch)


@kernel
def double(x: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        x[i] = x[i] * 2.0


def test_the_snapshot_is_a_copy_that_a_later_launch_on_the_tensor_does_not_change() -> None:
    x_host = np.linspace(0.5, 2.0, 8, dtype=np.float32)
    for device in krn.devices():
        captured = capture(plain, x_host, x_host.copy(), target=device.target)
        replay = Replay.of(captured, [("x", Extent(0, 32, True))], frozenset())  # written, so it is copied
        x = krn.tensor(x_host, device=device, copy=True)  # the launch writes x, not x_host
        snapshot = Snapshot.take(device, replay, {"x": x}, after=device.record())
        snapshot.ready.wait()
        double[device](x, launch=Items(x_host.size))
        device.sync()
        np.testing.assert_array_equal(x.numpy(), 2.0 * x_host)
        np.testing.assert_array_equal(snapshot.buffers[0].numpy()[:32], x_host.view(np.uint8))
