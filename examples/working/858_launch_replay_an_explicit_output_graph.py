"""A graph recorded over explicit tensors replays into the output it was given, and every replay matches NumPy

`device.graph(layer, x, h)` records the launch of `scale` once, with `h` as its output. The output is a tensor the
caller allocated, which the graph borrows: each replay runs the recorded launch on the same two tensors and writes `h`
again. After three replays `h` holds 3 times the input, bit for bit, on each CPU and GPU whose backend records graphs.
The input length is 1003.

Milestone: 8
Topics: graphs, replay, borrowed explicit tensors, recorded launches
Needs: 805_launch_replay_launches_as_a_graph
"""

import logging

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("858_launch_replay_an_explicit_output_graph")
REPLAYS = 3


@kernel
def scale(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] * 3


def layer(x: Vector[T.f32], h: Vector[T.f32]) -> None:
    """The recorded program: one launch that writes the tensor the caller passed."""
    scale(x, h)


def main() -> None:
    source = np.arange(1003, dtype=np.float32)
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        x = krn.tensor(source, device=device)
        h = krn.empty((1003,), dtype=T.f32, device=device)
        try:
            graph = device.graph(layer, x, h)
        except TargetError as refused:
            assert device.target.vendor in ("amd", "intel"), refused
            log.info("%s records no graph yet, and says so by name: %s", level, refused.reason)
            continue
        for _ in range(REPLAYS):
            graph(x, h)
        np.testing.assert_array_equal(h.numpy(), source * 3)
        log.info("%s one recording, %d replays, the borrowed output holds 3 times the input", level, REPLAYS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
