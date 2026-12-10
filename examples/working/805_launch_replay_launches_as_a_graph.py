"""Record a GEMM and its bias with GELU once as a device graph, then replay it with one call

A launch costs the host a few microseconds, and for a pipeline of small kernels that overhead is the run time. A graph
records the launches of a function once, and each replay runs all of them again as one call. `device.graph(layer, ...)`
runs `layer` once to record its two launches, and `graph(...)` replays them. A replay runs the launches on the arguments
they were recorded with, so another batch is refused by name and needs a new recording. The result is read with
`.numpy()` like any launch, so the example needs no sync call. It is checked against NumPy's GELU of the float32 product
of the float16 operands, with a relative tolerance of 2**-10 and an absolute tolerance of 1e-3, the float16 store bound.

Milestone: 7
Topics: graphs, replay, typed recording, device launches
Needs: 800_launch_overlap_device_and_python_work
"""

import logging

import numpy as np

import krn
from krn import Matrix, Vector, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import TargetError

SIGMOID_SCALE = 1.702  # gelu(x) is close to x * sigmoid(1.702 x)

log = logging.getLogger("805_launch_replay_launches_as_a_graph")
REPLAYS = 3


@kernel
def gemm(a, b, c, bm=64, bn=64, bk=32) -> None:
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def bias_gelu(h, bias, y, bm=64, bn=64) -> None:
    rows, cols = block.tile(bm, bn)
    v = h[rows, cols].add(bias[cols])
    y[rows, cols] = v.div(v.mul(-SIGMOID_SCALE).exp().add(1.0))


def layer(x: Matrix[T.f16], w: Matrix[T.f16], h: Matrix[T.f32], y: Matrix[T.f16], bias: Vector[T.f32]) -> None:
    """The recorded program: two launches that a plain loop would pay for separately."""
    gemm(x, w, h)
    bias_gelu(h, bias, y)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    x_host = rng.standard_normal((128, 96)).astype(np.float16)  # whole 64 by 64 tiles
    w_host = (rng.standard_normal((96, 64)) / np.sqrt(96)).astype(np.float16)  # scaled so the logits are of order one
    bias_host = rng.standard_normal(64).astype(np.float32)
    x, w, bias = (
        krn.tensor(x_host),
        krn.tensor(w_host),
        krn.tensor(bias_host),
    )
    h, y = krn.empty((128, 64), dtype=T.f32), krn.empty((128, 64), dtype=T.f16)

    graph = device.graph(layer, x, w, h, y, bias)
    for _ in range(REPLAYS):
        graph(x, w, h, y, bias)
    try:
        graph(krn.tensor(x_host), w, h, y, bias)
    except TargetError as refusal:
        log.info("%s a replay with another batch is refused: %s", level, refusal)
    else:
        raise AssertionError("a replay accepted arguments it was not recorded with")

    pre = x_host.astype(np.float32) @ w_host.astype(np.float32) + bias_host
    want = pre / (1 + np.exp(-SIGMOID_SCALE * pre))
    np.testing.assert_allclose(y.numpy().astype(np.float32), want, rtol=2**-10, atol=1e-3)
    log.info("%s one recording, %d replays, GELU of a 128 by 64 product agrees with numpy", level, REPLAYS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
