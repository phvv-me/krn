"""A feed-forward block written once as a graph, compiled, and run on whichever body of the device is fastest

`Graph` records a product, a row bias and a gelu from the values the user writes with, nothing running, every shape and
type known as each operation is made. `compile()` freezes it, and the compiled graph takes device tensors and returns
its outputs, many times. It is one host function with a body for each way a device has to run a whole graph: krn's own
operations, which run on every device, an MPSGraph executable on an Apple GPU, and a Neural Engine program where the
engine takes every operation. The first call times each body that takes the graph and keeps the fastest. The example
runs the block under each pin the device has, checks every result against NumPy within the float16 rounding of the
graph, shows that a body that does not take the graph says so by name, and makes a plan of the block to run again.

Milestone: 6
Topics: graph, compile once, lowering, dispatch, plan, explain
Needs: 620_dense_call_the_vendor_matmul_when_faster
"""

import logging
import math

import numpy as np

import krn
from krn import Lib, T, configure
from krn.lib.candidates import NoCandidate
from krn.lib.graph import Graph

log = logging.getLogger("649_dense_build_a_graph_once_and_run_it_on_the_fastest_body")
M, K, N = 512, 256, 512
BOUND = 4e-3  # of the largest entry of the result: every body rounds each operation's result to float16


def gelu(values: np.ndarray) -> np.ndarray:
    return values * 0.5 * (1 + np.vectorize(math.erf)(values / math.sqrt(2)))


def main() -> None:
    graph = Graph()
    x, w, bias = graph.input((M, K), T.f16), graph.input((K, N), T.f16), graph.input((N,), T.f16)
    graph.output((x @ w).bias(bias).gelu())
    block = graph.compile()

    rng = np.random.default_rng(0)
    hosts = (
        rng.uniform(-1, 1, (M, K)).astype(np.float16),
        (rng.uniform(-1, 1, (K, N)) / math.sqrt(K)).astype(np.float16),
        rng.uniform(-1, 1, (N,)).astype(np.float16),
    )
    want = gelu(hosts[0].astype(np.float64) @ hosts[1] + hosts[2])
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        tensors = [krn.tensor(each, device=device) for each in hosts]
        for body in ("ours", "mpsgraph", "npu", "auto"):
            with configure(lib=Lib(mode=body)):
                try:
                    (out,) = block(*tensors)
                except NoCandidate as refused:
                    log.info("%s pinned to %s: %s", level, body, str(refused).splitlines()[0][:110])
                    continue
                error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < BOUND, (device, body, error)
                log.info("%s pinned to %s: ran on %s, largest error %.1e", level, body, block.explain(*tensors), error)
        plan = block.plan(*tensors)
        (out,) = plan()
        assert float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max()) < BOUND
        log.info("%s the plan of the block runs on %s", level, block.explain(*tensors))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
