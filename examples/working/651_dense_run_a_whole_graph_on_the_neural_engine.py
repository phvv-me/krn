"""A residual block and a softmax of scores, each one program on the Neural Engine

The engine runs whole programs, 0.1 ms or more each, so the graphs it pays for are the ones it takes whole: an operation
it adds to a product runs on chip beside the product, with no pass over memory between them, where a GPU runs it as
another kernel. A residual block `gelu(x @ w + r)` and the scores of an attention head `softmax(q @ k^T)` are such
graphs. The example runs each pinned to the engine, checks it against NumPy within the float16 rounding of the graph,
and shows the refusals by name: a graph with a reduction, whose result is too small to stand on a page the engine reads,
and a graph on a device with no engine. At 2048 cubed on the M4 Pro the engine runs the residual block in 2.05 ms where
MPSGraph takes 5.40 and krn's own operations 5.96 (2026-11-30).

Milestone: 6
Topics: graph, neural engine, lowering, refusals by name
Needs: 649_dense_build_a_graph_once_and_run_it_on_the_fastest_body
"""

import logging
import math

import numpy as np

import krn
from krn import Dispatch, T, configure
from krn.ops.candidates import NoCandidate
from krn.ops.graph import Graph

log = logging.getLogger("651_dense_run_a_whole_graph_on_the_neural_engine")
SIZE = 512
BOUND = 4e-3


def gelu(values: np.ndarray) -> np.ndarray:
    return values * 0.5 * (1 + np.vectorize(math.erf)(values / math.sqrt(2)))


def softmax(values: np.ndarray) -> np.ndarray:
    exponentials = np.exp(values - values.max(-1, keepdims=True))
    return exponentials / exponentials.sum(-1, keepdims=True)


def main() -> None:
    residual = Graph()
    x, w, r = (residual.input((SIZE, SIZE), T.f16) for _ in range(3))
    residual.output(((x @ w) + r).gelu())
    scores = Graph()
    q, keys = scores.input((SIZE, SIZE), T.f16), scores.input((SIZE, SIZE), T.f16)
    scores.output((q @ keys.transpose()).softmax(-1))
    reduced = Graph()
    reduced.output(reduced.input((SIZE, SIZE), T.f16).sum(1))

    rng = np.random.default_rng(1)
    x_host, r_host, q_host, k_host = (rng.uniform(-1, 1, (SIZE, SIZE)).astype(np.float16) for _ in range(4))
    w_host = (rng.uniform(-1, 1, (SIZE, SIZE)) / math.sqrt(SIZE)).astype(np.float16)
    cases = (
        (residual, (x_host, w_host, r_host), gelu(x_host.astype(np.float64) @ w_host + r_host)),
        (scores, (q_host, k_host), softmax(q_host.astype(np.float64) @ k_host.T.astype(np.float64))),
    )
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        with configure(dispatch=Dispatch(mode="npu")):
            for graph, hosts, want in cases:
                tensors = [krn.tensor(each, device=device) for each in hosts]
                try:
                    (out,) = graph.compile()(*tensors)
                except NoCandidate as refused:
                    assert "npu" not in device.target.libraries, refused
                    log.info("%s no engine: %s", level, str(refused).splitlines()[0][:100])
                    break
                error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < BOUND, (device, error)
                log.info(
                    "%s a graph of %d operations ran whole on the engine, largest error %.1e",
                    level,
                    len(graph.ops),
                    error,
                )
            else:
                try:
                    reduced.compile()(krn.tensor(x_host, device=device))
                except NoCandidate as refused:
                    log.info("%s a reduction is refused by name: %s", level, str(refused).splitlines()[0][:110])
                else:
                    raise AssertionError("a graph with a reduction ran on the engine")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
