import math

import numpy as np
import pytest

import krn
from krn import Lib, T, configure
from krn.lib.candidates import NoCandidate
from krn.lib.graph import Graph, GraphError

BOUND = 4e-3  # of the largest entry: every body rounds its operations' results to the type of the graph
BODIES = ("auto", "ours", "mpsgraph", "npu")


def _gelu(values: np.ndarray) -> np.ndarray:
    return values * 0.5 * (1 + np.vectorize(math.erf)(values / math.sqrt(2)))


def _softmax(values: np.ndarray) -> np.ndarray:
    exponentials = np.exp(values - values.max(-1, keepdims=True))
    return exponentials / exponentials.sum(-1, keepdims=True)


def _error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got.astype(np.float64) - want).max() / max(np.abs(want).max(), 1e-9))


def _hosts(*shapes: tuple[int, ...], dtype: type = np.float16) -> list[np.ndarray]:
    rng = np.random.default_rng(sum(map(sum, shapes)))
    return [rng.uniform(-1, 1, shape).astype(dtype) for shape in shapes]


def _run(compiled, tensors, body: str, device) -> tuple | None:
    """The outputs of the compiled graph under the pin `body`, or None where the device has no such body, which refuses
    the pin by name."""
    with configure(lib=Lib(mode=body)):
        if body in ("mpsgraph", "npu") and body not in device.target.libraries:
            with pytest.raises(NoCandidate, match=body):
                compiled(*tensors)
            return None
        try:
            outputs = compiled(*tensors)
        except NoCandidate as refused:
            assert body in ("mpsgraph", "npu"), (body, refused)
            assert str(refused), "a refusal says why"
            return None
        return outputs


def test_a_feed_forward_graph_agrees_with_numpy_on_every_device_and_every_body_that_takes_it() -> None:
    """A product, a row bias and a gelu, built once: each body that takes the graph (krn's own operations, MPSGraph,
    the Neural Engine) returns what NumPy does, and a body that does not take it says so by name."""
    m, k, n = 256, 128, 256
    graph = Graph()
    x, w, b = graph.input((m, k), T.f16), graph.input((k, n), T.f16), graph.input((n,), T.f16)
    graph.output((x @ w).bias(b).gelu())
    compiled = graph.compile()
    hosts = _hosts((m, k), (k, n), (n,))
    want = _gelu(hosts[0].astype(np.float64) @ hosts[1] + hosts[2])
    for device in krn.devices():
        tensors = [krn.tensor(each, device=device) for each in hosts]
        for body in BODIES:
            outputs = _run(compiled, tensors, body, device)
            if outputs is not None:
                assert _error(outputs[0].numpy(), want) < BOUND, (device, body)


def test_a_graph_of_every_operation_agrees_with_numpy() -> None:
    """Element-wise operations, activations, a transpose, a softmax and the reductions of a matrix, in one graph with
    several outputs."""
    m, n = 128, 64
    graph = Graph()
    x, y = graph.input((m, n), T.f32), graph.input((m, n), T.f32)
    mixed = ((x - y) * x + y).tanh()
    graph.output(mixed.relu(), (-x).sigmoid().silu(), (x * y).exp(), mixed.softmax(-1), x.transpose())
    graph.output(x.sum(1), x.mean(0), y.max(1))
    compiled = graph.compile()
    hosts = _hosts((m, n), (m, n), dtype=np.float32)
    a, b = hosts[0].astype(np.float64), hosts[1].astype(np.float64)
    tanh = np.tanh((a - b) * a + b)
    sigmoid = 1 / (1 + np.exp(a))
    wants = (
        np.maximum(tanh, 0),
        sigmoid / (1 + np.exp(-sigmoid)),
        np.exp(a * b),
        _softmax(tanh),
        a.T,
        a.sum(1),
        a.mean(0),
        b.max(1),
    )
    for device in krn.devices():
        tensors = [krn.tensor(each, device=device) for each in hosts]
        for body in ("auto", "ours", "mpsgraph"):
            outputs = _run(compiled, tensors, body, device)
            if outputs is None:
                continue
            for got, want in zip(outputs, wants, strict=True):
                assert _error(got.numpy(), want) < 2e-3, (device, body, got.shape)


def test_the_engine_takes_a_graph_whole_where_every_operation_and_tensor_is_one_it_takes() -> None:
    """A residual block and a softmax of scores, whole on the Neural Engine, agree with NumPy; a graph with a reduction
    or a vector input is refused by name there and runs on another body."""
    m, k, n = 256, 256, 256
    residual = Graph()
    x, w, r = residual.input((m, k), T.f16), residual.input((k, n), T.f16), residual.input((m, n), T.f16)
    residual.output(((x @ w) + r).gelu())
    scores = Graph()
    q, keys = scores.input((m, k), T.f16), scores.input((n, k), T.f16)
    scores.output((q @ keys.transpose()).softmax(-1))
    reduced = Graph()
    z = reduced.input((m, k), T.f16)
    reduced.output(z.sum(1))
    hosts = _hosts((m, k), (k, n), (m, n))
    scale = 1 / math.sqrt(k)
    hosts[1] = (hosts[1] * scale).astype(np.float16)
    keys_host = np.ascontiguousarray(hosts[1].T)
    for device in krn.devices():
        if "npu" not in device.target.libraries:
            continue
        tensors = [krn.tensor(each, device=device) for each in hosts]
        with configure(lib=Lib(mode="npu")):
            (got,) = residual.compile()(*tensors)
            assert _error(got.numpy(), _gelu(hosts[0].astype(np.float64) @ hosts[1] + hosts[2])) < BOUND
            both = [tensors[0], krn.tensor(keys_host, device=device)]
            (got,) = scores.compile()(*both)
            assert _error(got.numpy(), _softmax(hosts[0].astype(np.float64) @ keys_host.T)) < BOUND
            with pytest.raises(NoCandidate, match="sum"):
                reduced.compile()(tensors[0])
        assert residual.compile().explain(*tensors)


def test_a_compiled_graph_is_a_plan_that_runs_again_on_the_same_tensors() -> None:
    """`plan` chooses the fastest body, runs the graph once, and returns what runs it again with nothing else done."""
    m, k, n = 256, 128, 256
    graph = Graph()
    x, w = graph.input((m, k), T.f16), graph.input((k, n), T.f16)
    graph.output((x @ w).relu())
    compiled = graph.compile()
    hosts = _hosts((m, k), (k, n))
    want = np.maximum(hosts[0].astype(np.float64) @ hosts[1], 0)
    for device in krn.devices():
        tensors = [krn.tensor(each, device=device) for each in hosts]
        plan = compiled.plan(*tensors)
        for _ in range(3):
            (got,) = plan()
            assert _error(got.numpy(), want) < BOUND, device


def test_a_graph_is_refused_by_name_where_it_cannot_be_built_or_called() -> None:
    """Shapes, types, axes and the inputs of a call are checked as they are made."""
    graph = Graph()
    x, y = graph.input((8, 4), T.f16), graph.input((8, 5), T.f16)
    with pytest.raises(GraphError, match="one shape"):
        _ = x + y
    with pytest.raises(GraphError, match=r"\(m, k\) and \(k, n\)"):
        _ = x @ y
    with pytest.raises(GraphError, match="one type"):
        _ = x + graph.input((8, 4), T.f32)
    with pytest.raises(GraphError, match="axis"):
        x.softmax(3)
    with pytest.raises(GraphError, match="vectors and matrices"):
        graph.input((2, 2, 2), T.f16)
    with pytest.raises(GraphError, match="no output"):
        graph.compile()
    graph.output(x.relu())
    compiled = graph.compile()
    device = next(iter(krn.devices()))
    ones = krn.tensor(np.ones((8, 4), np.float16), device=device)
    with pytest.raises(GraphError, match="takes 3 inputs"):
        compiled(ones)
    with pytest.raises(GraphError, match="input 1"):
        compiled(ones, ones, ones)
