import numpy as np
import pytest

import krn
from krn import Dispatch, T, configure
from krn.ops.candidates import NoCandidate
from krn.ops.graph import Graph


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    exponentials = np.exp(values - values.max(axis, keepdims=True))
    return exponentials / exponentials.sum(axis, keepdims=True)


def _error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got.astype(np.float64) - want).max() / max(np.abs(want).max(), 1e-9))


def _hosts(*shapes: tuple[int, ...], dtype: type = np.float16) -> list[np.ndarray]:
    rng = np.random.default_rng(sum(map(sum, shapes)))
    return [rng.uniform(-1, 1, shape).astype(dtype) for shape in shapes]


def _run(compiled, tensors, body: str, device) -> tuple | None:
    """The outputs of the compiled graph under the pin `body`, or None where the device has no such body, which refuses
    the pin by name."""
    with configure(dispatch=Dispatch(mode=body)):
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
