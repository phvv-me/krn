"""Trace ordinary launches, dispatch and replay on every available device."""

import sys
import weakref
from dataclasses import dataclass

import numpy as np
import pytest

import krn
from krn import Matrix, T, Vector, items, kernel


@kernel
def add_pair(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


@kernel
def transpose_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(x):
        out[j, i] = x[i, j]


@pytest.mark.hardware
def test_trace_four_operations_and_repeated_calls():
    rng = np.random.default_rng(101)
    for device in krn.devices():
        a, b = rng.random((2, 101), dtype=np.float32)
        matrix = rng.random((7, 33), dtype=np.float32)
        x, y, rows = [krn.tensor(data, device=device) for data in (a, b, matrix)]
        out = krn.empty_like(x, device=device)
        transposed = krn.empty((33, 7), dtype=krn.T.f32, device=device)
        seen = []

        @krn.trace("probabilities", on_event=seen.append)
        def probabilities(values):
            return krn.nn.softmax(values)

        @krn.trace("step")
        def step(values, vector):
            return probabilities(values), vector.cumsum(axis=0)

        with krn.trace() as scope:
            add_pair(x, y, out)
            transpose_rows(rows, transposed)
            for _ in range(6):
                weights, prefix = step(rows, x)
            bound = add_pair.bind(y, y, out)
            np.testing.assert_array_equal(out.numpy(), a + b)
            bound()
        np.testing.assert_array_equal(out.numpy(), b + b)
        np.testing.assert_array_equal(transposed.numpy(), matrix.T)
        np.testing.assert_allclose(prefix.numpy(), np.cumsum(a, dtype=np.float64), rtol=2e-5)
        expected = np.exp(matrix.astype(np.float64))
        np.testing.assert_allclose(weights.numpy(), expected / expected.sum(axis=1, keepdims=True), rtol=2e-5)
        assert seen == [event for call in scope.calls("probabilities") for event in call.events]


def projections():
    @dataclass(frozen=True)
    class Projection:
        label: str

        @krn.Trace.method(lambda self: self.label)
        def __call__(self, x, *, weight):
            return weight @ x

    class ValueProjection(Projection):
        def __init__(self):
            super().__init__("value")

    return Projection("query"), ValueProjection()


@pytest.mark.hardware
def test_instance_watch_stops_only_on_changed_projection():
    """Select one inherited method by receiver and stop on its second shape."""
    for device in krn.devices():
        query, value = projections()
        receiver = weakref.ref(value)
        check_instance_watch(device, query, value)
        del value
        assert receiver() is None


def check_instance_watch(device, query, value):
    stops = []
    x, y = [krn.tensor(np.eye(n, dtype=np.float32), device=device) for n in (13, 22)]
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        with krn.trace("step") as first:
            value(x, weight=x)
            query(x, weight=x)
        watch = krn.Watch.within("step", "value") & krn.Watch.caller(value.__call__)
        baseline = first.select(watch).decision(kind="selection")
        changed = watch & krn.Watch(changed_from=baseline, kind="selection")
        with pytest.MonkeyPatch.context() as python, krn.trace("step", break_when=changed):
            python.setattr(sys, "breakpointhook", lambda: stops.append("value"))
            query(y, weight=y)
            result = value(y, weight=y)
    np.testing.assert_array_equal(result.numpy(), np.eye(22))
    assert stops == ["value"]
