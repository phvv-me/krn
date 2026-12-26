import json
from functools import partial

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T


@kernel
def positive_only(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        assert x[i] > 0.0
        out[i] = 1.0 / x[i]


@kernel
def reciprocal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = 1.0 / x[i]


def buffers(device):
    x = krn.tensor(np.ones(8, np.float32), device=device)
    return x, krn.zeros(8, dtype=T.f32, device=device), Items(8)


def test_source_map_finds_guard_and_compares_plans(device):
    x, out, launch = buffers(device)
    plan = positive_only.explain(x, out, launch=launch)
    checked, plain = plan.source_map, reciprocal.explain(x, out, launch=launch).source_map
    assert checked is not None and plain is not None
    check_guard_site(checked)
    assert checked.diff(plain)["raise"] == (1, 0)
    assert plain.ranked("raise") == ()
    assert json.loads(json.dumps(plan.to_json()))["source_map"]
    np.testing.assert_array_equal(out.numpy(), 0)


def check_guard_site(checked):
    (site,) = checked.ranked("raise")
    assert site.span is not None and site.span.file.endswith("test_debugging.py")
    assert site.expression == "assert x[i] > 0.0"
    assert site.count("raise") == 1


@pytest.mark.hardware
def test_bounded_dispatch_history_across_calls_and_blocks():
    """A shared callback keeps only matching decisions across independent scopes."""
    for device in krn.devices():
        history = record_products(device)
        check_recorded_snapshot(history)


def record_products(device):
    history = krn.debug.Recorder("products", limit=2)
    record = partial(history.trace, where=krn.Watch(kind="selection"))

    @record("project")
    def project(x):
        return x @ x

    with krn.configure(dispatch=krn.Dispatch(mode="ours")), krn.trace() as full:
        x = krn.tensor(np.eye(16, dtype=np.float32), device=device)
        for _ in range(3):
            np.testing.assert_array_equal(project(x).numpy(), np.eye(16))
        previous = history.events
        with record("block") as block:
            np.testing.assert_array_equal((x @ x).numpy(), np.eye(16))
    assert block is history
    decisions = full.select(krn.Watch(kind="selection")).events
    assert len(decisions) == 4 and previous == tuple(decisions[1:3])
    assert history.events == tuple(decisions[2:])
    return history


def check_recorded_snapshot(history):
    snapshot = krn.debug.Snapshot.from_json(krn.debug.snapshot().to_json())
    details = history.describe()
    assert details in snapshot.objects
    events = details["events"]
    assert isinstance(events, list) and len(events) == 2
    for event, label in zip(events, ("project", "block"), strict=True):
        assert isinstance(event, dict)
        assert event["operation"] == "matmul" and event["implementation"]
        assert event["schedule_id"] and event["invocation_id"]
        path = event["path"]
        assert isinstance(path, list) and isinstance(path[0], list) and path[0][0] == label
