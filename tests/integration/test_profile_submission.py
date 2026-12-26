"""Pair submission and completion for real launches."""

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

import krn
from krn.la.sparse import csr
from krn.profile import Feature, Profiler, benchmark, latency, profile_call, profile_stages, steady

from .test_trace import add_pair


def check_batch(sample, count):
    assert sample.runs == len(sample.submit_us) == len(sample.drain_us) == count
    assert min(sample.submit_us) > 0 and min(sample.drain_us) >= 0
    np.testing.assert_allclose(np.add(sample.submit_us, sample.drain_us), sample.samples)


def test_submission_and_drain_share_each_batch(device):
    data = np.arange(257, dtype=np.float32)
    source = krn.tensor(data, device=device)
    out = krn.empty_like(source, device=device)

    def launch():
        add_pair(source, source, out)

    check_batch(steady(launch, calls=8, batches=3, sync=device.sync), 3)
    result = latency(launch, iters=2, gap=0.001, sync=device.sync)
    check_batch(result.hot, 2)
    check_batch(result.cold, 2)
    assert not benchmark(launch, iters=2).drain_us
    np.testing.assert_array_equal(out.numpy(), data * 2)


def test_layer_timings_require_one_matching_replay(device):
    matrix = csr(device, np.eye(64, dtype=np.float32))
    data = np.arange(64 * 8, dtype=np.float32).reshape(64, 8)
    right = krn.tensor(data, device=device)
    with krn.configure(dispatch=krn.Dispatch(mode="ours")):
        single = profile_call(lambda: matrix @ right, device=device, calls=8, batches=3)
        pair = profile_call(lambda: (matrix @ right, matrix @ right), device=device, calls=8, batches=3)
        np.testing.assert_array_equal((matrix @ right).numpy(), data)
    assert pair.ladder is None
    if device.target.vendor in ("apple", "nv"):
        check_layers(single)


def check_layers(single):
    assert single.ladder is not None
    layers = {rung.name: rung for rung in single.ladder.rungs}
    assert {"make", "queue", "allocate", "replay"} <= layers.keys()
    check_batch(layers["make"].sample, 3)
    return layers


@pytest.mark.hardware
@pytest.mark.parametrize("width", [64, 128])
def test_layer_allocations_match_replayed_workspace(device, width):
    data = np.zeros((528, 2 * width), dtype=np.float32)
    data[:, :width] = 1
    rows = csr(device, data)

    def product():
        return krn.la.syrk(rows)

    with device:
        for _ in range(80):
            product()
        with krn.trace() as run:
            first = product()
        report = profile_call(product, device=device, calls=8, batches=3)
        result = product()
    np.testing.assert_array_equal(first.numpy(), width)
    np.testing.assert_array_equal(result.numpy(), width)
    replay = run.select(krn.Watch(kind="replay", binding="workspace"))
    if device.target.vendor == "nv" or (device.target.vendor == "apple" and width == 64):
        assert replay.events
    if replay.events:
        decision = run.decision("syrk")
        size = dict(decision.parameters)["workspace_bytes"]
        assert isinstance(size, int) and size > 0
        assert tuple(e.name for e in replay.events) == decision.bodies
        layers = check_layers(report)
        assert layers["make"].workspace_bytes == layers["allocate"].workspace_bytes == size


@pytest.mark.hardware
def test_current_gpu_drives_stage_timing_and_native_capture(device):
    data = np.arange(257, dtype=np.float32)
    source = krn.tensor(data, device=device)
    result = krn.empty_like(source, device=device)

    def add():
        add_pair(source, source, result)

    with device:
        stages = profile_stages({"add": add}, iters=3)
        check_batch(stages.samples[0], 3)
        with pytest.raises(ValueError, match="device_index"):
            Profiler.capture(add, device=device, device_index=0)
        call = profile_call(add, calls=2, batches=2)
        with krn.trace("automatic", profile="auto") as run:
            current = Profiler.current()
            assert current is not None and current.device is device
            add()
        profile = run.profile
        assert profile is not None and profile.hardware_id == device.adapter.token
        assert profile.arch_key == device.target.arch
        assert (profile.summaries[-1].stream_ms is not None) == device.launch_stream().device_timing
        if profile.activity_gap:
            assert not profile.kernels and profile.kernel_ns is None
            assert call.activity_gap == profile.activity_gap and not call.kernels
            assert call.device_us is call.traced_us is None
            assert (call.stream_us is not None) == device.launch_stream().device_timing
            assert call.activity_gap in call.lines()
        else:
            assert len(profile.for_call(run).kernels) == 1
            assert call.kernels and call.device_us is not None
            with Profiler(device, features=Feature.SPANS | Feature.ACTIVITY):
                _, captured = Profiler.capture(add)
                assert len(captured.kernels) == 1
                with pytest.raises(RuntimeError, match="device index"):
                    Profiler.capture(add, device_index=(device.ordinal or 0) + 1)
    np.testing.assert_array_equal(result.numpy(), data * 2)


@pytest.mark.hardware
def test_gpu_trace_profiles_current_stream_and_reuses_scope(device):
    data = np.eye(32, dtype=np.float32)
    values = krn.tensor(data, device=device)
    matrix = csr(device, data)
    with device, krn.trace() as outer:
        assert krn.Trace.current() is outer and outer.last is None
        with krn.trace("layer", profile=True) as run:
            result = matrix @ values
            assert krn.Trace.current() is run and run.last is outer.last
        assert krn.Trace.current() is outer
    np.testing.assert_array_equal(result.numpy(), data)
    assert krn.Trace.current() is None and outer.profile is None
    choice = run.decision("spmm", kind="selection")
    legacy = json.dumps(asdict(choice), sort_keys=True, separators=(",", ":")).encode()
    assert choice.schedule_id == "krn-v1-" + hashlib.sha256(legacy).hexdigest()
    assert run.profile is not None and run.profile.arch_key == device.target.arch
    assert run.profile.hardware_id == device.adapter.token and not run.profile.kernels
    assert [s.name for s in run.profile.summaries][-3:] == ["layer.submit", "layer.wait", "layer"]
    assert (run.profile.summaries[-1].stream_ms is not None) == device.launch_stream().device_timing
    assert ("Stream intervals" in run.profile.report()) == device.launch_stream().device_timing
    assert not run.work().kernels


@pytest.mark.hardware
def test_bounded_trace_shares_live_gpu_history_and_session(device):
    data = np.eye(16, dtype=np.float32)
    matrix = csr(device, data)
    values = krn.tensor(data, device=device)
    watch = krn.Watch(kind="selection")
    with device, krn.trace(profile=True) as full:
        owner = Profiler.current()
        assert owner is not None and owner.device is device
        with krn.trace(profile="auto"):
            assert Profiler.current() is owner
        with pytest.raises(RuntimeError, match="outer profiler"), krn.trace(profile=Feature.ACTIVITY):
            pytest.fail("a nested trace cannot change the collector")
        with krn.trace("projects", limit=2, where=watch, profile=Feature.SPANS) as recent:
            assert Profiler.current() is owner
            for _ in range(3):
                result = matrix @ values
            assert krn.Trace.current() is recent
            assert recent.recorder is not None and recent.last is recent.recorder.events[-1]
            assert recent.recorder.describe() in krn.debug.snapshot().objects
    assert Profiler.current() is None and krn.Trace.current() is None
    decisions = list(full.select(watch).events)
    assert len(decisions) == 3 and recent.events[:] == decisions[1:]
    assert all(a is b for a, b in zip(recent.events, decisions[1:], strict=True))
    np.testing.assert_array_equal(result.numpy(), data)
