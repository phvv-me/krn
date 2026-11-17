"""Dense Python set and dict oracles through the public `Set` and `Map`, on every device `krn.devices()` lists, and the
host edges of both: capacities, load factors, dtypes and the errors each one names."""

from collections.abc import Iterator

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import krn
from krn import host
from krn.collections import CapacityError, Inserted, Map, Set
from krn.errors import TargetError
from krn.types import u1, u32

CASES = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def each_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[host.Device]:
    """Each device `krn.devices()` lists, made the current device in turn, which `Set` and `Map` build on."""
    for target in krn.devices():
        monkeypatch.setattr(host.Device, "current", classmethod(lambda _cls, target=target: target))
        yield target


@pytest.mark.parametrize("dtype", [np.uint32, np.int32])
@CASES
@given(st.lists(st.integers(-100, 100), max_size=20))
def test_host(monkeypatch: pytest.MonkeyPatch, dtype: type[np.uint32] | type[np.int32], data: list[int]) -> None:
    for device in each_device(monkeypatch):
        check_set_and_map(device, dtype, data)


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
def test_64_bit_keys_run_or_are_refused_by_name(
    monkeypatch: pytest.MonkeyPatch, dtype: type[np.uint64] | type[np.int64]
) -> None:
    for device in each_device(monkeypatch):
        try:
            check_set_and_map(device, dtype, [-(2**40), 2**40])
        except TargetError as error:
            assert "64-bit atomics" in str(error) and "Instead" in str(error), str(error)


def check_set_and_map(
    device: host.Device, dtype: type[np.uint32] | type[np.uint64] | type[np.int32] | type[np.int64], data: list[int]
) -> None:
    signed = np.dtype(dtype).kind == "i"
    keys = np.array([0, -1 if signed else np.iinfo(dtype).max, *(x if signed else abs(x) for x in data)], dtype)
    batch = krn.tensor(keys, device=device)
    table = Set(32)
    assert len(table) == 0
    assert table.keys().shape == (0,)
    report = table.add(batch)
    report.check()
    assert report.inserted == len(set(keys.tolist()))
    assert report.existing == len(keys) - report.inserted
    assert len(table) == report.inserted
    assert set(table.keys().numpy().tolist()) == set(keys.tolist())
    contains = table.contains(batch)
    table._read(contains)
    assert contains.numpy().all()
    mapping = Map(32)
    assert mapping.items()[0].shape == (0,)
    values = krn.tensor(np.arange(len(keys), dtype=dtype), device=device)
    assert mapping.update(batch, values) == report
    replacements = krn.tensor(np.arange(len(keys), dtype=dtype) + 7, device=device)
    assert mapping.update(batch, replacements).existing == len(keys)
    expected = dict(zip(keys.tolist(), replacements.numpy().tolist(), strict=True))
    actual_keys, actual_values = mapping.items()
    assert set(zip(actual_keys.numpy().tolist(), actual_values.numpy().tolist(), strict=True)) == set(expected.items())
    result = mapping.get(batch, u32(99))
    assert mapping._read(result).tolist() == [expected[int(k)] for k in keys]


def test_host_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    for device in each_device(monkeypatch):
        check_edges(device)


def check_edges(device: host.Device) -> None:
    keys = krn.tensor(np.arange(4, dtype=np.uint32), device=device)
    loaded = Set(4)
    assert loaded.add(keys).inserted == 4
    assert len(loaded) / loaded.slot_count == 0.5
    table = Set(1, load_factor=0.5)
    report = table.add(keys)
    assert report == Inserted(inserted=2, existing=0, failed=2)
    with pytest.raises(CapacityError):
        report.check()
    overflow = Map(1)
    with pytest.raises(CapacityError):
        overflow.update(keys, keys).check()
    assert not table._read(table.contains(krn.tensor(np.array([99], np.uint32), device=device)))[0]
    mapping = Map(2)
    missing = mapping.get(keys, u32(7))
    assert mapping._read(missing).tolist() == [7] * 4
    empty = krn.tensor(np.empty(0, np.uint32), device=device)
    assert Set(0).add(empty) == Inserted(inserted=0, existing=0, failed=0)
    with pytest.raises(TypeError):
        table.add(krn.tensor(np.array([1], np.uint64), device=device))
    with pytest.raises(TypeError):
        Set(1).add(krn.tensor(np.array([1], np.uint16), device=device))
    with pytest.raises(ValueError):
        mapping.update(keys, empty)
    mapping.update(keys, keys)
    with pytest.raises(TypeError):
        mapping.update(keys, krn.tensor(np.arange(4, dtype=np.uint64), device=device))
    with pytest.raises(TypeError):
        mapping.update(keys, krn.tensor(np.arange(4, dtype=np.float32), device=device))
    with pytest.raises(TypeError):
        Set(1).add(krn.tensor(np.zeros((1, 1), np.uint32), device=device))
    mask = krn.tensor(np.zeros(1, np.bool_), device=device)
    assert mask.dtype is u1
    assert not mask.numpy()[0]
