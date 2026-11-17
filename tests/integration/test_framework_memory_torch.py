"""The framework-memory clauses that torch 2.15 can check on the Mac, without the allocator: the stream of an MPS
tensor, the device an import lands on, the copy routes, the ownership of a zero-copy import, and the permission record
each import keeps.

An import is read-only unless `write=True`: a kernel that stores to it is refused by name before the launch, and the
producer's bytes are not changed. `copy=True` lets Metal take a read-only snapshot where it cannot share the memory, and
a snapshot never takes a write, since the copy would not carry it back. The stream clause is checked as the order the
host gives: torch's CPU writes land before a launch that follows them, and a krn write lands in the producer once `sync`
returns. The allocator clause waits for runtime's allocator item."""

import gc
import mmap

import numpy as np
import pytest

import krn
from tests.helpers.dlpack import import_dlpack

torch = pytest.importorskip("torch")  # a named skip where torch is absent, such as the card environments

from krn import Items, Vector, items, kernel  # noqa: E402
from krn import types as T  # noqa: E402
from krn._devices.allocation import Provider, Route  # noqa: E402
from krn.errors import OwnershipError, TargetError  # noqa: E402
from krn.runtime.api import Device  # noqa: E402
from krn.runtime.metal_backend import AppleGPUDevice  # noqa: E402

PAGE = mmap.PAGESIZE
ELEMENTS = PAGE // 4


@kernel
def scale(x: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        x[i] = x[i] * 2.0


@kernel
def copy_into(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]


def _whole_pages() -> tuple[mmap.mmap, torch.Tensor]:
    mapping = mmap.mmap(-1, PAGE)
    return mapping, torch.frombuffer(mapping, dtype=torch.float32)


def _apple() -> Device:
    device = krn.device()
    if not isinstance(device, AppleGPUDevice):
        pytest.skip("the zero-copy route and the permission record are the Apple GPU's, and this default device is not")
    return device


def test_an_aligned_cpu_tensor_imports_zero_copy_onto_the_default_device_and_outlives_its_producer() -> None:
    device = _apple()
    mapping, producer = _whole_pages()
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32)
    imported = import_dlpack(producer, T.f32)
    assert imported.device.target == device.target, "a host array lands on the default device"
    assert imported.permission.borrowed and not imported.permission.write, "a read-only borrow of the producer's bytes"
    assert imported.allocation.provider is Provider.IMPORTED and imported.allocation.producer == "Tensor"
    with pytest.raises(OwnershipError, match="exporter's deleter"):
        imported.allocation.require_pool(device.token, instead="free the producer instead")
    producer[0] = 99.0  # the producer's later write is visible through the import: one memory, no copy
    assert imported.numpy()[0] == 99.0
    del producer
    gc.collect()
    assert imported.numpy()[1] == 1.0, "the import keeps the memory alive after its producer name is gone"
    del mapping


def test_a_read_only_import_refuses_a_kernel_store_by_name_and_leaves_the_producer_unchanged() -> None:
    device = _apple()
    mapping, producer = _whole_pages()
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32)
    before = producer.numpy().copy()
    imported = import_dlpack(producer, T.f32)
    with pytest.raises(TargetError, match="does not permit writes") as refused:
        scale[device](imported, launch=Items(ELEMENTS))
    assert "write=True" in str(refused.value), str(refused.value)
    np.testing.assert_array_equal(producer.numpy(), before)
    del mapping


def test_a_read_only_import_is_read_exactly_by_a_kernel() -> None:
    device = _apple()
    mapping, producer = _whole_pages()
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32) * 0.5
    imported = import_dlpack(producer, T.f32)
    out = krn.tensor(np.zeros(ELEMENTS, np.float32), device=device)
    copy_into[device](imported, out, launch=Items(ELEMENTS))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), producer.numpy())
    del mapping


def test_a_write_import_stores_into_the_producer_once_the_launch_has_settled() -> None:
    device = _apple()
    mapping, producer = _whole_pages()
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32)
    producer.add_(1.0)  # torch's CPU write lands before the launch that follows it: the stream order the host gives
    expected = 2.0 * producer.numpy().copy()
    imported = import_dlpack(producer, T.f32, write=True)
    assert imported.permission.write and imported.permission.borrowed
    scale[device](imported, launch=Items(ELEMENTS))
    device.sync()  # a torch read before this sync would race the launch, so the check waits for it
    np.testing.assert_array_equal(producer.numpy(), expected)
    del mapping


def test_an_unaligned_import_is_refused_by_name_and_a_read_only_snapshot_is_taken_only_when_copy_is_granted() -> None:
    device = _apple()
    mapping = mmap.mmap(-1, 2 * PAGE)
    full = torch.frombuffer(mapping, dtype=torch.float32)
    producer = full[1 : ELEMENTS + 1]  # one page of values, starting four bytes into a page: not page aligned
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32)
    with pytest.raises(TargetError, match="whole pages") as refused:
        import_dlpack(producer, T.f32)
    assert "copy=True" in str(refused.value), str(refused.value)
    snapshot = import_dlpack(producer, T.f32, copy=True)
    assert not snapshot.permission.borrowed and not snapshot.permission.write and snapshot.permission.copy
    assert snapshot.allocation.provider is Provider.POOL, "a snapshot is krn's own memory, which krn may free"
    snapshot.allocation.require_pool(device.token, instead="none")
    expected = producer.numpy().copy()
    producer[:] = 0.0  # the producer changes after the snapshot: the snapshot keeps the values it took
    out = krn.tensor(np.zeros(ELEMENTS, np.float32), device=device)
    copy_into[device](snapshot, out, launch=Items(ELEMENTS))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), expected)
    del mapping


def test_a_snapshot_never_takes_a_write_and_the_refusal_says_how_to_share_the_memory() -> None:
    _apple()
    mapping = mmap.mmap(-1, 2 * PAGE)
    producer = torch.frombuffer(mapping, dtype=torch.float32)[1 : ELEMENTS + 1]
    with pytest.raises(TargetError, match="writable") as refused:
        import_dlpack(producer, T.f32, write=True, copy=True)
    assert "write the copy" in str(refused.value), str(refused.value)
    del mapping


def test_a_strided_import_is_refused_unless_a_read_only_snapshot_is_granted() -> None:
    device = _apple()
    mapping = mmap.mmap(-1, PAGE)
    full = torch.frombuffer(mapping, dtype=torch.float32)
    full[:] = torch.arange(full.numel(), dtype=torch.float32)
    producer = full[::2]  # every other element: a strided view, not a dense one
    with pytest.raises(TargetError, match="strided"):
        import_dlpack(producer, T.f32)
    snapshot = import_dlpack(producer, T.f32, copy=True)
    out = krn.tensor(np.zeros(producer.numel(), np.float32), device=device)
    copy_into[device](snapshot, out, launch=Items(producer.numel()))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), producer.numpy())
    del mapping


def test_an_mps_tensor_is_refused_by_name_and_the_synchronised_copy_route_round_trips() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("the MPS refusal needs the MPS device that torch 2.15 has on the Mac")
    producer = torch.arange(8, dtype=torch.float32, device="mps")
    with pytest.raises(TargetError, match=r"torch\.mps\.synchronize"):
        krn.tensor(producer, dtype=T.f32)
    torch.mps.synchronize()  # the stream clause: the producer's queued writes are done before krn reads the bytes
    copied = krn.tensor(producer.cpu().numpy(), device=krn.device())
    np.testing.assert_array_equal(copied.numpy(), np.arange(8, dtype=np.float32))


def test_the_numpy_copy_route_round_trips_a_torch_cpu_tensor_exactly_including_nan_payloads() -> None:
    bits = np.array([0x7FC00001, 0xFFC00002, 0x80000000, 0x7F800000, 0x3F800000], np.uint32)
    producer = torch.from_numpy(bits.view(np.float32).copy())
    copied = krn.tensor(producer.numpy(), device=krn.device())
    np.testing.assert_array_equal(copied.numpy().view(np.uint32), bits)
    returned = torch.from_numpy(copied.numpy().copy())
    assert torch.equal(returned.view(torch.int32), torch.from_numpy(bits.view(np.int32).copy()))


def test_krn_asarray_views_a_torch_cpu_tensor_through_dlpack_and_records_the_route() -> None:
    producer = torch.arange(6, dtype=torch.float32)
    tensor = krn.asarray(producer)  # the view form: krn.tensor copies by default, as torch.tensor does
    np.testing.assert_array_equal(tensor.numpy(), producer.numpy())
    expected = Route.DLPACK if isinstance(krn.device(), AppleGPUDevice) else Route.VIEW  # Metal shares whole pages only
    assert tensor.allocation.route is expected, tensor.allocation.route
