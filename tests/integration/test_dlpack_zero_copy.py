"""`krn.from_dlpack` against torch: a page-aligned, contiguous, writable CPU tensor shares its memory with the default
Apple GPU, so the producer's later writes show through and the producer outlives its own name; every other producer
(an unaligned or strided span, another dtype, an MPS tensor) is refused by name with the copy route to take instead."""

import gc
import mmap

import pytest

import krn
from krn import types as T
from krn.errors import TargetError
from tests.helpers.dlpack import import_dlpack

torch = pytest.importorskip("torch")  # a host without torch skips this module with the reason, never a pass
AppleGPUDevice = pytest.importorskip("krn.runtime.metal_backend").AppleGPUDevice  # needs the Metal framework

PAGE = mmap.PAGESIZE
ELEMENTS = PAGE // 4


def _whole_pages() -> tuple[mmap.mmap, torch.Tensor]:
    """A torch tensor over one anonymous, page-aligned page of memory; the mapping is returned so it lives on."""
    mapping = mmap.mmap(-1, PAGE)
    return mapping, torch.frombuffer(mapping, dtype=torch.float32)


@pytest.mark.hardware
def test_a_page_aligned_cpu_tensor_shares_memory_with_the_apple_gpu_and_outlives_its_name() -> None:
    device = krn.device()
    if not isinstance(device, AppleGPUDevice):
        pytest.skip("the zero-copy route is the Apple GPU's; other devices refuse it, which the next cases cover")
    mapping, producer = _whole_pages()
    producer[:] = torch.arange(ELEMENTS, dtype=torch.float32)
    imported = import_dlpack(producer, T.f32)
    assert isinstance(imported, krn.Tensor)
    producer[0] = 99.0
    assert imported.numpy()[0] == 99.0
    del producer
    gc.collect()
    assert imported.numpy()[1] == 1.0
    del mapping


@pytest.mark.hardware
def test_an_unaligned_cpu_tensor_is_refused_by_name_with_the_copy_route() -> None:
    with pytest.raises(TargetError, match="whole pages") as refused:
        import_dlpack(torch.arange(8, dtype=torch.float32), T.f32)
    assert "krn.tensor(x)" in str(refused.value), str(refused.value)


@pytest.mark.hardware
def test_a_strided_view_is_refused_by_name() -> None:
    _, producer = _whole_pages()
    with pytest.raises(TargetError, match="strided"):
        import_dlpack(producer[::2], T.f32)


@pytest.mark.hardware
def test_an_array_of_another_dtype_is_refused_by_name() -> None:
    _, producer = _whole_pages()
    with pytest.raises(TargetError, match="dtype"):
        import_dlpack(producer, T.i32)


@pytest.mark.hardware
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="this host has no MPS device to export from")
def test_an_mps_tensor_is_refused_by_name_with_the_sync_route() -> None:
    producer = torch.arange(8, dtype=torch.float32, device="mps")
    with pytest.raises(TargetError, match=r"torch\.mps\.synchronize") as refused:
        krn.tensor(producer, dtype=T.f32)
    assert "krn.tensor(x" in str(refused.value), str(refused.value)
