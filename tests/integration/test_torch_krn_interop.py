"""krn kernels and torch on one memory, checked on every device `krn.devices()` lists with torch 2.15 installed.

A krn kernel's output is consumed by a torch operator of the adapter, and a torch tensor is read and written by krn
kernels through zero-copy imports on the Apple GPU. The stream order is the one the host gives: a torch write lands
before a launch that follows it, a kernel's write reaches torch once `sync` returns, and torch does not write a buffer
that a launch may still read until that launch has settled. Each import's permission record is checked as the kernel
sees it."""

import mmap

import numpy as np
import pytest

import krn
from tests.helpers.dlpack import import_dlpack

torch = pytest.importorskip("torch")  # a named skip where torch is absent, such as the card environments

from krn import Items, Vector, items, kernel  # noqa: E402
from krn import types as T  # noqa: E402
from krn.lib import torch_ops  # noqa: E402 - imports torch, so it follows the named skip above
from krn.runtime.metal_backend import AppleGPUDevice  # noqa: E402

PAGE = mmap.PAGESIZE
ELEMENTS = PAGE // 4


def affine(x: torch.Tensor, y: torch.Tensor, a: float) -> torch.Tensor:
    return a * x + y


OP_AFFINE = torch_ops.register("krn_interop_affine", affine)


@kernel
def square_into(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * x[i]


@kernel
def double_in_place(x: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        x[i] = x[i] * 2.0


def normal_values(seed: int, n: int) -> np.ndarray:
    """Magnitudes from 0.5 to 2 with random signs: normal floats, so no device flushes them to zero."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.5, 2.0, n) * rng.choice([-1.0, 1.0], n)).astype(np.float32)


def aligned_torch(values: np.ndarray) -> tuple[mmap.mmap, torch.Tensor]:
    """A torch tensor over a whole page of memory that Metal can share, filled with `values`."""
    mapping = mmap.mmap(-1, PAGE)
    producer = torch.frombuffer(mapping, dtype=torch.float32)
    producer[: values.size] = torch.from_numpy(values)
    return mapping, producer


def test_a_krn_output_is_consumed_by_a_torch_operator_of_the_adapter_on_every_device() -> None:
    values = normal_values(71, 1000)
    for device in krn.devices():
        x = krn.tensor(values, device=device)
        out = krn.tensor(np.zeros(values.size, np.float32), device=device)
        square_into[device](x, out, launch=Items(values.size))
        device.sync()
        settled = out.numpy().copy()  # a host copy of the kernel's writes, taken once they have settled
        produced = torch.from_numpy(settled)
        result = OP_AFFINE(produced, produced, 0.5)
        np.testing.assert_array_equal(result.numpy(), (0.5 * values * values + values * values).astype(np.float32))


def test_a_torch_tensor_is_read_by_a_krn_kernel_in_stream_order_on_the_apple_gpu() -> None:
    device = krn.device()
    if not isinstance(device, AppleGPUDevice):
        pytest.skip("the zero-copy torch import is the Apple GPU's; this host's default device is not")
    values = normal_values(73, ELEMENTS)
    mapping, producer = aligned_torch(values)
    producer.mul_(1.5)  # torch's CPU write lands before the launch that follows it
    expected = (1.5 * values).astype(np.float32)
    imported = import_dlpack(producer, T.f32)
    out = krn.tensor(np.zeros(ELEMENTS, np.float32), device=device)
    square_into[device](imported, out, launch=Items(ELEMENTS))
    device.sync()  # the read has settled: torch may write the buffer again
    np.testing.assert_array_equal(out.numpy(), expected * expected)
    producer.mul_(2.0)  # the mutation waits for the settled read, and the next read sees it
    imported_again = import_dlpack(producer, T.f32)
    square_into[device](imported_again, out, launch=Items(ELEMENTS))
    device.sync()
    np.testing.assert_array_equal(out.numpy(), (2.0 * expected) * (2.0 * expected))
    del mapping


def test_a_krn_store_into_a_torch_buffer_is_consumed_by_a_torch_operator_after_sync() -> None:
    device = krn.device()
    if not isinstance(device, AppleGPUDevice):
        pytest.skip("the zero-copy torch import is the Apple GPU's; this host's default device is not")
    values = normal_values(79, ELEMENTS)
    mapping, producer = aligned_torch(values)
    imported = import_dlpack(producer, T.f32, write=True)
    double_in_place[device](imported, launch=Items(ELEMENTS))
    device.sync()  # the store has landed in the producer's memory once the device has settled
    result = OP_AFFINE(producer, producer, 0.0)  # a torch operator reads the kernel's store: 0 * x + x is x
    np.testing.assert_array_equal(result.numpy(), (2.0 * values).astype(np.float32))
    del mapping
