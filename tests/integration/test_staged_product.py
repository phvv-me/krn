import ml_dtypes
import numpy as np
import pytest

import krn
from krn import AUTO, Feature, Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.errors import TargetError

TYPES = {"f16": (T.f16, np.float16), "bf16": (T.bf16, ml_dtypes.bfloat16), "f32": (T.f32, np.float32)}


@kernel
def staged(a, b, c, stages: int, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@kernel
def automatic(a, b, c, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step, stages=AUTO):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize(
    ("m", "k", "n", "tile", "step"),
    [(128, 256, 128, 64, 32), (70, 50, 38, 32, 16), (64, 16, 64, 64, 16), (100, 200, 90, 64, 32)],
    ids=["whole", "ragged", "one-step", "ragged-steps"],
)
def test_a_staged_product_matches_its_definition_at_every_stage_count(
    name: str, m: int, k: int, n: int, tile: int, step: int
) -> None:
    """A tiled product whose K loop is staged gives the product of its stored operands at 2, 3 and AUTO stages: over
    whole tiles, ragged edges on every axis, a loop shorter than its stages, and a K that is no multiple of the step.
    A device with no asynchronous copy refuses an explicit count by name and runs AUTO as the plain loop."""
    dtype, host = TYPES[name]
    rng = np.random.default_rng(m + k + n)
    a_host = rng.uniform(-1, 1, (m, k)).astype(host)
    b_host = rng.uniform(-1, 1, (k, n)).astype(host)
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        a, b = krn.tensor(a_host, dtype=dtype, device=device), krn.tensor(b_host, dtype=dtype, device=device)
        c = krn.zeros((m, n), dtype=T.f32, device=device)
        automatic[device](a, b, c, tile, step, launch=launch)
        np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages=AUTO on {device}")
        for stages in (2, 3):
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            if not device.target.has(Feature.ASYNC_COPY):
                with pytest.raises(TargetError, match="ASYNC_COPY"):
                    staged[device](a, b, c, stages, tile, step, launch=launch)
                continue
            staged[device](a, b, c, stages, tile, step, launch=launch)
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages={stages} on {device}")


@kernel
def in_half(a, b, c, stages: int, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks].to(T.f16) @ b[ks, cols].to(T.f16)
    c[rows, cols] = acc


@kernel
def in_half_automatic(a, b, c, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step, stages=AUTO):
        acc += a[rows, ks].to(T.f16) @ b[ks, cols].to(T.f16)
    c[rows, cols] = acc


@kernel
def left_in_half(a, b, c, stages: int, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step, stages=stages):
        acc += a[rows, ks].to(T.f16) @ b[ks, cols]
    c[rows, cols] = acc


STORED = {
    "fp8": (T.f8e4m3fn, ml_dtypes.float8_e4m3fn),
    "f32": (T.f32, np.float32),
    "bf16": (T.bf16, ml_dtypes.bfloat16),
    "f16": (T.f16, np.float16),
}


@pytest.mark.parametrize("name", STORED)
@pytest.mark.parametrize(
    ("m", "k", "n", "tile", "step"),
    [(128, 256, 128, 64, 32), (70, 50, 38, 32, 16), (100, 200, 90, 64, 32)],
    ids=["whole", "ragged", "ragged-steps"],
)
def test_a_staged_product_of_converted_operands_matches_its_definition(
    name: str, m: int, k: int, n: int, tile: int, step: int
) -> None:
    """Operands stored in one type and multiplied in float16 give the product of the converted values at 2, 3 and AUTO
    stages, with both operands converted and with only the left one (its right operand is stored in float16)."""
    dtype, host = STORED[name]
    rng = np.random.default_rng(m + k + n + len(name))
    a_host = rng.uniform(-1, 1, (m, k)).astype(np.float32).astype(host)
    b_host = rng.uniform(-1, 1, (k, n)).astype(np.float32).astype(host)
    a_half = a_host.astype(np.float32).astype(np.float16).astype(np.float64)
    b_half = b_host.astype(np.float32).astype(np.float16).astype(np.float64)
    want = a_half @ b_half
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        a, b = krn.tensor(a_host, dtype=dtype, device=device), krn.tensor(b_host, dtype=dtype, device=device)
        b_stored_half = krn.tensor(b_half.astype(np.float16), device=device)
        c = krn.zeros((m, n), dtype=T.f32, device=device)
        in_half_automatic[device](a, b, c, tile, step, launch=launch)
        np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages=AUTO on {device}")
        if not device.target.has(Feature.ASYNC_COPY):
            continue
        for stages in (2, 3):
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            in_half[device](a, b, c, stages, tile, step, launch=launch)
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages={stages} on {device}")
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            left_in_half[device](a, b_stored_half, c, stages, tile, step, launch=launch)
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"left, {stages} on {device}")


def test_a_staged_product_reads_operands_at_an_offset_and_refuses_stages_that_do_not_fit() -> None:
    """The operands may be views that start anywhere (a run that is not on a 16-byte boundary takes the guarded copy),
    and an explicit count whose stages exceed the block's shared memory is refused by name where AUTO takes fewer."""
    rng = np.random.default_rng(7)
    whole_a = rng.uniform(-1, 1, (131, 100)).astype(np.float16)
    whole_b = rng.uniform(-1, 1, (99, 133)).astype(np.float16)
    a_host, b_host = whole_a[3:, 1:97], whole_b[3:, 5:]
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    for device in krn.devices():
        if not device.target.has(Feature.ASYNC_COPY):
            continue
        a = krn.tensor(np.ascontiguousarray(a_host), device=device)
        b = krn.tensor(np.ascontiguousarray(b_host), device=device)
        c = krn.zeros(want.shape, dtype=T.f32, device=device)
        staged[device](a, b, c, 3, 64, 32, launch=Tiles(want.shape, (64, 64)))
        np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=str(device))
        big = krn.zeros((256, 256), dtype=T.f16, device=device)
        out = krn.zeros((256, 256), dtype=T.f32, device=device)
        with pytest.raises(TargetError, match="stages=64"):
            staged[device](big, big, out, 64, 128, 128, launch=Tiles((256, 256), (128, 128)))
        automatic[device](big, big, out, 128, 128, launch=Tiles((256, 256), (128, 128)))
        assert not out.numpy().any(), device
