import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Feature, Tiles, block, kernel, pipelined, zeros
from krn import types as T
from krn.compiler.dtypes import as_dtype
from krn.errors import TargetError
from krn.facts.opacity import opaque_for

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
    for ks in pipelined(a.shape[1], step):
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
    """A tiled product whose K loop is staged gives the product of its stored operands at 2 and 3 stages and with the
    count left to the compiler: over whole tiles, ragged edges on every axis, a loop shorter than its stages, and a K
    that is no multiple of the step. A device with no asynchronous copy takes 2 stages as a ring that plain loads fill
    through registers, and refuses a larger written count by name."""
    dtype, host = TYPES[name]
    rng = np.random.default_rng(m + k + n)
    a_host = rng.uniform(-1, 1, (m, k)).astype(host)
    b_host = rng.uniform(-1, 1, (k, n)).astype(host)
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        with device:
            a, b = krn.tensor(a_host, dtype=dtype, device=device), krn.tensor(b_host, dtype=dtype, device=device)
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            automatic(a, b, c, tile, step, launch=launch)
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages left out on {device}")
            for stages in (2, 3):
                c = krn.zeros((m, n), dtype=T.f32, device=device)
                if stages > 2 and not device.target.has(Feature.ASYNC_COPY):
                    with pytest.raises(TargetError, match="ASYNC_COPY"):
                        staged(a, b, c, stages, tile, step, launch=launch)
                    continue
                # a ring of registers holds two slots of each operand: 32 KB has no room for float32 at a step of 32
                ahead = step if device.target.has(Feature.ASYNC_COPY) else min(step, 16)
                staged(a, b, c, stages, tile, ahead, launch=launch)
                np.testing.assert_allclose(
                    c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages={stages} on {device}"
                )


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
    for ks in pipelined(a.shape[1], step):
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
    """Operands stored in one type and multiplied in float16 give the product of the converted values at 2 and 3 stages
    and with the count left to the compiler, with both operands converted and with only the left one (its right
    operand is stored in float16)."""
    dtype, host = STORED[name]
    rng = np.random.default_rng(m + k + n + len(name))
    a_host = rng.uniform(-1, 1, (m, k)).astype(np.float32).astype(host)
    b_host = rng.uniform(-1, 1, (k, n)).astype(np.float32).astype(host)
    a_half = a_host.astype(np.float32).astype(np.float16).astype(np.float64)
    b_half = b_host.astype(np.float32).astype(np.float16).astype(np.float64)
    want = a_half @ b_half
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        with device:
            a, b = krn.tensor(a_host, dtype=dtype, device=device), krn.tensor(b_host, dtype=dtype, device=device)
            b_stored_half = krn.tensor(b_half.astype(np.float16), device=device)
            c = krn.zeros((m, n), dtype=T.f32, device=device)
            in_half_automatic(a, b, c, tile, step, launch=launch)
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages left out on {device}")
            for stages in (2, 3) if device.target.has(Feature.ASYNC_COPY) else (2,):
                c = krn.zeros((m, n), dtype=T.f32, device=device)
                in_half(a, b, c, stages, tile, step, launch=launch)
                np.testing.assert_allclose(
                    c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"stages={stages} on {device}"
                )
                c = krn.zeros((m, n), dtype=T.f32, device=device)
                left_in_half(a, b_stored_half, c, stages, tile, step, launch=launch)
                np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=f"left, {stages} on {device}")


NARROW = {
    "fp8-e4m3": T.f8e4m3fn,
    "fp8-e5m2": T.f8e5m2,
    "fp8-e3m4": T.f8e3m4,
    "fp6": T.f6e2m3,
    "fp4": T.f4e2m1,
    "fp4-packed": T.f4e2m1x2,
}


@pytest.mark.parametrize("name", NARROW)
@pytest.mark.parametrize(("m", "k", "n", "tile", "step"), [(128, 256, 128, 64, 32), (100, 80, 70, 32, 16)])
def test_a_product_written_in_a_narrow_float_is_the_product_of_its_values(
    name: str, m: int, k: int, n: int, tile: int, step: int
) -> None:
    """A tiled product of operands stored in a float of 4, 6 or 8 bits, with no conversion written, gives the product
    of the stored values at one stage and with the count left to the compiler on every device. A device whose matrix
    unit multiplies the type as stored says which instruction does; one whose unit multiplies float16 computes it
    there, since float16 holds every value of those types, and its explanation says so."""
    dtype = NARROW[name]
    rng = np.random.default_rng(m + k + len(name))
    launch = Tiles((m, n), (tile, tile))
    held = str(as_dtype(dtype).widened)
    for device in krn.devices():
        with device:
            a = krn.tensor(rng.uniform(-1, 1, (m, k)).astype(np.float32), dtype=dtype, device=device)
            b = krn.tensor(rng.uniform(-1, 1, (k, n)).astype(np.float32), dtype=dtype, device=device)
            want = a.numpy().astype(np.float64) @ b.numpy().astype(np.float64)
            plain, ahead = (krn.zeros((m, n), dtype=T.f32, device=device) for _ in range(2))
            staged(a, b, plain, 1, tile, step, launch=launch)
            automatic(a, b, ahead, tile, step, launch=launch)
            as_is = any(str(x) == held == str(y) for x, y, _ in device.target.tensor_core) and step % 32 == 0
            loose = as_is and opaque_for(device.target, "accumulate.fp8.mma") is not None
            tolerance = 3e-2 if loose else 2e-3
            for got, case in ((plain, "one stage"), (ahead, "stages left out")):
                np.testing.assert_allclose(
                    got.numpy(), want, rtol=tolerance, atol=tolerance, err_msg=f"{case} on {device}"
                )
            if device.target.has(Feature.ASYNC_COPY) and m % tile == 0:
                said = automatic.explain(a, b, ahead, tile, step, launch=launch)
                expected = "instruction of the dot" if as_is else "type of the dot"
                assert any(what.startswith(expected) for _, what, why in said.decisions), (device, expected)


@kernel
def narrowed(a, b, c, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


@pytest.mark.parametrize("name", ["f16", "bf16"])
@pytest.mark.parametrize(
    ("m", "k", "n", "tile", "step"),
    [(128, 256, 128, 64, 32), (70, 50, 38, 32, 16), (100, 200, 90, 64, 32)],
    ids=["whole", "ragged", "ragged-steps"],
)
def test_a_product_stored_in_a_narrower_float_is_the_product_rounded_to_it(
    name: str, m: int, k: int, n: int, tile: int, step: int
) -> None:
    """Float32 accumulators stored into a float16 or bfloat16 tensor are the product of the stored operands rounded to
    the tensor's type, over whole tiles and ragged edges, wherever the accumulators leave the block."""
    dtype, host = TYPES[name]
    rng = np.random.default_rng(m + k + n + len(name))
    a_host = rng.uniform(-1, 1, (m, k)).astype(host)
    b_host = rng.uniform(-1, 1, (k, n)).astype(host)
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        with device:
            a, b = krn.tensor(a_host, dtype=dtype, device=device), krn.tensor(b_host, dtype=dtype, device=device)
            c = krn.zeros((m, n), dtype=dtype, device=device)
            narrowed(a, b, c, tile, step, launch=launch)
            rounded = want.astype(host).astype(np.float64)
            np.testing.assert_allclose(c.numpy().astype(np.float64), rounded, rtol=0, atol=8e-3 * np.abs(want).max())


def test_a_staged_product_reads_operands_at_an_offset_and_refuses_stages_that_do_not_fit() -> None:
    """The operands may be views that start anywhere (a run that is not on a 16-byte boundary takes the guarded copy),
    and a written count whose stages exceed the block's shared memory is refused by name where the compiler's own
    choice takes fewer."""
    rng = np.random.default_rng(7)
    whole_a = rng.uniform(-1, 1, (131, 100)).astype(np.float16)
    whole_b = rng.uniform(-1, 1, (99, 133)).astype(np.float16)
    a_host, b_host = whole_a[3:, 1:97], whole_b[3:, 5:]
    want = a_host.astype(np.float64) @ b_host.astype(np.float64)
    for device in krn.devices():
        with device:
            if not device.target.has(Feature.ASYNC_COPY):
                continue
            a = krn.tensor(np.ascontiguousarray(a_host), device=device)
            b = krn.tensor(np.ascontiguousarray(b_host), device=device)
            c = krn.zeros(want.shape, dtype=T.f32, device=device)
            staged(a, b, c, 3, 64, 32, launch=Tiles(want.shape, (64, 64)))
            np.testing.assert_allclose(c.numpy(), want, rtol=2e-3, atol=2e-3, err_msg=str(device))
            big = krn.zeros((256, 256), dtype=T.f16, device=device)
            out = krn.zeros((256, 256), dtype=T.f32, device=device)
            with pytest.raises(TargetError, match="stages=64"):
                staged(big, big, out, 64, 128, 128, launch=Tiles((256, 256), (128, 128)))
            automatic(big, big, out, 128, 128, launch=Tiles((256, 256), (128, 128)))
            assert not out.numpy().any(), device


@kernel
def stored_in_half(a, b, c, tile: int, step: int) -> None:
    rows, cols = block.tile(tile, tile)
    acc = zeros(T.f32, tile, tile)
    for ks in pipelined(a.shape[1], step):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc


OUTPUTS = {"f16": (T.f16, np.float16), "bf16": (T.bf16, ml_dtypes.bfloat16)}


@pytest.mark.parametrize("name", OUTPUTS)
@pytest.mark.parametrize(
    ("m", "k", "n", "tile", "step"),
    [(128, 256, 128, 64, 32), (70, 50, 38, 32, 16), (100, 200, 90, 64, 32)],
    ids=["whole", "ragged", "ragged-steps"],
)
def test_a_product_stored_in_a_half_type_is_its_float32_product_rounded_to_nearest_even(
    name: str, m: int, k: int, n: int, tile: int, step: int
) -> None:
    """The accumulators leave in a tensor of float16 or bfloat16 with no tile of float32 in shared memory between: each
    fragment is converted as the lane stores it, over whole tiles and at every ragged edge. Quarters up to 6 make sums
    that float32 holds exactly and the half types round."""
    dtype, host = OUTPUTS[name]
    rng = np.random.default_rng(m + k + n)
    a_host = (rng.integers(-24, 25, (m, k)) / 4).astype(np.float16)
    b_host = (rng.integers(-24, 25, (k, n)) / 4).astype(np.float16)
    want = (a_host.astype(np.float64) @ b_host.astype(np.float64)).astype(np.float32).astype(host)
    launch = Tiles((m, n), (tile, tile))
    for device in krn.devices():
        with device:
            a, b = krn.tensor(a_host, dtype=T.f16, device=device), krn.tensor(b_host, dtype=T.f16, device=device)
            c = krn.zeros((m, n), dtype=dtype, device=device)
            stored_in_half(a, b, c, tile, step, launch=launch)
            np.testing.assert_array_equal(c.numpy(), want, err_msg=f"{name} on {device}")
            if device.target.vendor == "nv":
                said = [why for _, what, why in stored_in_half.explain(a, b, c, tile, step).decisions]
                assert any("as they are stored" in why for why in said), (device.target.arch, said)
