import ml_dtypes
import numpy as np
import pytest

import krn
from krn import block, kernel, struct, zeros
from krn import types as T
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Dtype, registry
from krn.quantization import E4M3FN, E8M0, FloatFormat

CODES = {
    "e4m3": (ml_dtypes.float8_e4m3fn, Dtype.F8E4M3FN),
    "e5m2": (ml_dtypes.float8_e5m2, Dtype.F8E5M2),
    "e3m2": (ml_dtypes.float6_e3m2fn, Dtype.F6E3M2),
    "e2m3": (ml_dtypes.float6_e2m3fn, Dtype.F6E2M3),
    "e2m1": (ml_dtypes.float4_e2m1fn, Dtype.F4E2M1),
}
SCALES: dict[str, tuple[FloatFormat, type]] = {
    "e8m0": (E8M0, ml_dtypes.float8_e8m0fnu),
    "e4m3": (E4M3FN, ml_dtypes.float8_e4m3fn),
}
VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # every magnitude of an e2m1, which each of those types holds
FACTORS = (0.25, 0.5, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0, 3.0)  # scales an e4m3 holds, eighths so that sums stay exact
MX = [(left, right, "e8m0", 32) for left, right in (("e4m3", "e4m3"), ("e5m2", "e5m2"), ("e3m2", "e2m3"))]
MX += [(left, right, "e8m0", 32) for left, right in (("e2m1", "e2m1"), ("e4m3", "e2m1"), ("e2m3", "e5m2"))]
NVFP4 = [("e2m1", "e2m1", "e4m3", 16)]
UNTAKEN = [("e2m1", "e2m1", "e8m0", 16), ("e2m1", "e2m1", "e4m3", 32), ("e4m3", "e4m3", "e4m3", 16)]


@struct
class Tiling:
    run: int
    bm: int = 64
    bn: int = 64
    bk: int = 64


@kernel
def scaled_product(t: Tiling, a, a_scales, w, w_scales):
    c = krn.empty((a.shape[0], w.shape[0]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for step in range(a.shape[1] // t.bk):
        first = T.u32(step)
        ks, runs = first.tile(t.bk), first.tile(t.bk // t.run)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc
    return c


@kernel
def half_scaled_product(t: Tiling, a, a_scales, w, w_scales):
    c = krn.empty((a.shape[0], w.shape[0]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for step in range(a.shape[1] // t.bk):
        first = T.u32(step)
        ks, runs = first.tile(t.bk), first.tile(t.bk // t.run)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks]
    c[rows, cols] = acc
    return c


def operands(seed: int, rows: int, k: int, host: type, scale: str, run: int) -> tuple[np.ndarray, ...]:
    """Codes of either sign, the values of their scales and the scales as the type `scale` holds them: every product
    and sum is a multiple of 1/256 below 2**16, so exact in float32 however the unit rounds. An e8m0 holds powers of
    two; an e4m3 also the other factors, stored with either sign, of which a scaled tile reads the magnitude."""
    rng = np.random.default_rng(seed)
    values = (rng.choice(VALUES, size=(rows, k)) * rng.choice((-1.0, 1.0), size=(rows, k))).astype(host)
    if scale == "e8m0":
        exponents = rng.integers(-2, 3, size=(rows, k // run))
        return values, np.exp2(exponents.astype(np.float64)), (exponents + 127).astype(np.uint8).view(SCALES[scale][1])
    factors = rng.choice(FACTORS, size=(rows, k // run))
    signed = factors * rng.choice((-1.0, 1.0), size=factors.shape)
    return values, factors, signed.astype(np.float32).astype(SCALES[scale][1])


def decoded(values: np.ndarray, factors: np.ndarray, run: int) -> np.ndarray:
    return values.astype(np.float64) * np.repeat(factors, run, axis=1)


@pytest.mark.parametrize(("left", "right", "scale", "run"), [*MX, *NVFP4, *UNTAKEN])
def test_a_block_scaled_product_is_the_product_of_the_scaled_values_or_refused_by_name(
    left: str, right: str, scale: str, run: int
) -> None:
    """`a.scaled(sa) @ w.scaled(sw).transpose()` gives the exact product of the codes times their scales on a device
    whose matrix unit multiplies the pair block-scaled with that type of scale over that run of k (an e8m0 for each 32,
    the MX formats, or an e4m3 for each 16 of e2m1 codes, NVFP4), and its explanation names the instruction; any other
    device, scale type or run is refused by name, and a device whose unit scales no such pair names the instruction
    of the consumer Blackwell that takes the product, where one does."""
    m, k, n = 128, 192, 64
    a, a_factors, a_scales = operands(31, m, k, CODES[left][0], scale, run)
    w, w_factors, w_scales = operands(32, n, k, CODES[right][0], scale, run)
    want = (decoded(a, a_factors, run) @ decoded(w, w_factors, run).T).astype(np.float32)
    pair = CODES[left][1], CODES[right][1]
    elsewhere = registry()["sm_120a"].matrix_scaled(*pair, SCALES[scale][0], run)
    for device in krn.devices():
        with device:
            arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
            form = device.target.matrix_scaled(*pair, SCALES[scale][0], run)
            if form is None:
                with pytest.raises(TargetError, match="block-scaled product") as refused:
                    scaled_product(Tiling(run), *arguments)
                if elsewhere is not None and not device.target.matrix_scalings(*pair):
                    assert elsewhere.text in str(refused.value), (device.target.arch, str(refused.value))
                continue
            out = scaled_product(Tiling(run), *arguments).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{left} by {right} on {device.target.arch}")
            said = scaled_product.explain(Tiling(run), *arguments).decisions
            named = [why for _, what, why in said if what.startswith("instruction of the dot")]
            assert len(named) == 1 and named[0].startswith(form.text), (device.target.arch, named)


def test_scales_of_two_types_in_one_product_are_refused_by_name_on_every_device() -> None:
    a, _, a_scales = operands(51, 64, 64, ml_dtypes.float4_e2m1fn, "e4m3", 16)
    w, _, w_scales = operands(52, 64, 64, ml_dtypes.float4_e2m1fn, "e8m0", 16)
    for device in krn.devices():
        with device:
            arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
            with pytest.raises(TargetError, match="block-scaled product"):
                scaled_product(Tiling(16), *arguments)


def test_a_block_scaled_operand_beside_a_plain_one_is_refused_by_name_on_every_device() -> None:
    a, _, a_scales = operands(41, 64, 64, ml_dtypes.float8_e4m3fn, "e8m0", 32)
    w, _, w_scales = operands(42, 64, 64, ml_dtypes.float8_e4m3fn, "e8m0", 32)
    for device in krn.devices():
        with device:
            arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
            with pytest.raises(CaptureError, match="a block-scaled product is"):
                half_scaled_product(Tiling(32), *arguments)
