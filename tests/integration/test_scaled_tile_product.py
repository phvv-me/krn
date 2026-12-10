import ml_dtypes
import numpy as np
import pytest

import krn
from krn import block, kernel, struct, zeros
from krn import types as T
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Dtype

RUN = 32
CODES = {
    "e4m3": (ml_dtypes.float8_e4m3fn, Dtype.F8E4M3FN),
    "e5m2": (ml_dtypes.float8_e5m2, Dtype.F8E5M2),
    "e3m2": (ml_dtypes.float6_e3m2fn, Dtype.F6E3M2),
    "e2m3": (ml_dtypes.float6_e2m3fn, Dtype.F6E2M3),
    "e2m1": (ml_dtypes.float4_e2m1fn, Dtype.F4E2M1),
}
PAIRS = (("e4m3", "e4m3"), ("e5m2", "e5m2"), ("e3m2", "e2m3"), ("e2m1", "e2m1"), ("e4m3", "e2m1"), ("e2m3", "e5m2"))


@struct
class Tiling:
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
        ks, runs = first.tile(t.bk), first.tile(t.bk // RUN)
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
        ks, runs = first.tile(t.bk), first.tile(t.bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks]
    c[rows, cols] = acc
    return c


def operands(seed: int, rows: int, k: int, host: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer codes, the exponents of their scales and the e8m0 scales those make: every product and sum exact."""
    rng = np.random.default_rng(seed)
    values = rng.integers(-2, 3, size=(rows, k)).astype(np.float32).astype(host)
    exponents = rng.integers(-2, 3, size=(rows, k // RUN))
    return values, exponents, (exponents + 127).astype(np.uint8).view(ml_dtypes.float8_e8m0fnu)


def decoded(values: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    return values.astype(np.float64) * np.repeat(np.exp2(exponents.astype(np.float64)), RUN, axis=1)


@pytest.mark.parametrize(("left", "right"), PAIRS)
def test_a_block_scaled_product_is_the_product_of_the_scaled_values_or_refused_by_name(left: str, right: str) -> None:
    """`a.scaled(sa) @ w.scaled(sw).transpose()` gives the exact product of the codes times their scales on a device
    whose matrix unit multiplies the pair block-scaled, and its explanation names the instruction; any other device
    refuses it by name."""
    m, k, n = 128, 192, 64
    a_host, w_host = CODES[left][0], CODES[right][0]
    a, a_exponents, a_scales = operands(31, m, k, a_host)
    w, w_exponents, w_scales = operands(32, n, k, w_host)
    want = (decoded(a, a_exponents) @ decoded(w, w_exponents).T).astype(np.float32)
    for device in krn.devices():
        with device:
            arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
            instruction = device.target.matrix_scaled_instruction(CODES[left][1], CODES[right][1])
            if instruction is None:
                with pytest.raises(TargetError, match="block-scaled product"):
                    scaled_product(Tiling(), *arguments)
                continue
            out = scaled_product(Tiling(), *arguments).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{left} by {right} on {device.target.arch}")
            said = scaled_product.explain(Tiling(), *arguments).decisions
            named = [why for _, what, why in said if what.startswith("instruction of the dot")]
            assert len(named) == 1 and named[0].startswith(instruction), (device.target.arch, named)


def test_a_block_scaled_operand_beside_a_plain_one_is_refused_by_name_on_every_device() -> None:
    a, _, a_scales = operands(41, 64, 64, ml_dtypes.float8_e4m3fn)
    w, _, w_scales = operands(42, 64, 64, ml_dtypes.float8_e4m3fn)
    for device in krn.devices():
        with device:
            arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
            with pytest.raises(CaptureError, match="a block-scaled product is"):
                half_scaled_product(Tiling(), *arguments)
