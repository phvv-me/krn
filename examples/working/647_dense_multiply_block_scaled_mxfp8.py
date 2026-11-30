"""Multiply block-scaled operands in one instruction: codes with an e8m0 scale for each 32 of k

`a[rows, ks].scaled(sa[rows, runs]) @ w[cols, ks].scaled(sw[cols, runs]).transpose()` is `(a * sa) @ (w * sw)`: `a` is
(m, k) codes (e4m3, e5m2, e3m2, e2m3 or e2m1, one to a byte), `w` the (n, k) weights of a quantized layer, and `sa`
and `sw` their e8m0 scales, one for each run of 32 of k. A matrix unit with block scaling (`kind::mxf8f6f4` on sm_120a)
multiplies it as it stands, and `explain()` names the instruction. Codes and exponents are small whole numbers, so the
product is exact and is compared with the float64 product of the scaled values bit for bit. Every other device refuses
the product by name, and the example checks that refusal.

Milestone: 6
Topics: block scaling, MXFP8, matrix instructions, refusals by name
Needs: 646_dense_multiply_fp8_as_stored
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Const, block, empty, kernel, struct, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("647_dense_multiply_block_scaled_mxfp8")
RUN = 32


@struct
class Product:
    bm: Const[int] = 64
    bn: Const[int] = 64
    bk: Const[int] = 64


@kernel
def scaled_product(t: Product, a, a_scales, w, w_scales):
    c = empty((a.shape[0], w.shape[0]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for step in range(a.shape[1] // t.bk):
        first = T.u32(step)
        ks, runs = first.tile(t.bk), first.tile(t.bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc
    return c


def scaled(rng: np.random.Generator, rows: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codes of small whole numbers, the exponents of their scales and the e8m0 scales those make."""
    exponents = rng.integers(-2, 3, size=(rows, k // RUN))
    codes = rng.integers(-2, 3, size=(rows, k)).astype(ml_dtypes.float8_e4m3fn)
    return codes, exponents, (exponents + 127).astype(np.uint8).view(ml_dtypes.float8_e8m0fnu)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    m, k, n = 128, 192, 64
    a, a_exponents, a_scales = scaled(rng, m, k)
    w, w_exponents, w_scales = scaled(rng, n, k)
    arguments = [krn.tensor(x, device=device) for x in (a, a_scales, w, w_scales)]
    try:
        got = scaled_product[device](Product(), *arguments).numpy()
    except TargetError as error:
        assert "block-scaled product" in str(error), str(error)
        log.info("%s refused by name: %s", level, str(error).splitlines()[0])
        return
    values = [
        x.astype(np.float64) * np.repeat(np.exp2(e), RUN, axis=1) for x, e in ((a, a_exponents), (w, w_exponents))
    ]
    np.testing.assert_array_equal(got, (values[0] @ values[1].T).astype(np.float32))
    said = [
        why
        for _, what, why in scaled_product.explain(Product(), *arguments).decisions
        if what.startswith("instruction")
    ]
    log.info("%s %dx%dx%d exact with e8m0 scales a run of %d: %s", level, m, k, n, RUN, said[0].split(":")[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
