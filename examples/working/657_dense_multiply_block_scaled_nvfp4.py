"""Multiply NVFP4 operands in one instruction on two generations of matrix unit: e2m1 codes, an e4m3 scale for each 16

`a[rows, ks].scaled(sa[rows, runs]) @ w[cols, ks].scaled(sw[cols, runs]).transpose()` is `(a * sa) @ (w * sw)` with
`a` and `w` the e2m1 codes of NVFP4 and `sa` and `sw` their e4m3 scales, one for each run of 16 of k. The source
names no instruction, and each matrix unit that multiplies NVFP4 takes it as it stands: the RTX 5080 (sm_120a) with
`mma.sync kind::mxf4nvf4`, its sums in each warp's registers, and Thor (sm_110a) with `tcgen05.mma kind::mxf4nvf4`,
one instruction a block whose sums stay in tensor memory. `explain()` names the instruction and where the accumulator
lives. Values are halves and the scales eighths, so the product is exact and is compared with the float64 product of
the scaled values bit for bit. A device whose unit has no such instruction refuses the product by name, since a
float under 8 bits is never decoded into a wider type, and the example checks that refusal.

Milestone: 6
Topics: block scaling, NVFP4, tensor memory, matrix instructions, refusals by name
Needs: 647_dense_multiply_block_scaled_mxfp8
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import block, empty, kernel, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("657_dense_multiply_block_scaled_nvfp4")
RUN = 16
VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FACTORS = (0.25, 0.5, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0, 3.0)


@kernel
def nvfp4_product(
    a: T.mf4e2m1,
    a_scales: T.mf8e4m3fn,
    w: T.mf4e2m1,
    w_scales: T.mf8e4m3fn,
    bm=64,
    bn=64,
    bk=64,
) -> T.mf32:
    c = empty((a.shape[0], w.shape[0]), dtype=T.f32)
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for step in range(a.shape[1] // bk):
        first = T.u32(step)
        ks, runs = first.tile(bk), first.tile(bk // RUN)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    c[rows, cols] = acc
    return c


def nvfp4(rng: np.random.Generator, rows: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random e2m1 codes, their e4m3 scales for each run of k, and the float64 values the two stand for."""
    values = rng.choice(VALUES, size=(rows, k)) * rng.choice((-1.0, 1.0), size=(rows, k))
    factors = rng.choice(FACTORS, size=(rows, k // RUN))
    codes, scales = values.astype(ml_dtypes.float4_e2m1fn), factors.astype(ml_dtypes.float8_e4m3fn)
    return codes, scales, values * np.repeat(factors, RUN, axis=1)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    m, k, n = 128, 192, 64
    a, a_scales, a_values = nvfp4(rng, m, k)
    w, w_scales, w_values = nvfp4(rng, n, k)
    arguments = [krn.tensor(x) for x in (a, a_scales, w, w_scales)]
    try:
        got = nvfp4_product(*arguments).numpy()
    except TargetError as error:
        assert "block-scaled product" in str(error), str(error)
        log.info("%s refused by name: %s", level, str(error).splitlines()[0])
        return
    np.testing.assert_array_equal(got, (a_values @ w_values.T).astype(np.float32))
    decisions = nvfp4_product.explain(*arguments).decisions
    instruction = next(why for what, _, why in decisions if what.startswith("instruction")).split(": ")[0]
    assert "kind::mxf4nvf4" in instruction, instruction
    log.info("%s %dx%dx%d exact with an e4m3 scale a run of %d: %s", level, m, k, n, RUN, instruction)
    for what, _, why in decisions:
        if what.startswith(("accumulator", "tensor memory")):
            log.info("%s %s: %s", level, what, why)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
