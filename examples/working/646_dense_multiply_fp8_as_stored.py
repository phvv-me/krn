"""Multiply fp8, fp6 and fp4 tiles as they are stored: the matrix unit takes the bytes where it has an instruction

A tiled product `acc += a[rows, ks] @ b[ks, cols]` of operands stored in e4m3, e5m2, e3m2, e2m3 or e2m1 needs no
conversion written. Where the device's matrix unit multiplies the pair, `explain()` names the instruction (the
`mma.sync` of m16n8k32 on sm_89 and later for e4m3 and e5m2, and with `kind::f8f6f4` for every pairing of the five
types on sm_120a); a K step of 32 or more lets it take the bytes, and a step of 16 runs the product in float16, which
holds every value of these types. The operands here hold small whole numbers, so every sum is exact and the result is
compared with the product of the stored values bit for bit, on every device.

Milestone: 6
Topics: narrow floats, matrix instructions, mixed pairs, explain
Needs: 600_dense_write_a_tiled_gemm
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Const, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.facts.targets import Dtype

log = logging.getLogger("646_dense_multiply_fp8_as_stored")

TYPES = {
    "e4m3": (ml_dtypes.float8_e4m3fn, Dtype.F8E4M3FN),
    "e5m2": (ml_dtypes.float8_e5m2, Dtype.F8E5M2),
    "e3m2": (ml_dtypes.float6_e3m2fn, Dtype.F6E3M2),
    "e2m3": (ml_dtypes.float6_e2m3fn, Dtype.F6E2M3),
    "e2m1": (ml_dtypes.float4_e2m1fn, Dtype.F4E2M1),
}
PAIRS = (("e4m3", "e4m3"), ("e5m2", "e2m1"), ("e3m2", "e2m3"), ("e2m1", "e2m1"))


@struct
class Product:
    bm: Const[int] = 64
    bn: Const[int] = 64
    bk: Const[int] = 32


@kernel
def multiply(t: Product, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    m, k, n = 100, 96, 70  # none a multiple of a tile but k: the ragged edges are part of the product
    for left, right in PAIRS:
        a = rng.integers(-3, 4, size=(m, k)).astype(TYPES[left][0])
        b = rng.integers(-3, 4, size=(k, n)).astype(TYPES[right][0])
        want = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        np.testing.assert_array_equal(multiply[device](Product(), x, y).numpy(), want)
        instruction = device.target.matrix_instruction(TYPES[left][1], TYPES[right][1])
        said = [why for _, what, why in multiply.explain(Product(), x, y).decisions if what.startswith("instruction")]
        if instruction:
            assert len(said) == 1 and said[0].startswith(instruction), said
        else:  # the pair has no instruction here: the operands convert to float16 and take its, or the register route
            assert all(".f16.f16." in why.split(":")[0] for why in said), said
        log.info(
            "%s %s by %s, %dx%dx%d exact: %s",
            level,
            left,
            right,
            m,
            k,
            n,
            said[0].split(":")[0] if said else "no instruction of its own for the pair",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
