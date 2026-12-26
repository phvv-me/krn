"""Place a product's accumulator in tensor memory by name: `zeros(T.f32, bm, bn, space="tensor_memory")`

A matrix unit with tensor memory (Thor, sm_110a) multiplies whole shared tiles with one `tcgen05.mma` a block and
keeps the sums in memory of its own, beside the threads' registers. A block-scaled product goes there by itself (657).
A float16 or bfloat16 product stays on `mma.sync`, whose sums live in each warp's registers, unless its accumulator is
placed: `space="tensor_memory"` on the tile of zeros says where the sums live, and the same `acc += a @ b` becomes
`tcgen05.mma kind::f16`. The kernel writes no allocation, barrier or phase; the compiler allocates the columns at the
kernel's entry, commits each product to a barrier of its own and frees the columns at the end, and `explain()` names
the instruction and the columns. The operands are small whole numbers, so the product is exact. A device whose unit
has no tensor memory refuses the placement by name, and the example checks that refusal.

Milestone: 6
Topics: tensor memory, matrix instructions, placed tiles, refusals by name
Needs: 653_dense_multiply_in_tensor_memory
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Matrix, block, empty, kernel, zeros
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("658_dense_place_an_accumulator_in_tensor_memory")


@kernel
def product_in_tensor_memory[F: T.fp](a: Matrix[F], b: Matrix[F], bm=128, bn=64, bk=64) -> T.mf32:
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn, space="tensor_memory")
    for step in range(a.shape[1] // bk):
        ks = T.u32(step).tile(bk)
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    m, k, n = 256, 192, 128
    for host in (ml_dtypes.bfloat16, np.float16):
        a = rng.integers(-3, 4, size=(m, k)).astype(host)
        b = rng.integers(-3, 4, size=(k, n)).astype(host)
        arguments = [krn.tensor(x) for x in (a, b)]
        try:
            got = product_in_tensor_memory(*arguments).numpy()
        except TargetError as error:
            assert "TENSOR_MEMORY" in str(error) and device.target.arch in str(error), str(error)
            log.info("%s refused by name: %s", level, str(error).splitlines()[0])
            return
        np.testing.assert_array_equal(got, a.astype(np.float32) @ b.astype(np.float32))
        decisions = product_in_tensor_memory.explain(*arguments).decisions
        instruction = next(why for what, _, why in decisions if what.startswith("instruction")).split(": ")[0]
        assert instruction == "tcgen05.mma.cta_group::1.kind::f16", instruction
        log.info("%s %dx%dx%d of %s exact: %s", level, m, k, n, np.dtype(host).name, instruction)
    for what, _, why in decisions:
        if what.startswith(("accumulator", "tensor memory")):
            log.info("%s %s: %s", level, what, why)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
