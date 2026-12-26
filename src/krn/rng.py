from ._internals.operation import operation
from .math.core.functions import umulhi
from .types import u32

GOLDEN32 = 0x9E3779B9
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_STEP = 0xBB67AE85

__all__ = ["philox4x32_block"]


@operation
def philox4x32_block(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32) -> tuple[u32, u32, u32, u32]:
    """The four Philox-4x32-10 words of the counter (c0..c3) under the key (k0, k1), in Random123 order.

    Ten rounds, the key stepped by the golden ratio and by sqrt(3) - 1 between them."""
    c0, c1, c2, c3 = _round(c0, c1, c2, c3, k0, k1)
    for _ in range(9):
        k0, k1 = k0 + GOLDEN32, k1 + PHILOX_STEP
        c0, c1, c2, c3 = _round(c0, c1, c2, c3, k0, k1)
    return c0, c1, c2, c3


@operation
def _round(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32) -> tuple[u32, u32, u32, u32]:
    return umulhi(c2, u32(PHILOX_M1)) ^ c1 ^ k0, c2 * PHILOX_M1, umulhi(c0, u32(PHILOX_M0)) ^ c3 ^ k1, c0 * PHILOX_M0
