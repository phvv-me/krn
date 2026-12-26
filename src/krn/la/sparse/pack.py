"""Pack the pair metadata layout of 16-bit 2:4 operands."""

from ... import Matrix, Vector, atomic, items, kernel
from ...frontend.memory import empty, zeros
from ...types import f32, u32
from ...types.numbers.scalar import Scalar


@kernel
def _pairs[F: Scalar](x: Matrix[F], values: Matrix[F], meta: Vector[u32], invalid: Vector[u32]) -> None:
    for w in items(meta):
        steps = x.shape[1] // 32
        pair = w // steps
        base = pair // 16 * 16 + pair // 2 % 8
        start = w % steps * 8 + pair % 2 * 4
        code = u32(0)
        for j in range(8):
            row = base + j // 4 * 8
            group = start + j % 4
            col = 4 * group
            a = x[row, col].to(f32) != 0.0
            b = x[row, col + 1].to(f32) != 0.0
            c = x[row, col + 2].to(f32) != 0.0
            d = x[row, col + 3].to(f32) != 0.0
            if (a and b and (c or d)) or (c and d and (a or b)):
                atomic.or_(invalid, 0, u32(1))
            hi = 3 if d else 2 if c else 1
            lo = 1 if b and (c or d) else 2 if c and d else 0
            values[row, 2 * group] = x[row, col + lo]
            values[row, 2 * group + 1] = x[row, col + hi]
            code = code | ((u32(lo) | (u32(hi) << 2)) << u32(4 * j))
        meta[w] = code


def pack_pairs[F: Scalar](dense: Matrix[F]) -> tuple[Matrix[F], Vector[u32]]:
    """Read back a validation flag and keep both packed buffers on the device."""
    rows, columns = dense.shape
    device = dense.device
    values = empty((rows, columns // 2), dtype=dense.dtype, device=device)
    meta = empty(rows * columns // 32, dtype=u32, device=device)
    invalid = zeros(1, dtype=u32, device=device)
    _pairs(dense, values, meta, invalid)
    if invalid.numpy()[0]:
        from .structured import N2M4, _check_pattern

        _check_pattern(dense.numpy(), N2M4)
        raise ValueError("2:4 validation disagreed with host verification")
    return values, meta
