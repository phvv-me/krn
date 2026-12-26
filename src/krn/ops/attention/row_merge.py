"""How a dense row ends: an output stored, and a causal one repaired."""

from ... import Tensor, kernel, math
from ...math import exp
from ...types import L
from ...types.numbers.floating import f32, fp
from ...types.numbers.integer import Integer, u32
from .constants import LOWEST


@kernel
def store_result[F: fp, O: fp, I: Integer](
    q: Tensor[F, L[4]],
    k: Tensor[F, L[4]],
    v: Tensor[F, L[4]],
    out: Tensor[O, L[4]],
    b: I,
    h: I,
    row: I,
    col: I,
    scale: f32,
    value: f32,
    causal=False,
) -> None:
    """Store a value, or for a causal row that a later key made NaN the one of its visible keys."""
    if causal and math.isnan(value):
        source = u32(h) * u32(k.shape[1]) // max(u32(q.shape[1]), 1)
        query = q[b, h, row, :].to(f32)
        end = min(row + 1, k.shape[2])
        peak = f32(LOWEST)
        for key in range(end):
            peak = max(peak, (query * k[b, source, key, :].to(f32)).sum() * scale)
        mass, total = f32(0), f32(0)
        for key in range(end):
            weight = exp((query * k[b, source, key, :].to(f32)).sum() * scale - peak)
            mass += weight
            total += weight * v[b, source, key, col].to(f32)
        value = total / mass
    out[b, h, row, col] = value
