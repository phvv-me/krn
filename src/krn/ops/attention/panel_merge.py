"""Merge warp-local attention states across a block."""

from ... import Tensor, Vector, block, kernel, math, shared_array, target, warp
from ...lang.staging import stage_columns
from ...types import L, f32, fp, i64, u32


@kernel
def panel_weights(maximum: Vector[f32], total: Vector[f32], base: u32, parts: int) -> tuple[list[f32], list[f32]]:
    high = [maximum[base + i] for i in range(2)]
    for p in range(1, parts):
        high = [max(high[i], maximum[base + i + p * 8]) for i in range(2)]
    factors = [math.exp(maximum[base + i % 2 + i // 2 * 8] - high[i % 2]) for i in range(2 * parts)]
    mass = [f32(0), f32(0)]
    for p in [n for n in range(parts)]:
        mass = [math.fma(factors[p * 2 + i], total[base + i + p * 8], mass[i]) for i in range(2)]
    return factors, mass


@kernel
def store[O: fp](
    out: Tensor[O, L[4]],
    position: tuple[u32, u32, i64],
    tile: tuple[u32, u32, u32],
    result: list[f32],
    mass: tuple[f32, f32],
) -> None:
    b, h, row = position
    lane, base, panel = tile
    for j, value in enumerate(result):
        col = panel * 16 + lane // 4 + j // 2 * 8
        if col < u32(out.shape[3]):
            norm = mass[j % 2] if mass[j % 2] > 0.0 else 1.0
            out[b, h, row + i64(base + j % 2), col] = value / norm


@kernel
def finish[O: fp](
    out: Tensor[O, L[4]],
    position: tuple[u32, u32, i64],
    stats: tuple[tuple[f32, f32], tuple[f32, f32]],
    states: list[f32],
    shape: tuple[int, int],
) -> None:
    peaks, masses = stats
    parts, panels = shape
    tid = block.thread_rank()
    lane, part = tid % 32, tid // 32
    base = lane % 4 * 2
    maximum = shared_array(f32, parts * 8)
    total = shared_array(f32, parts * 8)
    partial = shared_array(f32, parts * panels * 128)
    stage_columns(partial, states)
    peak_pair = [warp.shfl(peak, lane % 8 // 2) for peak in peaks]
    mass_pair = [warp.shfl(mass, lane % 8 // 2) for mass in masses]
    if lane < 8:
        maximum[part * 8 + lane] = peak_pair[0] if lane % 2 == 0 else peak_pair[1]
        total[part * 8 + lane] = mass_pair[0] if lane % 2 == 0 else mass_pair[1]
    block.sync()
    factors, mass = panel_weights(maximum, total, base, parts)
    for panel in range(part, u32(panels), parts):
        start = panel * (parts * 128) + lane
        result = [f32(0) for _ in range(4)]
        for p in [n for n in range(parts)]:
            result = [
                math.fma(partial[start + p * 32 + j * parts * 32], factors[2 * p + j % 2], result[j]) for j in range(4)
            ]
        store(out, position, (lane, base, panel), result, mass)


@kernel
def finite_panel(states: list[f32]) -> bool:
    """Reject a product contaminated by a masked NaN or infinity."""
    clean = True
    for value in states:
        clean = clean and math.isfinite(value)
    return block.all(clean)


@kernel
def stripe_weights(
    peaks: Vector[f32] | list[f32], masses: Vector[f32] | list[f32], parts: int
) -> tuple[list[f32], f32]:
    peak = peaks[0]
    for j in [i for i in range(1, parts)]:
        peak = max(peak, peaks[j])
    scales = [math.exp(peaks[j] - peak) for j in range(parts)]
    total = f32(0)
    for j, scale in enumerate(scales):
        total = math.fma(masses[j], scale, total)
    return scales, total if total > 0.0 else f32(1)


@kernel
def fold_vectors[O: fp](
    out: Tensor[O, L[4]],
    position: tuple[i64, i64, i64],
    stats: tuple[f32, f32],
    value: f32,
    shape: tuple[int, int],
) -> None:
    """Merge one short softmax vector per warp, with one thread per output."""
    b, h, row = position
    parts, width = shape
    tid = block.thread_rank()
    part, lane = tid // target.warp_size, tid % target.warp_size
    states = shared_array(f32, (parts * width + 3) // 4 * 4)
    totals = shared_array(f32, 2 * parts)
    if lane < width:
        states[part * width + lane] = value
    if lane < 2:
        totals[2 * part + lane] = stats[0] if lane == 0 else stats[1]
    block.sync()
    if tid < width:
        peaks = [totals[2 * j] for j in range(parts)]
        masses = [totals[2 * j + 1] for j in range(parts)]
        scales, total = stripe_weights(peaks, masses, parts)
        result = f32(0)
        for j, scale in enumerate(scales):
            result = math.fma(states[j * width + tid], scale, result)
        out[b, h, row, tid] = result / total
