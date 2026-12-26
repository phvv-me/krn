from ... import Tensor, Vector, items, kernel, zeros
from ... import types as T
from ..tiles import coordinates
from .constants import ROWS, STEP, TILE
from .window import Window


@kernel
def first_tap(base: T.i64, dilation: T.i64) -> T.i64:
    """The first tap whose input index `base + f * dilation` is at least 0."""
    return (max(0, -base) + dilation - 1) // dilation


@kernel
def end_tap(base: T.i64, dilation: T.i64, extent: T.i64, taps: T.i64) -> T.i64:
    """One past the last tap whose input index `base + f * dilation` is below `extent`."""
    return min(taps, (max(0, extent - base) + dilation - 1) // dilation)


@kernel
def wrapped(value: T.i64, end: T.i64, start: T.i64) -> T.i64:
    """`value`, or `start` once it reaches `end`."""
    return start if value >= end else value


@kernel
def advanced(value: T.i64, carry: bool, end: T.i64, start: T.i64) -> T.i64:
    """`value` plus one where `carry` holds, back to `start` once it reaches `end`."""
    return wrapped(value + 1 if carry else value, end, start)


@kernel
def products[E: T.fp](
    x: Tensor[E, T.L[6]],
    w: Tensor[E, T.L[6]],
    out: Tensor[E, T.L[6]],
    window: Window,
    high: int,
    wide: int,
    step: int,
    first: T.i64,
) -> None:
    """The products over the taps, one output tile a block: `high` filters by `wide` columns of one output row, `step`
    channels a product."""
    tiles = (w.shape[4] + high - 1) // high
    tx, ty, position = coordinates(first, (out.shape[5] + wide - 1) // wide, out.shape[1] * tiles)
    plane = out.shape[3] * out.shape[4]
    image, depth, row = position // plane, position // out.shape[4] % out.shape[3], position % out.shape[4]
    group, filters = ty // tiles, ty % tiles * high
    column, base_d, base_h = (
        tx * wide,
        depth * window.scale_d + window.offset_d,
        row * window.scale_h + window.offset_h,
    )
    first_d, first_h = first_tap(base_d, window.dilation_d), first_tap(base_h, window.dilation_h)
    end_d, end_h = (
        end_tap(base_d, window.dilation_d, x.shape[3], w.shape[1]),
        end_tap(base_h, window.dilation_h, x.shape[4], w.shape[2]),
    )
    tap_d, tap_h, tap_w, channel = first_d, first_h, 0, 0
    total = zeros(high, wide)
    steps = (x.shape[2] + step - 1) // step
    for _ in range(max(0, end_d - first_d) * max(0, end_h - first_h) * w.shape[3] * steps):
        weights = w[
            group,
            tap_d + window.flip * (w.shape[1] - 1 - 2 * tap_d),
            tap_h + window.flip * (w.shape[2] - 1 - 2 * tap_h),
            tap_w + window.flip * (w.shape[3] - 1 - 2 * tap_w),
            filters : filters + high,
            channel : channel + step,
        ]
        left = column * window.scale_w + window.offset_w + tap_w * window.dilation_w
        front, top = base_d + tap_d * window.dilation_d, base_h + tap_h * window.dilation_h
        total += weights @ x[image, group, channel : channel + step, front, top, left : left + wide]
        channel = wrapped(channel + step, x.shape[2], 0)
        tap_w = advanced(tap_w, channel == 0, w.shape[3], 0)
        tap_h = advanced(tap_h, channel == 0 and tap_w == 0, end_h, first_h)
        tap_d = advanced(tap_d, channel == 0 and tap_w == 0 and tap_h == first_h, end_d, first_d)
    out[image, group, filters : filters + high, depth, row, column : column + wide] = total


@kernel
def depthwise[E: T.fp](
    x: Tensor[E, T.L[5]], w: Tensor[E, T.L[4]], out: Tensor[E, T.L[5]], window: Window, first: T.i64
) -> None:
    """Each channel's weight at each tap times its shifted input, one tile of rows by columns a block."""
    tx, ty, position = coordinates(first, (out.shape[4] + TILE - 1) // TILE, (out.shape[3] + ROWS - 1) // ROWS)
    planes = out.shape[1] * out.shape[2]
    image, channel, depth = position // planes, position // out.shape[2] % out.shape[1], position % out.shape[2]
    row, column = ty * ROWS, tx * TILE
    base_d = depth * window.scale_d + window.offset_d
    first_d, end_d = first_tap(base_d, window.dilation_d), end_tap(base_d, window.dilation_d, x.shape[2], w.shape[1])
    tap_d, tap_h, tap_w = first_d, 0, 0
    total = zeros(ROWS, TILE)
    for _ in range((end_d - first_d) * w.shape[2] * w.shape[3]):
        top = row + window.offset_h + tap_h * window.dilation_h
        left = column + window.offset_w + tap_w * window.dilation_w
        tile = x[image, channel, base_d + tap_d * window.dilation_d, top : top + ROWS, left : left + TILE]
        total += w[channel, tap_d, tap_h, tap_w] * tile.pad[0, 0](0.0)
        tap_w = wrapped(tap_w + 1, w.shape[3], 0)
        tap_h = advanced(tap_h, tap_w == 0, w.shape[2], 0)
        tap_d = advanced(tap_d, tap_w == 0 and tap_h == 0, end_d, first_d)
    out[image, channel, depth, row : row + ROWS, column : column + TILE] = total


@kernel
def pointwise[E: T.fp](x: Tensor[E, T.L[4]], w: Tensor[E, T.L[3]], out: Tensor[E, T.L[4]], first: T.i64) -> None:
    """A 1 x 1 convolution over (images, groups, channels, pixels), one product a block."""
    tiles = (w.shape[1] + TILE - 1) // TILE
    tx, ty, image = coordinates(first, (out.shape[3] + TILE - 1) // TILE, out.shape[1] * tiles)
    group, filters, pixel = ty // tiles, ty % tiles * TILE, tx * TILE
    total = zeros(TILE, TILE)
    for channel in range(0, x.shape[2], STEP):
        weights = w[group, filters : filters + TILE, channel : channel + STEP]
        total += weights @ x[image, group, channel : channel + STEP, pixel : pixel + TILE]
    out[image, group, filters : filters + TILE, pixel : pixel + TILE] = total


@kernel
def converted(x: Vector[T.Scalar], out: Vector[T.Scalar]) -> None:
    """Each element of the vector `x` in `out`'s type."""
    for i in items(out):
        out[i] = x[i].to(out.dtype)
