"""Scans over a tile and over a thread block, in the kernel, on every device `krn.devices()` lists, against a serial
oracle: cumprod, the exclusive scan with identity 1, the masked scan (a masked-out lane adds nothing and still takes
the running sum), and the reverse scan. The tile is the device's warp, so each device checks its own warp width. The
block lengths cover ragged last warps: one lane short of a warp, a full warp, one over, and three warps with a partial
last one. Products and sums wrap at 32 bits in the oracle as in the kernel, so every case is exact."""

import numpy as np

import krn
from krn import Blocks, Vector, cg, grid, kernel, warp
from krn import types as T


@kernel
def tile_cumprod(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    out[i] = tile.inclusive_scan(x[i], cg.times)


@kernel
def tile_exclusive_cumprod(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    out[i] = tile.exclusive_scan(x[i], cg.times, T.i32(1))


@kernel
def tile_masked_cumsum(x: Vector[T.i32], keep: Vector[T.u1], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    out[i] = tile.inclusive_scan(x[i] if keep[i] else T.i32(0), cg.plus)


@kernel
def tile_reverse_cumsum(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), warp.size())
    i = grid.thread_rank()
    out[i] = tile.reverse_inclusive_scan(x[i], cg.plus)


@kernel
def block_cumprod(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i], cg.times)


@kernel
def block_exclusive_cumprod(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.exclusive_scan(x[i], cg.times, T.i32(1))


@kernel
def block_masked_cumsum(x: Vector[T.i32], keep: Vector[T.u1], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.inclusive_scan(x[i] if keep[i] else T.i32(0), cg.plus)


@kernel
def block_reverse_cumsum(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    out[i] = group.reverse_inclusive_scan(x[i], cg.plus)


def _i32(value: int) -> int:
    return ((value + 2**31) % 2**32) - 2**31


def _cumprod(values: list[int]) -> list[int]:
    running, out = 1, []
    for value in values:
        running = _i32(running * value)
        out.append(running)
    return out


def _exclusive_cumprod(values: list[int]) -> list[int]:
    running, out = 1, []
    for value in values:
        out.append(running)
        running = _i32(running * value)
    return out


def _masked_cumsum(values: list[int], keep: list[bool]) -> list[int]:
    running, out = 0, []
    for value, kept in zip(values, keep, strict=True):
        running = _i32(running + value) if kept else running
        out.append(running)
    return out


def _reverse_cumsum(values: list[int]) -> list[int]:
    running, out = 0, []
    for value in reversed(values):
        running = _i32(running + value)
        out.append(running)
    return out[::-1]


def _per_tile(scan, width: int, values: list[int], *extra: list) -> np.ndarray:
    pieces = []
    for start in range(0, len(values), width):
        window = slice(start, start + width)
        pieces.extend(scan(values[window], *(column[window] for column in extra)))
    return np.array(pieces, np.int32)


def _lengths(width: int) -> tuple[int, ...]:
    """One lane short of a warp, a full warp, one over, and three warps whose last one is partial; a width of 1 has no
    shorter warp, so the lengths below 1 drop out."""
    return tuple(
        sorted({n for n in (1, width // 2, width - 1, width, width + 1, 2 * width + width // 4 + 1) if n >= 1})
    )


def _values(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(-3, 4, n, dtype=np.int32), rng.random(n) < 0.6


def test_tile_cumprod_and_exclusive_cumprod_match_the_serial_scan_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x, _ = _values(threads, seed=41)
        values = x.tolist()
        out = np.zeros(threads, np.int32)
        tile_cumprod[device](x, out, launch=Blocks(1, threads=threads))
        np.testing.assert_array_equal(out, _per_tile(_cumprod, width, values), err_msg=f"cumprod on {device}")
        tile_exclusive_cumprod[device](x, out, launch=Blocks(1, threads=threads))
        want = _per_tile(_exclusive_cumprod, width, values)
        np.testing.assert_array_equal(out, want, err_msg=f"exclusive cumprod on {device}")


def test_tile_masked_and_reverse_scans_match_the_serial_scan_on_every_device() -> None:
    for device in krn.devices():
        width = device.target.warp_size
        threads = 2 * width
        x, keep = _values(threads, seed=43)
        values, flags = x.tolist(), keep.tolist()
        out = np.zeros(threads, np.int32)
        tile_masked_cumsum[device](x, keep, out, launch=Blocks(1, threads=threads))
        want = _per_tile(_masked_cumsum, width, values, flags)
        np.testing.assert_array_equal(out, want, err_msg=f"masked on {device}")
        tile_reverse_cumsum[device](x, out, launch=Blocks(1, threads=threads))
        np.testing.assert_array_equal(out, _per_tile(_reverse_cumsum, width, values), err_msg=f"reverse on {device}")


def test_block_scans_at_ragged_lengths_match_the_serial_scan_on_every_device() -> None:
    for device in krn.devices():
        for n in _lengths(device.target.warp_size):
            x, keep = _values(n, seed=n)
            values, flags = x.tolist(), keep.tolist()
            out = np.zeros(n, np.int32)
            launch = Blocks(1, threads=n)
            block_cumprod[device](x, out, launch=launch)
            np.testing.assert_array_equal(out, _cumprod(values), err_msg=f"cumprod {n} on {device}")
            block_exclusive_cumprod[device](x, out, launch=launch)
            np.testing.assert_array_equal(out, _exclusive_cumprod(values), err_msg=f"exclusive {n} on {device}")
            block_masked_cumsum[device](x, keep, out, launch=launch)
            want = _masked_cumsum(values, flags)
            np.testing.assert_array_equal(out, want, err_msg=f"masked {n} on {device}")
            block_reverse_cumsum[device](x, out, launch=launch)
            np.testing.assert_array_equal(out, _reverse_cumsum(values), err_msg=f"reverse {n} on {device}")
