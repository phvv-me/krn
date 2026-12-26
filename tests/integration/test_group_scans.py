import numpy as np

import krn
from krn import Blocks, Vector, cg, grid, kernel, warp
from krn import types as T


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


def _i32(value: int) -> int:
    return ((value + 2**31) % 2**32) - 2**31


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


def _values(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(-3, 4, n, dtype=np.int32), rng.random(n) < 0.6


def test_tile_masked_and_reverse_scans_match_the_serial_scan_on_every_device() -> None:
    for device in krn.devices():
        with device:
            width = device.target.warp_size
            threads = 2 * width
            x, keep = _values(threads, seed=43)
            values, flags = x.tolist(), keep.tolist()
            out = np.zeros(threads, np.int32)
            tile_masked_cumsum(x, keep, out, launch=Blocks(1, threads=threads))
            want = _per_tile(_masked_cumsum, width, values, flags)
            np.testing.assert_array_equal(out, want, err_msg=f"masked on {device}")
            tile_reverse_cumsum(x, out, launch=Blocks(1, threads=threads))
            np.testing.assert_array_equal(
                out, _per_tile(_reverse_cumsum, width, values), err_msg=f"reverse on {device}"
            )
