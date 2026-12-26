"""X Xᵀ of packed rows and alpha X Xᵀ + beta C of dense ones, both triangles written."""

from collections.abc import Mapping
from time import perf_counter_ns

from ... import Blocks, T, Tensor
from ..._internals.arithmetic import ceildiv
from ...facts.targets import NV, Apple, Dtype
from ...la.sparse import Bsr, Coo, Csr, Ell, PackedRows
from ...la.sparse.rows import check_tiles, common_rows, longest_row
from ...la.symmetric import Symmetric
from ...lang.nv.fragments import MMA
from ...types.numbers.floating import acc
from ..candidates import STACKED
from ..held import chosen, held, private_workspace
from ..tiles import launches
from .gram import (
    aligned_dot,
    ell_value,
    gram_bsr,
    gram_dense,
    gram_ell,
    gram_pairs,
    gram_panels,
    gram_rows,
    gram_tiles,
    grouped_triangle,
    merged_dot,
    short_value,
    triangle,
)
from .stacks import fitted

_HALVES = (T.f16, T.bf16)
_FLOATS = (T.f8e4m3fn, T.f8e5m2, *_HALVES, T.f32)
_EXCHANGED: Mapping[str, tuple[type[T.FloatingPoint], ...]] = {
    "sm_120a": (T.f32,),
    "sm_90a": (T.f32, *_HALVES),
}
"""The types whose tiles write their mirror in runs of adjacent columns, from `LONG` rows on."""
LONG = 8192
DEEP = 1024
"""The columns of X from which cuBLAS, which spreads them over blocks, takes less time than one block a tile."""


def syrk(x: Tensor | PackedRows, c: Tensor | None = None, *, alpha: float = 1.0, beta: float = 0.0) -> Tensor:
    """alpha X Xᵀ + beta C, reading the lower triangle of C and writing both.

    Packed rows give X Xᵀ alone, in float32. A dense X gives the type of C, or float32 without one. A running sum of
    many products takes half the memory and time as `la.Symmetric`."""
    if isinstance(x, Tensor):
        return _dense(x, c, alpha, beta)
    if (c, alpha, beta) != (None, 1.0, 0.0):
        raise TypeError("la.syrk of packed rows returns X Xᵀ alone: scale it and add C to the result")
    return _packed(x)


@held
def _dense(x: Tensor, c: Tensor | None, alpha: float, beta: float) -> Tensor:
    if len(x.shape) != 2:
        raise ValueError(f"la.syrk takes a matrix X, and this one has the shape {x.shape}")
    n, k = x.shape
    if c is None and beta:
        raise ValueError("la.syrk needs C where beta is not 0")
    if c is not None and c.shape != (n, n):
        raise ValueError(f"la.syrk of {n} rows needs C of shape {(n, n)}, and this one has {c.shape}")
    device, held_in = x.device, T.f32 if c is None else c.dtype
    if k >= DEEP and isinstance(device.target, NV) and x.dtype in STACKED and held_in in (x.dtype, acc(x.dtype)):
        half = Symmetric.empty(n, held_in, device) if c is None or not beta else Symmetric.from_dense(c)
        return half.update_(x, alpha, beta).to_dense()
    out, turned = device._empty(held_in, n, n), x.transpose()
    side, _, step = fitted(x.reshape(1, n, k), turned.reshape(1, k, n))
    tiles = ceildiv(n, side)
    for first, grid in launches(tiles * (tiles + 1) // 2, device.adapter.limits.max_grid):
        gram_dense[grid, side, step](
            x, turned, x if c is None else c, out, first, tiles, alpha, beta, added=c is not None and beta != 0
        )
    return out


@held
def _packed(x: PackedRows) -> Tensor:
    """Take the widest unit of rows that the storage lets a block check at once, else a dot a pair.

    Every kernel but the last reads runs of 16 adjacent columns, checks them on the device and merges the original rows
    where a check fails."""
    start = perf_counter_ns()
    device, dtype = x.values.device, x.values.dtype
    if dtype not in _FLOATS:
        raise TypeError(f"la.syrk takes rows of 8, 16 or 32 bit floats, not {dtype}")
    n, width, target = int(x.rows), longest_row(x), device.target
    out = device._empty(T.f32, n, n)
    tiles, runs, rule = ceildiv(n, 16), width // 16, target.rules("syrk")
    aligned = width >= 16 and width % 16 == 0
    metal, single = isinstance(target, Apple), dtype is T.f32
    kind = Dtype.F16 if dtype is T.f16 else Dtype.BF16
    native = dtype in _HALVES and isinstance(target, NV) and target.matrix_depth(kind, kind) == 16
    least = 1 if metal else 16
    if rule == "gfx1201":
        least = 512 if isinstance(x, Bsr) and int(x.block) == 8 else 1000
    if not (
        aligned
        and width <= 64
        and n >= least
        and target.warp_size == 32
        and (isinstance(target, NV | Apple) or rule == "gfx1201")
    ):
        with chosen(start, "syrk", "row intersection", gram_pairs, out, (x,)):
            gram_pairs(x, out, aligned_dot if aligned else merged_dot)
        return out
    grid = Blocks(tiles * (tiles + 1) // 2, threads=32)
    product = MMA[T.f16 if dtype is T.f16 else T.bf16]
    registers = n >= 512 and common_rows(x) >= 8 and (native or single or (metal and dtype in _HALVES))
    if not registers or not isinstance(target, NV | Apple):
        height = min(16, 4 * ceildiv(n, 4))
        grid = Blocks(grid.x, threads=16 * height)
        with chosen(start, "syrk", "tiled row intersection", gram_tiles, out, (x,), grid):
            gram_tiles(x, out, tiles, runs, height, launch=grid)
        return out
    inline = width <= 32 and n < 2048 and rule in ("sm_86", "sm_120a")
    if inline and isinstance(x, Csr | Coo) and x.values.shape[0] == n * width and (native or rule == "sm_86"):
        region = 4 if native else 2
        regions = ceildiv(tiles, region)
        grid = Blocks(regions * (regions + 1) // 2, threads=32 * region**2)
        with chosen(start, "syrk", "inline row panels", gram_rows, out, (x,), grid):
            gram_rows(x, out, regions, runs, product, native, region, launch=grid)
    elif inline and isinstance(x, Bsr) and int(x.block) in (2, 4, 8, 16):
        with chosen(start, "syrk", "inline BSR panels", gram_bsr, out, (x,), grid):
            gram_bsr(x, out, tiles, runs, product, native, int(x.block), launch=grid)
    elif isinstance(x, Ell) and width <= 32 and rule in ("sm_86", "sm_120a") and n < (2048 if single else LONG):
        compact = single and rule == "sm_120a"
        load = short_value if native or compact else ell_value
        with chosen(start, "syrk", "inline ELL panels", gram_ell, out, (x,), grid):
            gram_ell(x, out, tiles, runs, product, load, native, compact, launch=grid)
    else:
        packed = device._empty(dtype, *((tiles * 16, width) if native else (width, tiles * 16)))
        keys = device._empty(T.u32, tiles, runs + 1)
        private_workspace(packed, keys)
        long = n >= LONG and width <= 32
        exchange = long and dtype in (target.measured("syrk", _EXCHANGED) or ())
        order = grouped_triangle if long and native and rule == "sm_86" else triangle
        with chosen(start, "syrk", "checked register panels", gram_panels, out, (x,), grid):
            check_tiles(x, packed, keys, 16, width, 256, True, not native, launch=Blocks(tiles, threads=256))
            gram_panels(x, packed, keys, out, tiles, runs, order, product, native, exchange, launch=grid)
    return out
