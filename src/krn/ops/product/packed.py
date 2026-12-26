"""The product of a compressed matrix and a dense one: which kernel runs, by what the packing measured of its rows."""

from time import perf_counter_ns

from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import node
from ...facts.targets import AMD, NV, Apple, Dtype, Feature, Target
from ...frontend.geometry import Blocks
from ...frontend.kernel import Kernel
from ...frontend.memory import Matrix
from ...frontend.tensor import Tensor
from ...la.sparse import NM, Bsr, Coo, Csr, Ell, Rows, spmm
from ...la.sparse.rows import (
    check_tiles,
    common_rows,
    longest_row,
    spmm_block_panel,
    spmm_blocks,
    spmm_checked_tiles,
    spmm_group,
    spmm_lanes,
    spmm_paired_lanes,
    spmm_panel,
    spmm_split,
    spmm_tiles,
)
from ...lang.nv import nm_matmul
from ...lang.nv.blocks import spmm_mma
from ...lang.nv.fragments import MMA, Fused
from ...lang.nv.halves import spmm_halves
from ...lang.nv.panels import spmm_eight, spmm_paired
from ...lang.nv.staged import spmm_staged
from ...lang.nv.tiles import spmm_ahead_f32, spmm_direct_f32, spmm_staged_f32
from ...lang.nv.words import spmm_keys, spmm_pairs
from ...runtime.settings import retained
from ...runtime.validate import check_write
from ...runtime.words import as_words, has_vector_rows, word_access
from ...types import u32
from ...types.numbers.floating import FloatingPoint, bf16, f16, f32, f64, name_of, product_type, widens_to
from ..candidates import NoCandidate
from ..held import chosen, held
from ..row_schedule import RowWork
from .arguments import call_place

type Sizes = tuple[int | bool | Fused, ...]
type Dtypes = tuple[type[FloatingPoint], type[FloatingPoint], type[FloatingPoint]]

APPLE = "apple_m4"
STAGED = frozenset({"sm_90a", "sm_120a"})
"""The cards that whole tiles in shared memory were timed on, not those that adopted their rules."""
MOST_BLOCKS = 65535
WIDE = 1024
SHORT = 1 << 16
WORD = 0xFFFFFFFF
CHECK_THREADS = 256
UNIT_REGISTERS = 65536
VECTOR_WARPS = {"gfx1201": 1, "sm_86": 1, "sm_89": 8, "sm_120a": 1, APPLE: 4}
"""The warps of a block that give each lane a whole result row of up to 16 columns, on the cards where that wins."""


@node
class Cut:
    """A kernel, the rows, columns and warps of its block, and what follows the operands among its arguments."""

    kernel: Kernel[..., None]
    rows: int
    columns: int
    warps: int
    sizes: Sizes
    reads_words: bool = False
    writes_words: bool = False


@node
class Product:
    """What the rules read of a product, without touching a device buffer."""

    target: Target
    dtypes: Dtypes
    keys: int
    width: int
    work: RowWork
    layout: str
    side: int
    common: int
    tile_side: int
    units: int
    fits_units: bool
    words: bool
    vectors: bool

    @classmethod
    def of(cls, matrix: Rows, x: Matrix, out: Matrix) -> Product:
        target, dtype = x.device.target, x.dtype
        nv, half = isinstance(target, NV), dtype in (f16, bf16)
        blocked = isinstance(matrix, Bsr)
        return cls(
            target=target,
            dtypes=(matrix.values.dtype, dtype, out.dtype),
            keys=x.shape[0],
            width=x.shape[1],
            work=RowWork(out.shape[0], matrix.values.shape[0], longest_row(matrix)),
            layout=type(matrix).__name__,
            side=int(matrix.block) if blocked else 0,
            common=common_rows(matrix),
            tile_side=int(matrix.tile_side) if isinstance(matrix, Bsr | Coo | Csr | Ell) else 0,
            units=x.device.adapter.limits.compute_units or 0,
            fits_units=matrix.values.layout.unit_axis == 0 and x.layout.unit_axis == out.layout.unit_axis == 1,
            words=nv and half and word_access(x) == "aligned",
            vectors=nv and blocked and has_vector_rows(x) and word_access(out) == "aligned",
        )

    @property
    def arch(self) -> str:
        """The architecture whose measured rules the product follows."""
        return self.target.rules("spmm")

    @property
    def half(self) -> bool:
        return self.dtypes[0] in (f16, bf16)

    @property
    def ordered(self) -> bool:
        return self.layout == Coo.__name__

    @property
    def searched(self) -> bool:
        """Whether the lanes of a warp look for the ends of an uneven coordinate row together."""
        return self.ordered and self.work.uneven

    @property
    def narrow(self) -> bool:
        return self.width <= 128

    @property
    def grouped(self) -> bool:
        """Whether every eight adjacent rows were packed with the same keys."""
        return max(self.side, self.common) >= 8 and self.work.rows % 8 == 0

    def blocks(self, cut: Cut) -> int:
        return ceildiv(self.work.rows, cut.rows) * ceildiv(self.width, cut.columns)

    def grid(self, cut: Cut) -> Blocks:
        threads = cut.warps * self.target.warp_size
        return Blocks(ceildiv(self.work.rows, cut.rows), ceildiv(self.width, cut.columns), threads=threads)


def _panel(p: Product, parts: int, stripes: int = 4, chains: int = 1) -> Cut:
    """One row a block, its keys split over `parts` warps of `stripes` columns a lane."""
    return Cut(spmm_panel, 1, stripes * 32, parts, (parts, stripes, p.searched, chains))


def _shared_rows(p: Product, parts: int, *, clamp: bool = False) -> Cut:
    """Eight rows a block that read each row of the right operand once, after the block checked that they still list
    the same keys."""
    sizes = parts, 4, 8, p.layout == "Ell", p.side or 1, p.searched, clamp
    return Cut(spmm_group, 8, 128, parts, sizes)


def _stored(p: Product, height: int, parts: int = 4, stripes: int = 4, window: int = 1, *, spread: bool = False) -> Cut:
    """`height` rows of one stored block, `window` keys a step, each weight broadcast from a lane when `spread`."""
    sizes = p.side, parts, stripes, height, window, spread
    return Cut(spmm_block_panel, height, stripes * 32, parts, sizes)


def _larger(p: Product, base: Cut, larger: Cut) -> Cut:
    """The larger tile where it still gives three blocks to each unit and launches no more columns."""
    columns = [ceildiv(p.width, cut.columns) * cut.columns for cut in (larger, base)]
    return larger if p.units and p.blocks(larger) >= 3 * p.units and columns[0] <= columns[1] else base


def _cut(p: Product) -> Cut | None:
    """The kernel measured fastest for the shape on its card, or None where one lane a value or a row split stands."""
    dtype = p.dtypes[0]
    if p.dtypes != (dtype,) * 3 or dtype is f64 or p.target.warp_size != 32 or not 0 < p.work.rows <= 0x7FFFFFFF:
        return None
    if p.arch in VECTOR_WARPS and 0 < p.width <= 16:
        return _vectors(p) if p.work.extent >= 128 else None
    thor = p.arch == "sm_110a"
    if (
        p.arch not in (APPLE, "sm_86", "sm_110a", "sm_120a")
        or p.work.extent < (256 if thor else 128)
        or not 64 < p.width <= MOST_BLOCKS * 32
        or (thor and p.narrow and not p.half)
        or (p.side and (p.side not in (2, 4, 8, 16) or p.work.rows % p.side))
    ):
        return None
    if p.arch == APPLE:
        cut = _apple(p) if p.work.extent >= 256 else None
    else:
        cut = _tensor_cores(p) if p.half else _nv_f32(p)
    if cut is not None:
        return cut
    return _block_rows(p) if p.side else _rows(p)


def _vectors(p: Product) -> Cut:
    """A lane holds whole values of a result row of up to 16 columns, for rows long enough to fill the warp."""
    rows, warps = 1, VECTOR_WARPS[p.arch]
    paired = p.arch == "sm_89" or (p.arch == "sm_86" and p.ordered)
    if p.arch == APPLE:
        rows = {"Ell": 2, "Coo": 8}.get(p.layout, 4)
    elif p.arch == "gfx1201":
        warps = 16 if p.layout == "Ell" or p.ordered else 1
    elif p.arch == "sm_89":
        warps = 2 if p.side else 8
    elif p.layout == "Ell":
        rows, warps = 2, 4
    elif p.ordered:
        warps = 2
    kernel = spmm_paired_lanes if paired and p.width % 2 == 0 else spmm_lanes
    scatter = p.arch in ("sm_86", "sm_120a")
    return Cut(kernel, rows * warps, p.width, warps, (p.width, rows, rows == 1 and p.searched, scatter))


def _rows(p: Product) -> Cut:
    if p.arch == "sm_110a":
        return _panel(p, 4 if p.layout == "Ell" else 2)
    if p.half and p.narrow and p.grouped and p.arch != APPLE:
        return _shared_rows(p, 8)
    return _panel(p, 4 if p.arch == "sm_120a" and p.layout == "Csr" and p.narrow else 2)


def _block_rows(p: Product) -> Cut:
    thor = p.arch == "sm_110a"
    if p.narrow and (p.side == 2 or (thor and p.side == 4)):
        return _stored(p, 2)
    base = _stored(p, 2, 2, 2) if p.side == 2 else _stored(p, 4, 4, 2)
    if thor and p.half and p.side <= 4:
        return _larger(p, base, _stored(p, p.side, 8 // p.side, 8, p.side))
    return base


def _apple(p: Product) -> Cut | None:
    if not p.grouped:
        return _panel(p, 4, chains=4) if p.narrow and not p.side else None
    side = p.side if p.side >= 8 else p.tile_side
    rows, slots, longest = p.work.rows, p.work.slots, p.work.longest
    whole = p.side >= 8 or (side in (8, 16) and rows % side == 0 and longest % side == 0 and slots == rows * longest)
    if not (whole and p.fits_units and (columns := _tile_columns(p))):
        return None if p.side >= 8 else _shared_rows(p, 4, clamp=p.narrow)
    chains = 4 if p.narrow and not p.half else 1
    tail = p.width % columns
    kernel = spmm_tiles if p.side >= 8 else spmm_checked_tiles
    return Cut(kernel, side, columns, 1, (side, columns, chains, tail if 0 < tail < 8 else 8))


def _tile_columns(p: Product) -> int:
    """The columns a SIMD-group multiplies at once, 0 where no whole number of them covers the result."""
    if not p.narrow:
        return next((each for each in (64, 40, 32) if p.width % each == 0), 64 if p.width > WIDE else 0)
    whole = p.width - p.width % 8
    return next(each for each in ((64, 48, 40, 32, 24, 16, 8) if p.half else (24, 16, 8)) if whole % each == 0)


def _nv_f32(p: Product) -> Cut | None:
    short = p.arch == "sm_120a" and p.narrow and not p.side
    if not p.grouped or p.work.extent < 256 or (p.narrow and not (p.side >= 8 or short or p.searched)):
        return None
    if p.side < 8:
        return _shared_rows(p, 8 if short or p.work.uneven else 4)
    if p.narrow:
        height = 8 if p.arch == "sm_86" else 4
        return _stored(p, height, window=32 // height, spread=True)
    if p.vectors and p.target.arch in STAGED:
        return _staged_f32(p)
    base = _stored(p, 8)
    return _larger(p, base, _stored(p, 16, window=2)) if p.side == 16 else base


def _staged_f32(p: Product) -> Cut:
    """Whole tiles in shared memory, by how the grid's blocks fill the device.

    The timings are of 1,024 rows on the RTX 5080 and the GH200 (2026-12-19). A 16-row tile keeps the next tile's
    copies in flight, 44.6 us against 48.5 for 2,000 features on the RTX 5080 and 52.9 against 55.6 for 3,000 on the
    GH200, except where the units hold every block at once with one buffer and not with two: 24.7 us against 27.1 for
    1,000 features on the RTX 5080, the one such grid of 14 timed on the two cards. A unit holds the blocks its shared
    memory and its registers allow, and the two kernels compiled to 95 and 113 registers a thread (Nsight Compute,
    sm_120a). An 8-row tile reads B into registers from 64 blocks a unit, 97.7 us against 103.4 at 72 and 313 against
    359 at 239 on the RTX 5080 and 195 against 198 at 152 on the GH200, and keeps its copies in flight below, 73.2
    against 75.4 at 49. A device that names no unit count reads as one with no room."""
    side, pad = p.side, p.width % 8
    blocks = p.work.rows // side * ceildiv(p.width, 64)
    if side == 8 and blocks >= 64 * p.units:
        return Cut(spmm_direct_f32, side, 64, 1, (side,), reads_words=True, writes_words=True)
    one, threads, shared = 4 * side * (side + 64 + pad), UNIT_REGISTERS // 32, p.target.shared_bytes
    ahead, resident = (
        p.units * min(shared // (buffers * one), threads // registers) for buffers, registers in ((2, 113), (1, 95))
    )
    kernel = spmm_staged_f32 if side == 16 and ahead < blocks <= resident else spmm_ahead_f32
    return Cut(kernel, side, 64, 1, (side, pad))


def _tensor_cores(p: Product) -> Cut | None:
    """Warp products of half types, for rows of one key list or a right operand read by words."""
    rows, side = p.work.rows, p.side
    eights = p.common == 8 and rows % 8 == 0
    widest = MOST_BLOCKS * 16 if side or p.common == 8 else 128 if p.layout == "Ell" else WIDE
    if (
        p.width > widest
        or p.work.extent < 256
        or max(rows, p.keys, p.work.slots) > WORD
        or (not side and not p.narrow and p.common == 1 and p.keys > SHORT)
    ):
        return None
    if side == 16:
        return _sixteen(p)
    if side in (2, 4):
        return _eight(p) if eights and (p.arch == "sm_120a" or not p.narrow) else None
    if side == 8:
        return _eight(p)
    listed = p.layout == "Csr" or not p.narrow or (p.arch != "sm_110a" and p.searched)
    return _eight(p) if eights and listed else _words(p)


def _fragments(p: Product, parts: int, count: int, *, packed: bool = False) -> Cut:
    """`count` fragments of the result a warp, each 128 values, with a row's keys split over `parts` warps."""
    if p.side == 16:
        return Cut(spmm_mma, 16, 8 * count, parts, (MMA[p.dtypes[0]], parts, count))
    sizes = MMA[p.dtypes[0]], parts, count, p.side or 1, p.ordered, p.layout == "Ell", packed
    return Cut(spmm_eight, 8, 16 * count, parts, sizes, reads_words=packed)


def _alone(p: Product) -> Cut | None:
    """One warp a panel, with no merge, where such panels fill the units, over sixteen rows at a time if they can."""
    if p.narrow or p.work.uneven or not p.units:
        return None
    reuse = p.arch == "sm_120a" and p.side != 16
    least = (8 if reuse else 32) * p.units
    eighths = p.arch == "sm_86" or p.layout in ("Csr", "Ell") or p.side == 4
    single = _fragments(p, 1, 8 if eighths else 4)
    if p.blocks(single) < least:
        return None
    if p.side == 16 or p.work.rows % 16:
        return single
    wide = reuse and not p.side
    count = 8 if wide else 4 if p.side or (p.arch == "sm_86" and p.layout == "Csr") else 6
    chunk = 8 if reuse and (p.layout == "Csr" or p.ordered or p.side == 4) else 1
    sizes = MMA[p.dtypes[0]], count, p.side or 1, p.ordered, p.layout == "Ell", chunk
    pair = Cut(spmm_paired, 16, 16 * count, 1, sizes)
    return pair if p.blocks(pair) >= (6 * p.units if wide else least) else single


def _sixteen(p: Product) -> Cut:
    if p.narrow:
        short = {"sm_110a": (2, 3), "sm_120a": (4, 2)}.get(p.arch) if p.work.extent < 512 else None
        return _fragments(p, *(short if short and not p.work.uneven else (4, 4)))
    if p.vectors and p.target.arch in STAGED:
        return Cut(spmm_staged, 16, 64, 1, (MMA[p.dtypes[0]], 8, 16 - p.width % 16), writes_words=True)
    if p.arch == "sm_86":
        return _fragments(p, 1, 8)
    return _alone(p) or _fragments(p, 4, 2)


def _eight(p: Product) -> Cut:
    if (alone := _alone(p)) is not None:
        return alone
    newest, oldest, uneven = p.arch == "sm_120a", p.arch == "sm_86", p.work.uneven
    if p.ordered:
        return _fragments(p, *((4, 4) if p.narrow else (1, 8) if oldest else (2, 4)))
    if not p.narrow:
        if newest and (p.side or p.layout == "Ell"):
            return _fragments(p, 4, 8 // (p.side or 1) if p.side != 8 else 2)
        return _fragments(p, *(((4, 4) if uneven else (1, 8)) if oldest else ((4, 8) if uneven else (2, 8))))
    if newest and p.side in (2, 4):
        return _fragments(p, 4, 8)
    if newest and p.layout == "Csr" and not uneven:
        return _fragments(p, 4, 4, packed=p.words and p.keys * (p.width // 4) <= WORD)
    if oldest or (newest and uneven):
        return _fragments(p, 4, 2)
    if p.side:
        return _fragments(p, 4, 4)
    return _fragments(p, 2 if uneven and p.arch == "sm_110a" else 4, 8)


def _words(p: Product) -> Cut | None:
    """Independent rows that broadcast each key and value and read the right operand by 8 bytes."""
    words = p.keys * (p.width // 4)
    if not p.words or words > WORD:
        return None
    if not p.narrow:
        if p.common != 1:
            return None
        warps = 16 if p.arch == "sm_86" else 8
        window = 4 if p.arch == "sm_120a" and p.layout == "Csr" else warps
        return Cut(spmm_keys, warps, 128, warps, (1, window), reads_words=True)
    if words > SHORT or (p.layout != "Csr" and p.common != 1):
        return None
    if p.arch == "sm_86" and p.layout == "Csr":
        rows = 16 if not p.work.uneven and 8 * p.units < p.work.rows <= 16 * p.units else 8
        return Cut(spmm_halves, rows, 128, rows, (4, 4), reads_words=True)
    window = {"sm_86": 4, "sm_120a": 8, "sm_110a": 16}[p.arch]
    return Cut(spmm_pairs, 2, 128, 2, (1, window), reads_words=True)


def _splits(p: Product) -> bool:
    """Whether four warps share each row, for rows that give every lane enough slots."""
    least = 8 if isinstance(p.target, Apple) else 32 if isinstance(p.target, AMD) else 64
    return (
        isinstance(p.target, Apple | AMD | NV)
        and p.dtypes == (p.dtypes[0],) * 3
        and (p.dtypes[0] is f32 or (p.half and p.arch in (APPLE, "sm_86", "sm_120a")))
        and 0 < p.work.rows <= 0x7FFFFFFF
        and p.target.warp_size == 32 <= p.width <= MOST_BLOCKS * 32
        and p.work.reaches(least)
    )


def _refuse(target: Target, dtypes: Dtypes) -> None:
    """Refuse a product that no kernel of ours holds, naming the types."""
    names = ", ".join(name_of(dtype) for dtype in dtypes)
    if bf16 in dtypes and Dtype.BF16 not in target.storage:
        raise NoCandidate(f"{target.arch} lacks bf16 storage for {names}")
    if f64 in dtypes and not target.has(Feature.FLOAT64):
        raise NoCandidate(f"a sparse product of {names} needs float64, which {target.arch} lacks")
    if not set(dtypes) <= {f16, bf16, f32, f64} or not all(widens_to(dtype, dtypes[2]) for dtype in dtypes[:2]):
        raise NoCandidate(f"a sparse product takes f16, bf16, f32 or f64 operands that its result holds, not {names}")


def _shape(matrix: Rows | NM, x: Tensor, out: Tensor | None) -> tuple[int, int]:
    rows, columns = int(matrix.rows), int(matrix.columns)
    if isinstance(matrix, Bsr) and ((side := int(matrix.block)) <= 0 or rows % side or columns % side):
        raise ValueError("BSR requires a positive block side dividing both dimensions")
    if len(x.shape) != 2 or x.shape[0] != columns:
        raise ValueError(f"a {rows} by {columns} sparse matrix does not multiply a {x.shape} operand")
    shape = rows, x.shape[1]
    if out is not None:
        if out.shape != shape:
            raise ValueError(f"the product takes an output of {shape}, got {out.shape}")
        check_write("out", out)
    return shape


def structured(matrix: NM, x: Matrix, out: Matrix | None = None) -> Matrix:
    """The product of a 2:4 matrix on sparse tensor cores, which writes f32 unless `out` holds the operands' type."""
    return nm_matmul(matrix, x, out=out)


@held
@retained
def packed(matrix: Rows, x: Matrix, *, out: Matrix | None = None) -> Matrix:
    """matrix @ x, queued on the current stream, into `out` or a new matrix."""
    start = perf_counter_ns()
    device, _ = call_place(matrix.values, x, out)
    shape = _shape(matrix, x, out)
    dtype = product_type(matrix.values.dtype, x.dtype) if out is None else out.dtype
    _refuse(device.target, (matrix.values.dtype, x.dtype, dtype))
    result = device._empty(dtype, *shape) if out is None else out
    p = Product.of(matrix, x, result)
    if (cut := _cut(p)) is None:
        _generic(start, p, matrix, x, result)
        return result
    grid = p.grid(cut)
    with chosen(start, "spmm", "ours", cut.kernel, result, (matrix, x), grid):
        if cut.kernel in (spmm_tiles, spmm_checked_tiles):
            _tiles(p, cut, grid, matrix, x, result)
        else:
            right = as_words(x) if cut.reads_words else x
            left = as_words(result) if cut.writes_words else result
            cut.kernel(matrix, right, left, *cut.sizes, launch=grid)
    return result


def _generic(start: int, p: Product, matrix: Rows, x: Matrix, out: Matrix) -> None:
    """The kernels of any shape: two rows of a stored block a thread, four warps a row, or a thread a value."""
    if p.side in (2, 4, 8, 16) and p.dtypes == (f32,) * 3:
        with chosen(start, "spmm", "ours", spmm_blocks, out, (matrix, x)):
            spmm_blocks(matrix, x, out, p.side)
    elif not p.side and _splits(p):
        grid = Blocks(p.work.rows, ceildiv(p.width, 32), threads=128)
        with chosen(start, "spmm", "ours", spmm_split, out, (matrix, x), grid):
            spmm_split(matrix, x, out, 4, launch=grid)
    else:
        with chosen(start, "spmm", "ours", spmm, out, (matrix, x)):
            spmm(matrix, x, out)


def _tiles(p: Product, cut: Cut, grid: Blocks, matrix: Rows, x: Matrix, out: Matrix) -> None:
    """Whole tiles in the matrix unit, checked first where the packing found them in rows of keys."""
    side, rest = cut.rows, cut.sizes[1:]
    if isinstance(matrix, Bsr) and p.side >= 8:
        values = matrix.values.reshape(-1, side)
        spmm_tiles(values, matrix.indptr, matrix.indices, x, out, side, *rest, launch=grid)
        return
    rows, length = p.work.rows, p.work.longest
    groups, reorder = rows // side, p.layout in ("Bsr", "Ell")
    keys = x.device._empty(u32, groups, 1 + length // side)
    values = x.device._empty(p.dtypes[0], rows, length) if reorder else matrix.values.reshape(rows, length)
    checks = Blocks(groups, threads=CHECK_THREADS)
    check_tiles(matrix, values, keys, side, length, CHECK_THREADS, reorder, launch=checks)
    spmm_checked_tiles(matrix, values, keys, x, out, side, length, *rest, launch=grid)
