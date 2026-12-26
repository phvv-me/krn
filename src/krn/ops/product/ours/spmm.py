from collections.abc import Callable
from dataclasses import replace
from typing import Literal

from .... import tracing
from ...._internals.dataclass import node
from ....compiler.layout import SHARED_ALIGNMENT
from ....facts.targets import AMD, NV, Apple, Target
from ....frontend.geometry import Blocks
from ....frontend.kernel import Kernel
from ....frontend.tensor import Tensor
from ....la.sparse import NM, Bsr, Coo, Rows, clear, spgemm, spmm
from ....la.sparse.rows import (
    check_tiles,
    spmm_block_panel,
    spmm_blocks,
    spmm_checked_tiles,
    spmm_coo,
    spmm_group,
    spmm_lanes,
    spmm_paired_lanes,
    spmm_panel,
    spmm_split,
    spmm_tiles,
)
from ....lang.nv.blocks import spmm_mma_bf16, spmm_mma_f16
from ....lang.nv.halves import spmm_halves
from ....lang.nv.panels import (
    spmm_bsr8_bf16,
    spmm_bsr8_f16,
    spmm_eight_bf16,
    spmm_eight_f16,
    spmm_paired_bf16,
    spmm_paired_f16,
)
from ....lang.nv.staged import spmm_staged_bf16, spmm_staged_f16
from ....lang.nv.tiles import spmm_ahead_f32, spmm_direct_f32, spmm_staged_f32
from ....lang.nv.words import spmm_keys, spmm_pairs, spmm_words
from ....runtime.api import Stream
from ....runtime.words import as_words
from ....structure import Constraint
from ....types import u32
from ....types.numbers.floating import bf16, f16, f32
from ...candidates import Op, Origin, Problem, RowCandidate, RowOperands, SpmmCandidate, SpmmOperands
from ...guards import guarded
from ...row_schedule import RowWork, shared_allocation
from . import version
from .spmv import sparse_refusal

MAX_GRID_Y = 65535
ORDERED_COO = "OrderedCoo"
APPLE_M4 = "apple_m4"
ROW_LAYOUTS = ("Csr", "Ell", ORDERED_COO)
PARTS = 4
VECTOR_SLOTS = 128
KEY_BATCHES = 4
WIDE_COLUMNS = 1024
CHECK_THREADS = 256
STAGED_TILES = frozenset({"sm_90a", "sm_120a"})
UNIT_REGISTERS = 65536


def _lane_work(problem: Problem, columns: int, load_bytes: int) -> tuple[tuple[str, int], ...]:
    """The rows a group shares, the columns a lane owns and the bytes one of its loads of B reads."""
    return (("common_rows", problem.common_rows), ("columns_per_lane", columns), ("rhs_load_bytes", load_bytes))


def _narrow(target: Target, width: int) -> bool:
    return target.rules("spmm") in (APPLE_M4, "gfx1201", "sm_86", "sm_89", "sm_120a") and 0 < width <= 16


def _threshold(target: Target, width: int) -> int:
    if _narrow(target, width):
        return VECTOR_SLOTS
    if isinstance(target, Apple):
        return 8
    if isinstance(target, AMD):
        return 32
    return 64 if isinstance(target, NV) else 0


def _work(problem: Problem) -> RowWork:
    rows, _, slots, _ = problem.shape
    return RowWork(rows, slots, problem.longest)


def _vector_limits(problem: Problem, width: int) -> tuple[Constraint, ...]:
    """A lane holds a whole output row of up to 16 columns, for rows long enough to fill the warp."""
    return (
        Constraint("vector_features", width, maximum=16),
        Constraint("row_work", _work(problem).extent, minimum=VECTOR_SLOTS),
    )


def _uses_thor_panel(problem: Problem, target: Target) -> bool:
    width = problem.shape[3]
    return (
        target.rules("spmm") == "sm_110a"
        and width > 64
        and (problem.dtypes[0] in (f16, bf16) or (width > 128 and problem.dtypes[0] == f32))
        and _work(problem).reaches(256)
    )


def _split(problem: Problem, target: Target) -> bool:
    rows, _, _, width = problem.shape
    minimum = _threshold(target, width)
    dtype = problem.dtypes[0]
    half = dtype in (f16, bf16) and target.rules("spmm") in (APPLE_M4, "sm_86", "sm_120a")
    return (
        minimum > 0
        and target.warp_size == 32
        and (dtype == f32 or half or _uses_thor_panel(problem, target))
        and problem.dtypes == (dtype, dtype, dtype)
        and 0 < rows <= 0x7FFFFFFF
        and target.warp_size <= width <= MAX_GRID_Y * target.warp_size
        and _work(problem).reaches(minimum)
    )


@node
class PanelShape:
    """Use the same dimensions for launching a panel and explaining it."""

    height: int
    columns: int
    parts: int
    threshold: int
    warps: int = 0
    vote_bytes: int = 0
    scratch_bytes: int = 0
    padding: int | None = None

    def count(self, width: int) -> int:
        return (width + self.columns - 1) // self.columns

    def grid(self, problem: Problem, target: Target) -> Blocks:
        rows, _, _, width = problem.shape
        tiles = (rows + self.height - 1) // self.height
        return Blocks(tiles, self.count(width), threads=(self.warps or self.parts) * target.warp_size)

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        width = problem.shape[3]
        return (
            ("block", problem.block),
            *_work(problem).parameters(),
            ("width", width),
            ("threshold", self.threshold),
            ("accumulator", "f32"),
            ("parts", self.parts),
            ("warp", target.warp_size),
            ("rows_per_block", self.height),
            ("columns_per_warp", self.columns),
            ("column_panels", self.count(width)),
            *self.grid(problem, target).parameters(),
            *shared_allocation(
                4 * self.height * self.columns * self.parts + self.vote_bytes if self.parts > 1 else self.scratch_bytes,
                self.padding,
            ),
            *((("vote_bytes", self.vote_bytes),) if self.vote_bytes else ()),
        )


@node
class WordPanel:
    """Warps broadcast row metadata and read adjacent half values."""

    parts: int
    window: int
    metadata: Literal["offset", "key", "separate"] = "separate"
    groups: int = 1
    warps: int = 2
    block_policy: str = ""

    @classmethod
    def select(cls, target: Target, words: int, problem: Problem) -> WordPanel:
        """Pack offsets only when the entire right operand fits."""
        if words <= 1 << 16:
            if target.rules("spmm") == "sm_86" and problem.layout == "Csr":
                height, reason = _work(problem).block_rows(problem.compute_units, 8, 16)
                return cls(1, 4, metadata="offset", groups=2, warps=height, block_policy=reason)
            window = {"sm_86": 4, "sm_120a": 8, "sm_110a": 16}[target.rules("spmm")]
            return cls(1, window, metadata="offset")
        return cls(2, 16) if target.rules("spmm") == "sm_120a" else cls(1, 8)

    @property
    def kernel(self) -> Kernel[..., None]:
        if self.groups == 2:
            return spmm_halves
        if self.metadata == "key":
            return spmm_keys
        return spmm_pairs if self.metadata == "offset" else spmm_words

    def arguments(self, problem: Problem) -> tuple[int, ...]:
        if self.groups == 2:
            return KEY_BATCHES, self.window
        return self.parts, self.window

    def broadcast(self) -> tuple[tuple[str, str | int], ...]:
        if self.metadata == "key":
            return (("key_bits", 16), ("metadata_policy", "multiply the broadcast key by the word stride"))
        policy = "offset and value in one register" if self.metadata == "offset" else "word offsets exceed 16 bits"
        return (("metadata_policy", policy),)

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        return (
            *self.shape(target).parameters(problem, target),
            *_lane_work(problem, 4 * self.groups, 8),
            ("rhs_words", problem.rhs_words),
            (
                "row_lookup",
                {"Csr": "row pointers", "Ell": "fixed width", ORDERED_COO: "verified bounds or binary search"}[
                    problem.layout
                ],
            ),
            ("slot_stride", problem.shape[0] if problem.layout == "Ell" else 1),
            ("warps_per_block", self.warps),
            *self.placement(problem),
            ("groups_per_warp", self.groups),
            ("lanes_per_group", target.warp_size // self.groups),
            ("keys_per_warp_step", target.warp_size),
            ("partition_merge", "xor16" if self.groups == 2 else "ascending warp rank" if self.parts > 1 else "none"),
            ("prefetch_keys", self.window),
            ("metadata_batches", KEY_BATCHES if self.groups == 2 else 1),
            ("offset_bits", 16 if self.metadata == "offset" else 32),
            ("metadata_shuffles_per_key", 2 if self.metadata == "separate" else 1),
            *self.broadcast(),
            ("key_tail", "interleaved scalar keys" if self.parts > 1 else "scalar keys"),
            ("merge", "xor16" if self.groups == 2 else "warp_zero" if self.parts > 1 else "none"),
            (
                "policy",
                "two groups split the keys"
                if self.groups == 2
                else "split each row"
                if self.parts > 1
                else "one row per warp",
            ),
        )

    def placement(self, problem: Problem) -> tuple[tuple[str, str | int], ...]:
        if not self.block_policy:
            return ()
        return (
            ("compute_units", problem.compute_units),
            ("row_blocks", (problem.shape[0] + self.warps - 1) // self.warps),
            ("block_policy", self.block_policy),
        )

    def shape(self, target: Target) -> PanelShape:
        return PanelShape(self.warps // self.parts, 4 * target.warp_size, self.parts, 256, warps=self.warps)


@node
class Panel:
    """A block splits the slots of a rectangular output panel across warps."""

    parts: int
    stripes: int
    height: int = 1
    guarded: bool = False
    checks: tuple[Constraint, ...] = ()
    window: int = 1
    broadcast: bool = False
    clamp: bool = False

    @property
    def kernel(self) -> Kernel[..., None]:
        if self.guarded:
            return spmm_group
        return spmm_panel if self.height == 1 else spmm_block_panel

    def access(self, problem: Problem) -> tuple[tuple[str, str | int], ...]:
        words = (("rhs_words", problem.rhs_words),) if problem.rhs_words else ()
        if self.guarded:
            return (
                *words,
                ("rhs_tail", "read_last_column" if self.clamp else "predicate"),
                ("fallback_rhs_tail", "predicate"),
            )
        if problem.block and self.height > 1:
            return (
                ("weight_access", "warp_broadcast" if self.broadcast else "lane_load"),
                ("weights_per_warp", self.height * self.window if self.broadcast else 0),
                ("rhs_tail", "read_column_zero" if self.broadcast or self.clamp else "predicate"),
            )
        return words

    def arguments(self, problem: Problem) -> tuple[int, ...]:
        if self.height == 1 and self.window > 1:
            return self.parts, self.stripes, _warp_search(problem, self), self.window
        if self.guarded:
            args = self.parts, self.stripes, self.height, problem.layout == "Ell"
            return *args, problem.block or 1, _warp_search(problem, self), self.clamp
        if _warp_search(problem, self):
            return self.parts, self.stripes, True
        if self.height == 1:
            return self.parts, self.stripes
        args_block = problem.block, self.parts, self.stripes, self.height, self.window
        return *args_block, self.broadcast, self.broadcast, self.broadcast or self.clamp

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        policy = "reuse RHS across stored rows" if self.height > 1 else "reuse slots across output columns"
        if self.height == 1 and self.window > 1:
            policy = "interleave four dot products per column and merge in pairs before the tail"
        elif problem.shape[3] <= 128 and self.window > 1:
            policy = "reuse eight stored rows" if self.height == 8 else "cover the output in one column panel"
        elif self.window > 1 and self.height in (2, 4):
            policy = "unroll the stored block and reuse each key across eight output stripes"
        elif problem.block == 16 and self.window > 1 and self.checks and self.height * self.stripes == 64:
            axis = "rows" if self.height == 16 else "columns"
            policy = f"double {axis} with three blocks per compute unit and no extra stripes"
        if self.guarded:
            policy = "verify shared columns before reusing RHS"
            if self.checks and not problem.block and isinstance(target, NV):
                policy += (
                    ", eight warps for narrow outputs"
                    if problem.shape[3] <= 128
                    else ", eight warps for uneven rows and four for uniform rows"
                )
        return (
            *self.shape(target).parameters(problem, target),
            ("columns_per_lane", self.stripes),
            ("inactive_columns", -problem.shape[3] % (self.stripes * target.warp_size)),
            *self.access(problem),
            ("sums_per_column", self.window if self.height == 1 else 1),
            (
                "sum_order",
                "pair opposite halves before scalar tail" if self.height == 1 and self.window > 1 else "serial",
            ),
            ("keys_per_partition_step", problem.block if self.height > 1 and not self.guarded else 1),
            ("partition_merge", "ascending warp rank"),
            *((("keys_per_step", self.window),) if problem.block else ()),
            ("common_rows", problem.common_rows),
            ("key_check", "block.all over lengths and ordered columns" if self.guarded else "none"),
            ("fallback", "one warp per row" if self.guarded else "none"),
            ("merge", "parallel_rows" if self.guarded or self.height >= 8 or self.broadcast else "warp_zero"),
            *(pair for check in self.checks for pair in check.parameters()),
            ("policy", policy),
        )

    def shape(self, target: Target) -> PanelShape:
        threshold = 256 if target.rules("spmm") == "sm_110a" or (self.guarded and isinstance(target, Apple)) else 128
        vote = 4 * self.parts if self.guarded and isinstance(target, Apple) else 0
        return PanelShape(self.height, self.stripes * target.warp_size, self.parts, threshold, vote_bytes=vote)


@node
class MatrixPanel:
    """Split the reduction across warps. Each fragment covers 128 output elements."""

    parts: int
    panels: int
    kernel: Kernel[..., None]
    policy: str
    height: int = 16
    checks: tuple[Constraint, ...] = ()
    packed: bool = False
    check_chunk: int = 1
    stage_pad: int = 0

    def partition(self, problem: Problem, target: Target) -> MatrixPanel:
        """Skip the shared reduction when independent panels already fill the grid."""
        if problem.shape[3] <= 128 or self.stage_pad:
            return self
        if target.rules("spmm") == "sm_86" and self.height == 16:
            return self
        fragments = (
            8 if target.rules("spmm") == "sm_86" or problem.layout in ("Csr", "Ell") or problem.block == 4 else 4
        )
        candidate = replace(self, parts=1, panels=fragments, policy="one warp per independent output panel")
        grid = candidate.shape(target).grid(problem, target)
        units = problem.compute_units
        reuse = target.rules("spmm") == "sm_120a" and self.height == 8
        minimum = (8 if reuse else 32) * units
        checks = (
            Constraint("compute_units", units, minimum=1),
            Constraint("panel_blocks", grid.x * grid.y, minimum=minimum),
            Constraint("uneven_panel", int(_work(problem).uneven), maximum=0),
        )
        if not all(check.passed for check in checks):
            return replace(self, checks=checks)
        if self.height == 16:
            return replace(candidate, checks=checks)
        wide = reuse and problem.layout in ROW_LAYOUTS
        count = 4 if problem.block or (target.rules("spmm") == "sm_86" and problem.layout == "Csr") else 6
        if wide:
            count = 8
        chunk = 8 if reuse and (problem.layout in ("Csr", ORDERED_COO) or problem.block == 4) else 1
        kernel = spmm_paired_f16 if problem.dtypes[0] is f16 else spmm_paired_bf16
        pair = MatrixPanel(
            1, 2 * count, kernel, "reuse RHS fragments across two verified groups", 16, check_chunk=chunk
        )
        paired = pair.shape(target).grid(problem, target)
        limits = (
            Constraint("pair_tail", problem.shape[0] % 16, maximum=0),
            Constraint("pair_blocks", paired.x * paired.y, minimum=6 * units if wide else minimum),
        )
        return replace(pair if all(c.passed for c in limits) else candidate, checks=checks + limits)

    def arguments(self, problem: Problem) -> tuple[int, ...]:
        if self.stage_pad:
            return self.panels, self.stage_pad
        if self.packed:
            return self.parts, self.panels, 1, False, False, True
        if self.height == 16 and problem.block != 16:
            return (
                self.panels // 2,
                problem.block or 1,
                _warp_search(problem, self),
                problem.layout == "Ell",
                self.check_chunk,
            )
        if problem.layout == "Ell":
            return self.parts, self.panels, 1, False, True
        if _warp_search(problem, self):
            return self.parts, self.panels, 1, True
        if problem.block in (2, 4):
            return self.parts, self.panels, problem.block
        return self.parts, self.panels

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        return (
            *self.shape(target).parameters(problem, target),
            ("fragments_per_warp", self.panels),
            ("instruction", "mma.sync.m16n8k16"),
            ("rhs_transpose", "ldmatrix" if self.stage_pad else "movmatrix"),
            *self.access(problem),
            ("merge", "parallel_columns" if self.parts > 1 else "none"),
            *self.traversal(problem),
            *(pair for check in self.checks for pair in check.parameters()),
            ("policy", self.policy),
        )

    def shape(self, target: Target) -> PanelShape:
        scratch = 512 + 32 * (8 * self.panels + self.stage_pad) + 256 * self.panels if self.stage_pad else 0
        return PanelShape(self.height, 128 // self.height * self.panels, self.parts, 256, scratch_bytes=scratch)

    def access(self, problem: Problem) -> tuple[tuple[str, str | int], ...]:
        if self.stage_pad:
            return (
                ("rhs_load_bytes", 16),
                ("operand_stage", "cp.async"),
                ("staged_row_pad_bytes", 2 * self.stage_pad),
                ("store_bytes", 8),
            )
        if not problem.rhs_words:
            return ()
        return (("rhs_words", problem.rhs_words), ("rhs_load_bytes", 8 if self.packed else 2))

    def traversal(self, problem: Problem) -> tuple[tuple[str, str | int], ...]:
        if problem.block == 16:
            return () if problem.shape[3] > 128 else (("wide_threshold", 512),)
        paired = self.height == 16
        guarded = paired or problem.layout in ROW_LAYOUTS or problem.block in (2, 4)
        fallback = "two eight-row panels" if paired else "one warp per row" if guarded else "none"
        return (
            ("operand_order", "B.T @ A.T"),
            ("value_stride", problem.shape[0] if problem.layout == "Ell" else 1),
            ("common_rows", problem.common_rows),
            ("key_check", "block.all over lengths and ordered columns" if guarded else "none"),
            ("fallback", fallback),
            ("keys_per_check", self.check_chunk if guarded else 0),
            ("fragments_per_group", self.panels // 2 if paired else self.panels),
            ("fallback_key_check", "repeat vote" if paired and problem.block != 8 else "none"),
            ("fallback_row", "one warp per row" if paired and problem.block != 8 else "none"),
            ("key_tail", "zero fill"),
        )


@node
class VectorPanel:
    """Distribute narrow outputs over rows and adjacent columns within each warp."""

    width: int
    rows: int
    warps: int
    pair: bool = False
    scatter: bool = False

    @property
    def columns(self) -> int:
        return 2 if self.pair and self.width % 2 == 0 else 1

    @property
    def kernel(self) -> Kernel[..., None]:
        return spmm_paired_lanes if self.columns == 2 else spmm_lanes

    def arguments(self, problem: Problem) -> tuple[int, ...]:
        return self.width, self.rows, _warp_search(problem, self), self.scatter

    def shape(self, target: Target) -> PanelShape:
        return PanelShape(self.rows * self.warps, self.width, 1, _threshold(target, self.width), warps=self.warps)

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        limits = _vector_limits(problem, self.width)
        if self.pair:
            limits += (Constraint("column_tail", self.width % 2, maximum=0),)
        return (
            *self.shape(target).parameters(problem, target),
            *(pair for limit in limits for pair in limit.parameters()),
            ("warps_per_block", self.warps),
            ("rows_per_warp", self.rows),
            ("columns_per_key", self.columns),
            ("reduction", "reduce_scatter_sum" if self.scatter else "striped_sum"),
            ("result_lanes", self.rows * (self.width if self.scatter else self.columns)),
            ("columns_per_lane", self.width // self.columns),
            ("keys_per_step", target.warp_size // (self.columns * self.rows)),
            ("row_tail", problem.shape[0] % (self.rows * self.warps)),
            ("policy", "interleave row and column sums across lanes"),
        )


@node
class TilePanel:
    """One SIMD group accumulates an indexed output panel."""

    height: int
    columns: int
    item_bytes: int
    checks: tuple[Constraint, ...]
    length: int = 0
    reorder: bool = False
    chains: int = 1

    @property
    def kernel(self) -> Kernel[..., None]:
        return spmm_checked_tiles if self.length else spmm_tiles

    def shape(self, target: Target) -> PanelShape:
        metadata = (1 if self.length else 2) * 32 * 4 + 8 * self.chains
        stages = self.height * (self.height + self.columns) * self.item_bytes
        fragments = self.chains * self.height * self.columns * 4 if self.chains > 1 else 8 * 8 * 4
        return PanelShape(
            self.height,
            self.columns,
            1,
            256,
            scratch_bytes=metadata + fragments + stages,
            padding=self.chains * (-8 % SHARED_ALIGNMENT),
        )

    def tail_lanes(self, problem: Problem) -> int:
        """Count scalar columns in a partial 8-column fragment."""
        tail = problem.shape[3] % self.columns
        return tail if tail < 8 else 0

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        tail = problem.shape[3] % self.columns
        lanes = self.tail_lanes(problem)
        edge = "scalar fma" if lanes else "staged fragment" if tail else "none"
        return (
            *self.shape(target).parameters(problem, target),
            *self.validation(problem, target),
            ("instruction", "simdgroup_multiply_accumulate"),
            ("column_tail", tail),
            ("tail_instruction", edge),
            ("tail_fma_chains", 8 if lanes else 0),
            ("tail_lanes_per_row", lanes),
            ("tail_warp_steps", (self.height * lanes + target.warp_size - 1) // target.warp_size),
            ("fragment_chains", self.chains),
            ("fragments_per_warp", self.height * self.columns // 64),
            ("operand_access", "indexed device tiles with staged bounds fallback"),
            ("merge", "pair opposite halves" if self.chains > 1 else "none"),
            *(pair for check in self.checks for pair in check.parameters()),
            ("policy", "keep full indexed panels in SIMD group fragments"),
        )

    def validation(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        if not self.length:
            return ()
        groups = problem.shape[0] // self.height
        return (
            ("key_check", "verify live row bounds and consecutive aligned columns"),
            ("fallback", "independent row traversal for a changed group"),
            ("validation.kernel", check_tiles.name),
            *((f"validation.{key}", value) for key, value in Blocks(groups, threads=CHECK_THREADS).parameters()),
            ("validation.shared_bytes", CHECK_THREADS // target.warp_size * 4),
            ("tile_index_bytes", 4 * groups * (1 + self.length // self.height)),
            ("reorder_bytes", problem.shape[2] * self.item_bytes if self.reorder else 0),
            ("stored_columns", self.length),
        )

    def calls(self, problem: Problem, target: Target, matrix: Rows, x: Tensor, out: Tensor) -> tuple[_Call, ...]:
        launch = self.shape(target).grid(problem, target)
        panel = self.columns, self.chains, self.tail_lanes(problem) or 8
        if not self.length:
            assert isinstance(matrix, Bsr)
            values = matrix.values.reshape(-1, self.height)
            args = (values, matrix.indptr, matrix.indices, x, out, self.height, *panel)
            return ((self.kernel, args, launch),)
        rows = problem.shape[0]
        groups = rows // self.height
        keys = x.device._empty(u32, groups, 1 + self.length // self.height)
        values = (
            x.device._empty(matrix.values.dtype, rows, self.length)
            if self.reorder
            else matrix.values.reshape(rows, self.length)
        )
        verify = (matrix, values, keys, self.height, self.length, CHECK_THREADS, self.reorder)
        multiply = (matrix, values, keys, x, out, self.height, self.length, *panel)
        return (
            (check_tiles, verify, Blocks(groups, threads=CHECK_THREADS)),
            (self.kernel, multiply, launch),
        )


@node
class StagedPanel:
    """One warp a block multiplies whole single-precision tiles by 64 columns of B.

    form: `one` stages a tile and its rows of B in shared memory, `ahead` keeps the next tile's copies in flight in a
        second buffer, and `direct` stages the tile alone and reads B into registers as 8-byte words.
    pad: the elements a staged row of B is lengthened by, so it keeps its source's place in a 32-byte sector.
    """

    side: int
    pad: int
    form: Literal["one", "ahead", "direct"]
    checks: tuple[Constraint, ...] = ()

    @classmethod
    def fitted(cls, problem: Problem, target: Target, checks: tuple[Constraint, ...]) -> StagedPanel:
        """Pick the form by how the grid's blocks fill the device.

        The timings are of 1,024 rows on the RTX 5080 and the GH200 (2026-12-19). A 16-row tile keeps copies in
        flight, 44.6 us against 48.5 for 2,000 features on the RTX 5080 and 52.9 against 55.6 for 3,000 on the GH200,
        except where the units hold every block at once with one buffer and not with two: 24.7 us against 27.1 for
        1,000 features on the RTX 5080, the one such grid of 14 timed on the two cards. A unit holds the blocks its
        shared memory and its registers allow, and the two kernels compiled to 95 and 113 registers a thread (Nsight
        Compute, sm_120a). An 8-row tile reads B into registers from 64 blocks a
        unit, 97.7 us against 103.4 at 72 and 313 against 359 at 239 on the RTX 5080 and 195 against 198 at 152 on
        the GH200, and keeps its copies in flight below, 73.2 against 75.4 at 49. A device that names no unit count
        reads as one with no room."""
        side, width = problem.block, problem.shape[3]
        pad = width % 8
        blocks = problem.shape[0] // side * ((width + 63) // 64)
        if side == 8:
            return cls(side, pad, "direct" if blocks >= 64 * problem.compute_units else "ahead", checks)
        one = 4 * side * (side + 64 + pad)
        threads = UNIT_REGISTERS // target.warp_size
        resident = problem.compute_units * min(target.shared_bytes // one, threads // 95)
        ahead = problem.compute_units * min(target.shared_bytes // (2 * one), threads // 113)
        return cls(side, pad, "one" if ahead < blocks <= resident else "ahead", checks)

    @property
    def kernel(self) -> Kernel[..., None]:
        return {"one": spmm_staged_f32, "ahead": spmm_ahead_f32, "direct": spmm_direct_f32}[self.form]

    @property
    def packed(self) -> bool:
        """Whether B and the result are read and written through their 8-byte word views."""
        return self.form == "direct"

    def arguments(self, problem: Problem) -> tuple[int, ...]:
        return (self.side,) if self.packed else (self.side, self.pad)

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        stage = {"one": "cp.async", "ahead": "cp.async, one tile ahead", "direct": "cp.async tile, B in registers"}
        return (
            *self.shape(target).parameters(problem, target),
            ("tile_form", self.form),
            ("compute_units", problem.compute_units),
            ("unit_shared_bytes", target.shared_bytes),
            ("unit_registers", UNIT_REGISTERS),
            *_lane_work(problem, 2 if self.packed else 4, 8 if self.packed else 16),
            ("operand_stage", stage[self.form]),
            *((("store_bytes", 8),) if self.packed else (("staged_row_pad_bytes", 4 * self.pad),)),
            ("weight_access", "shared_vector_load"),
            ("keys_per_step", 1),
            ("merge", "none"),
            *(pair for check in self.checks for pair in check.parameters()),
            ("policy", "one warp multiplies whole tiles by 64 columns"),
        )

    def shape(self, target: Target) -> PanelShape:
        row = 0 if self.packed else 64 + self.pad
        scratch = 4 * (2 if self.form == "ahead" else 1) * self.side * (self.side + row)
        return PanelShape(self.side, 64, 1, 128, scratch_bytes=scratch)


type ProductPanel = Panel | MatrixPanel | WordPanel | VectorPanel | TilePanel | StagedPanel


def _warp_search(problem: Problem, panel: ProductPanel) -> bool:
    """All lanes must search the same row in a cooperative panel."""
    if problem.layout != ORDERED_COO or isinstance(panel, WordPanel):
        return False
    if isinstance(panel, VectorPanel) and panel.rows != 1:
        return False
    return isinstance(panel, MatrixPanel) or _work(problem).uneven


def _missed_vector(problem: Problem, target: Target) -> tuple[tuple[str, int], ...]:
    """Expose the same row and width checks on the fallback."""
    width = problem.shape[3]
    if not _narrow(target, width):
        return ()
    return tuple(pair for limit in _vector_limits(problem, width) for pair in limit.parameters())


def _vectors(problem: Problem, target: Target) -> VectorPanel | None:
    rows, _, _, width = problem.shape
    dtype = problem.dtypes[0]
    if (
        target.warp_size != 32
        or not 0 < rows <= 0x7FFFFFFF
        or dtype not in (f16, bf16, f32)
        or problem.dtypes != (dtype, dtype, dtype)
        or problem.layout not in (*ROW_LAYOUTS, "Bsr")
        or not all(limit.passed for limit in _vector_limits(problem, width))
    ):
        return None
    return _vector_shape(target.rules("spmm"), problem.layout, width)


def _vector_shape(arch: str, layout: str, width: int) -> VectorPanel:
    if arch == APPLE_M4:
        return VectorPanel(width, {"Ell": 2, ORDERED_COO: 8}.get(layout, 4), 4)
    if arch == "gfx1201":
        return VectorPanel(width, 1, 16 if layout in ("Ell", ORDERED_COO) else 1)
    if arch == "sm_89":
        return VectorPanel(width, 1, 2 if layout == "Bsr" else 8, pair=True)
    scatter = arch in ("sm_86", "sm_120a")
    if layout == "Ell":
        return VectorPanel(width, 2, 4, scatter=scatter and width * 2 <= 32)
    ordered = layout == ORDERED_COO
    return VectorPanel(width, 1, 2 if ordered else 1, pair=ordered and arch == "sm_86", scatter=scatter)


def _group_limits(problem: Problem, minimum: int = 129, maximum: int = MAX_GRID_Y * 32) -> tuple[Constraint, ...]:
    """Share eight complete rows within one block or a verified run of keys."""
    return (
        Constraint("panel_width", problem.shape[3], minimum=minimum, maximum=maximum),
        Constraint("row_work", _work(problem).extent, minimum=256),
        Constraint("shared_rows", max(problem.block, problem.common_rows), minimum=8),
        Constraint("trailing_rows", problem.shape[0] % 8, maximum=0),
    )


def _row_panel(problem: Problem, target: Target) -> Panel:
    width = problem.shape[3]
    if target.rules("spmm") == "sm_110a":
        return Panel(4 if problem.layout == "Ell" else 2, 4)
    if (
        target.rules("spmm") in ("sm_86", "sm_120a")
        and problem.dtypes[0] in (f16, bf16)
        and width <= 128
        and problem.common_rows == 8
        and problem.shape[0] % 8 == 0
    ):
        return Panel(8, 4, 8, guarded=True)
    if (
        target.rules("spmm") == "sm_120a"
        and width <= 128
        and problem.dtypes[0] in (f16, bf16)
        and _work(problem).reaches(256)
    ):
        return Panel(8 if problem.layout == ORDERED_COO else 2, 4)
    parts = 4 if target.rules("spmm") == "sm_120a" and problem.layout == "Csr" and width <= 128 else 2
    return Panel(parts, 4)


def _panel(problem: Problem, target: Target) -> ProductPanel | None:
    """Reuse one sparse traversal per panel, and reuse the RHS within stored blocks."""
    width = problem.shape[3]
    if _narrow(target, width):
        return _vectors(problem, target)
    return _wide_panel(problem, target)


def _block_group(problem: Problem, target: Target, checks: tuple[Constraint, ...]) -> Panel:
    """Double tile area when the grid can still fill three blocks per compute unit."""
    base = Panel(4, 4, 8, checks=checks)
    if problem.block != 16:
        return base
    tall = Panel(4, 4, 16, window=2)
    return _expand(problem, target, base, tall, checks)


def _expand(problem: Problem, target: Target, base: Panel, wide: Panel, checks: tuple[Constraint, ...]) -> Panel:
    """Keep enough blocks to fill the device without increasing the number of output stripes."""
    units = problem.compute_units
    grid = wide.shape(target).grid(problem, target)
    limits = (
        Constraint("compute_units", units, minimum=1),
        Constraint("expanded_blocks", grid.x * grid.y, minimum=3 * units),
        Constraint(
            "extra_stripes",
            grid.y * wide.stripes - base.shape(target).count(problem.shape[3]) * base.stripes,
            maximum=0,
        ),
    )
    choice = wide if all(check.passed for check in limits) else base
    return replace(choice, checks=checks + limits)


def _tile_panel(problem: Problem, checks: tuple[Constraint, ...]) -> TilePanel | Panel:
    """Use indexed panels when the stored or discovered tiles cover whole rows."""
    rows, _, slots, width = problem.shape
    columns = next((n for n in (64, 40, 32) if width % n == 0), 0)
    cover = Constraint("full_panel_columns", columns, minimum=32)
    chains = 1
    if width <= 128:
        prefix = width - width % 8
        chains = 4 if problem.dtypes[0] == f32 else 1
        panels = (24, 16, 8) if chains > 1 else (64, 48, 40, 32, 24, 16, 8)
        columns = next(n for n in panels if prefix % n == 0)
        cover = Constraint("full_panel_columns", columns, minimum=8)
    if not columns and width > WIDE_COLUMNS:
        columns = 64
        cover = Constraint("partial_panel_width", width, minimum=WIDE_COLUMNS + 1)
    limits = (*checks, Constraint("unit_tiles", int(problem.unit_tiles), minimum=1), cover)
    item_bytes = 4 if problem.dtypes[0] == f32 else 2
    if problem.block in (8, 16):
        if problem.unit_tiles and columns:
            return TilePanel(problem.block, columns, item_bytes, limits, chains=chains)
        return Panel(32 // problem.block, 4, problem.block, checks=limits)
    side = problem.tile_side
    length = problem.longest
    tiled = (
        *limits,
        Constraint("tile_side", side, minimum=8, maximum=16),
        Constraint("tile_remainder", side % 8, maximum=0),
        Constraint("row_tail", rows % (side or 1), maximum=0),
        Constraint("slot_tail", length % (side or 1), maximum=0),
        Constraint("unequal_slots", abs(slots - rows * length), maximum=0),
    )
    if all(check.passed for check in tiled):
        return TilePanel(side, columns, item_bytes, tiled, length, problem.layout in ("Bsr", "Ell"), chains)
    return Panel(4, 4, 8, guarded=True, checks=checks, clamp=width <= 128)


def _stages(problem: Problem, target: Target) -> bool:
    """Whether whole tiles go through shared memory.

    The answer is the architecture's own: a relative that adopted these rules has not timed the form."""
    return problem.shape[3] > 128 and problem.rhs_vectors and target.arch in STAGED_TILES


def _whole_tiles(problem: Problem, target: Target, checks: tuple[Constraint, ...]) -> ProductPanel:
    """Stage single-precision tiles of 8 rows or more where that was timed, else gather them in groups."""
    if _stages(problem, target):
        return StagedPanel.fitted(problem, target, checks)
    return _block_group(problem, target, checks)


def _wide_panel(problem: Problem, target: Target) -> ProductPanel | None:
    width = problem.shape[3]
    if (
        (target.rules("spmm") not in (APPLE_M4, "sm_86", "sm_120a") and not _uses_thor_panel(problem, target))
        or width <= 2 * target.warp_size
        or not _split(problem, target)
        or not _work(problem).reaches(128)
    ):
        return None
    if matrix := _matrix_panel(problem, target):
        return matrix
    blocked = problem.layout == "Bsr"
    if blocked:
        if problem.block not in (2, 4, 8, 16) or problem.shape[0] % problem.block:
            return None
    elif problem.layout not in ROW_LAYOUTS:
        return None
    checks = ()
    if target.rules("spmm") == APPLE_M4:
        checks = _group_limits(problem, 65)
        if all(check.passed for check in checks):
            return _tile_panel(problem, checks)
        if not blocked:
            limits = (
                Constraint("sum_width", width, maximum=128),
                Constraint("sum_slots", _work(problem).extent, minimum=256),
            )
            checks += limits
            if all(limit.passed for limit in limits):
                return Panel(4, 4, checks=checks, window=4)
    if isinstance(target, NV) and problem.dtypes[0] == f32:
        uneven_coo = problem.layout == ORDERED_COO and _work(problem).uneven
        compact = blocked and problem.block >= 8 and width <= 128
        short_rows = target.rules("spmm") == "sm_120a" and width <= 128 and problem.layout in ROW_LAYOUTS
        checks = (
            _group_limits(problem, 65, 128)
            if compact or short_rows
            else _group_limits(problem, 65 if uneven_coo else 129)
        )
        if all(check.passed for check in checks):
            if compact:
                height = 8 if target.rules("spmm") == "sm_86" else 4
                return Panel(4, 4, height, checks=checks, window=target.warp_size // height, broadcast=True)
            if blocked and problem.block >= 8:
                return _whole_tiles(problem, target, checks)
            return Panel(8 if short_rows or _work(problem).uneven else 4, 4, 8, guarded=True, checks=checks)
    panel = _block_panel(problem, target) if blocked else _row_panel(problem, target)
    return replace(panel, checks=checks) if checks else panel


def _wide_sixteen(problem: Problem, target: Target, kernel: Kernel[..., None]) -> MatrixPanel:
    if _stages(problem, target):
        staged = spmm_staged_f16 if problem.dtypes[0] is f16 else spmm_staged_bf16
        pad = 16 - problem.shape[3] % 16
        return MatrixPanel(1, 8, staged, "one warp stages whole row segments of 64 columns", stage_pad=pad)
    if target.rules("spmm") == "sm_86":
        return MatrixPanel(1, 8, kernel, "one warp owns 64 columns without a merge")
    return MatrixPanel(4, 2, kernel, "split wide output into independent 16-column panels")


def _sixteen(problem: Problem, target: Target) -> MatrixPanel:
    kernel = spmm_mma_f16 if problem.dtypes[0] is f16 else spmm_mma_bf16
    if problem.shape[3] > 128:
        return _wide_sixteen(problem, target, kernel)
    work = _work(problem)
    if not work.uneven and not work.reaches(512):
        if target.rules("spmm") == "sm_110a":
            return MatrixPanel(2, 3, kernel, "two warps split short uniform rows")
        if target.rules("spmm") == "sm_120a":
            return MatrixPanel(4, 2, kernel, "narrow panels for short uniform rows")
    return MatrixPanel(4, 4, kernel, "split stored tiles across four warps")


def _eight(problem: Problem, target: Target) -> MatrixPanel:
    kernels = (spmm_bsr8_f16, spmm_bsr8_bf16) if problem.block == 8 else (spmm_eight_f16, spmm_eight_bf16)
    kernel = kernels[0] if problem.dtypes[0] is f16 else kernels[1]
    work = _work(problem)
    if problem.layout == ORDERED_COO:
        if problem.shape[3] <= 128:
            return MatrixPanel(4, 4, kernel, "share verified keys across eight coordinate rows", 8)
        parts, panels = (1, 8) if target.rules("spmm") == "sm_86" else (2, 4)
        return MatrixPanel(parts, panels, kernel, "reuse coordinate keys over wide column panels", 8)
    if problem.shape[3] > 128:
        return _wide_eight(problem, target, kernel)
    if target.rules("spmm") == "sm_120a" and problem.block in (2, 4):
        return MatrixPanel(4, 8, kernel, "reuse small stored blocks in one verified 128-column panel", 8)
    if target.rules("spmm") == "sm_120a" and problem.layout == "Csr" and not work.uneven:
        words = Constraint("rhs_word_count", problem.shape[1] * (problem.shape[3] // 4), maximum=0xFFFFFFFF)
        packed = problem.rhs_words == "aligned" and words.passed
        reason = "load aligned half pairs from shared words" if packed else "gather scalar halves from each row"
        return MatrixPanel(4, 4, kernel, reason, 8, (words,), packed=packed)
    if target.rules("spmm") == "sm_86" or (target.rules("spmm") == "sm_120a" and work.uneven):
        return MatrixPanel(4, 2, kernel, "split output into narrow column panels", 8)
    if problem.layout == "Bsr":
        return MatrixPanel(4, 4, kernel, "pair stored blocks in each warp fragment", 8)
    parts = 2 if target.rules("spmm") == "sm_110a" and work.uneven else 4
    return MatrixPanel(parts, 8, kernel, "verify keys once across all output columns", 8)


def _wide_eight(problem: Problem, target: Target, kernel: Kernel[..., None]) -> MatrixPanel:
    if target.rules("spmm") == "sm_120a" and problem.layout == "Ell":
        return MatrixPanel(4, 8, kernel, "split interleaved rows over four warps", 8)
    if target.rules("spmm") == "sm_120a" and problem.block in (2, 4):
        return MatrixPanel(4, 8 // problem.block, kernel, "split verified block rows over four warps", 8)
    if target.rules("spmm") == "sm_120a" and problem.layout == "Bsr":
        return MatrixPanel(4, 2, kernel, "split stored tiles over four warps per 32 columns", 8)
    uniform, uneven = ((1, 8), (4, 4)) if target.rules("spmm") == "sm_86" else ((2, 8), (4, 8))
    parts, panels = uneven if _work(problem).uneven else uniform
    return MatrixPanel(parts, panels, kernel, "split uneven rows across more warps on wide grids", 8)


def _panel_limits(problem: Problem, target: Target) -> tuple[Constraint, ...]:
    """The same bounds decide eligibility and explain a fallback."""
    width = problem.shape[3]
    adjacent = problem.layout == "Bsr" and problem.block in (2, 4)
    matrix = problem.layout == "Bsr" and problem.block in (2, 4, 8, 16)
    shared = problem.layout in ROW_LAYOUTS and problem.common_rows == 8
    maximum = 128
    if target.rules("spmm") in ("sm_86", "sm_110a", "sm_120a"):
        if matrix or shared:
            maximum = MAX_GRID_Y * 16
        elif problem.layout in ("Csr", ORDERED_COO):
            maximum = WIDE_COLUMNS
    limits = (
        Constraint("panel_width", width, maximum=maximum),
        Constraint("row_work", _work(problem).extent, minimum=256),
        Constraint("index_extent", max(problem.shape), maximum=0xFFFFFFFF),
    )
    if adjacent:
        return (
            *limits,
            Constraint("shared_panel_width", width, minimum=65 if target.rules("spmm") == "sm_120a" else 129),
            Constraint("shared_rows", problem.common_rows, minimum=8, maximum=8),
            Constraint("fragment_row_tail", problem.shape[0] % 8, maximum=0),
        )
    if maximum > 128 and width > 128 and problem.layout in ROW_LAYOUTS and problem.common_rows == 1:
        return (*limits, Constraint("key_count", problem.shape[1], maximum=1 << 16))
    return limits


def _matrix_panel(problem: Problem, target: Target) -> MatrixPanel | WordPanel | None:
    rows = problem.shape[0]
    if (
        target.rules("spmm") not in ("sm_86", "sm_110a", "sm_120a")
        or problem.dtypes[0] not in (f16, bf16)
        or not all(check.passed for check in _panel_limits(problem, target))
    ):
        return None
    if problem.layout == "Bsr" and problem.block == 16 and rows % 16 == 0:
        return _sixteen(problem, target).partition(problem, target)
    stored = problem.layout == "Bsr" and problem.block in (2, 4, 8)
    shared = problem.layout == "Csr" or (problem.layout in ROW_LAYOUTS and problem.shape[3] > 128)
    if problem.layout == ORDERED_COO and target.rules("spmm") != "sm_110a" and _work(problem).uneven:
        shared = True
    shared = shared and problem.common_rows == 8
    if (stored or shared) and rows % 8 == 0:
        return _eight(problem, target).partition(problem, target)
    return _word_panel(problem, target)


def _word_panel(problem: Problem, target: Target) -> WordPanel | None:
    """Keep shared rows and wide addresses on their measured paths."""
    words = problem.shape[1] * (problem.shape[3] // 4)
    if problem.layout not in ROW_LAYOUTS or problem.rhs_words != "aligned" or words > 0xFFFFFFFF:
        return None
    if problem.shape[3] > 128:
        if problem.common_rows != 1:
            return None
        warps = 16 if target.rules("spmm") == "sm_86" else 8
        window = 4 if target.rules("spmm") == "sm_120a" and problem.layout == "Csr" else warps
        return WordPanel(1, window, metadata="key", warps=warps, block_policy="group independent rows per column panel")
    if problem.layout != "Csr" and (problem.common_rows != 1 or words > 1 << 16):
        return None
    return WordPanel.select(target, words, problem)


def _block_panel(problem: Problem, target: Target) -> Panel:
    width = problem.shape[3]
    if target.rules("spmm") == "sm_110a" and width <= 128 and problem.block < 16:
        return Panel(8 if problem.block == 8 else 4, 4, 2)
    side = problem.block
    if side == 2 and width <= 128:
        return Panel(4, 4, 2)
    base = Panel(2, 2, 2) if side == 2 else Panel(4, 2, 4)
    if target.rules("spmm") == "sm_110a" and side in (2, 4) and problem.dtypes[0] in (f16, bf16):
        return _expand(problem, target, base, Panel(8 // side, 8, side, window=side), ())
    return base


type _Call = tuple[Kernel[..., None], tuple[Rows | Coo | Tensor | int, ...], Blocks | None]


def _observe(calls: tuple[_Call, ...], out: Tensor) -> None:
    """Instrument the original plan with the same operand views and scratch buffers."""
    for kernel, args, grid in calls:
        checks = ()
        if kernel in (spmm_paired_f16, spmm_paired_bf16):
            fallback = "eight_rows"
            checks = ("first_eight_shared", "last_eight_shared")
        elif kernel in (spmm_eight_f16, spmm_eight_bf16):
            fallback = "word_row" if len(args) >= 9 and args[8] else "panel_row"
        elif kernel is spmm_group:
            fallback = "panel_row"
        elif kernel is spmm_checked_tiles:
            fallback = "independent_rows"
        else:
            kernel(*args, launch=grid)
            continue
        assert grid is not None
        guarded(kernel, *args, launch=grid, out=out, fallback=fallback, on_fallback=checks)


class OursSpmm(SpmmCandidate):
    name, op, origin = "ours", Op.SPMM, Origin.OURS

    @staticmethod
    def _split_grid(problem: Problem, target: Target) -> Blocks:
        rows, _, _, width = problem.shape
        warp = target.warp_size
        return Blocks(rows, (width + warp - 1) // warp, threads=PARTS * warp)

    def _calls(self, problem: Problem, operands: SpmmOperands, target: Target) -> tuple[_Call, ...]:
        """Resolve the same kernels, views and grids for direct calls and reusable plans."""
        matrix, x, out = operands.matrix, operands.x, operands.out
        if isinstance(matrix, NM):
            raise TypeError("NM requires structured multiplication")
        if isinstance(matrix, Coo):
            flat = out.reshape(out.shape[0] * out.shape[1])
            return ((clear, (flat,), None), (spmm_coo, (matrix, x, flat), None))
        if panel := _panel(problem, target):
            if isinstance(panel, TilePanel):
                return panel.calls(problem, target, matrix, x, out)
            packed = isinstance(panel, WordPanel) or (isinstance(panel, MatrixPanel | StagedPanel) and panel.packed)
            rhs = as_words(x) if packed else x
            words = panel.stage_pad if isinstance(panel, MatrixPanel) else isinstance(panel, StagedPanel) and packed
            args = (matrix, rhs, as_words(out) if words else out, *panel.arguments(problem))
            return ((panel.kernel, args, panel.shape(target).grid(problem, target)),)
        return (self._row_call(problem, target, matrix, x, out),)

    def _fallback(self, problem: Problem, target: Target) -> str:
        if problem.layout == "Bsr" and problem.block in (2, 4, 8, 16) and problem.dtypes == (f32, f32, f32):
            return spmm_blocks.name
        if problem.layout in ROW_LAYOUTS and _split(problem, target):
            return spmm_split.name
        return spmm_coo.name if problem.layout == "Coo" else spmm.name

    def _panel_parameters(
        self, panel: ProductPanel, problem: Problem, target: Target
    ) -> tuple[tuple[str, str | int], ...]:
        facts = panel.parameters(problem, target)
        if problem.layout == ORDERED_COO:
            facts += _work(problem).search_parameters(_warp_search(problem, panel))
        if isinstance(panel, VectorPanel):
            return facts
        if isinstance(target, NV) and problem.dtypes[0] in (f16, bf16):
            return facts + tuple(pair for limit in _panel_limits(problem, target) for pair in limit.parameters())
        return facts

    def _row_call(self, problem: Problem, target: Target, matrix: Rows, x: Tensor, out: Tensor) -> _Call:
        body = self._fallback(problem, target)
        if body == spmm_blocks.name:
            return spmm_blocks, (matrix, x, out, problem.block), None
        if body == spmm_split.name:
            return spmm_split, (matrix, x, out, PARTS, 1), self._split_grid(problem, target)
        return spmm, (matrix, x, out), None

    def implementation(self, problem: Problem, target: Target) -> str:
        if panel := _panel(problem, target):
            return panel.kernel.name
        return self._fallback(problem, target)

    def library_version(self) -> str:
        return version.own()

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        width = problem.shape[3]
        if panel := _panel(problem, target):
            return self._panel_parameters(panel, problem, target)
        body = self._fallback(problem, target)
        split = body == spmm_split.name
        height = 2 if body == spmm_blocks.name else 1
        dimensions = self._split_grid(problem, target).parameters() if split else ()
        missed = _missed_vector(problem, target)
        if target.rules("spmm") == "sm_110a" and width > 128:
            limits = _group_limits(problem) if problem.dtypes[0] == f32 else _panel_limits(problem, target)
            missed = tuple(pair for limit in limits for pair in limit.parameters())
        if problem.layout in ROW_LAYOUTS or split:
            return (
                *missed,
                *(_work(problem).search_parameters(False) if problem.layout == ORDERED_COO else ()),
                ("stripes_per_warp", 1),
                ("columns_per_warp", target.warp_size),
                ("block", problem.block),
                *_work(problem).parameters(),
                ("width", width),
                ("threshold", _threshold(target, width)),
                ("parts", PARTS if split else 1),
                ("warp", target.warp_size),
                ("shared_bytes", 4 * PARTS * target.warp_size if split else 0),
                ("policy", "striped slots and shared column sums" if split else "one thread per output"),
                *dimensions,
            )
        if problem.layout != "Bsr":
            return ()
        return (
            ("block", problem.block),
            *missed,
            ("rows_per_thread", height),
            ("policy", "reuse RHS within FP32 blocks" if height == 2 else "generic row traversal"),
            ("shared_bytes", 0),
            *dimensions,
        )

    def prepare(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> Callable[[], None]:
        with stream:
            calls = self._calls(problem, operands, stream.device.target)
            launches = tuple(kernel.bind(*args, launch=grid) for kernel, args, grid in calls)

        def run() -> None:
            with stream:
                if tracing.active() and tracing.observing_branches():
                    return _observe(calls, operands.out)
                for launch in launches:
                    launch()

        return run

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if problem.layout == "NM":
            return "our spmm takes the row formats, and a 2:4 NM matrix runs on ours:nm24"
        if reason := sparse_refusal(problem, target):
            return reason
        if problem.layout == "Coo" and problem.dtypes[-1] is not f32:
            return "COO SpMM requires an f32 atomic output"
        return None

    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None:
        with stream:
            calls = self._calls(problem, operands, stream.device.target)
            if tracing.active() and tracing.observing_branches():
                return _observe(calls, operands.out)
            for kernel, args, grid in calls:
                kernel(*args, launch=grid)


class OursRows(RowCandidate):
    name, op, origin = "ours:rows", Op.SPMM, Origin.OURS

    def implementation(self, problem: Problem, target: Target) -> str:
        return "spgemm"

    def library_version(self) -> str:
        return version.own()

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if problem.dtypes[-1] is not f32:
            return "row products currently require f32 output"
        return sparse_refusal(problem, target)

    def run(self, problem: Problem, operands: RowOperands, stream: Stream) -> None:
        with stream:
            spgemm(operands.a, operands.b, operands.out)
