from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache

from ....compiler.dtypes import BF16, F16, F32, U8, Dtype, from_sketch, sint
from ....constants import SPECIALIZATIONS
from ....errors import TargetError
from ....types import f8e4m3fn, f8e5m2
from ...dataclass import value
from .llvm_type import TARGET
from .shared_arrays import DYNAMIC

E4M3 = from_sketch(f8e4m3fn)
E5M2 = from_sketch(f8e5m2)
TRIPLE = "nvptx64-nvidia-cuda"
DATALAYOUT = (
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
)
WORD2 = "{ i32, i32 }"
WORD4 = "{ i32, i32, i32, i32 }"
MAX_DYNAMIC_BYTES = 99 * 1024
ELEMENT_TYPE = {1: "i8", 2: "i16", 4: "i32"}
VECTOR_TYPE = {4: "i32", 8: "<2 x i32>", 16: "<4 x i32>"}
PAD = 16
STAGE_STEPS = (1, 2, 4)
FRAGMENTS = ("ldmatrix", "scalar")
NOT_COVERED = (
    "the sparse tensor core rows are f16, bf16, s8 and u8 at 2:4, e4m3 and e5m2 at 2:4 from sm_89, and f32 at 1:2 "
    'with precision="tf32"'
)
OPEN_INSTEAD = "multiply NM.to_dense() with a dense product, which runs on any target"


@value
class Instruction:
    """One `mma.sp` shape. `element` is the bytes of an A or B element."""

    name: str
    k: int
    element: int
    a_regs: int
    b_regs: int
    b_span: int
    b_reg_rows: int
    b_lane_rows: int
    slots: int
    metadata: str
    operand: str
    accumulator: str
    suffix: str
    minimum_sm: int
    precision: str
    store: str = ""


def _shape(
    name: str,
    k: int,
    element: int,
    *,
    a_regs: int,
    b_regs: int,
    span: int,
    reg_rows: int,
    lane_rows: int,
    slots: int,
    metadata: str,
    operand: str,
    accumulator: str,
    suffix: str,
    minimum_sm: int,
    precision: str = "exact",
) -> Instruction:
    return Instruction(
        name=name,
        k=k,
        element=element,
        a_regs=a_regs,
        b_regs=b_regs,
        b_span=span,
        b_reg_rows=reg_rows,
        b_lane_rows=lane_rows,
        slots=slots,
        metadata=metadata,
        operand=operand,
        accumulator=accumulator,
        suffix=suffix,
        minimum_sm=minimum_sm,
        precision=precision,
    )


INSTRUCTIONS: dict[tuple[Dtype, int, int], Instruction] = {
    (F16, 2, 4): _shape(
        "nm24_f16",
        32,
        2,
        a_regs=4,
        b_regs=4,
        span=2,
        reg_rows=8,
        lane_rows=2,
        slots=2,
        metadata="pair",
        operand="<2 x half>",
        accumulator="float",
        suffix="f32.f32",
        minimum_sm=80,
    ),
    (BF16, 2, 4): _shape(
        "nm24_bf16",
        32,
        2,
        a_regs=4,
        b_regs=4,
        span=2,
        reg_rows=8,
        lane_rows=2,
        slots=2,
        metadata="pair",
        operand="i32",
        accumulator="float",
        suffix="bf16",
        minimum_sm=80,
    ),
    (sint(8), 2, 4): _shape(
        "nm24_s8",
        32,
        1,
        a_regs=2,
        b_regs=2,
        span=4,
        reg_rows=16,
        lane_rows=4,
        slots=2,
        metadata="row",
        operand="i32",
        accumulator="i32",
        suffix="s8",
        minimum_sm=80,
    ),
    (U8, 2, 4): _shape(
        "nm24_u8",
        32,
        1,
        a_regs=2,
        b_regs=2,
        span=4,
        reg_rows=16,
        lane_rows=4,
        slots=2,
        metadata="row",
        operand="i32",
        accumulator="i32",
        suffix="u8",
        minimum_sm=80,
    ),
    (F32, 1, 2): _shape(
        "nm12_tf32",
        8,
        4,
        a_regs=2,
        b_regs=2,
        span=1,
        reg_rows=4,
        lane_rows=1,
        slots=1,
        metadata="quad",
        operand="i32",
        accumulator="float",
        suffix="tf32",
        minimum_sm=80,
        precision="tf32",
    ),
    (E4M3, 2, 4): _shape(
        "nm24_e4m3",
        64,
        1,
        a_regs=4,
        b_regs=4,
        span=4,
        reg_rows=16,
        lane_rows=4,
        slots=4,
        metadata="row",
        operand="i32",
        accumulator="float",
        suffix="f32.e4m3.e4m3.f32",
        minimum_sm=89,
    ),
    (E5M2, 2, 4): _shape(
        "nm24_e5m2",
        64,
        1,
        a_regs=4,
        b_regs=4,
        span=4,
        reg_rows=16,
        lane_rows=4,
        slots=4,
        metadata="row",
        operand="i32",
        accumulator="float",
        suffix="f32.e5m2.e5m2.f32",
        minimum_sm=89,
    ),
}


def instruction(dtype: Dtype, n: int, m: int, target: str = TARGET, *, narrow: bool = False) -> Instruction:
    """The sparse instruction that multiplies `dtype` operands under an `n` of `m` pattern; refused by name on `target`
    when the sparse unit has no such row."""
    if (found := INSTRUCTIONS.get((dtype, n, m))) is None:
        raise TargetError(f"a {n}:{m} sparse product of {dtype}", target, NOT_COVERED, OPEN_INSTEAD)
    if narrow:
        if dtype not in (F16, BF16):
            raise ValueError("only FP16 and BF16 products can round back to the input type")
        return _NARROW[dtype]
    return found


_NARROW = {
    dtype: replace(INSTRUCTIONS[dtype, 2, 4], name=INSTRUCTIONS[dtype, 2, 4].name + "_narrow", store=ty)
    for dtype, ty in ((F16, "half"), (BF16, "bfloat"))
}


@value
class Tiling:
    """How one block computes its `block_m` by `block_n` tile of C: `warps_m` by `warps_n` warps, each owning the
    fragments of its warp tile. A stage holds `stage_steps` instruction steps of K."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    stage_steps: int
    stages: int
    fragments: str
    swizzle: bool = False
    unroll: int = 1
    fixed_k: int = 0
    fixed_n: int = 0
    coalesced: bool = False

    def __post_init__(self) -> None:
        if self.stage_steps not in STAGE_STEPS:
            raise ValueError(f"a stage holds {STAGE_STEPS} instruction steps, not {self.stage_steps}")
        if self.unroll not in (1, 2, 4, 8, 16) or (self.stages == 1 and self.unroll != 1):
            raise ValueError("asynchronous stages support power-of-two unrolling up to 16")
        if self.stages < 1:
            raise ValueError(f"a tiling has at least one stage buffer, not {self.stages}")
        if self.fragments not in FRAGMENTS:
            raise ValueError(f"fragments are read by {FRAGMENTS}, not {self.fragments}")
        if self.block_m % (16 * self.warps_m) or self.block_n % (8 * self.warps_n):
            raise ValueError(
                f"a {self.block_m} by {self.block_n} block of {self.warps_m} by {self.warps_n} warps does not split "
                "into whole 16 by 8 fragments"
            )

    @property
    def threads(self) -> int:
        return 32 * self.warps_m * self.warps_n

    def fits(self, ins: Instruction, rows: int, columns: int, k: int) -> bool:
        """Whether the tiling covers a `rows` by `columns` product whose K is `k`: its blocks divide the output, its
        stages divide K, and its stages fit the shared memory every target opts in to."""
        return (
            rows % self.block_m == 0
            and columns % self.block_n == 0
            and k % (ins.k * self.stage_steps * self.unroll) == 0
            and self.fixed_k in (0, k)
            and self.fixed_n in (0, columns)
            and (
                not self.coalesced
                or (
                    bool(ins.store)
                    and self.swizzle
                    and self.block_n >= 64
                    and self.block_m * self.block_n % (8 * self.threads) == 0
                    and _Geometry(ins, self).total >= 2 * self.block_m * self.block_n
                )
            )
            and (
                not self.swizzle
                or (
                    ins.element == 2
                    and self.fragments == "ldmatrix"
                    and self.block_n & (self.block_n - 1) == 0
                    and self.block_m % 32 == 0
                )
            )
            and _Geometry(ins, self).total <= MAX_DYNAMIC_BYTES
        )


TILINGS = (
    Tiling(block_m=128, block_n=128, warps_m=2, warps_n=4, stage_steps=2, stages=3, fragments="ldmatrix"),
    Tiling(block_m=64, block_n=16, warps_m=4, warps_n=1, stage_steps=2, stages=3, fragments="ldmatrix"),
    Tiling(block_m=32, block_n=32, warps_m=2, warps_n=4, stage_steps=1, stages=3, fragments="ldmatrix"),
    Tiling(block_m=32, block_n=16, warps_m=2, warps_n=2, stage_steps=1, stages=3, fragments="ldmatrix"),
    Tiling(block_m=16, block_n=8, warps_m=1, warps_n=1, stage_steps=1, stages=1, fragments="ldmatrix"),
)


profile_tile: ContextVar[Tiling | None] = ContextVar("profile_tile", default=None)

_TILE_64 = Tiling(block_m=64, block_n=64, warps_m=2, warps_n=2, stage_steps=2, stages=3, fragments="ldmatrix")
_TILE_32 = Tiling(block_m=64, block_n=32, warps_m=2, warps_n=2, stage_steps=2, stages=3, fragments="ldmatrix")
_DESKTOP = {4: TILINGS[1], 9: _TILE_32, 16: _TILE_64, 24: _TILE_64, 25: _TILE_64, 36: _TILE_64}
_PROFILES = {
    "sm_86": _DESKTOP,
    "sm_89": {**_DESKTOP, 48: _TILE_64, 49: _TILE_64, 64: _TILE_64},
    "sm_120a": _DESKTOP,
    "sm_110a": {4: _TILE_32, 9: _TILE_64, 24: _TILE_64, 25: _TILE_64},
}


def _narrow_tile(arch: str, rows: int, columns: int, k: int) -> Tiling | None:
    """Balance independent output blocks against input reuse for narrow 2:4 products."""
    if (
        arch not in _PROFILES
        or k not in (128, 512, 1024)
        or columns not in (32, 128, 256, 384, 512, 768, 1024)
        or not 32 <= rows <= 1024
    ):
        return None

    def pipeline(
        m: int, n: int, wm: int, wn: int, steps: int, depth: int, unroll: int, *, coalesced: bool = False
    ) -> Tiling:
        return Tiling(
            block_m=m,
            block_n=n,
            warps_m=wm,
            warps_n=wn,
            stage_steps=steps,
            stages=depth,
            fragments="ldmatrix",
            swizzle=True,
            unroll=unroll,
            fixed_k=k,
            fixed_n=columns,
            coalesced=coalesced,
        )

    area = rows * columns
    if area <= 4096:
        return pipeline(32, 16, 2, 1, 4, 3, 1)
    if arch == "sm_110a":
        stages = k // 128
        if area <= 65536:
            return pipeline(64, 64, 2, 2, 4, 3, stages, coalesced=True)
        if area <= 131072:
            return pipeline(64, 32, 2, 2, 4, 2, stages)
        return pipeline(128, 64, 2, 2, 4, 2, stages)
    if area <= 65536 or (arch == "sm_89" and area <= 131072):
        return pipeline(32, 32, 2, 2, 2, 4, 4)
    if area <= 131072:
        return pipeline(64, 32, 2, 2, 2, 4, 4)
    stages = k // 64
    if area <= 524288:
        if arch != "sm_89" and rows % 96 == 0:
            return pipeline(96, 64, 3, 2, 2, 2 if arch == "sm_86" else 4, stages)
        return pipeline(64, 64, 2, 2, 2, 4, stages)
    if arch == "sm_120a":
        return pipeline(128, 128, 4, 4, 2, 2, stages)
    if arch == "sm_86":
        return pipeline(128, 128, 2, 4, 2, 3, stages, coalesced=True)
    return pipeline(128, 64, 2, 2, 2, 4, stages, coalesced=True)


@value
class Selection:
    tile: Tiling
    reason: str
    blocks: int
    shared: int
    name: str


def select(ins: Instruction, rows: int, columns: int, k: int, *, arch: str = "") -> Selection:
    """Resolve one tile for launch, graph readiness and reflection."""
    return _select(ins, rows, columns, k, arch, profile_tile.get())


@lru_cache(maxsize=SPECIALIZATIONS)
def _select(ins: Instruction, rows: int, columns: int, k: int, arch: str, forced: Tiling | None) -> Selection:
    if forced is not None:
        if not forced.fits(ins, rows, columns, k):
            raise ValueError("profile tile does not cover this product")
        tile, reason = forced, "profile override"
    else:
        measured = _narrow_tile(arch, rows, columns, k) if ins in _NARROW.values() else None
        if (
            ins in (INSTRUCTIONS[F16, 2, 4], INSTRUCTIONS[BF16, 2, 4])
            and rows % 128 == columns % 128 == 0
            and 128 <= rows <= 1024
            and 128 <= columns <= 1024
            and k in (512, 1024)
        ):
            measured = _PROFILES.get(arch, {}).get((rows // 128) * (columns // 128))
        if measured is not None and measured.fits(ins, rows, columns, k):
            tile, reason = measured, "profiled output grid"
        else:
            for candidate in TILINGS:
                if candidate.fits(ins, rows, columns, k):
                    tile, reason = candidate, "first legal tile"
                    break
            else:
                raise ValueError(f"no tiling covers a sparse product of {rows} by {columns} with K = {k}")
    return Selection(
        tile=tile,
        reason=reason,
        blocks=(rows // tile.block_m) * (columns // tile.block_n),
        shared=dynamic_bytes(ins, tile),
        name=kernel_name(ins, tile),
    )


def tiling(ins: Instruction, rows: int, columns: int, k: int, *, arch: str = "") -> Tiling:
    return select(ins, rows, columns, k, arch=arch).tile


def kernel_name(ins: Instruction, tile: Tiling) -> str:
    """The name of the kernel of `ins` under `tile`, which keys its compiled and loaded copies."""
    return (
        f"{ins.name}_b{tile.block_m}x{tile.block_n}_w{tile.warps_m}x{tile.warps_n}"
        f"_s{tile.stage_steps}x{tile.stages}_{tile.fragments}"
        + ("_xor" if tile.swizzle else "")
        + ("_vec" if tile.coalesced else "")
        + (f"_u{tile.unroll}" if tile.unroll != 1 else "")
        + (f"_k{tile.fixed_k}" if tile.fixed_k else "")
        + (f"_n{tile.fixed_n}" if tile.fixed_n else "")
    )


def dynamic_bytes(ins: Instruction, tile: Tiling) -> int:
    """The bytes of dynamic shared memory a launch of the kernel of `ins` under `tile` requests."""
    return _Geometry(ins, tile).total


def module(ins: Instruction, tile: Tiling) -> str:
    """The NVVM IR module of one kernel, `kernel_name(ins, tile)`, whose blocks are the tiles of C. Its parameters are
    the compressed A, its metadata, the dense B, C, and K and N."""
    geometry = _Geometry(ins, tile)
    return "\n".join(
        [
            f'target datalayout = "{DATALAYOUT}"',
            f'target triple = "{TRIPLE}"',
            f"{DYNAMIC} = external addrspace(3) global [0 x i8], align 16",
            *_declarations(ins, tile, geometry),
            "",
            *_Kernel(ins, tile, geometry).lines(),
            "",
            "!nvvmir.version = !{!0}",
            "!0 = !{i32 2, i32 0, i32 3, i32 2}",
            "!nvvm.annotations = !{!1}",
            f'!1 = !{{ptr @{kernel_name(ins, tile)}, !"maxntidx", i32 {tile.threads}, '
            '!"maxntidy", i32 1, !"maxntidz", i32 1}',
            "",
        ]
    )


def _intrinsic(ins: Instruction) -> str:
    return f"llvm.nvvm.mma.sp.ordered.metadata.m16n8k{ins.k}.row.col.{ins.suffix}"


def _result(ins: Instruction) -> str:
    return "{ " + ", ".join([ins.accumulator] * 4) + " }"


def _declarations(ins: Instruction, tile: Tiling, geometry: _Geometry) -> list[str]:
    """The intrinsics the kernel calls, each declared once: the thread and block reads, the barrier, the product, and
    with a ring the cp.async calls of its copy sizes, and with ldmatrix the two of its fragments."""
    operands = [*([ins.operand] * (ins.a_regs + ins.b_regs)), *([ins.accumulator] * 4), "i32", "i32"]
    lines = [
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()",
        "declare void @llvm.nvvm.barrier0()",
        f"declare {_result(ins)} @{_intrinsic(ins)}({', '.join(operands)})",
    ]
    if tile.stages > 1:
        lines += ["declare void @llvm.nvvm.cp.async.commit.group()", "declare void @llvm.nvvm.cp.async.wait.group(i32)"]
        for nbytes in sorted(geometry.copy_sizes):
            kind = "cg" if nbytes == 16 else "ca"
            lines.append(
                f"declare void @llvm.nvvm.cp.async.{kind}.shared.global.{nbytes}.s"
                "(ptr addrspace(3), ptr addrspace(1), i32)"
            )
    if tile.fragments == "ldmatrix":
        lines += [
            f"declare {WORD2} @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.b16(ptr addrspace(3))",
            f"declare {WORD4} @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16(ptr addrspace(3))",
            f"declare {WORD4} @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16(ptr addrspace(3))",
        ]
    return lines


def _align(offset: int) -> int:
    return -(-offset // 16) * 16


def _chunk(row_bytes: int) -> int:
    """The widest copy, 16, 8 or 4 bytes, that moves whole rows of `row_bytes`."""
    return 16 if row_bytes % 16 == 0 else 8 if row_bytes % 8 == 0 else 4


class _Geometry:
    """The shared-memory layout of one stage of a tiling, and the chunks its copies move."""

    def __init__(self, ins: Instruction, tile: Tiling) -> None:
        self.steps = tile.stage_steps
        self.step_bytes = 8 * ins.a_regs
        self.stage_a = self.step_bytes * self.steps
        pad = 0 if tile.swizzle else PAD
        self.a_row = self.stage_a + pad
        self.a_per_row = self.stage_a // 16
        self.a_chunks = tile.block_m * self.a_per_row
        b_row_bytes = tile.block_n * ins.element
        self.b_chunk = _chunk(b_row_bytes)
        self.b_per_row = b_row_bytes // self.b_chunk
        self.b_rows = ins.k * self.steps
        self.b_row = b_row_bytes + pad
        self.b_chunks = self.b_rows * self.b_per_row
        self.m_chunk = 4 * self.steps
        self.m_chunks = (tile.block_m // 16) * 8 * ins.slots
        self.b_offset = _align(tile.block_m * self.a_row)
        self.m_offset = _align(self.b_offset + self.b_rows * self.b_row)
        self.stage = self.m_offset + self.m_chunks * self.m_chunk
        self.total = self.stage * tile.stages

    @property
    def copy_sizes(self) -> set[int]:
        """The copy sizes a cp.async ring prints: A moves 16 bytes, B and the metadata their own chunk size."""
        return {16, self.b_chunk, self.m_chunk}


class _Body:
    """The lines of one function body, each new value under a fresh name, and the block the lines are in."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.count = 0
        self.block = "entry"

    def op(self, hint: str, expression: str) -> str:
        """Bind `expression` to a fresh `%hint<n>` and return the name."""
        self.count += 1
        name = f"%{hint}{self.count}"
        self.lines.append(f"  {name} = {expression}")
        return name

    def fresh(self, hint: str) -> str:
        """A block label that no other label of the body has."""
        self.count += 1
        return f"{hint}.{self.count}"

    def stmt(self, statement: str) -> None:
        self.lines.append(f"  {statement}")

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.block = name


class _Kernel:
    """The one function of a kernel: the lane and block values, the prologue, the K loop and the epilogue. A synchronous
    loop copies each stage into its one buffer between two barriers."""

    def __init__(self, ins: Instruction, tile: Tiling, geometry: _Geometry) -> None:
        self.ins = ins
        self.tile = tile
        self.geo = geometry
        self.body = _Body()
        self.ldmatrix = tile.fragments == "ldmatrix"
        self.b_ldmatrix = self.ldmatrix and ins.element == 2
        self.warp_rows = tile.block_m // tile.warps_m
        self.warp_cols = tile.block_n // tile.warps_n
        self.frag_m = self.warp_rows // 16
        self.frag_n = self.warp_cols // 8
        self.acc: list[list[list[str]]] = []
        self.preheader = "entry"

    def lines(self) -> list[str]:
        k = "%argk" if self.tile.fixed_k else "%k"
        n = "%argn" if self.tile.fixed_n else "%n"
        head = [
            f"define ptx_kernel void @{kernel_name(self.ins, self.tile)}(ptr addrspace(1) %a, ptr addrspace(1) %meta, "
            f"ptr addrspace(1) %b, ptr addrspace(1) %c, i64 {k}, i64 {n}) {{",
            "entry:",
        ]
        if self.tile.fixed_k:
            self.body.stmt(f"%k = add i64 0, {self.tile.fixed_k}")
        if self.tile.fixed_n:
            self.body.stmt(f"%n = add i64 0, {self.tile.fixed_n}")
        self._entry()
        if self.tile.stages > 1:
            self._prologue()
            self._async_loop()
        else:
            self._synchronous_loop()
        self._epilogue()
        return [*head, *self.body.lines, "}"]

    def _entry(self) -> None:
        """The values of the entry block that every stage reads: the lane's coordinates, the block's tile of C, and the
        offsets of the lane's fragment words inside a stage."""
        o, ins, tile, geo = self.body.op, self.ins, self.tile, self.geo
        tid = o("tid", "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()")
        cta = o("cta", "call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()")
        self.thread = o("thread", f"zext i32 {tid} to i64")
        self.lane = o("lane", f"and i64 {self.thread}, 31")
        warp = o("warp", f"lshr i64 {self.thread}, 5")
        self.grp = o("grp", f"lshr i64 {self.lane}, 2")
        self.quad = o("quad", f"and i64 {self.lane}, 3")
        slot = o("slot", f"and i64 {self.lane}, {ins.slots - 1}")
        warp_m = o("warpm", f"udiv i64 {warp}, {tile.warps_n}")
        warp_n = o("warpn", f"urem i64 {warp}, {tile.warps_n}")
        self.wrow = o("wrow", f"mul i64 {warp_m}, {self.warp_rows}")
        self.wcol = o("wcol", f"mul i64 {warp_n}, {self.warp_cols}")
        tiles_n = o("tilesn", f"udiv i64 %n, {tile.block_n}")
        width = o("width", f"trunc i64 {tiles_n} to i32")
        row = o("row", f"udiv i32 {cta}, {width}")
        column = o("column", f"urem i32 {cta}, {width}")
        block_row = o("blockrow", f"zext i32 {row} to i64")
        block_col = o("blockcol", f"zext i32 {column} to i64")
        self.row0 = o("row0", f"mul i64 {block_row}, {tile.block_m}")
        self.col0 = o("col0", f"mul i64 {block_col}, {tile.block_n}")
        self.total_steps = o("steps", f"lshr i64 %k, {_log2(ins.k)}")
        self.stage_count = o("stages", f"lshr i64 {self.total_steps}, {_log2(geo.steps)}")
        self.a_row_bytes = o("arowbytes", f"mul i64 {self.total_steps}, {geo.step_bytes}")
        meta_row_block = o("metarb", f"lshr i64 {self.row0}, 4")
        self.meta_rows = o("metarows", f"mul i64 {meta_row_block}, {8 * ins.slots}")
        self._fragment_offsets(slot)
        rows = o("outrow", f"add i64 {self.row0}, {self.wrow}")
        rows = o("outgrp", f"add i64 {rows}, {self.grp}")
        cols = o("outcol", f"add i64 {self.col0}, {self.wcol}")
        pair = o("outquad", f"shl i64 {self.quad}, 1")
        cols = o("outcols", f"add i64 {cols}, {pair}")
        self.out0 = o("out0", f"add i64 {o('outbase', f'mul i64 {rows}, %n')}, {cols}")

    def _fragment_offsets(self, slot: str) -> None:
        """Where the lane's words sit inside a stage, without the buffer's offset: the A and B fragments, and the
        metadata of its row groups. ldmatrix addresses the rows the lane names (A row `(l & 7) + 8 * ((l >> 3) & 1)`,
        byte `16 * (l >> 4)`, and B row `l`); the scalar path addresses the words each register holds."""
        o, ins, geo = self.body.op, self.ins, self.geo
        if self.ldmatrix:
            low = o("ldlow", f"and i64 {self.lane}, 7")
            shifted = o("ldshift", f"lshr i64 {self.lane}, 3")
            odd = o("ldodd", f"and i64 {shifted}, 1")
            high = o("ldhigh", f"mul i64 {odd}, 8")
            a_row = o("ldrow", f"add i64 {self.wrow}, {low}")
            a_row = o("ldrowhigh", f"add i64 {a_row}, {high}")
            a_col = o("ldcolhalf", f"lshr i64 {self.lane}, 4")
            a_col = o("ldcol", f"mul i64 {a_col}, 16")
            a_bytes = o("ldabytes", f"mul i64 {a_row}, {geo.a_row}")
            self.lane_a = o("lanea", f"add i64 {a_bytes}, {a_col}")
            self.mask_a = self._row_mask(a_row, geo.a_row)
        else:
            a_row = o("scrow", f"add i64 {self.wrow}, {self.grp}")
            a_bytes = o("scabytes", f"mul i64 {a_row}, {geo.a_row}")
            a_word = o("scword", f"shl i64 {self.quad}, 2")
            self.lane_a = o("lanea", f"add i64 {a_bytes}, {a_word}")
        if self.b_ldmatrix:
            b_row = o("ldbrow", f"mul i64 {self.lane}, {geo.b_row}")
            b_col = o("ldbcol", f"mul i64 {self.wcol}, {ins.element}")
            self.lane_b = o("laneb", f"add i64 {b_row}, {b_col}")
            self.mask_b = self._row_mask(self.lane, geo.b_row)
        else:
            b_row = o("scbrow", f"mul i64 {self.quad}, {ins.b_lane_rows * geo.b_row}")
            b_col = o("scbcol", f"add i64 {self.wcol}, {self.grp}")
            b_col = o("scbbytes", f"mul i64 {b_col}, {ins.element}")
            self.lane_b = o("laneb", f"add i64 {b_row}, {b_col}")
            self.mask_b = self._row_mask(self.lane, geo.b_row)
        meta_block = o("metablk", f"lshr i64 {self.wrow}, 4")
        meta_block = o("metablkbytes", f"mul i64 {meta_block}, {8 * ins.slots * geo.m_chunk}")
        meta_group = o("metagrp", f"mul i64 {self.grp}, {ins.slots * geo.m_chunk}")
        meta_slot = o("metaslot", f"mul i64 {slot}, {geo.m_chunk}")
        meta_run = o("metarun", f"add i64 {meta_block}, {meta_group}")
        self.lane_m = o("lanem", f"add i64 {meta_run}, {meta_slot}")

    def _row_mask(self, row: str, stride: int) -> str | None:
        """Permute 16-byte chunks within a row so eight ldmatrix rows span all banks."""
        if not self.tile.swizzle:
            return None
        o = self.body.op
        width = min(stride, 128)
        group = o("rowgroup", f"lshr i64 {row}, {_log2(128 // width)}")
        shifted = o("rowshift", f"shl i64 {group}, 4")
        return o("rowmask", f"and i64 {shifted}, {width - 16}")

    def _prologue(self) -> None:
        """The copies of the first `stages - 1` stages, each into its own buffer, every one committed as a group."""
        for stage in range(self.tile.stages - 1):
            valid = self.body.op("pvalid", f"icmp ult i64 {stage}, {self.stage_count}")
            self._issue(str(stage), str(stage * self.geo.stage), valid)
            self._commit()

    def _open_loop(self) -> int:
        """Branches from the block the prologue ends in to the loop, and opens the loop's block. Returns the index of
        its first line, where the phis go."""
        self.preheader = self.body.block
        self.body.stmt("br label %loop")
        self.body.label("loop")
        return len(self.body.lines)

    def _async_loop(self) -> None:
        o, stages, geo = self.body.op, self.tile.stages, self.geo
        at = self._open_loop()
        for step in range(self.tile.unroll):
            self._wait(stages - 2)
            self._barrier()
            ahead = o("ahead", f"add i64 %kt, {stages - 1 + step}")
            ahead_valid = o("aheadvalid", f"icmp ult i64 {ahead}, {self.stage_count}")
            if self.tile.unroll % stages == 0:
                ahead_offset = str((step + stages - 1) % stages * geo.stage)
                current_offset = str(step % stages * geo.stage)
            else:
                ahead_buffer = o("aheadbuf", f"urem i64 {ahead}, {stages}")
                ahead_offset = o("aheadoff", f"mul i64 {ahead_buffer}, {geo.stage}")
                current = o("current", f"add i64 %kt, {step}")
                current_buffer = o("curbuf", f"urem i64 {current}, {stages}")
                current_offset = o("curoff", f"mul i64 {current_buffer}, {geo.stage}")
            self._issue(ahead, ahead_offset, ahead_valid)
            self._commit()
            self._compute(current_offset)
        self._loop_end(at)

    def _synchronous_loop(self) -> None:
        at = self._open_loop()
        self._barrier()
        self._issue("%kt", "0", None)
        self._barrier()
        self._compute("0")
        self._loop_end(at)

    def _loop_end(self, at: int) -> None:
        """Close the loop and insert accumulator phis before its first instruction."""
        body = self.body
        body.stmt(f"%kt.next = add i64 %kt, {self.tile.unroll}")
        more = body.op("more", f"icmp ult i64 %kt.next, {self.stage_count}")
        body.stmt(f"br i1 {more}, label %loop, label %done")
        zero = "0" if self.ins.accumulator == "i32" else "0.0"
        before = self.preheader
        phis = [f"  %kt = phi i64 [ 0, %{before} ], [ %kt.next, %{body.block} ]"]
        for fm in range(self.frag_m):
            for fn in range(self.frag_n):
                for q in range(4):
                    phis.append(
                        f"  %acc{fm}_{fn}_{q} = phi {self.ins.accumulator} [ {zero}, %{before} ], "
                        f"[ {self.acc[fm][fn][q]}, %{body.block} ]"
                    )
        body.lines[at:at] = phis

    def _issue(self, stage: str, buffer: str, valid: str | None) -> None:
        """The copies of stage `stage` (an i64 value) into the buffer at byte `buffer` (an i64 value): the compressed
        rows of A, the dense rows of B and the metadata of the block. `valid` is the i1 that the stage exists, or None
        when it always does."""
        o, geo, ins = self.body.op, self.geo, self.ins
        self._copy_a(o("stagea", f"mul i64 {stage}, {geo.stage_a}"), buffer, valid)
        self._copy_b(o("stageb", f"mul i64 {stage}, {ins.k * geo.steps}"), buffer, valid)
        self._copy_m(o("stagem", f"mul i64 {stage}, {geo.steps}"), buffer, valid)

    def _copy_a(self, first: str, buffer: str, valid: str | None) -> None:
        """A row is `a_per_row` 16-byte chunks; the chunk `c` of the stage is row `c / a_per_row` at column
        `c % a_per_row` of its compressed bytes, which start at `first`."""
        o, geo = self.body.op, self.geo
        for c, cond in self._rounds(geo.a_chunks, valid):
            row = o("arow", f"udiv i64 {c}, {geo.a_per_row}")
            column = o("acol", f"mul i64 {o('acolc', f'urem i64 {c}, {geo.a_per_row}')}, 16")
            global_row = o("agrow", f"add i64 {self.row0}, {row}")
            row_bytes = o("arowbytes", f"mul i64 {global_row}, {self.a_row_bytes}")
            source = o("asrc", f"add i64 {o('asrcrow', f'add i64 {row_bytes}, {first}')}, {column}")
            if mask := self._row_mask(row, geo.a_row):
                column = o("axor", f"xor i64 {column}, {mask}")
            within = o("asmem", f"mul i64 {row}, {geo.a_row}")
            target = o("adst", f"add i64 {buffer}, {o('adstrow', f'add i64 {within}, {column}')}")
            self._copy(target, self._global("a", source), 16, cond)

    def _copy_b(self, first: str, buffer: str, valid: str | None) -> None:
        """A row of B is `b_per_row` chunks of `b_chunk` bytes; the stage's rows start at dense row `first / n`."""
        o, geo, ins = self.body.op, self.geo, self.ins
        for c, cond in self._rounds(geo.b_chunks, valid):
            row = o("brow", f"udiv i64 {c}, {geo.b_per_row}")
            column = o("bcol", f"mul i64 {o('bcolc', f'urem i64 {c}, {geo.b_per_row}')}, {geo.b_chunk}")
            dense_row = o("bdrow", f"add i64 {first}, {row}")
            element = o("belem", f"add i64 {o('belemrow', f'mul i64 {dense_row}, %n')}, {self.col0}")
            source = o("bsrc", f"add i64 {o('bsrcbytes', f'mul i64 {element}, {ins.element}')}, {column}")
            if mask := self._row_mask(row, geo.b_row):
                column = o("bxor", f"xor i64 {column}, {mask}")
            within = o("bsmem", f"mul i64 {row}, {geo.b_row}")
            target = o("bdst", f"add i64 {buffer}, {o('bdstrow', f'add i64 {within}, {column}')}")
            target = o("bdstoff", f"add i64 {target}, {geo.b_offset}")
            self._copy(target, self._global("b", source), geo.b_chunk, cond)

    def _copy_m(self, first: str, buffer: str, valid: str | None) -> None:
        """The metadata runs of the block: run `c` is the 16-row block, row group and slot the lanes read, its
        `steps` words of the stage, from word `first` of the run in global memory."""
        o, geo = self.body.op, self.geo
        for c, cond in self._rounds(geo.m_chunks, valid):
            word = o("mword", f"add i64 {self.meta_rows}, {c}")
            run = o("mrun", f"mul i64 {word}, {self.total_steps}")
            source = o("msrc", f"mul i64 {o('msrcstep', f'add i64 {run}, {first}')}, 4")
            within = o("mmem", f"mul i64 {c}, {geo.m_chunk}")
            target = o("mdst", f"add i64 {buffer}, {o('mdstrun', f'add i64 {within}, {geo.m_offset}')}")
            self._copy(target, self._global("meta", source), geo.m_chunk, cond)

    def _rounds(self, total: int, valid: str | None) -> list[tuple[str, str | None]]:
        """The chunk index of each round in which the threads copy `total` chunks, and the i1 under which the chunk is
        copied: the chunk count for a round that some threads leave over, and the stage's `valid`."""
        o, threads = self.body.op, self.tile.threads
        rounds: list[tuple[str, str | None]] = []
        for first in range(0, total, threads):
            chunk = o("chunk", f"add i64 {self.thread}, {first}")
            cond = valid
            if first + threads > total:
                inside = o("inside", f"icmp ult i64 {chunk}, {total}")
                cond = inside if valid is None else o("both", f"and i1 {inside}, {valid}")
            rounds.append((chunk, cond))
        return rounds

    def _global(self, name: str, offset: str) -> str:
        return self.body.op(f"g{name}", f"getelementptr i8, ptr addrspace(1) %{name}, i64 {offset}")

    def _copy(self, target: str, source: str, nbytes: int, cond: str | None) -> None:
        """One copy of `nbytes` from global `source` into the dynamic shared array at byte `target`, both pointers as
        i64 offsets into their array."""
        body = self.body
        shared = body.op("sh", f"getelementptr i8, ptr addrspace(3) {DYNAMIC}, i64 {target}")
        if cond is None:
            self._transfer(shared, source, nbytes)
            return
        taken, joined = body.fresh("copy"), body.fresh("copied")
        body.stmt(f"br i1 {cond}, label %{taken}, label %{joined}")
        body.label(taken)
        self._transfer(shared, source, nbytes)
        body.stmt(f"br label %{joined}")
        body.label(joined)

    def _transfer(self, shared: str, source: str, nbytes: int) -> None:
        """The bytes themselves: one cp.async of `nbytes`, or with one buffer a synchronous vector load and store."""
        if self.tile.stages == 1:
            self._move(shared, source, nbytes)
            return
        kind = "cg" if nbytes == 16 else "ca"
        self.body.stmt(
            f"call void @llvm.nvvm.cp.async.{kind}.shared.global.{nbytes}.s(ptr addrspace(3) {shared}, "
            f"ptr addrspace(1) {source}, i32 {nbytes})"
        )

    def _move(self, shared: str, source: str, nbytes: int) -> None:
        ty = VECTOR_TYPE[nbytes]
        value = self.body.op("cv", f"load {ty}, ptr addrspace(1) {source}, align {nbytes}")
        self.body.stmt(f"store {ty} {value}, ptr addrspace(3) {shared}, align {nbytes}")

    def _commit(self) -> None:
        if self.tile.stages > 1:
            self.body.stmt("call void @llvm.nvvm.cp.async.commit.group()")

    def _wait(self, pending: int) -> None:
        self.body.stmt(f"call void @llvm.nvvm.cp.async.wait.group(i32 {pending})")

    def _barrier(self) -> None:
        self.body.stmt("call void @llvm.nvvm.barrier0()")

    def _compute(self, buffer: str) -> None:
        """The products of one stage: each instruction step, with every fragment of the warp tile multiplied into its
        accumulators. The first product of the stage reads the loop's phis, and each later one the product before."""
        o = self.body.op
        if not self.acc:
            self.acc = [
                [[f"%acc{fm}_{fn}_{q}" for q in range(4)] for fn in range(self.frag_n)] for fm in range(self.frag_m)
            ]
        a_base = o("abase", f"add i64 {buffer}, {self.lane_a}")
        b_base = o("bbase", f"add i64 {buffer}, {self.lane_b}")
        m_base = o("mbase", f"add i64 {buffer}, {self.lane_m}")
        runs = [self._meta_run(m_base, fm) for fm in range(self.frag_m)]
        for j in range(self.geo.steps):
            a = [self._a_fragment(a_base, fm, j) for fm in range(self.frag_m)]
            b = [self._b_fragment(b_base, fn, j) for fn in range(self.frag_n)]
            for fm in range(self.frag_m):
                for fn in range(self.frag_n):
                    self.acc[fm][fn] = self._mma(a[fm], b[fn], self.acc[fm][fn], runs[fm][j])

    def _pointer(self, base: str, offset: int, mask: str | None = None) -> str:
        """The pointer `offset` bytes past `base` in the dynamic shared array."""
        address = self.body.op("off", f"add i64 {base}, {offset}") if offset else base
        if mask:
            address = self.body.op("xoroff", f"xor i64 {address}, {mask}")
        return self.body.op("ptr", f"getelementptr i8, ptr addrspace(3) {DYNAMIC}, i64 {address}")

    def _load(self, pointer: str, ty: str, align: int) -> str:
        return self.body.op("ld", f"load {ty}, ptr addrspace(3) {pointer}, align {align}")

    def _a_fragment(self, base: str, fm: int, j: int) -> list[str]:
        """The `a_regs` words of A the lane holds for fragment `fm` of step `j`: one ldmatrix of the compressed block
        (x4 for a 16 by 16 block of 16-bit elements or of 8-bit ones with 32 bytes a step, x2 for 16 bytes a step, where
        each row is one matrix), or one scalar word per register, register r at row g + 8(r&1) and word t + 4(r>>1)."""
        geo = self.geo
        if self.ldmatrix:
            pointer = self._pointer(base, fm * 16 * geo.a_row + j * geo.step_bytes, self.mask_a)
            return self._ldmatrix(pointer, trans=False, count=self.ins.a_regs)
        words = []
        for r in range(self.ins.a_regs):
            offset = (8 * (r & 1)) * geo.a_row + (r >> 1) * 16 + fm * 16 * geo.a_row + j * geo.step_bytes
            words.append(self._load(self._pointer(base, offset), "i32", 4))
        return words

    def _b_fragment(self, base: str, fn: int, j: int) -> list[str]:
        """The `b_regs` words of B the lane holds for fragment `fn` of step `j`. Register r holds `b_span` consecutive
        rows, the first in the low bits, from row `b_reg_rows * r + b_lane_rows * t` of the step, of column g."""
        ins, geo = self.ins, self.geo
        if self.b_ldmatrix:
            pointer = self._pointer(base, geo.b_offset + j * ins.k * geo.b_row + fn * 8 * ins.element, self.mask_b)
            return self._ldmatrix(pointer, trans=True, count=4)
        words = []
        for r in range(ins.b_regs):
            word = ""
            for i in range(ins.b_span):
                offset = geo.b_offset + (j * ins.k + ins.b_reg_rows * r + i) * geo.b_row + fn * 8 * ins.element
                part = self._element(self._pointer(base, offset), ins.element)
                if i:
                    part = self.body.op("bsh", f"shl i32 {part}, {8 * ins.element * i}")
                word = part if not word else self.body.op("bor", f"or i32 {word}, {part}")
            words.append(word)
        return words

    def _element(self, pointer: str, element: int) -> str:
        """One element of B widened to 32 bits: a word for tf32, otherwise zero-extended."""
        if element == 4:
            return self._load(pointer, "i32", 4)
        ty = ELEMENT_TYPE[element]
        value = self._load(pointer, ty, element)
        return self.body.op("bz", f"zext {ty} {value} to i32")

    def _ldmatrix(self, pointer: str, trans: bool, count: int) -> list[str]:
        """One ldmatrix of `count` (2 or 4) matrices, each word of its result one register of the lane."""
        struct = WORD2 if count == 2 else WORD4
        name = f"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x{count}" + (".trans" if trans else "") + ".b16"
        result = self.body.op("ldm", f"call {struct} @{name}(ptr addrspace(3) {pointer})")
        return [self.body.op("ldmw", f"extractvalue {struct} {result}, {index}") for index in range(count)]

    def _meta_run(self, base: str, fm: int) -> list[str]:
        """The metadata words of the lane for fragment `fm` over the stage's steps: its run of the block, which the copy
        laid out contiguous, read as one vector load and taken apart word by word."""
        geo = self.geo
        pointer = self._pointer(base, geo.m_offset + fm * 8 * self.ins.slots * geo.m_chunk)
        if geo.steps == 1:
            return [self._load(pointer, "i32", 4)]
        ty = f"<{geo.steps} x i32>"
        run = self.body.op("mrun", f"load {ty}, ptr addrspace(3) {pointer}, align {geo.m_chunk}")
        return [self.body.op("mword", f"extractelement {ty} {run}, i32 {j}") for j in range(geo.steps)]

    def _mma(self, a: list[str], b: list[str], c: list[str], meta: str) -> list[str]:
        """The instruction: the words as its operands (bitcast to pairs of halves for f16), the accumulators, the
        metadata and the selector 0. Its four results are the accumulators of the next step."""
        body, ins = self.body, self.ins
        if ins.operand == "<2 x half>":
            a = [body.op("ah", f"bitcast i32 {word} to <2 x half>") for word in a]
            b = [body.op("bh", f"bitcast i32 {word} to <2 x half>") for word in b]
        operands = ", ".join(f"{ins.operand} {word}" for word in (*a, *b))
        accumulators = ", ".join(f"{ins.accumulator} {value}" for value in c)
        result = body.op(
            "mma", f"call {_result(ins)} @{_intrinsic(ins)}({operands}, {accumulators}, i32 {meta}, i32 0)"
        )
        return [body.op("acc", f"extractvalue {_result(ins)} {result}, {index}") for index in range(4)]

    def _epilogue(self) -> None:
        """Store the accumulators: register q of a fragment is row g + 8(q>>1) and column 2t + (q&1) of its block."""
        body, ins = self.body, self.ins
        body.label("done")
        if self.tile.stages > 1:
            self._wait(0)
        if self.tile.coalesced:
            self._barrier()
        bases: dict[tuple[int, int], str] = {}
        for fm in range(self.frag_m):
            for half in range(2):
                rows = body.op("outrows", f"mul i64 %n, {16 * fm + 8 * half}")
                bases[fm, half] = body.op("outbase", f"add i64 {self.out0}, {rows}")
        for fm in range(self.frag_m):
            for fn in range(self.frag_n):
                for half in range(2):
                    index = body.op("outidx", f"add i64 {bases[fm, half]}, {8 * fn}")
                    ty = ins.store or ins.accumulator
                    pair = f"<2 x {ty}>"
                    vector = "undef"
                    for lane in range(2):
                        value = self.acc[fm][fn][2 * half + lane]
                        if ins.store:
                            value = body.op("rounded", f"fptrunc float {value} to {ty}")
                        vector = body.op("pair", f"insertelement {pair} {vector}, {ty} {value}, i32 {lane}")
                    if self.tile.coalesced:
                        row = body.op("warp_row", f"add i64 {self.wrow}, {self.grp}")
                        row = body.op("store_row", f"add i64 {row}, {16 * fm + 8 * half}")
                        col = body.op("warp_col", f"add i64 {self.wcol}, {8 * fn}")
                        quad = body.op("quad_pair", f"mul i64 {self.quad}, 2")
                        col = body.op("store_col", f"add i64 {col}, {quad}")
                        addr = self._output_shared(row, col)
                        body.stmt(f"store {pair} {vector}, ptr addrspace(3) {addr}, align 4")
                        continue
                    pointer = body.op("outptr", f"getelementptr {ty}, ptr addrspace(1) %c, i64 {index}")
                    body.stmt(f"store {pair} {vector}, ptr addrspace(1) {pointer}, align {4 if ins.store else 8}")
        if self.tile.coalesced:
            self._barrier()
            addr = body.op("dest", "ptrtoint ptr addrspace(1) %c to i64")
            low = body.op("low", f"and i64 {addr}, 15")
            aligned = body.op("aligned", f"icmp eq i64 {low}, 0")
            body.stmt(f"br i1 {aligned}, label %wide, label %pairs")
            body.label("wide")
            self._store_rows(16)
            body.stmt("ret void")
            body.label("pairs")
            self._store_rows(4)
        body.stmt("ret void")

    def _output_shared(self, row: str, col: str) -> str:
        o = self.body.op
        base = o("row_byte", f"mul i64 {row}, {self.tile.block_n * 2}")
        offset = o("col_byte", f"mul i64 {col}, 2")
        index = o("shared_byte", f"add i64 {base}, {offset}")
        return self._pointer(index, 0, self._row_mask(row, self.tile.block_n * 2))

    def _store_rows(self, alignment: int) -> None:
        """Reuse the drained input ring to give each lane eight adjacent outputs."""
        o, tile = self.body.op, self.tile
        for start in range(0, tile.block_m * tile.block_n // 8, tile.threads):
            chunk = o("chunk", f"add i64 {self.thread}, {start}")
            row = o("row", f"udiv i64 {chunk}, {tile.block_n // 8}")
            column = o("column", f"urem i64 {chunk}, {tile.block_n // 8}")
            column = o("col", f"mul i64 {column}, 8")
            src = self._output_shared(row, column)
            value = self._load(src, "<4 x i32>", 16)
            r = o("globalr", f"add i64 {row}, {self.row0}")
            c = o("globalc", f"add i64 {column}, {self.col0}")
            first = o("gfirst", f"mul i64 {r}, %n")
            idx = o("outindex", f"add i64 {first}, {c}")
            ptr = o("outptr", f"getelementptr i16, ptr addrspace(1) %c, i64 {idx}")
            self.body.stmt(f"store <4 x i32> {value}, ptr addrspace(1) {ptr}, align {alignment}")


def _log2(value: int) -> int:
    return value.bit_length() - 1
