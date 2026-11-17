"""The N:M structured sparse tensor core product, `mma.sp::ordered_metadata.sync.aligned`, as NVVM IR: one kernel per
instruction shape and tiling, and the GEMM that tiles a whole product with it.

A block computes a `block_m` by `block_n` tile of C with `warps_m` by `warps_n` warps. Each warp owns a warp tile of
fragments, one 16 by 8 block of C each: a fragment is one `mma.sp`, which multiplies the 16 by K compressed A rows of
its block, the metadata words of those rows and a dense K by 8 B operand. The block walks K in stages of `stage_steps`
instruction steps. A stage's A rows, B rows and metadata are copied into shared memory through a ring of `stages`
buffers: one buffer is a synchronous copy, more are a cp.async ring that keeps `stages - 1` stages in flight. Fragments
come from shared memory by `ldmatrix` for 16-bit elements and by scalar loads for the others.

The rows of `INSTRUCTIONS` are the shapes proven bit-exact on the owned cards: 2:4 for f16, bf16, s8 and u8 at
m16n8k32, 1:2 for tf32 at m16n8k8, and 2:4 for e4m3 and e5m2 at m16n8k64 from sm_89. Lane `4g + t` supplies the A
registers of rows g and g+8 and the B registers of column g, and the metadata word of its slot; the fragments and
metadata layouts follow the PTX ISA 9.4 (sections 9.7.16.6.2 and 9.7.16.6.3, figures 116 to 140). The metadata of a
block is laid out per 16-row block, row group g and slot, with the words of every K step contiguous, so a stage copies
whole runs of it. Every instruction is an `llvm.nvvm` intrinsic that libNVVM compiles, so no inline PTX is written.
"""

from krn._internals.dataclass import value
from krn.compiler.dtypes import BF16, F16, F32, U8, Dtype, from_sketch, sint
from krn.errors import TargetError
from krn.types import f8e4m3fn, f8e5m2

from .llvm_type import TARGET
from .shared_arrays import DYNAMIC

E4M3 = from_sketch(f8e4m3fn)
E5M2 = from_sketch(f8e5m2)
TRIPLE = "nvptx64-nvidia-cuda"
DATALAYOUT = (
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
)
WORD2 = "{ i32, i32 }"  # the result of one ldmatrix.x2
WORD4 = "{ i32, i32, i32, i32 }"  # the result of one ldmatrix.x4
MAX_DYNAMIC_BYTES = 99 * 1024  # the opt-in limit of dynamic shared memory per block on sm_86, sm_89 and sm_120
ELEMENT_TYPE = {1: "i8", 2: "i16", 4: "i32"}
VECTOR_TYPE = {4: "i32", 8: "<2 x i32>", 16: "<4 x i32>"}  # a synchronous copy moves a chunk as one vector
PAD = 16  # bytes a shared row carries past its data, so the eight rows of an ldmatrix fall on distinct banks
STAGE_STEPS = (1, 2, 4)  # a copy moves at most 16 bytes, so a stage's metadata run is 4 bytes for each step
FRAGMENTS = ("ldmatrix", "scalar")
NOT_COVERED = (
    "the sparse tensor core rows are f16, bf16, s8 and u8 at 2:4, e4m3 and e5m2 at 2:4 from sm_89, and f32 at 1:2 "
    'with precision="tf32"'
)
OPEN_INSTEAD = "multiply NM.to_dense() with a dense product, which runs on any target"


@value
class Instruction:
    """One `mma.sp` shape. `element` is the bytes of an A or B element. Register `r` of A holds rows g (even r) or g+8
    (odd r) at the words of its slot, and register `r` of B holds `b_span` rows of column g from row `b_reg_rows * r +
    b_lane_rows * t`. `slots` metadata words per row group and K step: thread `t & (slots - 1)` supplies one. `metadata`
    names the word layout: `pair` (f16, bf16: rows g and g+8 share a word, four chunks of each), `quad` (tf32: one word
    per quad, rows g and g+8 with four 2-wide chunks of each) or `row` (8-bit: one row of a half step per word)."""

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


def instruction(dtype: Dtype, n: int, m: int, target: str = TARGET) -> Instruction:
    """The sparse instruction that multiplies `dtype` operands under an `n` of `m` pattern; refused by name on `target`
    when the sparse unit has no such row."""
    if (found := INSTRUCTIONS.get((dtype, n, m))) is None:
        raise TargetError(f"a {n}:{m} sparse product of {dtype}", target, NOT_COVERED, OPEN_INSTEAD)
    return found


@value
class Tiling:
    """How one block computes its `block_m` by `block_n` tile of C: `warps_m` by `warps_n` warps, each owning the
    fragments of its warp tile. A stage holds `stage_steps` instruction steps of K. `stages` buffers hold the stages:
    one is a synchronous copy, two or more a cp.async ring that keeps `stages - 1` stages in flight. `fragments` is
    `ldmatrix`, which reads A by ldmatrix for every element and B by it for 16-bit elements (the B words of the other
    elements gather one element from each of four or more rows, which no 16-bit ldmatrix does), or `scalar`, which
    reads every word by a scalar load and is the reference the ldmatrix path is checked against."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    stage_steps: int
    stages: int
    fragments: str

    def __post_init__(self) -> None:
        if self.stage_steps not in STAGE_STEPS:
            raise ValueError(f"a stage holds {STAGE_STEPS} instruction steps, not {self.stage_steps}")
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
            and (k // ins.k) % self.stage_steps == 0
            and _Geometry(ins, self).total <= MAX_DYNAMIC_BYTES
        )


# The candidates in order of preference: the first one that covers a product runs it. The last is one fragment per
# block, which covers every product whose rows and columns are multiples of 16 and 8.
TILINGS = (
    Tiling(block_m=128, block_n=128, warps_m=2, warps_n=4, stage_steps=2, stages=3, fragments="ldmatrix"),
    Tiling(block_m=64, block_n=16, warps_m=4, warps_n=1, stage_steps=2, stages=3, fragments="ldmatrix"),
    Tiling(block_m=32, block_n=32, warps_m=2, warps_n=4, stage_steps=1, stages=3, fragments="ldmatrix"),
    Tiling(block_m=32, block_n=16, warps_m=2, warps_n=2, stage_steps=1, stages=3, fragments="ldmatrix"),
    Tiling(block_m=16, block_n=8, warps_m=1, warps_n=1, stage_steps=1, stages=1, fragments="ldmatrix"),
)


def tiling(ins: Instruction, rows: int, columns: int, k: int) -> Tiling:
    """The first of `TILINGS` that covers a `rows` by `columns` product whose K is `k`."""
    for candidate in TILINGS:
        if candidate.fits(ins, rows, columns, k):
            return candidate
    raise ValueError(f"no tiling covers a sparse product of {rows} by {columns} with K = {k}")


def kernel_name(ins: Instruction, tile: Tiling) -> str:
    """The name of the kernel of `ins` under `tile`, which keys its compiled and loaded copies."""
    return (
        f"{ins.name}_b{tile.block_m}x{tile.block_n}_w{tile.warps_m}x{tile.warps_n}"
        f"_s{tile.stage_steps}x{tile.stages}_{tile.fragments}"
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
    """The shared-memory layout of one stage of a tiling, and the chunks its copies move. A stage holds the A rows
    (compressed values, `a_row` bytes each, for `steps` instruction steps), the B rows (`b_row` bytes each) and the
    metadata of the block, `m_chunks` runs of `m_chunk` bytes, one per 16-row block, row group and slot. The buffers of
    a ring follow one another, so buffer `b` starts at `b * stage` bytes of the dynamic shared array."""

    def __init__(self, ins: Instruction, tile: Tiling) -> None:
        self.steps = tile.stage_steps
        self.step_bytes = 8 * ins.a_regs  # compressed bytes of one A row in one instruction step
        self.stage_a = self.step_bytes * self.steps
        self.a_row = self.stage_a + PAD
        self.a_per_row = self.stage_a // 16
        self.a_chunks = tile.block_m * self.a_per_row
        b_row_bytes = tile.block_n * ins.element
        self.b_chunk = _chunk(b_row_bytes)
        self.b_per_row = b_row_bytes // self.b_chunk
        self.b_rows = ins.k * self.steps
        self.b_row = b_row_bytes + PAD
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
    """The one function of a kernel: the lane and block values, the prologue, the K loop and the epilogue. A
    synchronous loop copies each stage into its one buffer between two barriers. A cp.async loop waits until the stage
    it computes has landed, barriers, issues the copy of the stage `stages - 1` ahead, and then computes its own."""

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
        head = [
            f"define ptx_kernel void @{kernel_name(self.ins, self.tile)}(ptr addrspace(1) %a, ptr addrspace(1) %meta, "
            "ptr addrspace(1) %b, ptr addrspace(1) %c, i64 %k, i64 %n) {",
            "entry:",
        ]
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
        block = o("block", f"zext i32 {cta} to i64")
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
        block_row = o("blockrow", f"udiv i64 {block}, {tiles_n}")
        block_col = o("blockcol", f"urem i64 {block}, {tiles_n}")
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
        else:
            a_row = o("scrow", f"add i64 {self.wrow}, {self.grp}")
            a_bytes = o("scabytes", f"mul i64 {a_row}, {geo.a_row}")
            a_word = o("scword", f"shl i64 {self.quad}, 2")
            self.lane_a = o("lanea", f"add i64 {a_bytes}, {a_word}")
        if self.b_ldmatrix:
            b_row = o("ldbrow", f"mul i64 {self.lane}, {geo.b_row}")
            b_col = o("ldbcol", f"mul i64 {self.wcol}, {ins.element}")
            self.lane_b = o("laneb", f"add i64 {b_row}, {b_col}")
        else:
            b_row = o("scbrow", f"mul i64 {self.quad}, {ins.b_lane_rows * geo.b_row}")
            b_col = o("scbcol", f"add i64 {self.wcol}, {self.grp}")
            b_col = o("scbbytes", f"mul i64 {b_col}, {ins.element}")
            self.lane_b = o("laneb", f"add i64 {b_row}, {b_col}")
        meta_block = o("metablk", f"lshr i64 {self.wrow}, 4")
        meta_block = o("metablkbytes", f"mul i64 {meta_block}, {8 * ins.slots * geo.m_chunk}")
        meta_group = o("metagrp", f"mul i64 {self.grp}, {ins.slots * geo.m_chunk}")
        meta_slot = o("metaslot", f"mul i64 {slot}, {geo.m_chunk}")
        meta_run = o("metarun", f"add i64 {meta_block}, {meta_group}")
        self.lane_m = o("lanem", f"add i64 {meta_run}, {meta_slot}")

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
        self._wait(stages - 2)
        self._barrier()
        ahead = o("ahead", f"add i64 %kt, {stages - 1}")
        ahead_valid = o("aheadvalid", f"icmp ult i64 {ahead}, {self.stage_count}")
        ahead_buffer = o("aheadbuf", f"urem i64 {ahead}, {stages}")
        ahead_offset = o("aheadoff", f"mul i64 {ahead_buffer}, {geo.stage}")
        self._issue(ahead, ahead_offset, ahead_valid)
        self._commit()
        current_buffer = o("curbuf", f"urem i64 %kt, {stages}")
        current_offset = o("curoff", f"mul i64 {current_buffer}, {geo.stage}")
        self._loop_end(at, current_offset)

    def _synchronous_loop(self) -> None:
        at = self._open_loop()
        self._barrier()
        self._issue("%kt", "0", None)
        self._barrier()
        self._loop_end(at, "0")

    def _loop_end(self, at: int, buffer: str) -> None:
        """The product of one stage, then the back edge. The loop's phis go in front of its first line, at `at`."""
        body = self.body
        self._compute(buffer)
        body.stmt("%kt.next = add i64 %kt, 1")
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
        i64 offsets into their array. A copy under `cond` runs in a branch on it, so a chunk or a stage that is not
        there is never touched: a cp.async of size zero would still zero its destination, a real chunk's bytes."""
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

    def _pointer(self, base: str, offset: int) -> str:
        """The pointer `offset` bytes past `base` in the dynamic shared array."""
        address = self.body.op("off", f"add i64 {base}, {offset}") if offset else base
        return self.body.op("ptr", f"getelementptr i8, ptr addrspace(3) {DYNAMIC}, i64 {address}")

    def _load(self, pointer: str, ty: str, align: int) -> str:
        return self.body.op("ld", f"load {ty}, ptr addrspace(3) {pointer}, align {align}")

    def _a_fragment(self, base: str, fm: int, j: int) -> list[str]:
        """The `a_regs` words of A the lane holds for fragment `fm` of step `j`: one ldmatrix of the compressed block
        (x4 for a 16 by 16 block of 16-bit elements or of 8-bit ones with 32 bytes a step, x2 for 16 bytes a step, where
        each row is one matrix), or one scalar word per register, register r at row g + 8(r&1) and word t + 4(r>>1)."""
        geo = self.geo
        if self.ldmatrix:
            pointer = self._pointer(base, fm * 16 * geo.a_row + j * geo.step_bytes)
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
            pointer = self._pointer(base, geo.b_offset + j * ins.k * geo.b_row + fn * 8 * ins.element)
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
        bases: dict[tuple[int, int], str] = {}
        for fm in range(self.frag_m):
            for half in range(2):
                rows = body.op("outrows", f"mul i64 %n, {16 * fm + 8 * half}")
                bases[fm, half] = body.op("outbase", f"add i64 {self.out0}, {rows}")
        for fm in range(self.frag_m):
            for fn in range(self.frag_n):
                for q in range(4):
                    index = body.op("outidx", f"add i64 {bases[fm, q >> 1]}, {8 * fn + (q & 1)}")
                    pointer = body.op("outptr", f"getelementptr {ins.accumulator}, ptr addrspace(1) %c, i64 {index}")
                    body.stmt(f"store {ins.accumulator} {self.acc[fm][fn][q]}, ptr addrspace(1) {pointer}, align 4")
        body.stmt("ret void")


def _log2(value: int) -> int:
    return value.bit_length() - 1
