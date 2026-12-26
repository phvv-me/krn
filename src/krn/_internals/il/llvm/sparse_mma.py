from dataclasses import replace
from functools import lru_cache

from ....compiler.dtypes import BF16, F16, Dtype
from ....constants import SPECIALIZATIONS
from ....errors import TargetError
from ...dataclass import value
from .llvm_type import TARGET
from .shared_arrays import DYNAMIC

TRIPLE = "nvptx64-nvidia-cuda"
DATALAYOUT = (
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
)
WORD4 = "{ i32, i32, i32, i32 }"
PAD = 16
ELEMENT = 2
NOT_COVERED = "krn multiplies f16 and bf16 on the sparse tensor cores, at 2:4"
OPEN_INSTEAD = "multiply NM.to_dense() with a dense product, which runs on any target"


@value
class Instruction:
    """One `mma.sp` of 32 of k over 16-bit elements, which takes 4 words of A, 4 of B and `slots` words of metadata."""

    name: str
    operand: str
    suffix: str
    store: str = ""
    k: int = 32
    slots: int = 2
    metadata: str = "pair"
    accumulator: str = "float"
    minimum_sm: int = 80
    precision: str = "exact"


INSTRUCTIONS = {
    F16: Instruction(name="nm24_f16", operand="<2 x half>", suffix="f32.f32"),
    BF16: Instruction(name="nm24_bf16", operand="i32", suffix="bf16"),
}
STORED = {F16: "half", BF16: "bfloat"}


def instruction(dtype: Dtype, n: int, m: int, target: str = TARGET, *, narrow: bool = False) -> Instruction:
    """The sparse instruction that multiplies `dtype` operands under an `n` of `m` pattern, refused by name on `target`
    where krn has none. A `narrow` one rounds its float32 sums back to `dtype` at the store."""
    found = INSTRUCTIONS.get(dtype)
    if found is None or (n, m) != (2, 4):
        raise TargetError(f"a {n}:{m} sparse product of {dtype}", target, NOT_COVERED, OPEN_INSTEAD)
    return replace(found, name=f"{found.name}_narrow", store=STORED[dtype]) if narrow else found


@value
class Tiling:
    """How one block computes its `block_m` by `block_n` tile of C: `warps_m` by `warps_n` warps, each owning the
    fragments of its warp tile. A stage holds `stage_steps` instruction steps of K, and the copies run `stages - 1`
    of them ahead."""

    block_m: int
    block_n: int
    warps_m: int
    warps_n: int
    stage_steps: int
    stages: int = 3

    @property
    def threads(self) -> int:
        return 32 * self.warps_m * self.warps_n

    def fits(self, ins: Instruction, rows: int, columns: int, k: int) -> bool:
        """Whether the tiling covers a `rows` by `columns` product whose K is `k`: its blocks divide the output and its
        stages divide K."""
        return rows % self.block_m == 0 and columns % self.block_n == 0 and k % (ins.k * self.stage_steps) == 0


TILINGS = (
    Tiling(block_m=128, block_n=128, warps_m=2, warps_n=4, stage_steps=2),
    Tiling(block_m=64, block_n=16, warps_m=4, warps_n=1, stage_steps=2),
    Tiling(block_m=32, block_n=32, warps_m=2, warps_n=4, stage_steps=1),
    Tiling(block_m=32, block_n=16, warps_m=2, warps_n=2, stage_steps=1),
    Tiling(block_m=16, block_n=8, warps_m=1, warps_n=1, stage_steps=1),
)
_TILE_64 = Tiling(block_m=64, block_n=64, warps_m=2, warps_n=2, stage_steps=2)
_TILE_32 = Tiling(block_m=64, block_n=32, warps_m=2, warps_n=2, stage_steps=2)
_DESKTOP = {4: TILINGS[1], 9: _TILE_32, 16: _TILE_64, 24: _TILE_64, 25: _TILE_64, 36: _TILE_64}
_PROFILES = {
    "sm_86": _DESKTOP,
    "sm_89": {**_DESKTOP, 48: _TILE_64, 49: _TILE_64, 64: _TILE_64},
    "sm_120a": _DESKTOP,
    "sm_110a": {4: _TILE_32, 9: _TILE_64, 24: _TILE_64, 25: _TILE_64},
}


@value
class Selection:
    tile: Tiling
    reason: str
    blocks: int
    shared: int
    name: str


@lru_cache(maxsize=SPECIALIZATIONS)
def select(ins: Instruction, rows: int, columns: int, k: int, *, arch: str = "") -> Selection:
    """The tile of a product: the one a profile of its output grid found fastest, else the first that covers it."""
    measured = None
    whole = rows % 128 == columns % 128 == 0 and max(rows, columns) <= 1024 and k in (512, 1024)
    if whole and not ins.store:
        measured = _PROFILES.get(arch, {}).get((rows // 128) * (columns // 128))
    tried = TILINGS if measured is None else (measured, *TILINGS)
    tile = next((each for each in tried if each.fits(ins, rows, columns, k)), None)
    if tile is None:
        raise ValueError(f"no tiling covers a sparse product of {rows} by {columns} with K = {k}")
    return Selection(
        tile=tile,
        reason="profiled output grid" if tile is measured else "first legal tile",
        blocks=(rows // tile.block_m) * (columns // tile.block_n),
        shared=dynamic_bytes(ins, tile),
        name=kernel_name(ins, tile),
    )


def kernel_name(ins: Instruction, tile: Tiling) -> str:
    """The name of the kernel of `ins` under `tile`, which keys its compiled and loaded copies."""
    return f"{ins.name}_b{tile.block_m}x{tile.block_n}_w{tile.warps_m}x{tile.warps_n}_s{tile.stage_steps}x{tile.stages}"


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
            *_declarations(ins, geometry),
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


def _declarations(ins: Instruction, geometry: _Geometry) -> list[str]:
    """The intrinsics the kernel calls, each declared once."""
    operands = [*([ins.operand] * 8), *([ins.accumulator] * 4), "i32", "i32"]
    copies = [
        f"declare void @llvm.nvvm.cp.async.{'cg' if nbytes == 16 else 'ca'}.shared.global.{nbytes}.s"
        "(ptr addrspace(3), ptr addrspace(1), i32)"
        for nbytes in sorted({16, geometry.b_chunk, geometry.m_chunk})
    ]
    return [
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()",
        "declare void @llvm.nvvm.barrier0()",
        f"declare {_result(ins)} @{_intrinsic(ins)}({', '.join(operands)})",
        "declare void @llvm.nvvm.cp.async.commit.group()",
        "declare void @llvm.nvvm.cp.async.wait.group(i32)",
        *copies,
        f"declare {WORD4} @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16(ptr addrspace(3))",
        f"declare {WORD4} @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16(ptr addrspace(3))",
    ]


def _align(offset: int) -> int:
    return -(-offset // 16) * 16


def _chunk(row_bytes: int) -> int:
    """The widest copy, 16, 8 or 4 bytes, that moves whole rows of `row_bytes`."""
    return 16 if row_bytes % 16 == 0 else 8 if row_bytes % 8 == 0 else 4


class _Geometry:
    """The shared-memory layout of one stage of a tiling, and the chunks its copies move."""

    def __init__(self, ins: Instruction, tile: Tiling) -> None:
        self.steps = tile.stage_steps
        self.step_bytes = 32
        self.stage_a = self.step_bytes * self.steps
        self.a_row = self.stage_a + PAD
        self.a_per_row = self.stage_a // 16
        self.a_chunks = tile.block_m * self.a_per_row
        b_row_bytes = tile.block_n * ELEMENT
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
    """The one function of a kernel: the lane and block values, the prologue, the K loop and the epilogue."""

    def __init__(self, ins: Instruction, tile: Tiling, geometry: _Geometry) -> None:
        self.ins = ins
        self.tile = tile
        self.geo = geometry
        self.body = _Body()
        self.warp_rows = tile.block_m // tile.warps_m
        self.warp_cols = tile.block_n // tile.warps_n
        self.frag_m = self.warp_rows // 16
        self.frag_n = self.warp_cols // 8
        self.acc = [
            [[f"%acc{fm}_{fn}_{q}" for q in range(4)] for fn in range(self.frag_n)] for fm in range(self.frag_m)
        ]

    def lines(self) -> list[str]:
        head = [
            f"define ptx_kernel void @{kernel_name(self.ins, self.tile)}(ptr addrspace(1) %a, ptr addrspace(1) %meta, "
            "ptr addrspace(1) %b, ptr addrspace(1) %c, i64 %k, i64 %n) {",
            "entry:",
        ]
        self._entry()
        self._prologue()
        self._loop()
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
        byte `16 * (l >> 4)`, and B row `l`)."""
        o, ins, geo = self.body.op, self.ins, self.geo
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
        b_row = o("ldbrow", f"mul i64 {self.lane}, {geo.b_row}")
        b_col = o("ldbcol", f"mul i64 {self.wcol}, {ELEMENT}")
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

    def _loop(self) -> None:
        """The loop over the stages of K: each pass waits for its stage, queues the one `stages - 1` ahead and
        multiplies. The phis of the accumulators go before its first instruction once their next values are known."""
        body, geo, stages = self.body, self.geo, self.tile.stages
        o, before = body.op, body.block
        body.stmt("br label %loop")
        body.label("loop")
        first = len(body.lines)
        self._wait(stages - 2)
        self._barrier()
        ahead = o("ahead", f"add i64 %kt, {stages - 1}")
        ahead_valid = o("aheadvalid", f"icmp ult i64 {ahead}, {self.stage_count}")
        ahead_buffer = o("aheadbuf", f"urem i64 {ahead}, {stages}")
        ahead_offset = o("aheadoff", f"mul i64 {ahead_buffer}, {geo.stage}")
        current = o("current", "add i64 %kt, 0")
        current_buffer = o("curbuf", f"urem i64 {current}, {stages}")
        current_offset = o("curoff", f"mul i64 {current_buffer}, {geo.stage}")
        self._issue(ahead, ahead_offset, ahead_valid)
        self._commit()
        self._compute(current_offset)
        body.stmt("%kt.next = add i64 %kt, 1")
        more = o("more", f"icmp ult i64 %kt.next, {self.stage_count}")
        body.stmt(f"br i1 {more}, label %loop, label %done")
        phis = [
            f"  %acc{fm}_{fn}_{q} = phi {self.ins.accumulator} [ 0.0, %{before} ], [ {value}, %{body.block} ]"
            for fm, row in enumerate(self.acc)
            for fn, fragment in enumerate(row)
            for q, value in enumerate(fragment)
        ]
        body.lines[first:first] = [f"  %kt = phi i64 [ 0, %{before} ], [ %kt.next, %{body.block} ]", *phis]

    def _issue(self, stage: str, buffer: str, valid: str) -> None:
        """The copies of stage `stage` (an i64 value) into the buffer at byte `buffer` (an i64 value): the compressed
        rows of A, the dense rows of B and the metadata of the block. `valid` is the i1 that the stage exists."""
        o, geo, ins = self.body.op, self.geo, self.ins
        self._copy_a(o("stagea", f"mul i64 {stage}, {geo.stage_a}"), buffer, valid)
        self._copy_b(o("stageb", f"mul i64 {stage}, {ins.k * geo.steps}"), buffer, valid)
        self._copy_m(o("stagem", f"mul i64 {stage}, {geo.steps}"), buffer, valid)

    def _copy_a(self, first: str, buffer: str, valid: str) -> None:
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

    def _copy_b(self, first: str, buffer: str, valid: str) -> None:
        """A row of B is `b_per_row` chunks of `b_chunk` bytes; the stage's rows start at dense row `first / n`."""
        o, geo = self.body.op, self.geo
        for c, cond in self._rounds(geo.b_chunks, valid):
            row = o("brow", f"udiv i64 {c}, {geo.b_per_row}")
            column = o("bcol", f"mul i64 {o('bcolc', f'urem i64 {c}, {geo.b_per_row}')}, {geo.b_chunk}")
            dense_row = o("bdrow", f"add i64 {first}, {row}")
            element = o("belem", f"add i64 {o('belemrow', f'mul i64 {dense_row}, %n')}, {self.col0}")
            source = o("bsrc", f"add i64 {o('bsrcbytes', f'mul i64 {element}, {ELEMENT}')}, {column}")
            within = o("bsmem", f"mul i64 {row}, {geo.b_row}")
            target = o("bdst", f"add i64 {buffer}, {o('bdstrow', f'add i64 {within}, {column}')}")
            target = o("bdstoff", f"add i64 {target}, {geo.b_offset}")
            self._copy(target, self._global("b", source), geo.b_chunk, cond)

    def _copy_m(self, first: str, buffer: str, valid: str) -> None:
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

    def _rounds(self, total: int, valid: str) -> list[tuple[str, str]]:
        """The chunk index of each round in which the threads copy `total` chunks, and the i1 under which the chunk is
        copied: the chunk count for a round that some threads leave over, and the stage's `valid`."""
        o, threads = self.body.op, self.tile.threads
        rounds: list[tuple[str, str]] = []
        for first in range(0, total, threads):
            chunk = o("chunk", f"add i64 {self.thread}, {first}")
            cond = valid
            if first + threads > total:
                inside = o("inside", f"icmp ult i64 {chunk}, {total}")
                cond = o("both", f"and i1 {inside}, {valid}")
            rounds.append((chunk, cond))
        return rounds

    def _global(self, name: str, offset: str) -> str:
        return self.body.op(f"g{name}", f"getelementptr i8, ptr addrspace(1) %{name}, i64 {offset}")

    def _copy(self, target: str, source: str, nbytes: int, cond: str) -> None:
        """One asynchronous copy, where `cond` holds, of `nbytes` from global `source` to byte `target` of the dynamic
        shared array."""
        body = self.body
        shared = body.op("sh", f"getelementptr i8, ptr addrspace(3) {DYNAMIC}, i64 {target}")
        taken, joined = body.fresh("copy"), body.fresh("copied")
        body.stmt(f"br i1 {cond}, label %{taken}, label %{joined}")
        body.label(taken)
        body.stmt(
            f"call void @llvm.nvvm.cp.async.{'cg' if nbytes == 16 else 'ca'}.shared.global.{nbytes}.s"
            f"(ptr addrspace(3) {shared}, ptr addrspace(1) {source}, i32 {nbytes})"
        )
        body.stmt(f"br label %{joined}")
        body.label(joined)

    def _commit(self) -> None:
        self.body.stmt("call void @llvm.nvvm.cp.async.commit.group()")

    def _wait(self, pending: int) -> None:
        self.body.stmt(f"call void @llvm.nvvm.cp.async.wait.group(i32 {pending})")

    def _barrier(self) -> None:
        self.body.stmt("call void @llvm.nvvm.barrier0()")

    def _compute(self, buffer: str) -> None:
        """The products of one stage: each instruction step, with every fragment of the warp tile multiplied into its
        accumulators. The first product of the stage reads the loop's phis, and each later one the product before."""
        o = self.body.op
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

    def _a_fragment(self, base: str, fm: int, j: int) -> list[str]:
        """The 4 words of A the lane holds for fragment `fm` of step `j`: a compressed 16 by 16 block."""
        return self._ldmatrix(self._pointer(base, fm * 16 * self.geo.a_row + j * self.geo.step_bytes), "")

    def _b_fragment(self, base: str, fn: int, j: int) -> list[str]:
        """The 4 words of B the lane holds for fragment `fn` of step `j`: a transposed 32 by 8 block."""
        offset = self.geo.b_offset + j * self.ins.k * self.geo.b_row + fn * 8 * ELEMENT
        return self._ldmatrix(self._pointer(base, offset), ".trans")

    def _ldmatrix(self, pointer: str, trans: str) -> list[str]:
        """One ldmatrix of 4 matrices, each word of its result one register of the lane."""
        name = f"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4{trans}.b16"
        result = self.body.op("ldm", f"call {WORD4} @{name}(ptr addrspace(3) {pointer})")
        return [self.body.op("ldmw", f"extractvalue {WORD4} {result}, {index}") for index in range(4)]

    def _meta_run(self, base: str, fm: int) -> list[str]:
        """The metadata words of the lane for fragment `fm` over the stage's steps: its run of the block, which the copy
        laid out contiguous, read as one vector load and taken apart word by word."""
        geo = self.geo
        pointer = self._pointer(base, geo.m_offset + fm * 8 * self.ins.slots * geo.m_chunk)
        if geo.steps == 1:
            return [self.body.op("ld", f"load i32, ptr addrspace(3) {pointer}, align 4")]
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
        self._wait(0)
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
                    pointer = body.op("outptr", f"getelementptr {ty}, ptr addrspace(1) %c, i64 {index}")
                    body.stmt(f"store {pair} {vector}, ptr addrspace(1) {pointer}, align {4 if ins.store else 8}")
        body.stmt("ret void")


def _log2(value: int) -> int:
    return value.bit_length() - 1
