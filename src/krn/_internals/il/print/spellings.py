from collections.abc import Callable, Mapping

from ....compiler.dtypes import BF16, F16, F32
from ....errors import TargetError
from ...nvvm.asynchrony import (
    BULK_LOAD,
    MBARRIER_ARRIVE,
    MBARRIER_ARRIVE_EXPECT,
    MBARRIER_INIT,
    MBARRIER_TRY_WAIT,
    MBARRIER_TRY_WAIT_STATE,
    WAIT_TRIES,
)
from ...nvvm.llvm_type import ScalarType
from ...nvvm.math_functions import MathFunctions
from ...nvvm.memory import CLUSTER_SPACE, MAPA
from ...nvvm.mma import F32_STRUCT, LDMATRIX, MMA, MMA_SUFFIX, WORD_STRUCT
from ...nvvm.pointer import Pointer
from ...nvvm.simdgroup import BLOCK, BLOCKS, DEVICE_STORE, STORE, ZERO
from .function import SsaFunction
from .operand import Operand, build, lanes

type Attr = str | int | bool
type Spell = Callable[[SsaFunction, Mapping[str, Attr], tuple[Operand, ...]], str]

SPELLINGS: dict[str, Spell] = {}
NARROW_TYPES = ("e4m3", "e5m2", "e3m2", "e2m3", "e2m1")
UNIT_SCALE = 0x7F7F7F7F
SIMD_SHUFFLES = {
    "idx": "air.simd_shuffle.i32",
    "up": "air.simd_shuffle_up.i32",
    "down": "air.simd_shuffle_down.i32",
    "xor": "air.simd_shuffle_xor.i32",
}
SIMD_SUFFIXES = {
    "u32": "u.i32", "i32": "s.i32", "u16": "u.i16", "i16": "s.i16",
    "u8": "u.i8", "i8": "s.i8", "f32": "f32", "f16": "f16",
}  # fmt: skip


def spells(*names: str) -> Callable[[Spell], Spell]:
    """Registers a spelling under the dotted names of the nodes it prints."""

    def register(spell: Spell) -> Spell:
        SPELLINGS.update(dict.fromkeys(names, spell))
        return spell

    return register


def refuse(function: SsaFunction, name: str) -> TargetError:
    """The refusal of a node no spelling covers: named, for the dialect that was asked to print it."""
    return function.dialect.refuse(
        f"the legal node {name}",
        "the printer has no spelling for it on this target",
        "keep the operation in its planned form, or add its spelling to krn._internals.il.print.spellings",
    )


def _call(symbol: str, returns: str) -> Spell:
    """A node that is one call of `symbol`, which names its attributes in braces, on operands of their own types."""

    def spell(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
        return function.invoke(symbol.format(**attrs), returns, tuple((o.type, o.text) for o in operands))

    return spell


def _fields(function: SsaFunction, struct: str, value: str, count: int) -> tuple[str, ...]:
    return tuple(function.compute(f"extractvalue {struct} {value}, {index}") for index in range(count))


SPELLINGS["nv.shfl_sync"] = _call("llvm.nvvm.shfl.sync.{mode}.i32", "i32")
SPELLINGS["nv.redux_sync"] = _call("llvm.nvvm.redux.sync.{op}", "i32")
SPELLINGS["nv.activemask"] = _call("llvm.nvvm.activemask", "i32")
SPELLINGS["nv.bar_warp_sync"] = _call("llvm.nvvm.bar.warp.sync", "void")
SPELLINGS["nv.barrier_count"] = _call("llvm.nvvm.barrier0.{op}", "i32")
SPELLINGS["nv.cp_async_commit"] = _call("llvm.nvvm.cp.async.commit.group", "void")
SPELLINGS["nv.cp_async_wait"] = _call("llvm.nvvm.cp.async.wait.group", "void")
SPELLINGS["nv.cp_async_wait_all"] = _call("llvm.nvvm.cp.async.wait.all", "void")
SPELLINGS["apple.simd_ballot"] = _call("air.simd_ballot.i64", "i64")


SPELLINGS["nv.mbarrier_init"] = _call(MBARRIER_INIT, "void")
SPELLINGS["nv.mbarrier_arrive"] = _call(MBARRIER_ARRIVE, "i64")
SPELLINGS["nv.mbarrier_arrive_expect_tx"] = _call(MBARRIER_ARRIVE_EXPECT, "i64")


@spells("nv.mbarrier_wait")
def _mbarrier_wait(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """Spins until the try-wait reports the phase complete. Each try suspends the thread for a bounded time, and a try
    that finds the phase still open counts one toward `WAIT_TRIES`, past which the thread traps."""
    check = MBARRIER_TRY_WAIT if attrs["parity"] else MBARRIER_TRY_WAIT_STATE
    tries = function.generated("tries")
    function.local(tries, "i64")
    function.store(tries, "0")
    labels = ("wait.head", "wait.retry", "wait.expired", "wait.done")
    head, retry, expired, done = (function.label(prefix) for prefix in labels)
    function.emit(f"br label %{head}")
    function.open(head)
    ready = function.invoke(check, "i1", tuple((o.type, o.text) for o in operands))
    function.emit(f"br i1 {ready}, label %{done}, label %{retry}")
    function.open(retry)
    count = function.compute(f"add i64 {function.load(tries)}, 1")
    function.store(tries, count)
    exhausted = function.compute(f"icmp eq i64 {count}, {WAIT_TRIES}")
    function.emit(f"br i1 {exhausted}, label %{expired}, label %{head}")
    function.open(expired)
    function.invoke("llvm.trap", "void", ())
    function.emit("unreachable")
    function.open(done)
    return ""


@spells("nv.bulk_load")
def _bulk_load(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    destination, bar, source, nbytes = operands
    held = tuple((o.type, o.text) for o in (destination, bar, source, nbytes))
    return function.invoke(BULK_LOAD, "void", (*held, ("i64", "0"), ("i1", "false")))


def _shared_address(function: SsaFunction, pointer: Operand) -> str:
    """The 32-bit address of a block-shared pointer, which the tcgen05 instructions take."""
    return function.compute(f"ptrtoint {pointer.type} {pointer.text} to i32")


def _ptx(function: SsaFunction, text: str, constraints: str, *arguments: str) -> str:
    """The PTX `text` as one inline instruction that LLVM neither drops nor moves across memory, on `arguments` written
    `type value`. The result is the name of its one output when `constraints` starts with `=`, else empty."""
    held = ",".join(filter(None, (constraints, "~{memory}")))
    call = f'asm sideeffect "{text}", "{held}"({", ".join(arguments)})'
    if not constraints.startswith("="):
        function.emit(f"call void {call}")
        return ""
    return function.compute(f"call i32 {call}")


@spells("nv.tcgen05_alloc")
def _tmem_alloc(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    (slot,) = operands
    text = f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {attrs['columns']};"
    return _ptx(function, text, "r", f"i32 {_shared_address(function, slot)}")


@spells("nv.tcgen05_relinquish")
def _tmem_relinquish(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    return _ptx(function, "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "")


@spells("nv.tcgen05_dealloc")
def _tmem_dealloc(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    (taddr,) = operands
    text = f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {attrs['columns']};"
    return _ptx(function, text, "r", f"i32 {taddr.text}")


@spells("nv.tcgen05_descriptor")
def _tmem_descriptor(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """The descriptor of PTX ISA 9.5 (shared memory descriptor layout): start address and the two byte offsets, each
    `(x & 0x3FFFF) >> 4`, the fixed 0b001 at bit 46, and swizzling mode 0."""
    (tile,) = operands
    masked = function.compute(f"and i32 {_shared_address(function, tile)}, {0x3FFFF}")
    shifted = function.compute(f"lshr i32 {masked}, 4")
    start = function.compute(f"zext i32 {shifted} to i64")
    fixed = (int(attrs["leading"]) >> 4 << 16) | (int(attrs["stride"]) >> 4 << 32) | (1 << 46)
    return function.compute(f"or i64 {start}, {fixed}")


@spells("nv.tcgen05_mma")
def _tmem_mma(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """`kind::f16` takes f16 or bf16 operands by the instruction descriptor, into f32 or f16 accumulators; the
    accumulate flag is the predicate that keeps what the accumulator holds."""
    text = (
        "{ .reg .pred accumulate; setp.ne.b32 accumulate, $4, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, accumulate; }"
    )
    d, a, b, idesc, accumulate = operands
    arguments = (f"i32 {d.text}", f"i64 {a.text}", f"i64 {b.text}", f"i32 {idesc.text}", f"i32 {accumulate.text}")
    return _ptx(function, text, "r,l,l,r,r", *arguments)


@spells("nv.tcgen05_mma_scaled")
def _tmem_mma_scaled(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """`kind::mxf8f6f4` multiplies 8-bit floats, a scale of 1 byte for each 32 of k (`scale_vec::1X`) of each row of
    the two tiles, which sit in the tensor memory at the two scale addresses."""
    text = (
        "{ .reg .pred accumulate; setp.ne.b32 accumulate, $6, 0; "
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [$0], $1, $2, $3, [$4], [$5], accumulate; }"
    )
    d, a, b, idesc, scale_a, scale_b, accumulate = operands
    arguments = (
        f"i32 {d.text}",
        f"i64 {a.text}",
        f"i64 {b.text}",
        f"i32 {idesc.text}",
        f"i32 {scale_a.text}",
        f"i32 {scale_b.text}",
        f"i32 {accumulate.text}",
    )
    return _ptx(function, text, "r,l,l,r,r,r,r", *arguments)


@spells("nv.tcgen05_store")
def _tmem_store(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """One 32-bit column of the 32 lanes the warp may write (`.32x32b.x1`), and the wait for the write, which the
    multiply needs before it reads the column."""
    taddr, word = operands
    text = "{ tcgen05.st.sync.aligned.32x32b.x1.b32 [$0], {$1}; tcgen05.wait::st.sync.aligned; }"
    return _ptx(function, text, "r,r", f"i32 {taddr.text}", f"i32 {word.text}")


@spells("nv.tcgen05_commit")
def _tmem_commit(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    (bar,) = operands
    text = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];"
    return _ptx(function, text, "r", f"i32 {_shared_address(function, bar)}")


@spells("nv.tcgen05_load")
def _tmem_load(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """One 32-bit column of the 32 lanes the warp may read (`.32x32b.x1`), and the wait for it, which the word needs
    before any use."""
    (taddr,) = operands
    text = "{ tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1]; tcgen05.wait::ld.sync.aligned; }"
    return _ptx(function, text, "=r,r", f"i32 {taddr.text}")


@spells("nv.tcgen05_fence")
def _tmem_fence(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    return _ptx(function, f"tcgen05.fence::{'before' if attrs['before'] else 'after'}_thread_sync;", "")


@spells("nv.cluster_sync")
def _cluster_sync(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    function.call("llvm.nvvm.barrier.cluster.arrive", "void", ())
    function.call("llvm.nvvm.barrier.cluster.wait", "void", ())
    return ""


@spells("nv.cluster_rank")
def _cluster_rank(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    register = "nctarank" if attrs["count"] else "ctarank"
    return function.call(f"llvm.nvvm.read.ptx.sreg.cluster.{register}", "i32", ())


@spells("nv.dsmem_load")
def _dsmem_load(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """The element behind the cluster window that `mapa` gives the block-shared address in the block of that rank."""
    pointer, rank = operands
    window = function.invoke(MAPA, Pointer.of(CLUSTER_SPACE), ((pointer.type, pointer.text), (rank.type, rank.text)))
    dtype = pointer.dtype
    stored = ScalarType.of(dtype, None)
    return function.compute(f"load {stored}, {Pointer.of(CLUSTER_SPACE)} {window}, align {dtype.storage_bytes}")


@spells("nv.vote_sync")
def _vote(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    returns = "i32" if attrs["mode"] == "ballot" else "i1"
    return _call("llvm.nvvm.vote.{mode}.sync", returns)(function, attrs, operands)


@spells("nv.cp_async")
def _cp_async(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    nbytes = attrs["nbytes"]
    kind = "cg" if nbytes == 16 else "ca"
    return _call(f"llvm.nvvm.cp.async.{kind}.shared.global.{nbytes}.s", "void")(function, attrs, operands)


@spells("nv.ldmatrix")
def _ldmatrix(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """`ldmatrix` of `count` 8x8 b16 blocks into `count` words, as a vector of them."""
    count = int(attrs["count"])
    name = LDMATRIX.format(count=f"x{count}", transpose=".trans" if attrs["trans"] else "")
    (source,) = operands
    words = function.invoke(name, WORD_STRUCT[f"x{count}"], ((source.type, source.text),))
    return build(function, "i32", _fields(function, WORD_STRUCT[f"x{count}"], words, count))


@spells("nv.ldmatrix_bytes")
def _ldmatrix_bytes(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """`ldmatrix.m16n16.trans.b8`, which no LLVM intrinsic names, as PTX: the shared address is the 32 bits of the
    pointer, and each of the `2 * count` words is a register out."""
    count = int(attrs["count"])
    (source,) = operands
    address = function.compute(f"ptrtoint {source.type} {source.text} to i32")
    outputs = ", ".join(f"${i}" for i in range(2 * count))
    ptx = f"ldmatrix.sync.aligned.m16n16.x{count}.trans.shared.b8 {{{outputs}}}, [${2 * count}];"
    struct = "{" + ", ".join(["i32"] * (2 * count)) + "}"
    constraints = ",".join(["=r"] * (2 * count) + ["r"])
    words = function.compute(f'call {struct} asm "{ptx}", "{constraints}"(i32 {address})')
    return build(function, "i32", _fields(function, struct, words, 2 * count))


def _container(function: SsaFunction, word: str, shift: int) -> str:
    """The four bytes of `word` as `mma.sync` reads them from a register: an e2m1 code, held in the low 4 bits of its
    byte, sits in the central bits (`kind::f8f6f4`), so it moves up by `shift` and the spare bits are cleared."""
    if not shift:
        return word
    moved = function.compute(f"shl i32 {word}, {shift}")
    return function.compute(f"and i32 {moved}, {0x3C3C3C3C}")


def _mma_instruction(
    function: SsaFunction,
    instruction: str,
    operands: tuple[Operand, ...],
    scales: tuple[Operand, ...] = (),
    code_bits: int = 8,
) -> str:
    """The product of the PTX `instruction`: the A words, the B words and the f32 accumulators in, the four f32
    accumulators out. A block-scaled form takes the two scale registers of the lane after them, read from their first
    byte on (`{0, 0}`: one, two or four scales, as its `scale_vec` says, from the lower thread pair of each quad for A
    and its first thread for B); one given none (a product of unscaled codes, which the card multiplies at twice the
    rate in this form) takes the scale 1 for both. A code of `code_bits` under a byte fills its field, so only a code
    in a byte has a container to be placed in."""
    a, b, c = operands
    types = (part for part in instruction.split(".") if part in NARROW_TYPES)
    shifts = tuple(2 if code_bits == 8 and side == "e2m1" else 0 for side in types)
    words = tuple(
        _container(function, word, shift)
        for shift, side in zip(shifts, (a, b), strict=True)
        for word in lanes(function, side)
    )
    scaled = ".block_scale" in instruction
    tail = ", $14, {0, 0}, $15, {0, 0}" if scaled else ""
    ptx = f"{instruction} {{$0, $1, $2, $3}}, {{$4, $5, $6, $7}}, {{$8, $9}}, {{$10, $11, $12, $13}}{tail};"
    arguments = [*(f"i32 {word}" for word in words), *(f"float {lane}" for lane in lanes(function, c))]
    arguments += [f"i32 {register.text}" for register in scales] or [f"i32 {UNIT_SCALE}"] * 2 * scaled
    constraints = "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f" + ",r,r" * scaled
    result = function.compute(f'call {F32_STRUCT} asm "{ptx}", "{constraints}"({", ".join(arguments)})')
    return build(function, "float", _fields(function, F32_STRUCT, result, 4))


@spells("nv.mma_scaled")
def _mma_scaled(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """The block-scaled product `(a * sa) @ (b * sb) + c`, as the PTX its instruction names."""
    a, b, c, sa, sb = operands
    return _mma_instruction(function, str(attrs["instruction"]), (a, b, c), (sa, sb), int(attrs["code_bits"]))


@spells("nv.mma_sync")
def _mma(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """The m16n8k16 product of f16 or bf16 words into f32 accumulators: f16 words are bit-cast to pairs of halves, bf16
    words go to the intrinsic as they are. A form with an `instruction` is written as that PTX."""
    a, b, c = operands
    if attrs["instruction"]:
        return _mma_instruction(function, str(attrs["instruction"]), operands)
    if attrs["shape"] != "m16n8k16" or attrs["ab"] not in ("f16", "bf16"):
        raise refuse(function, f"nv.mma_sync {attrs['shape']} {attrs['ab']}")
    dtype = F16 if attrs["ab"] == "f16" else BF16
    words = (*lanes(function, a), *lanes(function, b))
    if dtype == F16:
        packed = tuple(("<2 x half>", function.compute(f"bitcast i32 {word} to <2 x half>")) for word in words)
    else:
        packed = tuple(("i32", word) for word in words)
    accumulators = tuple(("float", lane) for lane in lanes(function, c))
    result = function.invoke(MMA.format(suffix=MMA_SUFFIX[dtype]), F32_STRUCT, (*packed, *accumulators))
    return build(function, "float", _fields(function, F32_STRUCT, result, 4))


@spells("apple.simd_shuffle")
def _simd_shuffle(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    return function.invoke(SIMD_SHUFFLES[str(attrs["mode"])], "i32", tuple((o.type, o.text) for o in operands))


def _simd(name: str) -> Spell:
    """A simdgroup reduction or prefix of Metal's, by the operand's dtype: `air.<name>.<suffix>`."""

    def spell(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
        (value,) = operands
        return _call(f"air.{name}.{SIMD_SUFFIXES[str(value.dtype)]}", value.type)(function, attrs, operands)

    return spell


SPELLINGS["apple.simd_sum"] = _simd("simd_sum")
SPELLINGS["apple.simd_prefix_exclusive_sum"] = _simd("simd_prefix_exclusive_sum")


@spells("apple.simdgroup_barrier")
def _simdgroup_barrier(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    function.dialect.warp_sync(function, "-1")
    return ""


@spells("apple.simdgroup_load")
def _matrix_load(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    source, stride = operands
    element, vector, symbol, _ = BLOCKS[{"f16": F16, "bf16": BF16, "f32": F32}[str(attrs["elem"])]]
    return function.invoke(
        symbol.replace(".p3", f".p{source.space}"),
        vector,
        (_typed(function, source, element), *_layout(function, stride.text, transposed=bool(attrs["transposed"]))),
    )


@spells("apple.simdgroup_multiply_accumulate")
def _matrix_mul_acc(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    left, right, accumulator = operands
    suffix = next(block[3] for block in BLOCKS.values() if left.type == block[1])
    return function.invoke(
        f"air.simdgroup_matrix_8x8_multiply_accumulate.{suffix}",
        "<64 x float>",
        ((left.type, left.text), (right.type, right.text), ("<64 x float>", accumulator.text)),
    )


@spells("apple.simdgroup_store")
def _matrix_store(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    value, destination, stride = operands
    symbol = STORE if destination.space == 3 else DEVICE_STORE
    function.invoke(
        symbol,
        "void",
        (("<64 x float>", value.text), _typed(function, destination, "float"), *_layout(function, stride.text)),
    )
    return ""


def _typed(function: SsaFunction, pointer: Operand, element: str) -> tuple[str, str]:
    """The (type, value) operand of the pointer `pointer`, a bare pointer of its space, as a pointer to `element`s."""
    kind, _, value = function.dialect.typed_pointer(function, pointer.space or 0, element, pointer.text).rpartition(" ")
    return kind, value


def _layout(
    function: SsaFunction, stride: str, *, transposed: bool = False
) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
    """The three `<2 x i64>` operands after a block's pointer, as Apple's call sites pass them.

    They are the pair of element steps (the stride from row to row, and the block side), the pair of a unit column,
    and the zero origin. A `transposed` block exchanges the unit column's pair, so its columns are `stride` apart and
    its rows one."""
    unit, far = (1, 0) if transposed else (0, 1)
    if stride.lstrip("-").isdigit():
        steps = {unit: "1", far: stride}
        return (
            ("<2 x i64>", f"<i64 {stride}, i64 {BLOCK}>"),
            ("<2 x i64>", f"<i64 {steps[0]}, i64 {steps[1]}>"),
            ("<2 x i64>", ZERO),
        )
    rows = function.compute(f"insertelement <2 x i64> <i64 undef, i64 {BLOCK}>, i64 {stride}, i32 0")
    held = "<i64 undef, i64 1>" if transposed else "<i64 1, i64 undef>"
    columns = function.compute(f"insertelement <2 x i64> {held}, i64 {stride}, i32 {far}")
    return ("<2 x i64>", rows), ("<2 x i64>", columns), ("<2 x i64>", ZERO)


@spells("nv.fast", "apple.fast")
def _fast(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """A fast row of `krn.math` on f32: the dialect's own approximate form, or its libdevice call."""
    return MathFunctions(function).named(f"fast.{attrs['function']}", F32, tuple(o.text for o in operands), None)


@spells("nv.libdevice", "apple.math", "host.libm")
def _libm(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """A libm function of a float, as the dialect names it: libdevice, Metal's precise form, or the C library's."""
    dtype = operands[0].dtype
    return MathFunctions(function).libm(str(attrs["function"]), dtype, tuple(o.text for o in operands), None)


@spells("nv.rounded")
def _rounded(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    return _call("llvm.nvvm.{op}.{mode}.f", "float")(function, attrs, operands)
