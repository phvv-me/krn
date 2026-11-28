"""The spelling of each vendor node of the legal IL: a node is one call (legal-nodes.txt), so a spelling reads the
node's attributes and operands and emits the instructions that call it, and the printer only spells. Each spelling
returns the text of the node's result, empty for a node with none. A node a spelling table lacks is refused by name,
with the target and the way out, so a row that legalizes into a node no printer spells never reaches a vendor compiler.

Where today's printer already spells the same operation for a dialect (the shuffle's clamp, the libm names, the fast
rows), the spelling calls it, so the text of the legal path and of the old one cannot drift."""

from collections.abc import Callable, Mapping

from ....compiler.dtypes import BF16, F16, F32
from ....errors import TargetError
from ...nvvm.math_functions import MathFunctions
from ...nvvm.mma import F32_STRUCT, LDMATRIX, MMA, MMA_SUFFIX, WORD_STRUCT
from ...nvvm.simdgroup import BLOCK, BLOCKS, DEVICE_STORE, STORE, ZERO
from .function import SsaFunction
from .operand import Operand, build, lanes

type Attr = str | int | bool
type Spell = Callable[[SsaFunction, Mapping[str, Attr], tuple[Operand, ...]], str]

SPELLINGS: dict[str, Spell] = {}
SIMD_SHUFFLES = {
    "idx": "air.simd_shuffle.i32",
    "up": "air.simd_shuffle_up.i32",
    "down": "air.simd_shuffle_down.i32",
    "xor": "air.simd_shuffle_xor.i32",
}
SIMD_SUFFIXES = {  # the type of an `air.simd_sum` and `air.simd_prefix_*` operand, by the dtype's name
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


@spells("nv.mma_sync")
def _mma(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    """The m16n8k16 product of f16 or bf16 words into f32 accumulators: f16 words are bit-cast to pairs of halves, bf16
    words go to the intrinsic as they are."""
    a, b, c = operands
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
    element, vector, symbol, _ = BLOCKS[F16 if attrs["elem"] == "f16" else F32]
    return function.invoke(
        symbol.replace(".p3", f".p{source.space}"),
        vector,
        (_typed(function, source, element), *_layout(function, stride.text)),
    )


@spells("apple.simdgroup_multiply_accumulate")
def _matrix_mul_acc(function: SsaFunction, attrs: Mapping[str, Attr], operands: tuple[Operand, ...]) -> str:
    left, right, accumulator = operands
    suffix = BLOCKS[F16 if left.type == BLOCKS[F16][1] else F32][3]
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


def _layout(function: SsaFunction, stride: str) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
    """The three `<2 x i64>` operands after a block's pointer, as Apple's call sites pass them: the pair of element
    steps (the stride from row to row, and the block side), the pair of a unit column, and the zero origin. A stride
    that is a value, not a literal, joins the constant halves by `insertelement`."""
    if stride.lstrip("-").isdigit():
        return (
            ("<2 x i64>", f"<i64 {stride}, i64 {BLOCK}>"),
            ("<2 x i64>", f"<i64 1, i64 {stride}>"),
            ("<2 x i64>", ZERO),
        )
    rows = function.compute(f"insertelement <2 x i64> <i64 undef, i64 {BLOCK}>, i64 {stride}, i32 0")
    columns = function.compute(f"insertelement <2 x i64> <i64 1, i64 undef>, i64 {stride}, i32 1")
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
