from collections.abc import Callable, Mapping
from functools import partial

from ....compiler.dtypes import BF16, F16, F32, I32, I64, U1, U32
from ....errors import TargetError
from ....facts.catalog import TMEM_WIDTHS
from ....facts.targets import AMD, NV, Apple, Feature, Target
from ....facts.targets import Dtype as Token
from ....quantization import E4M3FN, E8M0, FloatFormat
from ...dataclass import value
from .. import ops
from ..builder import Builder
from ..context import Refusal
from ..llvm.amdgpu import AMDGPU
from ..llvm.dialect import AIR, NVVM, Dialect
from ..types import Type, element, is_shared
from ..values import Value
from .matrix import ANY_COLUMNS, tile_places, tile_product, tile_type
from .shared import convert, emit
from .table import Site, row

type Build = Callable[[Builder, ops.Intrinsic, Site], tuple[Value, ...]]

TMEM_COLUMNS = (32, 64, 128, 256, 512)
APPLE_ROWS = 16
VENDORS = {"apple": "an Apple GPU", "nv": "an NVIDIA GPU"}


@value
class Need:
    """What a target must have for an instruction, and what a call on one without it is told."""

    has: Callable[[Target], bool]
    reason: str
    instead: str


def _feature(feature: Feature, reason: str, instead: str) -> Need:
    return Need(has=lambda target: feature in target.features, reason=reason, instead=instead)


ASYNC_COPY = _feature(Feature.ASYNC_COPY, "it has no asynchronous copy", "copy with a load and a store")
MMA = Need(has=NV[80].matches, reason="mma.sync.m16n8k16 is an sm_80 instruction", instead="multiply with `@`")
MOVMATRIX = Need(has=NV[75].matches, reason="movmatrix needs sm_75 or later", instead="transpose by lane shuffles")
LDMATRIX = Need(has=NV[80].matches, reason="ldmatrix is an sm_80 instruction here", instead="load the tile by lanes")
REDUX = Need(has=NV[80].matches, reason="redux.sync is an sm_80 instruction", instead="use the shuffle butterfly")
TENSOR_MEMORY = _feature(
    Feature.TENSOR_MEMORY,
    "it has no tensor memory or tcgen05 matrix instructions, which sm_100a and sm_110a have",
    "multiply with mma.sync or `@`, or run on a target with TENSOR_MEMORY",
)
MEMORY_REDUCTION = _feature(
    Feature.TENSOR_MEMORY_REDUCTION,
    "it lacks TENSOR_MEMORY_REDUCTION for tcgen05.ld.red",
    "reduce register values or use sm_103a or sm_110a",
)


def _function(op: ops.Intrinsic) -> str:
    return op.name.partition(".")[2]


def _refused(op: ops.Intrinsic, site: Site, reason: str, instead: str) -> TargetError:
    return TargetError(f"krn.lang.nv.{_function(op)}", site.target.arch, reason, instead, span=op.span)


def _constant(op: ops.Intrinsic, site: Site, argument: Value, what: str) -> int:
    """The number of an argument that the instruction holds in its opcode, which a call must pass as a constant."""
    if argument not in site.consts:
        raise Refusal(op.name, f"its {what} must be a constant, since the instruction holds it in its opcode", op.span)
    return int(site.consts[argument])


def _one(
    name: str,
    *order: int,
    need: Need | None = None,
    opcode: Mapping[str, int] | None = None,
    allowed: Callable[[int], bool] = lambda number: True,
    returns: Type | None = None,
    **fields: int | str,
) -> Build:
    """A call that is the one instruction `name`, whose integers and flags are words of 32 bits.

    order: the places of the arguments that are its operands, all of them where none is given.
    opcode: the name and the place of each argument that the instruction holds in its opcode, a number `allowed`.
    returns: the type it returns, where that of the call is read out of it."""
    held = opcode or {}

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        if need is not None and not need.has(site.target):
            raise _refused(op, site, need.reason, need.instead)
        numbers = {what: _constant(op, site, op.args[place], what) for what, place in held.items()}
        if wrong := {what: number for what, number in numbers.items() if not allowed(number)}:
            told = ", ".join(f"{what}={number}" for what, number in wrong.items())
            raise _refused(op, site, f"the instruction does not take {told}", "pass a number that its docstring names")
        places = order or [place for place in range(len(op.args)) if place not in held.values()]
        arguments = tuple(_word(b, op.args[place]) for place in places)
        results = tuple(b.value(returns or each.type) for each in op.results)
        b.emit(ops.VendorOp(name, arguments, (*numbers.items(), *fields.items()), results=results))
        return tuple(convert(b, made, each.type) for made, each in zip(results, op.results, strict=True))

    return build


def _word(b: Builder, argument: Value) -> Value:
    """An index or a flag as a word of 32 bits, and any other argument as it is."""
    return convert(b, argument, I32) if argument.type in (I64, U1) else argument


def _approximate(vendor: str, dialect: type[Dialect]) -> dict[str, Build]:
    """The approximate functions of a vendor on f32, one for each form its dialect spells."""
    return {f"{vendor}.fast_{function}": _one("vendor.fast", function=function) for function in dialect.fast_forms}


def _sizes(op: ops.Intrinsic, site: Site) -> tuple[int, int, int]:
    """The rows, the columns and the depth of a call of `matmul2d`, which ends in the constants `n` and `k`."""
    columns, depth = (_constant(op, site, given, name) for given, name in zip(op.args[-2:], "nk", strict=True))
    return APPLE_ROWS, columns, depth


def _tile(b: Builder, op: ops.Intrinsic, first: Value, sizes: tuple[Value, ...], columns: int) -> Value:
    """The tile whose first element `first` points at, where it lies: `sizes` are its stride, rows and columns, and
    `columns` the ones every such tile has."""
    dtype = element(first.type)
    if dtype not in (F16, BF16, F32):
        raise Refusal(op.name, f"it multiplies tiles of f16, bf16 or f32, not of {dtype}", op.span)
    extents = (convert(b, each, I32) for each in sizes)
    return emit(b, "apple.tile", tile_type(dtype, columns), first, *extents, elem=str(dtype))


def _matmul(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    first, second, across, down, high, wide, _, _ = op.args
    shape = _sizes(op, site)
    depth = shape[-1]
    tiles = (
        _tile(b, op, first, (across, high, b.const(depth, I32)), depth),
        _tile(b, op, second, (down, wide, b.const(depth, I32)), depth),
    )
    kinds, shared = (element(first.type), element(second.type)), (is_shared(first.type), is_shared(second.type))
    return (tile_product(b, op.results[0].type, tiles, kinds, shape, (False, True), shared),)


def _matmul_add(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    *registers, first, stride, high, wide, _, _ = op.args
    shape = _, columns, depth = _sizes(op, site)
    held, factor = registers[: columns // 2], registers[columns // 2 :]
    dtype = element(first.type)
    if len(factor) != depth // 2 or {element(each.type) for each in factor} != {dtype}:
        need = f"`a` is the {depth // 2} registers a lane holds of 16 rows of {depth} elements of b's type"
        raise Refusal(op.name, f"{need}, and `c` the {columns // 2} it holds of 16 rows of {columns}", op.span)
    right = _tile(b, op, first, (stride, high, wide), int(site.consts.get(wide, ANY_COLUMNS)))
    operands, shared = (b.pack(factor), right, b.pack(held)), (False, is_shared(first.type))
    return (tile_product(b, op.results[0].type, operands, (dtype, dtype), shape, (False, False), shared),)


def _matmul_place(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    shape = _sizes(op, site)
    like, given, _, _ = op.args
    slot = _constant(op, site, given, "slot")
    places = tile_places(b, shape[1], str(element(like.type)), *shape)
    return (b.pack([convert(b, b.extract(places, 2 * slot + axis), U32) for axis in (1, 0)]),)


def _matmul_rows(reduction: str) -> Build:
    """The largest element or the sum of each row that the calling lane holds a part of, over the lanes that do."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        *held, like, _, _ = op.args
        rows, columns, depth = _sizes(op, site)
        shape = {"elem": str(element(like.type)), "rows": rows, "columns": columns, "depth": depth}
        return (emit(b, "apple.tile_rows", op.results[0].type, b.pack(held), op=reduction, **shape),)

    return build


def _mma(name: str, **fields: str) -> Build:
    """The `mma.sync` of 16 of k over half words, whose A, B and C vectors are packed from a lane's registers."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        if not MMA.has(site.target):
            raise _refused(op, site, MMA.reason, MMA.instead)
        words = (b.pack(registers) for registers in (op.args[:4], op.args[4:6], op.args[6:]))
        return (emit(b, name, op.results[0].type, *words, **fields),)

    return build


def _mma_block_scaled(code: Token, depth: int, scale: FloatFormat, run: int) -> Build:
    """The block-scaled `mma.sync` of `depth` of k, where the target takes the layout of the packed registers."""

    def build(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
        form = site.target.matrix_scaled(code, code, scale, run)
        if form is None or form.depth != depth or form.tensor_memory:
            why = f"no packed {depth}-wide {code.name} warp product with one scale per {run} codes"
            raise _refused(op, site, why, "run on sm_120a or use a.scaled(sa) @ w.scaled(sw).transpose()")
        a, w, c, scales = op.args[:4], op.args[4:6], op.args[6:10], op.args[10:]
        operands = (*(b.pack(registers) for registers in (a, w, c)), *scales)
        held = {"instruction": form.text, "code_bits": form.code_bits}
        return (emit(b, "nv.mma_text", op.results[0].type, *operands, **held),)

    return build


def _descriptor_offset(offset: int) -> bool:
    return offset % 16 == 0 and 0 < offset < 1 << 18


_tensor = partial(_one, need=TENSOR_MEMORY)
BUILDS: Mapping[str, Build] = {
    "apple.matmul2d_m16": _matmul,
    "apple.matmul2d_m16_add": _matmul_add,
    "apple.matmul2d_m16_max_rows": _matmul_rows("max"),
    "apple.matmul2d_m16_place": _matmul_place,
    "apple.matmul2d_m16_sum_rows": _matmul_rows("add"),
    "nv.redux_sync_or": _one("nv.redux_sync", need=REDUX, op="or"),
    "nv.movmatrix": _one("nv.movmatrix", need=MOVMATRIX),
    "nv.ldmatrix_x4": _one("nv.ldmatrix", need=LDMATRIX, opcode={"trans": 1}, count=4),
    "nv.mma_sync_m16n8k16_f16": _mma("nv.mma_sync", operand="f16"),
    "nv.mma_sync_m16n8k16_bf16": _mma("nv.mma_sync", operand="bf16"),
    "nv.mma_sync_m16n8k16_f16_f16": _mma("nv.mma_half"),
    "nv.mma_sync_m16n8k32_mxf8": _mma_block_scaled(Token.F8E4M3FN, 32, E8M0, 32),
    "nv.mma_sync_m16n8k64_mxf4": _mma_block_scaled(Token.F4E2M1, 64, E8M0, 32),
    "nv.mma_sync_m16n8k64_mxf4nvf4": _mma_block_scaled(Token.F4E2M1, 64, E4M3FN, 16),
    "nv.cp_async": _one("nv.cp_async", need=ASYNC_COPY, opcode={"nbytes": 2}),
    "nv.cp_async_commit_group": _one("nv.cp_async_commit"),
    "nv.cp_async_wait_group": _one("nv.cp_async_wait", opcode={"pending": 0}),
    "nv.cp_async_wait_all": _one("nv.cp_async_wait_all"),
    "nv.mbarrier_init": _one("nv.mbarrier_init"),
    "nv.mbarrier_arrive": _one("nv.mbarrier_arrive"),
    "nv.mbarrier_arrive_expect_tx": _one("nv.mbarrier_arrive_expect_tx"),
    "nv.mbarrier_wait": _one("nv.mbarrier_wait", parity=False),
    "nv.mbarrier_wait_parity": _one("nv.mbarrier_wait", parity=True),
    "nv.bulk_copy": _one("nv.bulk_load", 0, 3, 1, 2),
    "nv.tcgen05_alloc": _tensor("nv.tcgen05_alloc", opcode={"columns": 1}, allowed=TMEM_COLUMNS.__contains__),
    "nv.tcgen05_relinquish": _tensor("nv.tcgen05_relinquish"),
    "nv.tcgen05_dealloc": _tensor("nv.tcgen05_dealloc", opcode={"columns": 1}, allowed=TMEM_COLUMNS.__contains__),
    "nv.tcgen05_descriptor": _tensor(
        "nv.tcgen05_descriptor", opcode={"leading": 1, "stride": 2}, allowed=_descriptor_offset
    ),
    "nv.tcgen05_mma": _tensor("nv.tcgen05_mma"),
    "nv.tcgen05_mma_scaled": _tensor("nv.tcgen05_mma_scaled", opcode={"scales": 7}, allowed=(1, 2, 4).__contains__),
    "nv.tcgen05_store": _tensor("nv.tcgen05_store"),
    "nv.tcgen05_commit": _tensor("nv.tcgen05_commit"),
    "nv.tcgen05_load": _tensor("nv.tcgen05_load", columns=1, returns=U32),
    "nv.tcgen05_load_columns": _tensor("nv.tcgen05_load", opcode={"columns": 1}, allowed=TMEM_WIDTHS.__contains__),
    "nv.tcgen05_load_max": _one(
        "nv.tcgen05_load_max", need=MEMORY_REDUCTION, opcode={"columns": 1}, allowed=TMEM_WIDTHS.__contains__
    ),
    "nv.tcgen05_fence_before": _tensor("nv.tcgen05_fence", before=True),
    "nv.tcgen05_fence_after": _tensor("nv.tcgen05_fence", before=False),
    **_approximate("nv", NVVM),
    **_approximate("apple", AIR),
    **_approximate("amd", AMDGPU),
}


@row(ops.Intrinsic, "pinned.amd", AMD, variants={"amd"}, note="an approximate function of krn.math")
@row(ops.Intrinsic, "pinned.apple", Apple, variants={"apple"}, note="a call of krn.lang.apple")
@row(ops.Intrinsic, "pinned.nv", NV, variants={"nv"}, note="a call of krn.lang.nv")
def _pinned(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    if (build := BUILDS.get(op.name)) is None:
        raise Refusal(op.name, f"krn.lang.{op.name.partition('.')[0]} has no function {_function(op)}", op.span)
    return build(b, op, site)


@row(ops.Intrinsic, "pinned.elsewhere.apple", Target, variants={"apple"})
@row(ops.Intrinsic, "pinned.elsewhere.nv", Target, variants={"nv"})
def _elsewhere(b: Builder, op: ops.Intrinsic, site: Site) -> tuple[Value, ...]:
    """A vendor's instruction on a target of another vendor: refused by name, with the vendor that runs it."""
    vendor = op.name.partition(".")[0]
    raise TargetError(
        f"krn.lang.{vendor}.{_function(op)}",
        site.target.arch,
        f"it is an instruction of {VENDORS[vendor]}, and this target has no form of it",
        f"run on {VENDORS[vendor]}, or call the portable function that the compiler maps to the same instruction there",
        span=op.span,
    )
