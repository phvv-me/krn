from collections.abc import Mapping
from dataclasses import field

from .._internals.dataclass import node
from ..frontend.atomic import OPERANDS, AtomicOp
from .targets import Feature, Target, all_targets


@node
class Param:
    name: str
    kind: str


@node
class Signature:
    params: tuple[Param, ...]
    result: str
    types: tuple[str, ...]


def sig(text: str, *, T: str = "") -> Signature:
    """Parse scalar, constant, and ref/out element contracts with optional global/shared space."""
    parameters, result = text.split("->")
    return Signature(
        tuple(
            Param(name.strip(), " ".join(kind.split()))
            for item in parameters.split(",")
            if item.strip()
            for name, kind in (item.split(":", 1),)
        ),
        result.strip(),
        tuple(T.split()),
    )


@node
class Entry:
    name: str
    summary: str
    lowered: frozenset[str]
    feature: Feature | None = None
    note: str = ""
    numba: tuple[str, ...] = field(default=())
    composed: frozenset[str] = frozenset()
    signature: Signature | None = None
    sm: int = 0
    parts: tuple[str, ...] = ()
    atomic: tuple[AtomicOp, str] | None = None
    collective: bool = False
    impure: bool = False
    register_counts: tuple[tuple[int, int], ...] = ()

    def lowers(self, target: Target) -> bool:
        """The target's printer spells the row, and the target's level meets the minimum the row names (no minimum on
        a target without a level)."""
        return target.dialect in {_PRINTERS[vendor] for vendor in self.lowered} and (
            target.level is None or target.level >= self.sm
        )

    def available_on(self, target: Target) -> bool:
        """The feature this entry needs is present and the target lowers the row, the test capture and admission
        share."""
        return (self.feature is None or target.has(self.feature)) and self.lowers(target)


_ALL_VENDORS = frozenset({"nv", "amd", "apple", "cpu", "intel"})
_PRINTERS = {target.vendor: target.dialect for target in all_targets()}
_NV_ONLY = frozenset({"nv"})
TMEM_WIDTHS = (2, 4, 8, 16, 32, 64, 128)


def _axes(name: str, summary: str, lowered: frozenset[str], numba: str) -> list[Entry]:
    return [Entry(f"{name}.{a}", summary, lowered, numba=(f"{numba}.{a}",)) for a in "xyz"]


_LOCKSTEP = "a backend that runs the threads of a block one after the other cannot exchange values"
_CLUSTER_NOTE = "clusters need NVIDIA cluster instructions and a cluster launch"


_SIMD_NAMES = (
    "vadd",
    "vsub",
    "vaddss",
    "vaddus",
    "vsubss",
    "vsubus",
    "vabsdiffs",
    "vabsdiffu",
    "vmaxs",
    "vmaxu",
    "vmins",
    "vminu",
    "vavgs",
    "vavgu",
    "vhaddu",
    "vneg",
    "vnegss",
    "vabs",
    "vabsss",
    *(
        prefix + name
        for prefix in ("vcmp", "vset")
        for name in ("eq", "ne", "ges", "geu", "gts", "gtu", "les", "leu", "lts", "ltu")
    ),
)
SIMD_UNARY = ("vneg", "vnegss", "vabs", "vabsss")


METAL_LIBM: Mapping[str, str] = {
    "exp": "air.exp",
    "exp2": "air.exp2",
    "exp10": "air.exp10",
    "log": "air.log",
    "log2": "air.log2",
    "log10": "air.log10",
    "sin": "air.sin",
    "cos": "air.cos",
    "tan": "air.tan",
    "asin": "air.asin",
    "acos": "air.acos",
    "atan": "air.atan",
    "atan2": "air.atan2",
    "tanh": "air.tanh",
    "pow": "air.pow",
    "rsqrt": "air.rsqrt",
    "fmod": "air.fmod",
    "nextafter": "air.nextafter",
    "ldexp": "air.ldexp",
    "copysign": "llvm.copysign",
    "round": "air.round",
    "sinh": "air.sinh",
    "cosh": "air.cosh",
    "asinh": "air.asinh",
    "acosh": "air.acosh",
    "atanh": "air.atanh",
    "sinpi": "air.sinpi",
    "cospi": "air.cospi",
    "tanpi": "air.tanpi",
    "sqrt": "llvm.sqrt",
    "ceil": "llvm.ceil",
    "trunc": "llvm.trunc",
    "rint": "llvm.rint",
    "abs": "llvm.fabs",
    "floor": "llvm.floor",
}

HOST_LIBM: frozenset[str] = frozenset(
    {
        "exp",
        "exp2",
        "exp10",
        "log",
        "log2",
        "log10",
        "pow",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "floor",
        "ceil",
        "trunc",
        "round",
        "fabs",
        "fmod",
        "sqrt",
        "cbrt",
        "hypot",
        "erf",
        "erfc",
        "log1p",
        "expm1",
        "copysign",
        "nextafter",
    }
)

OPENCL_LIBM: frozenset[str] = frozenset(
    {
        "exp",
        "exp2",
        "exp10",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "pow",
        "sqrt",
        "rsqrt",
        "cbrt",
        "hypot",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "sinpi",
        "cospi",
        "tanpi",
        "erf",
        "erfc",
        "floor",
        "ceil",
        "trunc",
        "round",
        "rint",
        "fabs",
        "fmod",
        "copysign",
        "nextafter",
        "ldexp",
    }
)

METAL_HALF: frozenset[str] = frozenset(
    {"acos", "asin", "cos", "cosh", "exp", "exp10", "exp2", "log", "log10", "log2", "sin", "sinh", "tanh"}
)
NV_HALF: frozenset[str] = frozenset({"exp", "log", "sin", "tanh"})
NV_QUAD: frozenset[str] = frozenset({"exp", "log", "sin", "tanh"})

LIBDEVICE_LACKS: frozenset[str] = frozenset({"tanpi"})


def _metal_lowers(name: str) -> frozenset[str]:
    """The vendor that lowers a libm name on Metal: Apple, when `METAL_LIBM` names its precise function."""
    return frozenset({"apple"}) if name in METAL_LIBM else frozenset()


ENTRIES: tuple[Entry, ...] = (
    *_axes("thread.index", "thread inside its block", _ALL_VENDORS, "threadIdx"),
    *_axes("block.index", "block inside the grid", _ALL_VENDORS, "blockIdx"),
    *_axes("block.dim", "threads per block", _ALL_VENDORS, "blockDim"),
    *_axes("grid.dim", "blocks per axis", _ALL_VENDORS, "gridDim"),
    Entry(
        "block.thread_rank", "linear thread rank inside the block", frozenset({"nv", "amd", "apple", "cpu", "intel"})
    ),
    Entry("block.num_threads", "threads in the block", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("grid.block_rank", "linear block rank inside the grid", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry("grid.num_blocks", "blocks in the grid", frozenset({"nv", "amd", "apple", "cpu", "intel"})),
    Entry(
        "grid.thread_rank",
        "global linear thread rank",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("grid",),
    ),
    Entry(
        "grid.num_threads",
        "threads in the grid",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("gridsize",),
    ),
    Entry("warp.size", "lanes per warp", _ALL_VENDORS, numba=("warpsize",)),
    Entry("warp.lane", "lane inside the warp", _ALL_VENDORS, numba=("laneid",)),
    Entry("warp.index", "warp inside the block", _ALL_VENDORS),
    Entry(
        "block.sync",
        "barrier for the block",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("syncthreads",),
        collective=True,
        impure=True,
    ),
    Entry(
        "block.count",
        "barrier that counts the threads with a true predicate",
        _ALL_VENDORS,
        note=(
            "Apple and Intel have no counting barrier: each warp's ballot is counted, and the warps' counts are summed "
            "through shared memory; the CPU backend does the same with one lane per warp, through the same slots"
        ),
        numba=("syncthreads_count",),
        collective=True,
        impure=True,
    ),
    Entry(
        "block.all",
        "barrier that ands a predicate over the block",
        _ALL_VENDORS,
        note="Apple, Intel and the CPU backend take it from the warps' counts, as block.count does",
        numba=("syncthreads_and",),
        collective=True,
        impure=True,
    ),
    Entry(
        "block.any",
        "barrier that ors a predicate over the block",
        _ALL_VENDORS,
        note="Apple, Intel and the CPU backend take it from the warps' counts, as block.count does",
        numba=("syncthreads_or",),
        collective=True,
        impure=True,
    ),
    Entry(
        "grid.sync",
        "barrier for the whole grid",
        frozenset({"nv", "amd"}),
        note="needs a cooperative launch with every block resident; Metal and the CPU have no grid barrier",
        numba=("cg.this_grid", "cg.GridGroup.sync"),
        collective=True,
        impure=True,
        composed=frozenset({"nv", "amd"}),
    ),
    *(
        Entry(
            f"cluster.{field}.{axis}",
            f"cluster {field} along {axis}",
            frozenset({"nv"}),
            Feature.CLUSTERS,
            _CLUSTER_NOTE,
            sm=90,
            composed=frozenset({"nv"}),
        )
        for field in ("dim_blocks", "block_index")
        for axis in "xyz"
    ),
    *(
        Entry(
            f"cluster.{name}",
            f"{name} at the cluster barrier",
            frozenset({"nv"}),
            Feature.CLUSTERS,
            _CLUSTER_NOTE,
            sm=90,
            collective=True,
            impure=True,
            composed=frozenset({"nv"}),
        )
        for name in ("arrive", "wait")
    ),
    Entry(
        "cluster.block_rank",
        "block rank inside the cluster",
        frozenset({"nv"}),
        Feature.CLUSTERS,
        note=_CLUSTER_NOTE,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "cluster.num_blocks",
        "blocks inside the cluster",
        frozenset({"nv"}),
        Feature.CLUSTERS,
        note=_CLUSTER_NOTE,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "cluster.sync",
        "barrier for the cluster",
        frozenset({"nv"}),
        Feature.CLUSTERS,
        note=_CLUSTER_NOTE,
        collective=True,
        impure=True,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "thread.fence_block",
        "order memory for the block",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("threadfence_block",),
        impure=True,
    ),
    Entry(
        "thread.fence_device",
        "order memory for the device",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("threadfence",),
        impure=True,
    ),
    Entry(
        "thread.fence_system",
        "order memory across devices and the host",
        frozenset({"nv", "amd", "apple", "cpu"}),
        note="Metal has no system scope; the device fence is the strongest",
        numba=("threadfence_system",),
        impure=True,
    ),
    *(
        Entry(
            f"thread.{name}",
            summary,
            frozenset({"nv", "amd"}),
            note="Metal exposes no cycle counter; the host reads time with its own clock",
            composed=frozenset({"nv"}) if name == "globaltimer" else frozenset(),
        )
        for name, summary in (
            ("clock", "low 32 bits of the cycle counter"),
            ("clock64", "cycle counter"),
            ("globaltimer", "device timer in nanoseconds"),
        )
    ),
    *(
        Entry(
            f"thread.fence_acq_rel_{scope}",
            f"acquire-release memory fence for {scope}",
            _ALL_VENDORS - ({"intel"} if scope == "system" else set()),
            note=(
                "Apple passes the order to air.atomic.fence, and no difference between the orders was observed on "
                "the M4; system uses the device fence"
            ),
            impure=True,
        )
        for scope in ("block", "device", "system")
    ),
    Entry(
        "thread.fence_proxy_async",
        "order generic and async proxy memory accesses",
        frozenset({"nv"}),
        sm=90,
        note="the async proxy fence is an NVIDIA instruction",
        impure=True,
    ),
    *(
        Entry(
            f"warp.reduce_{op}",
            f"{op} reduction over the member lanes of a mask",
            frozenset({"nv", "amd", "apple", "cpu"}),
            Feature.WARP_VOTE,
            _LOCKSTEP,
            collective=True,
            impure=True,
            sm=80,
            composed=frozenset({"amd"}),
        )
        for op in ("add", "min", "max", "and", "or", "xor")
    ),
    Entry(
        "warp.sync",
        "barrier for the lanes of a mask",
        frozenset({"nv", "amd", "apple", "intel"}),
        Feature.WARP_VOTE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("syncwarp",),
    ),
    Entry(
        "warp.active_mask",
        "lanes executing now",
        frozenset({"nv", "amd"}),
        Feature.WARP_VOTE,
        f"{_LOCKSTEP}; Metal has no spelling for the NVIDIA lane mask, so pass mask= from warp.ballot(predicate) "
        "computed before the branch",
        collective=True,
        impure=True,
        numba=("activemask",),
    ),
    Entry(
        "warp.ballot",
        "mask of lanes with a true predicate",
        _ALL_VENDORS,
        Feature.WARP_VOTE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("ballot_sync",),
    ),
    Entry(
        "warp.all",
        "predicate true in every lane",
        _ALL_VENDORS,
        Feature.WARP_VOTE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("all_sync",),
    ),
    Entry(
        "warp.any",
        "predicate true in some lane",
        _ALL_VENDORS,
        Feature.WARP_VOTE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("any_sync",),
    ),
    Entry(
        "warp.eq",
        "predicate equal in every lane",
        frozenset({"nv", "amd", "apple"}),
        Feature.WARP_VOTE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("eq_sync",),
    ),
    Entry(
        "warp.shfl",
        "value of another lane",
        _ALL_VENDORS,
        Feature.WARP_SHUFFLE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("shfl_sync",),
    ),
    Entry(
        "warp.shfl_up",
        "value of lane - delta",
        _ALL_VENDORS,
        Feature.WARP_SHUFFLE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("shfl_up_sync",),
    ),
    Entry(
        "warp.shfl_down",
        "value of lane + delta",
        _ALL_VENDORS,
        Feature.WARP_SHUFFLE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("shfl_down_sync",),
    ),
    Entry(
        "warp.shfl_xor",
        "value of lane ^ mask",
        _ALL_VENDORS,
        Feature.WARP_SHUFFLE,
        _LOCKSTEP,
        collective=True,
        impure=True,
        numba=("shfl_xor_sync",),
    ),
    Entry(
        "warp.match_any",
        "lanes holding the same bit pattern",
        frozenset({"nv", "amd"}),
        Feature.WARP_VOTE,
        "Apple has no lane-match instruction: match the lanes with a loop of warp shuffles, which is portable",
        numba=("match_any_sync",),
        collective=True,
        impure=True,
    ),
    Entry(
        "warp.match_all",
        "mask when all lanes hold the same bit pattern",
        frozenset({"nv", "amd"}),
        Feature.WARP_VOTE,
        "HIP text comes from the HIP reference and is not compiled; the predicate comes back through a local",
        numba=("match_all_sync",),
        collective=True,
        impure=True,
    ),
    *(
        Entry(
            f"warp.lanemask_{suffix}",
            f"lanes {summary} this one",
            frozenset({"nv", "amd", "apple", "cpu"}),
            numba=("lanemask_lt",) if suffix == "lt" else (),
        )
        for suffix, summary in (
            ("lt", "below"),
            ("le", "at or below"),
            ("eq", "equal to"),
            ("ge", "at or above"),
            ("gt", "above"),
        )
    ),
    Entry("popcount", "bits set", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("popc",)),
    Entry(
        "reverse_bits",
        "bit pattern reversed",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("brev",),
        composed=frozenset({"intel"}),
    ),
    Entry(
        "leading_zeros",
        "zero bits above the top set bit",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        numba=("clz",),
    ),
    Entry(
        "first_set", "lowest set bit counting from 1", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("ffs",)
    ),
    Entry("fma", "fused multiply add", _ALL_VENDORS, numba=("fma", "fp16.hfma")),
    Entry(
        "cbrt",
        "cube root",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
        composed=frozenset({"apple"}),
        numba=("cbrt",),
    ),
    Entry("log10", "base 10 logarithm", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("fp16.hlog10",)),
    Entry("exp10", "10 to the power x", frozenset({"nv", "amd", "apple", "cpu", "intel"}), numba=("fp16.hexp10",)),
    Entry(
        "sleep",
        "suspend the thread",
        frozenset({"nv", "amd", "cpu"}),
        sm=70,
        note=(
            "AMD sleeps in units of 64 clocks; the CPU returns at once; Metal and SPIR-V have no thread sleep and "
            "refuse the call by name"
        ),
        numba=("nanosleep",),
        impure=True,
    ),
    Entry(
        "breakpoint",
        "stop in the debugger",
        frozenset({"nv", "amd", "cpu"}),
        note="Metal has no breakpoint instruction; use the Xcode shader debugger",
        impure=True,
    ),
    Entry(
        "trap",
        "abort the kernel",
        frozenset({"nv", "amd", "cpu"}),
        note="Metal has no trap; a failed assert raises AssertionError through the failure record instead",
        impure=True,
    ),
    Entry(
        "ldexp",
        "x times 2 to the power n",
        frozenset({"nv", "amd", "apple", "cpu", "intel"}),
    ),
)

_LIBM_ROWS = (
    ("erf", "x: T", "error function"),
    ("erfc", "x: T", "complementary error function"),
    ("erfinv", "x: T", "inverse error function"),
    ("erfcinv", "x: T", "inverse complementary error function"),
    ("erfcx", "x: T", "scaled complementary error function"),
    ("expm1", "x: T", "exponential minus one"),
    ("log1p", "x: T", "logarithm of one plus x"),
    ("rsqrt", "x: T", "reciprocal square root"),
    ("asin", "x: T", "inverse sine"),
    ("acos", "x: T", "inverse cosine"),
    ("atan", "x: T", "inverse tangent"),
    ("atan2", "y: T, x: T", "quadrant-aware inverse tangent"),
    ("hypot", "x: T, y: T", "Euclidean magnitude"),
    ("fmod", "x: T, y: T", "truncated division remainder"),
    ("nextafter", "x: T, y: T", "next representable value toward y"),
)
_BIT_ROWS = (
    ("bfe", "x: T, pos: u32, length: u32 -> T", "u32 i32 u64 i64"),
    ("bfi", "insert: T, base: T, pos: u32, length: u32 -> T", "u32 u64"),
    ("byte_perm", "x: u32, y: u32, selector: u32 -> u32", ""),
    *(
        (name, "lo: u32, hi: u32, shift: u32 -> u32", "")
        for name in ("funnelshift_l", "funnelshift_lc", "funnelshift_r", "funnelshift_rc")
    ),
    ("lop3", "a: u32, b: u32, c: u32, table: const -> u32", ""),
)
_BIT_NV_WRAPPED = ("bfe", "bfi", "lop3", "byte_perm")


COMPOSED_ON_APPLE = frozenset({"erf", "erfc", "expm1", "hypot", "log1p"})


def _libm_entry(name: str, params: str, summary: str) -> Entry:
    single = name in ("erfinv", "erfcinv", "erfcx")
    apple_composite = name in COMPOSED_ON_APPLE
    lowered = (
        frozenset({"nv", "amd", "cpu"})
        | _metal_lowers(name)
        | (frozenset({"apple"}) if apple_composite else frozenset())
        | (frozenset() if single else frozenset({"intel"}))
    )
    composed = (frozenset({"cpu"}) if single else frozenset()) | (
        frozenset({"apple"}) if apple_composite else frozenset()
    )
    return Entry(
        f"libm.{name}",
        summary,
        lowered,
        signature=sig(f"{params} -> T", T="f32" if single else "f32 f64"),
        note="Metal uses portable f32 helpers where its library has no function; no Metal double",
        composed=composed,
    )


ENTRIES += (
    *(_libm_entry(*row) for row in _LIBM_ROWS),
    *(
        Entry(
            f"libm._{name}",
            "component of a tuple result",
            frozenset({"nv", "amd", "apple", "cpu"}),
        )
        for name, function in (("sin", "sin"), ("cos", "cos"))
    ),
    *(
        Entry(
            f"libm._{name}",
            "component of frexp",
            frozenset({"nv", "amd", "apple", "cpu"}),
            composed=frozenset({"nv", "amd", "apple", "cpu"}),
        )
        for name in ("frexp_mantissa", "frexp_exponent")
    ),
    Entry(
        "libm.sincos",
        "sine and cosine",
        frozenset(),
        signature=sig("x: T -> T", T="f32 f64"),
        parts=("libm._sin", "libm._cos"),
    ),
    Entry(
        "libm.frexp",
        "mantissa and signed exponent",
        frozenset(),
        signature=sig("x: T -> T", T="f32 f64"),
        parts=("libm._frexp_mantissa", "libm._frexp_exponent"),
    ),
    *(
        Entry(
            f"bits.{name}",
            "PTX bit manipulation semantics",
            _ALL_VENDORS,
            signature=sig(signature, T=types),
            note="PRMT sign replication requires inline PTX; CUDA __byte_perm masks selector bits"
            if name == "byte_perm"
            else "",
            composed=_ALL_VENDORS if name in _BIT_NV_WRAPPED else _ALL_VENDORS - {"nv"},
        )
        for name, signature, types in _BIT_ROWS
    ),
    *(
        Entry(
            f"simd.{name}",
            "packed integer dot product with wrapping accumulation",
            _NV_ONLY,
            signature=sig("a: T, b: T, c: T -> T", T="i32 u32"),
            sm=61,
        )
        for name in ("dp4a", "dp2a_lo", "dp2a_hi")
    ),
    *(
        Entry(
            f"simd.{name}{lanes}",
            "packed lane operation",
            _NV_ONLY,
            signature=sig("a: u32 -> u32" if name in SIMD_UNARY else "a: u32, b: u32 -> u32"),
            note="CUDA signed averages round ties away from zero; unsigned averages round up"
            if name in ("vavgs", "vavgu")
            else "",
        )
        for name in _SIMD_NAMES
        for lanes in (2, 4)
    ),
)

_VIDEO_NOTE = (
    "NVIDIA video SIMD: one instruction on sm_90 and later, a software sequence on older chips; no other target"
)
_VIDEO_TERNARY = tuple(
    f"{core}_{shape}{relu}"
    for core in ("viaddmax", "viaddmin", "vimax3", "vimin3")
    for shape in ("s16x2", "u16x2", "s32", "u32")
    for relu in (("", "_relu") if shape in ("s16x2", "s32") else ("",))
)
_VIDEO_BINARY = tuple(f"{core}_{shape}_relu" for core in ("vimax", "vimin") for shape in ("s16x2", "s32"))
_VIDEO_PREDICATE = tuple(
    f"{core}_{shape}" for core in ("vibmax", "vibmin") for shape in ("s16x2", "s32", "u16x2", "u32")
)
_VIDEO_SAD = ("vsads2", "vsads4", "vsadu2", "vsadu4")


def _video_signature(name: str, arity: int) -> Signature:
    """`a: T, b: T` or `a: T, b: T, c: T` with T the operand type of the name: i32 for `s32`, u32 otherwise."""
    operands = ", ".join(f"{letter}: T" for letter in "abc"[:arity])
    return sig(f"{operands} -> T", T="i32" if "_s32" in name else "u32")


def _video_parts(name: str) -> tuple[str, ...]:
    """The results of a predicated call: the value, then one predicate per halfword, or the single predicate."""
    return ("value", "pred_hi", "pred_lo") if name.endswith("16x2") else ("value", "pred")


def _video_part(name: str, part: str) -> Entry:
    """One result of a predicated call. The predicate of the high halfword compares lane 1, the others lane 0."""
    return Entry(
        f"simd.{name}.{part}",
        "component of a predicated video SIMD result",
        frozenset({"nv"}),
        note=_VIDEO_NOTE,
        composed=frozenset({"nv"}),
    )


_VIDEO_ROWS = (
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of the sums and a third operand, per lane",
            frozenset({"nv"}),
            signature=_video_signature(name, 3),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_TERNARY
    ),
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of two operands, then clamped at zero, per lane",
            frozenset({"nv"}),
            signature=_video_signature(name, 2),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_BINARY
    ),
    *(
        Entry(
            f"simd.{name}",
            "video SIMD: max or min of two operands, with the comparison of each lane as predicates",
            frozenset(),
            signature=_video_signature(name, 2),
            parts=tuple(f"simd.{name}.{part}" for part in _video_parts(name)),
            note=_VIDEO_NOTE,
        )
        for name in _VIDEO_PREDICATE
    ),
    *(_video_part(name, part) for name in _VIDEO_PREDICATE for part in _video_parts(name)),
    *(
        Entry(
            f"simd.{name}",
            "sum of the absolute differences of the lanes, one unsigned result",
            frozenset({"nv"}),
            signature=sig("a: u32, b: u32 -> u32"),
            note="NVIDIA SIMD instruction; no other target has it",
        )
        for name in _VIDEO_SAD
    ),
)
ENTRIES += _VIDEO_ROWS

_PACKED_ROWS = (
    ("add", "a: u32, b: u32 -> u32"),
    ("sub", "a: u32, b: u32 -> u32"),
    ("mul", "a: u32, b: u32 -> u32"),
    ("fma", "a: u32, b: u32, c: u32 -> u32"),
    ("min", "a: u32, b: u32 -> u32"),
    ("max", "a: u32, b: u32 -> u32"),
    ("neg", "a: u32 -> u32"),
    ("abs", "a: u32 -> u32"),
    ("pack", "lo: f32, hi: f32 -> u32"),
    ("low", "x: u32 -> f32"),
    ("high", "x: u32 -> f32"),
)


ENTRIES += tuple(
    Entry(
        f"{module}.{name}",
        "packed pair with round-to-nearest-even arithmetic",
        frozenset({"nv", "amd", "apple", "cpu"}),
        signature=sig(signature),
        sm=80,
        composed=frozenset({"amd", "apple", "cpu"}),
    )
    for module, bf in (("half2", False), ("bfloat162", True))
    for name, signature in _PACKED_ROWS
)

INTEL_BLOCK_ATOMICS = frozenset(
    {
        AtomicOp.ADD,
        AtomicOp.SUB,
        AtomicOp.AND,
        AtomicOp.OR,
        AtomicOp.XOR,
        AtomicOp.EXCH,
        AtomicOp.MAX,
        AtomicOp.MIN,
        AtomicOp.CAS,
    }
)

ENTRIES += tuple(
    Entry(
        f"atomic_{scope}.{op}" + ("_" if op in (AtomicOp.AND, AtomicOp.OR) else ""),
        f"{scope}-scope atomic {op}, returning the old value",
        frozenset(
            ({"nv", "amd"} if scope == "system" else {"nv", "amd", "apple", "cpu"})
            | ({"intel"} if scope == "block" and op in INTEL_BLOCK_ATOMICS else set())
        ),
        signature=sig(
            "target: out T, "
            + (
                "expected: T, value: T"
                if op is AtomicOp.CAS
                else "limit: T"
                if op in (AtomicOp.INC, AtomicOp.DEC)
                else "value: T"
            )
            + " -> T",
            T=" ".join(sorted(OPERANDS[op])),
        ),
        atomic=(op, scope),
        impure=True,
        note=(
            "Metal uses its unscoped helper: device memory is device wide and threadgroup memory is block wide; the "
            "CPU runs sequentially. System scope has no Metal or host form (system-wide coherence)"
        ),
    )
    for scope in ("block", "system")
    for op in AtomicOp
)


_METAL_AND_HOST_REFUSE_CACHE_HINT = frozenset({"ldg", "ldcg", "ldcs", "ldlu", "ldcv", "stcg", "stcs", "stwt"})


def _cache_lowered(name: str) -> frozenset[str]:
    if name in _METAL_AND_HOST_REFUSE_CACHE_HINT:
        return frozenset({"nv", "amd"})
    return frozenset({"nv", "amd", "apple", "cpu"})


ENTRIES += (
    *(
        Entry(
            f"cache.{name}",
            f"{name} load hint",
            _cache_lowered(name),
            signature=sig("x: ref T -> T", T="i32 u32 i64 u64 f32 f64"),
            note="a cache hint never changes the value; non-NVIDIA backends may use a plain load",
        )
        for name in ("ldg", "ldcg", "ldca", "ldcs", "ldlu", "ldcv")
    ),
    *(
        Entry(
            f"cache.{name}",
            f"{name} store hint",
            _cache_lowered(name),
            signature=sig("x: out T, value: T -> None", T="i32 u32 i64 u64 f32 f64"),
            note="a cache hint never changes the value; non-NVIDIA backends may use a plain store",
            impure=True,
        )
        for name in ("stcg", "stcs", "stwb", "stwt")
    ),
    *(
        Entry(
            f"cache.prefetch_l{level}",
            f"prefetch to L{level} cache hint",
            frozenset({"nv", "amd", "apple", "cpu"}),
            signature=sig("x: ref T -> None", T="i32 u32 i64 u64 f32 f64"),
            note="no-op on apple and cpu: prefetch is a hint; AMD also uses a no-op",
            composed=frozenset({"nv"}),
        )
        for level in (1, 2)
    ),
)

ENTRIES += (
    Entry(
        "acopy.copy",
        "copy 1, 2, or 4 elements from global to block-shared memory",
        frozenset({"nv", "amd", "apple", "cpu"}),
        sm=80,
        signature=sig("dst: out shared T, src: ref global T, count: const -> None", T="i32 u32 f32"),
        note="other backends copy synchronously; reading the destination requires wait",
        composed=frozenset({"nv", "amd", "apple", "cpu"}),
        impure=True,
    ),
    Entry(
        "acopy.commit",
        "commit the calling thread's async copy group",
        frozenset({"nv", "amd", "apple", "cpu"}),
        sm=80,
        signature=sig(" -> None"),
        note="a synchronous copy needs no commit",
        impure=True,
    ),
    Entry(
        "acopy.wait",
        "wait until at most pending groups remain",
        frozenset({"nv", "amd", "apple", "cpu"}),
        sm=80,
        signature=sig("pending: const -> None"),
        note="pending is 0 through 7; a synchronous copy needs no wait",
        composed=frozenset({"nv"}),
        impure=True,
    ),
)

_MBARRIER_NOTE = "NVIDIA only; a shared mbarrier init and arrive are sm_80 instructions and up"
_TX_NOTE = "NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions"
ENTRIES += (
    Entry(
        "mbarrier.init",
        "initialize a shared transaction barrier",
        frozenset({"nv"}),
        signature=sig("bar: out shared u64, count: u32 -> None"),
        sm=80,
        note=_MBARRIER_NOTE,
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "mbarrier.arrive",
        "arrive at a shared transaction barrier",
        frozenset({"nv"}),
        signature=sig("bar: out shared u64 -> token"),
        sm=80,
        note=_MBARRIER_NOTE,
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "mbarrier.arrive_expect_tx",
        "arrive and expect bytes of transaction completion",
        frozenset({"nv"}),
        signature=sig("bar: out shared u64, bytes: u32 -> token"),
        sm=90,
        note=_TX_NOTE,
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "mbarrier.wait",
        "wait for the phase an arrival token belongs to, trapping after a bounded number of attempts",
        frozenset({"nv"}),
        signature=sig("bar: ref shared u64, token: token -> None"),
        sm=90,
        note=_TX_NOTE,
        collective=True,
        impure=True,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "mbarrier.wait_parity",
        "wait for a barrier phase, trapping after a bounded number of attempts",
        frozenset({"nv"}),
        signature=sig("bar: ref shared u64, parity: u32 -> None"),
        sm=90,
        note=_TX_NOTE,
        collective=True,
        impure=True,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "bulk.copy",
        "copy a multiple of 16 bytes to shared memory with transaction completion",
        frozenset({"nv"}),
        signature=sig(
            "dst: out shared T, src: ref global T, nbytes: u32, bar: out shared u64 -> None", T="i32 u32 f32"
        ),
        sm=90,
        note=_TX_NOTE,
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "bulk.store",
        "copy a multiple of 16 bytes from shared memory to global memory, complete before the thread goes on",
        frozenset({"nv"}),
        signature=sig("dst: out global T, src: ref shared T, nbytes: u32 -> None", T="i32 u32 f32"),
        sm=90,
        note=_TX_NOTE,
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "dsmem.load",
        "load from the shared memory of a cluster block",
        frozenset({"nv"}),
        Feature.CLUSTERS,
        _CLUSTER_NOTE,
        signature=sig("x: ref shared T, rank: u32 -> T", T="i32 u32 f32"),
        sm=90,
        composed=frozenset({"nv"}),
    ),
    Entry(
        "dsmem.store",
        "store to the shared memory of a cluster block",
        frozenset({"nv"}),
        Feature.CLUSTERS,
        _CLUSTER_NOTE,
        signature=sig("x: out shared T, rank: u32, value: T -> None", T="i32 u32 f32"),
        sm=90,
        composed=frozenset({"nv"}),
        impure=True,
    ),
)

_TMEM_NOTE = "NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks"
_TMEM_WARP = "one whole warp executes it, with every lane at the same call"
ENTRIES += (
    Entry(
        "tcgen05.alloc",
        f"allocate tensor memory columns and write their address to shared memory ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("slot: out shared u32, columns: const -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.relinquish",
        f"give up the right to allocate tensor memory ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig(" -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.dealloc",
        f"free tensor memory columns, which every allocation needs before the kernel ends ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("taddr: u32, columns: const -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.descriptor",
        "the shared memory descriptor of a K-major tile with no swizzling, from the shared address of its first "
        "element",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig(
            "tile: ref shared T, leading: const, stride: const -> u64", T="u8 f8e4m3fn u16 f16 bf16 u32 i32 f32"
        ),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.mma",
        "multiply two shared memory tiles into tensor memory (one thread issues it, and it completes later)",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("d: u32, a: u64, b: u64, idesc: u32, accumulate: u1 -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.mma_scaled",
        "multiply two shared memory tiles of narrow floats (8, 6 or 4-bit codes, MXFP4 and NVFP4 among them), each "
        "row scaled by 1, 2 or 4 scales in tensor memory, into tensor memory",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig(
            "d: u32, a: u64, b: u64, idesc: u32, scale_a: u32, scale_b: u32, accumulate: u1, scales: const -> None"
        ),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.store",
        f"write one 32-bit column of the warp's 32 tensor memory lanes ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("taddr: u32, word: u32 -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.commit",
        "arrive at a shared barrier when every earlier tcgen05.mma of the thread has completed",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("bar: out shared u64 -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.load",
        f"read one 32-bit column of the warp's 32 tensor memory lanes ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("taddr: u32 -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.load_columns",
        f"read consecutive FP32 columns of the warp's 32 tensor memory lanes ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig("taddr: u32, columns: const -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
        register_counts=tuple((n, n) for n in TMEM_WIDTHS),
    ),
    Entry(
        "tcgen05.reduce_min",
        f"reduce float32 columns within each tensor memory lane by minimum ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY_REDUCTION,
        "tcgen05.ld.red requires sm_103a or sm_110a",
        signature=sig("taddr: u32, columns: const -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.load_min",
        f"return each lane's FP32 minimum followed by the loaded columns ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY_REDUCTION,
        "tcgen05.ld.red requires sm_103a or sm_110a",
        signature=sig("taddr: u32, columns: const -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
        register_counts=tuple((n, n + 1) for n in TMEM_WIDTHS),
    ),
    Entry(
        "tcgen05.reduce_max",
        f"reduce float32 columns within each tensor memory lane by maximum ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY_REDUCTION,
        "tcgen05.ld.red requires sm_103a or sm_110a",
        signature=sig("taddr: u32, columns: const -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.load_max",
        f"return each lane's FP32 maximum followed by the loaded columns ({_TMEM_WARP})",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY_REDUCTION,
        "tcgen05.ld.red requires sm_103a or sm_110a",
        signature=sig("taddr: u32, columns: const -> f32"),
        composed=frozenset({"nv"}),
        impure=True,
        register_counts=tuple((n, n + 1) for n in TMEM_WIDTHS),
    ),
    Entry(
        "tcgen05.fence_before",
        "order the earlier tcgen05 operations before the thread synchronization that follows",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig(" -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
    Entry(
        "tcgen05.fence_after",
        "order the tcgen05 operations after the thread synchronization that precedes them",
        frozenset({"nv"}),
        Feature.TENSOR_MEMORY,
        _TMEM_NOTE,
        signature=sig(" -> None"),
        composed=frozenset({"nv"}),
        impure=True,
    ),
)


ENTRIES += tuple(
    Entry(
        f"rounded.{op}_{mode}",
        f"binary32 {op} rounded {description}",
        frozenset({"nv"}),
        signature=sig(", ".join(f"{p}: f32" for p in params) + " -> f32"),
        note=(
            "directed rounding is an instruction on NVIDIA only; a rounding-mode switch has no per-operation form "
            "elsewhere"
        ),
    )
    for op, params in (
        ("add", ("x", "y")),
        ("mul", ("x", "y")),
        ("div", ("x", "y")),
        ("fma", ("x", "y", "z")),
        ("sqrt", ("x",)),
        ("rcp", ("x",)),
    )
    for mode, description in (("rn", "to nearest even"), ("rz", "toward zero"), ("ru", "up"), ("rd", "down"))
)

BY_NAME = {entry.name: entry for entry in ENTRIES}
FUNCTIONS: dict[str, Entry] = {entry.name: entry for entry in ENTRIES if entry.signature is not None}

OPERATORS: dict[str, str] = {
    "shared.array": "shared_array(dtype, size)",
    "local.array": "local_array(dtype, size)",
    "const.array_like": "constant(values)",
    "selp": "`a if condition else b`",
    **{
        f"atomic.{op.value if op.value not in ('and', 'or') else op.value + '_'}": f"atomic.{op.value}"
        for op in AtomicOp
    },
    **{
        f"fp16.h{name}": f"the operator or function on an f16 value: {how}"
        for name, how in {
            "add": "a + b",
            "sub": "a - b",
            "mul": "a * b",
            "div": "a / b",
            "neg": "-a",
            "abs": "abs(a)",
            "sin": "math.sin(a)",
            "cos": "math.cos(a)",
            "log": "math.log(a)",
            "log2": "math.log2(a)",
            "exp": "math.exp(a)",
            "exp2": "math.exp2(a)",
            "floor": "math.floor(a)",
            "ceil": "math.ceil(a)",
            "sqrt": "math.sqrt(a)",
            "rsqrt": "math.rsqrt(a)",
            "rcp": "math.recip(a)",
            "rint": "round(a)",
            "eq": "a == b",
            "ne": "a != b",
            "gt": "a > b",
            "ge": "a >= b",
            "lt": "a < b",
            "le": "a <= b",
            "max": "max(a, b)",
            "min": "min(a, b)",
        }.items()
    },
    "is_float16_supported": "`targets.Dtype.F16 in target.storage`",
}

NUMBA_CUDA_MLIR: tuple[str, ...] = (
    "threadIdx",
    "blockIdx",
    "blockDim",
    "gridDim",
    "laneid",
    "warpsize",
    "grid",
    "gridsize",
    "shared.array",
    "local.array",
    "const.array_like",
    "atomic.add",
    "atomic.sub",
    "atomic.and_",
    "atomic.or_",
    "atomic.xor",
    "atomic.exch",
    "atomic.inc",
    "atomic.dec",
    "atomic.max",
    "atomic.cas",
    "syncthreads",
    "syncthreads_count",
    "syncthreads_and",
    "syncthreads_or",
    "cg.this_grid",
    "cg.GridGroup.sync",
    "threadfence",
    "threadfence_block",
    "threadfence_system",
    "syncwarp",
    "all_sync",
    "any_sync",
    "eq_sync",
    "ballot_sync",
    "shfl_sync",
    "shfl_up_sync",
    "shfl_down_sync",
    "shfl_xor_sync",
    "match_any_sync",
    "match_all_sync",
    "activemask",
    "lanemask_lt",
    "popc",
    "brev",
    "clz",
    "ffs",
    "fma",
    "cbrt",
    "selp",
    "nanosleep",
    "is_float16_supported",
    *(
        f"fp16.h{name}"
        for name in (
            "fma",
            "add",
            "sub",
            "mul",
            "div",
            "neg",
            "abs",
            "sin",
            "cos",
            "log",
            "log10",
            "log2",
            "exp",
            "exp10",
            "exp2",
            "floor",
            "ceil",
            "sqrt",
            "rsqrt",
            "rcp",
            "rint",
            "trunc",
            "eq",
            "ne",
            "gt",
            "ge",
            "lt",
            "le",
            "max",
            "min",
        )
    ),
)


def covered() -> set[str]:
    """The numba-cuda-mlir names this vocabulary has an answer for: an entry of the catalog or a plain-Python form."""
    axes = ("threadIdx", "blockIdx", "blockDim", "gridDim")
    named = {name.split(".")[0] if name.startswith(axes) else name for entry in ENTRIES for name in entry.numba}
    return named | set(OPERATORS)


def missing() -> list[str]:
    """The names of numba-cuda-mlir without an answer. The tests keep this empty."""
    have = covered()
    return [name for name in NUMBA_CUDA_MLIR if name not in have]
