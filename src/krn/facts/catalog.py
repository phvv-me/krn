"""The device functions a kernel or a lowering may name: the vendors that lower each, what it needs, and its operands.

A row is `Entry(name, vendors, feature, note)`, and `note` says why the other vendors lack it."""

from collections.abc import Mapping

from .._internals.dataclass import node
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
    lowered: frozenset[str]
    feature: Feature | None = None
    note: str = ""
    signature: Signature | None = None
    sm: int = 0
    parts: tuple[str, ...] = ()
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


_PRINTERS = {target.vendor: target.dialect for target in all_targets()}
_ALL = frozenset({"nv", "amd", "apple", "cpu", "intel"})
_NV = frozenset({"nv"})
_NV_AMD = frozenset({"nv", "amd"})
_NOT_INTEL = _ALL - {"intel"}
TMEM_WIDTHS = (2, 4, 8, 16, 32, 64, 128)

METAL_LIBM: Mapping[str, str] = {
    **{
        name: f"air.{name}"
        for name in (
            *("exp", "exp2", "exp10", "log", "log2", "log10", "pow", "rsqrt", "fmod", "nextafter", "ldexp", "round"),
            *("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinpi", "cospi", "tanpi"),
            *("sinh", "cosh", "tanh", "asinh", "acosh", "atanh"),
        )
    },
    **{name: f"llvm.{name}" for name in ("copysign", "sqrt", "ceil", "trunc", "rint", "floor")},
    "abs": "llvm.fabs",
}
HOST_LIBM = frozenset(
    {
        *("exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "pow", "sqrt", "cbrt", "hypot"),
        *("sin", "cos", "tan", "asin", "acos", "atan", "atan2"),
        *("sinh", "cosh", "tanh", "asinh", "acosh", "atanh"),
        *("erf", "erfc", "floor", "ceil", "trunc", "round", "fabs", "fmod", "copysign", "nextafter"),
    }
)
OPENCL_LIBM = HOST_LIBM | {"rsqrt", "sinpi", "cospi", "tanpi", "rint", "ldexp"}
METAL_HALF = frozenset(
    {"exp", "exp2", "exp10", "log", "log2", "log10", "sin", "cos", "asin", "acos", "sinh", "cosh", "tanh"}
)
NV_HALF = NV_QUAD = frozenset({"exp", "log", "sin", "tanh"})
LIBDEVICE_LACKS = frozenset({"tanpi"})
_COMPOSED_ON_APPLE = frozenset({"erf", "erfc", "expm1", "hypot", "log1p"})
_SINGLE = frozenset({"erfinv", "erfcinv", "erfcx"})

_LOCKSTEP = "a backend that runs the threads of a block one after the other cannot exchange values"
_BARRIER = "NVIDIA only; a shared mbarrier init and arrive are sm_80 instructions and up"
_TX = "NVIDIA only; expect-tx arrivals, try-wait parity waits and bulk copies are Hopper (sm_90) instructions"
_TMEM = "NVIDIA only; the fifth-generation tensor cores (tcgen05) of sm_100a and sm_110a, which sm_120a lacks"


def _libm(name: str, params: str = "x: T") -> Entry:
    """A libm function: Metal has it where `METAL_LIBM` names one or krn composes it, and SPIR-V where OpenCL does."""
    lowered = {"nv", "amd", "cpu"}
    if name in METAL_LIBM or name in _COMPOSED_ON_APPLE:
        lowered.add("apple")
    if name not in _SINGLE:
        lowered.add("intel")
    return Entry(
        f"libm.{name}",
        frozenset(lowered),
        signature=sig(f"{params} -> T", T="f32" if name in _SINGLE else "f32 f64"),
        note="Metal uses portable f32 helpers where its library has no function; no Metal double",
    )


_COORDINATES = (
    *(
        Entry(f"{name}.{axis}", _ALL)
        for name in ("thread.index", "block.index", "block.dim", "grid.dim")
        for axis in "xyz"
    ),
    *(Entry(f"block.{name}", _ALL) for name in ("thread_rank", "num_threads")),
    *(Entry(f"grid.{name}", _ALL) for name in ("block_rank", "num_blocks", "thread_rank", "num_threads")),
    *(Entry(f"warp.{name}", _ALL) for name in ("size", "lane", "index")),
)
_BARRIERS = (
    Entry("block.sync", _ALL, collective=True, impure=True),
    *(
        Entry(
            f"block.{name}",
            _ALL,
            note="Apple, Intel and the CPU sum each warp's ballot through shared memory, having no counting barrier",
            collective=True,
            impure=True,
        )
        for name in ("count", "all", "any")
    ),
    Entry(
        "grid.sync",
        _NV_AMD,
        note="needs a cooperative launch with every block resident; Metal and the CPU have no grid barrier",
        collective=True,
        impure=True,
    ),
    Entry("thread.fence_proxy_async", _NV, sm=90, note="the async proxy fence is an NVIDIA instruction", impure=True),
)
_WARP = (
    *(
        Entry(f"warp.reduce_{op}", _NOT_INTEL, Feature.WARP_VOTE, _LOCKSTEP, sm=80, collective=True, impure=True)
        for op in ("add", "min", "max", "and", "or", "xor")
    ),
    Entry("warp.sync", _ALL - {"cpu"}, Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True),
    Entry(
        "warp.active_mask",
        _NV_AMD,
        Feature.WARP_VOTE,
        f"{_LOCKSTEP}; Metal has no spelling for the NVIDIA lane mask, so pass mask= from warp.ballot(predicate) "
        "computed before the branch",
        collective=True,
        impure=True,
    ),
    *(
        Entry(f"warp.{name}", _ALL, Feature.WARP_VOTE, _LOCKSTEP, collective=True, impure=True)
        for name in ("ballot", "all", "any")
    ),
    *(
        Entry(f"warp.{name}", _ALL, Feature.WARP_SHUFFLE, _LOCKSTEP, collective=True, impure=True)
        for name in ("shfl", "shfl_up", "shfl_down", "shfl_xor")
    ),
    Entry(
        "warp.match_any",
        _NV_AMD,
        Feature.WARP_VOTE,
        "Apple has no lane-match instruction: match the lanes with a loop of warp shuffles, which is portable",
        collective=True,
        impure=True,
    ),
)
_SCALARS = (
    *(
        Entry(name, _ALL)
        for name in ("popcount", "reverse_bits", "leading_zeros", "first_set", "fma", "cbrt", "log10", "exp10", "ldexp")
    ),
    Entry(
        "breakpoint",
        frozenset({"nv", "amd", "cpu"}),
        note="Metal has no breakpoint instruction; use the Xcode shader debugger",
        impure=True,
    ),
    Entry(
        "trap",
        frozenset({"nv", "amd", "cpu"}),
        note="Metal has no trap; a failed assert raises AssertionError through the failure record instead",
        impure=True,
    ),
    *map(_libm, ("erf", "erfc", "erfinv", "erfcinv", "erfcx", "expm1", "log1p", "rsqrt", "asin", "acos", "atan")),
    _libm("atan2", "y: T, x: T"),
    *(_libm(name, "x: T, y: T") for name in ("hypot", "fmod", "nextafter")),
    *(Entry(f"libm._{name}", _NOT_INTEL) for name in ("sin", "cos", "frexp_mantissa", "frexp_exponent")),
    *(
        Entry(f"libm.{name}", frozenset(), signature=sig("x: T -> T", T="f32 f64"), parts=parts)
        for name, parts in (
            ("sincos", ("libm._sin", "libm._cos")),
            ("frexp", ("libm._frexp_mantissa", "libm._frexp_exponent")),
        )
    ),
    *(
        Entry(f"bits.{name}", _ALL, signature=sig(signature, T=types))
        for name, signature, types in (
            ("bfe", "x: T, pos: u32, length: u32 -> T", "u32 i32 u64 i64"),
            ("bfi", "insert: T, base: T, pos: u32, length: u32 -> T", "u32 u64"),
            ("byte_perm", "x: u32, y: u32, selector: u32 -> u32", ""),
            *((f"funnelshift_{name}", "lo: u32, hi: u32, shift: u32 -> u32", "") for name in ("l", "lc", "r", "rc")),
            ("lop3", "a: u32, b: u32, c: u32, table: const -> u32", ""),
        )
    ),
    *(
        Entry(
            f"rounded.{op}_{mode}",
            _NV,
            signature=sig(", ".join(f"{name}: f32" for name in params) + " -> f32"),
            note="directed rounding is an instruction on NVIDIA only",
        )
        for op, params in (("add", "xy"), ("mul", "xy"), ("div", "xy"), ("fma", "xyz"), ("sqrt", "x"), ("rcp", "x"))
        for mode in ("rz", "ru", "rd")
    ),
)
_PACKED = (
    *(
        Entry(f"simd.{name}", _NV, signature=sig("a: T, b: T, c: T -> T", T="i32 u32"), sm=61)
        for name in ("dp4a", "dp2a_lo", "dp2a_hi")
    ),
    *(Entry(f"simd.vneg{lanes}", _NV, signature=sig("a: u32 -> u32")) for lanes in (2, 4)),
    *(
        Entry(f"simd.{name}{lanes}", _NV, signature=sig("a: u32, b: u32 -> u32"))
        for name in (
            *("vadd", "vsub"),
            *(
                stem + relation
                for stem in ("vcmp", "vset")
                for relation in ("eq", "ne", "ges", "geu", "gts", "gtu", "les", "leu", "lts", "ltu")
            ),
        )
        for lanes in (2, 4)
    ),
)
_COPIES = (
    Entry(
        "mbarrier.init",
        _NV,
        note=_BARRIER,
        signature=sig("bar: out shared u64, count: u32 -> None"),
        sm=80,
        impure=True,
    ),
    Entry("mbarrier.arrive", _NV, note=_BARRIER, signature=sig("bar: out shared u64 -> token"), sm=80, impure=True),
    Entry(
        "mbarrier.arrive_expect_tx",
        _NV,
        note=_TX,
        signature=sig("bar: out shared u64, bytes: u32 -> token"),
        sm=90,
        impure=True,
    ),
    *(
        Entry(
            f"mbarrier.{name}",
            _NV,
            note=_TX,
            signature=sig(f"bar: ref shared u64, {phase} -> None"),
            sm=90,
            collective=True,
            impure=True,
        )
        for name, phase in (("wait", "token: token"), ("wait_parity", "parity: u32"))
    ),
    Entry(
        "bulk.copy",
        _NV,
        note=_TX,
        signature=sig(
            "dst: out shared T, src: ref global T, nbytes: u32, bar: out shared u64 -> None", T="i32 u32 f32"
        ),
        sm=90,
        impure=True,
    ),
)
_TENSOR_MEMORY = (
    *(
        Entry(f"tcgen05.{name}", _NV, Feature.TENSOR_MEMORY, _TMEM, signature=sig(signature, T=types), impure=True)
        for name, signature, types in (
            ("alloc", "slot: out shared u32, columns: const -> None", ""),
            ("relinquish", " -> None", ""),
            ("dealloc", "taddr: u32, columns: const -> None", ""),
            (
                "descriptor",
                "tile: ref shared T, leading: const, stride: const -> u64",
                "u8 f8e4m3fn u16 f16 bf16 u32 i32 f32",
            ),
            ("mma", "d: u32, a: u64, b: u64, idesc: u32, accumulate: u1 -> None", ""),
            ("commit", "bar: out shared u64 -> None", ""),
            ("load", "taddr: u32 -> f32", ""),
            ("fence_before", " -> None", ""),
            ("fence_after", " -> None", ""),
        )
    ),
    Entry(
        "tcgen05.load_columns",
        _NV,
        Feature.TENSOR_MEMORY,
        _TMEM,
        signature=sig("taddr: u32, columns: const -> f32"),
        impure=True,
        register_counts=tuple((width, width) for width in TMEM_WIDTHS),
    ),
    Entry(
        "tcgen05.load_max",
        _NV,
        Feature.TENSOR_MEMORY_REDUCTION,
        "tcgen05.ld.red requires sm_103a or sm_110a",
        signature=sig("taddr: u32, columns: const -> f32"),
        impure=True,
        register_counts=tuple((width, width + 1) for width in TMEM_WIDTHS),
    ),
)

BY_NAME: Mapping[str, Entry] = {
    entry.name: entry for entry in (*_COORDINATES, *_BARRIERS, *_WARP, *_SCALARS, *_PACKED, *_COPIES, *_TENSOR_MEMORY)
}
FUNCTIONS: dict[str, Entry] = {name: entry for name, entry in BY_NAME.items() if entry.signature is not None}
