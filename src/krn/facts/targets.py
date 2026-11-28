"""Targets as data: what each machine reachable from Tsukuba can do, queried while a kernel is captured.

A `Target` is a frozen value that exists before capture, so every attribute is a constant in the kernel body and a
branch on it folds away. `Target.of("sm_100a")` builds one from the tables below. The tables are a first draft from
the study notes (the capability matrix in notes/round4 is the source to fix them against); they are real code, unlike
the kernel bodies of the sketch.

    sm_90a, sm_100a, sm_120a   NVIDIA Hopper, datacenter Blackwell, consumer Blackwell (GB10 is sm_121a)
    sm_107a                    NVIDIA Rubin developer preview: compile only, no owned card runs it
    gfx942, gfx950             AMD MI300A (Sirius) and MI355
    apple_m1 ... apple_m5      Apple GPUs
    avx2, avx512, spr          x86 CPUs, spr is Sapphire Rapids (Miyabi-C, Pegasus hosts) with AMX
    neon                       arm64 CPUs (Mac mini M4 Pro, aarch64 Linux), four float32 lanes of Advanced SIMD
    xe_lp                      Intel integrated GPUs (the UHD 770 on silo), no matrix unit, selected by PCI product id
"""

from collections.abc import Mapping
from dataclasses import field, fields
from enum import Flag, StrEnum, auto
from functools import cache
from types import MappingProxyType, UnionType
from typing import ClassVar, Self, get_args

from .._internals.dataclass import node, value
from ..quantization import FloatFormat, Format, IntFormat, ScalePlacement, Special


class Flush(Flag):
    """Which float32 subnormals an operation flushes to zero: its operands, its results, or both."""

    INPUT = auto()
    OUTPUT = auto()


class Feature(StrEnum):
    """What a kernel may need from a target. `requires(...)` and `target.has(...)` are checked at capture time."""

    SHARED_MEMORY = auto()  # block-shared memory (a stack tile on CPUs)
    WARP_SHUFFLE = auto()
    WARP_VOTE = auto()
    ATOMICS_64 = auto()
    FLOAT64 = auto()
    FLOAT128 = auto()  # binary128 with CUDA's FP128 functions: NVIDIA compute capability 10.0 and later
    TENSOR_CORE = auto()  # some native matrix unit exists: mma.sync, wgmma, tcgen05, MFMA, simdgroup_matrix, AMX
    ASYNC_COPY = auto()  # global to shared copy that does not stall the issuing thread (cp.async, direct-to-LDS)
    BULK_COPY = auto()  # descriptor driven bulk copies (TMA)
    ASYNC_MMA = auto()  # matrix multiply issued by one thread, reading shared memory (wgmma, tcgen05)
    GRID_SYNC = auto()  # a barrier across the grid, through a cooperative launch (CUDA 9, HIP): `grid.sync()`
    TENSOR_MEMORY = auto()  # accumulators live in per-SM tensor memory, not registers (tcgen05 on sm_100a, sm_103a)
    CLUSTERS = auto()  # thread block clusters with distributed shared memory
    BLOCK_SCALED_MMA = auto()  # MX and NVFP4 products without a software decode
    PACKED_LANES = auto()  # one native operation per packed 8- or 16-bit lane function (NVIDIA SIMD, Metal vector)
    SYSTEM_ATOMICS = (
        auto()
    )  # atomics at system scope reach host memory coherently; no row claims it until one is measured


class Dtype(StrEnum):
    """Capability tokens for element formats. Storage means load, store and convert; mma means a native multiply."""

    F64 = auto()
    F32 = auto()
    TF32 = auto()
    F16 = auto()
    BF16 = auto()
    F8E4M3FN = auto()
    F8E4M3FNUZ = auto()
    F8E5M2 = auto()
    F8E5M2FNUZ = auto()
    F6E3M2 = auto()  # the 6-bit float with 3 exponent and 2 mantissa bits (PTX e3m2)
    F6E2M3 = auto()  # the 6-bit float with 2 exponent and 3 mantissa bits (PTX e2m3)
    F4E2M1 = auto()
    I8 = auto()  # signed or unsigned: the sign is a suffix of the instruction (s8, u8), not a second element type
    I4 = auto()  # signed or unsigned (s4, u4), as I8
    B1 = auto()  # one-bit operands of the Turing and Ampere b1 instructions (xor and and population)
    I32 = auto()  # the integer accumulator of the int8, int4 and b1 instructions

    @classmethod
    def of(cls, element: FloatFormat | IntFormat) -> Dtype:
        """The token of an element format. The mapping covers the formats the sketch names."""
        match element:
            case IntFormat(bits=8):
                return cls.I8
            case IntFormat(bits=4):
                return cls.I4
            case FloatFormat(exp_bits=11, man_bits=52):
                return cls.F64
            case FloatFormat(exp_bits=8, man_bits=23):
                return cls.F32
            case FloatFormat(exp_bits=5, man_bits=10):
                return cls.F16
            case FloatFormat(exp_bits=8, man_bits=7):
                return cls.BF16
            case FloatFormat(exp_bits=4, man_bits=3, special=Special.FNUZ):
                return cls.F8E4M3FNUZ
            case FloatFormat(exp_bits=4, man_bits=3):
                return cls.F8E4M3FN
            case FloatFormat(exp_bits=5, man_bits=2, special=Special.FNUZ):
                return cls.F8E5M2FNUZ
            case FloatFormat(exp_bits=5, man_bits=2):
                return cls.F8E5M2
            case FloatFormat(exp_bits=2, man_bits=1):
                return cls.F4E2M1
            case FloatFormat(exp_bits=2, man_bits=3):
                return cls.F6E2M3
            case FloatFormat(exp_bits=3, man_bits=2):
                return cls.F6E3M2
            case _:
                raise ValueError(f"no capability token for {element}")


# The width of the canonical reduction tree: a fixed 32-lane tree over the elements, the same on every target, which a
# portable reduction uses everywhere, the CPU included, as a software tree. Device-semantics operations such as
# `warp.sum` fold in the target's own warp size instead, and a PORTABLE reduction never uses their tree.
REDUCTION_WARP = 32


class Opaque(StrEnum):
    """A compute whose rounding or fusion a vendor documents only in part, so `facts.opacity` quotes it for the targets
    that run it. A target lists the ones it runs in its `opaque` field."""

    MMA_SYNC = auto()  # mma.sync on f16 and bf16 inputs
    WGMMA_FP8 = auto()  # wgmma accumulation of FP8 operands, which fuses partial sums to about 13 bits
    SIMDGROUP_MATRIX = auto()  # Apple's simdgroup matrix multiply-accumulate
    CUBLAS_TF32 = auto()  # cuBLASLt COMPUTE_32F_FAST_TF32
    CUBLAS_BF16X9 = auto()  # cuBLASLt COMPUTE_32F_EMULATED_16BFX9
    CUBLAS_FP8_FAST = auto()  # cuBLASLt FP8 FAST_ACCUM


class MatrixUnit(StrEnum):
    """The matrix unit a printer forms a product on. Its shape is the block one product computes (rows, columns,
    depth), which the dot gate reads; NONE has none. Hopper's wgmma has no printer, so sm_90a names mma.sync's block."""

    NONE = auto()
    MMA_16X8X16 = auto()  # mma.sync, NVIDIA from sm_80
    SIMDGROUP_8X8 = auto()  # simdgroup_matrix, Apple GPUs

    @property
    def shape(self) -> tuple[int, int, int] | None:
        """The (rows, columns, depth) block of one product, or None where no matrix unit is printed."""
        match self:
            case MatrixUnit.MMA_16X8X16:
                return (16, 8, 16)
            case MatrixUnit.SIMDGROUP_8X8:
                return (8, 8, 8)
            case _:
                return None


class Lanes(StrEnum):
    """How a target's threads run together: the schedule admits block sizes and vector widths by this."""

    GROUPS = auto()  # whole groups of `warp_size` lanes: warps, wavefronts, SIMD-groups
    SUBGROUPS = auto()  # sub-groups of 8, 16 or 32 lanes, chosen per kernel
    SINGLE = auto()  # one thread per tile, as on a CPU


class Vendor(type):
    """The metaclass of the target classes, so a vendor is a condition: `NV` is any NVIDIA target, `NV[89]` is sm_89
    and newer, `NV["90a"]` is exactly sm_90a, which a later one does not forward, and `Apple[9] | NV[89]` is either
    (`&` is both)."""

    def table(cls) -> dict[str, Target]:
        """The architectures of a vendor by name, which each target class defines for itself."""
        raise NotImplementedError

    def __getitem__(cls, number: int | str) -> Level:
        return Level.at(cls, number)

    def __and__(cls, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(cls) & other

    def __rand__(cls, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(other) & cls


@node
class Level:
    """One condition on a target: its vendor, and the level it needs. A level means that architecture or newer; an
    `exact` level is one whose features a later architecture does not forward (sm_90a), so only it holds."""

    vendor: Vendor
    number: int | None = None
    exact: bool = False

    @staticmethod
    def at(vendor: Vendor, number: int | str) -> Level:
        """`NV[89]` or `NV["90a"]`: the level of the vendor's catalog the number names, or a refusal that lists them."""
        exact = isinstance(number, str) and number.endswith("a")
        spelled = number.removesuffix("a") if isinstance(number, str) else number
        value = int(spelled) if isinstance(spelled, str) and spelled.isdigit() else spelled
        known = sorted({found for each in vendor.table().values() if (found := each.generation) is not None})
        if not isinstance(value, int) or value not in known:
            raise ValueError(
                f"{vendor.__name__}[{number!r}] names no level of the {vendor.__name__} catalog, whose levels are "
                f"{known or 'none'}. Instead: write one of them, as {vendor.__name__}[{known[-1] if known else 0}]"
            )
        return Level(vendor, value, exact)

    def matches(self, target: Target) -> bool:
        """Whether `target` is of this vendor and meets the level: that architecture or a newer one, or exactly it."""
        if not isinstance(target, self.vendor):
            return False
        if self.number is None:
            return True
        found = target.generation
        if found is None:
            return False
        return found == self.number and target.arch.endswith("a") if self.exact else found >= self.number

    def __str__(self) -> str:
        if self.number is None:
            return self.vendor.__name__
        return f"{self.vendor.__name__}[{str(self.number) + 'a' if self.exact else self.number}]"

    def __or__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(self) | other

    def __ror__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(other) | self

    def __and__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(self) & other

    def __rand__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(other) & self


@node
class Condition:
    """The key of a node of `.on`: a disjunction (`|`) of conjunctions (`&`) of levels. A call takes the node whose
    key holds, and where several do, the most specific."""

    terms: tuple[tuple[Level, ...], ...]

    @staticmethod
    def of(value: Level | Condition | UnionType | Vendor) -> Condition:
        if isinstance(value, Condition):
            return value
        if isinstance(value, Level):
            return Condition(((value,),))
        if isinstance(value, Vendor):
            return Condition(((Level(value),),))
        if isinstance(value, UnionType):  # `Apple | NV`, which Python reads as a union of two classes
            return Condition(tuple(term for member in get_args(value) for term in Condition.of(member).terms))
        raise TypeError(f"{value!r} is no condition: write a vendor (`NV`), a level (`NV[89]`), or `|` and `&` of them")

    def matches(self, target: Target) -> bool:
        return any(all(level.matches(target) for level in term) for term in self.terms)

    def __or__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition(self.terms + Condition.of(other).terms)

    def __ror__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(other) | self

    def __and__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition(tuple((*mine, *theirs) for mine in self.terms for theirs in Condition.of(other).terms))

    def __rand__(self, other: Level | Condition | UnionType | Vendor) -> Condition:
        return Condition.of(other) & self

    def __str__(self) -> str:
        return " | ".join(" & ".join(map(str, term)) for term in self.terms)


@node
class Target(metaclass=Vendor):
    """What a kernel is compiled for.

    `warp_size` is the lockstep width: 32 on NVIDIA, 64 on AMD CDNA, 32 on Apple (read from the pipeline when it is
    not a constant of the architecture), and the number of float32 lanes of a vector register on a CPU.
    """

    vendor: ClassVar[str] = "any"
    dialect: ClassVar[str] = ""
    """The printer dialect that prints this target, by the name its printer registers (`nvvm`, `air`)."""
    # How its threads run together: the schedule's thread and vector rules follow it.
    lanes: ClassVar[Lanes]
    group_name: ClassVar[str] = ""  # its name for a group of lanes, with `Lanes.GROUPS`: warps, wavefronts, SIMD-groups
    # Whether its printer spells a fast row's approximate form, or every fast function is precise math.
    prints_fast_form: ClassVar[bool] = False
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType({})  # operation -> element types it has
    atomic_flushing: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType({})  # native, but it flushes the element
    # Whether a float atomic max or min leaves the sign of its zero unspecified.
    atomic_zero_sign_open: ClassVar[bool] = False
    no_float64: ClassVar[str] = ""  # why a 64-bit float is refused here, when the target has none
    # Whether a general function run as a software sequence here is worth a warning: a CPU runs every one that way.
    software_fallback_warns: ClassVar[bool] = True
    # Whether a block is a loop nest of one thread per tile, as on a CPU: no grid barrier, no thread bound.
    loop_blocks: ClassVar[bool] = False
    # Whether a thread of an `items` loop walks consecutive indices, one run of the count a thread, in place of
    # the grid-stride walk: a CPU runs such a loop in SIMD lanes (0.30 ms against 0.85 ms for 4.2 million f32
    # on an M4 Pro, one thread against every core).
    contiguous_items: ClassVar[bool] = False
    # The most items one thread of an `items` loop takes where the setting `schedule.unroll` names none: the plan
    # shortens the run so that each worker has blocks to take. None for the default of every target.
    unroll: ClassVar[int | None] = None
    # Whether the host and the target share one memory, so an array is shared by default (Apple silicon and CPUs).
    unified_memory: ClassVar[bool] = False
    # Whether an inferred launch lays a two-count `items` loop on the grid, so a thread reads its pair from its
    # coordinates with no `//` and `%`: a GPU divides integers in software.
    grid_items: ClassVar[bool] = False
    # How many consecutive second indices one thread of such a gridded loop walks. A thread that walks one starts for
    # one element, and starting it is then most of its cost.
    item_run: ClassVar[int] = 1
    # Whether a kernel's printf reaches the host here: NVIDIA, AMD and the CPU carry the device printf transport.
    printf: ClassVar[bool] = False
    # The vendor libraries this target runs, by their names in `krn.lib`, and the libraries it prefers per operation
    # (the operation's value, then the candidates in order: a vendor library or `ours`).
    libraries: ClassVar[frozenset[str]] = frozenset()
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.NONE  # the unit this vendor's printer forms a product on
    _wide_store_bytes: ClassVar[int] = 1  # the bytes a lane of an elementwise tile store moves in one access
    # The blocks one launch may hold at once across its rows and chunks, which a long reduction or scan is cut to fill.
    # A planning bound, not a count of the device's multiprocessors: several a multiprocessor on any GPU. 0 where
    # chunking buys nothing (a CPU runs a block as a loop nest, and no other row is measured).
    _resident_blocks: ClassVar[int] = 0

    @property
    def library_workspace_bytes(self) -> int:
        """The workspace a vendor library may take here: 32 MiB unless the vendor documents a smaller default."""
        return 32 << 20

    @property
    def matrix_unit(self) -> MatrixUnit:
        """The matrix unit krn forms a product on, which is NONE on a row that prints no matrix instruction."""
        return self._printed_matrix_unit if self.tensor_core else MatrixUnit.NONE

    @property
    def group_width(self) -> int:
        """The lanes of one group that run in lockstep, as the planned stage reads them: `warp_size` by a name no
        vendor owns."""
        return self.warp_size

    @property
    def wide_store_bytes(self) -> int:
        """The most bytes one lane moves to memory in one access (a vector load or store): the width an elementwise
        tile store is cut to."""
        return self._wide_store_bytes

    @property
    def resident_blocks(self) -> int:
        """The blocks one launch may hold at once across its rows and chunks, 0 where cutting a long axis into chunks
        buys nothing: the count a chunked reduction or scan aims at."""
        return self._resident_blocks

    @property
    def fp64_emulation(self) -> bool:
        """Whether a vendor library emulates float64 multiplies here with its fixed-point scheme."""
        return False

    @property
    def level(self) -> int | None:
        """The number a catalog row's minimum is read against (the sm of an NVIDIA target), or None where no minimum
        applies."""
        return None

    @property
    def generation(self) -> int | None:
        """The number a `Level` of this vendor is read against: the sm of an NVIDIA target, the family of an Apple one,
        and None for a vendor with no levels."""
        return None

    arch: str
    warp_size: int
    shared_bytes: int
    features: frozenset[Feature]
    storage: frozenset[Dtype]
    mma: frozenset[Dtype]
    scaled: frozenset[str] = frozenset()  # block-scaled formats the matrix unit takes with their scales, by format name
    # The operations that flush float32 subnormals here, by the names `compiler.numerics` gives them, with the kind of
    # flush. Empty where IEEE denormals hold, None where the target is unmeasured (then nothing is claimed either way).
    # Excluded from the hash, so a target with a mapping stays hashable.
    denormal_flushes: Mapping[str, Flush] | None = field(default=None, hash=False)
    convert: frozenset[Dtype] = frozenset()  # the narrow floats whose conversion is one instruction here
    opaque: frozenset[Opaque] = frozenset()  # the computes whose rounding a vendor documents only in part, run here
    # The (A, B, accumulator) element pairs a matrix instruction multiplies here, as krn's printers form them.
    # Distinct from `mma`, which precision routing reads as natively multiplied, FMA included.
    tensor_core: frozenset[tuple[Dtype, Dtype, Dtype]] = frozenset()

    def __post_init__(self) -> None:
        if self.warp_size & (self.warp_size - 1):
            raise ValueError(f"{self.arch}: warp_size {self.warp_size} is not a power of two")
        if missing := self.mma - self.storage:
            raise ValueError(f"{self.arch}: mma dtypes {sorted(missing)} are not storage dtypes")
        if Feature.FLOAT64 not in self.features and not self.no_float64:
            raise ValueError(f"{self.arch}: a target without FLOAT64 must name why in no_float64")

    @property
    def name(self) -> str:
        return self.vendor

    @property
    def reduction_warp(self) -> int:
        """The lanes a lane tree folds as one warp in its pinned order: `REDUCTION_WARP`, or the whole warp when the
        target's warp is narrower."""
        return min(self.warp_size, REDUCTION_WARP)

    def has(self, feature: Feature) -> bool:
        return feature in self.features

    def supports(self, element: FloatFormat | IntFormat) -> bool:
        """Can the target hold and convert this element format?"""
        return Dtype.of(element) in self.storage

    def mma_native(self, fmt: Format) -> bool:
        """Does the matrix unit multiply this format natively?

        A scale the unit applies itself (`SWIZZLED`, MX and NVFP4 blocks of 16 or 32) needs a block-scaled instruction
        that takes that very format (`scaled`). A coarse scale (a float32 per 1 x 128 block) is applied to the partial
        sums outside the unit, so the element format alone decides.
        """
        in_unit = fmt.placement is ScalePlacement.SWIZZLED
        return Dtype.of(fmt.elem) in self.mma and (not in_unit or fmt.name in self.scaled)

    @classmethod
    def of(cls, arch: str) -> Self:
        """The target of an architecture name such as `sm_100a`, `gfx942`, `apple_m5`, `spr` or `neon`.

        Called on a vendor class it also checks the vendor: `CPU.of("sm_90a")` raises, and `CPU.of("spr")` is a `CPU`.
        """
        if arch not in (known := registry()):
            raise KeyError(f"unknown target {arch!r}; known: {', '.join(known)}")
        if not isinstance(found := known[arch], cls):
            raise KeyError(f"{arch!r} is a {found.vendor} target, not {cls.vendor}")
        return found

    @classmethod
    def table(cls) -> dict[str, Target]:
        """The architectures of this vendor by name."""
        return {}


def _fmt(*names: Dtype) -> frozenset[Dtype]:
    return frozenset(names)


_CORE = frozenset(
    {
        Feature.SHARED_MEMORY,
        Feature.WARP_SHUFFLE,
        Feature.WARP_VOTE,
        Feature.ATOMICS_64,
        Feature.FLOAT64,
    }
)
_F = Dtype
_AMPERE = _fmt(_F.F64, _F.F32, _F.TF32, _F.F16, _F.BF16, _F.I8, _F.I4)  # F32 means the FMA unit multiplies it
_TURING = _fmt(_F.F64, _F.F32, _F.F16, _F.I8, _F.I4)  # no TF32 or BF16 units, and no FP8 conversion
# F64 and F32 are in this set by the convention of the rows above (the FMA unit), not a tensor core: a matmul route
# must never pick a tensor-core instruction for f32 or f64 on sm_75. The matmul lane confirms that before card proof.
# PACKED_LANES: 16-bit packed operations are native on Turing; the 8-bit SIMD instructions are emulated (judgement).
_ADA = _AMPERE | _fmt(_F.F8E4M3FN, _F.F8E5M2)
_BLACKWELL = _ADA | _fmt(_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
_INTEGER = _fmt(_F.I8, _F.I4)
_RUBIN = _BLACKWELL - _INTEGER  # the PG table's tensor-core inputs for sm_107 are FP64 to FP4, with no integer
_NARROW_FP8 = _fmt(_F.F8E4M3FN, _F.F8E5M2)  # one conversion instruction from sm_89 (PTX 8.1)
_NARROW_FP4 = _fmt(_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)  # `.rn.satfinite` conversions of PTX 9.4, on the rows naming them
# Atomic operations by the names of `frontend.atomic.AtomicOp`: the element types with an instruction on each vendor.
_ATOMIC_INTS = frozenset({"i32", "u32", "i64", "u64"})
_ATOMIC_FLOATS = frozenset({"f32", "f64"})
_GPU_ATOMICS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "add": _ATOMIC_INTS | _ATOMIC_FLOATS,
        "sub": _ATOMIC_INTS | _ATOMIC_FLOATS,  # subtraction is an addition of the negation
        "and": _ATOMIC_INTS,
        "or": _ATOMIC_INTS,
        "xor": _ATOMIC_INTS,
        "exch": _ATOMIC_INTS,
        "inc": frozenset({"u32"}),
        "dec": frozenset({"u32"}),
        "max": _ATOMIC_INTS,
        "min": _ATOMIC_INTS,
        "cas": _ATOMIC_INTS,
    }
)


# The NVIDIA matrix instructions krn's printers form, as (A, B, accumulator, minimum sm). The planner reads a row as a
# claim, so a row is declared only where a printer forms its blocks. The PTX ISA 9.5 warp-level `mma` shape tables name
# more, and each is left out until a printer forms it: f16 into f16 and the sm_75 m16n8k8 rows (no sm_75 target is owned
# to check them), the m8n8k16, m8n8k32 and m8n8k128 integer rows and the tf32 rows (no printer, and no host type holds
# their operands), the sm_89 fp8 m16n8k32 rows and the sm_120a fp6 and fp4 rows. The f64 row is held:
# `_internals/nvvm/dmma.py` prints m8n8k4, but no planner route reaches it until the DMMA probe. The s8 row is printed
# by `_internals/nvvm/imma.py` and waits for the card probe; the planner keeps the fold for integer products. The sparse
# `mma.sp` and the wgmma and tcgen05 families are not listed.
_MMA_PAIRS: tuple[tuple[Dtype, Dtype, Dtype, int], ...] = (
    (_F.F16, _F.F16, _F.F32, 80),  # m16n8k16, printed by `_internals/nvvm/mma.py`
    (_F.BF16, _F.BF16, _F.F32, 80),  # m16n8k16, printed by `_internals/nvvm/mma.py`
    (_F.I8, _F.I8, _F.I32, 80),  # m16n8k32, printed by `_internals/nvvm/imma.py`; the card probe is pending
    (_F.F64, _F.F64, _F.F64, 80),  # m8n8k4, printed by `_internals/nvvm/dmma.py`; held for the DMMA probe
)


# Apple's simdgroup matrix: the pairs both printed by `_internals/nvvm/simdgroup.py` (AIR
# `simdgroup_matrix_8x8_multiply_accumulate` on v64f16 operands into v64f32) and documented by the Metal Shading
# Language specification for `simdgroup_multiply_accumulate`. That overload takes half and float for A, B and C/D from
# Metal 2.3, and bfloat only from Metal 3.1; no bf16 printer exists, so bfloat is not listed. Source: the specification
# PDF, https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (383 pages; read 2026-11-13 through a
# query, which reports section 6.8.2, page 213). The documented combinations with a half accumulator or float operands
# are not listed, because krn prints none of them.
# (F32, F32, F32): Apple's air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32, read 2026-11-13.
# The printer takes that pair only under reproducibility=native, where the unit sums in its own order.
_APPLE_TENSOR_CORE = frozenset({(_F.F16, _F.F16, _F.F32), (_F.F32, _F.F32, _F.F32)})


def _tensor_core(arch: str) -> frozenset[tuple[Dtype, Dtype, Dtype]]:
    """The element pairs `_MMA_PAIRS` gives `arch`: each row from its minimum sm."""
    sm = int(arch.removeprefix("sm_").removesuffix("a"))
    return frozenset((a, b, acc) for a, b, acc, minimum in _MMA_PAIRS if sm >= minimum)


@node
class NV(Target):
    vendor: ClassVar[str] = "nv"
    dialect: ClassVar[str] = "nvvm"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "warps"
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.MMA_16X8X16
    _wide_store_bytes: ClassVar[int] = 16  # ld.global.v4.b32
    _resident_blocks: ClassVar[int] = 2048
    prints_fast_form: ClassVar[bool] = True
    libraries: ClassVar[frozenset[str]] = frozenset({"cublaslt", "cusparse", "cusolver"})
    printf: ClassVar[bool] = True
    # The measured rules are kept beside the rows: the tuner's tie band is 10 percent, and a difference inside it is a
    # tie that the vendor wins. SpMV: cuSPARSE over ours is 1.09 on the RTX 5080, a tie. SpMM with 16 columns: 2.05
    # (ours is faster on 9 of 10 matrices, not on long rows), so ours goes first. The tuner times every cuSPARSE
    # algorithm and both of our kernels on the caller's own matrix either way.
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType(
        {
            "matmul": ("cublaslt", "ours"),
            "cholesky": ("cusolver", "ours"),
            "spmv": ("cusparse", "ours"),
            "spmm": ("ours", "cusparse"),
        }
    )
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = _GPU_ATOMICS
    atomic_flushing: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {"add": frozenset({"f32"}), "sub": frozenset({"f32"})}  # PTX `atom.add.f32` flushes subnormals to zero
    )
    atomic_zero_sign_open: ClassVar[bool] = True  # NVIDIA leaves the sign of a zero a float atomic max returns open

    @property
    def sm(self) -> int:
        """The compute capability as one number: 90 for sm_90a, 120 for sm_120a."""
        return int(self.arch.removeprefix("sm_").removesuffix("a"))

    @property
    def level(self) -> int | None:
        return self.sm

    @property
    def generation(self) -> int | None:
        return self.sm

    @property
    def library_workspace_bytes(self) -> int:
        """cuBLAS documents 4 MiB of workspace below sm_90 and 32 MiB from sm_90 on."""
        return (4 << 20) if self.sm < 90 else 32 << 20

    @property
    def fp64_emulation(self) -> bool:
        """cuBLASLt emulates float64 multiplies with fixed-point arithmetic from Ampere (sm_80) on."""
        return self.sm >= 80

    @classmethod
    def table(cls) -> dict[str, Target]:
        turing = _CORE | {Feature.TENSOR_CORE, Feature.GRID_SYNC, Feature.PACKED_LANES}  # no cp.async before sm_80
        ampere = _CORE | {Feature.TENSOR_CORE, Feature.ASYNC_COPY, Feature.GRID_SYNC, Feature.PACKED_LANES}
        hopper = ampere | {Feature.BULK_COPY, Feature.ASYNC_MMA, Feature.CLUSTERS}
        datacenter = hopper | {Feature.TENSOR_MEMORY, Feature.BLOCK_SCALED_MMA, Feature.FLOAT128}
        consumer = ampere | {Feature.BULK_COPY, Feature.BLOCK_SCALED_MMA, Feature.FLOAT128}
        mx = frozenset({"nvfp4", "mxfp4", "mxfp8"})
        # Each row: its size, features, element types, block-scaled formats and narrow floats it converts in one step.
        rows = {
            "sm_75": (64, turing, _TURING, frozenset(), frozenset()),
            "sm_80": (163, ampere, _AMPERE, frozenset(), frozenset()),
            "sm_86": (99, ampere, _AMPERE, frozenset(), frozenset()),
            "sm_89": (99, ampere, _ADA, frozenset(), _NARROW_FP8),
            "sm_90a": (227, hopper, _ADA, frozenset(), _NARROW_FP8),
            "sm_100a": (227, datacenter, _BLACKWELL, mx, _NARROW_FP8 | _NARROW_FP4),
            # sm_103a keeps fp4 and fp6: tcgen05 `kind::mxf4` and the cvt `.rs` form name it in PTX 9.4. sm_121a (GB10,
            # NVIDIA advertises FP4 for it) stays with consumer Blackwell: the sm_120f family target covers it.
            # Unverified on a card here: check with a PTX compile of the fp4 cvt on a GB10 host when reachable.
            # Its cvt has only the `.rs` form for fp4 and fp6, not the `.rn.satfinite` one, so it converts fp8 alone.
            "sm_103a": (227, datacenter, _BLACKWELL, mx, _NARROW_FP8),
            # The silo card reports CLUSTER_LAUNCH=1, and DSMEM is gated with CLUSTERS.
            "sm_120a": (99, consumer | {Feature.CLUSTERS}, _BLACKWELL, mx, _NARROW_FP8 | _NARROW_FP4),
            "sm_121a": (99, consumer, _BLACKWELL, mx, _NARROW_FP8),
            # Rubin developer preview: PTX ISA 9.4 and CUDA 13.4 name it, and libNVVM 13.5 compiles -arch=compute_107a
            # and compute_107f (trial, 2026-11-12). The 327 KB per block is the PG table's figure, a secondary source.
            "sm_107a": (327, datacenter, _RUBIN, mx, _NARROW_FP8),
        }
        # The computes NVIDIA's documents leave partly open, on every row; wgmma FP8 accumulation is Hopper's alone.
        opaque = frozenset({Opaque.MMA_SYNC, Opaque.CUBLAS_TF32, Opaque.CUBLAS_BF16X9, Opaque.CUBLAS_FP8_FAST})
        # Measured on a card by the NV denormal probe (nv_denormal_probe.py, 2026-11-13): on sm_120a (silo) and sm_89
        # (pedro-cvlab) float32 add, sub, mul, div, fma, sqrt and the float32 conversions hold their subnormals, so the
        # mapping is empty; float16 add, sub, mul, div and fma hold them too, and half sqrt is refused by name. The
        # other
        # rows are not measured, so they claim nothing (None), as the AMD rows do.
        measured_denormals = {"sm_89", "sm_120a"}
        return {
            # Integers load and convert on every NVIDIA row; the matrix unit multiplies only the formats the row lists.
            arch: cls(
                arch,
                32,
                kib * 1024,
                frozenset(features),
                dtypes | _INTEGER,
                dtypes,
                scaled,
                {} if arch in measured_denormals else None,
                convert,
                opaque | ({Opaque.WGMMA_FP8} if arch == "sm_90a" else frozenset()),
                tensor_core=_tensor_core(arch),
            )
            for arch, (kib, features, dtypes, scaled, convert) in rows.items()
        }


@node
class AMD(Target):
    """gfx942 is Sirius' MI300A: wave64, 64 KB of LDS, FNUZ fp8 and no block-scaled MFMA. gfx950 has OCP fp8 and MX.

    Float32 denormals are unmeasured here, so `denormal_flushes` stays None and no denormal claim is made.
    """

    vendor: ClassVar[str] = "amd"
    dialect: ClassVar[str] = "amdgpu"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "wavefronts"
    libraries: ClassVar[frozenset[str]] = frozenset({"hipblaslt"})
    printf: ClassVar[bool] = True
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({"matmul": ("hipblaslt", "ours")})
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = _GPU_ATOMICS

    @classmethod
    def table(cls) -> dict[str, Target]:
        cdna3 = _CORE | {Feature.TENSOR_CORE, Feature.ASYNC_COPY, Feature.GRID_SYNC}
        cdna3_types = _fmt(_F.F64, _F.F32, _F.TF32, _F.F16, _F.BF16, _F.F8E4M3FNUZ, _F.F8E5M2FNUZ, _F.I8)
        fp6_fp4 = (_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
        cdna4_types = _fmt(_F.F64, _F.F32, _F.F16, _F.BF16, _F.F8E4M3FN, _F.F8E5M2, *fp6_fp4, _F.I8)
        return {
            "gfx942": cls("gfx942", 64, 64 * 1024, frozenset(cdna3), cdna3_types, cdna3_types),
            "gfx950": cls(
                "gfx950",
                64,
                160 * 1024,
                frozenset(cdna3 | {Feature.BLOCK_SCALED_MMA}),
                cdna4_types,
                cdna4_types,
                frozenset({"mxfp4", "mxfp8"}),
            ),
        }


# Measured on M4 (apple_m4) by a device probe of each libm name on a float32 subnormal input and on a subnormal
# result: exp, exp2, exp10, pow, recip and ldexp return zero for a subnormal result; log, log2, log10, floor, ceil and
# recip read a subnormal input as zero (log(1e-40) is -inf); ldexp does too for a nonzero exponent (a zero exponent
# keeps it); pow reads a subnormal base or exponent as zero and flushes its result (pow(1e-40, 0.5) is zero), so the
# table names both flags; fma(1e-40, 1e20, 0) is zero and sub(1e-40, 0) is zero, so both flush their inputs;
# sin, cos, tan, tanh and copysign keep the subnormal. Copy
# and convert keep them too (a float32 subnormal converted to f16 is zero on both sides, so only the copy keeps the
# bits). Every apple_m* row shares this set until another chip is measured.
_APPLE_FLUSHES: Mapping[str, Flush] = {
    "add": Flush.INPUT | Flush.OUTPUT,
    "mul": Flush.INPUT | Flush.OUTPUT,
    "div": Flush.INPUT | Flush.OUTPUT,
    "sub": Flush.INPUT | Flush.OUTPUT,
    "fma": Flush.INPUT | Flush.OUTPUT,
    "minimum": Flush.OUTPUT,
    "maximum": Flush.OUTPUT,
    "sqrt": Flush.INPUT,
    "rsqrt": Flush.INPUT,
    "compare": Flush.INPUT,
    "exp": Flush.OUTPUT,
    "exp2": Flush.OUTPUT,
    "exp10": Flush.OUTPUT,
    "pow": Flush.INPUT | Flush.OUTPUT,
    "recip": Flush.INPUT | Flush.OUTPUT,
    "ldexp": Flush.INPUT | Flush.OUTPUT,
    "log": Flush.INPUT,
    "log2": Flush.INPUT,
    "log10": Flush.INPUT,
    "floor": Flush.INPUT,
    "ceil": Flush.INPUT,
    "atan": Flush.INPUT,
    "atan2": Flush.INPUT,
    "sinpi": Flush.INPUT,
    "tanpi": Flush.INPUT,
}


@value
class Apple(Target):
    """All rows have 32 lanes, no fp64, and no full 64-bit atomic set.

    Measured on M4 Pro (Apple9), macOS 27, MSL 3.0 through 4.1: only unsigned 64-bit min/max
    in device memory compile, returning void. No 64-bit load, store, exchange, CAS, fetch operations,
    or threadgroup atomics compile. None of these rows advertises ATOMICS_64.

    Apple10 (M5) adds Metal 4 tensor operations and Neural Accelerators, not yet used by krn.
    Family 11 forward progress is not modeled by these M1 through M5 rows.
    """

    vendor: ClassVar[str] = "apple"
    dialect: ClassVar[str] = "air"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "SIMD-groups"
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.SIMDGROUP_8X8
    _wide_store_bytes: ClassVar[int] = 16
    # measured on an M4 Pro (20 GPU cores), 2026-11-26: a softmax row of 2**20 entries took 1.0 ms at 64, 1.4 at 256,
    # 1.8 at 512 and 4.6 at 2048, since every block of the joining phase folds all the partials
    _resident_blocks: ClassVar[int] = 64
    libraries: ClassVar[frozenset[str]] = frozenset({"mps"})
    # MLX also keeps its own steel kernels over MPS on the GPU, and MPSMatrixDecompositionCholesky is the GPU option
    # for Cholesky, not the default.
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType(
        {"matmul": ("ours", "mps"), "cholesky": ("ours",)}
    )
    prints_fast_form: ClassVar[bool] = True
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {op: _ATOMIC_INTS for op in ("add", "sub", "and", "or", "xor", "exch", "max", "min", "cas")}
    )
    no_float64: ClassVar[str] = "Apple GPUs have no 64-bit floating point"
    unified_memory: ClassVar[bool] = True
    # Measured on the M4 Pro, a float32 copy of 8192 x 8192 over items(n, m): 24 ms with the flat index split by
    # `//` and `%`, in 64 bits or in 32, 3.3 ms with shifts in their place, and 4.4 ms with the pair read from the grid.
    grid_items: ClassVar[bool] = True
    # Measured on the M4 Pro, 2026-11-14, a float32 ReLU written with a run per thread, time and energy of a warm call
    # at 1.5 GB of traffic: 11.5 ms and 226 mJ with a run of 1, 7.7 ms and 135 mJ with 4, 8.9 ms with 8, 9.4 ms with
    # 16 and 10.7 ms with 64 (torch MPS: 6.9 ms and 88 mJ). At 24 MB: 1.10, 0.73, 0.62, 0.60 and 0.88 ms. The run is
    # the best at the large size; a small launch would take 16.
    item_run: ClassVar[int] = 4
    family: int

    @property
    def generation(self) -> int | None:
        return self.family

    @classmethod
    def table(cls) -> dict[str, Target]:
        types = _fmt(_F.F32, _F.F16, _F.BF16, _F.I8)
        features = frozenset(
            (_CORE - {Feature.FLOAT64, Feature.ATOMICS_64}) | {Feature.TENSOR_CORE, Feature.PACKED_LANES}
        )
        return {
            f"apple_m{n}": cls(
                f"apple_m{n}",
                32,
                32 * 1024,
                features,
                types,
                types,
                denormal_flushes=_APPLE_FLUSHES,
                family=family,
                opaque=frozenset({Opaque.SIMDGROUP_MATRIX}),
                tensor_core=_APPLE_TENSOR_CORE,
            )
            for n, family in enumerate((7, 8, 9, 9, 10), 1)
        }


@node
class CPU(Target):
    """A CPU: a block is a loop nest, a warp is a vector of float32 lanes, shared memory is a stack tile."""

    vendor: ClassVar[str] = "cpu"
    dialect: ClassVar[str] = "host"
    lanes: ClassVar[Lanes] = Lanes.SINGLE
    libraries: ClassVar[frozenset[str]] = frozenset({"mkl", "onednn"})
    printf: ClassVar[bool] = True
    software_fallback_warns: ClassVar[bool] = False
    loop_blocks: ClassVar[bool] = True
    contiguous_items: ClassVar[bool] = True
    # Measured on the M4 Pro, `x[i] = fma(x[i], 1.5, 2.0)` over 4.2 million f32: 0.54 ms with 16 items a thread,
    # 0.41 with 64, 0.39 with 256, 0.27 with 1024, 0.16 with 4096 and 0.31 with 16384, which leaves one block.
    # A block of 256 such threads is a million items and a block is what a worker takes, so `exp` of 4.2 million
    # halves took 9.8 ms on a host of 32 cores where it had taken 2.9: the plan shortens the run for the workers.
    unroll: ClassVar[int | None] = 4096
    unified_memory: ClassVar[bool] = True
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {op: _ATOMIC_INTS for op in ("add", "sub", "and", "or", "xor", "exch", "cas")}
    )

    @classmethod
    def table(cls) -> dict[str, Target]:
        # A CPU warp is one lane: a shuffle reads the own value, a vote the own predicate, so the warp features hold
        # trivially (`warp_size` 1).
        base = frozenset(
            {Feature.SHARED_MEMORY, Feature.FLOAT64, Feature.ATOMICS_64, Feature.WARP_SHUFFLE, Feature.WARP_VOTE}
        )
        scalar = _fmt(_F.F64, _F.F32, _F.I8)
        spr = _fmt(_F.F64, _F.F32, _F.F16, _F.BF16, _F.I8)
        # The CPU target keeps denormals: IEEE binary32 and binary64 with no flush-to-zero.
        # Measured on an arm64 host; the x86 rows share its flags.
        return {
            "avx2": cls("avx2", 1, 32 * 1024, base, scalar, _fmt(_F.F32, _F.F64), denormal_flushes={}),
            "avx512": cls("avx512", 1, 32 * 1024, base, scalar, _fmt(_F.F32, _F.F64), denormal_flushes={}),
            "spr": cls(
                "spr",
                1,
                48 * 1024,
                base | {Feature.TENSOR_CORE},
                spr,
                _fmt(_F.F32, _F.F64, _F.F16, _F.BF16, _F.I8),
                denormal_flushes={},
            ),
            "neon": cls("neon", 1, 32 * 1024, base, scalar, _fmt(_F.F32, _F.F64), denormal_flushes={}),
        }


@node
class Intel(Target):
    """An Intel GPU. `xe_lp` is the UHD 770 (Raptor Lake-S GT1): integrated, no matrix unit, and no FP64 except by the
    driver's software fp64, which krn does not enable.

    The DRM probe reports a PCI product id and no architecture string, so `PCI_IDS` maps the id to its row. Other Gen12
    ids join when a host with them is admitted; no row is extrapolated.
    """

    vendor: ClassVar[str] = "intel"
    dialect: ClassVar[str] = "spirv"
    lanes: ClassVar[Lanes] = Lanes.SUBGROUPS
    # The Intel built-ins on 32-bit integers; floats and INC/DEC run a compare-and-swap loop on the bits.
    no_float64: ClassVar[str] = (
        "the UHD 770 has no hardware 64-bit floating point; the driver supplies it in software only under switches krn "
        "does not set"
    )
    PCI_IDS: ClassVar[dict[int, str]] = {0xA780: "xe_lp"}

    @classmethod
    def of_pci(cls, product_id: int) -> Self | None:
        """The row of a PCI product id, or None for an id no row was measured on."""
        return None if (arch := cls.PCI_IDS.get(product_id)) is None else cls.of(arch)

    @classmethod
    def table(cls) -> dict[str, Target]:
        # The subgroup size is chosen per kernel (8, 16 or 32), so 16 is nominal until subgroups are pinned.
        xe_lp = cls("xe_lp", 16, 64 * 1024, frozenset({Feature.SHARED_MEMORY}), _fmt(_F.F32, _F.I8), frozenset())
        return {"xe_lp": xe_lp}


@cache
def registry() -> dict[str, Target]:
    """Every architecture the tables know, by name. Built once."""
    return {arch: target for family in (NV, AMD, Apple, CPU, Intel) for arch, target in family.table().items()}


def all_targets() -> tuple[Target, ...]:
    """Every architecture the tables know: the list to audit a family or a ladder against."""
    return tuple(registry().values())


@cache
def kernel_facts() -> frozenset[str]:
    """The names a kernel body may read through a target: the fields and public properties of each target class.

    A class variable is a vendor's table, not a fact of the capture, so no body reads one."""
    names: set[str] = set()
    for cls in (Target, *Target.__subclasses__()):
        names |= {f.name for f in fields(cls)}
        names |= {name for name, value in vars(cls).items() if isinstance(value, property) and name[0] != "_"}
    return frozenset(names)
