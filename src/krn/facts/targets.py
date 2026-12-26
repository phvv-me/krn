import os
from collections.abc import Mapping
from dataclasses import field, fields
from enum import Flag, StrEnum, auto
from functools import cache
from hashlib import sha256
from itertools import product
from types import MappingProxyType, UnionType
from typing import ClassVar, Self, get_args

from .._internals.dataclass import node, value
from ..quantization import E4M3FN, E8M0, FloatFormat, Format, IntFormat, ScalePlacement, Special
from . import constants


class Flush(Flag):
    """Which float32 subnormals an operation flushes to zero: its operands, its results, or both."""

    INPUT = auto()
    OUTPUT = auto()


class Feature(StrEnum):
    """What a kernel may need from a target. `requires(...)` and `target.has(...)` are checked at capture time.

    ASYNC_MMA names `wgmma` on sm_90a. TENSOR_MEMORY covers `tcgen05` allocation, loads, stores and MMA.
    TENSOR_MEMORY_REDUCTION adds `tcgen05.ld.red`. BLOCK_SCALED_MMA covers scaled `mma.sync` on sm_120a
    and sm_121a and scaled MFMA on gfx950. TENSOR_OPS is the matrix unit in each GPU core of an Apple M5, which
    multiplies whole tiles where they lie in memory (Metal 4's `matmul2d`).
    """

    SHARED_MEMORY = auto()
    WARP_SHUFFLE = auto()
    WARP_VOTE = auto()
    ATOMICS_64 = auto()
    FLOAT64 = auto()
    FLOAT128 = auto()
    TENSOR_CORE = auto()
    ASYNC_COPY = auto()
    BULK_COPY = auto()
    ASYNC_MMA = auto()
    GRID_SYNC = auto()
    TENSOR_MEMORY = auto()
    CLUSTERS = auto()
    BLOCK_SCALED_MMA = auto()
    PACKED_LANES = auto()
    SYSTEM_ATOMICS = auto()
    TENSOR_MEMORY_REDUCTION = auto()
    TENSOR_OPS = auto()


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
    F6E3M2 = auto()
    F6E2M3 = auto()
    F4E2M1 = auto()
    I8 = auto()
    I4 = auto()
    B1 = auto()
    I32 = auto()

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


REDUCTION_WARP = 32


class Opaque(StrEnum):
    """A compute whose rounding or fusion a vendor documents only in part, so `facts.opacity` quotes it for the targets
    that run it. A target lists the ones it runs in its `opaque` field."""

    MMA_SYNC = auto()
    MMA_FP8 = auto()
    WGMMA_FP8 = auto()
    SIMDGROUP_MATRIX = auto()
    CUBLAS_TF32 = auto()
    CUBLAS_BF16X9 = auto()
    CUBLAS_FP8_FAST = auto()


class MatrixUnit(StrEnum):
    """The matrix unit a printer forms a product on. Its shape is the block one product computes (rows, columns,
    depth), which the dot gate reads; NONE has none. Hopper's wgmma has no printer, so sm_90a names mma.sync's block."""

    NONE = auto()
    MMA_16X8X16 = auto()
    SIMDGROUP_8X8 = auto()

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

    GROUPS = auto()
    SUBGROUPS = auto()
    SINGLE = auto()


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
        if isinstance(value, UnionType):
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


type Fact = (
    str
    | int
    | Mapping[str, Flush]
    | frozenset[str]
    | frozenset[Feature]
    | frozenset[Dtype]
    | frozenset[Opaque]
    | frozenset[tuple[Dtype, Dtype, Dtype]]
    | None
)


@value
class ScaledMatrix:
    """A block-scaled matrix instruction, as its vendor writes it.

    text: the instruction up to its operands.
    depth: the k one instruction multiplies.
    scale: the format of a scale.
    scales: the scales one instruction reads for each row of the left operand and each column of the right.
    tensor_memory: whether it is a `tcgen05` multiply, which reads whole tiles of shared memory and accumulates in
        tensor memory, and not a multiply of the fragments a group of lanes holds in registers.
    """

    text: str
    depth: int
    scale: FloatFormat
    scales: int
    tensor_memory: bool = False

    @property
    def run(self) -> int:
        """The k one scale covers."""
        return self.depth // self.scales

    @property
    def code_bits(self) -> int:
        """The bits a code takes where the instruction reads it.

        The eight 32-bit registers of a row of the left block, or the 32 bytes of a row of a shared tile, hold the
        depth, so a code is a byte at 32 of k and one of two in a byte at 64."""
        return 256 // self.depth


@node
class Target(metaclass=Vendor):
    """What a kernel is compiled for."""

    vendor: ClassVar[str] = "any"
    dialect: ClassVar[str] = ""
    """The printer dialect that prints this target, by the name its printer registers (`nvvm`, `air`)."""
    lanes: ClassVar[Lanes]
    group_name: ClassVar[str] = ""
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType({})
    no_float64: ClassVar[str] = ""
    software_fallback_warns: ClassVar[bool] = True
    loop_blocks: ClassVar[bool] = False
    contiguous_items: ClassVar[bool] = False
    unroll: ClassVar[int | None] = None
    grid_items: ClassVar[bool] = False
    item_run: ClassVar[int] = 1
    unit_threads: ClassVar[int] = 1
    """The threads that a compute unit, as its driver counts them, runs at once, where the driver does not say."""
    branch_holds_loads: ClassVar[bool] = False
    """Whether a load inside a branch waits for the branch, so the loads around it cannot leave with it."""
    extends_index: ClassVar[bool] = False
    """Whether a load extends a 32-bit index and scales it by the element itself, so no 64-bit arithmetic is left."""
    load_bytes: ClassVar[int] = 64
    """The bytes that a load of a warp takes of a unit's reads for each place it touches, however few it uses."""
    reads_ahead: ClassVar[int] = 0
    """The trips of a serial loop whose reads a thread sends together, 0 for one trip at a time."""
    sums_warp: ClassVar[bool] = False
    """Whether one instruction adds a value over a warp, where other devices take a round of shuffles a power of two."""
    fills_threads: ClassVar[bool] = False
    """Whether a vector access takes at most each thread's share of a tile, so that it leaves no thread without work."""
    walks_rows: ClassVar[bool] = False
    """Whether a thread that folds a row alone reads it in the order it lies in, a few totals side by side."""
    packs_groups: ClassVar[bool] = False
    """Whether a block of several groups starts sooner than a block for each, so that short rows share one."""
    lone_bytes: ClassVar[int] = 64
    """The longest line that the threads of a block fold faster one each than the lanes of a group fold it together."""
    scan_threads: ClassVar[int] = 128
    """The most threads of a block that scans a row: more lose to their barriers what each walks less."""
    unit_rows: ClassVar[int] = 0
    """The rows in the cache, each read by many others, that a unit folds well with a block each, 0 for any number."""
    printf: ClassVar[bool] = False
    libraries: ClassVar[frozenset[str]] = frozenset()
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.NONE
    _wide_store_bytes: ClassVar[int] = 1
    tensor_alignment: ClassVar[int] = 0
    grid_limits: ClassVar[tuple[int, int, int] | None] = None
    shared_banks: ClassVar[int] = 0
    static_shared_bytes: ClassVar[int | None] = None
    """The most shared memory a kernel declares in its text, where a launch asks for what lies above it."""

    @property
    def library_workspace_bytes(self) -> int:
        """The workspace a vendor library may take here: 32 MiB unless the vendor documents a smaller default."""
        return 32 << 20

    @property
    def paced_bytes(self) -> int | None:
        """The size of a tensor from which lanes that share a fold test each run they read, None for none."""
        return None

    @property
    def pair_bytes(self) -> int:
        """The most bytes a lane reads at once of each tensor that a group folds together, 0 for any."""
        return 0

    @property
    def matrix_unit(self) -> MatrixUnit:
        """The matrix unit krn forms a product on, which is NONE on a row that prints no matrix instruction."""
        return self._printed_matrix_unit if self.tensor_core else MatrixUnit.NONE

    def matrix_depth(self, lhs: Dtype, rhs: Dtype) -> int | None:
        """The depth (k) of the one instruction that multiplies `lhs` by `rhs` into float32.

        The unit's own depth for a pair it multiplies, None where it takes no such pair."""
        shape = self.matrix_unit.shape
        return shape[2] if shape is not None and (lhs, rhs, Dtype.F32) in self.tensor_core else None

    def matrix_instruction(self, lhs: Dtype, rhs: Dtype) -> str | None:
        """The instruction that multiplies `lhs` by `rhs` into float32, as its vendor writes it.

        None where the target writes none of its own or the unit takes no such pair."""
        return None

    def matrix_scalings(self, lhs: Dtype, rhs: Dtype) -> tuple[ScaledMatrix, ...]:
        """Every block-scaled instruction that multiplies `lhs` by `rhs` into float32."""
        return ()

    def matrix_scaled(self, lhs: Dtype, rhs: Dtype, scale: FloatFormat, run: int) -> ScaledMatrix | None:
        """The instruction that multiplies `lhs` by `rhs` into float32 with a `scale` for each run of `run` of k: the
        deepest where several depths take that scale and run, which a product takes when that depth divides its k.

        None where the unit has none for that scale format and run."""
        forms = (form for form in self.matrix_scalings(lhs, rhs) if (form.scale, form.run) == (scale, run))
        return max(forms, key=lambda form: form.depth, default=None)

    @property
    def bytes_ldmatrix(self) -> bool:
        """Whether the unit's right operand of bytes is loaded transposed from shared memory.

        It is loaded 16 columns at a time."""
        return False

    @property
    def group_width(self) -> int:
        """The lanes of one group that run in lockstep, as the planned stage reads them.

        It is `warp_size` by a name no vendor owns."""
        return self.warp_size

    def rules(self, operation: str) -> str:
        """The architecture whose measured schedule rules `operation` follows here.

        It is this one, or the relative its adoption screen kept where nobody tuned its own."""
        return constants.ADOPTED.get(operation, {}).get(self.arch, self.arch)

    def measured[R](self, operation: str, rows: Mapping[str, R]) -> R | None:
        """This architecture's row of a measured table, else the row of the relative `operation` follows.

        What was measured on the device itself overrides what it adopted."""
        return rows.get(self.arch, rows.get(self.rules(operation)))

    def adoption(self, operation: str) -> tuple[tuple[str, str], ...]:
        """The decision parameter that names the relative whose rules `operation` follows here.

        It is empty where the architecture follows its own, so a tuned one keeps its schedule IDs."""
        rules = self.rules(operation)
        return () if rules == self.arch else (("adopted_rules", rules),)

    @property
    def wide_store_bytes(self) -> int:
        """The most bytes one lane moves to memory in one access (a vector load or store): the width an elementwise
        tile store is cut to."""
        return self._wide_store_bytes

    @property
    def units(self) -> int:
        """The compute units that run the blocks of a launch, by the threads that each of them holds."""
        return max(1, self.thread_slots // self.unit_threads)

    def lone_values(self, nbytes: int) -> int:
        """The values of `nbytes` each in the longest line that a thread folds alone (`lone_bytes`)."""
        return self.lone_bytes // nbytes

    def held(self, threads: int) -> int:
        """The blocks of `threads` that the device runs at once, by its thread slots.

        A CPU's worker runs the threads of a block one after another."""
        return self.thread_slots if self.lanes is Lanes.SINGLE else self.thread_slots // threads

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
    scaled: frozenset[str] = frozenset()
    denormal_flushes: Mapping[str, Flush] | None = field(default=None, hash=False)
    convert: frozenset[Dtype] = frozenset()
    opaque: frozenset[Opaque] = frozenset()
    tensor_core: frozenset[tuple[Dtype, Dtype, Dtype]] = frozenset()
    tensor_ops: frozenset[tuple[Dtype, Dtype, Dtype]] = frozenset()
    thread_slots: int = 0
    """The threads the device runs at once: a common card's here, and a device's own once its driver answered.

    What a launch gives a thread, and how a long row is cut, follow from it (`compiler.plan`, `il.size`)."""

    @staticmethod
    def _canonical(fact: Fact) -> str | int | list[str] | None:
        """A field of a target as text that is the same in every process: a set or a table as its sorted entries."""
        match fact:
            case Mapping():
                return sorted(map(repr, fact.items()))
            case frozenset():
                return sorted(map(repr, fact))
            case _:
                return fact

    @property
    def _facts(self) -> dict[str, Fact]:
        """Every field of this target by name."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def __post_init__(self) -> None:
        if self.warp_size & (self.warp_size - 1):
            raise ValueError(f"{self.arch}: warp_size {self.warp_size} is not a power of two")
        if missing := self.mma - self.storage:
            raise ValueError(f"{self.arch}: mma dtypes {sorted(missing)} are not storage dtypes")
        if Feature.FLOAT64 not in self.features and not self.no_float64:
            raise ValueError(f"{self.arch}: a target without FLOAT64 must name why in no_float64")

    @property
    def fingerprint(self) -> str:
        """A digest of every fact of this target, the same in every process.

        A cache key holds it to tell a target a driver refined from the row it came from."""
        facts = {name: self._canonical(fact) for name, fact in self._facts.items()}
        return sha256(f"{type(self).__name__}{facts}".encode()).hexdigest()

    @property
    def name(self) -> str:
        return self.vendor

    @property
    def reduction_warp(self) -> int:
        """The lanes a lane tree folds as one warp in its pinned order: `REDUCTION_WARP`, or the whole warp when the
        target's warp is narrower."""
        return min(self.warp_size, REDUCTION_WARP)

    def block_lanes(self, most: int) -> int:
        """The threads of a block whose lanes split a run of values, at most `most`: one where threads run singly
        (`Lanes.SINGLE`, a CPU), since such a target runs a block's threads one after another, each a frame a barrier
        suspends."""
        return 1 if self.lanes is Lanes.SINGLE else most

    def has(self, feature: Feature) -> bool:
        return feature in self.features

    def mma_native(self, fmt: Format) -> bool:
        """Does the matrix unit multiply this format natively?"""
        in_unit = fmt.placement is ScalePlacement.SWIZZLED
        return Dtype.of(fmt.elem) in self.mma and (not in_unit or fmt.name in self.scaled)

    def refined(
        self,
        features: Mapping[Feature, bool],
        *,
        shared_bytes: int | None = None,
        warp_size: int | None = None,
        thread_slots: int | None = None,
    ) -> Target:
        """This row corrected by what a driver answered about one device, of the same vendor class.

        features: each feature the driver answered replaces the row's claim; one it did not answer keeps it.
        shared_bytes: the most shared memory a block may take, the opt-in size where the driver has one.
        warp_size: the lanes that run in lockstep.
        thread_slots: the threads the device runs at once.
        A size the driver left out or reported as zero keeps the row's, and a driver that agrees with the row gives a
        target equal to it."""
        held = self.features.difference(features) | {feature for feature, answer in features.items() if answer}
        return self.__replace__(
            features=held,
            shared_bytes=shared_bytes or self.shared_bytes,
            warp_size=warp_size or self.warp_size,
            thread_slots=thread_slots or self.thread_slots,
        )

    @classmethod
    def of(cls, arch: str) -> Self:
        """The target of an architecture name such as `sm_100a`, `gfx942`, `apple_m5`, `spr` or `neon`."""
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
_AMPERE = _fmt(_F.F64, _F.F32, _F.TF32, _F.F16, _F.BF16, _F.I8, _F.I4)
_TURING = _fmt(_F.F64, _F.F32, _F.F16, _F.I8, _F.I4)
_ADA = _AMPERE | _fmt(_F.F8E4M3FN, _F.F8E5M2)
_BLACKWELL = _ADA | _fmt(_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
_INTEGER = _fmt(_F.I8, _F.I4)
_RUBIN = _BLACKWELL - _INTEGER
_NARROW_FP8 = _fmt(_F.F8E4M3FN, _F.F8E5M2)
_NARROW_FP4 = _fmt(_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
_ATOMIC_INTS = frozenset({"i32", "u32", "i64", "u64"})
_ATOMIC_FLOATS = frozenset({"f32", "f64"})
_XE2_HPG_SPIRV = frozenset(
    {
        "SPV_EXT_optnone",
        "SPV_EXT_shader_atomic_float_add",
        "SPV_EXT_shader_atomic_float_min_max",
        "SPV_INTEL_2d_block_io",
        "SPV_INTEL_bfloat16_conversion",
        "SPV_INTEL_cache_controls",
        "SPV_INTEL_fp_fast_math_mode",
        "SPV_INTEL_global_variable_host_access",
        "SPV_INTEL_inline_assembly",
        "SPV_INTEL_long_composites",
        "SPV_INTEL_maximum_registers",
        "SPV_INTEL_predicated_io",
        "SPV_INTEL_split_barrier",
        "SPV_INTEL_subgroup_buffer_prefetch",
        "SPV_INTEL_subgroup_matrix_multiply_accumulate",
        "SPV_INTEL_subgroups",
        "SPV_INTEL_tensor_float32_conversion",
        "SPV_INTEL_unstructured_loop_controls",
        "SPV_KHR_bit_instructions",
        "SPV_KHR_expect_assume",
        "SPV_KHR_integer_dot_product",
        "SPV_KHR_linkonce_odr",
        "SPV_KHR_no_integer_wrap_decoration",
        "SPV_KHR_non_semantic_info",
        "SPV_KHR_shader_clock",
        "SPV_KHR_subgroup_rotate",
    }
)
_GPU_ATOMICS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "add": _ATOMIC_INTS | _ATOMIC_FLOATS,
        "sub": _ATOMIC_INTS | _ATOMIC_FLOATS,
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


_MMA_PAIRS: tuple[tuple[Dtype, Dtype, Dtype, int], ...] = (
    (_F.F16, _F.F16, _F.F32, 80),
    (_F.BF16, _F.BF16, _F.F32, 80),
    (_F.I8, _F.I8, _F.I32, 80),
    (_F.F64, _F.F64, _F.F64, 80),
)


_APPLE_TENSOR_CORE = frozenset({(_F.F16, _F.F16, _F.F32), (_F.BF16, _F.BF16, _F.F32), (_F.F32, _F.F32, _F.F32)})
_APPLE_TENSOR_OPS = frozenset(
    {(_F.F16, _F.F16, _F.F32), (_F.BF16, _F.BF16, _F.F32), (_F.I8, _F.I8, _F.I32)},
)
_FP8 = (_F.F8E4M3FN, _F.F8E5M2)
_F8F6F4 = (*_FP8, _F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
_F8F6F4_ARCHS = frozenset({"sm_120a", "sm_121a"})
_FP8_DEPTH = 32
_PTX_SCALES = {E8M0: "ue8m0", E4M3FN: "ue4m3"}
_FP8_OPAQUE = {"sm_89": frozenset({Opaque.MMA_FP8}), "sm_90a": frozenset({Opaque.WGMMA_FP8})}
_PTX_TYPES = {
    _F.F16: "f16",
    _F.BF16: "bf16",
    _F.F8E4M3FN: "e4m3",
    _F.F8E5M2: "e5m2",
    _F.F6E3M2: "e3m2",
    _F.F6E2M3: "e2m3",
    _F.F4E2M1: "e2m1",
}


def _tensor_core(arch: str) -> frozenset[tuple[Dtype, Dtype, Dtype]]:
    """The element pairs the matrix unit of `arch` multiplies.

    The pairs `_MMA_PAIRS` gives, each row from its minimum sm, and the narrow floats the matrix instructions take as
    they are: e4m3 and e5m2 in any pairing from sm_89 (`mma.sync m16n8k32`), and every pairing of those with e3m2,
    e2m3 and e2m1 on the consumer Blackwells (`kind::f8f6f4`)."""
    sm = int(arch.removeprefix("sm_").removesuffix("a"))
    pairs = {(a, b, acc) for a, b, acc, minimum in _MMA_PAIRS if sm >= minimum}
    narrow = _F8F6F4 if arch in _F8F6F4_ARCHS else _FP8 if sm >= 89 else ()
    return frozenset(pairs | {(a, b, _F.F32) for a, b in product(narrow, repeat=2)})


@node
class NV(Target):
    vendor: ClassVar[str] = "nv"
    dialect: ClassVar[str] = "nvvm"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "warps"
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.MMA_16X8X16
    _wide_store_bytes: ClassVar[int] = 16
    packs_groups: ClassVar[bool] = True
    unit_threads: ClassVar[int] = 48 * 32
    tensor_alignment: ClassVar[int] = 16
    grid_limits: ClassVar[tuple[int, int, int] | None] = (2**31 - 1, 65535, 65535)
    shared_banks: ClassVar[int] = 32
    static_shared_bytes: ClassVar[int | None] = 48 * 1024
    libraries: ClassVar[frozenset[str]] = frozenset({"cublaslt", "cusparse"})
    printf: ClassVar[bool] = True
    library_preference: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType(
        {
            "matmul": ("cublaslt", "ours"),
            "spmv": ("cusparse", "ours"),
            "spmm": ("ours", "cusparse"),
        }
    )
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = _GPU_ATOMICS
    thread_slots: int = 84 * 1536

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
    def f8f6f4(self) -> bool:
        """Whether `mma.sync` takes every pairing of e4m3, e5m2, e3m2, e2m3 and e2m1 (`kind::f8f6f4`), as the consumer
        Blackwells do, rather than e4m3 and e5m2 alone, as every card from sm_89 does."""
        return self.arch in _F8F6F4_ARCHS

    @property
    def bytes_ldmatrix(self) -> bool:
        """`ldmatrix.m16n16.trans.b8` arrives with `kind::f8f6f4`, on the consumer Blackwells."""
        return self.f8f6f4

    def matrix_depth(self, lhs: Dtype, rhs: Dtype) -> int | None:
        """A pair of narrow floats takes `mma.sync m16n8k32`.

        That is 32 of k an instruction, where the halves take 16."""
        depth = super().matrix_depth(lhs, rhs)
        return _FP8_DEPTH if depth is not None and lhs in _F8F6F4 and rhs in _F8F6F4 else depth

    def matrix_instruction(self, lhs: Dtype, rhs: Dtype) -> str | None:
        """The PTX `mma.sync` of the pair.

        A Blackwell consumer multiplies a pair with a byte of e4m3 or e5m2 in the block-scaled form at twice the rate of
        `kind::f8f6f4` (485 and 244 TFLOPS of raw instructions on the RTX 5080, every such pairing), so a product of
        unscaled codes takes it with both scales 1 (ue8m0 127), which gives the same exact products; a pair of 6 and
        4-bit codes runs at 244 in either, and takes the plain form."""
        if (depth := self.matrix_depth(lhs, rhs)) is None:
            return None
        if depth == _FP8_DEPTH and self.f8f6f4 and (lhs in _FP8 or rhs in _FP8):
            return self._block_scaled("mxf8f6f4", depth, lhs, rhs, E8M0, 1).text
        kind = ".kind::f8f6f4" if depth == _FP8_DEPTH and self.f8f6f4 else ""
        return f"mma.sync.aligned.m16n8k{depth}.row.col{kind}.f32.{_PTX_TYPES[lhs]}.{_PTX_TYPES[rhs]}.f32"

    def matrix_scalings(self, lhs: Dtype, rhs: Dtype) -> tuple[ScaledMatrix, ...]:
        """The Blackwells scale any pairing of the narrow floats, inside `mma.sync` or `tcgen05.mma`.

        The consumer chips scale inside `mma.sync`, and the chips with tensor memory inside `tcgen05.mma`. One e8m0
        scales each run of 32 of k of codes held one a byte (`kind::mxf8f6f4`, `scale_vec::1X`). A pair of e2m1 also
        takes one e4m3 for each run of 16, which is NVFP4: four scales an instruction of 64 of k, which reads the
        codes two a byte (`kind::mxf4nvf4`, `scale_vec::4X`). Both units also multiply 64 of k of e2m1 with an
        e8m0 for each run of 32, which is MXFP4 (`kind::mxf4`, `scale_vec::2X`)."""
        if lhs not in _F8F6F4 or rhs not in _F8F6F4 or not (self.f8f6f4 or self.has(Feature.TENSOR_MEMORY)):
            return ()
        form = self._block_scaled if self.f8f6f4 else self._tensor_scaled
        forms = [form("mxf8f6f4", _FP8_DEPTH, lhs, rhs, E8M0, 1)]
        if lhs == rhs == _F.F4E2M1:
            forms.append(form("mxf4", 2 * _FP8_DEPTH, lhs, rhs, E8M0, 2))
            forms.append(form("mxf4nvf4", 2 * _FP8_DEPTH, lhs, rhs, E4M3FN, 4))
        return tuple(forms)

    @staticmethod
    def _tensor_scaled(kind: str, depth: int, lhs: Dtype, rhs: Dtype, scale: FloatFormat, scales: int) -> ScaledMatrix:
        """The `tcgen05.mma` of `kind` that takes `depth` of k and `scales` scales of `scale` a row.

        Its text is `tcgen05.mma ... kind::<kind>.block_scale.scale_vec::<scales>X`: the types of its tiles are in its
        instruction descriptor, so `lhs` and `rhs` name nothing here."""
        text = f"tcgen05.mma.cta_group::1.kind::{kind}.block_scale.scale_vec::{scales}X"
        return ScaledMatrix(text=text, depth=depth, scale=scale, scales=scales, tensor_memory=True)

    @staticmethod
    def _block_scaled(kind: str, depth: int, lhs: Dtype, rhs: Dtype, scale: FloatFormat, scales: int) -> ScaledMatrix:
        """`mma.sync ... kind::<kind>.block_scale.scale_vec::<scales>X` of `depth` of k, with scales of `scale`."""
        text = (
            f"mma.sync.aligned.m16n8k{depth}.row.col.kind::{kind}.block_scale.scale_vec::{scales}X.f32."
            f"{_PTX_TYPES[lhs]}.{_PTX_TYPES[rhs]}.f32.{_PTX_SCALES[scale]}"
        )
        return ScaledMatrix(text=text, depth=depth, scale=scale, scales=scales)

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
        turing = _CORE | {Feature.TENSOR_CORE, Feature.GRID_SYNC, Feature.PACKED_LANES}
        ampere = _CORE | {Feature.TENSOR_CORE, Feature.ASYNC_COPY, Feature.GRID_SYNC, Feature.PACKED_LANES}
        hopper = ampere | {Feature.BULK_COPY, Feature.ASYNC_MMA, Feature.CLUSTERS}
        datacenter = ampere | {Feature.BULK_COPY, Feature.CLUSTERS, Feature.TENSOR_MEMORY, Feature.FLOAT128}
        consumer = ampere | {Feature.BULK_COPY, Feature.BLOCK_SCALED_MMA, Feature.FLOAT128, Feature.CLUSTERS}
        mx = frozenset({"nvfp4", "mxfp4", "mxfp8"})
        consumer_mx = mx | {"mxfp6"}
        rows = {
            "sm_75": (64, turing, _TURING, frozenset(), frozenset()),
            "sm_80": (163, ampere, _AMPERE, frozenset(), frozenset()),
            "sm_86": (99, ampere, _AMPERE, frozenset(), frozenset()),
            "sm_89": (99, ampere, _ADA, frozenset(), _NARROW_FP8),
            "sm_90a": (227, hopper, _ADA, frozenset(), _NARROW_FP8),
            "sm_100a": (227, datacenter, _BLACKWELL, mx, _NARROW_FP8 | _NARROW_FP4),
            "sm_103a": (227, datacenter | {Feature.TENSOR_MEMORY_REDUCTION}, _BLACKWELL, mx, _NARROW_FP8),
            "sm_110a": (227, datacenter | {Feature.TENSOR_MEMORY_REDUCTION}, _BLACKWELL, mx, _NARROW_FP8 | _NARROW_FP4),
            "sm_120a": (99, consumer, _BLACKWELL, consumer_mx, _NARROW_FP8 | _NARROW_FP4),
            "sm_121a": (99, consumer, _BLACKWELL, consumer_mx, _NARROW_FP8),
            "sm_107a": (327, datacenter, _RUBIN, mx, _NARROW_FP8),
        }
        opaque = frozenset({Opaque.MMA_SYNC, Opaque.CUBLAS_TF32, Opaque.CUBLAS_BF16X9, Opaque.CUBLAS_FP8_FAST})
        measured_denormals = {"sm_86", "sm_89", "sm_90a", "sm_110a", "sm_120a", "sm_121a"}
        return {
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
                opaque | _FP8_OPAQUE.get(arch, frozenset()),
                tensor_core=_tensor_core(arch),
            )
            for arch, (kib, features, dtypes, scaled, convert) in rows.items()
        }


@node
class AMD(Target):
    """gfx942 is Sirius' MI300A: wave64, 64 KB of LDS, FNUZ fp8 and no block-scaled MFMA. gfx950 has OCP fp8 and MX.
    gfx1201 is the Radeon AI PRO R9700 (RDNA 4): wave32, 64 KiB of LDS a group, native f64, OCP fp8 storage. Its WMMA
    unit has no printed product yet, so its row lists no matrix unit. No AMD target prints `printf`: HIP's printf is a
    hostcall service that no backend of krn reads."""

    vendor: ClassVar[str] = "amd"
    dialect: ClassVar[str] = "amdgpu"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "wavefronts"
    unit_threads: ClassVar[int] = 2048
    branch_holds_loads: ClassVar[bool] = True
    _wide_store_bytes: ClassVar[int] = 64
    lone_bytes: ClassVar[int] = 512
    shared_banks: ClassVar[int] = 32
    tensor_alignment: ClassVar[int] = 16
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {**_GPU_ATOMICS, **dict.fromkeys(("max", "min"), _ATOMIC_INTS | _ATOMIC_FLOATS)}
    )
    thread_slots: int = 32 * 2048

    @classmethod
    def table(cls) -> dict[str, Target]:
        cdna3 = _CORE | {Feature.TENSOR_CORE, Feature.ASYNC_COPY, Feature.GRID_SYNC}
        cdna3_types = _fmt(_F.F64, _F.F32, _F.TF32, _F.F16, _F.BF16, _F.F8E4M3FNUZ, _F.F8E5M2FNUZ, _F.I8)
        fp6_fp4 = (_F.F6E3M2, _F.F6E2M3, _F.F4E2M1)
        cdna4_types = _fmt(_F.F64, _F.F32, _F.F16, _F.BF16, _F.F8E4M3FN, _F.F8E5M2, *fp6_fp4, _F.I8)
        rdna4_types = _fmt(_F.F64, _F.F32, _F.F16, _F.BF16, _F.F8E4M3FN, _F.F8E5M2, _F.I8, _F.I4)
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
            "gfx1201": cls("gfx1201", 32, 64 * 1024, _CORE, rdna4_types, frozenset(), denormal_flushes={}),
        }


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
    """All rows have 32 lanes, no fp64, and no full 64-bit atomic set. A core runs 96 SIMD-groups at once.

    A thread moves 32 bytes in one access, or its share of the tile where that is less. The memory of an M5 Ultra stays
    at a third of its speed while the CPU idles and each thread asks for 16 bytes: normalizing 6,400 f16 rows of 262,144
    took 23 to 32 ms, and 12 with 32. An access past the share leaves threads without work: tanh of a million f16 values
    in blocks of 1,024 over 256 threads took 11.4 us with 32 bytes, 6.3 with 16 and 4.7 with the share, 8
    (2026-12-24)."""

    vendor: ClassVar[str] = "apple"
    dialect: ClassVar[str] = "air"
    lanes: ClassVar[Lanes] = Lanes.GROUPS
    group_name: ClassVar[str] = "SIMD-groups"
    _printed_matrix_unit: ClassVar[MatrixUnit] = MatrixUnit.SIMDGROUP_8X8
    _wide_store_bytes: ClassVar[int] = 32
    unit_threads: ClassVar[int] = 3072
    libraries: ClassVar[frozenset[str]] = frozenset({"mps", "mpsgraph", "npu"})
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {op: _ATOMIC_INTS for op in ("and", "or", "xor", "exch", "max", "min", "cas")}
        | {op: _ATOMIC_INTS | {"f32"} for op in ("add", "sub")}
    )
    no_float64: ClassVar[str] = "Apple GPUs have no 64-bit floating point"
    grid_items: ClassVar[bool] = True
    item_run: ClassVar[int] = 4
    branch_holds_loads: ClassVar[bool] = True
    extends_index: ClassVar[bool] = True
    packs_groups: ClassVar[bool] = True
    load_bytes: ClassVar[int] = 32
    reads_ahead: ClassVar[int] = 16
    sums_warp: ClassVar[bool] = True
    fills_threads: ClassVar[bool] = True
    walks_rows: ClassVar[bool] = True
    unit_rows: ClassVar[int] = 64
    thread_slots: int = 20 * 3072
    family: int

    @property
    def generation(self) -> int | None:
        return self.family

    @property
    def paced_bytes(self) -> int | None:
        """96 MiB on an M5, the system cache of an M5 Ultra.

        Loads from memory with nothing between them keep its memory queue full, and macOS, which reads that as a stalled
        GPU, drops the clock to 338 MHz and the memory's with it: a sum of 400 MB ran at 350 GB/s, and at 750 to 1,230
        with a test before each load. The test costs a sum of 75 MB, which the cache holds, more than half its 2,150
        GB/s, and an M4 Pro sums at its memory's 260 GB/s without one (2026-12-22)."""
        return 96 << 20 if self.family >= 10 else None

    @property
    def pair_bytes(self) -> int:
        """4 before the M5: the products of 3,000 rows of 300 singles and a vector took an M4 Pro 4.7 us so, and 10.1 by
        16 bytes. An M5 Ultra takes as long either way up to 60 MB, and larger tensors are not timed (2026-12-25)."""
        return 4 if self.family < 10 else 0

    def lone_values(self, nbytes: int) -> int:
        """64 of any size, measured on an M4 Pro.

        It scored 300 queries over 512 keys of 64 values as fast either way in f16 and in f32, and keys of 128 1.6 times
        slower by threads (2026-12-25)."""
        return 64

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
                features | ({Feature.TENSOR_OPS} if family >= 10 else frozenset()),
                types,
                types,
                denormal_flushes=_APPLE_FLUSHES,
                family=family,
                opaque=frozenset({Opaque.SIMDGROUP_MATRIX}),
                tensor_core=_APPLE_TENSOR_CORE,
                tensor_ops=_APPLE_TENSOR_OPS if family >= 10 else frozenset(),
            )
            for n, family in enumerate((7, 8, 9, 9, 10), 1)
        }


@node
class CPU(Target):
    """A CPU: a block is a loop nest, a warp is a vector of float32 lanes, shared memory is a stack tile."""

    vendor: ClassVar[str] = "cpu"
    dialect: ClassVar[str] = "host"
    lanes: ClassVar[Lanes] = Lanes.SINGLE
    printf: ClassVar[bool] = True
    software_fallback_warns: ClassVar[bool] = False
    loop_blocks: ClassVar[bool] = True
    contiguous_items: ClassVar[bool] = True
    unroll: ClassVar[int | None] = 4096
    workers: ClassVar[int] = os.process_cpu_count() or 1
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {op: _ATOMIC_INTS for op in ("add", "sub", "and", "or", "xor", "exch", "cas")}
    )
    thread_slots: int = workers

    @classmethod
    def table(cls) -> dict[str, Target]:
        base = frozenset(
            {Feature.SHARED_MEMORY, Feature.FLOAT64, Feature.ATOMICS_64, Feature.WARP_SHUFFLE, Feature.WARP_VOTE}
        )
        scalar = _fmt(_F.F64, _F.F32, _F.I8)
        spr = _fmt(_F.F64, _F.F32, _F.F16, _F.BF16, _F.I8)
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
    """An Intel GPU, named by its Xe architecture, and its level is the major of the IP version its driver reports
    (`Intel[20]`).

    `xe_lp` is the UHD 770 (Raptor Lake-S GT1, IP 12): integrated, no matrix unit, and no FP64 except by the driver's
    software fp64, which krn does not enable. `xe2_hpg` is Battlemage (IP 20.1 and 20.2), as Level Zero reported it on
    the Arc Pro B70 (8086:e223) on December 10, 2026: 16 lanes a sub-group (32 on request), 128 KiB of shared local
    memory a group, FP64 and 64-bit atomics in hardware, and float atomic add and min/max on f32 and f64. Its XMX unit
    is reached through `SPV_INTEL_subgroup_matrix_multiply_accumulate` (an fp16 `dpas.8x8` ran there), which krn prints
    no product on yet, so the row lists no matrix unit; bf16 is left out, since a `bfloat` value needs
    `SPV_KHR_bfloat16`, which the driver does not take. Each of its cores holds 8 vector engines, each of 8 hardware
    threads of 16 lanes."""

    vendor: ClassVar[str] = "intel"
    dialect: ClassVar[str] = "spirv"
    lanes: ClassVar[Lanes] = Lanes.SUBGROUPS
    group_name: ClassVar[str] = "sub-groups"
    unit_threads: ClassVar[int] = 8 * 8 * 16
    extends_index: ClassVar[bool] = True
    _wide_store_bytes: ClassVar[int] = 32
    lone_bytes: ClassVar[int] = 256
    scan_threads: ClassVar[int] = 16
    """One group: 1,000 running sums of 1,000 singles took an Arc B70 9 us so and 16 by eight groups (2026-12-25)."""
    tensor_alignment: ClassVar[int] = 16
    no_float64: ClassVar[str] = (
        "the UHD 770 has no hardware 64-bit floating point; the driver supplies it in software only under switches krn "
        "does not set"
    )
    atomic_native: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType(
        {op: kinds for op, kinds in _GPU_ATOMICS.items() if op not in ("inc", "dec")}
    )
    PCI_IDS: ClassVar[dict[int, str]] = {0xA780: "xe_lp", 0xE223: "xe2_hpg"}
    IP_VERSIONS: ClassVar[dict[tuple[int, int], str]] = {(20, 1): "xe2_hpg", (20, 2): "xe2_hpg"}
    thread_slots: int = 256 * 8 * 16
    ip: int = 0
    spirv_extensions: frozenset[str] = frozenset()

    @property
    def generation(self) -> int | None:
        return self.ip

    @classmethod
    def of_pci(cls, product_id: int) -> Self | None:
        """The row of a PCI product id, or None for an id no row was measured on."""
        return None if (arch := cls.PCI_IDS.get(product_id)) is None else cls.of(arch)

    @classmethod
    def table(cls) -> dict[str, Target]:
        xe_lp = cls("xe_lp", 16, 64 * 1024, frozenset({Feature.SHARED_MEMORY}), _fmt(_F.F32, _F.I8), frozenset(), ip=12)
        xe2_hpg = cls(
            "xe2_hpg",
            16,
            128 * 1024,
            frozenset(
                {Feature.SHARED_MEMORY, Feature.WARP_SHUFFLE, Feature.WARP_VOTE, Feature.ATOMICS_64, Feature.FLOAT64}
            ),
            _fmt(_F.F64, _F.F32, _F.F16, _F.I8),
            frozenset(),
            denormal_flushes={},
            ip=20,
            spirv_extensions=_XE2_HPG_SPIRV,
        )
        return {"xe_lp": xe_lp, "xe2_hpg": xe2_hpg}


@cache
def registry() -> dict[str, Target]:
    """Every architecture the tables know, by name. Built once."""
    return {arch: target for family in (NV, AMD, Apple, CPU, Intel) for arch, target in family.table().items()}


def all_targets() -> tuple[Target, ...]:
    """Every architecture the tables know: the list to audit a family or a ladder against."""
    return tuple(registry().values())


@cache
def kernel_facts() -> frozenset[str]:
    """The names a kernel body may read through a target: the fields and public properties of each target class."""
    names: set[str] = set()
    for cls in (Target, *Target.__subclasses__()):
        names |= {f.name for f in fields(cls)}
        names |= {name for name, value in vars(cls).items() if isinstance(value, property) and name[0] != "_"}
    return frozenset(names)
