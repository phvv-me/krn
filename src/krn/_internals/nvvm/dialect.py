from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

from ...compiler.dtypes import F16, F32, I64, U16, U64, Dtype
from ...compiler.matrix import MATRIX_DTYPES
from ...errors import Span, TargetError
from ...facts.catalog import HOST_LIBM, METAL_LIBM
from ...facts.targets import NV, Target, all_targets
from ...facts.targets import Dtype as Token
from ..jit import exports, host
from .llvm_type import TARGET as SHARED_TARGET

if TYPE_CHECKING:
    from .function import Function

NVVM_TARGET = "cuda-python (NVVM IR)"
NVVM_TRIPLE = "nvptx64-nvidia-cuda"
NVVM_DATALAYOUT = (
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
)
AIR_TRIPLE = "air64_v29-apple-macosx27.0.1"
AIR_DATALAYOUT = (
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32"
    "-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
)
AIR_VERSION = (2, 9, 0)
METAL_VERSION = (4, 1, 0)
AIR_LIMITS = (
    ("air.max_device_buffers", 31),
    ("air.max_constant_buffers", 31),
    ("air.max_threadgroup_buffers", 31),
    ("air.max_textures", 128),
    ("air.max_read_write_textures", 8),
    ("air.max_samplers", 16),
)
NVVM_LOCAL_SPACE = 5
AIR_LOCAL_SPACE = 0
DEVICE_SPACE = 1
CONSTANT_SPACE = 2
THREADGROUP_SPACE = 3
AIR_BARRIER_FLAGS = 3
AIR_BARRIER_ORDER = 5
AIR_BARRIER_SCOPE = 1
AIR_SIMDGROUP_SCOPE = 3
AIR_COOPERATIVE = ("air.wg.", "air.simdgroup", "air.simd_")
AIR_FENCE_ORDERS = {"acq_rel": 4, "seq_cst": 5}
AIR_FENCE_SCOPES = {"block": 1, "device": 2, "system": 2}
AIR_SYSTEM_VALUES = {
    "tid": ("thread_position_in_threadgroup", "uint3"),
    "ctaid": ("threadgroup_position_in_grid", "uint3"),
    "ntid": ("threads_per_threadgroup", "uint3"),
    "nctaid": ("threadgroups_per_grid", "uint3"),
}
AXES = {"x": 0, "y": 1, "z": 2}
SIMD_SHUFFLES = {
    "idx": "air.simd_shuffle.i32",
    "up": "air.simd_shuffle_up.i32",
    "down": "air.simd_shuffle_down.i32",
    "bfly": "air.simd_shuffle_xor.i32",
}
SIMDGROUP_MASK = 0xFFFFFFFF


_REGISTRY: dict[str, type[Dialect]] = {}


class Dialect(ABC):
    """One target's spellings. `typed` says whether a pointer names its pointee, which AIR requires, so the printer
    writes each access through a pointer of the element type it reads or writes."""

    name: ClassVar[str]

    @property
    @abstractmethod
    def triple(self) -> str: ...

    @property
    @abstractmethod
    def datalayout(self) -> str: ...

    local_space: ClassVar[int]
    typed: ClassVar[bool]
    approximate_sqrt: ClassVar[str]
    approximate_reciprocal: ClassVar[str]
    approximate_division: ClassVar[str]
    approximate_tanh: ClassVar[str]
    approximate_exp2: ClassVar[str]
    approximate_rsqrt: ClassVar[str]
    fast_forms: ClassVar[Mapping[str, str]] = MappingProxyType({})
    atomic_scoped: ClassVar[bool]
    float_extrema: ClassVar[bool]
    wrap_atomics: ClassVar[bool]
    zero_sign_kept: ClassVar[frozenset[str]]
    zero_sign_kept_half: ClassVar[frozenset[str]] = frozenset()
    native_half: ClassVar[bool] = False
    header_half: ClassVar[bool] = False
    prefetch_is_noop: ClassVar[bool]
    matrix_fragments: ClassVar[bool]
    wide_tile_load: ClassVar[int] = 1
    simdgroup_matrix: ClassVar[bool]
    counting_barrier: ClassVar[bool]
    full_warp_barrier: ClassVar[bool]
    product_by_quotient: ClassVar[frozenset[Dtype]]
    constant_space: ClassVar[int] = 0
    sign_bit_by_difference: ClassVar[bool] = False
    block_shared: ClassVar[bool] = True
    shared_arguments: ClassVar[bool] = False
    grid_loops: ClassVar[bool] = False

    def __init__(self, target: Target) -> None:
        self.target = target

    @property
    def wide_store_bytes(self) -> int:
        """The bytes a lane of an elementwise tile store moves to memory in one access, which the target states."""
        return self.target.wide_store_bytes

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if "name" in vars(cls):
            if cls.name in _REGISTRY:
                raise TypeError(f"dialect {cls.name!r} is already registered by {_REGISTRY[cls.name].__name__}")
            _REGISTRY[cls.name] = cls

    @abstractmethod
    def pointer(self, space: int) -> str:
        """The type text of a pointer into `space`, as a parameter or a base address names it."""

    @abstractmethod
    def element_type(self, space: int, element: str) -> str:
        """The type text of a pointer into `space` to `element`s, which a load, a store or a copy names as its
        operand."""

    @abstractmethod
    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        """The operand text of `pointer`, a bare value of `pointer(space)` type, as a pointer to `element`s. A typed
        dialect converts it with an instruction of `function`."""

    @property
    def bfloat_by_bits(self) -> bool:
        """Whether an f32 rounds to a bfloat by its bits: where the target's LLVM has no instruction for it and would
        call a library function a value, which keeps a loop out of SIMD lanes."""
        return False

    def matrix_dtypes(self) -> frozenset[Dtype]:
        """The operand dtypes whose product the printer takes on the matrix unit, each with a float32 accumulator; empty
        where the printer has no matrix unit product on this target, which the fma fold then computes."""
        return frozenset()

    @abstractmethod
    def fast_reciprocal(self, function: Function, value: str) -> str:
        """The reciprocal of the float32 `value` that the fast row names. NVIDIA prints its approximate `rcp`, and a
        target without one prints the precise division, which is never less accurate."""

    def fast_exp2(self, function: Function, value: str) -> str:
        """The base-two exponential of the float32 `value` that the fast row names: the dialect's approximate form, or
        the precise function of a dialect without one."""
        return function.call(self.libm("exp2", 32), "float", (value,))

    def fast_rsqrt(self, function: Function, value: str) -> str:
        """The reciprocal square root of the float32 `value` that the fast row names: the dialect's approximate form, or
        the precise function of a dialect without one."""
        return function.call(self.libm("rsqrt", 32), "float", (value,))

    @abstractmethod
    def fast_sqrt(self, function: Function, value: str) -> str:
        """The square root of the float32 `value` that the fast row names: NVIDIA's approximate `sqrt`, or the precise
        root of a target without one."""

    @abstractmethod
    def fast_div(self, function: Function, llvm_type: str, numerator: str, denominator: str) -> str:
        """The quotient of two float32 values that the fast row names: NVIDIA's approximate division, or the precise
        division of a target without one."""

    @abstractmethod
    def fast_tanh(self, function: Function, value: str) -> str:
        """The hyperbolic tangent of the float32 `value` that the fast row names: NVIDIA's `tanh.approx`, or the precise
        tanh of a target without one."""

    @abstractmethod
    def libm(self, name: str, bits: int) -> str:
        """The symbol this target spells the libm function `name` by, at `bits` (32 or 64) of precision. A function the
        target has no precise form of is refused by name."""

    @abstractmethod
    def stack_pointer(self, llvm_type: str) -> str:
        """The type text of a pointer to a stack slot of `llvm_type`, which the entry block allocates."""

    @abstractmethod
    def element_pointer(
        self,
        function: Function,
        space: int,
        element: str,
        nbytes: int,
        base: str,
        linear: str,
        index_type: str = "i64",
    ) -> str:
        """The operand of the pointer to element `linear` of the array at `base` in `space`, whose elements are
        `element` and `nbytes` long, computed as instructions of `function`. `base` is the operand of the array's
        pointer, and `linear` an operand of `index_type`."""

    @abstractmethod
    def barrier(self, function: Function) -> None:
        """The block-wide barrier: every thread of the block reaches it before any continues."""

    @abstractmethod
    def warp_sync(self, function: Function, mask: str) -> None:
        """Waits for the lanes of the i32 `mask` of the warp, which a target whose `full_warp_barrier` is set takes only
        as the whole warp, since its barrier covers every lane."""

    @abstractmethod
    def fence(self, function: Function, order: str, scope: str) -> None:
        """The fence of `order` (`seq_cst` or `acq_rel`) at `scope` (`block`, `device` or `system`), which orders this
        thread's memory operations for that scope."""

    @abstractmethod
    def sleep(self, function: Function, nanoseconds: str) -> None:
        """The thread sleeps for about `nanoseconds`, where the target has a sleep instruction. A target without one
        returns at once, as `sleep` documents, so it prints nothing."""

    @abstractmethod
    def kernel_header(self) -> str:
        """The keyword that stands between `define` and the return type of a kernel."""

    def attributes(self, symbol: str) -> str:
        """The function attributes of the declaration of `symbol`, with their leading space.

        Empty for a function the target's compiler knows by name, or that needs none."""
        return ""

    @abstractmethod
    def intrinsic(self, symbol: str) -> str:
        """The name this target spells the intrinsic or function `symbol` by. A symbol the target has no spelling for is
        refused by name with the reason, never printed as another one's."""

    @abstractmethod
    def sreg(self, function: Function, register: str, axis: str) -> str:
        """The SSA value of the coordinate `register` (tid, ctaid, ntid or nctaid) along `axis`, as an i32."""

    @abstractmethod
    def shuffle(
        self, function: Function, mode: str, mask: str, value: str, lane: str, clamp: str, uniform: bool
    ) -> str:
        """One 32-bit shuffle of `value` by `mode` (idx, up, down or bfly) from `lane`, under the member `mask` and the
        `clamp` operand, both i32 operands as CUDA's shuffle takes them. Returns the shuffled i32. `uniform` says the
        lane operand is the same in every lane, which a target whose delta forms need that may rely on."""

    @abstractmethod
    def vote(self, function: Function, mode: str, mask: str, flag: str) -> str:
        """One warp vote of the i1 `flag` under the member `mask`: `ballot` returns the i32 mask of the lanes whose flag
        is set, and `all`, `any` or `uni` (every lane agrees) returns the i1 of that vote."""

    @abstractmethod
    def local_pointer(self, element: str) -> str:
        """The type text of a pointer into a thread's local array of `element`, the space its elements are read from."""

    @abstractmethod
    def local_view(self, slot: str, array_type: str, element: str) -> str:
        """The instruction that views the local array at `slot`, of `array_type`, as a pointer to its `element`s."""

    def refuse(self, feature: str, reason: str, instead: str, span: Span | None = None) -> TargetError:
        """The named refusal of `feature` on this target, with the reason and the way out."""
        return TargetError(feature, self.target_name, reason, instead, span=span)

    @property
    def target_name(self) -> str:
        return self.target.arch


class NVVM(Dialect):
    """NVIDIA's NVVM IR: opaque pointers, `ptx_kernel` functions and the `llvm.nvvm` intrinsics libNVVM compiles."""

    name = "nvvm"
    triple = NVVM_TRIPLE
    datalayout = NVVM_DATALAYOUT
    local_space = NVVM_LOCAL_SPACE
    typed = False
    atomic_scoped = True
    float_extrema = True
    zero_sign_kept = frozenset()
    wrap_atomics = True
    prefetch_is_noop = False
    matrix_fragments = True
    simdgroup_matrix = False
    counting_barrier = True
    full_warp_barrier = False

    product_by_quotient = frozenset()

    def matrix_dtypes(self) -> frozenset[Dtype]:
        """The operand dtypes the m16n8k16 product takes here: those of `MATRIX_DTYPES` whose f32 accumulating pair the
        target's tensor cores multiply (`Target.tensor_core`). Below sm_80 the printer has no m16n8k16, and Turing's f16
        tensor cores take m16n8k8, which no printer forms yet, so the fma fold computes those dots."""
        target = self.target
        if not isinstance(target, NV) or target.sm < 80:
            return frozenset()
        pairs = target.tensor_core
        return frozenset(a for a in MATRIX_DTYPES if (Token(str(a)), Token(str(a)), Token(str(F32))) in pairs)

    @property
    def target_name(self) -> str:
        return NVVM_TARGET

    def pointer(self, space: int) -> str:
        return "ptr" if space == 0 else f"ptr addrspace({space})"

    def element_type(self, space: int, element: str) -> str:
        return self.pointer(space)

    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        return f"{self.pointer(space)} {pointer}"

    approximate_sqrt = "llvm.nvvm.sqrt.approx.f"
    approximate_reciprocal = "llvm.nvvm.rcp.approx.ftz.f"
    approximate_division = "__nv_fast_fdividef"
    header_half = True
    approximate_tanh = "llvm.nvvm.tanh.approx.f"
    approximate_exp2 = "llvm.nvvm.ex2.approx.f"
    approximate_rsqrt = "llvm.nvvm.rsqrt.approx.f"

    def fast_exp2(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_exp2, "float", (("float", value),))

    def fast_rsqrt(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_rsqrt, "float", (("float", value),))

    def fast_reciprocal(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_reciprocal, "float", (("float", value),))

    def fast_sqrt(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_sqrt, "float", (("float", value),))

    def fast_div(self, function: Function, llvm_type: str, numerator: str, denominator: str) -> str:
        return function.call(self.approximate_division, llvm_type, (numerator, denominator))

    def fast_tanh(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_tanh, "float", (("float", value),))

    def libm(self, name: str, bits: int) -> str:
        return f"__nv_{name}" if bits == 64 else f"__nv_{name}f"

    def stack_pointer(self, llvm_type: str) -> str:
        return "ptr"

    def element_pointer(
        self,
        function: Function,
        space: int,
        element: str,
        nbytes: int,
        base: str,
        linear: str,
        index_type: str = "i64",
    ) -> str:
        pointer = self.pointer(space)
        gep = f"getelementptr {element}, {pointer} {base}, {index_type} {linear}"
        return f"{pointer} {function.compute(gep)}"

    def barrier(self, function: Function) -> None:
        function.call("llvm.nvvm.barrier0", "void", ())

    def warp_sync(self, function: Function, mask: str) -> None:
        function.invoke("llvm.nvvm.bar.warp.sync", "void", (("i32", mask),))

    def fence(self, function: Function, order: str, scope: str) -> None:
        syncscope = "" if scope == "system" else f' syncscope("{scope}")'
        function.emit(f"fence{syncscope} {order}")

    def sleep(self, function: Function, nanoseconds: str) -> None:
        function.invoke("llvm.nvvm.nanosleep", "void", (("i32", nanoseconds),))

    def kernel_header(self) -> str:
        return "ptx_kernel"

    def intrinsic(self, symbol: str) -> str:
        return symbol

    def sreg(self, function: Function, register: str, axis: str) -> str:
        return function.call(f"llvm.nvvm.read.ptx.sreg.{register}.{axis}", "i32", ())

    def shuffle(
        self, function: Function, mode: str, mask: str, value: str, lane: str, clamp: str, uniform: bool
    ) -> str:
        moved = function.invoke(
            f"llvm.nvvm.shfl.sync.{mode}.i32",
            "i32",
            (("i32", mask), ("i32", value), ("i32", lane), ("i32", clamp)),
        )
        if mode != "bfly" or clamp == str(self.target.warp_size - 1):
            return moved
        return self._butterfly_segment(function, moved, value, lane, clamp)

    def _butterfly_segment(self, function: Function, moved: str, value: str, lane: str, clamp: str) -> str:
        """The butterfly's `moved` value when its partner `laneid ^ lane` lies in the calling lane's segment, else the
        lane's own `value`. The hardware checks a butterfly's partner against the segment's last lane only, so a partner
        below the segment's first lane is read in full: the first lane is checked here. The segment's bits are the
        clamp's bits 8 to 12, and its last lane sets the bits the segment does not take."""
        own = function.call("llvm.nvvm.read.ptx.sreg.laneid", "i32", ())
        segment = function.compute(f"and i32 {function.compute(f'lshr i32 {clamp}, 8')}, 31")
        first = function.compute(f"and i32 {own}, {segment}")
        last = function.compute(f"or i32 {first}, {function.compute(f'xor i32 {segment}, 31')}")
        source = function.compute(f"xor i32 {own}, {function.compute(f'and i32 {lane}, 31')}")
        from_first = function.compute(f"icmp uge i32 {source}, {first}")
        to_last = function.compute(f"icmp ule i32 {source}, {last}")
        inside = function.compute(f"and i1 {from_first}, {to_last}")
        return function.compute(f"select i1 {inside}, i32 {moved}, i32 {value}")

    def vote(self, function: Function, mode: str, mask: str, flag: str) -> str:
        if mode == "ballot":
            return function.invoke("llvm.nvvm.vote.ballot.sync", "i32", (("i32", mask), ("i1", flag)))
        return function.invoke(f"llvm.nvvm.vote.{mode}.sync", "i1", (("i32", mask), ("i1", flag)))

    def local_pointer(self, element: str) -> str:
        return self.pointer(self.local_space)

    def local_view(self, slot: str, array_type: str, element: str) -> str:
        return f"addrspacecast {self.pointer(0)} {slot} to {self.pointer(self.local_space)}"


class AIR(Dialect):
    """Apple's AIR: LLVM IR with typed pointers in the Metal address spaces (1 device, 2 constant, 3 threadgroup), no
    `contract` flags, the thread coordinates as kernel arguments and the `air.*` intrinsics. The Metal driver rejects
    opaque pointers, so each access is a byte offset from an `i8` base, bitcast to the element's pointer type."""

    name = "air"
    triple = AIR_TRIPLE
    datalayout = AIR_DATALAYOUT
    local_space = AIR_LOCAL_SPACE
    typed = True
    atomic_scoped = False
    float_extrema = False
    zero_sign_kept = frozenset({"atan", "sinpi", "tanpi"})
    native_half = True
    zero_sign_kept_half = frozenset({"sin", "tan", "asin"})
    wrap_atomics = False
    prefetch_is_noop = True
    matrix_fragments = True
    wide_tile_load = 8
    simdgroup_matrix = True

    counting_barrier = False
    full_warp_barrier = True
    product_by_quotient = frozenset({I64, U64, U16})
    constant_space = CONSTANT_SPACE

    def matrix_dtypes(self) -> frozenset[Dtype]:
        """The operand dtypes the simdgroup printer forms blocks of: float16 and float32 (bfloat16 has no verified block
        load). Each must be a pair the target's matrix unit multiplies into float32 (`Target.tensor_core`). The planner
        takes the float32 blocks only under reproducibility=native, where the unit sums in its own order."""
        pairs = self.target.tensor_core
        return frozenset(a for a in {F16, F32} if (Token(str(a)), Token(str(a)), Token(str(F32))) in pairs)

    def pointer(self, space: int) -> str:
        return f"i8 addrspace({space})*" if space else "i8*"

    def element_type(self, space: int, element: str) -> str:
        return f"{element} addrspace({space})*" if space else f"{element}*"

    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        typed = self.element_type(space, element)
        return f"{typed} {function.compute(f'bitcast {self.pointer(space)} {pointer} to {typed}')}"

    approximate_sqrt = "llvm.sqrt.f32"
    approximate_reciprocal = "fdiv float 1.0"
    approximate_division = "fdiv float"
    approximate_tanh = "air.tanh.f32"
    approximate_exp2 = "air.fast_exp2.f32"
    approximate_rsqrt = "air.fast_rsqrt.f32"
    fast_forms = MappingProxyType(
        {
            "fast.sin": "air.fast_sin.f32",
            "fast.cos": "air.fast_cos.f32",
            "fast.log2": "air.fast_log2.f32",
            "fast.exp": "air.fast_exp.f32",
        }
    )

    def fast_exp2(self, function: Function, value: str) -> str:
        return function.call(self.approximate_exp2, "float", (value,))

    def fast_rsqrt(self, function: Function, value: str) -> str:
        return function.call(self.approximate_rsqrt, "float", (value,))

    def fast_reciprocal(self, function: Function, value: str) -> str:
        return function.compute(f"{self.approximate_reciprocal}, {value}")

    def fast_sqrt(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_sqrt, "float", (("float", value),))

    def fast_div(self, function: Function, llvm_type: str, numerator: str, denominator: str) -> str:
        return function.compute(f"fdiv {llvm_type} {numerator}, {denominator}")

    def fast_tanh(self, function: Function, value: str) -> str:
        return function.call(self.libm("tanh", 32), "float", (value,))

    def libm(self, name: str, bits: int) -> str:
        """The precise `air.*` function of `name` in single precision, or its half form at 16 bits: the same name with
        `.f16`. A fast row names the same function: Metal's `air.fast_*` forms are never used, so `fast_` is dropped. A
        double precision function, and one Metal has no precise form of, are refused by name with the way out."""
        name = name.removeprefix("fast_")
        if bits == 64:
            raise self.refuse(
                f"the {name} function on 64-bit floats",
                "Metal has no 64-bit float",
                "use float32, or launch on an NVIDIA device",
            )
        if name not in METAL_LIBM:
            raise self.refuse(
                f"the {name} function",
                "the Metal library lowers no precise form of it, and its fast forms are never substituted",
                "launch on an NVIDIA device, or compose the result from the functions Metal lowers: exp, exp2, exp10, "
                "log, log2, log10, pow, sin, cos, tan, asin, acos, atan, atan2, tanh and rsqrt",
            )
        return f"{METAL_LIBM[name]}.f{bits}"

    def stack_pointer(self, llvm_type: str) -> str:
        return f"{llvm_type}*"

    def element_pointer(
        self,
        function: Function,
        space: int,
        element: str,
        nbytes: int,
        base: str,
        linear: str,
        index_type: str = "i64",
    ) -> str:
        pointer = self.pointer(space)
        typed = self.element_type(space, element)
        offset = function.compute(f"mul {index_type} {linear}, {nbytes}")
        byte = function.compute(f"getelementptr i8, {pointer} {base}, {index_type} {offset}")
        return f"{typed} {function.compute(f'bitcast {pointer} {byte} to {typed}')}"

    def barrier(self, function: Function) -> None:
        function.invoke(
            "air.wg.barrier",
            "void",
            (("i32", str(AIR_BARRIER_FLAGS)), ("i32", str(AIR_BARRIER_ORDER)), ("i32", str(AIR_BARRIER_SCOPE))),
        )

    def warp_sync(self, function: Function, mask: str) -> None:
        """Metal's SIMD-group barrier with the device and threadgroup memory flags, in the form of `threadgroup_barrier`
        (flags, order, scope). It takes no mask: the collectives printer refuses a narrower one first."""
        function.invoke(
            "air.simdgroup.barrier",
            "void",
            (("i32", str(AIR_BARRIER_FLAGS)), ("i32", str(AIR_BARRIER_ORDER)), ("i32", str(AIR_SIMDGROUP_SCOPE))),
        )

    def fence(self, function: Function, order: str, scope: str) -> None:
        function.invoke(
            "air.atomic.fence",
            "void",
            (
                ("i32", str(AIR_BARRIER_FLAGS)),
                ("i32", str(AIR_FENCE_ORDERS[order])),
                ("i32", str(AIR_FENCE_SCOPES[scope])),
            ),
        )

    def sleep(self, function: Function, nanoseconds: str) -> None:
        """Metal has no sleep instruction, so the thread returns at once: the catalog and `sleep` both say so."""

    def kernel_header(self) -> str:
        return ""

    def attributes(self, symbol: str) -> str:
        """A barrier and a SIMD-group collective are `convergent`, as Metal's own compiler declares them.

        To LLVM an `air.*` function is a plain external call, so without the attribute the optimizer may move a barrier
        into the arms of a branch or merge two of them, and then the threads that took the other arm no longer wait at
        it (#apple-partial-round-stale)."""
        return " convergent nounwind willreturn" if symbol.startswith(AIR_COOPERATIVE) else ""

    def intrinsic(self, symbol: str) -> str:
        """AIR spells the `air.*` functions and the generic `llvm.*` intrinsics. An NVIDIA intrinsic, a libdevice call
        and a C library function have no AIR spelling here, so each is refused by name."""
        if symbol.startswith("llvm.nvvm."):
            raise self.refuse(
                f"the {symbol} intrinsic",
                "it is an NVIDIA intrinsic, and the AIR printer has no Metal spelling for it yet",
                "launch on an NVIDIA device, or use a form the AIR printer lowers today",
            )
        if symbol.startswith(("llvm.", "air.")):
            return symbol
        raise self.refuse(
            f"the call to {symbol}",
            "it is an external function, and the AIR printer links no library, so Metal cannot resolve it",
            "use a form the AIR printer lowers today: a generic LLVM intrinsic or a Metal air.* function",
        )

    def sreg(self, function: Function, register: str, axis: str) -> str:
        if register not in AIR_SYSTEM_VALUES:
            raise self.refuse(
                f"the {register} coordinate",
                "Metal binds no system value for this register, which belongs to NVIDIA's clusters",
                "use the thread, block and grid coordinates, which Metal binds",
            )
        attribute, type_name = AIR_SYSTEM_VALUES[register]
        vector = function.system_value(attribute, type_name)
        return function.compute(f"extractelement <3 x i32> {vector}, i64 {AXES[axis]}")

    def local_pointer(self, element: str) -> str:
        return self.stack_pointer(element)

    def local_view(self, slot: str, array_type: str, element: str) -> str:
        return f"bitcast {self.stack_pointer(array_type)} {slot} to {self.stack_pointer(element)}"

    def shuffle(
        self, function: Function, mode: str, mask: str, value: str, lane: str, clamp: str, uniform: bool
    ) -> str:
        """Metal's simd shuffles reach every lane of the 32-lane simdgroup, so a whole-warp shuffle is one of them. A
        narrower segment is emulated: the source lane is computed as CUDA computes it from the clamp's spare bits, and a
        lane whose source falls outside its segment keeps its own value. The member mask is not checked: CUDA leaves a
        read of an inactive source lane undefined, so the simdgroup-wide read agrees with every defined program. A
        source lane past the warp is taken modulo 32, as CUDA takes it, since Metal leaves such an index undefined.
        `uniform`
        says the lane operand is the same in every lane. Metal's delta forms (up, down, xor) take a delta that it reads
        as uniform, so a per-lane operand goes through the index form with each lane's own source lane instead."""
        last = self.target.warp_size - 1
        if uniform and clamp == ("0" if mode == "up" else str(last)):
            index = function.compute(f"and i32 {lane}, {last}") if mode == "idx" else lane
            return function.invoke(
                SIMD_SHUFFLES[mode], "i32", (("i32", value), ("i16", function.compute(f"trunc i32 {index} to i16")))
            )
        own = self._simd_lane(function)
        spare = function.compute(f"and i32 {function.compute(f'lshr i32 {clamp}, 8')}, {last}")
        segment = function.compute(f"xor i32 {spare}, {last}")
        source, inside = self._segment_source(function, mode, own, lane, spare, segment)
        if uniform:
            intrinsic, operand = SIMD_SHUFFLES[mode], (source if mode == "idx" else lane)
        else:
            intrinsic, operand = SIMD_SHUFFLES["idx"], function.compute(f"and i32 {source}, {last}")
        index = function.compute(f"trunc i32 {operand} to i16")
        moved = function.invoke(intrinsic, "i32", (("i32", value), ("i16", index)))
        return function.compute(f"select i1 {inside}, i32 {moved}, i32 {value}")

    def _simd_lane(self, function: Function) -> str:
        """The lane of the calling thread in its simdgroup: its linear index in the threadgroup modulo the simdgroup
        width, since Metal takes the simdgroups as runs of that many consecutive linear indices."""
        x, y, z = (self.sreg(function, "tid", axis) for axis in AXES)
        width, depth = self.sreg(function, "ntid", "x"), self.sreg(function, "ntid", "y")
        row = function.compute(f"mul i32 {y}, {width}")
        plane = function.compute(f"mul i32 {function.compute(f'mul i32 {z}, {width}')}, {depth}")
        rank = function.compute(f"add i32 {function.compute(f'add i32 {x}, {row}')}, {plane}")
        return function.compute(f"and i32 {rank}, {self.target.warp_size - 1}")

    @staticmethod
    def _segment_source(
        function: Function, mode: str, own: str, lane: str, spare: str, segment: str
    ) -> tuple[str, str]:
        """The source lane of a shuffle of `mode` within a segment of width `32 - spare`, and the i1 that the source
        lies inside the segment: `idx` reads the lane its operand names in the segment, `down` and `up` the lane `lane`
        above and below, and `bfly` the lane `lane` has its bits xored with, when that stays in the segment."""
        if mode == "idx":
            base = function.compute(f"and i32 {own}, {spare}")
            offset = function.compute(f"and i32 {lane}, {segment}")
            return function.compute(f"or i32 {base}, {offset}"), "true"
        position = function.compute(f"and i32 {own}, {segment}")
        if mode == "down":
            source = function.compute(f"add i32 {own}, {lane}")
            reach = function.compute(f"add i32 {position}, {lane}")
            return source, function.compute(f"icmp ule i32 {reach}, {segment}")
        if mode == "up":
            source = function.compute(f"sub i32 {own}, {lane}")
            return source, function.compute(f"icmp uge i32 {position}, {lane}")
        source = function.compute(f"xor i32 {own}, {lane}")
        same = function.compute(f"and i32 {source}, {spare}")
        return source, function.compute(f"icmp eq i32 {same}, {function.compute(f'and i32 {own}, {spare}')}")

    def vote(self, function: Function, mode: str, mask: str, flag: str) -> str:
        """Metal's simdgroup ballot returns the 64-bit mask of the 32 lanes, so it is truncated to the i32 a warp ballot
        takes. `all` is the ballot of the negated flags being empty, and `any` the ballot of the flags being non-empty,
        which is exact for the whole warp, the only mask a simdgroup vote covers."""
        if mask != "-1":
            raise self.refuse(
                f"a warp {mode} under a partial member mask",
                "Metal's simdgroup votes cover all 32 lanes, and this one names a partial mask",
                "vote across the whole warp, with every lane in the mask",
            )
        if mode == "ballot":
            return function.compute(f"trunc i64 {self._ballot(function, flag)} to i32")
        if mode == "all":
            negated = function.compute(f"xor i1 {flag}, true")
            return function.compute(f"icmp eq i64 {self._ballot(function, negated)}, 0")
        if mode == "uni":
            ballot = self._ballot(function, flag)
            none = function.compute(f"icmp eq i64 {ballot}, 0")
            every = function.compute(f"icmp eq i64 {ballot}, {SIMDGROUP_MASK}")
            return function.compute(f"or i1 {none}, {every}")
        return function.compute(f"icmp ne i64 {self._ballot(function, flag)}, 0")

    def _ballot(self, function: Function, flag: str) -> str:
        return function.invoke("air.simd_ballot.i64", "i64", (("i1", flag),))


HOST_COORDINATES = ("tid", "ctaid", "ntid", "nctaid")


class HOST(Dialect):
    """The host CPU's LLVM IR, which llvmlite JIT-compiles for this machine. Pointers are opaque, the kernel is a plain
    function, and its C library calls are the host's own. Each thread is a call of the kernel's per-thread function,
    which a loop nest over the grid makes (`grid_loops`): a thread's coordinates are its arguments, and each
    block-shared array is a pointer argument that the loop allocates for its chunk of blocks, so chunks run in parallel
    without sharing
    one. A device print has no CPU form yet, so it is refused by name."""

    name = "host"
    local_space = 0
    typed = False
    grid_loops = True
    block_shared = True
    shared_arguments = True
    atomic_scoped = False
    float_extrema = True
    wrap_atomics = True
    zero_sign_kept = frozenset()
    prefetch_is_noop = True
    matrix_fragments = False
    simdgroup_matrix = False
    counting_barrier = False
    product_by_quotient = frozenset()
    sign_bit_by_difference = True
    approximate_sqrt = "llvm.sqrt.f32"
    approximate_reciprocal = "fdiv float 1.0"
    approximate_division = "fdiv float"
    approximate_tanh = "tanhf"

    @property
    def bfloat_by_bits(self) -> bool:
        """An x86 CPU before AVX512-BF16 has no f32 to bfloat instruction: LLVM calls `__truncsfbf2` a value there.
        Over 67 million values on a host of 32 cores with AVX2 that call took 0.30 ns a value, where the same
        conversion to an f16, an instruction, took 0.14."""
        return self.target.arch in ("avx2", "avx512")

    @property
    def triple(self) -> str:
        return host().triple

    @property
    def datalayout(self) -> str:
        return host().datalayout

    @property
    def target_name(self) -> str:
        return "the cpu backend (llvmlite JIT)"

    def pointer(self, space: int) -> str:
        return "ptr" if space == 0 else f"ptr addrspace({space})"

    def element_type(self, space: int, element: str) -> str:
        return self.pointer(space)

    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        return f"{self.pointer(space)} {pointer}"

    def fast_reciprocal(self, function: Function, value: str) -> str:
        return function.compute(f"{self.approximate_reciprocal}, {value}")

    def fast_sqrt(self, function: Function, value: str) -> str:
        return function.invoke(self.approximate_sqrt, "float", (("float", value),))

    def fast_div(self, function: Function, llvm_type: str, numerator: str, denominator: str) -> str:
        return function.compute(f"fdiv {llvm_type} {numerator}, {denominator}")

    def fast_tanh(self, function: Function, value: str) -> str:
        return function.call(self.libm("tanh", 32), "float", (value,))

    def libm(self, name: str, bits: int) -> str:
        """The C library function of `name`: `name` for float64 and `namef` for float32. A function the C library has no
        precise form of is refused by name, and its fast forms are never substituted."""
        name = name.removeprefix("fast_")
        if name not in HOST_LIBM:
            raise self.refuse(
                f"the {name} function",
                "the C library has no precise form of it that the CPU backend calls",
                "compose the result from the functions the C library provides, such as exp, log, pow and sqrt",
            )
        spelled = name if bits == 64 else f"{name}f"
        if not exports(spelled) and exports(f"__{spelled}"):
            spelled = f"__{spelled}"
        if not exports(spelled):
            raise self.refuse(
                f"the {name} function on {bits}-bit floats",
                f"this host's C library exports no {spelled}, so the call would crash the process",
                "compose the result from the functions this host exports, such as exp, log and pow, "
                "or launch on NV or Apple",
            )
        return spelled

    def stack_pointer(self, llvm_type: str) -> str:
        return "ptr"

    def element_pointer(
        self,
        function: Function,
        space: int,
        element: str,
        nbytes: int,
        base: str,
        linear: str,
        index_type: str = "i64",
    ) -> str:
        pointer = self.pointer(space)
        return f"{pointer} {function.compute(f'getelementptr {element}, {pointer} {base}, {index_type} {linear}')}"

    def barrier(self, function: Function) -> None:
        """The thread waits here for its block: it suspends, and the grid loop runs the block's threads in rounds until
        each has reached this barrier (`Function.suspend`)."""
        function.suspend()

    def warp_sync(self, function: Function, mask: str) -> None:
        """A CPU warp is one lane, so its barrier waits for nothing: the thread's own warp is always in step."""
        if self.target.warp_size != 1:
            raise self.refuse(
                "a warp barrier (warp.sync)",
                f"the CPU row has a {self.target.warp_size}-lane warp, and the host runs one lane per warp",
                "launch the kernel on a GPU, or give each thread its own elements",
            )

    def fence(self, function: Function, order: str, scope: str) -> None:
        function.emit(f"fence {order}")

    def sleep(self, function: Function, nanoseconds: str) -> None:
        """A CPU thread returns at once, so the sleep prints nothing: the same as the AIR dialect's."""

    def kernel_header(self) -> str:
        return ""

    def intrinsic(self, symbol: str) -> str:
        if symbol.startswith(("llvm.nvvm.", "air.", "__nv_")):
            raise self.refuse(
                f"the {symbol} intrinsic",
                "it belongs to a GPU vendor, and the CPU backend prints no spelling for it",
                "use a generic LLVM intrinsic or a C library function, which the CPU backend lowers",
            )
        return symbol

    def sreg(self, function: Function, register: str, axis: str) -> str:
        if register not in HOST_COORDINATES:
            raise self.refuse(
                f"the {register} coordinate",
                "the CPU backend models the thread and block coordinates only",
                "read the position from an `items` or `tiles` loop, which the CPU backend lowers",
            )
        return function.coordinate(f"{register}.{axis}")

    def shuffle(
        self, function: Function, mode: str, mask: str, value: str, lane: str, clamp: str, uniform: bool
    ) -> str:
        """A CPU warp is one lane, so a shuffle reads the own value for any source lane, width and clamp."""
        if self.target.warp_size != 1:
            raise self.refuse(
                f"a warp shuffle ({mode})",
                f"the CPU row has a {self.target.warp_size}-lane warp, and the host shuffles one lane per warp",
                "launch the kernel on a GPU, or exchange the values through a global array",
            )
        return value

    def vote(self, function: Function, mode: str, mask: str, flag: str) -> str:
        """A CPU warp is one lane, so a vote is the own predicate: a ballot is its bit, and every other vote is the
        flag. A member mask names lanes of the warp, and the one-lane warp has only the default mask, the constant 1,
        so any other mask is refused by name rather than voted over one lane."""
        if self.target.warp_size != 1:
            raise self.refuse(
                f"a warp vote ({mode})",
                f"the CPU row has a {self.target.warp_size}-lane warp, and the host votes over one lane",
                "launch the kernel on a GPU, or count the flags through a global array",
            )
        if mask != "1":
            raise self.refuse(
                f"a warp vote ({mode}) under a partial member mask",
                "the CPU row has a one-lane warp, so a member mask that is not the default names lanes it does not "
                "have",
                "vote without mask=, which every lane of the warp takes, or launch the kernel on a GPU",
            )
        if mode == "ballot":
            return function.compute(f"zext i1 {flag} to i32")
        return flag

    def local_pointer(self, element: str) -> str:
        return self.pointer(self.local_space)

    def local_view(self, slot: str, array_type: str, element: str) -> str:
        return f"getelementptr {element}, {self.pointer(self.local_space)} {slot}, i64 0"


def dialect_for(target: Target) -> Dialect:
    """The dialect that prints `target`, by the dialect name the target declares. A target whose dialect has no printer
    is refused by name, with the printers that exist."""
    if (dialect := _REGISTRY.get(target.dialect)) is None:
        registered = ", ".join(sorted(_REGISTRY))
        printing = ", ".join(found.arch for found in all_targets() if found.dialect in _REGISTRY)
        raise TargetError(
            "printing a kernel",
            target.arch,
            f"its dialect {target.dialect!r} has no printer; the registered dialects are {registered}, and the "
            f"targets with a printer are {printing}",
            "emit or inspect a kernel on one of those targets, or capture it, which needs no printer",
        )
    return dialect(target)


def named_for(dialect: Dialect, error: TargetError) -> TargetError:
    """A refusal of the shared printer, named for the dialect that printed it. The shared printer spells its refusals
    with the NVVM name, so an AIR refusal would name cuda-python; a refusal the dialect named itself is returned."""
    if error.target != SHARED_TARGET or dialect.target_name == SHARED_TARGET:
        return error
    return TargetError(error.feature, dialect.target_name, error.reason, error.instead, span=error.span)
