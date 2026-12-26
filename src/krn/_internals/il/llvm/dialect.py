from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

from ....compiler.dtypes import I32, I64, U32, U64, Dtype
from ....compiler.ir import Fn
from ....errors import Span, TargetError
from ....facts.catalog import HOST_LIBM, METAL_LIBM, OPENCL_LIBM
from ....facts.targets import NV, Target, all_targets
from ...jit import exports, host
from .llvm_type import TARGET as SHARED_TARGET
from .names import llvm_name

if TYPE_CHECKING:
    from .function import Function, Nodes
    from .parameter import Parameter

NVVM_TARGET = "cuda-python (NVVM IR)"
NVVM_IR_VERSION = (2, 0, 3, 2)
NVVM_TRIPLE = "nvptx64-nvidia-cuda"
NVVM_DATALAYOUT = (
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128"
    "-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
)
AIR_MACOS = (27, 0, 1)
AIR_TRIPLE = f"air64_v29-apple-macosx{'.'.join(map(str, AIR_MACOS))}"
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
AIR_COOPERATIVE = ("air.wg.", "air.simdgroup", "air.simd_")
AIR_FACTS = ("air.get_descriptor_size_tensor", "air.get_simdgroup_size")
AIR_LINKED = "__tensorops_impl_"
AIR_FENCE_ORDERS = {"acq_rel": 4, "seq_cst": 5}
AIR_FENCE_SCOPES = {"block": 1, "device": 2, "system": 2}
AIR_SYSTEM_VALUES = {
    "tid": ("thread_position_in_threadgroup", "uint3"),
    "ctaid": ("threadgroup_position_in_grid", "uint3"),
    "ntid": ("threads_per_threadgroup", "uint3"),
    "nctaid": ("threadgroups_per_grid", "uint3"),
}
AXES = {"x": 0, "y": 1, "z": 2}
SPIRV_TRIPLE = "spirv64v1.5-unknown-unknown"
SPIRV_DATALAYOUT = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
SPIRV_TARGET = "level_zero (llvmlite SPIR-V)"
SPIRV_DEVICE, SPIRV_WORKGROUP, SPIRV_SUBGROUP = 1, 2, 3
SPIRV_MEMORY = 0x100 | 0x200
SPIRV_ORDERS = {"acq_rel": 0x8, "seq_cst": 0x10}
SPIRV_FENCE_SCOPES = {"block": SPIRV_WORKGROUP, "device": SPIRV_DEVICE}
SPIRV_BARRIER = "_Z22__spirv_ControlBarrieriii"
SPIRV_FENCE = "_Z21__spirv_MemoryBarrierii"
SPIRV_SHUFFLE = "_Z30__spirv_GroupNonUniformShuffleijj"
SPIRV_COOPERATIVE = (
    "_Z22__spirv_ControlBarrier",
    "_Z26__spirv_GroupNonUniform",
    "_Z29__spirv_GroupNonUniform",
    SPIRV_SHUFFLE,
)
SPIRV_SYSTEM_VALUES = {
    "tid": "llvm.spv.thread.id.in.group.i64",
    "ctaid": "llvm.spv.group.id.i64",
    "ntid": "_Z28__spirv_BuiltInWorkgroupSizei",
    "nctaid": "_Z28__spirv_BuiltInNumWorkgroupsi",
}
SPIRV_LIBM_SECOND = {
    "pow": "f",
    "hypot": "f",
    "atan2": "f",
    "fmod": "f",
    "copysign": "f",
    "nextafter": "f",
    "ldexp": "i",
}
SPIRV_FLOATS = {16: "Dh", 32: "f", 64: "d"}


def control_barrier(function: Function, scope: int) -> None:
    """SPIR-V's barrier over the threads of `scope`, which orders their memory too."""
    operands = (("i32", str(scope)), ("i32", str(scope)), ("i32", str(SPIRV_MEMORY | SPIRV_ORDERS["acq_rel"])))
    function.invoke(SPIRV_BARRIER, "void", operands)


_REGISTRY: dict[str, type[Dialect]] = {}


class Dialect(ABC):
    """One target's spellings. The base spells LLVM with opaque pointers and none of the optional features, and a
    dialect states what its target does otherwise.

    `typed` says whether a pointer names its pointee, which AIR requires, so the printer writes each access through a
    pointer of the element type it reads or writes. `fast_forms` names the vendor's approximate functions of float32
    values: a function by its symbol, or an operation by its text up to its operands."""

    name: ClassVar[str]

    @property
    @abstractmethod
    def triple(self) -> str: ...

    @property
    @abstractmethod
    def datalayout(self) -> str: ...

    local_space: ClassVar[int]
    typed: ClassVar[bool] = False
    fast_forms: ClassVar[Mapping[str, str]] = MappingProxyType({})
    syncscopes: ClassVar[Mapping[str, str]] = MappingProxyType({})
    kernel_header: ClassVar[str] = ""
    zero_sign_kept: ClassVar[frozenset[str]] = frozenset()
    zero_sign_kept_half: ClassVar[frozenset[str]] = frozenset()
    native_half: ClassVar[bool] = False
    header_half: ClassVar[bool] = False
    product_by_quotient: ClassVar[frozenset[Dtype]] = frozenset()
    divided_in_software: ClassVar[frozenset[Dtype]] = frozenset()
    pairs_misread_doubles: ClassVar[bool] = False
    constant_space: ClassVar[int] = 0
    sign_bit_by_difference: ClassVar[bool] = False
    block_shared: ClassVar[bool] = True
    shared_arguments: ClassVar[bool] = False
    grid_loops: ClassVar[bool] = False
    stack_space: ClassVar[int] = 0
    unrolled_operations: ClassVar[int] = 4096
    """The operations that a loop written out whole holds at most, those of the loops inside it included."""
    foreign_symbols: ClassVar[tuple[str, ...]] = ()
    foreign_refusal: ClassVar[tuple[str, str]] = ("", "")
    native_symbols: ClassVar[tuple[str, ...]] = ()
    """The beginnings of the names this target spells. The empty one is that of every name."""
    external_refusal: ClassVar[tuple[str, str]] = ("", "")

    def __init__(self, target: Target) -> None:
        self.target = target

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if "name" in vars(cls):
            if cls.name in _REGISTRY:
                raise TypeError(f"dialect {cls.name!r} is already registered by {_REGISTRY[cls.name].__name__}")
            _REGISTRY[cls.name] = cls

    def pointer(self, space: int) -> str:
        """The type text of a pointer into `space`, as a parameter or a base address names it."""
        return "ptr" if space == 0 else f"ptr addrspace({space})"

    def element_type(self, space: int, element: str) -> str:
        """The type text of a pointer into `space` to `element`s. A load, a store and a copy name it."""
        return self.pointer(space)

    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        """The operand text of `pointer`, a value of `pointer(space)` type, as a pointer to `element`s. A typed
        dialect converts it with an instruction of `function`."""
        return f"{self.pointer(space)} {pointer}"

    @property
    def bfloat_by_bits(self) -> bool:
        """Whether an f32 rounds to a bfloat by its bits: where the target's LLVM has no instruction for it and would
        call a library function a value, which keeps a loop out of SIMD lanes."""
        return False

    @abstractmethod
    def libm(self, name: str, bits: int) -> str:
        """The symbol this target spells the libm function `name` by, at `bits` (32 or 64) of precision. A function the
        target has no precise form of is refused by name."""

    def halved(self, function: Function, value: str, half: str) -> str:
        """The float `value` rounded to `half`, a 16-bit float type."""
        return function.compute(f"fptrunc float {value} to {half}")

    def nan_extremum(self, fn: Fn) -> str | None:
        """The intrinsic of a NaN-keeping float32 `fn` in one instruction, or None for a compare and select."""
        return None

    def stack_pointer(self, llvm_type: str) -> str:
        """The type text of a pointer to a stack slot of `llvm_type`, which the entry block allocates."""
        return self.pointer(self.stack_space)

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
        `element` and `nbytes` long, computed as instructions of `function`."""
        pointer = self.pointer(space)
        return f"{pointer} {function.compute(f'getelementptr {element}, {pointer} {base}, {index_type} {linear}')}"

    @abstractmethod
    def barrier(self, function: Function) -> None:
        """The block-wide barrier: every thread of the block reaches it before any continues."""

    def atomic_fadd(self, function: Function, pointer: str, operand: str) -> str | None:
        """The f32 at `pointer` that the vendor's own function replaces, or None where `atomicrmw` adds."""
        return None

    def fence(self, function: Function, order: str, scope: str) -> None:
        """Order this thread's memory operations by `order` for the threads of `scope`.

        The order is `seq_cst` or `acq_rel`, and the scope `block`, `device` or `system`. `syncscopes` names those below
        the system."""
        narrowed = f' syncscope("{self.syncscopes[scope]}")' if scope in self.syncscopes else ""
        function.emit(f"fence{narrowed} {order}")

    def sleep(self, function: Function, nanoseconds: str) -> None:
        """Sleep for about `nanoseconds` where the target has an instruction for it. A target without one returns at
        once, as `sleep` documents, so it prints nothing."""
        del function, nanoseconds

    def attributes(self, symbol: str) -> str:
        """The function attributes of the declaration of `symbol`, with their leading space."""
        return ""

    @property
    def alloca_space(self) -> str:
        """The address space clause of a stack slot's `alloca`, empty where slots live in the default space."""
        return f", addrspace({self.stack_space})" if self.stack_space else ""

    def definition(self, kernel: Function, threads: int, nodes: Nodes) -> str:
        """The attributes and metadata the definition of `kernel` carries after its signature, with their leading
        space, for a block of `threads` threads (0 when unbounded). The nodes it names are made in `nodes`."""
        return ""

    def tail(self, named: Sequence[str], kernels: Sequence[Function], threads: int, nodes: Nodes) -> list[str]:
        """The named metadata a module of `kernels` ends with, for a block of `threads` threads (0 when unbounded):
        the line tables' `named` lines, and the dialect's own, whose nodes are made in `nodes`."""
        return list(named)

    def intrinsic(self, symbol: str) -> str:
        """The name this target spells the intrinsic or function `symbol` by. A symbol the target has no spelling for is
        refused by name with the reason, never printed as another one's."""
        if symbol.startswith(self.foreign_symbols):
            raise self.refuse(f"the {symbol} intrinsic", *self.foreign_refusal)
        if symbol.startswith(self.native_symbols):
            return symbol
        raise self.refuse(f"the call to {symbol}", *self.external_refusal)

    @abstractmethod
    def sreg(self, function: Function, register: str, axis: str) -> str:
        """The SSA value of the coordinate `register` (tid, ctaid, ntid or nctaid) along `axis`, as an i32."""

    def local_pointer(self, element: str) -> str:
        """The type text of a pointer into a thread's local array of `element`, the space its elements are read from."""
        return self.pointer(self.local_space)

    def local_view(self, slot: str, array_type: str, element: str) -> str:
        """The instruction that views the local array at `slot`, of `array_type`, as a pointer to its `element`s."""
        return f"getelementptr {element}, {self.pointer(self.local_space)} {slot}, i64 0"

    def refuse(self, feature: str, reason: str, instead: str, span: Span | None = None) -> TargetError:
        """The named refusal of `feature` on this target, with the reason and the way out."""
        return TargetError(feature, self.target_name, reason, instead, span=span)

    @property
    def target_name(self) -> str:
        return self.target.arch


class NVVM(Dialect):
    """NVIDIA's NVVM IR: opaque pointers, `ptx_kernel` functions and the `llvm.nvvm` intrinsics libNVVM compiles."""

    name = "nvvm"
    native_symbols = ("",)
    triple = NVVM_TRIPLE
    datalayout = NVVM_DATALAYOUT
    local_space = NVVM_LOCAL_SPACE
    kernel_header = "ptx_kernel"
    syncscopes = MappingProxyType({"block": "block", "device": "device"})

    @property
    def target_name(self) -> str:
        return NVVM_TARGET

    header_half = True
    fast_forms = MappingProxyType(
        {
            "cos": "__nv_fast_cosf",
            "div": "__nv_fast_fdividef",
            "exp": "__nv_fast_expf",
            "exp10": "__nv_fast_exp10f",
            "exp2": "llvm.nvvm.ex2.approx.f",
            "exp2_ftz": "llvm.nvvm.ex2.approx.ftz.f",
            "log": "__nv_fast_logf",
            "log10": "__nv_fast_log10f",
            "log2": "__nv_fast_log2f",
            "pow": "__nv_fast_powf",
            "recip": "llvm.nvvm.rcp.approx.ftz.f",
            "rsqrt": "llvm.nvvm.rsqrt.approx.f",
            "sin": "__nv_fast_sinf",
            "sqrt": "llvm.nvvm.sqrt.approx.f",
            "tan": "__nv_fast_tanf",
            "tanh": "llvm.nvvm.tanh.approx.f",
        }
    )

    def libm(self, name: str, bits: int) -> str:
        return f"__nv_{name}" if bits == 64 else f"__nv_{name}f"

    def nan_extremum(self, fn: Fn) -> str | None:
        """`max.NaN.f32` and `min.NaN.f32` from sm_80 on, each one `FMNMX` that orders -0 below +0.

        A NaN in either operand gives the canonical NaN."""
        target = self.target
        if not isinstance(target, NV) or target.sm < 80:
            return None
        return f"llvm.nvvm.f{'max' if fn is Fn.MAXIMUM else 'min'}.nan.f"

    def barrier(self, function: Function) -> None:
        function.call("llvm.nvvm.barrier0", "void", ())

    def sleep(self, function: Function, nanoseconds: str) -> None:
        function.invoke("llvm.nvvm.nanosleep", "void", (("i32", nanoseconds),))

    def tail(self, named: Sequence[str], kernels: Sequence[Function], threads: int, nodes: Nodes) -> list[str]:
        """The NVVM IR version as `!0`, the line tables' lines, then the `!nvvm.annotations` line that bounds each
        kernel's block to the threads of the launch, so ptxas does not allocate registers for the largest block."""
        version = ", ".join(f"i32 {field}" for field in NVVM_IR_VERSION)
        head = ["!nvvmir.version = !{!0}", f"!0 = !{{{version}}}", *named]
        if not threads:
            return head
        bounds = ", ".join(
            nodes(f'!{{ptr @{llvm_name(k.name)}, !"maxntidx", i32 {threads}, !"maxntidy", i32 1, !"maxntidz", i32 1}}')
            for k in kernels
        )
        return [*head, f"!nvvm.annotations = !{{{bounds}}}"]

    def sreg(self, function: Function, register: str, axis: str) -> str:
        return function.call(f"llvm.nvvm.read.ptx.sreg.{register}.{axis}", "i32", ())

    def local_view(self, slot: str, array_type: str, element: str) -> str:
        return f"addrspacecast {self.pointer(0)} {slot} to {self.pointer(self.local_space)}"


class AIR(Dialect):
    """Apple's AIR: LLVM IR with typed pointers in the Metal address spaces (1 device, 2 constant, 3 threadgroup), no
    `contract` flags, the thread coordinates as kernel arguments and the `air.*` intrinsics."""

    name = "air"
    triple = AIR_TRIPLE
    datalayout = AIR_DATALAYOUT
    local_space = AIR_LOCAL_SPACE
    typed = True
    foreign_symbols = ("llvm.nvvm.",)
    foreign_refusal = (
        "it is an NVIDIA intrinsic, and the AIR printer has no Metal spelling for it yet",
        "launch on an NVIDIA device, or use a form the AIR printer lowers today",
    )
    native_symbols = ("llvm.", "air.", AIR_LINKED)
    external_refusal = (
        "it is an external function, and the AIR printer links no library, so Metal cannot resolve it",
        "use a form the AIR printer lowers today: a generic LLVM intrinsic or a Metal air.* function",
    )
    zero_sign_kept = frozenset({"atan", "sinpi", "tanpi"})
    native_half = True
    zero_sign_kept_half = frozenset({"sin", "tan", "asin"})
    fast_forms = MappingProxyType(
        {
            **{f: f"air.fast_{f}.f32" for f in ("cos", "exp", "exp2", "log2", "rsqrt", "sin", "sqrt", "tan")},
            "recip": "fdiv fast float 1.0",
        }
    )
    product_by_quotient = frozenset({I64, U64})
    divided_in_software = frozenset({I64, U64})
    constant_space = CONSTANT_SPACE

    def pointer(self, space: int) -> str:
        return f"i8 addrspace({space})*" if space else "i8*"

    def element_type(self, space: int, element: str) -> str:
        return f"{element} addrspace({space})*" if space else f"{element}*"

    def typed_pointer(self, function: Function, space: int, element: str, pointer: str) -> str:
        typed = self.element_type(space, element)
        return f"{typed} {function.compute(f'bitcast {self.pointer(space)} {pointer} to {typed}')}"

    def libm(self, name: str, bits: int) -> str:
        """The precise `air.*` function of `name` in single precision, or its half form at 16 bits: the same name with
        `.f16`."""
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
        typed = self.element_type(space, element)
        array = function.compute(f"bitcast {self.pointer(space)} {base} to {typed}")
        return f"{typed} {function.compute(f'getelementptr {element}, {typed} {array}, {index_type} {linear}')}"

    def barrier(self, function: Function) -> None:
        function.invoke(
            "air.wg.barrier",
            "void",
            (("i32", str(AIR_BARRIER_FLAGS)), ("i32", str(AIR_BARRIER_ORDER)), ("i32", str(AIR_BARRIER_SCOPE))),
        )

    def atomic_fadd(self, function: Function, pointer: str, operand: str) -> str | None:
        """Metal's relaxed atomic add, seen by the threads that share the memory.

        An `atomicrmw fadd` of threadgroup memory compiles too, and leaves the memory as it was (2026-12-24)."""
        kind, name = pointer.rsplit(" ", 1)
        where, scope = ("local", "block") if f"addrspace({THREADGROUP_SPACE})" in kind else ("global", "device")
        modes = (("i32", "0"), ("i32", str(AIR_FENCE_SCOPES[scope])), ("i32", "0"), ("i1", "false"))
        return function.invoke(f"air.atomic.{where}.add.f32", "float", ((kind, name), ("float", operand), *modes))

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

    def attributes(self, symbol: str) -> str:
        """A barrier and a SIMD-group collective are `convergent`, as Metal's compiler declares them.

        Metal links the functions of a tile product when it builds the pipeline."""
        if symbol.startswith(AIR_LINKED):
            return ' convergent nounwind section "air.externally_defined"'
        if symbol.startswith(AIR_FACTS):
            return " nounwind readnone willreturn"
        return " convergent nounwind willreturn" if symbol.startswith(AIR_COOPERATIVE) else ""

    def tail(self, named: Sequence[str], kernels: Sequence[Function], threads: int, nodes: Nodes) -> list[str]:
        """The named metadata Metal reads: each kernel with the node of each argument, the AIR and Metal versions, the
        compile options and the module's limits."""
        empty = nodes("!{}")
        entries = []
        for kernel in kernels:
            arguments = [nodes(self._argument(index, p)) for index, p in enumerate(kernel.arguments)]
            signature = ", ".join(parameter.type for parameter in kernel.arguments)
            listed = nodes(f"!{{{', '.join(arguments)}}}")
            entries.append(nodes(f"!{{void ({signature})* @{llvm_name(kernel.name)}, {empty}, {listed}}}"))
        version = nodes("!{" + ", ".join(f"i32 {field}" for field in AIR_VERSION) + "}")
        language = nodes(f'!{{!"Metal", {", ".join(f"i32 {field}" for field in METAL_VERSION)}}}')
        options = [nodes(f'!{{!"air.compile.{option}"}}') for option in ("denorms_disable", "fast_math_disable")]
        flags = [nodes('!{i32 1, !"wchar_size", i32 4}')]
        flags += [nodes(f'!{{i32 7, !"{key}", i32 {count}}}') for key, count in AIR_LIMITS]
        return [
            f"!air.kernel = !{{{', '.join(entries)}}}",
            f"!air.version = !{{{version}}}",
            f"!air.language_version = !{{{language}}}",
            f"!air.compile_options = !{{{', '.join(options)}}}",
            f"!llvm.module.flags = !{{{', '.join(flags)}}}",
        ]

    @staticmethod
    def _argument(index: int, parameter: Parameter) -> str:
        """The node Metal reads for argument `index`: an `air.buffer` node for a buffer, or the attribute node of a
        system value. Every AIR argument carries its metadata, so one without it is a printer bug and is refused."""
        if parameter.air is None:
            raise TypeError(f"the AIR argument {parameter.name} has no argument metadata")
        meta = parameter.air
        if meta.system is not None:
            return (
                f'!{{i32 {index}, !"air.{meta.system}", !"air.arg_type_name", !"{meta.type_name}", '
                f'!"air.arg_name", !"{meta.system}"}}'
            )
        fields = [f"i32 {index}", '!"air.buffer"']
        if meta.buffer_size is not None:
            fields += ['!"air.buffer_size"', f"i32 {meta.buffer_size}"]
        fields += [
            '!"air.location_index"',
            f"i32 {index}",
            "i32 1",
            f'!"{meta.access}"',
            '!"air.address_space"',
            f"i32 {meta.space}",
            '!"air.arg_type_name"',
            f'!"{meta.type_name}"',
        ]
        return f"!{{{', '.join(fields)}}}"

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


HOST_COORDINATES = ("tid", "ctaid", "ntid", "nctaid")


class HOST(Dialect):
    """The host CPU's LLVM IR, which llvmlite JIT-compiles for this machine. Pointers are opaque, the kernel is a plain
    function, and its C library calls are the host's own."""

    name = "host"
    local_space = 0
    grid_loops = True
    shared_arguments = True
    foreign_symbols = ("llvm.nvvm.", "air.", "__nv_")
    foreign_refusal = (
        "it belongs to a GPU vendor, and the CPU backend prints no spelling for it",
        "use a generic LLVM intrinsic or a C library function, which the CPU backend lowers",
    )
    native_symbols = ("",)
    sign_bit_by_difference = True

    @property
    def bfloat_by_bits(self) -> bool:
        """An x86 CPU before AVX512-BF16 has no f32 to bfloat instruction: LLVM calls `__truncsfbf2` a value there."""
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

    def libm(self, name: str, bits: int) -> str:
        """The C library function of `name`: `name` for float64 and `namef` for float32. A function the C library has no
        precise form of is refused by name."""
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

    def barrier(self, function: Function) -> None:
        """The thread waits here for its block: it suspends, and the grid loop runs the block's threads in rounds until
        each has reached this barrier (`Function.suspend`)."""
        function.suspend()

    def sreg(self, function: Function, register: str, axis: str) -> str:
        if register not in HOST_COORDINATES:
            raise self.refuse(
                f"the {register} coordinate",
                "the CPU backend models the thread and block coordinates only",
                "read the position from an `items` or `tiles` loop, which the CPU backend lowers",
            )
        return function.coordinate(f"{register}.{axis}")


class SPIRV(Dialect):
    """OpenCL-flavored SPIR-V as LLVM's SPIR-V backend reads it, for the Level Zero driver of an Intel GPU: opaque
    pointers in the OpenCL address spaces (1 global, 2 constant, 3 shared local), `spir_kernel` functions whose
    sub-group is fixed at the target's warp, the `llvm.spv` and `__spirv_BuiltIn*` coordinates, and the OpenCL.std
    functions by their mangled OpenCL names."""

    name = "spirv"
    triple = SPIRV_TRIPLE
    kernel_header = "spir_kernel"
    syncscopes = MappingProxyType({"block": "workgroup", "device": "device"})
    datalayout = SPIRV_DATALAYOUT
    local_space = 0
    foreign_symbols = ("llvm.nvvm.", "air.", "__nv_")
    foreign_refusal = (
        "it belongs to another GPU vendor, and the SPIR-V printer has no Level Zero spelling for it",
        "use a generic LLVM intrinsic or a krn function the SPIR-V printer lowers",
    )
    native_symbols = ("llvm.", "_Z")
    external_refusal = (
        "it is an external function, and the SPIR-V printer links no library, so the driver cannot resolve it",
        "use a form the SPIR-V printer lowers today: a generic LLVM intrinsic or an OpenCL.std function",
    )
    native_half = True
    constant_space = CONSTANT_SPACE
    pairs_misread_doubles = True
    product_by_quotient = frozenset({I32, I64, U32, U64})
    zero_sign_kept = frozenset({"expm1"})

    @property
    def target_name(self) -> str:
        return SPIRV_TARGET

    def libm(self, name: str, bits: int) -> str:
        """The OpenCL.std function of `name` by its mangled OpenCL C name (`_Z3expf`, `_Z5ldexpfi`), which LLVM's SPIR-V
        backend turns into one `OpExtInst`. A name OpenCL.std lacks is refused by name."""
        name = {"abs": "fabs"}.get(name, name)
        if name not in OPENCL_LIBM:
            raise self.refuse(
                f"the {name} function",
                "OpenCL.std, the one extended instruction set the Level Zero driver takes, has no form of it",
                "compose the result from the functions OpenCL.std has, such as exp, log, pow and sqrt",
            )
        code = SPIRV_FLOATS[bits]
        return f"_Z{len(name)}{name}{code}{SPIRV_LIBM_SECOND.get(name, '').replace('f', code)}"

    def barrier(self, function: Function) -> None:
        control_barrier(function, SPIRV_WORKGROUP)

    def fence(self, function: Function, order: str, scope: str) -> None:
        """`OpMemoryBarrier` over the block's and the device's memory. LLVM's own `fence` names no memory in SPIR-V, and
        the driver then orders none by it."""
        operands = (("i32", str(SPIRV_FENCE_SCOPES[scope])), ("i32", str(SPIRV_MEMORY | SPIRV_ORDERS[order])))
        function.invoke(SPIRV_FENCE, "void", operands)

    def definition(self, kernel: Function, threads: int, nodes: Nodes) -> str:
        """The kernel's sub-group, fixed at the target's warp: the driver would otherwise choose its width for each
        kernel (16 or 32 lanes on Xe2), and the lane indices, shuffles and votes krn prints count the target's warp.
        The node is written inline, since the emitter drops the numbered ones (`spirv.spirv`)."""
        return f" !intel_reqd_sub_group_size !{{i32 {self.target.warp_size}}}"

    def attributes(self, symbol: str) -> str:
        """A barrier and a sub-group collective are `convergent`, so no pass moves them across a branch."""
        return " convergent nounwind" if symbol.startswith(SPIRV_COOPERATIVE) else ""

    def sreg(self, function: Function, register: str, axis: str) -> str:
        if register not in SPIRV_SYSTEM_VALUES:
            raise self.refuse(
                f"the {register} coordinate",
                "SPIR-V names no built-in for this register, which belongs to NVIDIA's clusters",
                "use the thread, block and grid coordinates, which SPIR-V names",
            )
        wide = function.invoke(SPIRV_SYSTEM_VALUES[register], "i64", (("i32", str(AXES[axis])),))
        return function.compute(f"trunc i64 {wide} to i32")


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
