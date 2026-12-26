from types import MappingProxyType
from typing import TYPE_CHECKING

from .dialect import AXES, Dialect

if TYPE_CHECKING:
    from .function import Function, Nodes

AMDGPU_TRIPLE = "amdgcn-amd-amdhsa"
AMDGPU_DATALAYOUT = (
    "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48"
    "-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048"
    "-n32:64-S32-A5-G1-ni:7:8:9"
)
PRIVATE_SPACE = 5
KERNARG_SPACE = 4
HIDDEN = {"nctaid": (0, 32), "ntid": (12, 16)}
SLEEP_SHIFT = 6


class AMDGPU(Dialect):
    """AMD's LLVM IR for an HSA code object: opaque pointers, `amdgpu_kernel` functions, stack slots in the private
    space (5), the coordinates of `llvm.amdgcn` and of the hidden arguments, and `__ocml_*` for libm. Its atomics take
    the system scope, the default, since the shared printer names NVIDIA's scopes."""

    name = "amdgpu"
    triple = AMDGPU_TRIPLE
    datalayout = AMDGPU_DATALAYOUT
    local_space = PRIVATE_SPACE
    stack_space = PRIVATE_SPACE
    native_half = True
    unrolled_operations = 1024
    kernel_header = "amdgpu_kernel"
    foreign_symbols = ("llvm.nvvm.", "__nv_", "air.")
    foreign_refusal = (
        "it is another vendor's intrinsic, and the amdgpu printer has no AMD spelling for it",
        "launch on that vendor's device, or use a form krn lowers on every target",
    )
    native_symbols = ("llvm.", "__ocml_")
    external_refusal = (
        "it is an external function, and an AMD code object links AMD's device library (ocml) alone",
        "use a generic LLVM intrinsic or a krn.math function",
    )
    zero_sign_kept = frozenset({"expm1", "log1p"})
    zero_sign_kept_half = frozenset({"expm1"})
    syncscopes = MappingProxyType({"block": "workgroup", "device": "agent"})
    fast_forms = MappingProxyType(
        {
            "exp2": "llvm.amdgcn.exp2.f32",
            "log2": "llvm.amdgcn.log.f32",
            "recip": "llvm.amdgcn.rcp.f32",
            "rsqrt": "llvm.amdgcn.rsq.f32",
            "sqrt": "llvm.amdgcn.sqrt.f32",
        }
    )

    def libm(self, name: str, bits: int) -> str:
        """The function of ocml, or LLVM's own `ldexp`, which is one instruction."""
        return f"llvm.ldexp.f{bits}.i32" if name == "ldexp" else f"__ocml_{name}_f{bits}"

    def halved(self, function: Function, value: str, half: str) -> str:
        """The float `value` rounded to `half`, from its canonical form.

        LLVM 22 folds the product that made the float into one instruction, which rounds once where the program
        rounds twice, and turns -0.0 into +0.0 (docs/upstream/llvm-amdgpu-half-product). The canonical form of a
        product is the product, and keeps the two apart."""
        whole = function.call("llvm.canonicalize.f32", "float", (value,))
        return super().halved(function, whole, half)

    def barrier(self, function: Function) -> None:
        """`s_barrier` between a release and an acquire of the workgroup, so the group's writes before it are seen by
        its reads after it."""
        function.emit('fence syncscope("workgroup") release')
        function.call("llvm.amdgcn.s.barrier", "void", ())
        function.emit('fence syncscope("workgroup") acquire')

    def sleep(self, function: Function, nanoseconds: str) -> None:
        units = function.compute(f"lshr i32 {nanoseconds}, {SLEEP_SHIFT}")
        function.invoke("llvm.amdgcn.s.sleep.var", "void", (("i32", units),))

    def definition(self, kernel: Function, threads: int, nodes: Nodes) -> str:
        """The threads of a block, and an order of instructions for speed.

        A kernel launched with `threads` threads a block is bounded to them, so the register allocator does not reserve
        for the 1,024 a block may hold. LLVM orders the instructions of an AMD kernel for few registers unless told, so
        that more waves fit, and krn plans the waves itself. `max-ilp` took attention over 4,000 keys from 4,850 to
        3,300 us and the norms of 100,000 rows of 30 from 40 to 17 (R9700, 2026-12-25). Past `unrolled_operations` it
        spills registers to memory, and a product of 100 rows went from 25 to 69."""
        bound = f' "amdgpu-flat-work-group-size"="1,{threads}"' if threads else ""
        return f'{bound} "amdgpu-sched-strategy"="max-ilp"'

    def sreg(self, function: Function, register: str, axis: str) -> str:
        """The thread and block ids from `llvm.amdgcn`, and the block's threads and the grid's blocks from the hidden
        arguments HIP writes after the kernel's own."""
        match register:
            case "tid":
                return function.call(f"llvm.amdgcn.workitem.id.{axis}", "i32", ())
            case "ctaid":
                return function.call(f"llvm.amdgcn.workgroup.id.{axis}", "i32", ())
            case "ntid" | "nctaid":
                offset, bits = HIDDEN[register]
                return self._hidden(function, offset + AXES[axis] * bits // 8, bits)
        raise self.refuse(
            f"the {register} coordinate",
            "AMD GPUs launch no thread-block clusters, so no register names a block's place in one",
            "use the thread, block and grid coordinates",
        )

    @staticmethod
    def _hidden(function: Function, offset: int, bits: int) -> str:
        """The hidden argument of `bits` bits at byte `offset`, as an i32."""
        base = function.call("llvm.amdgcn.implicitarg.ptr", f"ptr addrspace({KERNARG_SPACE})", ())
        field = function.compute(f"getelementptr i8, ptr addrspace({KERNARG_SPACE}) {base}, i64 {offset}")
        value = function.compute(f"load i{bits}, ptr addrspace({KERNARG_SPACE}) {field}, align {bits // 8}")
        return value if bits == 32 else function.compute(f"zext i{bits} {value} to i32")
