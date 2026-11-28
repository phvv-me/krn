"""The host of the CPU backend: this machine's LLVM target, which the printed module names, and the in-process JIT that
compiles a module to native code. llvmlite is the optional `cpu` extra, so the module imports anywhere and the backend
reports the missing package by name."""

import ctypes
import platform
import re
import sys
import sysconfig
from functools import cache
from typing import TYPE_CHECKING

from ..errors import CompileFailure, TargetError
from .dataclass import value

if TYPE_CHECKING:  # the checkers read the library's types; at run time the cpu extra may be absent
    import llvmlite
    import llvmlite.binding as llvm
else:
    try:
        import llvmlite
        import llvmlite.binding as llvm
    except ImportError:  # the cpu extra is not installed: every use of this module names the extra
        llvmlite = None
        llvm = None

REMEDY = "install the cpu extra, krn[cpu], which adds llvmlite"
# the library of the compiler runtime LLVM's code generation calls by name, by system; macOS keeps it in libSystem
COMPILER_RUNTIME = {"Linux": "libgcc_s.so.1"}
# The speed level of the IR pipeline and of the code generation where `compile.cpu.opt` names none. Measured on the
# M4 Pro, 2026-11-19: level 3 adds nothing to the first launch (51 ms against 57 ms for a small kernel, 873 ms
# against 867 ms for one of gamma, erfc and digamma, which capture dominates), and a branch-free `exp` of 4.2
# million halves takes 0.61 ms where level 2 takes 1.12 ms.
OPTIMIZATION = 3


@value
class Host:
    """This machine's LLVM target and the releases that compile for it. The capability receipt of the CPU backend pins
    these fields: the operating system, architecture and Python ABI, the llvmlite and LLVM releases, and the triple,
    DataLayout and CPU that the printed module names and the JIT generates code for."""

    system: str
    architecture: str
    python_abi: str
    llvmlite_version: str
    llvm_version: str
    triple: str
    datalayout: str
    cpu: str
    features: str


def available() -> bool:
    """Whether llvmlite is installed, so the host can be read and a module compiled."""
    return llvm is not None


@cache
def _process() -> ctypes.CDLL:
    return ctypes.CDLL(None)


def exports(symbol: str) -> bool:
    """Whether the running process exports `symbol`. The JIT leaves an external function it cannot find at address zero,
    so a call to one crashes the process: a symbol this is False for is refused before anything is compiled."""
    return hasattr(_process(), symbol)


@cache
def host() -> Host:
    """The host target, read once. LLVM's native target and assembly printer are registered before it is read."""
    if llvm is None:
        raise TargetError(
            "the CPU target",
            "the cpu backend",
            "llvmlite is not installed, so this machine's LLVM target cannot be read",
            REMEDY,
        )
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    triple, cpu = llvm.get_default_triple(), llvm.get_host_cpu_name()
    features = llvm.get_host_cpu_features().flatten()
    machine = llvm.Target.from_triple(triple).create_target_machine(cpu=cpu, features=features, jit=True)
    return Host(
        system=f"{platform.system()} {platform.release()}",
        architecture=platform.machine(),
        python_abi=sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag or "",
        llvmlite_version=llvmlite.__version__,
        llvm_version=".".join(str(part) for part in llvm.llvm_version_info),
        triple=triple,
        datalayout=str(machine.target_data),
        cpu=cpu,
        features=features,
    )


def _without_debug(text: str) -> str:
    """The module text with its debug metadata removed: LLVM aborts the process, rather than returning, when a module
    that carries debug information is broken, so the verifier checks the same instructions without it and a refusal
    stays a named error. The module that is compiled keeps its line tables."""
    kept = [line for line in text.splitlines() if not line.startswith("!")]
    return re.sub(r",? !dbg !\d+", "", "\n".join(kept))


@cache
def _runtime() -> None:
    """Load the compiler runtime into the process, so a helper that LLVM's code generation calls by name resolves,
    such as `__truncsfbf2` for a bfloat on an x86 CPU without AVX512-BF16: the JIT leaves a function it cannot find at
    address zero, and a call to it crashes. It was found before only when a CUDA library had loaded it first."""
    if (name := COMPILER_RUNTIME.get(platform.system())) is not None:
        ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)


def compile(text: str, entry: str, arguments: int, level: int | None = None) -> llvm.ExecutionEngine:
    """The engine that holds the native code of the module `text`, finalized. Its functions are found by name with
    `get_function_address`, and the engine must outlive every call to them. `entry` must take `arguments` parameters:
    the caller passes exactly that many, so a module and its call that disagree are refused here, before a call can read
    a register that was never set. `level` is the speed level of the IR pipeline and the code generation, None for the
    default."""
    _runtime()
    layout = host()
    # the debug text is parsed only once it verifies: LLVM aborts the process on a broken module with debug information
    try:
        llvm.parse_assembly(_without_debug(text)).verify()
    except RuntimeError as error:
        # a barrier inside an expression breaks the dominance the phase split needs; any other refusal is the printer's
        if "does not dominate" in str(error):
            raise TargetError(
                "the printed module of a kernel with block barriers",
                "the cpu backend (llvmlite JIT)",
                f"the LLVM verifier refused it: {error}",
                "move each block barrier to a statement of its own, outside any expression, or launch on NV or Apple",
            ) from error
        raise CompileFailure(
            "the printed module",
            "the cpu backend (llvmlite JIT)",
            "the LLVM verifier refused the printed IR, which is a printer defect",
            "keep the source with KRN_DEBUG_KEEP=source and report it with the log",
            str(error),
        ) from error
    module = llvm.parse_assembly(text)
    if (taken := len(list(module.get_function(entry).arguments))) != arguments:
        raise RuntimeError(
            f"the printed entry {entry} takes {taken} arguments but the launch passes {arguments}: the module and its "
            "call disagree on the ABI, which is a printer or backend defect"
        )
    for function in module.functions:
        if function.is_declaration and not function.name.startswith("llvm.") and not exports(function.name):
            raise TargetError(
                f"the call to {function.name}",
                "the cpu backend (llvmlite JIT)",
                f"this host's C library exports no {function.name}, so the call would jump to address zero and crash",
                "use a form this host exports, or launch the kernel on NV or Apple",
            )
    machine = _machine(layout, level)
    _optimize(module, machine, level)
    engine = llvm.create_mcjit_compiler(module, machine)
    engine.finalize_object()
    return engine


def assembly(text: str, level: int | None) -> str:
    """The native assembly that `compile` generates for the module `text` at `level`: the same pipeline and target
    machine, so the text is what the JIT runs."""
    layout = host()
    module = llvm.parse_assembly(text)
    machine = _machine(layout, level)
    _optimize(module, machine, level)
    return machine.emit_assembly(module)


def _machine(layout: Host, level: int | None) -> llvm.TargetMachine:
    """The target machine of this host. With no level it generates code at OPTIMIZATION, as it always has; a level sets
    the code generation's level too, so the native code and the IR pipeline agree."""
    return llvm.Target.from_triple(layout.triple).create_target_machine(
        cpu=layout.cpu, features=layout.features, opt=OPTIMIZATION if level is None else level, jit=True
    )


def _optimize(module: llvm.ModuleRef, machine: llvm.TargetMachine, level: int | None) -> None:
    """Run the IR optimization pipeline of speed `level` over `module`, built by LLVM's new pass manager. With no level
    no pipeline runs, which is the default and is unchanged."""
    if level is None:
        return
    builder = llvm.create_pass_builder(machine, llvm.create_pipeline_tuning_options(speed_level=level))
    builder.getModulePassManager().run(module, builder)
