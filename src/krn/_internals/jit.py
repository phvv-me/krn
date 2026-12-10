import ctypes
import platform
import re
import sys
import sysconfig
from functools import cache
from typing import TYPE_CHECKING

from ..errors import CompileFailure, TargetError
from .dataclass import value

if TYPE_CHECKING:
    import llvmlite
    import llvmlite.binding as llvm
else:
    try:
        import llvmlite
        import llvmlite.binding as llvm
    except ImportError:
        llvmlite = None
        llvm = None

REMEDY = "install the cpu extra, krn[cpu], which adds llvmlite"
COMPILER_RUNTIME = {"Linux": "libgcc_s.so.1"}
OPTIMIZATION = 3
ADDRESS_SPACE = re.compile(r" addrspace\(\d+\)")


@value
class Host:
    """This machine's LLVM target and the releases that compile for it."""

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
    """The host target, read once, after LLVM's process-wide setup.

    The native target and assembly printer are registered, and the SLP vectorizer is kept to packing values side by
    side, without its horizontal reductions: on a loop-carried chain, a bitwise CRC's eight steps a byte, it reduced
    four of them across a vector, moving the state into a vector register and back each byte, and H2's crc32 took twice
    as long on Grace and gold (roadmap/upstream, T8). The option is LLVM's for the whole process, so any other llvmlite
    user in it compiles without them too."""
    if llvm is None:
        raise TargetError(
            "the CPU target",
            "the cpu backend",
            "llvmlite is not installed, so this machine's LLVM target cannot be read",
            REMEDY,
        )
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    llvm.set_option("krn", "-slp-vectorize-hor=false")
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
    """The module text with its metadata removed: LLVM aborts the process, rather than returning, when a module that
    carries debug information is broken, so the verifier checks the same instructions without it and a refusal stays a
    named error. Every node goes, so every attachment that names one goes too (`!dbg`, a loop's `!llvm.loop`)."""
    kept = [line for line in text.splitlines() if not line.startswith("!")]
    return re.sub(r",? ![A-Za-z][\w.]* !\d+", "", "\n".join(kept))


def _flat(text: str) -> str:
    """The module text in the one address space a CPU has.

    The kernel printers name NVVM's spaces (global 1, shared 3), and LLVM 22 aborts the process generating code for
    AArch64 SVE from an interleaved load in any space but 0 (llvm/llvm-project#183265, fixed for LLVM 23): a cast
    between spaces becomes the no-op bitcast it is here, and the parser renames an intrinsic named for a space."""
    return ADDRESS_SPACE.sub("", text).replace("addrspacecast", "bitcast")


@cache
def _runtime() -> None:
    """Load the compiler runtime into the process, so a helper that LLVM's code generation calls by name resolves, such
    as `__truncsfbf2` for a bfloat on an x86 CPU without AVX512-BF16: the JIT leaves a function it cannot find at
    address zero, and a call to it crashes."""
    if (name := COMPILER_RUNTIME.get(platform.system())) is not None:
        ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)


def compile(text: str, entry: str, arguments: int, level: int | None = None) -> llvm.ExecutionEngine:
    """The engine that holds the native code of the module `text`, finalized. Its functions are found by name with
    `get_function_address`, and the engine must outlive every call to them."""
    _runtime()
    layout, text = host(), _flat(text)
    try:
        llvm.parse_assembly(_without_debug(text)).verify()
    except RuntimeError as error:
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
            "keep the source by including source in debug.keep and report it with the log",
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
    module = llvm.parse_assembly(_flat(text))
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
    no pipeline runs, which is the default and is unchanged.

    The SLP vectorizer runs from level 2, as clang runs it, where llvmlite's options leave it off. A tile's unrolled
    columns are straight-line code the loop vectorizer never sees: a stacked product's 16 by 16 tile on the M4 Pro
    CPU ran scalar `fmadd` at 100 GFLOP/s and vector `fmla` at 200 with it, in every float type."""
    if level is None:
        return
    tuning = llvm.create_pipeline_tuning_options(speed_level=level)
    tuning.slp_vectorization = level >= 2
    builder = llvm.create_pass_builder(machine, tuning)
    builder.getModulePassManager().run(module, builder)
