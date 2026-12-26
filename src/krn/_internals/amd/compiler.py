import ctypes
import re
import sys
from collections import defaultdict
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

from ...errors import CompileFailure, TargetError
from ..announce import COMPILES, announced
from ..il.llvm.amdgpu import HASTE
from ..jit import _without_debug

if TYPE_CHECKING:
    import llvmlite.binding as llvm
else:
    try:
        import llvmlite.binding as llvm
    except ImportError:
        llvm = None

TRIPLE = "amdgcn-amd-amdhsa"
OPTIMIZATION = 3
LIBRARIES = ("libamd_comgr.so.3", "libamd_comgr.so")
REMEDY = "install llvmlite, which krn[amd] adds, and ROCm's code object manager (libamd_comgr)"
RELOCATABLE, EXECUTABLE, LINK = 0x7, 0x8, 0x7
MATH_LIBRARY = "amdgcn/bitcode/ocml.bc"
MATH_ROOTS = (sys.prefix, "/opt/rocm", "/usr/lib/x86_64-linux-gnu")
HASTY_REGISTERS = 192
LINE = re.compile(r"^  (?:(%[\w.$-]+) = (?!icmp|fcmp|extractelement|phi))?(.*)$", re.MULTILINE)
NAME = re.compile(r"%[\w.$-]+")
VECTOR = re.compile(r"load <(\d+) x (half|bfloat)?")


class Handle(ctypes.Structure):
    """A COMGR handle (`amd_comgr_data_t` and its kin), a struct of one 64-bit word passed by value."""

    _fields_ = [("handle", ctypes.c_uint64)]


VOID, SIZE, KIND, TEXT = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_char_p
SIGNATURES = {
    "amd_comgr_create_data_set": (VOID,),
    "amd_comgr_destroy_data_set": (Handle,),
    "amd_comgr_create_action_info": (VOID,),
    "amd_comgr_destroy_action_info": (Handle,),
    "amd_comgr_create_data": (KIND, VOID),
    "amd_comgr_release_data": (Handle,),
    "amd_comgr_set_data": (Handle, SIZE, TEXT),
    "amd_comgr_set_data_name": (Handle, TEXT),
    "amd_comgr_data_set_add": (Handle, Handle),
    "amd_comgr_action_info_set_isa_name": (Handle, TEXT),
    "amd_comgr_do_action": (KIND, Handle, Handle, Handle),
    "amd_comgr_action_data_get_data": (Handle, KIND, SIZE, VOID),
    "amd_comgr_get_data": (Handle, VOID, VOID),
    "amd_comgr_status_string": (KIND, VOID),
}


class COMGRError(RuntimeError):
    """A COMGR call returned a status other than success."""


class COMGR:
    """AMD's code object manager through ctypes: the link of a relocatable object into the HSA code object HIP loads.
    Out-parameters are passed by address."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self._library = library
        for name, arguments in SIGNATURES.items():
            getattr(library, name).argtypes = arguments

    def _call(self, name: str, *arguments: int | bytes | Handle | None) -> None:
        if status := getattr(self._library, name)(*arguments):
            text = ctypes.c_char_p()
            self._library.amd_comgr_status_string(status, ctypes.addressof(text))
            raise COMGRError(f"{name} returned {status}: {(text.value or b'').decode()}")

    def link(self, relocatable: bytes, arch: str) -> bytes:
        """The executable code object of the relocatable object `relocatable` for `arch`."""
        inputs, outputs, info, data, result = Handle(), Handle(), Handle(), Handle(), Handle()
        size = ctypes.c_size_t()
        try:
            self._call("amd_comgr_create_data_set", ctypes.addressof(inputs))
            self._call("amd_comgr_create_data_set", ctypes.addressof(outputs))
            self._call("amd_comgr_create_action_info", ctypes.addressof(info))
            self._call("amd_comgr_create_data", RELOCATABLE, ctypes.addressof(data))
            self._call("amd_comgr_set_data", data, len(relocatable), relocatable)
            self._call("amd_comgr_set_data_name", data, b"krn.o")
            self._call("amd_comgr_data_set_add", inputs, data)
            self._call("amd_comgr_action_info_set_isa_name", info, f"{TRIPLE}--{arch}".encode())
            self._call("amd_comgr_do_action", LINK, info, inputs, outputs)
            self._call("amd_comgr_action_data_get_data", outputs, EXECUTABLE, 0, ctypes.addressof(result))
            self._call("amd_comgr_get_data", result, ctypes.addressof(size), None)
            image = ctypes.create_string_buffer(size.value)
            self._call("amd_comgr_get_data", result, ctypes.addressof(size), ctypes.addressof(image))
            return image.raw
        except COMGRError as error:
            raise CompileFailure(
                "linking the code object", arch, str(error), "report the kernel to krn", str(error)
            ) from error
        finally:
            for each in (data, result):
                if each.handle:
                    self._library.amd_comgr_release_data(each)
            for each in (inputs, outputs):
                if each.handle:
                    self._library.amd_comgr_destroy_data_set(each)
            if info.handle:
                self._library.amd_comgr_destroy_action_info(info)


@cache
def comgr() -> COMGR:
    """COMGR, loaded once; a TargetError naming the remedy where it is not installed."""
    for name in LIBRARIES:
        try:
            return COMGR(ctypes.CDLL(name))
        except OSError:
            continue
    raise TargetError(
        "linking an AMD code object", "the hip backend", f"none of {', '.join(LIBRARIES)} loads here", REMEDY
    )


@cache
def machine(arch: str) -> llvm.TargetMachine:
    """LLVM's target machine of `arch`, made once after LLVM's targets are registered."""
    if llvm is None:
        raise TargetError("compiling for an AMD GPU", arch, "llvmlite is not installed", REMEDY)
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    return llvm.Target.from_triple(TRIPLE).create_target_machine(cpu=arch, features="", opt=OPTIMIZATION)


def code_object(text: str, arch: str) -> bytes:
    """The HSA code object of the module `text` for `arch`: llvmlite's code generation, then COMGR's link."""
    with announced(COMPILES, "", "optimize", text=text):
        module = _optimized(text, arch)
    with announced(COMPILES, "", "generate machine code", text=text):
        relocatable = machine(arch).emit_object(module)
    with announced(COMPILES, "", "link"):
        return comgr().link(relocatable, arch)


def assembly(text: str, arch: str) -> str:
    """The AMDGPU assembly of the module `text` for `arch`, as the code object holds it."""
    return machine(arch).emit_assembly(_optimized(text, arch))


def _optimized(text: str, arch: str) -> llvm.ModuleRef:
    """The module `text` after LLVM's O3 pipeline.

    It is verified first without its debug information, which would make LLVM abort on a broken module instead of
    raising. Code generation rewrites the module it reads, so each emission gets a parse of its own.

    A module that needs more than `HASTY_REGISTERS` of a thread's 256 loses `HASTE`, which would spill them: the KL
    divergences of 2,048 rows of 16,384 halves took an R9700 813 us with it and 574 without, and their registers took
    LLVM 16 s to place against 1 (2026-12-26)."""
    target = machine(arch)
    try:
        llvm.parse_assembly(_without_debug(text)).verify()
    except RuntimeError as error:
        raise CompileFailure(
            "the AMDGPU module", arch, f"LLVM's verifier refused it: {error}", "report the kernel to krn", str(error)
        ) from error
    module = llvm.parse_assembly(text)
    if "@__ocml_" in text:
        _link_math(module, arch)
    builder = llvm.create_pass_builder(target, llvm.create_pipeline_tuning_options(speed_level=OPTIMIZATION))
    builder.getModulePassManager().run(module, builder)
    _refuse_external(module, arch)
    made = str(module)
    return llvm.parse_assembly(made if _registers(made) <= HASTY_REGISTERS else made.replace(HASTE, ""))


def _registers(text: str) -> float:
    """The most 32-bit registers a block of the module `text` holds when each instruction runs as soon as it can.

    `HASTE` comes near that order: of 383 kernels of the leaderboard, the 26 that spilled under it need 212 or more so,
    and 353 of the others 172 or fewer."""
    most = 0.0
    for block in text.split("\n\n"):
        ready: dict[str, int] = {}
        last: dict[str, int] = {}
        wide = {}
        for name, operation in LINE.findall(block):
            used = ready.keys() & NAME.findall(operation)
            step = 1 + max((ready[each] for each in used), default=0)
            last |= {each: max(step, last[each]) for each in used}
            if name:
                ready[name] = last[name] = step
                wide[name] = _words(operation)
        held = defaultdict[int, float](float)
        for name, words in wide.items():
            held[ready[name]] += words
            held[last[name]] -= words
        most = max(most, *accumulate(held[step] for step in sorted(held)), 0.0)
    return most


def _words(operation: str) -> float:
    """The 32-bit registers of what a line of LLVM IR computes."""
    if vector := VECTOR.match(operation):
        return int(vector[1]) / (2 if vector[2] else 1)
    return 2 if operation.startswith("getelementptr") or " i64" in operation or "double" in operation else 1


@cache
def _math_library(arch: str) -> bytes:
    """The bitcode of ocml, AMD's device library of math functions, made ready for `arch`.

    The constants its functions branch on state what krn compiles for: IEEE values, subnormal ones included, correctly
    rounded roots, and the instruction set, whose number ends in 2 digits of the hexadecimal stepping."""
    found = next((path for root in MATH_ROOTS if (path := Path(root, MATH_LIBRARY)).is_file()), None)
    if found is None:
        raise TargetError(
            "a math function of AMD's device library",
            arch,
            f"no {MATH_LIBRARY} is under {', '.join(MATH_ROOTS)}",
            "install rocm-device-libs, which is on conda-forge and in ROCm",
        )
    flags = {"correctly_rounded_sqrt32": 1, "daz_opt": 0, "finite_only_opt": 0, "unsafe_math_opt": 0}
    version = f"{arch[3:-1]}{int(arch[-1], 16):02d}"
    constants = [f"@__oclc_ISA_version = linkonce_odr hidden addrspace(4) constant i32 {version}"]
    constants += [f"@__oclc_{name} = linkonce_odr hidden addrspace(4) constant i8 {on}" for name, on in flags.items()]
    library = llvm.parse_bitcode(found.read_bytes())
    library.link_in(llvm.parse_assembly("\n".join((f'target triple = "{TRIPLE}"', *constants))))
    return library.as_bitcode()


def _link_math(module: llvm.ModuleRef, arch: str) -> None:
    """Joins ocml to `module` as local functions to inline, so the pipeline drops those no kernel calls."""
    module.link_in(llvm.parse_bitcode(_math_library(arch)))
    for function in module.functions:
        if function.name.startswith("__ocml") and not function.is_declaration:
            function.linkage = "internal"
            function.add_function_attribute("alwaysinline")


def _refuse_external(module: llvm.ModuleRef, arch: str) -> None:
    """Refuses by name a function that neither the module nor ocml, AMD's device library, defines."""
    missing = sorted(f.name for f in module.functions if f.is_declaration and not f.name.startswith("llvm."))
    if missing:
        raise TargetError(
            f"the device functions {', '.join(missing)}",
            arch,
            "ocml, AMD's device library of math functions, has none of that name",
            "use the fast form of the function (krn.math's fast rows), or keep the computation in arithmetic",
        )
