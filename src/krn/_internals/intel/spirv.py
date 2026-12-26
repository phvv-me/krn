"""A SPIR-V binary from the LLVM text the SPIR-V dialect prints, by LLVM's own SPIR-V backend through llvmlite."""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ...errors import CompileFailure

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

REMEDY = "install llvmlite, which krn[intel] adds, since its LLVM writes the SPIR-V the driver reads"
WRITER = Path(__file__).with_name("spirv_writer.py")
LOADER = (
    f"import importlib.util as u; s = u.spec_from_file_location('krn_spirv_writer', {str(WRITER)!r}); "
    "m = u.module_from_spec(s); s.loader.exec_module(m); m.serve()"
)
UNKNOWN_TO_LLVM = frozenset(
    {
        "SPV_INTEL_fp_fast_math_mode",
        "SPV_INTEL_maximum_registers",
        "SPV_INTEL_subgroup_buffer_prefetch",
        "SPV_INTEL_unstructured_loop_controls",
    }
)
METADATA = re.compile(r",? ![A-Za-z][\w.]* !\d+")


def available() -> bool:
    return llvm is not None


def version() -> str:
    """The llvmlite and LLVM that write the SPIR-V, so an upgrade of either is a new toolchain."""
    if llvm is None:
        return "no llvmlite"
    return f"llvmlite {llvmlite.__version__} with LLVM {'.'.join(map(str, llvm.llvm_version_info))}"


def spirv(text: str, triple: str, extensions: frozenset[str], kernel: str, target: str) -> bytes:
    """The SPIR-V binary of the module `text`, written with the SPIR-V `extensions` the target's driver builds, by a
    child process of its own (`spirv_writer.serve`). LLVM's SPIR-V backend stops the process it runs in, rather than
    returning an error, on some modules (an unreachable case of its instruction selector, a type it needs an extension
    for), and a process that has written three modules writes the next ones with an id defined twice (LLVM 22.1),
    which the driver's compiler reads as a segmentation fault: so each module meets a fresh LLVM, a module that stops
    it is refused by name with LLVM's last words, and the caller lives. The child loads the writer by its path, never
    krn or the caller's `__main__`."""
    if llvm is None:
        raise CompileFailure(f"the SPIR-V of kernel {kernel}", target, "llvmlite is not installed", REMEDY, "")
    bare = METADATA.sub("", "\n".join(line for line in text.splitlines() if not line.startswith("!")))
    request = {"module": bare, "triple": triple, "extensions": sorted(extensions - UNKNOWN_TO_LLVM)}
    command = [sys.executable, "-P", "-c", LOADER]
    done = subprocess.run(command, input=json.dumps(request).encode(), capture_output=True, check=False)
    if done.returncode == 0 and done.stdout[:1] == b"w":
        return done.stdout[1:]
    reason = (
        f"the LLVM verifier refused the printed module, which is a printer defect: {done.stdout[1:].decode()}"
        if done.returncode == 0
        else f"LLVM's SPIR-V backend stopped its process on this module ({_last_words(done.stderr)})"
    )
    keep = "keep the source by including source in debug.keep and report it with the log"
    raise CompileFailure(f"the SPIR-V of kernel {kernel}", target, reason, keep, bare)


def _last_words(stderr: bytes) -> str:
    """What LLVM wrote before it stopped, without the stack dump that may follow."""
    said = stderr.decode(errors="replace").split("PLEASE submit")[0].split("Stack dump")[0]
    return " ".join(said.split()[-40:]) or "it wrote nothing"
