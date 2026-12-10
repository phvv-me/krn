from collections.abc import Sequence
from functools import cache
from pathlib import Path

from cuda.bindings import nvvm
from cuda.core import Program, ProgramOptions
from cuda.pathfinder import find_bitcode_lib

from ...errors import CompileFailure, TargetError, first_message
from ..nvvm.flags import LATEST_IR
from . import header_link
from .native_compiler import Build, NativeCompiler
from .toolchain import LIBNVVM, installed


class CoreCompiler(NativeCompiler):
    """Cubins of NVVM IR for one architecture, such as `sm_89`."""

    def __init__(self, arch: str) -> None:
        self.arch = arch

    def build(self, text: str, flags: Sequence[str], *, lineinfo: bool, debug: bool) -> Build:
        """The PTX and cubin of the printed NVVM `text`, compiled by libNVVM under `flags`: the libNVVM options the
        kernel's numerics select, which the backend also keeps in the cache key. The cubin links that PTX, so both come
        from one build."""
        functions = header_link.called(text)
        if functions:
            kernel = self._compiled(header_link.marked(text), (*flags, header_link.LINK_TIME))
            ptx = header_link.linked(self.arch, kernel, functions)
        else:
            ptx = self._compiled(text, flags).decode()
        wide = header_link.pointed(text)
        if wide:
            return Build(ptx=ptx, cubin=header_link.joined(self.arch, ptx, wide, lineinfo=lineinfo, debug=debug))
        optimize = False if debug else None
        options = ProgramOptions(arch=self.arch, lineinfo=lineinfo, debug=debug, device_code_optimize=optimize)
        return Build(ptx=ptx, cubin=bytes(Program(ptx, "ptx", options).compile("cubin").code))

    def _compiled(self, text: str, flags: Sequence[str]) -> bytes:
        """What libNVVM compiles `text` to under `flags`: PTX, or link-time IR where they ask for it. libdevice joins
        the program: the printer calls its `__nv_*` functions, and an unlinked call reaches nvJitLink."""
        program = nvvm.create_program()
        try:
            for name, module in (("libdevice.10.bc", _libdevice()), ("krn.ll", text.encode())):
                nvvm.add_module_to_program(program, module, len(module), name)
            try:
                nvvm.compile_program(program, len(flags), [flag.encode() for flag in flags])
            except nvvm.nvvmError as error:
                log = bytearray(nvvm.get_program_log_size(program))
                nvvm.get_program_log(program, log)
                detail = log.decode(errors="replace").rstrip("\0").strip()
                if f"{LATEST_IR} is an unsupported option" in detail:
                    raise TargetError(
                        "the NVVM IR dialect",
                        self.arch,
                        f"libNVVM rejected {LATEST_IR} ({LIBNVVM} {installed(LIBNVVM)} installed)",
                        "use krn[nvidia] from the krn environment (mb run --env krn pytest), "
                        "and run PyTorch comparisons in the bench environment",
                    ) from error
                raise CompileFailure(
                    "the libNVVM compile of the printed IR",
                    self.arch,
                    f"libNVVM refused the printed IR: {first_message(detail)}",
                    "fix the construct the log names in the printed IR, which debug.keep saves when it includes source",
                    detail,
                ) from error
            result = bytearray(nvvm.get_compiled_result_size(program))
            nvvm.get_compiled_result(program, result)
            return bytes(result)
        finally:
            nvvm.destroy_program(program)


@cache
def _libdevice() -> bytes:
    """The libdevice bitcode of the installed CUDA toolkit, read once."""
    return Path(find_bitcode_lib("device")).read_bytes()
