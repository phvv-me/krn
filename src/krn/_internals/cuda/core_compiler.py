"""The NVVM route of `cuda.core`: libNVVM compiles the IR to PTX and nvJitLink links that PTX into a cubin. A
module that calls a vendor header's function is linked with the header first (`header_link`).

`cuda.core` refuses `cubin` as the target of an NVVM program (only `ptx` and `ltoir` are supported), so the cubin is
always linked from PTX here.
"""

from collections.abc import Sequence
from functools import cache
from pathlib import Path

from cuda.bindings import nvvm
from cuda.core import Device, Program, ProgramOptions
from cuda.pathfinder import find_bitcode_lib

from krn.errors import CompileFailure, first_message

from . import header_link
from .native_compiler import Build, NativeCompiler


class CoreCompiler(NativeCompiler):
    """Cubins of NVVM IR for one architecture, such as `sm_89`."""

    def __init__(self, arch: str) -> None:
        self.arch = arch

    @classmethod
    def for_device(cls, device: Device) -> CoreCompiler:
        """The compiler for the architecture of `device`."""
        major, minor = device.compute_capability
        return cls(f"sm_{major}{minor}")

    def build(self, text: str, flags: Sequence[str], *, lineinfo: bool, debug: bool) -> Build:
        """The PTX and cubin of the printed NVVM `text`, compiled by libNVVM under `flags`: the libNVVM options the
        kernel's numerics select, which the backend also keeps in the cache key. The cubin links that PTX, so both come
        from one build. `lineinfo` asks the PTX-to-cubin step for the line tables libNVVM writes under its flag; `debug`
        asks for the full debug information at no optimization, as the `-g -opt=0` flags ask libNVVM."""
        functions = header_link.called(text)
        if functions:  # a vendor header's functions: link-time IR, linked with the header's own definitions
            kernel = self._compiled(header_link.marked(text), (*flags, header_link.LINK_TIME))
            ptx = header_link.linked(self.arch, kernel, functions)
        else:
            ptx = self._compiled(text, flags).decode()
        wide = header_link.pointed(text)
        if wide:  # functions of a value of more than 64 bits: the kernel's PTX linked with their wrappers' PTX
            return Build(ptx=ptx, cubin=header_link.joined(self.arch, ptx, wide, lineinfo=lineinfo, debug=debug))
        optimize = False if debug else None
        options = ProgramOptions(arch=self.arch, lineinfo=lineinfo, debug=debug, device_code_optimize=optimize)
        return Build(ptx=ptx, cubin=bytes(Program(ptx, "ptx", options).compile("cubin").code))

    def _compiled(self, text: str, flags: Sequence[str]) -> bytes:
        """What libNVVM compiles `text` to under `flags`: PTX, or link-time IR where they ask for it. libdevice
        joins the program: the printer calls its `__nv_*` functions, and an unlinked call reaches nvJitLink. The
        libNVVM program is destroyed on every path."""
        program = nvvm.create_program()
        try:
            for name, module in (("libdevice.10.bc", _libdevice()), ("krn.ll", text.encode())):
                nvvm.add_module_to_program(program, module, len(module), name)
            try:
                nvvm.compile_program(program, len(flags), [flag.encode() for flag in flags])
            except nvvm.nvvmError as error:
                log = bytearray(nvvm.get_program_log_size(program))
                nvvm.get_program_log(program, log)
                detail = log.decode(errors="replace").strip()
                raise CompileFailure(
                    "the libNVVM compile of the printed IR",
                    self.arch,
                    f"libNVVM refused the printed IR: {first_message(detail)}",
                    "fix the construct the log names in the printed IR, which KRN_DEBUG_KEEP=source saves",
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
