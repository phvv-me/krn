"""NVIDIA's own header functions linked into a kernel, with the function inside the kernel and no call left.

A kernel that calls `krn.lang.nv.cuda_fp16.hexp` declares a symbol that carries the header, its C++ type and the
function (`krn_h9cuda_fp166__half4hexp`). NVRTC compiles a wrapper of one line a function, which only calls the
header's function (the C++ the owner allows, 2026-11-19: "it is fine to write C++ if it is just calling a
function"), to link-time IR. No header is named here: the declaration under `krn.lang` names the 3, and one wrapper
serves them all, so a new header is a file of declarations and nothing in the compiler. libNVVM compiles the kernel
to link-time IR too, with its kernels named in `llvm.used`, without which the link drops them and returns an empty
module. nvJitLink links the 2 with optimization. Measured on an RTX 4090: the same code as krn's own definition at
every `f16` value, the same time, 13 ms once a process for NVRTC and under 1 ms a kernel for the link.
"""

import re
from functools import cache

from cuda.bindings import nvjitlink
from cuda.core import Linker, LinkerOptions, ObjectCode, Program, ProgramOptions
from cuda.pathfinder import find_nvidia_header_directory

from ...errors import CompileFailure, first_message
from ..nvvm import header_calls
from ..nvvm.header_calls import SYMBOL

type Functions = tuple[tuple[str, str], ...]  # the (bits, symbol) of each header call of a module, sorted

DECLARED = re.compile(rf"^declare i(\d+) @({SYMBOL}\w+)\(", re.MULTILINE)
KERNEL = re.compile(r"^define ptx_kernel void @([^\s(]+)\(", re.MULTILINE)
# a function of a value of more than 64 bits, which goes by the addresses of 2 stack slots
POINTED = re.compile(rf"^declare void @({SYMBOL}\w+)\(ptr, ptr\)", re.MULTILINE)
# a function the compiler itself holds, declared and not included: `header.builtin.<type>.<function>`
BUILTIN = "builtin"
DECLARATION = "__device__ __cudart_builtin__ {kind} {function}({kind} x);\n"
POINTED_WRAPPER = 'extern "C" __device__ void {symbol}(const {kind}* x, {kind}* out) {{ *out = {function}(*x); }}\n'
# the C++ integer that carries the bits of a value of each width between a kernel and a header's function
CARRIERS = {"8": "unsigned char", "16": "unsigned short", "32": "unsigned int", "64": "unsigned long long"}
# one wrapper for every header: the bits a kernel passes become the header's own type, which the declaration
# names, the header's function is called, and the bits of its result come back
WRAPPER = (
    'extern "C" __device__ {carrier} {symbol}({carrier} x) {{ '
    "{kind} a; memcpy(&a, &x, sizeof(x)); {kind} r = {function}(a); "
    "{carrier} out; memcpy(&out, &r, sizeof(out)); return out; }}\n"
)
LINK_TIME = "-gen-lto"  # the libNVVM flag that leaves link-time IR in place of PTX


def called(text: str) -> Functions:
    """The header functions the printed NVVM IR `text` declares, or none."""
    return tuple(sorted(set(DECLARED.findall(text))))


def pointed(text: str) -> tuple[str, ...]:
    """The symbols of the functions of a value of more than 64 bits the printed NVVM IR `text` declares, or none."""
    return tuple(sorted(set(POINTED.findall(text))))


def pointed_source(symbols: tuple[str, ...]) -> str:
    """The C++ source of the wrappers of `symbols`, each a call of its function and nothing else. A function of the
    header `builtin` is one the compiler holds, such as `__nv_fp128_sin`: it is declared, where another is included."""
    lines, heads = [], []
    for symbol in symbols:
        header, kind, function = header_calls.named(symbol)
        builtin = DECLARATION.format(kind=kind, function=function)
        heads.append(builtin if header == BUILTIN else f"#include <{header}.h>\n")
        lines.append(POINTED_WRAPPER.format(symbol=symbol, kind=kind, function=function))
    return "".join(dict.fromkeys(heads)) + "".join(lines)


@cache
def pointed_ptx(arch: str, symbols: tuple[str, ...]) -> ObjectCode:
    """The PTX NVRTC makes of the wrappers of `symbols` for `arch`, each a function the kernel's PTX calls, built
    once a process. It is PTX and not link-time IR: NVRTC puts the body of an FP128 function into the code it
    emits and into nothing nvJitLink can read, so the link is of 2 PTX modules and the call stays a call."""
    include = str(find_nvidia_header_directory("cudart"))
    options = ProgramOptions(
        include_path=[include], std="c++17", arch=arch, device_float128=True, relocatable_device_code=True
    )
    return Program(pointed_source(symbols), "c++", options).compile("ptx")


def joined(arch: str, ptx: str, symbols: tuple[str, ...], *, lineinfo: bool, debug: bool) -> bytes:
    """The cubin of a kernel's PTX linked with the wrappers of the functions of more than 64 bits it calls."""
    options = LinkerOptions(arch=arch, lineinfo=lineinfo, debug=debug)
    linker = Linker(ObjectCode.from_ptx(ptx.encode()), pointed_ptx(arch, symbols), options=options)
    return bytes(linker.link("cubin").code)


def marked(text: str) -> str:
    """The module with its kernels named in `llvm.used`, so that link-time optimization keeps them."""
    kernels = KERNEL.findall(text)
    names = ", ".join(f"ptr @{kernel}" for kernel in kernels)
    return f'{text}\n@llvm.used = appending global [{len(kernels)} x ptr] [{names}], section "llvm.metadata"\n'


def wrapper(functions: Functions) -> str:
    """The C++ source of one header's symbols, each a call of the header's function and nothing else. One header a
    source, so that a name 2 headers share, as `hexp` of a half and of a bfloat16, is one function in each."""
    named = [(bits, symbol, *header_calls.named(symbol)) for bits, symbol in functions]
    (header,) = {header for _, _, header, _, _ in named}  # one header a source, which an empty list lacks
    lines = (
        WRAPPER.format(carrier=CARRIERS[bits], symbol=symbol, kind=kind, function=function)
        for bits, symbol, _, kind, function in named
    )
    return f"#include <{header}.h>\n" + "".join(lines)


@cache
def wrapper_ir(arch: str, functions: Functions) -> bytes:
    """The link-time IR NVRTC makes of the wrapper of the `functions` of one header for `arch`, built once a
    process."""
    include = str(find_nvidia_header_directory("cudart"))
    options = ProgramOptions(include_path=[include], std="c++17", arch=arch, link_time_optimization=True)
    code = Program(wrapper(functions), "c++", options=options).compile("ltoir").code
    return code if isinstance(code, bytes) else bytes(code)


def linked(arch: str, kernel: bytes, functions: Functions) -> str:
    """The PTX of a kernel's link-time IR with the header functions it calls optimized into it."""
    options = [f"-arch={arch}", "-lto", "-nvvm-latest", "-ptx"]
    handle = nvjitlink.create(len(options), options)
    try:
        by_header = {header_calls.named(symbol)[0]: [] for _, symbol in functions}
        for function in functions:
            by_header[header_calls.named(function[1])[0]].append(function)
        wrappers = [(header, wrapper_ir(arch, tuple(mine))) for header, mine in by_header.items()]
        for name, data in (("kernel", kernel), *wrappers):
            nvjitlink.add_data(handle, nvjitlink.InputType.LTOIR, data, len(data), name)
        try:
            nvjitlink.complete(handle)
        except nvjitlink.nvJitLinkError as error:
            log = bytearray(nvjitlink.get_error_log_size(handle))
            nvjitlink.get_error_log(handle, log)
            detail = log.decode(errors="replace").strip()
            raise CompileFailure(
                "the link of the header functions " + ", ".join(header_calls.named(s)[2] for _, s in functions),
                arch,
                f"nvJitLink refused the link: {first_message(detail)}",
                "call the krn.math function of the same name, which needs no header",
                detail,
            ) from error
        ptx = bytearray(nvjitlink.get_linked_ptx_size(handle))
        nvjitlink.get_linked_ptx(handle, ptx)
        return ptx.decode().rstrip("\x00")
    finally:
        nvjitlink.destroy(handle)
