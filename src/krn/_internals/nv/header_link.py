import re
from functools import lru_cache

from cuda.core import ObjectCode, Program, ProgramOptions
from cuda.pathfinder import find_nvidia_header_directory

from ...constants import SPECIALIZATIONS
from ..il.llvm.named_math import HEADER_SYMBOL

DECLARED = re.compile(rf"^declare void @{HEADER_SYMBOL}(\w+)\(ptr, ptr\)", re.MULTILINE)
WRAPPER = (
    "__device__ __cudart_builtin__ __float128 {function}(__float128 x);\n"
    'extern "C" __device__ void {symbol}(const __float128* x, __float128* out) {{ *out = {function}(*x); }}\n'
)


def called(text: str) -> tuple[str, ...]:
    """The float128 functions of the compiler that the printed NVVM IR `text` declares, such as `__nv_fp128_sin`."""
    return tuple(sorted(set(DECLARED.findall(text))))


@lru_cache(SPECIALIZATIONS)
def wrappers(arch: str, functions: tuple[str, ...]) -> ObjectCode:
    """The PTX NVRTC makes for `arch` of one wrapper a function, which calls it and nothing else, built once a
    process: libNVVM cannot name these functions, and the wrappers link to the kernel."""
    source = "".join(WRAPPER.format(function=each, symbol=f"{HEADER_SYMBOL}{each}") for each in functions)
    include = str(find_nvidia_header_directory("cudart"))
    options = ProgramOptions(
        include_path=[include], std="c++17", arch=arch, device_float128=True, relocatable_device_code=True
    )
    return Program(source, "c++", options).compile("ptx")
