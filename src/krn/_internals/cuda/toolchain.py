"""The NVIDIA toolchain this process runs on, named the way a cubin's cache identity names its route.

The versions are read from the installed distributions, so an upgraded libNVVM or cuda-core is another artifact. A
distribution that is not installed is refused by name; nothing here falls back to a version it did not read.
"""

from importlib.metadata import PackageNotFoundError, version

from krn._internals.layers import CompilerIdentity, RuntimeIdentity
from krn._internals.route import FRONTEND, RouteIdentity
from krn.errors import TargetError

PRINTER = CompilerIdentity(name="nvvm-printer", vendor="krn", version="1")
LIBNVVM, CORE, NVJITLINK = "nvidia-nvvm", "cuda-core", "nvidia-nvjitlink"


def route(target: str) -> RouteIdentity:
    """The route of a cubin the NVVM printer prints and the cuda-python route compiles for `target`. nvJitLink links the
    cubin from the PTX, so its version is part of the route."""
    libnvvm, core, jitlink = installed(LIBNVVM), installed(CORE), installed(NVJITLINK)
    return RouteIdentity(
        frontend=FRONTEND,
        adapter="krn",
        lowering=(PRINTER,),
        native=f"libnvvm@{libnvvm}",
        bridge=f"cuda.core@{core}, nvjitlink@{jitlink}",
        runtime=RuntimeIdentity(name="cuda-python", vendor="nv", version=core),
        target=target,
    )


def installed_toolchain() -> str:
    """The toolchain a device's programs are built with: the installed libNVVM and cuda.core, and the krn frontend."""
    return f"cuda-python: libnvvm {installed(LIBNVVM)}, cuda.core {installed(CORE)}, krn {FRONTEND}"


def installed(distribution: str) -> str:
    """The installed version of `distribution`, refused by name when it is not installed."""
    try:
        return version(distribution)
    except PackageNotFoundError as missing:
        raise TargetError(
            "the cuda-python toolchain",
            "nvidia",
            f"the {distribution} distribution is not installed",
            "install the krn environment on a host with the NVIDIA stack, with mb dep install --env krn",
        ) from missing
