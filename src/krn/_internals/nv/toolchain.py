from importlib.metadata import PackageNotFoundError, version

from ...errors import TargetError

LIBNVVM, CORE, NVJITLINK = "nvidia-nvvm", "cuda-core", "nvidia-nvjitlink"


def installed_toolchain() -> str:
    """The toolchain a device's programs are built with: libNVVM, nvJitLink, which links the cubin from the PTX, and
    cuda.core."""
    libnvvm, core, jitlink = installed(LIBNVVM), installed(CORE), installed(NVJITLINK)
    return f"cuda-python: libnvvm {libnvvm}, nvjitlink {jitlink}, cuda.core {core}"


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
