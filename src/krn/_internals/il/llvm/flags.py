LINEINFO = "-generate-line-info"
DEBUG_INFO = "-g"
LATEST_IR = "-nvvm-latest"
NO_OPTIMIZATION = "-opt=0"
NUMERICS = ("-ftz=0", "-prec-div=1", "-prec-sqrt=1")


def libnvvm_flags(arch: str, *, fma: bool) -> tuple[str, ...]:
    """The flags that compile for `arch`, such as `sm_89`, with subnormals and precise division and roots.

    fma: whether a multiply and an add fuse."""
    return (f"-arch=compute_{arch.removeprefix('sm_')}", LATEST_IR, f"-fma={int(fma)}", *NUMERICS)
