LINEINFO = "-generate-line-info"
DEBUG_INFO = "-g"
NO_OPTIMIZATION = "-opt=0"


def libnvvm_flags(arch: str, *, fma: bool, ftz: bool, prec_div: bool, prec_sqrt: bool) -> tuple[str, ...]:
    """The flags that compile for `arch`, such as `sm_89`, under the given numerics."""
    numerics = {"fma": fma, "ftz": ftz, "prec-div": prec_div, "prec-sqrt": prec_sqrt}
    return (
        f"-arch=compute_{arch.removeprefix('sm_')}",
        "-nvvm-latest",
        *(f"-{name}={int(value)}" for name, value in numerics.items()),
    )
