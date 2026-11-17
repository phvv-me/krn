"""The libNVVM flags of one compile: the target, the modern IR dialect the printer writes, and the numeric options.

`-nvvm-latest` is what makes libNVVM read opaque pointers and `ptx_kernel` (trial 135), and `cuda.core`'s
`ProgramOptions` cannot spell it, so these flags go to libNVVM directly.
"""

LINEINFO = "-generate-line-info"  # libNVVM's line numbers: the PTX carries `.loc` lines, which the cubin then keeps
DEBUG_INFO = "-g"  # libNVVM's full debug information, the variable records; valid only without optimization
NO_OPTIMIZATION = "-opt=0"  # the optimization level that `-g` needs, which keeps every named variable in its slot


def libnvvm_flags(arch: str, *, fma: bool, ftz: bool, prec_div: bool, prec_sqrt: bool) -> tuple[str, ...]:
    """The flags that compile for `arch`, such as `sm_89`, under the given numerics."""
    numerics = {"fma": fma, "ftz": ftz, "prec-div": prec_div, "prec-sqrt": prec_sqrt}
    return (
        f"-arch=compute_{arch.removeprefix('sm_')}",
        "-nvvm-latest",
        *(f"-{name}={int(value)}" for name, value in numerics.items()),
    )
