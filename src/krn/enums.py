from enum import Enum, StrEnum, auto


class Hold(Enum):
    """How a launch that is kept for the next call holds one argument of the call.

    Every holder of a launch reads an argument through `hold_of`, so a kind of argument is added in one place. TENSOR
    is a device tensor, held weakly by identity and matched by view. STRUCT is a struct of device tensors and
    numbers, held weakly by identity. BOUND is a partial of a kernel that binds device tensors. VALUE is what a later
    launch reads the same by type and value: a number, a number type, a kernel, a form, a struct or a partial of
    numbers, the None of an operand the call left out. HOST is anything else, such as a host array, which a launch
    may copy and nothing holds."""

    TENSOR = auto()
    STRUCT = auto()
    BOUND = auto()
    VALUE = auto()
    HOST = auto()


class Match(Enum):
    """How a call matches the kept one: with the same tensors, or with others of the same views."""

    EXACT = auto()
    SIMILAR = auto()


class Mode(StrEnum):
    """The library filter. VENDOR and OURS filter the candidates by origin, AUTO leaves it to the policy, and each
    other mode names one vendor library."""

    AUTO = auto()
    CUBLAS = auto()
    CUBLASLT = auto()
    CUSPARSE = auto()
    MPS = auto()
    MPSGRAPH = auto()
    NPU = auto()
    OURS = auto()
    VENDOR = auto()


class Policy(StrEnum):
    """How a precision ladder trades decode work for bytes moved."""

    COMPUTE_BOUND = auto()
    MEMORY_BOUND = auto()
