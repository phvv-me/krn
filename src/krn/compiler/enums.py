from enum import StrEnum, auto


class Family(StrEnum):
    POINTWISE = auto()
    REDUCTION = auto()
    DOT = auto()
    MATRIX = auto()


class Format(StrEnum):
    """The float formats a spec may name: `krn.types.name_of` spells all of them but TF32, which the compiler's
    `Dtype` lacks."""

    F64 = auto()
    F32 = auto()
    TF32 = auto()
    BF16 = auto()
    F16 = auto()
    F8E5M2 = auto()
    F8E4M3FN = auto()
    F8E5M2FNUZ = auto()
    F8E4M3FNUZ = auto()
    F6E3M2 = auto()
    F6E2M3 = auto()
    F4E2M1 = auto()
