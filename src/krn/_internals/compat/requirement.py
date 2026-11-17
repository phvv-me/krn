"""What a test needs from the machine, checked against the vocabularies of the target tables.

A `requires(...)` mark on a test becomes one `Requirement`. A key or a value outside its vocabulary is an error when the
test is collected, so a misspelled requirement never selects nothing.
"""

from dataclasses import fields
from typing import Self

from krn._internals.dataclass import value
from krn.facts.targets import Dtype, Feature, registry
from krn.frontend.memory import Space

BACKENDS = ("cpu", "cuda", "metal", "hip", "intel")
ISAS = ("avx2", "avx512", "amx", "neon")


@value
class Requirement:
    """The facts one test needs. An empty field asks for nothing.

    `backend` is a device family, `arch` a target of `registry()`, `isa` a CPU instruction set, `feature` a `Feature`,
    `dtype` a `Dtype` the target stores, and `memory` a `Space` of the kernel frontend.
    """

    backend: str = ""
    feature: str = ""
    dtype: str = ""
    memory: str = ""
    isa: str = ""
    arch: str = ""

    def __post_init__(self) -> None:
        vocabularies = {
            "backend": BACKENDS,
            "feature": tuple(member.value for member in Feature),
            "dtype": tuple(member.value for member in Dtype),
            "memory": tuple(member.value for member in Space),
            "isa": ISAS,
            "arch": tuple(registry()),
        }
        for key, names in vocabularies.items():
            if (value := getattr(self, key)) and value not in names:
                raise ValueError(f"requires: {key} '{value}' is unknown; known: {', '.join(names)}")

    @classmethod
    def of(cls, **keys: str) -> Self:
        """The requirement a `requires(...)` mark states; a key that is not a field raises and lists the fields."""
        names = tuple(field.name for field in fields(cls))
        if unknown := sorted(keys.keys() - names):
            raise ValueError(f"requires: unknown key '{unknown[0]}'; keys: {', '.join(names)}")
        return cls(**keys)
