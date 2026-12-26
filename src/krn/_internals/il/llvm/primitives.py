from collections.abc import Mapping, Sequence
from types import MappingProxyType

from ....compiler.dtypes import Dtype
from ....errors import Span
from ...operation import lowers
from ..context import Refusal
from .bits import BitFields
from .coordinates import Coordinates
from .family import Family
from .float_pairs import FloatPair
from .function import Function
from .llvm_type import ScalarType
from .named_math import NamedMath
from .operand import Operand
from .packed import Packed
from .synchronization import Synchronization
from .tables import Tables

FAMILIES: Mapping[str, type[Family]] = MappingProxyType(
    {
        name: family
        for family in (BitFields, Coordinates, FloatPair, NamedMath, Packed, Synchronization, Tables)
        for name in family.names
    }
)


def printed(function: Function, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
    """The value of the primitive `name`, of type `dtype`, over the scalar `operands`.

    A family prints the names it is listed under, whole or up to their first dot. Any other name is one the target's
    own tables hold, and is called as it is. What neither knows is a `Refusal`."""
    family = FAMILIES.get(name) or FAMILIES.get(name.partition(".")[0])
    if family is not None:
        return family(function).value(name, dtype, operands, span)
    if lowers(function.dialect.target, name):
        return function.invoke(name, ScalarType.of(dtype, span), tuple(operand.pair for operand in operands))
    raise Refusal(name, "the printer has no spelling for this primitive", span)
