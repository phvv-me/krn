"""The LLVM text of the IL's types, for one dialect: a scalar is `ScalarType`'s, a vector is LLVM's, and a pointer is
the dialect's pointer of the address space its `Space` names."""

from ....compiler.dtypes import Dtype, Kind
from ....errors import Span
from ...nvvm.dialect import Dialect
from ...nvvm.llvm_type import ScalarType
from ...nvvm.memory import GLOBAL_SPACE, SHARED_SPACE
from ..context import Refusal
from ..types import PtrType, Space, Type, VecType, VendorType

SIMDGROUP_BLOCK = "apple.simdgroup_matrix"  # the vendor type of an 8x8 block held by one simdgroup
BLOCK_ELEMENTS = 64


class Types:
    """The LLVM spelling of the IL's types on one dialect."""

    def __init__(self, dialect: Dialect) -> None:
        self.dialect = dialect

    def space(self, space: Space) -> int:
        """The address space number of a memory space: the dialect numbers its own local and constant memory."""
        match space:
            case Space.GLOBAL:
                return GLOBAL_SPACE
            case Space.SHARED:
                return SHARED_SPACE
            case Space.LOCAL:
                return self.dialect.local_space
            case Space.CONSTANT:
                return self.dialect.constant_space

    def of(self, type_: Type, span: Span | None = None) -> str:
        """The LLVM type of a value of `type_`."""
        match type_:
            case Dtype(kind=Kind.PY_FLOAT):  # a launch's Python float is the double the argument block holds
                return "double"
            case Dtype():
                return ScalarType.of(type_, span)
            case VecType(n=n, dtype=dtype):
                part = ScalarType.of(dtype, span)
                if part.startswith("<"):  # LLVM has no vector of vectors: a complex or rational is one already
                    raise Refusal(str(type_), "a vector of a multi-part element has no LLVM type", span)
                return f"<{n} x {part}>"
            case PtrType(space=space):
                return self.dialect.pointer(self.space(space))
            case VendorType(dtype=dtype) if type_.name == SIMDGROUP_BLOCK:
                return f"<{BLOCK_ELEMENTS} x {ScalarType.of(dtype, span)}>"
        raise Refusal(
            str(type_), "the printer has no LLVM type for it: a tile, a view or a fragment is lowered first", span
        )
