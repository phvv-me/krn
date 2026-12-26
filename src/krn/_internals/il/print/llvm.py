from ....compiler.dtypes import Dtype, Kind
from ....errors import Span
from ...dataclass import node
from ..context import Refusal
from ..llvm.dialect import Dialect
from ..llvm.llvm_type import ScalarType
from ..llvm.pointer import GLOBAL_SPACE, SHARED_SPACE
from ..types import PtrType, Space, Type, VecType, VendorType

SIMDGROUP_BLOCK = "apple.simdgroup_matrix"
TILE = "apple.tile"
BLOCK_ELEMENTS = 64


@node
class Types:
    """The LLVM spelling of the IL's types on one dialect."""

    dialect: Dialect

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
            case Dtype(kind=Kind.PY_FLOAT):
                return "double"
            case Dtype():
                return ScalarType.of(type_, span)
            case VecType(n=n, dtype=dtype):
                part = ScalarType.of(dtype, span)
                if part.startswith("<"):
                    raise Refusal(str(type_), "a vector of a multi-part element has no LLVM type", span)
                return f"<{n} x {part}>"
            case PtrType(space=space):
                return self.dialect.pointer(self.space(space))
            case VendorType(dtype=dtype) if type_.name == SIMDGROUP_BLOCK:
                return f"<{BLOCK_ELEMENTS} x {ScalarType.of(dtype, span)}>"
            case VendorType() if type_.name == TILE:
                return self.dialect.pointer(self.dialect.local_space)
        raise Refusal(
            str(type_), "the printer has no LLVM type for it: a tile, a view or a fragment is lowered first", span
        )
