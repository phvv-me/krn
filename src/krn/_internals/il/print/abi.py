from ....compiler.dtypes import Kind
from ....compiler.ir import Kernel as IrKernel
from ....compiler.ir import Print, Slot, TensorType, slots
from ....compiler.validity import walk
from ...dataclass import node
from ..llvm.dialect import CONSTANT_SPACE, DEVICE_SPACE, Dialect
from ..llvm.llvm_type import ScalarType
from ..llvm.names import llvm_name
from ..llvm.parameter import AirArgument, Parameter
from ..llvm.pointer import GLOBAL_SPACE, Pointer
from .failure import buffer_parameter
from .printing import lines_parameter

METAL_TYPE = {
    "i1": "bool",
    "i8": "char",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "half": "half",
    "bfloat": "bfloat",
    "float": "float",
    "double": "double",
    "<4 x i8>": "char4",
    "<2 x i16>": "short2",
    "<2 x i32>": "int2",
    "<2 x i64>": "long2",
    "<2 x i8>": "char2",
    "<2 x half>": "half2",
    "<2 x bfloat>": "bfloat2",
    "<2 x float>": "float2",
}
STORED_BYTES = {
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "half": 2,
    "float": 4,
    "double": 8,
    "<2 x i16>": 4,
    "<4 x i8>": 4,
}
PY_PARAMETER = {Kind.PY_INT: "i64", Kind.PY_FLOAT: "double"}


@node
class Abi:
    """The parameters of a captured kernel on one dialect: a number is one, and a tensor is its pointer, then its
    extents, strides and offset."""

    kernel: IrKernel
    dialect: Dialect

    def _access(self, slot: Slot) -> str:
        """The LLVM attributes of a launch tensor's pointer.

        It is `noalias` when the kernel writes the tensor, `readonly` when it does not, and always `nocapture`, since a
        kernel stores no pointer."""
        abi = self.kernel.abi
        if slot.role != "ptr" or slot.name not in {name for name, kind in abi if isinstance(kind, TensorType)}:
            return ""
        written = any(abi[index][0] == slot.name for index in self.kernel.writes)
        return " noalias nocapture" if written else " readonly nocapture"

    def _air_parameter(self, slot: Slot) -> Parameter:
        """An AIR argument: a tensor's pointer is a device buffer, read and written in place.

        Every other scalar is described as a constant buffer of its own size, which `argument_block.split` makes an
        entry of the block."""
        if slot.role == "ptr":
            below_a_byte = slot.dtype.is_int and slot.dtype.bits < 8
            element = "i8" if below_a_byte else ScalarType.of(slot.dtype.widened, self.kernel.span)
            return Parameter(
                type=self.dialect.pointer(DEVICE_SPACE),
                name=slot.name,
                air=AirArgument.written(self._metal_type(element), DEVICE_SPACE),
                attributes=self._access(slot),
            )
        scalar = self._llvm(slot)
        if scalar == "i1":
            raise self.dialect.refuse(
                f"the u1 argument {slot.name}",
                "a u1 scalar is a one-byte constant buffer, and the AIR printer does not load bytes as u1 yet",
                "pass the flag as an int, or launch on an NVIDIA device",
                span=self.kernel.span,
            )
        air = AirArgument(
            type_name=self._metal_type(scalar),
            space=CONSTANT_SPACE,
            access="air.read",
            buffer_size=STORED_BYTES[scalar],
            scalar=scalar,
        )
        return Parameter(
            type=self.dialect.pointer(CONSTANT_SPACE), name=slot.name, air=air, folded=self._dense_stride(slot)
        )

    def _dense_stride(self, slot: Slot) -> str:
        """The instruction for the stride of an axis of a dense row-major tensor, empty for other slots."""
        tensor, marker, axis = slot.name.rpartition("_s")
        ranks = {name: kind.rank for name, kind in self.kernel.abi if isinstance(kind, TensorType)}
        if slot.role != "stride" or not marker or tensor not in self.kernel.dense or tensor not in ranks:
            return ""
        following = int(axis) + 1
        if following == ranks[tensor]:
            return "add i64 0, 1"
        return f"mul i64 %{llvm_name(f'{tensor}_s{following}')}, %{llvm_name(f'{tensor}_n{following}')}"

    def _llvm(self, slot: Slot) -> str:
        if slot.role == "ptr":
            return Pointer.of(GLOBAL_SPACE)
        if slot.dtype.kind is Kind.PACKED:
            return "i32"
        return PY_PARAMETER.get(slot.dtype.kind) or ScalarType.of(slot.dtype, self.kernel.span)

    def _metal_type(self, llvm: str) -> str:
        """The Metal type name of an LLVM scalar or vector, refused by name where Metal has none for it."""
        if llvm not in METAL_TYPE:
            raise self.dialect.refuse(
                f"an argument of type {llvm}",
                "the AIR printer has no Metal type name for this element type",
                "pass the lanes as separate scalars, or launch on an NVIDIA device",
                span=self.kernel.span,
            )
        return METAL_TYPE[llvm]

    def _parameter(self, slot: Slot) -> Parameter:
        if self.dialect.typed:
            return self._air_parameter(slot)
        return Parameter(
            type=self._llvm(slot), name=slot.name, attributes=self._access(slot), folded=self._dense_stride(slot)
        )

    def parameters(self) -> tuple[Parameter, ...]:
        """The kernel's slots in ABI order, then the launch's error buffer and the counter of its printed lines.

        The buffer is there when the kernel can fail, and the counter where the dialect counts lines."""
        flat = tuple(self._parameter(slot) for name, kind in self.kernel.abi for slot in slots(name, kind))
        if self.kernel.errors is not None:
            flat += (buffer_parameter(self.dialect),)
        prints = any(isinstance(statement, Print) for statement in walk(self.kernel.body))
        if prints and (counter := lines_parameter(self.dialect)) is not None:
            flat += (counter,)
        return flat
