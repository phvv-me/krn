import operator
import sys
from collections.abc import Buffer, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import fields, is_dataclass, replace
from functools import cache
from math import prod
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.array_utils import byte_bounds

from .._internals.annotations import evaluated
from .._internals.layout import Lowering, PackedDescriptor, ViewDescriptor
from ..compiler.capture import ConstValue
from ..compiler.dtypes import (
    BF16,
    BF16X2,
    C8,
    C16,
    C32,
    C64,
    C128,
    F4E2M1,
    F4E2M1X2,
    F16,
    F16X2,
    F32,
    F64,
    F128,
    I8X4,
    I16X2,
    PY_BOOL,
    PY_FLOAT,
    PY_INT,
    RATIONAL,
    U1,
    U8,
    U8X4,
    U16X2,
    U32,
    U64,
    Dtype,
    Kind,
    fp,
    from_sketch,
    is_sketch_type,
    sint,
    uint,
)
from ..compiler.heuristics import Extent
from ..compiler.ir import Kernel as IrKernel
from ..compiler.ir import StructType, TensorType
from ..compiler.narrow import FORMATS
from ..errors import TargetError, require_aligned
from ..frontend.memory import Tensor
from ..frontend.records import folded, holds_settings
from ..types.numbers.floating import name_of
from ..types.numbers.scalar import Scalar
from .api import HostArgument

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

type Argument = HostArgument
type Value = int | float | np.ndarray | Mapping[str, Value]

HALF_COMPLEX = np.dtype([("real", np.float16), ("imag", np.float16)])
RATIONAL_NUMPY = {
    dtype: np.dtype([("num", f"int{dtype.bits // 2}"), ("den", f"uint{dtype.bits // 2}")]) for dtype in RATIONAL
}
QUAD = np.dtype([("low", np.uint64), ("high", np.uint64)])
NUMPY = {
    U1: np.dtype(np.bool_), U8: np.dtype("uint8"), uint(16): np.dtype("uint16"), U32: np.dtype("uint32"),
    U64: np.dtype("uint64"),
    sint(8): np.dtype("int8"), sint(16): np.dtype("int16"), sint(32): np.dtype("int32"), sint(64): np.dtype("int64"),
    F16: np.dtype("float16"), F32: np.dtype("float32"), F64: np.dtype("float64"), F128: QUAD,
    C32: HALF_COMPLEX, C64: np.dtype("complex64"), C128: np.dtype("complex128"),
    I8X4: np.dtype("uint32"), U8X4: np.dtype("uint32"), I16X2: np.dtype("uint32"), U16X2: np.dtype("uint32"),
    F16X2: np.dtype("uint32"), BF16X2: np.dtype("uint32"),
    **RATIONAL_NUMPY,
}  # fmt: skip
DTYPES = {dtype: proto for proto, dtype in NUMPY.items() if proto.kind is not Kind.PACKED}
NARROW_NUMPY = (
    {
        fp(4, 3): np.dtype(ml_dtypes.float8_e4m3fn),
        fp(5, 2): np.dtype(ml_dtypes.float8_e5m2),
        fp(2, 3): np.dtype(ml_dtypes.float6_e2m3fn),
        fp(3, 2): np.dtype(ml_dtypes.float6_e3m2fn),
        fp(2, 1): np.dtype(ml_dtypes.float4_e2m1fn),
        fp(4, 3, fnuz=True): np.dtype(ml_dtypes.float8_e4m3fnuz),
        fp(5, 2, fnuz=True): np.dtype(ml_dtypes.float8_e5m2fnuz),
        fp(8, 0, signed=False): np.dtype(ml_dtypes.float8_e8m0fnu),
        fp(3, 4): np.dtype(ml_dtypes.float8_e3m4),
        C16: np.dtype([("real", ml_dtypes.float8_e4m3fn), ("imag", ml_dtypes.float8_e4m3fn)]),
        C8: np.dtype([("nibbles", np.uint8)]),
    }
    if ml_dtypes is not None
    else {}
)
SUB_BYTE_NUMPY = (
    {
        sint(2): np.dtype(ml_dtypes.int2),
        uint(2): np.dtype(ml_dtypes.uint2),
        sint(4): np.dtype(ml_dtypes.int4),
        uint(4): np.dtype(ml_dtypes.uint4),
    }
    if ml_dtypes is not None
    else {}
)
BYTE_NUMPY = {
    **{uint(bits): np.dtype([(f"u{bits}", np.uint8)]) for bits in (3, 5, 6, 7)},
    **{sint(bits): np.dtype([(f"i{bits}", np.int8)]) for bits in (1, 3, 5, 6, 7)},
    **{dtype: np.dtype([(str(dtype), np.uint8)]) for dtype in FORMATS if dtype not in NARROW_NUMPY},
}
CARD_NUMPY = NUMPY | (
    {BF16: np.dtype(ml_dtypes.bfloat16)} | NARROW_NUMPY | SUB_BYTE_NUMPY | BYTE_NUMPY if ml_dtypes is not None else {}
)
CARD_DTYPES = {dtype: proto for proto, dtype in CARD_NUMPY.items() if proto.kind is not Kind.PACKED}
INT64 = range(-(1 << 63), 1 << 63)
# the weak kind of a Python number, a bool before the int it subclasses
WEAK_NUMBERS: dict[type, Dtype] = {bool: PY_BOOL, np.bool_: PY_BOOL, int: PY_INT, float: PY_FLOAT}


@cache
def dtype_name(element: np.dtype) -> str:
    """A numpy dtype's name, as a view records it: found once a dtype, since every tensor the device makes asks."""
    return str(element)


_FOUND: dict[tuple[type[Scalar], int], np.dtype] = {}


def numpy_dtype[S: Scalar](dtype: type[S], table: Mapping[Dtype, np.dtype] = NUMPY) -> np.dtype:
    """The numpy dtype of a krn scalar type (`T.f32` is `fp[L[8], L[23], ieee]`), in the host's `table` or a card's. A
    packed float has the dtype of the code it holds, so `f4e2m1x2` is float4_e2m1fn, one code a byte."""
    if (found := _FOUND.get((dtype, id(table)))) is None:
        found = _FOUND[dtype, id(table)] = _numpy_dtype(dtype, table)
    return found


_CARD_TYPES: dict[int, tuple[type[Scalar], tuple[Dtype, np.dtype]]] = {}


def card_types(dtype: type[Scalar]) -> tuple[Dtype, np.dtype]:
    """A krn type's dtype and the numpy dtype a card's arrays hold it as, found by the type's identity.

    Every tensor a device makes asks, and hashing a type of `krn.T` walks its arguments. An entry keeps its type, so its
    id holds.
    """
    try:
        return _CARD_TYPES[id(dtype)][1]
    except KeyError:
        found = from_sketch(dtype), numpy_dtype(dtype, CARD_NUMPY)
        _CARD_TYPES[id(dtype)] = (dtype, found)
        return found


def _numpy_dtype[S: Scalar](dtype: type[S], table: Mapping[Dtype, np.dtype]) -> np.dtype:
    try:
        element = from_sketch(dtype)
        return table[element.widened if element.packed else element]
    except KeyError, TypeError:
        name = name_of(dtype)
        fix = (
            "install ml_dtypes for its numpy bfloat16"
            if name == "bf16"
            else "keep the parts in two float arrays until complex tensors are built (#complex-arithmetic)"
            if name in ("c64", "c128")
            else "allocate a storage type (u8 or u16) and convert with .to() in the kernel"
        )
        raise TypeError(f"{name} has no host representation on a CPU: {fix}") from None


def require_dims(shape: tuple[int, ...]) -> tuple[int, ...]:
    """The dims of an `empty` call as ints. The call takes them as positional arguments, so a tuple is refused by name,
    with the two calls that take one."""
    try:
        return tuple(operator.index(dim) for dim in shape)
    except TypeError:
        given = ", ".join(repr(dim) for dim in shape)
        raise TypeError(
            f"krn.empty takes its dims as ints, got {given}. Instead: pass the shape as one tuple of ints, "
            "krn.empty((2, 3), dtype=T.f32, device=device)"
        ) from None


def host_view(array: np.ndarray, lowering: Lowering = Lowering.CPU) -> ViewDescriptor:
    """The view of a host array over the storage that owns its bytes. Its span must lie inside that storage, and a
    negative stride is refused until the `lowering` admits it (#layout-negative)."""
    require_aligned(array)
    owner = array
    while (base := owner.base) is not None and hasattr(base, "__array_interface__"):
        owner = base
    view = ViewDescriptor(
        shape=array.shape,
        byte_strides=array.strides,
        itemsize=array.itemsize,
        dtype=str(array.dtype),
        owner="numpy storage",
        device="cpu",
        byte_offset=array.ctypes.data - owner.ctypes.data,
        writable=array.flags.writeable,
    )
    view.admit(lowering)
    storage = owner.nbytes if owner.base is None else _buffer_bytes(owner.base)
    if storage is not None:
        view.require_within(storage)
    return view


def _buffer_bytes(base: Buffer) -> int | None:
    """The size of the memory a base exposes through the buffer protocol, or None when it exposes none, as a DLPack
    capsule does: the producer owns that memory, and the array's reach into it is the producer's to keep in bounds."""
    with suppress(TypeError):
        return memoryview(base).nbytes
    return None


@cache
def struct_fields(struct: type[DataclassInstance]) -> tuple[tuple[str, bool], ...]:
    """The fields of a `@struct` class with a flag for the folded ones: every field of a struct of settings, and a
    mode of any struct."""
    module, settings = sys.modules[struct.__module__], holds_settings(struct)
    return tuple((field.name, settings or folded(evaluated(field.type, module))) for field in fields(struct))


def _int64[T](what: str, value: T) -> T:
    """A folded int that the emitted int64 literal cannot hold is refused before capture. `what` names the refused
    parameter or field."""
    if type(value) is int and value not in INT64:
        raise TypeError(f"{what} is int, and {value} does not fit a 64-bit integer")
    return value


def consts_of(argument: DataclassInstance) -> dict[str, ConstValue]:
    owner = type(argument).__name__
    return {
        name: _int64(f"field `{owner}.{name}`", getattr(argument, name))
        for name, const in struct_fields(type(argument))
        if const
    }


def number_type(kernel: str, name: str, value: Argument) -> type:
    """The number type a `type[X]` parameter takes, refused by name when its argument is no number type."""
    if not is_sketch_type(value):
        raise TypeError(f"{kernel}(): `{name}` takes a number type such as T.f32, got {value!r}")
    return value


def card_dtype(dtype: np.dtype, arch: str) -> Dtype:
    """The krn element type of a NumPy dtype a device stores, or a named refusal of the target `arch` that the copy or
    the launch runs on, with the reason and the remedy."""
    try:
        return CARD_DTYPES[dtype]
    except KeyError:
        raise TargetError(
            f"the NumPy element type {dtype}",
            arch,
            "krn stores no device element type for it, so the device cannot read its bytes",
            "convert the array on the host with `array.astype(np.float32)`, or use an element type krn stores, such "
            "as float8_e4m3fn",
        ) from None


def host_element(array: np.ndarray, arch: str, packed: bool) -> Dtype:
    """The element type of a host copy: the krn type of the array's NumPy dtype, or with `packed`, f4e2m1x2, which only
    a float4_e2m1fn array packs into."""
    if not packed:
        return card_dtype(array.dtype, arch)
    if array.dtype != CARD_NUMPY[F4E2M1]:
        raise TypeError(f"a packed f4e2m1x2 copy takes a float4_e2m1fn host array, and this array holds {array.dtype}")
    return F4E2M1X2


def packed_image(array: np.ndarray, dtype: Dtype, owner: str, device: str) -> tuple[ViewDescriptor, np.ndarray]:
    """The device image of a host array of a packed type: a read-only contiguous view of its shape, and the bytes that
    hold its elements packed low lane first."""
    layout = PackedDescriptor(shape=array.shape, bits=dtype.bits, unit_bits=8)
    codes = (np.asarray(array).view(np.uint8) & ((1 << dtype.bits) - 1)).ravel()
    image = np.frombuffer(layout.pack(codes.tolist()), np.uint8)
    strides = tuple(prod(array.shape[axis + 1 :]) for axis in range(array.ndim))
    view = ViewDescriptor(
        shape=array.shape,
        byte_strides=strides,
        itemsize=1,
        dtype=str(array.dtype),
        owner=owner,
        device=device,
        writable=False,
        packed=layout,
    )
    return view, image


def refuse_sub_byte(dtype: Dtype, arch: str, what: str) -> None:
    """Refuse an allocation, an import or a readback of sub-byte elements. Their bytes are packed, which only a host
    copy makes, so any other route would read or write one byte an element."""
    if dtype.sub_byte:
        if dtype.packed:
            source = "pass a host ml_dtypes.float4_e2m1fn array to a parameter declared f4e2m1x2, whose launch packs it"
        else:
            kind = "int" if dtype.kind is Kind.SINT else "uint"
            source = f"copy a host array of ml_dtypes.{kind}{dtype.bits} with `krn.tensor`, which packs it"
        raise TargetError(
            f"{what} {dtype} elements",
            arch,
            f"{dtype} elements are packed two or four to a byte, and only a host copy packs them",
            f"{source}; allocating, importing, exporting and reading back packed elements are not built",
        )


def dtypes_of(names: Sequence[str], args: Sequence[Argument], arch: str) -> dict[str, Dtype]:
    """Tensor element types by parameter path, including dataclass fields such as `a.values`."""
    found: dict[str, Dtype] = {}
    for name, argument in zip(names, args, strict=True):
        if isinstance(argument, np.ndarray):
            found[name] = card_dtype(argument.dtype, arch)
        elif isinstance(argument, Tensor):
            found[name] = from_sketch(argument.dtype)
        elif is_dataclass(argument) and not isinstance(argument, type):
            layout = [field for field, const in struct_fields(type(argument)) if not const]
            found.update(
                dtypes_of([f"{name}.{field}" for field in layout], [getattr(argument, f) for f in layout], arch)
            )
    return found


def scalars_of(names: Sequence[str], args: Sequence[Argument]) -> dict[str, Dtype]:
    """The weak kind of each top-level Python number argument: a bool, an int or a float.

    A NumPy bool is a bool and a NumPy float64 a float, as Python reads them."""
    kinds = {name: _weak(argument) for name, argument in zip(names, args, strict=True)}
    return {name: kind for name, kind in kinds.items() if kind is not None}


def numbers_of(names: Sequence[str], args: Sequence[Argument], arch: str) -> dict[str, Dtype]:
    """The type of each top-level typed number argument, a krn scalar or a NumPy number.

    A NumPy number that is also a Python number (a float64) is weak, so it is not here."""
    typed = ((name, argument) for name, argument in zip(names, args, strict=True) if _weak(argument) is None)
    return {
        name: from_sketch(argument.dtype) if isinstance(argument, Scalar) else card_dtype(argument.dtype, arch)
        for name, argument in typed
        if isinstance(argument, Scalar | np.number)
    }


def _weak(argument: Argument) -> Dtype | None:
    return next((kind for kind_of, kind in WEAK_NUMBERS.items() if isinstance(argument, kind_of)), None)


def ranks_of(names: Sequence[str], args: Sequence[Argument]) -> dict[str, int]:
    """The rank of each top-level array argument, host or device."""
    return {
        name: argument.ndim if isinstance(argument, np.ndarray) else len(argument.shape)
        for name, argument in zip(names, args, strict=True)
        if isinstance(argument, np.ndarray | Tensor)
    }


def structs_of(names: Sequence[str], args: Sequence[Argument]) -> dict[str, str]:
    """The class of each struct argument by parameter name.

    It is the format a kernel written for a base class runs on."""
    pairs = zip(names, args, strict=True)
    return {name: type(arg).__name__ for name, arg in pairs if is_dataclass(arg) and not isinstance(arg, type)}


def module_classes[R](fn: Callable[..., R]) -> dict[str, type[BaseException]]:
    """The exception classes the module of `fn` defines or imports, by name: what its `except` clauses may name."""
    namespace = vars(sys.modules[fn.__module__]).items()
    return {name: value for name, value in namespace if isinstance(value, type) and issubclass(value, BaseException)}


def host_bounds(argument: Argument) -> tuple[int, int]:
    """The first byte a host array spans and the one past its end, for the alias check of a launch's arguments."""
    if not isinstance(argument, np.ndarray):
        raise TypeError(f"expected a host array, got {type(argument).__name__}")
    return byte_bounds(argument)


def tensor_extents(
    kernel: IrKernel, args: Sequence[Argument], bounds: Callable[[Argument], tuple[int, int]] = host_bounds
) -> list[tuple[str, Extent]]:
    """Named extents, including nested structs, each written where the kernel writes its tensor; `bounds` places an
    argument in the address space the alias check compares."""
    found: list[tuple[str, Extent]] = []

    def visit(path: tuple[str, ...], kind: TensorType | StructType, argument: Argument) -> None:
        if isinstance(kind, StructType):
            for name, child in kind.fields:
                if isinstance(child, TensorType | StructType):
                    visit((*path, name), child, getattr(argument, name))
        else:
            found.append((".".join(path), Extent(*bounds(argument), write=path in kernel.written)))

    for (name, kind), argument in zip(kernel.abi, args, strict=True):
        if isinstance(kind, TensorType | StructType):
            visit((name,), kind, argument)
    return found


def host_copy(argument: Argument) -> Argument:
    """A copy of an argument that shares no memory with it, struct fields included, so a capture keeps the bytes the
    launch read and not the ones the kernel wrote after it."""
    match argument:
        case np.ndarray():
            return np.copy(argument)
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return replace(argument, **{f.name: host_copy(getattr(argument, f.name)) for f in fields(argument)})
    return argument
