"""The host-side view of a kernel argument, shared by every backend: the numpy dtype of each scalar a kernel argument
holds, the view of a host array over the storage that owns its bytes, and the helpers that read a launch's arguments by
type (its struct layout, Const values, element types and copies)."""

import operator
import sys
from collections.abc import Buffer, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import fields, is_dataclass, replace
from functools import cache
from math import prod
from typing import TYPE_CHECKING, get_origin

import numpy as np
from numpy.lib.array_utils import byte_bounds

from .._internals.annotations import evaluated
from .._internals.floats import float_if_exact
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
from ..frontend.records import Const
from ..types.numbers.floating import name_of
from .api import HostArgument

try:
    import ml_dtypes
except ImportError:  # numpy has no bfloat16: its host type is ml_dtypes, an optional install
    ml_dtypes = None

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..types.numbers.scalar import Scalar

type Argument = HostArgument
type Value = int | float | np.ndarray | Mapping[str, Value]

# NumPy has no complex type of two float16 parts, so a c32 array is a record of the two, the real part first:
# four bytes an element, as the device holds it
HALF_COMPLEX = np.dtype([("real", np.float16), ("imag", np.float16)])
# a fraction is a record of its two integers, the signed numerator first and the unsigned denominator after it,
# as the device holds it
RATIONAL_NUMPY = {
    dtype: np.dtype([("num", f"int{dtype.bits // 2}"), ("den", f"uint{dtype.bits // 2}")]) for dtype in RATIONAL
}
# NumPy has no binary128 (its longdouble is the x87 format on x86), so an f128 array is a record of the 2 words
# of 64 bits of each value, the low one first, as the device holds it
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
DTYPES = {dtype: proto for proto, dtype in NUMPY.items() if proto.kind is not Kind.PACKED}  # a word is a u32 array
# a card holds bf16 as ml_dtypes' bfloat16, two bytes an element; the host table has none, as numpy has no bfloat16
# a narrow float is one byte an element, its code, as ml_dtypes' fp8, fp6, fp4 and e8m0 types hold it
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
        # NumPy has no 4-bit field: a c8 array is a record of the one byte that holds both codes
        C8: np.dtype([("nibbles", np.uint8)]),
    }
    if ml_dtypes is not None
    else {}
)
# a sub-byte integer is packed two or four to a byte on a device, low lane first (`PackedDescriptor`); its host array
# holds one element a byte, as ml_dtypes' int2, uint2, int4 and uint4 do, and only a host copy packs it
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
# NumPy and ml_dtypes have no type of the other widths below a byte: an array of one is a record of the one byte
# that holds each element, its field named after the type, as a c8 array is. An integer's byte holds its value, and
# a float's its code. A whole byte an element is as fast to read as packed bits and has an address to write
# (owner's question, 2026-11-20: 4-bit values packed 2 a byte run at the same speed on an RTX 5080 and 9 to 27%
# slower on the CPUs)
BYTE_NUMPY = {
    **{uint(bits): np.dtype([(f"u{bits}", np.uint8)]) for bits in (3, 5, 6, 7)},
    **{sint(bits): np.dtype([(f"i{bits}", np.int8)]) for bits in (1, 3, 5, 6, 7)},
    **{dtype: np.dtype([(str(dtype), np.uint8)]) for dtype in FORMATS if dtype not in NARROW_NUMPY},
}
CARD_NUMPY = NUMPY | (
    {BF16: np.dtype(ml_dtypes.bfloat16)} | NARROW_NUMPY | SUB_BYTE_NUMPY | BYTE_NUMPY if ml_dtypes is not None else {}
)
CARD_DTYPES = {dtype: proto for proto, dtype in CARD_NUMPY.items() if proto.kind is not Kind.PACKED}
INT64 = range(-(1 << 63), 1 << 63)  # a `Const` int is emitted as an int64 literal, so no larger value can be a constant


@cache
def dtype_name(element: np.dtype) -> str:
    """A numpy dtype's name, as a view records it: found once a dtype, since every tensor the device makes asks."""
    return str(element)


_FOUND: dict[tuple[type[Scalar], int], np.dtype] = {}  # each scalar type's numpy dtype, by the table that holds it


def numpy_dtype[S: Scalar](dtype: type[S], table: Mapping[Dtype, np.dtype] = NUMPY) -> np.dtype:
    """The numpy dtype of a krn scalar type (`T.f32` is `fp[L[8], L[23], ieee]`), in the host's `table` or a card's. A
    packed float has the dtype of the code it holds, so `f4e2m1x2` is float4_e2m1fn, one code a byte.

    Each pair is found once, since every tensor a device makes asks; the tables are module constants, so a table is
    keyed by its identity."""
    if (found := _FOUND.get((dtype, id(table)))) is None:
        found = _FOUND[dtype, id(table)] = _numpy_dtype(dtype, table)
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
    negative stride is refused until the `lowering` admits it (#layout-negative). A misaligned array is refused first
    as UnalignedArrayError, before the view is built."""
    require_aligned(array)
    owner = array
    # as_strided leaves an interface object as the base, which holds the storage behind its own base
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
def _layout(struct: type[DataclassInstance]) -> tuple[tuple[str, bool], ...]:
    """The fields of a `@struct` class with a flag for the `Const` ones."""
    module = sys.modules[struct.__module__]
    return tuple((field.name, get_origin(evaluated(field.type, module)) is Const) for field in fields(struct))


def _int64[T](what: str, value: T) -> T:
    """A `Const` int that the emitted int64 literal cannot hold is refused before capture. `what` names the refused
    parameter or field."""
    if type(value) is int and value not in INT64:
        raise TypeError(f"{what} is int, and {value} does not fit a 64-bit integer")
    return value


def _consts(argument: DataclassInstance) -> dict[str, ConstValue]:
    owner = type(argument).__name__
    return {
        name: _int64(f"`Const` field `{owner}.{name}`", getattr(argument, name))
        for name, const in _layout(type(argument))
        if const
    }


def _fold(kernel: str, name: str, kind: type, value: Argument) -> int | float | type:
    """A `Const` call value as the body folds it: a `Const[float]` folds to a float, refusing an int that a float cannot
    hold exactly, and any other value must be of the declared kind (a bool is not an int here). Anything else is refused
    before capture, naming the parameter. A `type[X]` parameter takes a number type, `T.f32`."""
    if kind is type:
        if not is_sketch_type(value):
            raise TypeError(f"{kernel}(): `{name}` takes a number type such as T.f32, got {value!r}")
        return value
    if not isinstance(value, int | float):
        got = type(value).__name__
        raise TypeError(f"{kernel}(): `Const` parameter `{name}` takes an int, float or bool, got {got}")
    if kind is float and not isinstance(value, bool):
        if (folded := float_if_exact(value)) is None:
            raise TypeError(
                f"{kernel}(): `Const` parameter `{name}` is float, and {value} is not exact as one; pass a float"
            )
        return folded
    if kind is type(value):
        return _int64(f"{kernel}(): `Const` parameter `{name}`", value)
    raise TypeError(f"{kernel}(): `Const` parameter `{name}` is {kind.__name__}, but its value is {value!r}")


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
    hold its elements packed low lane first. Each element's code is the low bits of its byte, which for a float4 is the
    code itself, not its value. The image follows the array's logical order, so a strided array packs the elements it
    reads."""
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


def _dtypes(names: Sequence[str], args: Sequence[Argument], arch: str) -> dict[str, Dtype]:
    """Tensor element types by parameter path, including dataclass fields such as `a.values`."""
    found: dict[str, Dtype] = {}
    for name, argument in zip(names, args, strict=True):
        if isinstance(argument, np.ndarray):
            found[name] = card_dtype(argument.dtype, arch)
        elif isinstance(argument, Tensor):
            found[name] = from_sketch(argument.dtype)
        elif is_dataclass(argument) and not isinstance(argument, type):
            layout = [field for field, const in _layout(type(argument)) if not const]
            found.update(_dtypes([f"{name}.{field}" for field in layout], [getattr(argument, f) for f in layout], arch))
    return found


def _scalars(names: Sequence[str], args: Sequence[Argument]) -> dict[str, Dtype]:
    """The kind of each top-level Python number argument: a bool, int or float is a weak number of that kind."""
    found: dict[str, Dtype] = {}
    for name, argument in zip(names, args, strict=True):
        match argument:
            case bool():
                found[name] = PY_BOOL
            case int():
                found[name] = PY_INT
            case float():
                found[name] = PY_FLOAT
    return found


def _ranks(names: Sequence[str], args: Sequence[Argument]) -> dict[str, int]:
    """The rank of each top-level array argument, host or device."""
    return {
        name: argument.ndim if isinstance(argument, np.ndarray) else len(argument.shape)
        for name, argument in zip(names, args, strict=True)
        if isinstance(argument, np.ndarray | Tensor)
    }


def _structs(names: Sequence[str], args: Sequence[Argument]) -> dict[str, str]:
    """The class of each struct argument by parameter name: the format a kernel written for a base class runs on."""
    pairs = zip(names, args, strict=True)
    return {name: type(arg).__name__ for name, arg in pairs if is_dataclass(arg) and not isinstance(arg, type)}


def module_classes[R](fn: Callable[..., R]) -> dict[str, type[BaseException]]:
    """The exception classes the module of `fn` defines or imports, by name: what its `except` clauses may name."""
    namespace = vars(sys.modules[fn.__module__]).items()
    return {name: value for name, value in namespace if isinstance(value, type) and issubclass(value, BaseException)}


def host_extent(argument: Argument, write: bool) -> Extent:
    """The bytes a host array spans, for the alias check of a launch's arguments."""
    if not isinstance(argument, np.ndarray):
        raise TypeError(f"expected a host array, got {type(argument).__name__}")
    low, high = byte_bounds(argument)
    return Extent(low, high, write)


def tensor_extents(
    kernel: IrKernel, args: Sequence[Argument], extent: Callable[[Argument, bool], Extent] = host_extent
) -> list[tuple[str, Extent]]:
    """Named extents, including nested structs; CUDA tensors expose a pointer and byte size."""
    found: list[tuple[str, Extent]] = []

    def visit(path: tuple[str, ...], kind: TensorType | StructType, argument: Argument) -> None:
        if isinstance(kind, StructType):
            for name, child in kind.fields:
                if isinstance(child, TensorType | StructType):
                    visit((*path, name), child, getattr(argument, name))
        else:
            found.append((".".join(path), extent(argument, path in kernel.written)))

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
