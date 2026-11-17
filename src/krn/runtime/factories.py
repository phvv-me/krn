"""Host tensors made like torch. `tensor` reads an object through the first interop standard that claims it, in the
order `krn.runtime.interop` registers them; the factories allocate or fill a tensor on the device they name, or on
`krn.device()` when none is named.

The standards are DLPack, the CUDA array interface (refused by name), the NumPy array protocol, the buffer protocol,
then nested sequences and Python scalars. A DLPack producer in host memory is shared without a copy when the CPU device
can share it (`copy=None`), else copied; `copy=True` always copies, and `copy=False` raises a `TargetError` naming why a
view is impossible. A copy is dense and C-ordered, so a strided or Fortran-ordered input is normalized, and the
allocation record names the route taken. Python floats take float32, Python ints int64 and bools bool, as torch does;
an array keeps its own dtype.
"""

from typing import overload

import numpy as np

from krn._devices.allocation import Route
from krn.compiler.dtypes import from_sketch, to_sketch
from krn.errors import TargetError, require_aligned
from krn.frontend.memory import HOST_FACTORIES, DeviceArg, SupportsDLPack, Tensor
from krn.frontend.tile import Rank
from krn.hw.enums import DeviceKind
from krn.runtime import api
from krn.runtime.api import Device
from krn.runtime.arguments import card_dtype, require_dims
from krn.runtime.interop import ArrayExport, Nested, Request, Source, host_array, read_export
from krn.types.numbers.floating import Selector, f32
from krn.types.numbers.integer import i64, u1
from krn.types.numbers.scalar import Scalar

type ArrayLike = Tensor | np.ndarray | Nested  # what the *_like forms read their shape and dtype from
type Element = type[Scalar] | Selector  # an element type, or a selector the target resolves
type Shape = int | tuple[int, ...]


def _target(device: DeviceArg) -> Device:
    """The device a call builds on: the one given, the one a selector names, else `krn.device()`, which honors an
    enclosing `with device:`."""
    match device:
        case None:
            return Device.current()
        case Device():
            return device
        case _:
            return api.device(device)


def _resolve(element: Element, target: Device) -> type[Scalar]:
    """The element type a call builds, with a selector resolved for the target."""
    return element.resolve(target.target) if isinstance(element, Selector) else element


def _inferred(value: bool | int | float) -> type[Scalar]:
    """The element type torch gives a Python value: bool for a bool, int64 for an int, float32 for a float."""
    match value:
        case bool():
            return u1
        case int():
            return i64
        case _:
            return f32


def _dims(shape: Shape) -> tuple[int, ...]:
    """The dims of a shape given as one int or a tuple, checked as ints."""
    return require_dims((shape,) if isinstance(shape, int) else tuple(shape))


def _filled(shape: Shape, fill: bool | int | float, element: Element, target: Device) -> Tensor:
    """A tensor of `shape` holding `fill`, built on the host and copied to `target` once."""
    resolved = _resolve(element, target)
    value = from_sketch(resolved).literal(fill, "krn.full: the value")
    held = target._numpy_dtype(resolved)
    return target._upload(_paired(np.full(_dims(shape), value, dtype=_part(held)), held), route=Route.FACTORY)


def _part(held: np.dtype) -> np.dtype:
    """The type of each part of a host type that is a record of 2 parts, and any other host type itself."""
    return held if held.names is None else held[0]


def _paired(values: np.ndarray, held: np.dtype) -> np.ndarray:
    """`values` as an array of the host type `held`, of the same shape.

    A record of 2 parts holds each value in its first part: a fraction is the value over one, and a complex
    value has a zero imaginary part. Any other host type is the array as it is."""
    if held.names is None:
        return values
    records = np.zeros(values.shape, held)
    records[held.names[0]] = values
    records[held.names[1]] = int(held.names[1] == "den")
    return records


def _allocated(shape: Shape, element: Element, target: Device) -> Tensor:
    """Uninitialized memory of `shape` on `target`."""
    return target._empty(_resolve(element, target), *_dims(shape))


def _like(x: ArrayLike, dtype: Element | None, target: Device) -> tuple[tuple[int, ...], Element]:
    """The shape of `x` and the element type a call takes from it: its own dtype, unless `dtype` names another."""
    if isinstance(x, Tensor):
        return tuple(x.shape), x.dtype if dtype is None else dtype
    array = np.asarray(x)
    source = to_sketch(card_dtype(array.dtype, target.target.arch))
    return array.shape, source if dtype is None else dtype


def _place(export: ArrayExport, dtype: type[Scalar] | None, target: Device, copy: bool | None) -> Tensor:
    """The tensor of an export on `target`. Host memory is a NumPy view of the export, shared where the target can and
    copied otherwise; device memory is imported on its owner, which the DLPack standard checked is `target`."""
    if export.host:
        array = host_array(export)
        # the producer's own live memory, which a device may share; a copy the producer made, or a fallback, is copied
        view = array if export.producer is not None and not export.copied else None
        return _from_host(array, dtype, target, copy, export.route, view=view)
    if dtype is None:
        raise TargetError(
            "tensor",
            target.target.arch,
            "the dtype of a device array is not read from its DLPack capsule yet",
            "pass dtype= with the element type the array holds",
        )
    view = target._import_dlpack(_device_producer(export), dtype, write=False, copy=False)
    return view.copy() if copy is True else view  # a device import has no copy route, so a copy copies the view


def _device_producer(export: ArrayExport) -> SupportsDLPack:
    """The DLPack producer a device export names, which its device imports; `ArrayExport` requires one for it."""
    if export.producer is None:
        raise TypeError("a device export names no DLPack producer to import")
    return export.producer


_DLPACK_KINDS = "biufc"  # the NumPy dtype kinds NumPy exports through DLPack; an ml_dtypes element is a void kind


def _unshared_reason(array: np.ndarray, target: Device, view: SupportsDLPack | None) -> str:
    """Why the host array cannot be a view on `target`, for the refusal that copy=False raises."""
    if not array.flags.c_contiguous:
        return "the array is strided, and a device tensor is dense"
    if target.kind is not DeviceKind.CPU:
        return f"{target.token} cannot share host memory, which only the CPU device shares"
    if view is None:
        return "the object exposes no DLPack producer, so its memory cannot be shared"
    if array.dtype.kind not in _DLPACK_KINDS:
        return f"NumPy has no DLPack export for {array.dtype}, so the array's memory cannot be shared"
    return "the array's dtype differs from the dtype the tensor takes, so its memory cannot be shared as it is"


def _from_host(
    array: np.ndarray,
    dtype: type[Scalar] | None,
    target: Device,
    copy: bool | None,
    route: Route,
    *,
    view: SupportsDLPack | None = None,
) -> Tensor:
    """A tensor over a host array: a view of its memory when the device can share it, else a dense copy of it."""
    require_aligned(array)
    if copy is not True and view is not None and array.dtype.kind in _DLPACK_KINDS:
        element = dtype or to_sketch(card_dtype(array.dtype, target.target.arch))
        try:
            return target._import_dlpack(view, element, write=array.flags.writeable, copy=False)
        except TargetError:
            if copy is False:
                raise
    if copy is False:
        raise TargetError(
            "tensor",
            target.target.arch,
            _unshared_reason(array, target, view),
            "pass copy=None or copy=True to copy the array",
        )
    wanted = array.dtype if dtype is None else target._numpy_dtype(dtype)
    normalized = not array.flags.c_contiguous
    copied = np.array(array, dtype=wanted, order="C")
    return target._upload(copied, route=route, normalized=normalized)


def _make(obj: Source, dtype: type[Scalar] | None, device: DeviceArg, copy: bool | None) -> Tensor:
    """The tensor of `obj` on `device` under one copy rule: `None` views where the device and the protocol can and
    copies otherwise, `True` always copies, and `False` views or refuses."""
    target = _target(device)
    return _place(read_export(obj, Request(target=target, dtype=dtype, copy=copy)), dtype, target, copy)


@overload
def tensor[E: Scalar, R: Rank](
    obj: Source, dtype: type[E], device: DeviceArg = None, copy: bool | None = None
) -> Tensor[E, R]: ...
@overload
def tensor[E: Scalar, R: Rank](
    obj: Source, dtype: None = None, device: DeviceArg = None, copy: bool | None = None
) -> Tensor[E, R]: ...
def tensor(
    obj: Source, dtype: type[Scalar] | None = None, device: DeviceArg = None, copy: bool | None = None
) -> Tensor:
    """A tensor on `device` holding a copy of the values of `obj`, the object's own dtype unless `dtype` names one, as
    `torch.tensor` copies. `copy=True` always copies; `copy=None` copies too, and `copy=False` shares the memory of a
    DLPack producer and raises a TargetError naming why no view is possible when it cannot. `krn.asarray` is the form
    that views. A CUDA array interface is refused by name, since krn wraps no device pointer from it yet."""
    return _make(obj, dtype, device, True if copy is None else copy)


@overload
def asarray[E: Scalar, R: Rank](obj: Source, dtype: type[E], device: DeviceArg = None) -> Tensor[E, R]: ...
@overload
def asarray[E: Scalar, R: Rank](obj: Source, dtype: None = None, device: DeviceArg = None) -> Tensor[E, R]: ...
def asarray(obj: Source, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor on `device` holding the values of `obj`, as `torch.as_tensor` and `np.asarray` do: a view of the memory
    where the device and the protocol can share it (the CPU shares a DLPack producer's host memory, and the Apple GPU
    shares the host pages that DLPack describes), and a copy otherwise. The allocation record's route says which."""
    return _make(obj, dtype, device, None)


def zeros(shape: Shape, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Zeros of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return _filled(shape, 0, f32 if dtype is None else dtype, target)


def ones(shape: Shape, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Ones of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return _filled(shape, 1, f32 if dtype is None else dtype, target)


def full(shape: Shape, fill: bool | int | float, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor of `shape` holding `fill`, whose type is that of the fill unless `dtype` names one, and which must
    fit."""
    target = _target(device)
    return _filled(shape, fill, _inferred(fill) if dtype is None else dtype, target)


def empty(shape: Shape, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Uninitialized memory of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return _allocated(shape, f32 if dtype is None else dtype, target)


def eye(n: int, m: int | None = None, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """A matrix of `n` rows and `m` columns (`n` when omitted) with ones on the diagonal, float32 unless `dtype` names
    another type."""
    target = _target(device)
    resolved = _resolve(f32 if dtype is None else dtype, target)
    held = target._numpy_dtype(resolved)
    return target._upload(_paired(np.eye(n, m, dtype=_part(held)), held), route=Route.FACTORY)


def arange(
    start: int | float,
    stop: int | float | None = None,
    step: int | float = 1,
    dtype: Element | None = None,
    device: DeviceArg = None,
) -> Tensor:
    """The values from `start` up to `stop` by `step` (from 0 when `stop` is omitted), int64 for ints and float32 for
    any float, unless `dtype` names another type."""
    target = _target(device)
    if stop is None:
        start, stop = 0, start
    default = f32 if any(isinstance(value, float) for value in (start, stop, step)) else i64
    resolved = _resolve(default if dtype is None else dtype, target)
    held = target._numpy_dtype(resolved)
    return target._upload(_paired(np.arange(start, stop, step, dtype=_part(held)), held), route=Route.FACTORY)


def zeros_like(x: ArrayLike, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Zeros with the shape of `x` and its dtype unless `dtype` names another, on `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return _filled(shape, 0, element, target)


def ones_like(x: ArrayLike, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Ones with the shape of `x` and its dtype unless `dtype` names another, on `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return _filled(shape, 1, element, target)


def full_like(x: ArrayLike, fill: bool | int | float, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor with the shape of `x` holding `fill`, with the dtype of `x` unless `dtype` names another, on
    `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return _filled(shape, fill, element, target)


def empty_like(x: ArrayLike, dtype: Element | None = None, device: DeviceArg = None) -> Tensor:
    """Uninitialized memory with the shape of `x` and its dtype unless `dtype` names another, on `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return _allocated(shape, element, target)


HOST_FACTORIES.update(
    {
        "zeros": zeros,
        "full": full,
        "eye": eye,
        "arange": arange,
        "empty": empty,
        "empty_like": empty_like,
    }
)
