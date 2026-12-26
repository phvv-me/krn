from typing import overload

import numpy as np

from .._devices.owner import DLDevice, dlpack_owner
from ..compiler.dtypes import from_sketch, to_sketch
from ..errors import PlacementError, TargetError, require_aligned
from ..frontend.memory import HOST_FACTORIES, DeviceArg, Shape, SupportsDLPack, Tensor, shape_dims
from ..frontend.tile import Rank
from ..types.numbers.floating import f32
from ..types.numbers.integer import i64, u1
from ..types.numbers.scalar import Scalar
from . import api
from .api import Device
from .arguments import card_dtype, numpy_dtype
from .interop import Nested, Source, host_array

type ArrayLike = Tensor | np.ndarray | Nested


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


def _inferred(value: bool | int | float) -> type[Scalar]:
    """The element type torch gives a Python value: bool for a bool, int64 for an int, float32 for a float."""
    match value:
        case bool():
            return u1
        case int():
            return i64
        case _:
            return f32


def filled(shape: Shape, fill: bool | int | float, element: type[Scalar], target: Device) -> Tensor:
    """A tensor of `shape` holding `fill`, built on the host and copied to `target` once."""
    value = from_sketch(element).literal(fill, "krn.full: the value")
    held = numpy_dtype(element)
    return target._upload(_paired(np.full(shape_dims(shape), value, dtype=_part(held)), held))


def _part(held: np.dtype) -> np.dtype:
    """The type of each part of a host type that is a record of 2 parts, and any other host type itself."""
    return held if held.names is None else held[0]


def _paired(values: np.ndarray, held: np.dtype) -> np.ndarray:
    """`values` as an array of the host type `held`, of the same shape."""
    if held.names is None:
        return values
    records = np.zeros(values.shape, held)
    records[held.names[0]] = values
    records[held.names[1]] = int(held.names[1] == "den")
    return records


def _allocated(shape: Shape, element: type[Scalar], target: Device) -> Tensor:
    """Uninitialized memory of `shape` on `target`."""
    return target._empty(element, *shape_dims(shape))


def _like(x: ArrayLike, dtype: type[Scalar] | None, target: Device) -> tuple[tuple[int, ...], type[Scalar]]:
    """The shape of `x` and the element type a call takes from it: its own dtype, unless `dtype` names another."""
    if isinstance(x, Tensor):
        return tuple(x.shape), x.dtype if dtype is None else dtype
    array = np.asarray(x)
    source = to_sketch(card_dtype(array.dtype, target.target.arch))
    return array.shape, source if dtype is None else dtype


def _imported(obj: SupportsDLPack, dtype: type[Scalar] | None, target: Device) -> Tensor:
    """The tensor over a device array, which only the device that owns the array imports."""
    owner = dlpack_owner(api.device_session(), *obj.__dlpack_device__())
    if owner is not target:
        raise PlacementError(
            f"the array is on {owner.token}, not {target.token}",
            f"copy it to {target.token} on its own device, or create the tensor on {owner.token}",
        )
    if dtype is None:
        raise TargetError(
            "tensor",
            target.target.arch,
            "the dtype of a device array is not read from its DLPack capsule yet",
            "pass dtype= with the element type the array holds",
        )
    return target._import_dlpack(obj, dtype)


def _make(obj: Source, dtype: type[Scalar] | None, device: DeviceArg, *, copy: bool) -> Tensor:
    """The tensor of `obj` on `device`: a copy, or without `copy` a view of the memory where the device can share it.

    The upload is the copy, so the host converts the array first only where its type or layout differs."""
    target = _target(device)
    if isinstance(obj, SupportsDLPack) and obj.__dlpack_device__()[0] != DLDevice.CPU:
        view = _imported(obj, dtype, target)
        return view.copy() if copy else view
    array = host_array(obj, typed=dtype is not None)
    require_aligned(array)
    element = to_sketch(card_dtype(array.dtype, target.target.arch)) if dtype is None else dtype
    if not copy and (shared := target.share(array, element, write=array.flags.writeable)) is not None:
        return shared
    return target._upload(np.asarray(array, dtype=numpy_dtype(element), order="C"))


@overload
def tensor[E: Scalar, R: Rank](obj: Source, dtype: type[E], device: DeviceArg = None) -> Tensor[E, R]: ...
@overload
def tensor[E: Scalar, R: Rank](obj: Source, dtype: None = None, device: DeviceArg = None) -> Tensor[E, R]: ...
def tensor(obj: Source, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor on `device` holding a copy of the values of `obj`, the object's own dtype unless `dtype` names one, as
    `torch.tensor` copies."""
    return _make(obj, dtype, device, copy=True)


@overload
def asarray[E: Scalar, R: Rank](obj: Source, dtype: type[E], device: DeviceArg = None) -> Tensor[E, R]: ...
@overload
def asarray[E: Scalar, R: Rank](obj: Source, dtype: None = None, device: DeviceArg = None) -> Tensor[E, R]: ...
def asarray(obj: Source, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor on `device` holding the values of `obj`, as `torch.as_tensor` and `np.asarray` do: a view of the memory
    where the device and the protocol can share it (the CPU shares a DLPack producer's host memory, and the Apple GPU
    shares the host pages that DLPack describes), and a copy otherwise."""
    return _make(obj, dtype, device, copy=False)


def zeros(shape: Shape, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """Zeros of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return filled(shape, 0, f32 if dtype is None else dtype, target)


def ones(shape: Shape, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """Ones of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return filled(shape, 1, f32 if dtype is None else dtype, target)


def full(shape: Shape, fill: bool | int | float, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """A tensor of `shape` holding `fill`, whose type is that of the fill unless `dtype` names one, and which must
    fit."""
    target = _target(device)
    return filled(shape, fill, _inferred(fill) if dtype is None else dtype, target)


def empty(shape: Shape, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """Uninitialized memory of `shape` on `device`, float32 unless `dtype` names another type."""
    target = _target(device)
    return _allocated(shape, f32 if dtype is None else dtype, target)


def eye(n: int, m: int | None = None, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """A matrix of `n` rows and `m` columns (`n` when omitted) with ones on the diagonal, float32 unless `dtype` names
    another type."""
    target = _target(device)
    held = numpy_dtype(f32 if dtype is None else dtype)
    return target._upload(_paired(np.eye(n, m, dtype=_part(held)), held))


def arange(
    start: int | float,
    stop: int | float | None = None,
    step: int | float = 1,
    dtype: type[Scalar] | None = None,
    device: DeviceArg = None,
) -> Tensor:
    """The values from `start` up to `stop` by `step` (from 0 when `stop` is omitted), int64 for ints and float32 for
    any float, unless `dtype` names another type."""
    target = _target(device)
    if stop is None:
        start, stop = 0, start
    default = f32 if any(isinstance(value, float) for value in (start, stop, step)) else i64
    held = numpy_dtype(default if dtype is None else dtype)
    return target._upload(_paired(np.arange(start, stop, step, dtype=_part(held)), held))


def zeros_like(x: ArrayLike, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """Zeros with the shape of `x` and its dtype unless `dtype` names another, on `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return filled(shape, 0, element, target)


def ones_like(x: ArrayLike, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
    """Ones with the shape of `x` and its dtype unless `dtype` names another, on `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return filled(shape, 1, element, target)


def full_like(
    x: ArrayLike, fill: bool | int | float, dtype: type[Scalar] | None = None, device: DeviceArg = None
) -> Tensor:
    """A tensor with the shape of `x` holding `fill`, with the dtype of `x` unless `dtype` names another, on
    `device`."""
    target = _target(device)
    shape, element = _like(x, dtype, target)
    return filled(shape, fill, element, target)


def empty_like(x: ArrayLike, dtype: type[Scalar] | None = None, device: DeviceArg = None) -> Tensor:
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
