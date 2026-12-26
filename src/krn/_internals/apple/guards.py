from typing import TYPE_CHECKING, cast

from ..._devices.access import require_argument_access, require_stream_owner
from ...facts.targets import Apple
from ...frontend.tensor import Tensor
from ...layout import product_shape
from ...runtime.api import Stream, current_stream

if TYPE_CHECKING:
    from .backend import MetalStream, MetalTensor


def metal_tensor(tensor: Tensor) -> MetalTensor | None:
    """`tensor` as the Metal backend's when it lives on an Apple GPU, else None."""
    return cast("MetalTensor", tensor) if isinstance(tensor.device.target, Apple) else None


def metal_stream(stream: Stream) -> MetalStream | None:
    """`stream` as the Metal backend's when it is an Apple GPU's, else None."""
    return cast("MetalStream", stream) if isinstance(stream.device.target, Apple) else None


def product_stream(a: Tensor, b: Tensor, out: Tensor | None, stream: Stream | None) -> Stream:
    """Check the matrices and their owners before binding raw Metal buffers to a native product."""
    if len(product_shape(a, b, out)) != 2:
        raise ValueError("the native Metal product requires two matrices")
    require_argument_access(a.device, b.device)
    if out is not None:
        require_argument_access(a.device, out.device)
    stream = stream or current_stream.get() or a.device.default_stream
    require_stream_owner(stream.device, a.device)
    return stream
