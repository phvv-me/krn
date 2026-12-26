from typing import TYPE_CHECKING, cast

from ...errors import PlacementError
from ...facts.targets import Apple
from ...frontend.tensor import Tensor
from ...layout import product_shape
from ...runtime.api import Stream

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
    stream = stream or a.device.launch_stream()
    owners = (b.device, stream.device, a.device if out is None else out.device)
    if any(owner is not a.device for owner in owners):
        raise PlacementError(
            f"a product on {a.device.token} takes no matrix or stream of another device",
            "copy the matrices to one device with krn.tensor(x.numpy(), device=device)",
        )
    return stream
