from typing import TYPE_CHECKING, cast

from ..facts.targets import Apple
from ..frontend.tensor import Tensor
from ..runtime.api import Stream

if TYPE_CHECKING:
    from ..backends._metal import MetalStream, MetalTensor

# The two casts below: every tensor and stream of an Apple GPU device is the Metal backend's by construction, and the
# class cannot be tested here, since importing the backend loads Metal, which `import krn` must not.


def metal_tensor(tensor: Tensor) -> MetalTensor | None:
    """`tensor` as the Metal backend's when it lives on an Apple GPU, else None."""
    return cast("MetalTensor", tensor) if isinstance(tensor.device.target, Apple) else None


def metal_stream(stream: Stream) -> MetalStream | None:
    """`stream` as the Metal backend's when it is an Apple GPU's, else None."""
    return cast("MetalStream", stream) if isinstance(stream.device.target, Apple) else None
