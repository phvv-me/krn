"""Group adjacent scalar elements into naturally aligned words without moving storage."""

from ..frontend.tensor import Tensor
from ..types import f32, u64


def word_shape(tensor: Tensor) -> tuple[int, ...]:
    """Keep matrix rows for FP32 pairs and flatten four-element half words."""
    if tensor.dtype is f32 and len(tensor.shape) == 2:
        return tensor.shape[0], tensor.shape[1] // 2
    return (tensor.view.span_bytes // 8,)


def word_access(tensor: Tensor) -> str:
    """Check that each row starts and ends on a complete word."""
    view = tensor.view
    width = 2 if tensor.dtype is f32 and len(tensor.shape) == 2 else 4
    if view.packed is not None or view.itemsize * width != 8 or not tensor.shape or tensor.shape[-1] % width:
        return "incomplete words"
    if view.byte_offset % 8 or view.base_mod_16 % 8:
        return "unaligned start"
    layout = tensor.layout
    if not layout.contiguous or not layout.row_major:
        return "strided rows"
    return "aligned"


def has_vector_rows(tensor: Tensor) -> bool:
    """Whether every row starts on a 16-byte boundary and holds whole 16-byte vectors."""
    view = tensor.view
    return (
        word_access(tensor) == "aligned"
        and not view.byte_offset % 16
        and not view.base_mod_16
        and not tensor.shape[-1] * view.itemsize % 16
    )


def matches_words(source: Tensor, other: Tensor) -> bool:
    """Only replay the exact word view of the recorded tensor."""
    return (
        other.dtype is u64
        and source.view.device == "cuda"
        and word_access(source) == "aligned"
        and other.shape == word_shape(source)
        and other.view.byte_strides == ((8,) if len(other.shape) == 1 else (8 * other.shape[1], 8))
        and other.view.byte_offset == source.view.byte_offset
    )


def as_words(tensor: Tensor) -> Tensor[u64]:
    """Return a word view of adjacent elements, retaining the producer and allocation."""
    from .._internals.nv.runtime import CUDATensor

    if not isinstance(tensor, CUDATensor):
        raise TypeError("word reads require CUDA storage")
    return tensor.words()
