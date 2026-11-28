"""Storage mapping for byte-addressable views: logical coordinates to byte offsets, independent of thread ownership.

A view is a shape, one byte stride per axis, a byte offset and an element size. What must fit in storage is the
reachable span, never the element count, since a broadcast view reaches fewer bytes than it has elements. A negative
stride walks back from the offset, so the span runs from the lowest element to one past the highest, and only a
lowering that lists itself in NEGATIVE_STRIDE_LOWERINGS may address such a view (#layout-negative). A writable view maps
each element to bytes of its own; only a read-only view may broadcast a stride of zero.
"""

from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum, auto
from functools import cached_property, lru_cache
from math import prod
from typing import TYPE_CHECKING

from ...errors import LayoutError
from ..dataclass import value

if TYPE_CHECKING:
    from .packed import PackedDescriptor

INT64_MAX = 2**63 - 1
VIEWS = 512  # the views kept built, by their fields: the same shapes recur launch after launch


class Lowering(StrEnum):
    """The code generators that address storage through a view."""

    CPU = auto()
    CUDA = auto()
    METAL = auto()


NEGATIVE_STRIDE_LOWERINGS: frozenset[Lowering] = frozenset()  # no lowering addresses negative strides yet


def _contiguous_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    strides: list[int] = []
    stride = itemsize
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    return tuple(reversed(strides))


def _reshaped_strides(
    shape: tuple[int, ...], strides: tuple[int, ...], new_shape: tuple[int, ...], itemsize: int
) -> tuple[int, ...] | None:
    """The strides of `new_shape` over the same bytes, or None when no metadata-only reshape exists.

    Axes of extent one carry no address and are skipped. Consecutive axes of one group merge into a single axis only
    when each stride equals the next stride times the next extent; the new axes of the group are cut from the merged
    stride.
    """
    if 0 in shape:
        return _contiguous_strides(new_shape, itemsize)
    old = [(extent, stride) for extent, stride in zip(shape, strides, strict=True) if extent != 1]
    new = [axis for axis, extent in enumerate(new_shape) if extent != 1]
    result = list(_contiguous_strides(new_shape, itemsize))
    i = j = 0
    while i < len(old):
        first_old, first_new = i, j
        size_old, size_new = old[i][0], new_shape[new[j]]
        i, j = i + 1, j + 1
        while size_old != size_new:
            if size_old < size_new:
                size_old, i = size_old * old[i][0], i + 1
            else:
                size_new, j = size_new * new_shape[new[j]], j + 1
        if any(old[k][1] != old[k + 1][1] * old[k + 1][0] for k in range(first_old, i - 1)):
            return None
        stride = old[i - 1][1]
        for k in reversed(range(first_new, j)):
            result[new[k]] = stride
            stride *= new_shape[new[k]]
    return tuple(result)


@value
class ViewDescriptor:
    """A byte-addressable view: element (i, j, ...) starts at byte_offset + sum(index * byte_stride) over the axes.

    `dtype` names the element for messages, `owner` names the storage that keeps the bytes alive and `device` the
    device they live on. Writable views reject aliasing; read-only views admit broadcasting.
    """

    shape: tuple[int, ...]
    byte_strides: tuple[int, ...]
    itemsize: int
    dtype: str
    owner: str
    device: str
    byte_offset: int = 0
    writable: bool = True
    packed: PackedDescriptor | None = None  # sub-byte elements: the shape is one contiguous packed buffer, itemsize 1

    @classmethod
    @lru_cache(maxsize=VIEWS)
    def contiguous(
        cls, shape: tuple[int, ...], *, itemsize: int, dtype: str, owner: str, device: str
    ) -> ViewDescriptor:
        """The dense row-major view of `shape`, the default layout that every other view departs from."""
        return cls(
            shape=shape,
            byte_strides=_contiguous_strides(shape, itemsize),
            itemsize=itemsize,
            dtype=dtype,
            owner=owner,
            device=device,
        )

    def __post_init__(self) -> None:
        if len(self.shape) != len(self.byte_strides):
            raise LayoutError(
                f"shape {self.shape} has rank {len(self.shape)} but byte_strides {self.byte_strides} has "
                f"{len(self.byte_strides)} entries: give one byte stride for each axis"
            )
        if self.itemsize <= 0 or not (self.dtype and self.owner and self.device):
            raise LayoutError(
                f"element size {self.itemsize} with dtype {self.dtype!r}, owner {self.owner!r} and device "
                f"{self.device!r}: the element size must be positive and each name must be given"
            )
        if any(extent < 0 for extent in self.shape):
            raise LayoutError(f"shape {self.shape} has a negative extent: extents count elements")
        if self.byte_offset < 0:
            raise LayoutError(f"byte offset {self.byte_offset} is negative: the offset is a position in storage")
        if self.byte_offset % self.itemsize or any(stride % self.itemsize for stride in self.byte_strides):
            raise LayoutError(
                f"byte offset {self.byte_offset} and byte strides {self.byte_strides} must be multiples of the "
                f"{self.itemsize}-byte {self.dtype} element so every element starts aligned: re-base the view on an "
                "aligned offset"
            )
        if self.packed is not None and (
            self.itemsize != 1 or self.byte_offset or self.byte_strides != _contiguous_strides(self.shape, 1)
        ):
            raise LayoutError(
                f"a packed {self.dtype} view is one contiguous buffer from its first element, but its byte strides "
                f"{self.byte_strides} and offset {self.byte_offset} are not that: strided, offset, transposed and "
                "tiled views of sub-byte elements are not built"
            )
        if self.start < 0:
            raise LayoutError(
                f"the view reaches byte {self.start}, before its storage starts: the negative strides "
                f"{self.byte_strides} walk back past offset {self.byte_offset}; raise the offset or shrink the shape"
            )
        if self.end > INT64_MAX:
            raise LayoutError(
                f"the view reaches byte {self.end}, past the signed 64-bit address range: shrink the shape or strides"
            )
        if self.writable and not self.provably_disjoint():
            raise LayoutError(
                f"writable view with byte strides {self.byte_strides} is not proven to give each element bytes of its "
                "own, so its stores could race: make the view read-only, or copy it into dense storage"
            )

    @cached_property
    def start(self) -> int:
        """The lowest byte any element touches: the offset pulled back by each negative stride. An empty view reaches
        nothing past its offset."""
        if 0 in self.shape:
            return self.byte_offset
        return self.byte_offset + sum((n - 1) * s for n, s in zip(self.shape, self.byte_strides, strict=True) if s < 0)

    @cached_property
    def end(self) -> int:
        """One past the highest byte any element touches. An empty view reaches nothing past its offset, and a packed
        view reaches its whole buffer, since its elements share bytes."""
        if self.packed is not None:
            return self.packed.nbytes
        if 0 in self.shape:
            return self.byte_offset
        last = sum((n - 1) * s for n, s in zip(self.shape, self.byte_strides, strict=True) if s > 0)
        return self.byte_offset + last + self.itemsize

    @property
    def logical_size(self) -> int:
        """The element count the program indexes. A broadcast view indexes more elements than bytes it reaches, so
        storage is checked against span_bytes, never against this count."""
        return prod(self.shape)

    @property
    def span_bytes(self) -> int:
        """The bytes storage must hold: from the lowest byte any element touches to one past the highest."""
        return self.end - self.start

    def admit(self, lowering: Lowering) -> None:
        """Raise unless `lowering` addresses this view. Positive strides pass everywhere; a negative stride passes only
        where `lowering` is listed in NEGATIVE_STRIDE_LOWERINGS."""
        if any(s < 0 for s in self.byte_strides) and lowering not in NEGATIVE_STRIDE_LOWERINGS:
            raise LayoutError(
                f"byte strides {self.byte_strides} include a negative stride, which the {lowering} lowering does not "
                "address yet (#layout-negative): copy the view into contiguous storage, or use a lowering that admits "
                "negative strides"
            )

    def provably_disjoint(self) -> bool:
        """Whether every element owns its bytes, by a sufficient test: sorted by stride magnitude, each axis clears the
        bytes the axes inside it reach. A negative stride walks the same elements in reverse, so its magnitude decides.
        The test is conservative, so an interleaved layout can be disjoint and still fail it. An empty view has no
        element to race, so it is disjoint whatever its strides."""
        if 0 in self.shape:
            return True
        if self.packed is not None:
            return False  # sub-byte elements share their bytes, so no element owns its own
        reach = self.itemsize
        for stride, extent in sorted((abs(s), n) for n, s in zip(self.shape, self.byte_strides, strict=True) if n > 1):
            if stride < reach:
                return False
            reach += (extent - 1) * stride
        return True

    def require_within(self, nbytes: int) -> None:
        """Raise unless the reachable span, from its start to its end, fits in storage of `nbytes` bytes."""
        if self.end > nbytes:
            raise LayoutError(
                f"the view reaches byte {self.end} but its storage holds {nbytes} bytes: the reachable span is the "
                f"bound, not the {prod(self.shape)} elements"
            )

    @property
    def element_strides(self) -> tuple[int, ...]:
        """The byte strides counted in elements, the units a launch ABI carries. Exact, since __post_init__ requires
        every byte stride to be a multiple of the element size."""
        return tuple(stride // self.itemsize for stride in self.byte_strides)

    @property
    def element_offset(self) -> int:
        """The byte offset counted in elements, exact for the same reason as element_strides."""
        return self.byte_offset // self.itemsize

    @classmethod
    def from_elements(
        cls,
        *,
        shape: tuple[int, ...],
        element_strides: tuple[int, ...],
        element_offset: int,
        itemsize: int,
        dtype: str,
        owner: str,
        device: str,
        writable: bool = True,
    ) -> ViewDescriptor:
        """The view that a launch ABI's element strides and offset describe: the inverse of element_strides and
        element_offset, so a view survives the trip through the ABI unchanged."""
        return cls(
            shape=shape,
            byte_strides=tuple(stride * itemsize for stride in element_strides),
            itemsize=itemsize,
            dtype=dtype,
            owner=owner,
            device=device,
            byte_offset=element_offset * itemsize,
            writable=writable,
        )

    def transpose(self, axes: Sequence[int] | None = None) -> ViewDescriptor:
        """Permute the axes, reversed by default. Only metadata changes, so a transpose never copies."""
        order = tuple(range(len(self.shape)))[::-1] if axes is None else tuple(axes)
        if sorted(order) != list(range(len(self.shape))):
            raise LayoutError(f"axes {order} are not a permutation of the {len(self.shape)} axes of {self.shape}")
        return replace(
            self,
            shape=tuple(self.shape[a] for a in order),
            byte_strides=tuple(self.byte_strides[a] for a in order),
        )

    def reshape(self, shape: tuple[int, ...], *, copy_owner: str | None = None) -> ViewDescriptor:
        """The same elements in `shape`. Metadata-only when the strides can express it.

        Otherwise the bytes must move, which needs `copy_owner`, the owner of the new contiguous copy. Without it the
        reshape raises, so a copy is never made silently.
        """
        if prod(shape) != prod(self.shape):
            raise LayoutError(f"reshape {self.shape} to {shape} changes the element count {prod(self.shape)}")
        if (reshaped := _reshaped(self, shape)) is not None:
            return reshaped
        if copy_owner is None:
            raise LayoutError(
                f"reshape {self.shape} to {shape} needs a copy: these strides cannot express the new shape without "
                "moving bytes; pass copy_owner to name the owner of a contiguous copy"
            )
        return replace(
            self,
            shape=shape,
            byte_strides=_contiguous_strides(shape, self.itemsize),
            byte_offset=0,
            owner=copy_owner,
        )

    def tile(self, block: tuple[int, ...]) -> ViewDescriptor:
        """Split each axis into a grid of `block`-sized tiles. The grid axes come first, so element (g, b) of the result
        is element g * block + b of this view. Metadata only, so no bytes move. A block must divide its extent: a ragged
        tail has no tile shape, so pad the view or slice the tail as a bounded tile."""
        if len(block) != len(self.shape):
            raise LayoutError(
                f"block {block} has rank {len(block)} but shape {self.shape} has rank {len(self.shape)}: give one "
                "block extent for each axis"
            )
        if any(b <= 0 or extent % b for extent, b in zip(self.shape, block, strict=True)):
            raise LayoutError(
                f"block {block} must be positive and divide shape {self.shape}: a ragged tail has no tile shape, so "
                "pad the view or slice the tail as a bounded tile"
            )
        grid = tuple(extent // b for extent, b in zip(self.shape, block, strict=True))
        grid_strides = tuple(stride * b for stride, b in zip(self.byte_strides, block, strict=True))
        return replace(self, shape=grid + block, byte_strides=grid_strides + self.byte_strides)

    def compose(
        self, shape: tuple[int, ...], element_strides: tuple[int, ...], element_offset: int = 0
    ) -> ViewDescriptor:
        """The view whose element c is this view's element at row-major flat index element_offset + sum(c * stride),
        with the strides and offset counted in this view's elements. Metadata only when this view is one strided run
        of elements, as a dense view is; any other view is refused, since its composed bytes are not one stride. Every
        flat index the composition reaches must lie inside this view."""
        if len(shape) != len(element_strides):
            raise LayoutError(
                f"shape {shape} has rank {len(shape)} but element_strides {element_strides} has {len(element_strides)} "
                "entries: give one element stride for each axis"
            )
        run = _reshaped_strides(self.shape, self.byte_strides, (self.logical_size,), self.itemsize)
        if run is None:
            raise LayoutError(
                f"composing a view of shape {self.shape} with byte strides {self.byte_strides} needs its elements in "
                "one strided run, which these strides do not form: copy the view into contiguous storage first"
            )
        (flat_stride,) = run
        if 0 not in shape:
            spans = [(extent - 1) * stride for extent, stride in zip(shape, element_strides, strict=True)]
            low = element_offset + sum(min(0, span) for span in spans)
            high = element_offset + sum(max(0, span) for span in spans)
            if low < 0 or high >= self.logical_size:
                raise LayoutError(
                    f"the composition reaches flat indices {low} to {high}, outside the {self.logical_size} elements "
                    "of this view: shrink the shape or move element_offset"
                )
        return replace(
            self,
            shape=shape,
            byte_strides=tuple(stride * flat_stride for stride in element_strides),
            byte_offset=self.byte_offset + element_offset * flat_stride,
        )


@lru_cache(maxsize=VIEWS)
def _reshaped(view: ViewDescriptor, shape: tuple[int, ...]) -> ViewDescriptor | None:
    """`view` in `shape` when its strides express it, built and validated once for each view and shape."""
    strides = _reshaped_strides(view.shape, view.byte_strides, shape, view.itemsize)
    return None if strides is None else replace(view, shape=shape, byte_strides=strides)
