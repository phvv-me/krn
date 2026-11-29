import logging
from collections.abc import Callable, Mapping
from functools import cached_property
from math import prod
from time import perf_counter
from typing import TYPE_CHECKING

from ... import Tensor, Tiles, empty
from ... import types as T
from ..._internals.budget import BoundedMap
from ..._internals.dataclass import value
from ...runtime.api import Stream
from .. import lib_cudnn, lib_nv
from ..lib import matmul
from .constants import ROWS, TILE
from .kernels import depthwise, pointwise, products
from .window import Window

if TYPE_CHECKING:
    from .conv import Axes, Conv

log = logging.getLogger(__name__)
_chosen: BoundedMap[lib_cudnn.Problem, str] = BoundedMap()


@value
class Call[E: T.fp]:
    """One call of a `Conv`, its arguments at three spatial axes (a lower rank's leading axes size 1)."""

    conv: Conv
    x: Tensor[E]
    w: Tensor[E]

    @cached_property
    def dilation(self) -> tuple[int, ...]:
        return _per_axis(self.conv.dilation, self.rank, 1)

    @cached_property
    def filters(self) -> int:
        return self.w.shape[1] * self.conv.groups if self.conv.transposed else self.w.shape[0]

    @cached_property
    def padding(self) -> tuple[int, ...]:
        return _per_axis(self.conv.padding, self.rank, 0)

    @cached_property
    def rank(self) -> int:
        return len(self.x.shape) - 2

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """The output's depth, height and width."""
        extents = zip(self.spatial, self.stride, self.padding, self.dilation, self.taps, strict=True)
        if self.conv.transposed:
            extra = _per_axis(self.conv.output_padding, self.rank, 0)
            sizes = ((i - 1) * s - 2 * p + d * (k - 1) + 1 for i, s, p, d, k in extents)
            return tuple(size + more for size, more in zip(sizes, extra, strict=True))
        return tuple((i + 2 * p - d * (k - 1) - 1) // s + 1 for i, s, p, d, k in extents)

    @cached_property
    def spatial(self) -> tuple[int, ...]:
        return _per_axis(tuple(self.x.shape[2:]), self.rank, 1)

    @cached_property
    def stride(self) -> tuple[int, ...]:
        return _per_axis(self.conv.stride, self.rank, 1)

    @cached_property
    def taps(self) -> tuple[int, ...]:
        return _per_axis(tuple(self.w.shape[2:]), self.rank, 1)

    @cached_property
    def product(self) -> bool:
        """Whether the call is one matrix product an image: a float32 1 x 1 convolution of one group, of stride 1 and
        no padding, not transposed. The image as (channels, positions) is then the right operand as it lies."""
        plain = self.conv.groups == 1 and not self.conv.transposed and self.x.dtype == T.f32
        return plain and self.taps == self.stride == (1, 1, 1) and self.padding == (0, 0, 0)

    @cached_property
    def problem(self) -> lib_cudnn.Problem:
        """The call as cuDNN reads it, a 1-D convolution as a 2-D one of height 1; it also names the call among the
        measured routes."""
        kept = max(self.rank, 2)
        lead = (1,) * (kept - self.rank)
        return lib_cudnn.Problem(
            dtype=self.x.dtype,
            x=(*self.x.shape[:2], *lead, *self.x.shape[2:]),
            w=(*self.w.shape[:2], *lead, *self.w.shape[2:]),
            out=(self.x.shape[0], self.filters, *self.sizes[3 - kept :]),
            stride=self.stride[3 - kept :],
            padding=self.padding[3 - kept :],
            dilation=self.dilation[3 - kept :],
            groups=self.conv.groups,
            transposed=self.conv.transposed,
        )

    def _launch_product(self, out: Tensor[E]) -> None:
        """A 1 x 1 convolution as the library product of the weights, (filters, channels), and each image, (channels,
        positions), into the image's output."""
        images, channels = self.x.shape[:2]
        positions = prod(self.sizes)
        weights = self.w.reshape(self.filters, channels)
        x, held = self.x.reshape(images, channels, positions), out.reshape(images, self.filters, positions)
        for image in range(images):
            matmul(weights, lib_nv.slab(x, image), out=lib_nv.slab(held, image))

    def _launch_cudnn(self, out: Tensor[E]) -> None:
        """The vendor's convolution."""
        lib_cudnn.convolve(self.x, self.w, out, self.problem, self.x.device.launch_stream())

    def _launch_depthwise(self, out: Tensor[E]) -> None:
        images, channels = self.x.shape[:2]
        depthwise[self.x.device](
            self.x.reshape(images, channels, *self.spatial),
            self.w.reshape(channels, *self.taps),
            out.reshape(images, channels, *self.sizes),
            self._window(tuple(-p for p in self.padding), flip=False),
            launch=Tiles((images * channels * self.sizes[0], self.sizes[1], self.sizes[2]), (1, ROWS, TILE)),
        )

    def _launch_pointwise(self, out: Tensor[E]) -> None:
        images, channels = self.x.shape[:2]
        groups, pixels = self.conv.groups, self.spatial[0] * self.spatial[1] * self.spatial[2]
        inner, outer = channels // groups, self.filters // groups
        if self.conv.transposed:
            weights = self.w.reshape(groups, inner, outer).transpose(0, 2, 1)
        else:
            weights = self.w.reshape(groups, outer, inner)
        pointwise[self.x.device](
            self.x.reshape(images, groups, inner, pixels),
            weights,
            out.reshape(images, groups, outer, pixels),
            launch=Tiles((images, groups * -(-outer // TILE) * TILE, pixels), (1, TILE, TILE)),
        )

    def _launch_products(self, out: Tensor[E]) -> None:
        images, channels = self.x.shape[:2]
        groups = self.conv.groups
        inner, outer = channels // groups, self.filters // groups
        tapped = self.w.reshape(channels * outer, self.taps[0] * self.taps[1] * self.taps[2]).T.copy()
        if self.conv.transposed:
            weights = tapped.reshape(*self.taps, groups, inner, outer).transpose(3, 0, 1, 2, 5, 4)
            offsets = tuple(p - (k - 1) * d for k, d, p in zip(self.taps, self.dilation, self.padding, strict=True))
        else:
            weights = tapped.reshape(*self.taps, groups, outer, inner).transpose(3, 0, 1, 2, 4, 5)
            offsets = tuple(-p for p in self.padding)
        products[self.x.device](
            self.x.reshape(images, groups, inner, *self.spatial),
            weights,
            out.reshape(images, groups, outer, *self.sizes),
            self._window(offsets, flip=self.conv.transposed),
            launch=Tiles(
                (images * self.sizes[0] * self.sizes[1], groups * -(-outer // TILE) * TILE, self.sizes[2]),
                (1, TILE, TILE),
            ),
        )

    def _window(self, offsets: tuple[int, ...], *, flip: bool) -> Window:
        """The window of taps at these offsets, with the call's stride and dilation."""
        parts = zip(("scale", "offset", "dilation"), (self.stride, offsets, self.dilation), strict=True)
        fields = {
            f"{part}_{axis}": number for part, numbers in parts for axis, number in zip("dhw", numbers, strict=True)
        }
        return Window(**fields, flip=int(flip))

    def run(self) -> Tensor[E]:
        """The output, from the depthwise, the pointwise or the general kernel, whichever the arguments take."""
        images, channels = self.x.shape[:2]
        out = empty((images, self.filters, *self.sizes[3 - self.rank :]), dtype=self.x.dtype, device=self.x.device)
        if lib_cudnn.takes(self.x):
            routes = {"cudnn": self._launch_cudnn} | ({"product": self._launch_product} if self.product else {})
            _fastest(self.problem, routes, out, self.x.device.launch_stream())
            return out
        if self.stride[2] != 1 or (self.conv.transposed and self.stride != (1, 1, 1)):
            raise NotImplementedError(
                f"krn.lib.convolution.Conv: stride {self.stride[3 - self.rank :]} reads every stride-th input column "
                f"{'of a transposed convolution ' if self.conv.transposed else ''}through a strided tile read, which "
                "the IL does not build yet; stride 1 along the last axis (along every axis when transposed) is built"
            )
        if self.conv.groups == channels == self.filters and not self.conv.transposed and self.stride[1] == 1:
            self._launch_depthwise(out)
        elif self.taps == self.stride == (1, 1, 1) and self.padding == (0, 0, 0):
            self._launch_pointwise(out)
        else:
            self._launch_products(out)
        return out


def _fastest[E: T.fp](
    problem: lib_cudnn.Problem, routes: Mapping[str, Callable[[Tensor[E]], None]], out: Tensor[E], stream: Stream
) -> None:
    """Run the fastest of `routes` into `out`. The first call of a problem runs each route once to make its plans,
    times one more run of each with the stream waited for, and keeps the name of the fastest for the later calls."""
    if problem in _chosen:
        routes[_chosen[problem]](out)
        return
    seconds = {}
    for name, route in routes.items():
        route(out)
        lib_nv.sync(stream)
        start = perf_counter()
        route(out)
        lib_nv.sync(stream)
        seconds[name] = perf_counter() - start
    chosen = _chosen.setdefault(problem, min(seconds, key=seconds.__getitem__))
    log.info("conv: %s takes %s of %s", problem, chosen, seconds)


def _per_axis(value: Axes, rank: int, fill: int) -> tuple[int, ...]:
    """An int, or one int per spatial axis, as three: the missing leading axes take `fill`."""
    values = (value,) * rank if isinstance(value, int) else tuple(value)
    return (*(fill,) * (3 - rank), *values)
