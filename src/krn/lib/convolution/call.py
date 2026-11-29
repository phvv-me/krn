from dataclasses import replace
from functools import cached_property, partial
from math import prod
from typing import TYPE_CHECKING

from ... import Tensor, Tiles, empty
from ... import types as T
from ..._internals.cuda import libraries
from ..._internals.dataclass import value
from ...facts.targets import NV, Apple
from ...lang.apple import mpsgraph
from ...lang.nv import cudnn
from ..candidates import Declined
from ..general import General
from ..lib import matmul
from .constants import ROWS, TILE
from .kernels import depthwise, pointwise, products
from .problem import Problem
from .window import Window

if TYPE_CHECKING:
    from .conv import Axes, Conv

# The general kernel's tile, as (filters, columns of one output row, channels a product step), and the threads of its
# block (None: the planner's). A matrix unit takes its own blocks of 64 by 64. Float32 on an NVIDIA device runs in
# registers: 512 threads keep 8 by 8 accumulators each of a tile of 128 filters by 256 columns, 64 channels a step, the
# fastest of the tiles measured on the RTX 5080 (2026-11-29).
UNIT: tuple[tuple[int, int, int], int | None] = ((64, 64, 16), None)
REGISTERS: tuple[tuple[int, int, int], int | None] = ((128, 256, 64), 512)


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
    def problem(self) -> Problem:
        """The call as a vendor library reads it, a 1-D convolution as a 2-D one of height 1; it also names the call
        among the measured bodies."""
        kept = max(self.rank, 2)
        lead = (1,) * (kept - self.rank)
        return Problem(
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
        registers = isinstance(self.x.device.target, NV) and self.x.dtype == T.f32
        (high, wide, step), threads = REGISTERS if registers else UNIT
        if registers:
            step = min(step, inner)
        rows = groups * -(-outer // high) * high
        tiles = Tiles((images * self.sizes[0] * self.sizes[1], rows, self.sizes[2]), (1, high, wide))
        products[self.x.device](
            self.x.reshape(images, groups, inner, *self.spatial),
            weights,
            out.reshape(images, groups, outer, *self.sizes),
            self._window(offsets, flip=self.conv.transposed),
            high,
            wide,
            step,
            launch=replace(tiles.blocks, threads=threads),
        )

    def _window(self, offsets: tuple[int, ...], *, flip: bool) -> Window:
        """The window of taps at these offsets, with the call's stride and dilation."""
        parts = zip(("scale", "offset", "dilation"), (self.stride, offsets, self.dilation), strict=True)
        fields = {
            f"{part}_{axis}": number for part, numbers in parts for axis, number in zip("dhw", numbers, strict=True)
        }
        return Window(**fields, flip=int(flip))

    def own(self, out: Tensor[E]) -> None:
        """krn's own kernel for these arguments, the depthwise, the pointwise or the general one."""
        channels = self.x.shape[1]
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

    def run(self) -> Tensor[E]:
        """The output, from the fastest body of `convolved` on the device."""
        images = self.x.shape[0]
        out = empty((images, self.filters, *self.sizes[3 - self.rank :]), dtype=self.x.dtype, device=self.x.device)
        convolved(self, out)
        return out


def _problem[E: T.fp](call: Call[E], out: Tensor[E]) -> Problem:
    return call.problem


@partial(General, key=_problem)
def convolved[E: T.fp](call: Call[E], out: Tensor[E]) -> None:
    """A convolution into `out`: krn's own kernel, and on a device with a vendor library its plan where it is faster."""
    call.own(out)


@convolved.on(NV)
def cudnn_plan[E: T.fp](call: Call[E], out: Tensor[E]) -> None:
    """cuDNN's convolution, forward or as its backward data pass."""
    if not cudnn.takes(call.x):
        raise Declined(f"cuDNN has no convolution of {call.x.dtype.__name__} in this environment")
    cudnn.convolve(call.x, call.w, out, call.problem, call.x.device.launch_stream())


@convolved.on(NV)
def library_product[E: T.fp](call: Call[E], out: Tensor[E]) -> None:
    """A 1 x 1 convolution as the library product of the weights and each image."""
    if not (call.product and cudnn.takes(call.x)):
        raise Declined("only a float32 1 x 1 convolution of one group, stride 1 and no padding is one product an image")
    images, channels = call.x.shape[:2]
    positions = prod(call.sizes)
    weights = call.w.reshape(call.filters, channels)
    x, held = call.x.reshape(images, channels, positions), out.reshape(images, call.filters, positions)
    for image in range(images):
        matmul(weights, libraries.slab(x, image), out=libraries.slab(held, image))


@convolved.on(Apple)
def mpsgraph_plan[E: T.fp](call: Call[E], out: Tensor[E]) -> None:
    """MPSGraph's convolution over the buffers of the tensors."""
    if not mpsgraph.takes(call.x, call.w):
        raise Declined("MPSGraph reads dense float32 or float16 tensors at the start of their buffers")
    mpsgraph.convolve(call.x, call.w, out, call.problem, call.x.device.launch_stream())


def _per_axis(value: Axes, rank: int, fill: int) -> tuple[int, ...]:
    """An int, or one int per spatial axis, as three: the missing leading axes take `fill`."""
    values = (value,) * rank if isinstance(value, int) else tuple(value)
    return (*(fill,) * (3 - rank), *values)
