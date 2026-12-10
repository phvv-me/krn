from dataclasses import replace
from functools import cached_property, partial
from math import prod
from typing import TYPE_CHECKING

from ... import Tensor, empty, zeros
from ... import types as T
from ..._internals.arithmetic import ceildiv
from ..._internals.cuda import libraries
from ..._internals.dataclass import value
from ...facts.targets import NV, Apple, Dtype
from ...lang.apple import mpsgraph
from ...lang.nv import cudnn
from ...layout import layout_of
from ...runtime.api import place
from ..candidates import Declined
from ..general import General, mode_pin
from ..lib import matmul
from ..tiles import launches
from .constants import ROWS, TILE
from .kernels import converted, depthwise, pointwise, products
from .problem import Problem
from .strided import forward_index, strided, transposed_index
from .window import Window

if TYPE_CHECKING:
    from .conv import Axes, Conv

# The general kernel's tile, as (filters, columns of one output row, channels a product step), and the threads of its
# block (None: the planner's). A matrix unit takes its own blocks of 64 by 64; where none takes the type (a CPU),
# the fma fold computes every element of the tile, so it shrinks to the problem's filters, row and channels, which
# keeps 3 channels from padding a step of 16 (2026-12-06). Float32 on an NVIDIA device runs in registers: 512 threads
# keep 8 by 8 accumulators each of a tile of 128 filters by 256 columns, 64 channels a step, the fastest of the tiles
# measured on the RTX 5080 (2026-11-29).
UNIT: tuple[tuple[int, int, int], int | None] = ((64, 64, 16), None)
REGISTERS: tuple[tuple[int, int, int], int | None] = ((128, 256, 64), 512)


@value
class Call[E: T.fp]:
    """One call of a `Conv`, its arguments at three spatial axes (a lower rank's leading axes size 1)."""

    conv: Conv
    x: Tensor[E]
    w: Tensor[E]

    def __post_init__(self) -> None:
        if self.rank not in (1, 2, 3) or len(self.w.shape) != len(self.x.shape):
            raise ValueError(f"Conv requires one to three matching spatial axes, got {self.x.shape} and {self.w.shape}")
        if self.x.dtype != self.w.dtype:
            raise TypeError(f"Conv requires matching input and filter dtypes, got {self.x.dtype} and {self.w.dtype}")
        groups = self.conv.groups
        channels = self.x.shape[1]
        expected = self.w.shape[0] if self.conv.transposed else self.w.shape[1] * groups
        if (
            min(groups, channels, self.filters) < 1
            or channels != expected
            or channels % groups
            or self.filters % groups
        ):
            raise ValueError(
                f"Conv has incompatible channels for {groups} groups: input {self.x.shape}, filter {self.w.shape}"
            )
        if min(*self.stride, *self.dilation, *self.taps) < 1 or min(self.padding) < 0:
            raise ValueError("Conv requires positive strides, dilations and filter extents, and nonnegative padding")
        if self.conv.transposed:
            extra = _per_axis(self.conv.output_padding, self.rank, 0)
            if any(e < 0 or e >= max(s, d) for e, s, d in zip(extra, self.stride, self.dilation, strict=True)):
                raise ValueError(
                    "Conv output padding on each axis must be nonnegative and less than stride or dilation"
                )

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
    def dense(self) -> bool:
        """Whether both operands can be flattened in their logical row-major order for a tiled or library product."""
        return all(layout.contiguous and layout.row_major for layout in (layout_of(self.x), layout_of(self.w)))

    @cached_property
    def product(self) -> bool:
        """Whether the call is one matrix product an image: a float32 1 x 1 convolution of one group, of stride 1 and
        no padding, not transposed. The image as (channels, positions) is then the right operand as it lies."""
        plain = self.conv.groups == 1 and not self.conv.transposed and self.x.dtype == T.f32
        return plain and self.taps == self.stride == (1, 1, 1) and self.padding == (0, 0, 0) and self.dense

    @cached_property
    def problem(self) -> Problem:
        """The call as a vendor library reads it, a 1-D convolution as a 2-D one of height 1; it also names the call
        among the measured bodies."""
        kept = max(self.rank, 2)
        lead = (1,) * (kept - self.rank)
        return Problem(
            dtype=self.x.dtype,
            values=self.x.dtype,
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
        depth, height, width = self.sizes
        count = images * channels * depth * ceildiv(height, ROWS) * ceildiv(width, TILE)
        x = self.x.reshape(images, channels, *self.spatial)
        w = self.w.reshape(channels, *self.taps)
        result = out.reshape(images, channels, *self.sizes)
        window = self._window(tuple(-p for p in self.padding), flip=False)
        for first, grid in launches(count, self.x.device.adapter.limits.max_grid):
            depthwise(x, w, result, window, first, launch=grid)

    def _launch_pointwise(self, out: Tensor[E]) -> None:
        images, channels = self.x.shape[:2]
        groups, pixels = self.conv.groups, self.spatial[0] * self.spatial[1] * self.spatial[2]
        inner, outer = channels // groups, self.filters // groups
        if self.conv.transposed:
            weights = self.w.reshape(groups, inner, outer).transpose(0, 2, 1)
        else:
            weights = self.w.reshape(groups, outer, inner)
        count = images * groups * ceildiv(outer, TILE) * ceildiv(pixels, TILE)
        x = self.x.reshape(images, groups, inner, pixels)
        result = out.reshape(images, groups, outer, pixels)
        for first, grid in launches(count, self.x.device.adapter.limits.max_grid):
            pointwise(x, weights, result, first, launch=grid)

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
        target = self.x.device.target
        element = Dtype(T.name_of(self.x.dtype))
        registers = isinstance(target, NV) and self.x.dtype == T.f32
        (high, wide, step), threads = REGISTERS if registers else UNIT
        depth, height, width = self.sizes
        if registers:
            step = min(step, inner)
        elif target.matrix_depth(element, element) is None:
            high, wide, step = min(high, outer), min(wide, width), min(step, inner)
        count = images * depth * height * groups * ceildiv(outer, high) * ceildiv(width, wide)
        x = self.x.reshape(images, groups, inner, *self.spatial)
        result = out.reshape(images, groups, outer, *self.sizes)
        window = self._window(offsets, flip=self.conv.transposed)
        for first, grid in launches(count, self.x.device.adapter.limits.max_grid, threads):
            products(x, weights, result, window, high, wide, step, first, launch=grid)

    def _launch_strided(self, out: Tensor[E]) -> None:
        images, channels = self.x.shape[:2]
        groups = self.conv.groups
        inner, outer = channels // groups, self.filters // groups
        if self.conv.transposed:
            weights = self.w.reshape(groups, inner, outer, *self.taps).transpose(0, 2, 1, 3, 4, 5)
        else:
            weights = self.w.reshape(groups, outer, inner, *self.taps)
        strided(
            self.x.reshape(images, groups, inner, *self.spatial),
            weights,
            out.reshape(images, groups, outer, *self.sizes),
            self._window(self.padding, flip=False),
            transposed_index if self.conv.transposed else forward_index,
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
        with self.x.device:
            if self.stride[2] != 1 or (self.conv.transposed and self.stride != (1, 1, 1)) or not self.dense:
                self._launch_strided(out)
            elif self.conv.groups == channels == self.filters and not self.conv.transposed and self.stride[1] == 1:
                self._launch_depthwise(out)
            elif self.taps == self.stride == (1, 1, 1) and self.padding == (0, 0, 0):
                self._launch_pointwise(out)
            else:
                self._launch_products(out)

    def run(self) -> Tensor[E]:
        """The output, from the fastest body of `convolved` on the device."""
        shape = (self.x.shape[0], self.filters, *self.sizes[3 - self.rank :])
        if 0 in shape or 0 in self.spatial:
            device = place((self.x, self.w))
            if 0 in shape:
                return empty(shape, dtype=self.x.dtype, device=device)
            return zeros(shape, dtype=self.x.dtype, device=device)
        out = empty(shape, dtype=self.x.dtype, device=self.x.device)
        convolved(self.x, self.w, out, self)
        return out


def _problem[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> Problem:
    return call.problem


@partial(General, key=_problem, pin=mode_pin)
def convolved[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> None:
    """A convolution of `x` by `w` into `out` as `call` sets it: krn's own kernel, and on a device with a vendor library
    its plan where it is faster, or always where `lib.mode` pins the vendor's.

    The tensors come apart from `call`, which holds them, so that a held call's contest places the views a body takes of
    them and times krn's own body replayed, as later calls run it (`General._contest`). Views of the tensors of a value
    that is not a tensor are new objects at each call, so each recording differed from the one before, and krn's own
    body, timed recorded at every run, lost the contest to MPSGraph's on the M4 Pro."""
    call.own(out)


@convolved.on(NV)
def cudnn_plan[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> None:
    """cuDNN's convolution, forward or as its backward data pass."""
    _decline_unless_cudnn_reads(call)
    cudnn.convolve(x, w, out, call.problem, x.device.launch_stream())


@convolved.on(NV, label="widened")
def widened_plan[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> None:
    """cuDNN's float32 convolution of a half type's operands, each widened once and the result rounded once, with FMA
    math: every product and partial sum is float32, where TF32's matrix units summed below it (2.8e-4 against 8.9e-6 on
    gold, L1_058), so a shape whose half-type algorithms are slow, or round their partial sums, runs at float32's speed.
    It declines when the copies would hold more than an eighth of the device's memory."""
    if x.dtype not in (T.f16, T.bf16):
        raise Declined("only a half type widens to float32")
    _decline_unless_cudnn_reads(call)
    device = x.device
    if 4 * sum(prod(tensor.shape) for tensor in (x, w, out)) > (device.adapter.memory.total or 0) // 8:
        raise Declined("the float32 copies would hold more than an eighth of the device's memory")
    wide_x, wide_w, wide = (device._empty(T.f32, *tensor.shape) for tensor in (x, w, out))
    with device:
        for source, target in ((x, wide_x), (w, wide_w)):
            converted(source.reshape(-1), target.reshape(-1))
        cudnn.convolve(wide_x, wide_w, wide, replace(call.problem, dtype=T.f32, values=T.f32), device.launch_stream())
        converted(wide.reshape(-1), out.reshape(-1))


def _decline_unless_cudnn_reads[E: T.fp](call: Call[E]) -> None:
    if not cudnn.takes(call.x):
        raise Declined(f"cuDNN has no convolution of {call.x.dtype.__name__} in this environment")
    if not call.dense:
        raise Declined("the cuDNN convolution descriptors require dense row-major inputs and filters")
    if not cudnn.images_a_run(call.problem):
        raise Declined("cuDNN convolution descriptors require fewer than 2**31 elements per image and per filter")


@convolved.on(NV)
def library_product[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> None:
    """A 1 x 1 convolution as the library product of the weights and each image."""
    if not (call.product and cudnn.takes(x)):
        raise Declined("only a float32 1 x 1 convolution of one group, stride 1 and no padding is one product an image")
    images, channels = x.shape[:2]
    positions = prod(call.sizes)
    weights = w.reshape(call.filters, channels)
    lines, held = x.reshape(images, channels, positions), out.reshape(images, call.filters, positions)
    for image in range(images):
        matmul(weights, libraries.slab(lines, image), out=libraries.slab(held, image))


@convolved.on(Apple)
def mpsgraph_plan[E: T.fp](x: Tensor[E], w: Tensor[E], out: Tensor[E], call: Call[E]) -> None:
    """MPSGraph's convolution over the buffers of the tensors."""
    if not mpsgraph.takes(x, w):
        raise Declined("MPSGraph reads dense float32 or float16 tensors at the start of their buffers")
    mpsgraph.convolve(x, w, out, call.problem, x.device.launch_stream())


def _per_axis(value: Axes, rank: int, fill: int) -> tuple[int, ...]:
    """An int, or one int per spatial axis, as three: the missing leading axes take `fill`."""
    values = (value,) * rank if isinstance(value, int) else tuple(value)
    if len(values) != rank:
        raise ValueError(f"Conv expected {rank} spatial values, got {values}")
    return (*(fill,) * (3 - rank), *values)
