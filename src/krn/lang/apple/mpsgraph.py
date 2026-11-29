"""Apple's MPSGraph over krn's Metal tensors: a graph of one operation, built once for a problem, reads the buffers of
its operands and writes the buffer of its result, with no copy."""

import threading
from collections.abc import Callable, Hashable, Sequence
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING

from ..._internals.budget import BoundedMap
from ..._internals.dataclass import value
from ...backends._metal import MetalStream, MetalTensor
from ...facts.targets import Apple
from ...frontend.tensor import Tensor
from ...layout import layout_of
from ...runtime.api import Stream
from ...types.numbers.floating import FloatingPoint, f16, f32
from ...types.numbers.scalar import Scalar

if TYPE_CHECKING:
    import Metal
    import MetalPerformanceShadersGraph as mpsg

    from ...lib.convolution.problem import Problem

TYPES: tuple[type[FloatingPoint], ...] = (f32, f16)


def takes(*tensors: Tensor) -> bool:
    """Whether MPSGraph reads and writes these tensors: an Apple GPU, the binding in the environment, and each tensor
    float32 or float16, dense, and at the start of its buffer, since a graph's data names a buffer and no offset."""
    return find_spec("MetalPerformanceShadersGraph") is not None and all(
        isinstance(tensor, MetalTensor)
        and isinstance(tensor.device.target, Apple)
        and tensor.dtype in TYPES
        and tensor.view.byte_offset == 0
        and (layout := layout_of(tensor)).contiguous
        and layout.row_major
        for tensor in tensors
    )


@value
class Built:
    """A graph of one operation: its placeholders in operand order and its result."""

    graph: mpsg.MPSGraph
    operands: tuple[mpsg.MPSGraphTensor, ...]
    result: mpsg.MPSGraphTensor


_graphs: BoundedMap[Hashable, Built] = BoundedMap()
_lock = threading.Lock()


def _code(dtype: type[Scalar]) -> int:
    import MetalPerformanceShaders as mps

    codes: dict[type[Scalar], int] = {f32: mps.MPSDataTypeFloat32, f16: mps.MPSDataTypeFloat16}
    return codes[dtype]


def _run(key: Hashable, build: Callable[[], Built], operands: Sequence[Tensor], out: Tensor, stream: Stream) -> None:
    """Queue the graph of `key`, built once, on `stream`: `operands` feed its placeholders and `out` takes its result.
    The tensors are kept until it completes."""
    import MetalPerformanceShaders as mps
    import MetalPerformanceShadersGraph as mpsg

    if not isinstance(stream, MetalStream):
        raise TypeError(f"MPSGraph encodes on a Metal command queue, and a {type(stream).__name__} has none")
    with _lock:
        try:
            built = _graphs[key]
        except KeyError:
            built = _graphs[key] = build()

    def data(tensor: Tensor) -> mpsg.MPSGraphTensorData:
        assert isinstance(tensor, MetalTensor)
        return mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(
            tensor.buffer, list(tensor.shape), _code(tensor.dtype)
        )

    feeds = {placeholder: data(tensor) for placeholder, tensor in zip(built.operands, operands, strict=True)}

    def encode(command: Metal.MTLCommandBuffer) -> Metal.MTLCommandBuffer:
        wrapped = mps.MPSCommandBuffer.commandBufferWithCommandBuffer_(command)
        built.graph.encodeToCommandBuffer_feeds_targetOperations_resultsDictionary_executionDescriptor_(
            wrapped, feeds, None, {built.result: data(out)}, None
        )
        return wrapped.commandBuffer()

    stream.encode(encode)
    stream.produced((out,))
    stream.keep(*operands, out)


def _convolution(problem: Problem) -> Built:
    """The graph of a convolution, or of its transpose, over two or three spatial axes, with torch's weight layout."""
    import MetalPerformanceShadersGraph as mpsg

    graph, code = mpsg.MPSGraph.new(), _code(problem.dtype)
    source = graph.placeholderWithShape_dataType_name_(list(problem.x), code, None)
    weights = graph.placeholderWithShape_dataType_name_(list(problem.w), code, None)
    if len(problem.stride) == 2:
        (sy, sx), (dy, dx), (py, px) = problem.stride, problem.dilation, problem.padding
        flat = mpsg.MPSGraphConvolution2DOpDescriptor.descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingStyle_dataLayout_weightsLayout_(
            sx,
            sy,
            dx,
            dy,
            problem.groups,
            px,
            px,
            py,
            py,
            mpsg.MPSGraphPaddingStyleExplicit,
            mpsg.MPSGraphTensorNamedDataLayoutNCHW,
            mpsg.MPSGraphTensorNamedDataLayoutOIHW,
        )
        if problem.transposed:
            result = graph.convolutionTranspose2DWithSourceTensor_weightsTensor_outputShape_descriptor_name_(
                source, weights, list(problem.out), flat, None
            )
        else:
            result = graph.convolution2DWithSourceTensor_weightsTensor_descriptor_name_(source, weights, flat, None)
        return Built(graph=graph, operands=(source, weights), result=result)
    (sz, sy, sx), (dz, dy, dx), (pz, py, px) = problem.stride, problem.dilation, problem.padding
    deep = mpsg.MPSGraphConvolution3DOpDescriptor.descriptorWithStrideInX_strideInY_strideInZ_dilationRateInX_dilationRateInY_dilationRateInZ_groups_paddingLeft_paddingRight_paddingTop_paddingBottom_paddingFront_paddingBack_paddingStyle_dataLayout_weightsLayout_(
        sx,
        sy,
        sz,
        dx,
        dy,
        dz,
        problem.groups,
        px,
        px,
        py,
        py,
        pz,
        pz,
        mpsg.MPSGraphPaddingStyleExplicit,
        mpsg.MPSGraphTensorNamedDataLayoutNCDHW,
        mpsg.MPSGraphTensorNamedDataLayoutOIDHW,
    )
    if problem.transposed:  # a transpose over three axes is spelled as the data gradient of the forward convolution
        gradient = graph.convolution3DDataGradientWithIncomingGradientTensor_weightsTensor_outputShape_forwardConvolutionDescriptor_name_
        result = gradient(source, weights, list(problem.out), deep, None)
    else:
        result = graph.convolution3DWithSourceTensor_weightsTensor_descriptor_name_(source, weights, deep, None)
    return Built(graph=graph, operands=(source, weights), result=result)


def convolve(x: Tensor, w: Tensor, out: Tensor, problem: Problem, stream: Stream) -> None:
    """Queue the convolution `problem` of `x` by `w` into `out` on `stream`, the tensors in the problem's shapes."""
    shaped = x.reshape(*problem.x), w.reshape(*problem.w)
    _run(("convolution", problem), partial(_convolution, problem), shaped, out.reshape(*problem.out), stream)


def _folded(source: Tensor, op: str, axis: int) -> Built:
    """The graph of one reduction of values over `axis`, which stays at extent 1. A value folds in float32 and is cast
    to the operand's type; a maximum and a minimum keep a NaN. A position is not here: MPSGraph's argmax breaks a
    tie otherwise than NumPy's first position."""
    import MetalPerformanceShadersGraph as mpsg

    graph = mpsg.MPSGraph.new()
    x = graph.placeholderWithShape_dataType_name_(list(source.shape), _code(source.dtype), None)
    wide = x if source.dtype == f32 else graph.castTensor_toType_name_(x, _code(f32), None)
    match op:
        case "sum":
            folded = graph.reductionSumWithTensor_axis_name_(wide, axis, None)
        case "mean":
            folded = graph.meanOfTensor_axes_name_(wide, [axis], None)
        case "max":
            folded = graph.reductionMaximumPropagateNaNWithTensor_axis_name_(wide, axis, None)
        case "min":
            folded = graph.reductionMinimumPropagateNaNWithTensor_axis_name_(wide, axis, None)
        case _:
            raise ValueError(f"MPSGraph has no reduction named {op}")
    result = folded if source.dtype == f32 else graph.castTensor_toType_name_(folded, _code(source.dtype), None)
    return Built(graph=graph, operands=(x,), result=result)


def reduce(source: Tensor, out: Tensor, op: str, axis: int, stream: Stream) -> None:
    """Queue the reduction `op` of `source` over `axis` into `out`, which has extent 1 on that axis."""
    key = ("reduce", op, source.dtype, tuple(source.shape), axis)
    _run(key, partial(_folded, source, op, axis), (source,), out, stream)


def _scanned(source: Tensor, axis: int, *, product: bool, exclusive: bool, reverse: bool) -> Built:
    """The graph of a running sum or product along `axis`, folded in float32 and cast to the operand's type."""
    import MetalPerformanceShadersGraph as mpsg

    graph = mpsg.MPSGraph.new()
    x = graph.placeholderWithShape_dataType_name_(list(source.shape), _code(source.dtype), None)
    wide = x if source.dtype == f32 else graph.castTensor_toType_name_(x, _code(f32), None)
    if product:
        ran = graph.cumulativeProductWithTensor_axis_exclusive_reverse_name_(wide, axis, exclusive, reverse, None)
    else:
        ran = graph.cumulativeSumWithTensor_axis_exclusive_reverse_name_(wide, axis, exclusive, reverse, None)
    result = ran if source.dtype == f32 else graph.castTensor_toType_name_(ran, _code(source.dtype), None)
    return Built(graph=graph, operands=(x,), result=result)


def scan(
    source: Tensor, out: Tensor, axis: int, stream: Stream, *, product: bool, exclusive: bool, reverse: bool
) -> None:
    """Queue the running sum, or product, of `source` along `axis` into `out`: the values before each one when
    `exclusive`, from the far end when `reverse`."""
    key = ("scan", source.dtype, tuple(source.shape), axis, product, exclusive, reverse)
    build = partial(_scanned, source, axis, product=product, exclusive=exclusive, reverse=reverse)
    _run(key, build, (source,), out, stream)
