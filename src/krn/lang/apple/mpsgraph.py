"""Apple's MPSGraph over krn's Metal tensors: a graph of one operation, built once for a problem, reads the buffers of
its operands and writes the buffer of its result, with no copy."""

import threading
from collections.abc import Callable, Hashable, Sequence
from functools import partial
from importlib.util import find_spec
from math import prod
from typing import TYPE_CHECKING

from ..._internals.budget import BoundedMap
from ..._internals.dataclass import value
from ..._internals.metal_guards import metal_stream, metal_tensor, product_stream
from ...facts.targets import Apple
from ...frontend.tensor import Tensor
from ...layout import layout_of
from ...lib.candidates import Declined
from ...runtime.api import Stream, current_stream
from ...types.numbers.floating import FloatingPoint, bf16, f16, f32
from ...types.numbers.scalar import Scalar

if TYPE_CHECKING:
    import Metal
    import MetalPerformanceShadersGraph as mpsg

    from ...lib.convolution.problem import Problem
    from ...lib.graph_ir import Net

TYPES: tuple[type[FloatingPoint], ...] = (f32, f16)
PRODUCT_TYPES: tuple[type[FloatingPoint], ...] = (*TYPES, bf16)
GRADIENT_TERMS = 1024


def takes(*tensors: Tensor, types: tuple[type[FloatingPoint], ...] = TYPES) -> bool:
    """Whether MPSGraph reads and writes these tensors: an Apple GPU, the binding in the environment, and each tensor
    of one of `types`, dense, and at the start of its buffer, since a graph's data names a buffer and no offset."""
    return find_spec("MetalPerformanceShadersGraph") is not None and all(
        metal_tensor(tensor) is not None
        and tensor.dtype in types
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

    codes: dict[type[Scalar], int] = {
        f32: mps.MPSDataTypeFloat32,
        f16: mps.MPSDataTypeFloat16,
        bf16: mps.MPSDataTypeBFloat16,
    }
    return codes[dtype]


_products: BoundedMap[Hashable, mpsg.MPSGraphExecutable] = BoundedMap()


def _flipped(matrix: Tensor) -> bool:
    """Whether a product operand is the transposed view of a row-major matrix, which the graph reads stored and then
    transposes, as MPS reads it by a flag: a one-token product's `classifier.T` took krn's own body at 3.96 ms on the
    M4 Pro where MPSGraph's took 2.25 (December 7)."""
    return not layout_of(matrix).row_major


def refusal(a: Tensor, b: Tensor, out: Tensor) -> str | None:
    """Why MPSGraph cannot multiply `a` by `b` into `out`, or None where it can."""
    if not isinstance(a.device.target, Apple):
        return f"MPSGraph multiplies Metal buffers, and {a.device.target.arch} tensors are not"
    if len({a.dtype, b.dtype, out.dtype}) != 1 or a.dtype not in PRODUCT_TYPES:
        names = ", ".join(each.dtype.__name__ for each in (a, b, out))
        return f"MPSGraph takes the product of matrices of one type, float32, float16 or bfloat16, not {names}"
    if not takes(*(m.T if _flipped(m) else m for m in (a, b)), out, types=PRODUCT_TYPES):
        return "MPSGraph reads dense matrices, or their transposed views, from the start of their buffers"
    return None


def matmul(a: Tensor, b: Tensor, out: Tensor | None = None, *, stream: Stream | None = None) -> Tensor:
    """`out = a @ b` as one compiled graph, made once for the type and the shapes and queued on `stream` (the current
    one) without a wait, and `out`, made in the type of `a` when none is given. The matrices share one type, float32,
    float16 or bfloat16, which MPSGraph accumulates as the device does for it; it is the route of bfloat16, which
    `krn.lang.apple.mps` has no type for. It raises `Declined` for anything else, naming the reason."""
    return prepare(a, b, out, stream=stream)()


def prepare(a: Tensor, b: Tensor, out: Tensor | None = None, *, stream: Stream | None = None) -> Callable[[], Tensor]:
    """What `matmul` does for these matrices with the graph compiled and the buffers' tensor data made once: the call it
    returns takes no argument, queues the product and returns `out`."""
    import MetalPerformanceShaders as mps
    import MetalPerformanceShadersGraph as mpsg

    stream = product_stream(a, b, out, stream)
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"MPSGraph encodes on a Metal command queue, and a {type(stream).__name__} has none")
    if out is None:
        out = a.device._empty(a.dtype, a.shape[0], b.shape[1])
    if reason := refusal(a, b, out):
        raise Declined(reason)
    left_held, right_held, out_held = (metal_tensor(matrix) for matrix in (a, b, out))
    assert left_held and right_held and out_held, "a product reads and writes Metal tensors"
    (m, k), n, code = a.shape, b.shape[1], _code(a.dtype)
    flips = (_flipped(a), _flipped(b))
    stored = [
        tuple(reversed(x.shape)) if flip else x.shape for x, flip in zip((a, b, out), (*flips, False), strict=True)
    ]
    key = (a.dtype, m, k, n, flips)
    with _lock:
        if key not in _products:
            graph = mpsg.MPSGraph.new()
            held = [graph.placeholderWithShape_dataType_name_(list(shape), code, None) for shape in stored[:2]]
            left, right = (
                graph.transposeTensor_permutation_name_(each, [1, 0], None) if flip else each
                for each, flip in zip(held, flips, strict=True)
            )
            result = graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(left, right, None)
            shaped = {
                each: mpsg.MPSGraphShapedType.alloc().initWithShape_dataType_(list(shape), code)
                for each, shape in zip(held, stored[:2], strict=True)
            }
            device = mpsg.MPSGraphDevice.deviceWithMTLDevice_(left_held.buffer.device())
            _products[key] = graph.compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor_(
                device, shaped, [result], None, None
            )
        executable = _products[key]
    data = [
        mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(each.buffer, list(shape), code)
        for each, shape in zip((left_held, right_held, out_held), stored, strict=True)
    ]
    result_tensor = out

    def encode(command: Metal.MTLCommandBuffer) -> Metal.MTLCommandBuffer:
        wrapped = mps.MPSCommandBuffer.commandBufferWithCommandBuffer_(command)
        executable.encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor_(
            wrapped, data[:2], data[2:], None
        )
        return wrapped.commandBuffer()

    def run() -> Tensor:
        queue.encode(encode)
        stream.produced((result_tensor,))
        stream.keep(a, b, result_tensor)
        return result_tensor

    return run


def _run(key: Hashable, build: Callable[[], Built], operands: Sequence[Tensor], out: Tensor, stream: Stream) -> None:
    """Queue the graph of `key`, built once, on `stream`: `operands` feed its placeholders and `out` takes its result.
    The tensors are kept until it completes."""
    import MetalPerformanceShaders as mps
    import MetalPerformanceShadersGraph as mpsg

    if (queue := metal_stream(stream)) is None:
        raise TypeError(f"MPSGraph encodes on a Metal command queue, and a {type(stream).__name__} has none")
    with _lock:
        try:
            built = _graphs[key]
        except KeyError:
            built = _graphs[key] = build()

    def data(tensor: Tensor) -> mpsg.MPSGraphTensorData:
        held = metal_tensor(tensor)
        assert held is not None
        return mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(
            held.buffer, list(tensor.shape), _code(tensor.dtype)
        )

    feeds = {placeholder: data(tensor) for placeholder, tensor in zip(built.operands, operands, strict=True)}

    def encode(command: Metal.MTLCommandBuffer) -> Metal.MTLCommandBuffer:
        wrapped = mps.MPSCommandBuffer.commandBufferWithCommandBuffer_(command)
        built.graph.encodeToCommandBuffer_feeds_targetOperations_resultsDictionary_executionDescriptor_(
            wrapped, feeds, None, {built.result: data(out)}, None
        )
        return wrapped.commandBuffer()

    queue.encode(encode)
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
        result = _gradient3d(graph, problem, source, weights, deep)
    else:
        result = graph.convolution3DWithSourceTensor_weightsTensor_descriptor_name_(source, weights, deep, None)
    return Built(graph=graph, operands=(source, weights), result=result)


def _gradient3d(
    graph: mpsg.MPSGraph,
    problem: Problem,
    source: mpsg.MPSGraphTensor,
    weights: mpsg.MPSGraphTensor,
    descriptor: mpsg.MPSGraphConvolution3DOpDescriptor,
) -> mpsg.MPSGraphTensor:
    """Sum long channel reductions in FP32 pairs before the output rounds. Each group keeps its own channels."""
    gradient = graph.convolution3DDataGradientWithIncomingGradientTensor_weightsTensor_outputShape_forwardConvolutionDescriptor_name_
    channels, taps = problem.x[1] // problem.groups, prod(problem.w[2:])
    if channels == 1 or channels * taps <= GRADIENT_TERMS:
        return gradient(source, weights, list(problem.out), descriptor, None)

    reshape = graph.reshapeTensor_withShape_name_
    cut = graph.sliceTensor_dimension_start_length_name_
    groups = problem.groups
    images = reshape(source, [problem.x[0], groups, channels, *problem.x[2:]], None)
    filters = reshape(weights, [groups, channels, *problem.w[1:]], None)
    wide = _code(f32)

    def partial_sum(first: int, count: int) -> mpsg.MPSGraphTensor:
        if count > 1 and count * taps > GRADIENT_TERMS:
            half = count // 2
            return graph.additionWithPrimaryTensor_secondaryTensor_name_(
                partial_sum(first, half), partial_sum(first + half, count - half), None
            )
        x = reshape(cut(images, 2, first, count, None), [problem.x[0], groups * count, *problem.x[2:]], None)
        w = reshape(cut(filters, 1, first, count, None), [groups * count, *problem.w[1:]], None)
        return gradient(
            graph.castTensor_toType_name_(x, wide, None),
            graph.castTensor_toType_name_(w, wide, None),
            list(problem.out),
            descriptor,
            None,
        )

    total = partial_sum(0, channels)
    return total if problem.dtype == f32 else graph.castTensor_toType_name_(total, _code(problem.dtype), None)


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


_executables: BoundedMap[Hashable, tuple[mpsg.MPSGraphExecutable, tuple[int, ...], tuple[int, ...]]] = BoundedMap()
_SQRT_HALF = 0.7071067811865476


def _lowered(program: Net, device: Metal.MTLDevice) -> tuple[mpsg.MPSGraphExecutable, tuple[int, ...], tuple[int, ...]]:
    """The whole `program` as one compiled executable for `device`, and, for each input and output of the program, its
    position among the executable's feeds and results, which the executable orders as it likes."""
    import MetalPerformanceShadersGraph as mpsg

    graph = mpsg.MPSGraph.new()
    code = _code(program.ops[program.inputs[0]].dtype)
    values: dict[int, mpsg.MPSGraphTensor] = {}

    def constant(number: float) -> mpsg.MPSGraphTensor:
        return graph.constantWithScalar_dataType_(number, code)

    def sigmoid(x: mpsg.MPSGraphTensor) -> mpsg.MPSGraphTensor:
        return graph.sigmoidWithTensor_name_(x, None)

    for op in program.ops:
        if op.name == "input":
            values[op.id] = graph.placeholderWithShape_dataType_name_(list(op.shape), code, None)
            continue
        x, y = values[op.inputs[0]], values[op.inputs[-1]]
        match op.name:
            case "matmul":
                values[op.id] = graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(x, y, None)
            case "add" | "bias":
                values[op.id] = graph.additionWithPrimaryTensor_secondaryTensor_name_(x, y, None)
            case "sub":
                values[op.id] = graph.subtractionWithPrimaryTensor_secondaryTensor_name_(x, y, None)
            case "mul":
                values[op.id] = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(x, y, None)
            case "relu":
                values[op.id] = graph.reLUWithTensor_name_(x, None)
            case "sigmoid":
                values[op.id] = sigmoid(x)
            case "tanh":
                values[op.id] = graph.tanhWithTensor_name_(x, None)
            case "exp":
                values[op.id] = graph.exponentWithTensor_name_(x, None)
            case "neg":
                values[op.id] = graph.negativeWithTensor_name_(x, None)
            case "silu":
                values[op.id] = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(x, sigmoid(x), None)
            case "gelu":
                scaled = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(x, constant(_SQRT_HALF), None)
                erf = graph.erfWithTensor_name_(scaled, None)
                one_plus = graph.additionWithPrimaryTensor_secondaryTensor_name_(erf, constant(1.0), None)
                half = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(x, constant(0.5), None)
                values[op.id] = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(half, one_plus, None)
            case "softmax":
                values[op.id] = graph.softMaxWithTensor_axis_name_(x, op.axis, None)
            case "sum" | "mean" | "max":
                if op.name == "sum":
                    folded = graph.reductionSumWithTensor_axis_name_(x, op.axis, None)
                elif op.name == "mean":
                    folded = graph.meanOfTensor_axes_name_(x, [op.axis], None)
                else:
                    folded = graph.reductionMaximumPropagateNaNWithTensor_axis_name_(x, op.axis, None)
                values[op.id] = graph.reshapeTensor_withShape_name_(folded, list(op.shape), None)
            case "transpose":
                values[op.id] = graph.transposeTensor_permutation_name_(x, list(op.perm), None)
            case other:
                raise Declined(f"MPSGraph has no lowering for the operation {other}")
    feeds = {
        values[id]: mpsg.MPSGraphShapedType.alloc().initWithShape_dataType_(list(program.ops[id].shape), code)
        for id in program.inputs
    }
    targets = [values[id] for id in program.outputs]
    compiled = graph.compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor_(
        mpsg.MPSGraphDevice.deviceWithMTLDevice_(device), feeds, targets, None, None
    )
    fed, made = list(compiled.feedTensors()), list(compiled.targetTensors())
    return (
        compiled,
        tuple(fed.index(values[id]) for id in program.inputs),
        tuple(made.index(values[id]) for id in program.outputs),
    )


def prepare_graph(program: Net, *tensors: Tensor) -> Callable[[], None]:
    """What running `program` on `tensors` (its inputs, then its outputs) does, with the executable compiled once for the
    graph and the buffers' tensor data made once: the call it returns queues the whole graph as one MPSGraph executable.
    It raises `Declined` for a tensor MPSGraph cannot read, naming it."""
    import MetalPerformanceShaders as mps
    import MetalPerformanceShadersGraph as mpsg

    stream = current_stream.get() or tensors[0].device.default_stream
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"MPSGraph encodes on a Metal command queue, and a {type(stream).__name__} has none")
    if not isinstance(tensors[0].device.target, Apple):
        raise Declined(f"MPSGraph runs on Apple GPUs, and {tensors[0].device.target.arch} is not one")
    if not takes(*tensors, types=PRODUCT_TYPES):
        raise Declined("MPSGraph reads dense float32, float16 or bfloat16 tensors from the start of their buffers")
    held = [metal_tensor(each) for each in tensors]
    assert all(held), "a graph reads and writes Metal tensors"
    device = next(each for each in held if each is not None).buffer.device()
    key = (program.key, device.registryID())
    with _lock:
        if key not in _executables:
            _executables[key] = _lowered(program, device)
        executable, feed_order, result_order = _executables[key]
    count = len(program.inputs)
    data = [
        mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(
            each.buffer, list(tensor.shape), _code(tensor.dtype)
        )
        for each, tensor in zip(held, tensors, strict=True)
        if each is not None
    ]
    inputs = [data[feed_order.index(slot)] for slot in range(count)]
    results = [data[count + result_order.index(slot)] for slot in range(len(program.outputs))]
    outputs = tensors[count:]

    def encode(command: Metal.MTLCommandBuffer) -> Metal.MTLCommandBuffer:
        wrapped = mps.MPSCommandBuffer.commandBufferWithCommandBuffer_(command)
        executable.encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor_(wrapped, inputs, results, None)
        return wrapped.commandBuffer()

    def run() -> None:
        queue.encode(encode)
        stream.produced(outputs)
        stream.keep(*tensors)

    return run
