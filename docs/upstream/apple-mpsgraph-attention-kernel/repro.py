"""MPSGraph's scaled dot-product attention against float64 NumPy on the default Metal device, with PyObjC and no krn.

The graph is Q scaled, times K transposed, a softmax over the keys, times V, over (1, stack, row, width) float32
tensors in shared buffers. `python repro.py` prints, for each key count from 90 to 120, the largest absolute error of
that graph as written and of the same graph with an identity between the softmax and V. `python repro.py widths`
prints the same for 124 to 140 values a key. `python repro.py abort` runs the graph as written on one key of 4,096
values, which ends the process on an assertion of `MPSNDArrayScaledDotProductAttention.mm`."""

import sys

import Metal
import MetalPerformanceShaders as mps
import MetalPerformanceShadersGraph as mpsg
import numpy as np

F32 = mps.MPSDataTypeFloat32
SHARED = Metal.MTLResourceStorageModeShared
device = Metal.MTLCreateSystemDefaultDevice()
queue = device.newCommandQueue()
rng = np.random.default_rng(0)


def error(rows: int, keys: int, width: int, *, identity: bool, stacks: int = 2) -> float:
    """The largest absolute error of the attention graph on random operands of these sizes."""
    shapes = ((1, stacks, rows, width), (1, stacks, keys, width), (1, stacks, keys, width))
    q, k, v = (rng.standard_normal(shape).astype(np.float32) for shape in shapes)
    scores = (q.astype(np.float64) @ np.swapaxes(k.astype(np.float64), -1, -2)) * width**-0.5
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    want = (weights / weights.sum(axis=-1, keepdims=True)) @ v.astype(np.float64)

    graph = mpsg.MPSGraph.new()
    held = [graph.placeholderWithShape_dataType_name_(list(shape), F32, None) for shape in shapes]
    scaled = graph.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        held[0], graph.constantWithScalar_dataType_(width**-0.5, F32), None
    )
    turned = graph.transposeTensor_permutation_name_(held[1], [0, 1, 3, 2], None)
    found = graph.softMaxWithTensor_axis_name_(
        graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(scaled, turned, None), 3, None
    )
    if identity:
        found = graph.identityWithTensor_name_(found, None)
    target = graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(found, held[2], None)
    shaped = {
        each: mpsg.MPSGraphShapedType.alloc().initWithShape_dataType_(list(shape), F32)
        for each, shape in zip(held, shapes, strict=True)
    }
    executable = graph.compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor_(
        mpsg.MPSGraphDevice.deviceWithMTLDevice_(device), shaped, [target], None, None
    )
    order = [held.index(each) for each in executable.feedTensors()]
    buffers = [device.newBufferWithBytes_length_options_(x.tobytes(), x.nbytes, SHARED) for x in (q, k, v)]
    out = device.newBufferWithLength_options_(want.size * 4, SHARED)
    data = [
        mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(buffer, list(shape), F32)
        for buffer, shape in zip(buffers, shapes, strict=True)
    ]
    result = mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(out, list(shapes[0]), F32)
    command = mps.MPSCommandBuffer.commandBufferFromCommandQueue_(queue)
    executable.encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor_(
        command, [data[at] for at in order], [result], None
    )
    command.commit()
    command.waitUntilCompleted()
    got = np.frombuffer(out.contents().as_buffer(want.size * 4), dtype=np.float32).reshape(want.shape)
    return float(np.abs(got.astype(np.float64) - want).max())


if sys.argv[1:] == ["abort"]:
    print("one key of 4,096 values, 64 query rows, as written:", flush=True)
    print(error(64, 1, 4096, identity=False))
elif sys.argv[1:] == ["widths"]:
    print(f"{device.name()}: 4 query rows, 16 keys, 2 stacks: largest absolute error")
    print("values a key  as written  with an identity")
    for width in range(124, 141):
        print(f"{width:12d}  {error(4, 16, width, identity=False):10.2g}  {error(4, 16, width, identity=True):10.2g}")
else:
    print("64 query rows, 1,024 values a key, 2 stacks: largest absolute error")
    print("keys  as written  with an identity")
    for keys in range(90, 121):
        print(f"{keys:4d}  {error(64, keys, 1024, identity=False):10.2g}  {error(64, keys, 1024, identity=True):10.2g}")
