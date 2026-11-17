"""The graph of an Apple GPU: the dispatches a function queues, built once into an indirect command buffer and replayed
with one call.

An indirect command has no setBytes, so the argument block of every dispatch is copied into one shared constant buffer
that the commands bind by offset, and the scalars of a graph are fixed at record time like its geometry. The descriptor
inherits neither buffers nor pipeline state, so each command sets its own pipeline and buffers. The commands are
concurrent, so each command after the first waits on a barrier, which keeps the order the function queued them in. The
graph holds every buffer, every pipeline and the command buffer itself, and each replay makes every buffer resident
before it executes.
"""

import operator
from collections.abc import Sequence
from typing import TYPE_CHECKING

import Foundation
import Metal
import numpy as np

from krn.backends._metal import Dispatch, contents
from krn.errors import TargetError

from .api import Event, Graph
from .retained import Retained

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLCommandQueue, MTLIndirectCommandBuffer, MTLIndirectComputeCommand

    from .metal_backend import AppleGPUDevice

ALIGN = 16  # the offset of each packed scalar in the constant buffer, aligned for every element type
USAGE = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite  # each replay makes every buffer resident for both


class _Constants:
    """The packed scalars of one graph, copied into a shared buffer sized for all of them, so that a command binds
    each by its offset."""

    def __init__(self, device: AppleGPUDevice, nbytes: int) -> None:
        self.buffer: MTLBuffer = device.buffer(max(nbytes, 1))
        self._memory = contents(self.buffer, max(nbytes, 1))
        self._used = 0

    def place(self, scalar: bytes) -> int:
        """Copy `scalar` at the next aligned offset and return that offset."""
        offset = -(-self._used // ALIGN) * ALIGN
        self._memory[offset : offset + len(scalar)] = np.frombuffer(scalar, dtype=np.uint8)
        self._used = offset + len(scalar)
        return offset


class MetalGraph(Retained):
    """An indirect command buffer of one concurrent dispatch per recorded launch, with the buffers and pipelines it
    reads."""

    def __init__(self, device: AppleGPUDevice, dispatches: Sequence[Dispatch]) -> None:
        if not dispatches:
            raise TargetError(
                "a graph that records no launch",
                device.target.arch,
                "a Metal graph replays the launches it records, and this function launched none",
                "record a function that launches at least one kernel",
            )
        constants = _Constants(device, sum(len(dispatch.block) + ALIGN for dispatch in dispatches))
        descriptor = Metal.MTLIndirectCommandBufferDescriptor.new()
        descriptor.setCommandTypes_(Metal.MTLIndirectCommandTypeConcurrentDispatch)
        descriptor.setInheritBuffers_(False)
        descriptor.setInheritPipelineState_(False)
        descriptor.setMaxKernelBufferBindCount_(max(len(dispatch.buffers) + 1 for dispatch in dispatches))
        icb = device.mtl.newIndirectCommandBufferWithDescriptor_maxCommandCount_options_(descriptor, len(dispatches), 0)
        if icb is None:
            raise MemoryError(
                f"Metal refused an indirect command buffer of {len(dispatches)} commands on {device.name}"
            )
        self.icb: MTLIndirectCommandBuffer = icb
        self.count = len(dispatches)
        for index, dispatch in enumerate(dispatches):
            _encode(self.icb.indirectComputeCommandAtIndex_(index), index, dispatch, constants)
        self.pipelines = [dispatch.pipeline for dispatch in dispatches]
        touched = (buffer for dispatch in dispatches for buffer in (*dispatch.buffers, *dispatch.reached))
        self.buffers: list[MTLBuffer] = list(dict.fromkeys([constants.buffer, *touched]))

    def launch(self, queue: MTLCommandQueue) -> None:
        """Queue one replay on `queue` without waiting for it: every buffer becomes resident, then the commands run."""
        command = queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.useResources_count_usage_(self.buffers, len(self.buffers), USAGE)
        encoder.executeCommandsInBuffer_withRange_(self.icb, Foundation.NSMakeRange(0, self.count))
        encoder.endEncoding()
        command.commit()


def _encode(command: MTLIndirectComputeCommand, index: int, dispatch: Dispatch, constants: _Constants) -> None:
    """Set the pipeline and every binding of one command, then its grid, and a barrier unless it is the first."""
    command.setComputePipelineState_(dispatch.pipeline)
    for bind, buffer in enumerate(dispatch.buffers):
        command.setKernelBuffer_offset_atIndex_(buffer, 0, bind)
    if dispatch.block:
        command.setKernelBuffer_offset_atIndex_(
            constants.buffer, constants.place(dispatch.block), len(dispatch.buffers)
        )
    x, y, z = dispatch.grid
    command.concurrentDispatchThreadgroups_threadsPerThreadgroup_(
        Metal.MTLSizeMake(x, y, z), Metal.MTLSizeMake(dispatch.threads, 1, 1)
    )
    if index:
        command.setBarrier()


class MetalReplay[**P](Graph[P]):
    """A captured Metal graph with the arguments it was recorded with. A replay queues the graph on the launch stream
    of its device and holds it there until the device passes the replay, so the graph lives as long as the work."""

    def __init__(self, device: AppleGPUDevice, graph: MetalGraph, *args: P.args, **kwargs: P.kwargs) -> None:
        self.device, self.graph = device, graph
        self._recorded = (args, kwargs)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> None:
        self.submit(*args, **kwargs)

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Event:
        recorded_args, recorded_kwargs = self._recorded
        if (
            len(args) != len(recorded_args)
            or any(map(operator.is_not, args, recorded_args, strict=True))
            or kwargs.keys() != recorded_kwargs.keys()
            or any(kwargs[name] is not recorded_kwargs[name] for name in kwargs)
        ):
            raise TargetError(
                "rebinding the arguments of a Metal graph",
                self.device.target.arch,
                "a Metal graph replays the arguments it was recorded with",
                "record a new graph for the new arguments with device.graph(fn, *args)",
            )
        stream = self.device.launch_stream()
        self.graph.launch(self.device.queue)
        stream.keep_launch("graph", (self.graph,))
        stream.produced((*args, *kwargs.values()))
        return stream.record()
