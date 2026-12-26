from collections.abc import Sequence
from typing import TYPE_CHECKING

import Foundation
import Metal
import numpy as np

from ...errors import TargetError
from ...runtime.recorded_graph import RecordedGraph
from ...runtime.retained import Retained
from .backend import Dispatch, contents

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLCommandBuffer, MTLIndirectCommandBuffer, MTLIndirectComputeCommand

    from ...runtime.completion import Held
    from .runtime import AppleGPUDevice, AppleStream

ALIGN = 16
USAGE = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite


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
    reads. It holds the launches' arguments, so no later tensor takes the memory of a temporary a replay writes."""

    @staticmethod
    def _commands(device: AppleGPUDevice, dispatches: Sequence[Dispatch]) -> MTLIndirectCommandBuffer:
        """An empty indirect command buffer with room for each of `dispatches`."""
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
        return icb

    def __init__(self, device: AppleGPUDevice, dispatches: Sequence[Dispatch], held: tuple[Held, ...]) -> None:
        if not dispatches:
            raise TargetError(
                "a graph that records no launch",
                device.target.arch,
                "a Metal graph replays the launches it records, and this function launched none",
                "record a function that launches at least one kernel",
            )
        constants = _Constants(device, sum(len(dispatch.block) + ALIGN for dispatch in dispatches))
        self.icb, self.count, self.held = self._commands(device, dispatches), len(dispatches), held
        for index, dispatch in enumerate(dispatches):
            _encode(self.icb.indirectComputeCommandAtIndex_(index), index, dispatch, constants)
        self.pipelines = [dispatch.pipeline for dispatch in dispatches]
        touched = (buffer for dispatch in dispatches for buffer in (*dispatch.buffers, *dispatch.reached))
        self.buffers: list[MTLBuffer] = list(dict.fromkeys([constants.buffer, *touched]))

    def encode(self, command: MTLCommandBuffer) -> None:
        """Make the graph buffers resident and encode one replay."""
        encoder = command.computeCommandEncoder()
        encoder.useResources_count_usage_(self.buffers, len(self.buffers), USAGE)
        encoder.executeCommandsInBuffer_withRange_(self.icb, Foundation.NSMakeRange(0, self.count))
        encoder.endEncoding()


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


class MetalReplay[**P](RecordedGraph[P]):
    """A captured Metal graph with the arguments it was recorded with, replayed on its device's launch stream."""

    kind = "Metal"

    def __init__(self, device: AppleGPUDevice, graph: MetalGraph, *args: P.args, **kwargs: P.kwargs) -> None:
        super().__init__(device.target.arch, *args, **kwargs)
        self.device, self.graph = device, graph

    def _queue(self, *args: P.args, **kwargs: P.kwargs) -> AppleStream:
        stream = self.device.launch_stream()
        stream.encode(self.graph.encode)
        stream.keep_launch("graph", (self.graph,))
        stream.produced((*args, *kwargs.values()))
        return stream
