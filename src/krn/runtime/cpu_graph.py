import ctypes
from collections.abc import Callable, Collection, Sequence
from contextvars import ContextVar
from dataclasses import replace
from threading import Lock
from typing import TYPE_CHECKING

from .._internals import jit
from ..errors import TargetError
from ..exceptions.records import ErrorBuffer
from .recorded_graph import RecordedGraph

if TYPE_CHECKING:
    from llvmlite import ir

    from ..backends._cpu import CType, Program
    from ..exceptions.program import PendingLaunch
    from .api import Device, Graph, HostArgument, Stream


class Recording:
    """Bind each compiled grid entry and its fixed ABI arguments into one native function in launch order."""

    def __init__(self, stream: Stream) -> None:
        from llvmlite import ir

        self.stream = stream
        self.failures = ir.Constant(ir.IntType(64), 0)
        self.builder = self._entry(self.failures.type)
        self.owners: list[Program | HostArgument] = []
        self.written: dict[int, HostArgument] = {}
        self.pending: list[PendingLaunch] = []

    @staticmethod
    def _entry(result: ir.Type) -> ir.IRBuilder:
        from llvmlite import ir

        layout = jit.host()
        module = ir.Module(name="krn.cpu.graph")
        module.triple = layout.triple
        module.data_layout = layout.datalayout
        function = ir.Function(module, ir.FunctionType(result, ()), name="replay")
        return ir.IRBuilder(function.append_basic_block("entry"))

    @staticmethod
    def _constant(kind: CType, value: int | float) -> ir.Constant:
        from llvmlite import ir

        if kind is ctypes.c_void_p:
            pointer = ir.Constant(ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8), int(value))
            return pointer.inttoptr(ir.IntType(8).as_pointer())
        if kind in (ctypes.c_float, ctypes.c_double):
            floating = ir.FloatType() if kind is ctypes.c_float else ir.DoubleType()
            return ir.Constant(floating, kind(value).value)
        bits = 1 if kind is ctypes.c_bool else ctypes.sizeof(kind) * 8
        return ir.Constant(ir.IntType(bits), int(value))

    def append(
        self,
        program: Program,
        values: Sequence[int | float],
        arguments: Sequence[HostArgument],
        written: Collection[str],
        pending: PendingLaunch | None,
    ) -> None:
        from llvmlite import ir

        operands = [self._constant(kind, number) for kind, number in zip(program.argtypes, values, strict=True)]
        signature = ir.FunctionType(ir.VoidType(), [operand.type for operand in operands])
        word = ir.IntType(ctypes.sizeof(ctypes.c_void_p) * 8)
        target = self.builder.inttoptr(ir.Constant(word, program.address), signature.as_pointer())
        self.builder.call(target, operands)
        if pending is not None:
            self.pending.append(pending)
            header = ir.Constant(word, pending.memory.ctypes.data)
            flags = self.builder.load(header.inttoptr(ir.IntType(64).as_pointer()))
            self.failures = self.builder.or_(self.failures, flags)
        self.owners.extend((program, *arguments))
        for (name, _), argument in zip(program.kernel.abi, arguments, strict=True):
            if name in written:
                self.written[id(argument)] = argument


active: ContextVar[Recording | None] = ContextVar("cpu_graph_capture", default=None)


def refuse_capture(device: Device, operation: str) -> None:
    if (recording := active.get()) is not None and recording.stream.device is device:
        raise TargetError(
            f"{operation} in a graph capture",
            device.target.arch,
            "a CPU graph records compiled kernel launches",
            "perform this operation outside the capture",
        )


def capture[**P](device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
    refuse_capture(device, "a nested graph")
    stream = device.stream()
    recording = Recording(stream)
    with device, stream, active.set(recording):
        fn(*args, **kwargs)
    recording.builder.ret(recording.failures)
    return CPUReplay(device, recording, *args, **kwargs)


class CPUReplay[**P](RecordedGraph[P]):
    """One native call executes complete grids in sequence. Captured tensors and JIT code stay alive together."""

    kind = "CPU"

    def __init__(self, device: Device, recording: Recording, *args: P.args, **kwargs: P.kwargs) -> None:
        super().__init__(device.target.arch, *args, **kwargs)
        self.device = device
        self.owners = recording.owners
        self.written = tuple(recording.written.values())
        self.pending = tuple(recording.pending)
        self.engine = jit.compile(str(recording.builder.module), "replay", 0)
        self.entry = ctypes.CFUNCTYPE(ctypes.c_uint64)(self.engine.get_function_address("replay"))
        self.lock = Lock()

    def _queue(self, *args: P.args, **kwargs: P.kwargs) -> Stream:
        refuse_capture(self.device, "replaying another graph")
        self.device.require_current()
        stream = self.device.launch_stream()
        with self.lock:
            if self.entry():
                self._publish_failures(stream)
            stream.produced(self.written)
        return stream

    def _publish_failures(self, stream: Stream) -> None:
        """Each marker observes its own copy, even if another replay precedes its wait."""
        for pending in self.pending:
            if pending.memory[:8].any():
                stream.expect(replace(pending, memory=pending.memory.copy()))
                ErrorBuffer.of(pending.memory, pending.errors.slots).reset(pending.memory)
