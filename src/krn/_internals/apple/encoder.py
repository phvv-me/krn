"""How a command buffer's dispatches are encoded: one compiled loop that sends Metal every message of all of them.

A message through PyObjC costs 0.2 to 0.7 us, where Metal takes 0.05 to 0.1 for a whole dispatch, so a launch of three
tensors spent 2.5 of its 4.2 us on an M4 Pro in its own messages (2026-12-23)."""

import ctypes
import struct
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

from .. import jit

try:
    import objc
except ImportError:
    objc = None

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState
    from objc import objc_object

ENTRY = "krn.encode"
HEADER = 80
SELECTORS = (
    b"setComputePipelineState:",
    b"useResources:count:usage:",
    b"setBuffer:offset:atIndex:",
    b"setBytes:length:atIndex:",
    b"dispatchThreadgroups:threadsPerThreadgroup:",
)
TEXT = """define void @krn.encode(ptr %send, ptr %selectors, ptr %encoder, ptr %records, i64 %count) {
entry:
  %grid = alloca [3 x i64], align 8
  %threads = alloca [3 x i64], align 8
  %none = alloca [10 x i64], align 8
  store [10 x i64] zeroinitializer, ptr %none, align 8
  %use.pipeline = load ptr, ptr %selectors, align 8
  %reach.from = getelementptr ptr, ptr %selectors, i64 1
  %use.reached = load ptr, ptr %reach.from, align 8
  %buffer.from = getelementptr ptr, ptr %selectors, i64 2
  %use.buffer = load ptr, ptr %buffer.from, align 8
  %block.from = getelementptr ptr, ptr %selectors, i64 3
  %use.block = load ptr, ptr %block.from, align 8
  %launch.from = getelementptr ptr, ptr %selectors, i64 4
  %use.launch = load ptr, ptr %launch.from, align 8
  br label %dispatch
dispatch:
  %record = phi ptr [ %records, %entry ], [ %next, %launch ]
  %left = phi i64 [ %count, %entry ], [ %rest, %launch ]
  %before = phi ptr [ %none, %entry ], [ %record, %launch ]
  %pipeline = load ptr, ptr %record, align 8
  %bound.from = getelementptr i64, ptr %record, i64 1
  %bound = load i64, ptr %bound.from, align 8
  %reached.from = getelementptr i64, ptr %record, i64 2
  %reached = load i64, ptr %reached.from, align 8
  %nbytes.from = getelementptr i64, ptr %record, i64 3
  %nbytes = load i64, ptr %nbytes.from, align 8
  %grid.from = getelementptr i64, ptr %record, i64 4
  %threads.from = getelementptr i64, ptr %record, i64 7
  %buffers = getelementptr ptr, ptr %record, i64 10
  %resources = getelementptr ptr, ptr %buffers, i64 %bound
  %block = getelementptr ptr, ptr %resources, i64 %reached
  %filled = add i64 %nbytes, 7
  %length = lshr i64 %filled, 3
  %next = getelementptr i64, ptr %block, i64 %length
  %held.buffers = getelementptr ptr, ptr %before, i64 10
  %held.resources = getelementptr ptr, ptr %held.buffers, i64 %bound
  call void @llvm.memcpy.p0.p0.i64(ptr %grid, ptr %grid.from, i64 24, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %threads, ptr %threads.from, i64 24, i1 false)
  %kernels = call i32 @memcmp(ptr %record, ptr %before, i64 32)
  %same = icmp eq i32 %kernels, 0
  br i1 %same, label %bind, label %state
state:
  call void %send(ptr %encoder, ptr %use.pipeline, ptr %pipeline)
  br label %bind
bind:
  %index = phi i64 [ 0, %dispatch ], [ 0, %state ], [ %after, %step ]
  %more = icmp ult i64 %index, %bound
  br i1 %more, label %look, label %rest.of
look:
  %slot = getelementptr ptr, ptr %buffers, i64 %index
  %buffer = load ptr, ptr %slot, align 8
  br i1 %same, label %compare, label %set
compare:
  %held.slot = getelementptr ptr, ptr %held.buffers, i64 %index
  %held = load ptr, ptr %held.slot, align 8
  %unchanged = icmp eq ptr %buffer, %held
  br i1 %unchanged, label %step, label %set
set:
  call void %send(ptr %encoder, ptr %use.buffer, ptr %buffer, i64 0, i64 %index)
  br label %step
step:
  %after = add i64 %index, 1
  br label %bind
rest.of:
  br i1 %same, label %compare.rest, label %reaching
compare.rest:
  %words = add i64 %reached, %length
  %extra = shl i64 %words, 3
  %rests = call i32 @memcmp(ptr %resources, ptr %held.resources, i64 %extra)
  %settled = icmp eq i32 %rests, 0
  br i1 %settled, label %launch, label %reaching
reaching:
  %reaches = icmp ne i64 %reached, 0
  br i1 %reaches, label %reach, label %packing
reach:
  call void %send(ptr %encoder, ptr %use.reached, ptr %resources, i64 %reached, i64 3)
  br label %packing
packing:
  %packs = icmp ne i64 %nbytes, 0
  br i1 %packs, label %pack, label %launch
pack:
  call void %send(ptr %encoder, ptr %use.block, ptr %block, i64 %nbytes, i64 %bound)
  br label %launch
launch:
  call void %send(ptr %encoder, ptr %use.launch, ptr %grid, ptr %threads)
  %rest = sub i64 %left, 1
  %again = icmp ne i64 %rest, 0
  br i1 %again, label %dispatch, label %done
done:
  ret void
}
declare i32 @memcmp(ptr, ptr, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
"""


class Encoder:
    """The compiled loop and what it calls: the Objective-C runtime's send and the selectors of its messages.

    An encoder keeps its state, so the loop binds only what the dispatch before did not. Metal takes a grid by value,
    which the arm64 ABI passes as the address of a copy the callee may write, so the loop copies each out of the
    record. No message returns a value or autoreleases one."""

    def __call__(self, encoder: MTLComputeCommandEncoder, records: Sequence[bytes]) -> None:
        """Encode a dispatch of each of `records` (`record`), in order."""
        self._run(self._send, self._selectors, address(encoder), b"".join(records), len(records))

    def __init__(self) -> None:
        layout, runtime = jit.host(), ctypes.CDLL(None)
        registered = runtime.sel_registerName
        registered.restype, registered.argtypes = ctypes.c_void_p, (ctypes.c_char_p,)
        self._send = ctypes.cast(runtime.objc_msgSend, ctypes.c_void_p).value
        self._selectors = (ctypes.c_void_p * len(SELECTORS))(*map(registered, SELECTORS))
        text = f'target datalayout = "{layout.datalayout}"\ntarget triple = "{layout.triple}"\n{TEXT}'
        self._engine = jit.compile(text, ENTRY, 5, jit.OPTIMIZATION)
        pointer = ctypes.c_void_p
        kind = ctypes.PYFUNCTYPE(None, pointer, pointer, pointer, pointer, ctypes.c_uint64)
        self._run = kind(self._engine.get_function_address(ENTRY))


def address(held: objc_object) -> int:
    """Where an Objective-C object lies, by which the loop sends it a message."""
    assert objc is not None
    return objc.pyobjc_id(held)


@cache
def encoder() -> Encoder:
    """The process's one loop, compiled at the first launch."""
    return Encoder()


def record(
    pipeline: MTLComputePipelineState,
    buffers: Sequence[MTLBuffer],
    reached: Sequence[MTLBuffer],
    block: bytes,
    grid: tuple[int, int, int],
    threads: int,
) -> bytes:
    """One dispatch as the loop reads it: a header of `HEADER` bytes, the buffers it binds and reaches, its block.

    The addresses keep nothing alive: whoever holds the record holds the objects until they are encoded."""
    held = map(address, (*buffers, *reached))
    words = (address(pipeline), len(buffers), len(reached), len(block), *grid, threads, 1, 1, *held)
    return struct.pack(f"<{len(words)}Q", *words) + block.ljust(-(-len(block) // 8) * 8, b"\0")
