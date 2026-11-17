"""Prints the ordering points of a kernel: the memory fences, the cluster barrier of sm_90a, and the grid barrier.

A fence is the dialect's fence at the order and scope its name spells: NVVM's `fence` instruction, or Metal's
`air.atomic.fence`. The proxy fence is `llvm.nvvm.fence.proxy.async`.
The cluster barrier is the `barrier.cluster` pair, arrive then wait. The grid barrier is sense-reversing over the
launch's workspace `krn.grid`, a u32 arrival count followed by a u32 generation: the first thread of each block arrives
on the count at device scope, the last arrival resets the count and bumps the generation, and the others spin until the
generation moves. Each block brackets the protocol with `barrier0`, so its other threads wait for their first thread."""

from krn.errors import Span, TargetError

from .coordinates import Coordinates
from .function import Function
from .llvm_type import TARGET
from .parameter import Parameter
from .pointer import Pointer

GRID = "krn.grid"  # the launch's grid-barrier workspace, a cooperative kernel's last parameter after krn.err
GRID_SPACE = 1  # the address space of the workspace, the same as the launch's tensors'
GRID_PARAMETER = Parameter(type=Pointer.of(GRID_SPACE), name=GRID)
PROXY_FENCE = "llvm.nvvm.fence.proxy.async"
FENCES = {
    "thread.fence_block": ("seq_cst", "block"),
    "thread.fence_device": ("seq_cst", "device"),
    "thread.fence_system": ("seq_cst", "system"),
    "thread.fence_acq_rel_block": ("acq_rel", "block"),
    "thread.fence_acq_rel_device": ("acq_rel", "device"),
    "thread.fence_acq_rel_system": ("acq_rel", "system"),
}
SYNCHRONIZED = frozenset(
    {*FENCES, "thread.fence_proxy_async", "cluster.arrive", "cluster.wait", "cluster.sync", "grid.sync"}
)
GRID_LABELS = ("grid.arrive", "grid.release", "grid.spin", "grid.leave", "grid.join")
NOT_COOPERATIVE = (
    "a grid barrier waits for every block, which only a cooperative launch keeps resident, and this kernel was printed "
    "without one"
)
COOPERATIVE_INSTEAD = (
    "capture the kernel from a body that calls grid.sync(), which marks it cooperative, so every block runs together"
)


class Synchronization:
    """Prints the ordering points of one function and returns the value each has, 0."""

    def __init__(self, function: Function, coordinates: Coordinates) -> None:
        self.function = function
        self.coordinates = coordinates

    def sleep(self, nanoseconds: str) -> str:
        """The thread sleeps for about `nanoseconds`, as the dialect spells its sleep instruction. Returns 0."""
        self.function.dialect.sleep(self.function, nanoseconds)
        return "0"

    def value(self, name: str, span: Span | None) -> str:
        match name:
            case "grid.sync":
                self._grid_barrier(span)
            case "cluster.sync":
                self._cluster("arrive")
                self._cluster("wait")
            case "cluster.arrive" | "cluster.wait":
                self._cluster(name.removeprefix("cluster."))
            case "thread.fence_proxy_async":
                self.function.call(PROXY_FENCE, "void", ())
            case _:
                self._fence(*FENCES[name])
        return "0"

    def _cluster(self, phase: str) -> None:
        self.function.call(f"llvm.nvvm.barrier.cluster.{phase}", "void", ())

    def _fence(self, order: str, scope: str) -> None:
        self.function.dialect.fence(self.function, order, scope)

    def _grid_barrier(self, span: Span | None) -> None:
        if not any(parameter.name == GRID for parameter in self.function.parameters):
            raise TargetError("grid.sync()", TARGET, NOT_COOPERATIVE, COOPERATIVE_INSTEAD, span=span)
        arrive, release, spin, leave, joined = (self.function.label(prefix) for prefix in GRID_LABELS)
        self.function.barrier()
        leader = self.function.compute(f"icmp eq i32 {self.coordinates.value('block.thread_rank', None)}, 0")
        self.function.emit(f"br i1 {leader}, label %{arrive}, label %{joined}")
        self.function.open(arrive)
        generation = self.function.compute(f"getelementptr inbounds i32, ptr addrspace({GRID_SPACE}) %{GRID}, i64 1")
        seen = self.function.compute(
            f'load atomic i32, ptr addrspace({GRID_SPACE}) {generation} syncscope("device") monotonic, align 4'
        )
        self._fence("seq_cst", "device")
        arrived = self.function.compute(
            f'atomicrmw add ptr addrspace({GRID_SPACE}) %{GRID}, i32 1 syncscope("device") acq_rel, align 4'
        )
        blocks = self.function.compute(f"sub i32 {self.coordinates.value('grid.num_blocks', None)}, 1")
        last = self.function.compute(f"icmp eq i32 {arrived}, {blocks}")
        self.function.emit(f"br i1 {last}, label %{release}, label %{spin}")
        self.function.open(release)
        self.function.emit(
            f'store atomic i32 0, ptr addrspace({GRID_SPACE}) %{GRID} syncscope("device") monotonic, align 4'
        )
        self._fence("seq_cst", "device")
        self.function.emit(
            f'atomicrmw add ptr addrspace({GRID_SPACE}) {generation}, i32 1 syncscope("device") release, align 4'
        )
        self.function.emit(f"br label %{leave}")
        self.function.open(spin)
        current = self.function.compute(
            f'load atomic i32, ptr addrspace({GRID_SPACE}) {generation} syncscope("device") acquire, align 4'
        )
        moved = self.function.compute(f"icmp ne i32 {current}, {seen}")
        self.function.emit(f"br i1 {moved}, label %{leave}, label %{spin}")
        self.function.open(leave)
        self._fence("seq_cst", "device")
        self.function.emit(f"br label %{joined}")
        self.function.open(joined)
        self.function.barrier()
