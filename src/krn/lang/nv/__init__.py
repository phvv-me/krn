import ctypes
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING
from typing import Literal as L

from ..._internals.il.llvm import sparse_mma
from ..._internals.il.llvm.flags import libnvvm_flags
from ..._internals.il.llvm.tcgen05 import instruction as tcgen05_instruction
from ..._internals.nv.backend import core_stack
from ..._internals.nv.runtime import CUDADevice, CUDAStream
from ...compiler.dtypes import Dtype, from_sketch
from ...errors import TargetError
from ...facts.targets import NV, Feature, Target
from ...frontend.memory import Matrix
from ...frontend.tensor import Tensor
from ...la.sparse import NM, Pattern
from ...runtime.api import Device
from ...runtime.arguments import numpy_dtype
from ...runtime.launch_arguments import LaunchTensor
from ...runtime.permission import check_write
from ...types import bf16, f16, f32, i32, u32, u64
from ...types.numbers.scalar import Scalar
from .instructions import (
    cp_async,
    cp_async_commit_group,
    cp_async_wait_all,
    cp_async_wait_group,
    fast_exp2_ftz,
    ldmatrix_x4,
    mma_sync_m16n8k16_bf16,
    mma_sync_m16n8k16_f16,
    mma_sync_m16n8k16_f16_f16,
    mma_sync_m16n8k32_mxf8,
    mma_sync_m16n8k64_mxf4,
    mma_sync_m16n8k64_mxf4nvf4,
    movmatrix,
    redux_sync_or,
)

if TYPE_CHECKING:
    from ..._internals.nv.core.kernel import CoreKernel

__all__ = [
    "Token",
    "bulk",
    "cp_async",
    "cp_async_commit_group",
    "cp_async_wait_all",
    "cp_async_wait_group",
    "fast_exp2_ftz",
    "ldmatrix_x4",
    "mbarrier",
    "mma_sync_m16n8k16_bf16",
    "mma_sync_m16n8k16_f16",
    "mma_sync_m16n8k16_f16_f16",
    "mma_sync_m16n8k32_mxf8",
    "mma_sync_m16n8k64_mxf4",
    "mma_sync_m16n8k64_mxf4nvf4",
    "movmatrix",
    "nm_matmul",
    "redux_sync_or",
    "sparse_unit_refusal",
    "tcgen05",
]

MIN_SM = 80
_LOCK = threading.Lock()
_CUBINS: dict[tuple[str, str], bytes] = {}
_KERNELS: dict[tuple[int, str], CoreKernel] = {}


type DenseOperand[E: Scalar] = Matrix[E] | Tensor[E]


def nm_matmul[E: Scalar, P: Pattern](
    a: NM[E, P],
    b: DenseOperand[E],
    *,
    precision: L["exact", "tf32"] = "exact",
    out: Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16] | None = None,
) -> Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16]:
    """Multiply packed operands on sparse tensor cores. Return f32 or i32 by default.

    A matching f16 or bf16 output rounds the f32 accumulator once at the store.
    """
    result, _ = _nm_launch(a, b, out, precision, prepare=False)
    return result


def _nm_launch[E: Scalar, P: Pattern](
    a: NM[E, P],
    b: DenseOperand[E],
    out: Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16] | None,
    precision: str,
    *,
    prepare: bool,
) -> tuple[Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16], Callable[[], None] | None]:
    """Encode the product once, optionally retaining a fixed-stream launch."""
    device = a.values.device
    narrow = out is not None and out.dtype is a.values.dtype and out.dtype in (f16, bf16)
    instruction = _instruction(device, from_sketch(a.values.dtype), a.pattern, narrow=narrow)
    _refuse_target(device, a.pattern, instruction)
    _refuse_precision(device, instruction, precision)
    rows, columns = int(a.rows), int(a.columns)
    if b.dtype is not a.values.dtype:
        raise ValueError(
            f"a sparse product takes both operands in one dtype, got {numpy_dtype(a.values.dtype)} and "
            f"{numpy_dtype(b.dtype)}: convert one operand with `.to(...)` so both match, or multiply `a.to_dense()` by "
            "`b` as a dense product, where `Acc=` sets the accumulator and `D=` the result"
        )
    if len(b.shape) != 2 or b.shape[0] != columns:
        raise ValueError(f"a {rows} by {columns} sparse matrix does not multiply a {b.shape} operand")
    if b.shape[1] % 8:
        raise ValueError(f"the sparse product tiles the columns of b by 8, so {b.shape[1]} columns do not fit")
    if b.device is not device or a.meta.device is not device or (out is not None and out.device is not device):
        raise ValueError("the sparse product needs all buffers on one device")
    if prepare and not _direct(b):
        raise ValueError("a structured plan needs a contiguous right operand at offset zero")
    operand = _dense_operand(b)
    n = b.shape[1]
    selection = sparse_mma.select(instruction, rows, n, columns, arch=device.target.arch)
    tile = selection.tile
    out = _output(device, instruction, rows, n, out)
    arguments = (a.values, a.meta, operand, out, columns, n)
    stream = device.launch_stream()
    check_write("out", out.permission, device.target.arch)
    if not _direct(out):
        raise ValueError("the sparse product needs a contiguous output at offset zero")
    if _address(out) % (2 * out.view.itemsize):
        raise ValueError("the sparse product writes pairs of elements and needs a pair-aligned output")
    if prepare and any(_address(out) == _address(x) for x in (a.values, a.meta, operand)):
        raise ValueError("a structured plan needs separate output storage")
    name = selection.name
    kernel = _kernel(device, instruction, selection)
    if not isinstance(stream, CUDAStream):
        raise TypeError(f"the sparse product launches on a CUDA stream, not {type(stream).__name__}")
    if not isinstance(device, CUDADevice):
        raise TypeError("structured launches need a CUDA device")
    device.activate()
    core = core_stack().stream(stream.__cuda_stream__()[1])
    grid = (selection.blocks, 1, 1)
    shared = selection.shared
    parameters = (
        ctypes.c_uint64(_address(a.values)),
        ctypes.c_uint64(_address(a.meta)),
        ctypes.c_uint64(_address(operand)),
        ctypes.c_uint64(_address(out)),
        ctypes.c_int64(columns),
        ctypes.c_int64(n),
    )
    if prepare:
        submit = kernel.pinned(core, (grid, tile.threads, shared), parameters)
        return out, stream.bind_writer(name, arguments, submit, out)
    stream.admit(name, arguments)
    kernel.launch(core, grid, tile.threads, shared, parameters)
    stream.keep(a.values, a.meta, operand, out)
    stream.produced([out])
    return out, None


def sparse_unit_refusal(target: Target, minimum_sm: int = MIN_SM) -> str | None:
    """Why `target` lacks the sparse tensor cores of an instruction from `minimum_sm` up, or None: the host call and the
    library row name it alike."""
    if isinstance(target, NV) and target.sm >= minimum_sm and target.has(Feature.TENSOR_CORE):
        return None
    return f"2:4 structured sparse tensor cores need an NVIDIA sm_{minimum_sm} or newer device"


def loaded[E: Scalar, P: Pattern](a: NM[E, P], columns: int, *, narrow: bool = False) -> bool:
    """Whether the kernel for `a` times a dense operand of `columns` columns is compiled and loaded on its device, so a
    launch loads nothing and a graph capture may record it."""
    device = a.values.device
    if not isinstance(device, CUDADevice):
        return False
    instruction = _instruction(device, from_sketch(a.values.dtype), a.pattern, narrow=narrow)
    selection = sparse_mma.select(instruction, int(a.rows), columns, int(a.columns), arch=device.target.arch)
    return (device.ordinal, selection.name) in _KERNELS


def _refuse_target(device: Device, pattern: type[Pattern], instruction: sparse_mma.Instruction) -> None:
    if reason := sparse_unit_refusal(device.target, instruction.minimum_sm):
        raise TargetError(
            f"the {pattern.n}:{pattern.m} structured sparse product (mma.sp)",
            device.target.arch,
            reason,
            "multiply a.to_dense() by b with a dense product, which every target runs",
        )


def _refuse_precision(device: Device, instruction: sparse_mma.Instruction, precision: str) -> None:
    """The f32 1:2 row is the one product that reads its operands at reduced precision, so it runs when asked for."""
    if (instruction.precision == "tf32") == (precision == "tf32"):
        return
    if instruction.precision == "tf32":
        raise TargetError(
            "the 1:2 f32 sparse product",
            device.target.arch,
            "the tf32 unit reads both operands with their low 13 mantissa bits truncated, which is a precision choice",
            'pass precision="tf32" to accept it, or multiply NM.to_dense() by a dense product for exact f32',
        )
    raise TargetError(
        'a sparse product with precision="tf32"',
        device.target.arch,
        f'{instruction.name} runs at the precision of its dtype, and precision="tf32" names the f32 1:2 product',
        'drop precision="tf32"',
    )


def _output(
    device: Device,
    instruction: sparse_mma.Instruction,
    rows: int,
    n: int,
    out: Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16] | None,
) -> Matrix[f32] | Matrix[i32] | Matrix[f16] | Matrix[bf16]:
    """Check destination shape and dtype or allocate an accumulator output."""
    if out is None:
        return device._empty(i32, rows, n) if instruction.accumulator == "i32" else device._empty(f32, rows, n)
    expected = i32 if instruction.accumulator == "i32" else f32
    if instruction.store:
        expected = f16 if instruction.store == "half" else bf16
    if out.dtype is not expected or tuple(out.shape) != (rows, n):
        raise ValueError(
            f"the sparse product writes a {instruction.store or instruction.accumulator} matrix of {rows} by {n}, "
            f"not {out.dtype} {tuple(out.shape)}"
        )
    return out


def _instruction(
    device: Device, dtype: Dtype, pattern: type[Pattern], *, narrow: bool = False
) -> sparse_mma.Instruction:
    """The sparse instruction of `dtype` operands under `pattern`, refused by name on the device when it has no row."""
    return sparse_mma.instruction(dtype, pattern.n, pattern.m, device.target.arch, narrow=narrow)


def _direct(x: Tensor) -> bool:
    view = x.view
    return not view.byte_offset and view.byte_strides == (x.shape[1] * view.itemsize, view.itemsize)


def _dense_operand[E: Scalar](b: DenseOperand[E]) -> DenseOperand[E]:
    """`b` in row-major storage at offset zero, which the kernel reads; a strided view is copied once, on the device."""
    return b if _direct(b) else b.copy()


def _address(tensor: Tensor) -> int:
    """The device address of a CUDA tensor, which the launch passes as a pointer."""
    if not isinstance(tensor, LaunchTensor):
        raise TypeError(f"the sparse product reads device memory, not {type(tensor).__name__}")
    return tensor.pointer


def _kernel(device: Device, instruction: sparse_mma.Instruction, selection: sparse_mma.Selection) -> CoreKernel:
    """The kernel of `instruction` under `tile` in the context of `device`.

    Compiled once per architecture, and loaded once per device with the dynamic shared memory its stages need."""
    if not isinstance(device, CUDADevice):
        raise TypeError(f"the sparse product launches on a CUDA device, not {device.target.arch}")
    name, tile = selection.name, selection.tile
    with _LOCK:
        if (kernel := _KERNELS.get((device.ordinal, name))) is None:
            device.activate()
            kernel = core_stack().kernel(_cubin(device.target.arch, instruction, tile), name)
            kernel.raise_dynamic_shared_limit(device.ordinal, selection.shared)
            _KERNELS[(device.ordinal, name)] = kernel
        return kernel


def _cubin(arch: str, instruction: sparse_mma.Instruction, tile: sparse_mma.Tiling) -> bytes:
    name = sparse_mma.kernel_name(instruction, tile)
    if (cubin := _CUBINS.get((arch, name))) is None:
        flags, shared = libnvvm_flags(arch, fma=True), sparse_mma.dynamic_bytes(instruction, tile)
        module = sparse_mma.module(instruction, tile)
        build = core_stack().compiler(arch).build(module, flags, lineinfo=False, debug=False, shared=shared)
        cubin = _CUBINS[(arch, name)] = build.cubin
    return cubin


class Token:
    """An mbarrier arrival: opaque, with no arithmetic and no comparison. `mbarrier.wait` takes the one it waits on."""


class _Intrinsics:
    """A namespace of catalog intrinsics. Capture reads each call by the dotted name a kernel writes, `cache.ldca(x)`,
    so the methods here state the call forms for the checkers and refuse a call on the host."""

    def __init__(self, name: str) -> None:
        self._name = name

    def _kernel_only(self) -> NotImplementedError:
        return NotImplementedError(f"{self._name} names kernel constructs: call them inside a @kernel function")


class Barriers(_Intrinsics):
    """NVIDIA's shared transaction barrier, in a `u64` of block-shared memory."""

    def init(self, bar: u64, count: u32 | int) -> None:
        """Initialize the barrier for `count` arrivals."""
        raise self._kernel_only()

    def arrive(self, bar: u64) -> Token:
        """Arrive at the barrier, returning the token of the phase arrived at."""
        raise self._kernel_only()

    def arrive_expect_tx(self, bar: u64, bytes: u32 | int) -> Token:
        """Arrive and expect `bytes` of transaction completion, returning the phase's token."""
        raise self._kernel_only()

    def wait(self, bar: u64, token: Token) -> None:
        """Wait for the phase `token` belongs to, trapping after a bounded number of attempts."""
        raise self._kernel_only()

    def wait_parity(self, bar: u64, parity: u32 | int) -> None:
        """Wait for the barrier phase of `parity`, trapping after a bounded number of attempts."""
        raise self._kernel_only()


class BulkCopies(_Intrinsics):
    """NVIDIA's bulk copies of a multiple of 16 bytes between global and block-shared memory."""

    def copy[S: Scalar](self, dst: S, src: S, nbytes: u32 | int, bar: u64) -> None:
        """Copy `nbytes` to shared memory, completing a transaction on the barrier `bar`."""
        raise self._kernel_only()


class TensorMemory(_Intrinsics):
    """NVIDIA tensor memory and MMA. Reductions require `Feature.TENSOR_MEMORY_REDUCTION`.

    A block owns tensor memory, 128 lanes of 32-bit columns that holds the accumulators. One thread starts a multiply
    of two tiles of shared memory, which it names by descriptors, and the multiply completes later: `commit` makes an
    mbarrier of shared memory count its completion, and the threads that read the result wait on that barrier. A
    kernel on another target is refused by name. The order of a block of 4 warps (128 threads) that multiplies
    a 128 by K tile with a K by N tile:

    1. one warp `alloc`s columns, a barrier makes the address visible, and the warp ends with `relinquish`;
    2. the threads store the tiles to shared memory, `thread.fence_proxy_async()` and a barrier follow;
    3. after `fence_after`, one thread issues `mma` once for each 16 of K, `commit`s, and the rest wait on the barrier;
    4. after `fence_after`, each warp `load`s its lanes' columns, and a `fence_before` and a barrier precede `dealloc`.
    """

    def alloc(self, slot: u32, columns: int) -> None:
        """Allocate `columns` (32, 64, 128, 256 or 512) of tensor memory and write their address to `slot`, an element
        of a shared array of `u32`. One whole warp calls it."""
        raise self._kernel_only()

    def relinquish(self) -> None:
        """Give up the right to allocate, once the block has allocated what it needs. One whole warp calls it."""
        raise self._kernel_only()

    def dealloc(self, taddr: u32, columns: int) -> None:
        """Free the `columns` at `taddr`, as many as were allocated, before the kernel ends. One whole warp calls it."""
        raise self._kernel_only()

    def descriptor[S: Scalar](self, tile: S, leading: int, stride: int) -> u64:
        """The descriptor of a K-major tile in shared memory with no swizzling, which starts at the element `tile`.

        The tile is made of core matrices of 8 rows by 16 bytes, each one contiguous: `leading` bytes separate the two
        that are next along k, and `stride` bytes the groups of 8 rows."""
        raise self._kernel_only()

    def mma(self, d: u32, a: u64, b: u64, idesc: u32, accumulate: u32 | int) -> None:
        """Start `d (+)= a @ b` of 16 along k: `a` and `b` are descriptors, `d` an address of tensor memory, `idesc` the
        value of `instruction`, and `accumulate` zero overwrites `d` instead of adding to it. One thread calls it."""
        raise self._kernel_only()

    def commit(self, bar: u64) -> None:
        """Make the barrier `bar`, an element of a shared array of `u64` that `mbarrier.init` counted for 1, receive the
        arrival of the thread's earlier `mma` calls once they complete. One thread calls it."""
        raise self._kernel_only()

    def load(self, taddr: u32) -> f32:
        """The 32-bit column at `taddr` (lane in the bits from 16, column below), which each lane of the warp reads
        for its own lane, as a float32. The 4 warps of a block reach the lanes `32 * (warp % 4)` and up, and the
        whole warp passes the same address."""
        raise self._kernel_only()

    def load_columns(self, taddr: u32, columns: int) -> tuple[f32, ...]:
        """Read 2 through 128 consecutive FP32 columns per lane in one power-of-two load."""
        raise self._kernel_only()

    def load_max(self, taddr: u32, columns: int) -> tuple[f32, ...]:
        """Return the lane maximum followed by the loaded FP32 columns in address order."""
        raise self._kernel_only()

    def fence_before(self) -> None:
        """Order the thread's earlier tcgen05 operations before the synchronization that follows."""
        raise self._kernel_only()

    def fence_after(self) -> None:
        """Order the tcgen05 operations that follow after the synchronization that came before."""
        raise self._kernel_only()

    @staticmethod
    def instruction(m: int, n: int, dtype: type[Scalar], *, transpose_b: bool = False) -> int:
        """Describe an FP16 or BF16 MMA into FP32. Both tiles are K-major unless B is marked N-major."""
        return tcgen05_instruction(m, n, str(from_sketch(dtype)), transpose_b=transpose_b)


mbarrier = Barriers("mbarrier")
bulk = BulkCopies("bulk")
tcgen05 = TensorMemory("tcgen05")
