import ctypes
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, overload
from typing import Literal as L

from ..._internals.il.llvm import sparse_mma
from ..._internals.il.llvm.flags import libnvvm_flags
from ..._internals.il.llvm.tcgen05 import instruction as tcgen05_instruction
from ..._internals.il.llvm.tcgen05 import scaled_instruction as tcgen05_scaled_instruction
from ..._internals.nv.backend import core_stack
from ..._internals.nv.runtime import CUDADevice, CUDAStream
from ...compiler.dtypes import Dtype, from_sketch
from ...errors import TargetError
from ...facts.targets import NV, Feature, Target
from ...frontend.memory import Matrix
from ...frontend.tensor import Tensor
from ...la.sparse import N1M2, N2M4, NM, Pattern
from ...runtime.api import Device
from ...runtime.arguments import numpy_dtype
from ...runtime.launch_arguments import LaunchTensor
from ...runtime.permission import check_write
from ...types import bf16, e8m0, f16, f32, i8, i32, u8, u32, u64
from ...types.numbers.floating import fp
from ...types.numbers.scalar import Scalar
from . import cusparselt as cusparselt
from .instructions import (
    cp_async as cp_async,
)
from .instructions import (
    cp_async_commit_group as cp_async_commit_group,
)
from .instructions import (
    cp_async_wait_all as cp_async_wait_all,
)
from .instructions import (
    cp_async_wait_group as cp_async_wait_group,
)
from .instructions import (
    cvt_rn_f16x2_e2m1x2 as cvt_rn_f16x2_e2m1x2,
)
from .instructions import (
    cvt_rn_f16x2_e2m3x2 as cvt_rn_f16x2_e2m3x2,
)
from .instructions import (
    cvt_rn_f16x2_e3m2x2 as cvt_rn_f16x2_e3m2x2,
)
from .instructions import (
    cvt_rn_f16x2_e4m3x2 as cvt_rn_f16x2_e4m3x2,
)
from .instructions import (
    cvt_rn_f16x2_e5m2x2 as cvt_rn_f16x2_e5m2x2,
)
from .instructions import (
    cvt_rn_satfinite_e2m1x2_f32 as cvt_rn_satfinite_e2m1x2_f32,
)
from .instructions import (
    cvt_rn_satfinite_e2m3x2_f32 as cvt_rn_satfinite_e2m3x2_f32,
)
from .instructions import (
    cvt_rn_satfinite_e3m2x2_f32 as cvt_rn_satfinite_e3m2x2_f32,
)
from .instructions import (
    cvt_rn_satfinite_e4m3x2_f32 as cvt_rn_satfinite_e4m3x2_f32,
)
from .instructions import (
    cvt_rn_satfinite_e5m2x2_f32 as cvt_rn_satfinite_e5m2x2_f32,
)
from .instructions import (
    fast_cos as fast_cos,
)
from .instructions import (
    fast_div as fast_div,
)
from .instructions import (
    fast_exp as fast_exp,
)
from .instructions import fast_exp2 as fast_exp2
from .instructions import fast_exp2_ftz as fast_exp2_ftz
from .instructions import (
    fast_exp10 as fast_exp10,
)
from .instructions import (
    fast_log as fast_log,
)
from .instructions import (
    fast_log2 as fast_log2,
)
from .instructions import (
    fast_log10 as fast_log10,
)
from .instructions import (
    fast_pow as fast_pow,
)
from .instructions import (
    fast_recip as fast_recip,
)
from .instructions import (
    fast_rsqrt as fast_rsqrt,
)
from .instructions import (
    fast_sin as fast_sin,
)
from .instructions import (
    fast_sqrt as fast_sqrt,
)
from .instructions import (
    fast_tan as fast_tan,
)
from .instructions import (
    fast_tanh as fast_tanh,
)
from .instructions import (
    ldmatrix_x2 as ldmatrix_x2,
)
from .instructions import (
    ldmatrix_x4 as ldmatrix_x4,
)
from .instructions import (
    mma_sync_m8n8k4_f64 as mma_sync_m8n8k4_f64,
)
from .instructions import (
    mma_sync_m16n8k16_bf16 as mma_sync_m16n8k16_bf16,
)
from .instructions import (
    mma_sync_m16n8k16_f16 as mma_sync_m16n8k16_f16,
)
from .instructions import (
    mma_sync_m16n8k16_f16_f16 as mma_sync_m16n8k16_f16_f16,
)
from .instructions import (
    mma_sync_m16n8k32_mxf8 as mma_sync_m16n8k32_mxf8,
)
from .instructions import (
    mma_sync_m16n8k32_s8 as mma_sync_m16n8k32_s8,
)
from .instructions import (
    mma_sync_m16n8k64_mxf4 as mma_sync_m16n8k64_mxf4,
)
from .instructions import (
    mma_sync_m16n8k64_mxf4nvf4 as mma_sync_m16n8k64_mxf4nvf4,
)
from .instructions import (
    movmatrix as movmatrix,
)
from .instructions import (
    redux_sync_add as redux_sync_add,
)
from .instructions import (
    redux_sync_and as redux_sync_and,
)
from .instructions import (
    redux_sync_max as redux_sync_max,
)
from .instructions import (
    redux_sync_min as redux_sync_min,
)
from .instructions import (
    redux_sync_or as redux_sync_or,
)
from .instructions import (
    redux_sync_umax as redux_sync_umax,
)
from .instructions import (
    redux_sync_umin as redux_sync_umin,
)
from .instructions import (
    redux_sync_xor as redux_sync_xor,
)
from .instructions import (
    shfl_sync_bfly as shfl_sync_bfly,
)
from .instructions import (
    shfl_sync_down as shfl_sync_down,
)
from .instructions import (
    shfl_sync_idx as shfl_sync_idx,
)
from .instructions import (
    shfl_sync_up as shfl_sync_up,
)
from .instructions import (
    vote_sync_all as vote_sync_all,
)
from .instructions import (
    vote_sync_any as vote_sync_any,
)
from .instructions import (
    vote_sync_ballot as vote_sync_ballot,
)
from .instructions import (
    vote_sync_uni as vote_sync_uni,
)

if TYPE_CHECKING:
    from ..._internals.nv.core.kernel import CoreKernel

MIN_SM = 80
_LOCK = threading.Lock()
_CUBINS: dict[tuple[str, str], bytes] = {}
_KERNELS: dict[tuple[int, str], CoreKernel] = {}


type DenseOperand[E: Scalar] = Matrix[E] | Tensor[E]


@overload
def nm_matmul(
    a: NM[f16, N2M4], b: DenseOperand[f16], *, precision: L["exact"] = "exact", out: Matrix[f16]
) -> Matrix[f16]: ...
@overload
def nm_matmul(
    a: NM[bf16, N2M4], b: DenseOperand[bf16], *, precision: L["exact"] = "exact", out: Matrix[bf16]
) -> Matrix[bf16]: ...
@overload
def nm_matmul[E: fp](
    a: NM[E, N2M4], b: DenseOperand[E], *, precision: L["exact"] = "exact", out: Matrix[f32] | None = None
) -> Matrix[f32]: ...
@overload
def nm_matmul[E: fp](
    a: NM[E, N1M2], b: DenseOperand[E], *, precision: L["tf32"], out: Matrix[f32] | None = None
) -> Matrix[f32]: ...
@overload
def nm_matmul(
    a: NM[i8, N2M4], b: DenseOperand[i8], *, precision: L["exact"] = "exact", out: Matrix[i32] | None = None
) -> Matrix[i32]: ...
@overload
def nm_matmul(
    a: NM[u8, N2M4], b: DenseOperand[u8], *, precision: L["exact"] = "exact", out: Matrix[i32] | None = None
) -> Matrix[i32]: ...
def nm_matmul[E: Scalar](
    a: NM[E, Pattern],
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


def _kernel_only(name: str) -> NotImplementedError:
    """The error a host call of a kernel construct raises: capture reads the call by name inside a @kernel function."""
    return NotImplementedError(f"{name} is a kernel construct: call it inside a @kernel function on an NVIDIA device")


def vaddss4(a: u32, b: u32) -> u32:
    """Four signed 8-bit lanes added with saturation."""
    raise _kernel_only("vaddss4")


def vaddus4(a: u32, b: u32) -> u32:
    """Four unsigned 8-bit lanes added with saturation."""
    raise _kernel_only("vaddus4")


def vmaxs4(a: u32, b: u32) -> u32:
    """The larger of each pair of four signed 8-bit lanes."""
    raise _kernel_only("vmaxs4")


def vabsdiffs4(a: u32, b: u32) -> u32:
    """The magnitude of the difference of each pair of four signed 8-bit lanes, in the unsigned lane bits."""
    raise _kernel_only("vabsdiffs4")


def vaddss2(a: u32, b: u32) -> u32:
    """Two signed 16-bit lanes added with saturation."""
    raise _kernel_only("vaddss2")


def vaddus2(a: u32, b: u32) -> u32:
    """Two unsigned 16-bit lanes added with saturation."""
    raise _kernel_only("vaddus2")


def vsubss2(a: u32, b: u32) -> u32:
    """Two signed 16-bit lanes subtracted with saturation, the second from the first."""
    raise _kernel_only("vsubss2")


def vsubss4(a: u32, b: u32) -> u32:
    """Four signed 8-bit lanes subtracted with saturation, the second from the first."""
    raise _kernel_only("vsubss4")


def vsubus2(a: u32, b: u32) -> u32:
    """Two unsigned 16-bit lanes subtracted with saturation, the second from the first."""
    raise _kernel_only("vsubus2")


def vsubus4(a: u32, b: u32) -> u32:
    """Four unsigned 8-bit lanes subtracted with saturation, the second from the first."""
    raise _kernel_only("vsubus4")


def vmaxs2(a: u32, b: u32) -> u32:
    """The larger of each pair of two signed 16-bit lanes."""
    raise _kernel_only("vmaxs2")


def vmaxu2(a: u32, b: u32) -> u32:
    """The larger of each pair of two unsigned 16-bit lanes."""
    raise _kernel_only("vmaxu2")


def vmaxu4(a: u32, b: u32) -> u32:
    """The larger of each pair of four unsigned 8-bit lanes."""
    raise _kernel_only("vmaxu4")


def vmins2(a: u32, b: u32) -> u32:
    """The smaller of each pair of two signed 16-bit lanes."""
    raise _kernel_only("vmins2")


def vmins4(a: u32, b: u32) -> u32:
    """The smaller of each pair of four signed 8-bit lanes."""
    raise _kernel_only("vmins4")


def vminu2(a: u32, b: u32) -> u32:
    """The smaller of each pair of two unsigned 16-bit lanes."""
    raise _kernel_only("vminu2")


def vminu4(a: u32, b: u32) -> u32:
    """The smaller of each pair of four unsigned 8-bit lanes."""
    raise _kernel_only("vminu4")


def vabsdiffs2(a: u32, b: u32) -> u32:
    """The magnitude of the difference of each pair of two signed 16-bit lanes, in the unsigned lane bits."""
    raise _kernel_only("vabsdiffs2")


def vabsdiffu2(a: u32, b: u32) -> u32:
    """The magnitude of the difference of each pair of two unsigned 16-bit lanes."""
    raise _kernel_only("vabsdiffu2")


def vabsdiffu4(a: u32, b: u32) -> u32:
    """The magnitude of the difference of each pair of four unsigned 8-bit lanes."""
    raise _kernel_only("vabsdiffu4")


def vavgs2(a: u32, b: u32) -> u32:
    """The average of each pair of two signed 16-bit lanes, rounded away from zero on a tie."""
    raise _kernel_only("vavgs2")


def vavgs4(a: u32, b: u32) -> u32:
    """The average of each pair of four signed 8-bit lanes, rounded away from zero on a tie."""
    raise _kernel_only("vavgs4")


def vavgu2(a: u32, b: u32) -> u32:
    """The average of each pair of two unsigned 16-bit lanes, rounded up on a tie."""
    raise _kernel_only("vavgu2")


def vavgu4(a: u32, b: u32) -> u32:
    """The average of each pair of four unsigned 8-bit lanes, rounded up on a tie."""
    raise _kernel_only("vavgu4")


def vhaddu2(a: u32, b: u32) -> u32:
    """The unsigned average of each pair of two 16-bit lanes, truncated: `(a + b) >> 1` per lane."""
    raise _kernel_only("vhaddu2")


def vhaddu4(a: u32, b: u32) -> u32:
    """The unsigned average of each pair of four 8-bit lanes, truncated: `(a + b) >> 1` per lane."""
    raise _kernel_only("vhaddu4")


def vneg2(a: u32) -> u32:
    """The negation of each of two signed 16-bit lanes, wrapping at the lane width."""
    raise _kernel_only("vneg2")


def vneg4(a: u32) -> u32:
    """The negation of each of four signed 8-bit lanes, wrapping at the lane width."""
    raise _kernel_only("vneg4")


def vnegss2(a: u32) -> u32:
    """The negation of each of two signed 16-bit lanes, saturated to the lane range."""
    raise _kernel_only("vnegss2")


def vnegss4(a: u32) -> u32:
    """The negation of each of four signed 8-bit lanes, saturated to the lane range."""
    raise _kernel_only("vnegss4")


def vabs2(a: u32) -> u32:
    """The absolute value of each of two signed 16-bit lanes, wrapping at the lane width."""
    raise _kernel_only("vabs2")


def vabs4(a: u32) -> u32:
    """The absolute value of each of four signed 8-bit lanes, wrapping at the lane width."""
    raise _kernel_only("vabs4")


def vabsss2(a: u32) -> u32:
    """The absolute value of each of two signed 16-bit lanes, saturated to the lane range."""
    raise _kernel_only("vabsss2")


def vabsss4(a: u32) -> u32:
    """The absolute value of each of four signed 8-bit lanes, saturated to the lane range."""
    raise _kernel_only("vabsss4")


def viaddmax_s16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, signed: max(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_s16x2")


def viaddmax_s16x2_relu(a: u32, b: u32, c: u32) -> u32:
    """Per word, signed: max(max(a + b, c), 0). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_s16x2_relu")


def viaddmax_u16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, unsigned: max(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_u16x2")


def viaddmax_s32(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_s32")


def viaddmax_s32_relu(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(max(a + b, c), 0). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_s32_relu")


def viaddmax_u32(a: u32, b: u32, c: u32) -> u32:
    """Per word, unsigned: max(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmax_u32")


def viaddmin_s16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, signed: min(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_s16x2")


def viaddmin_s16x2_relu(a: u32, b: u32, c: u32) -> u32:
    """Per word, signed: max(min(a + b, c), 0). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_s16x2_relu")


def viaddmin_u16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, unsigned: min(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_u16x2")


def viaddmin_s32(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: min(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_s32")


def viaddmin_s32_relu(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(min(a + b, c), 0). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_s32_relu")


def viaddmin_u32(a: u32, b: u32, c: u32) -> u32:
    """Per word, unsigned: min(a + b, c). The sum wraps to the lane width."""
    raise _kernel_only("viaddmin_u32")


def vimax3_s16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, signed: max(a, b, c)."""
    raise _kernel_only("vimax3_s16x2")


def vimax3_s16x2_relu(a: u32, b: u32, c: u32) -> u32:
    """Per word, signed: max(max(a, b, c), 0)."""
    raise _kernel_only("vimax3_s16x2_relu")


def vimax3_u16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, unsigned: max(a, b, c)."""
    raise _kernel_only("vimax3_u16x2")


def vimax3_s32(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(a, b, c)."""
    raise _kernel_only("vimax3_s32")


def vimax3_s32_relu(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(max(a, b, c), 0)."""
    raise _kernel_only("vimax3_s32_relu")


def vimax3_u32(a: u32, b: u32, c: u32) -> u32:
    """Per word, unsigned: max(a, b, c)."""
    raise _kernel_only("vimax3_u32")


def vimin3_s16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, signed: min(a, b, c)."""
    raise _kernel_only("vimin3_s16x2")


def vimin3_s16x2_relu(a: u32, b: u32, c: u32) -> u32:
    """Per word, signed: max(min(a, b, c), 0)."""
    raise _kernel_only("vimin3_s16x2_relu")


def vimin3_u16x2(a: u32, b: u32, c: u32) -> u32:
    """Per halfword, unsigned: min(a, b, c)."""
    raise _kernel_only("vimin3_u16x2")


def vimin3_s32(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: min(a, b, c)."""
    raise _kernel_only("vimin3_s32")


def vimin3_s32_relu(a: i32, b: i32, c: i32) -> i32:
    """Per word, signed: max(min(a, b, c), 0)."""
    raise _kernel_only("vimin3_s32_relu")


def vimin3_u32(a: u32, b: u32, c: u32) -> u32:
    """Per word, unsigned: min(a, b, c)."""
    raise _kernel_only("vimin3_u32")


def vimax_s16x2_relu(a: u32, b: u32) -> u32:
    """Per word, signed: max(max(a, b), 0)."""
    raise _kernel_only("vimax_s16x2_relu")


def vimax_s32_relu(a: i32, b: i32) -> i32:
    """Per word, signed: max(max(a, b), 0)."""
    raise _kernel_only("vimax_s32_relu")


def vimin_s16x2_relu(a: u32, b: u32) -> u32:
    """Per word, signed: max(min(a, b), 0)."""
    raise _kernel_only("vimin_s16x2_relu")


def vimin_s32_relu(a: i32, b: i32) -> i32:
    """Per word, signed: max(min(a, b), 0)."""
    raise _kernel_only("vimin_s32_relu")


def vibmax_s16x2(a: u32, b: u32) -> tuple[u32, bool, bool]:
    """Per halfword max of a and b; the predicates are a >= b for each half."""
    raise _kernel_only("vibmax_s16x2")


def vibmax_s32(a: i32, b: i32) -> tuple[i32, bool]:
    """The max of a and b; the predicate is a >= b."""
    raise _kernel_only("vibmax_s32")


def vibmax_u16x2(a: u32, b: u32) -> tuple[u32, bool, bool]:
    """Per halfword max of a and b; the predicates are a >= b for each half."""
    raise _kernel_only("vibmax_u16x2")


def vibmax_u32(a: u32, b: u32) -> tuple[u32, bool]:
    """The max of a and b; the predicate is a >= b."""
    raise _kernel_only("vibmax_u32")


def vibmin_s16x2(a: u32, b: u32) -> tuple[u32, bool, bool]:
    """Per halfword min of a and b; the predicates are a <= b for each half."""
    raise _kernel_only("vibmin_s16x2")


def vibmin_s32(a: i32, b: i32) -> tuple[i32, bool]:
    """The min of a and b; the predicate is a <= b."""
    raise _kernel_only("vibmin_s32")


def vibmin_u16x2(a: u32, b: u32) -> tuple[u32, bool, bool]:
    """Per halfword min of a and b; the predicates are a <= b for each half."""
    raise _kernel_only("vibmin_u16x2")


def vibmin_u32(a: u32, b: u32) -> tuple[u32, bool]:
    """The min of a and b; the predicate is a <= b."""
    raise _kernel_only("vibmin_u32")


def vsads2(a: u32, b: u32) -> u32:
    """Sum of the absolute differences of the two signed halfwords."""
    raise _kernel_only("vsads2")


def vsads4(a: u32, b: u32) -> u32:
    """Sum of the absolute differences of the four signed bytes."""
    raise _kernel_only("vsads4")


def vsadu2(a: u32, b: u32) -> u32:
    """Sum of the absolute differences of the two unsigned halfwords."""
    raise _kernel_only("vsadu2")


def vsadu4(a: u32, b: u32) -> u32:
    """Sum of the absolute differences of the four unsigned bytes."""
    raise _kernel_only("vsadu4")


def vseteq2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` equals `b`, else 0."""
    raise _kernel_only("vseteq2")


def vseteq4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` equals `b`, else 0."""
    raise _kernel_only("vseteq4")


def vsetne2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` differs from `b`, else 0."""
    raise _kernel_only("vsetne2")


def vsetne4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` differs from `b`, else 0."""
    raise _kernel_only("vsetne4")


def vsetges2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is at least `b`, both signed, else 0."""
    raise _kernel_only("vsetges2")


def vsetges4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is at least `b`, both signed, else 0."""
    raise _kernel_only("vsetges4")


def vsetgeu2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is at least `b`, both unsigned, else 0."""
    raise _kernel_only("vsetgeu2")


def vsetgeu4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is at least `b`, both unsigned, else 0."""
    raise _kernel_only("vsetgeu4")


def vsetgts2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is greater than `b`, both signed, else 0."""
    raise _kernel_only("vsetgts2")


def vsetgts4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is greater than `b`, both signed, else 0."""
    raise _kernel_only("vsetgts4")


def vsetgtu2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is greater than `b`, both unsigned, else 0."""
    raise _kernel_only("vsetgtu2")


def vsetgtu4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is greater than `b`, both unsigned, else 0."""
    raise _kernel_only("vsetgtu4")


def vsetles2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is at most `b`, both signed, else 0."""
    raise _kernel_only("vsetles2")


def vsetles4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is at most `b`, both signed, else 0."""
    raise _kernel_only("vsetles4")


def vsetleu2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is at most `b`, both unsigned, else 0."""
    raise _kernel_only("vsetleu2")


def vsetleu4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is at most `b`, both unsigned, else 0."""
    raise _kernel_only("vsetleu4")


def vsetlts2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is less than `b`, both signed, else 0."""
    raise _kernel_only("vsetlts2")


def vsetlts4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is less than `b`, both signed, else 0."""
    raise _kernel_only("vsetlts4")


def vsetltu2(a: u32, b: u32) -> u32:
    """1 in each 16-bit lane where `a` is less than `b`, both unsigned, else 0."""
    raise _kernel_only("vsetltu2")


def vsetltu4(a: u32, b: u32) -> u32:
    """1 in each 8-bit lane where `a` is less than `b`, both unsigned, else 0."""
    raise _kernel_only("vsetltu4")


class Token:
    """An mbarrier arrival: opaque, with no arithmetic and no comparison. `mbarrier.wait` takes the one it waits on."""


class _Intrinsics:
    """A namespace of catalog intrinsics. Capture reads each call by the dotted name a kernel writes, `cache.ldca(x)`,
    so the methods here state the call forms for the checkers and refuse a call on the host."""

    def __init__(self, name: str) -> None:
        self._name = name

    def _kernel_only(self) -> NotImplementedError:
        return NotImplementedError(f"{self._name} names kernel constructs: call them inside a @kernel function")


class ScopedAtomics(_Intrinsics):
    """The atomic updates of one memory scope, `atomic_block` or `atomic_system`: each returns the element as it was
    before the update."""

    def add[S: Scalar](self, target: S, value: S | float) -> S:
        """Update `target` with `value` by the operation the call names, returning the old value."""
        raise self._kernel_only()

    sub = max = min = and_ = or_ = xor = exch = add

    def cas[S: Scalar](self, target: S, expected: S | float, value: S | float) -> S:
        """Store `value` where `target` holds `expected`, returning the old value."""
        raise self._kernel_only()

    def inc[S: Scalar](self, target: S, limit: S | float) -> S:
        """Step `target` by one, wrapping at `limit` as the instruction does, returning the old value."""
        raise self._kernel_only()

    dec = inc


class CacheHints(_Intrinsics):
    """NVIDIA's cache hints on one load or store. A hint never changes the value, and a target without the hint uses a
    plain access or refuses the call by name."""

    def ldca[S: Scalar](self, x: S) -> S:
        """Load `x` with the cache hint the call names."""
        raise self._kernel_only()

    ldcg = ldcs = ldcv = ldg = ldlu = ldca

    def stcg[S: Scalar](self, x: S, value: S | float) -> None:
        """Store `value` to `x` with the cache hint the call names."""
        raise self._kernel_only()

    stcs = stwb = stwt = stcg

    def prefetch_l1[S: Scalar](self, x: S) -> None:
        """Ask for `x` in the cache level the call names; a hint, so a target without it does nothing."""
        raise self._kernel_only()

    prefetch_l2 = prefetch_l1


class FloatPairs(_Intrinsics):
    """Two half precision lanes in one 32-bit word, `half2` (float16) or `bfloat162` (bfloat16), with arithmetic that
    rounds each lane to nearest even."""

    def pack(self, lo: f32, hi: f32) -> u32:
        """The word whose low lane is `lo` and whose high lane is `hi`, each rounded to the lane's type."""
        raise self._kernel_only()

    def low(self, x: u32) -> f32:
        """One lane of the word as an f32: the low lane, or the high lane for `high`."""
        raise self._kernel_only()

    high = low

    def abs(self, a: u32) -> u32:
        """The operation the call names, on each lane of `a`."""
        raise self._kernel_only()

    neg = abs

    def add(self, a: u32, b: u32) -> u32:
        """The operation the call names, lane by lane on `a` and `b`."""
        raise self._kernel_only()

    sub = mul = min = max = add

    def fma(self, a: u32, b: u32, c: u32) -> u32:
        """`a * b + c` on each lane, rounded once."""
        raise self._kernel_only()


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


class AsyncCopies(_Intrinsics):
    """NVIDIA's asynchronous copies from global to block-shared memory; other targets copy at once."""

    def copy[S: Scalar](self, dst: S, src: S, count: int) -> None:
        """Copy 1, 2 or 4 elements from `src` to `dst`."""
        raise self._kernel_only()

    def commit(self) -> None:
        """Commit the calling thread's group of copies."""
        raise self._kernel_only()

    def wait(self, pending: int) -> None:
        """Wait until at most `pending` groups remain, 0 through 7."""
        raise self._kernel_only()


class BulkCopies(_Intrinsics):
    """NVIDIA's bulk copies of a multiple of 16 bytes between global and block-shared memory."""

    def copy[S: Scalar](self, dst: S, src: S, nbytes: u32 | int, bar: u64) -> None:
        """Copy `nbytes` to shared memory, completing a transaction on the barrier `bar`."""
        raise self._kernel_only()

    def store[S: Scalar](self, dst: S, src: S, nbytes: u32 | int) -> None:
        """Copy `nbytes` from shared to global memory, complete before the thread goes on."""
        raise self._kernel_only()


class ClusterMemory(_Intrinsics):
    """The shared memory of another block of the cluster, by the block's rank."""

    def load[S: Scalar](self, x: S, rank: u32 | int) -> S:
        """Load `x` from the shared memory of block `rank`."""
        raise self._kernel_only()

    def store[S: Scalar](self, x: S, rank: u32 | int, value: S | float) -> None:
        """Store `value` to `x` in the shared memory of block `rank`."""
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

    def mma_scaled(
        self, d: u32, a: u64, b: u64, idesc: u32, scale_a: u32, scale_b: u32, accumulate: u32 | int, scales: int
    ) -> None:
        """Start `d (+)= (a * scale_a) @ (b * scale_b)` over tiles of narrow floats, `scales` scales a row.

        `scales` is a constant and names the kind: 1 multiplies 32 of k of codes of 8, 6 or 4 bits, an e8m0 scale a
        row (`kind::mxf8f6f4`); 2 multiplies 64 of k of e2m1 codes, an e8m0 for each 32 (`kind::mxf4`, MXFP4); 4
        multiplies the same codes with an unsigned e4m3 for each 16 (`kind::mxf4nvf4`, NVFP4). A row's 16 bytes of a
        core matrix hold its codes packed from the lowest bit at their own width, k ascending: 16 codes under
        `kind::mxf8f6f4` (6-bit codes fill 12 of the bytes and 4-bit ones 8, the rest zero) and 32 under the other
        two. `idesc` is the value of `scaled_instruction`. `scale_a` and `scale_b` address a
        word for each row of `a` and of `b` in tensor memory, put there by `store`: row `r` is lane `r % 32` of column
        `r // 32` from the address, in all 4 lane partitions, and the scales of this multiply are the bytes of that
        word from the one the descriptor names, k ascending. The other arguments are those of `mma`. One thread calls
        it."""
        raise self._kernel_only()

    def store(self, taddr: u32, word: u32) -> None:
        """Write `word` to the 32-bit column at `taddr` (lane in the bits from 16, column below), each lane of the warp
        for its own lane, and wait for the write. The whole warp passes the same address, and the 4 warps of a block
        reach the lanes `32 * (warp % 4)` and up."""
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

    def reduce_min(self, taddr: u32, columns: int) -> f32:
        """Warp-wide load returning each lane's FP32 minimum over 2 to 128 columns, a power of two."""
        raise self._kernel_only()

    def reduce_max(self, taddr: u32, columns: int) -> f32:
        """Warp-wide load returning each lane's FP32 maximum over 2 to 128 columns, a power of two."""
        raise self._kernel_only()

    def load_columns(self, taddr: u32, columns: int) -> tuple[f32, ...]:
        """Read 2 through 128 consecutive FP32 columns per lane in one power-of-two load."""
        raise self._kernel_only()

    def load_min(self, taddr: u32, columns: int) -> tuple[f32, ...]:
        """Return the lane minimum followed by the loaded FP32 columns in address order."""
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

    @staticmethod
    def scaled_instruction(
        m: int, n: int, dtype: type[Scalar], a_byte: int = 0, b_byte: int = 0, scale: type[Scalar] = e8m0
    ) -> int:
        """The `idesc` of `mma_scaled`: the descriptor of a 128 by `n` block-scaled multiply into float32.

        `dtype` is the type of the codes of both tiles and `scale` that of their scales, which together are the kind:
        16 codes to a row's 16 bytes (`T.f8e4m3fn`, `T.f8e5m2`, `T.f6e2m3`, `T.f6e3m2` or `T.f4e2m1`) with an e8m0
        scale for each 32 of k are `kind::mxf8f6f4` (`scales` 1); 32 e2m1 codes to them (`T.f4e2m1x2`) are
        `kind::mxf4` with an e8m0 for each 32 of k (2), and `kind::mxf4nvf4` with an unsigned e4m3 (`T.f8e4m3fn`) for
        each 16 (4).
        `a_byte` and `b_byte` name the byte of each scale word where the scales of this multiply start: 0 to 3 with 1
        scale, 0 or 2 with 2, and 0 with 4."""
        codes = str(from_sketch(dtype))
        return tcgen05_scaled_instruction(m, n, codes, codes, str(from_sketch(scale)), a_byte, b_byte)


atomic_block, atomic_system = ScopedAtomics("atomic_block"), ScopedAtomics("atomic_system")
cache = CacheHints("cache")
half2, bfloat162 = FloatPairs("half2"), FloatPairs("bfloat162")
mbarrier = Barriers("mbarrier")
acopy = AsyncCopies("acopy")
bulk = BulkCopies("bulk")
dsmem = ClusterMemory("dsmem")
tcgen05 = TensorMemory("tcgen05")
