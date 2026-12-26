import warnings
from typing import TypeGuard

from ..._devices.access import require_stream_owner
from ...compiler.resolve import OperationRequirement
from ...errors import PerformanceWarning, TargetError
from ...facts.targets import Apple, Target
from ...frontend.memory import Matrix, Tensor, Vector
from ...runtime.api import Device, Stream, current_stream, place
from ...tracing import PACKAGE
from ...types.numbers.floating import FloatingPoint, f16, f32, f64, fp, name_of, product_type
from ..candidates import EIGHT, NARROW, Compute, Epilogue, Op, Problem, ProductOptions
from . import kernels


def _refuse_precision(problem: Problem, target: Target) -> None:
    """Refuse, by name, an emulated precision the target or the operands do not run.

    FP64 emulation is cuBLASLt's fixed-point scheme, on NVIDIA Ampere (sm_80) and newer, and a mantissa count is
    read by an emulated float64 multiply alone."""
    emulated_f64 = problem.precision is Compute.EMULATED and problem.dtypes == (f64, f64, f64)
    if emulated_f64 and not target.fp64_emulation:
        raise TargetError(
            "matmul precision=emulated",
            target.arch,
            "FP64 emulation needs an NVIDIA tensor-core device (Ampere, sm_80, or newer)",
            'use precision="exact" for native float64, or run this multiply on an NVIDIA Ampere-or-newer device',
        )
    if problem.options.mantissa_bits and not emulated_f64:
        raise TargetError(
            f"matmul mantissa_bits={problem.options.mantissa_bits}",
            target.arch,
            f"mantissa_bits sets the bit count of FP64 emulation, and precision={problem.precision} on "
            f"{'/'.join(name_of(d) for d in problem.dtypes)} does not run it",
            'set precision="emulated" with float64 operands, or leave mantissa_bits at 0',
        )


def call_device(*arguments: Tensor | Vector | None) -> Device:
    """The device a library call runs on: the one its device tensors live on.

    Tensors on several devices are refused by name (`place` names them), and the default device takes a call with
    no device tensor."""
    return place(tuple(argument for argument in arguments if argument is not None))


def call_place(*arguments: Tensor | Vector | None) -> tuple[Device, Stream]:
    """The device a library call runs on and the stream it queues on, which that device owns."""
    device = call_device(*arguments)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    return device, stream


def matmul_problem(
    a: Matrix,
    b: Matrix,
    dtypes: tuple[type[FloatingPoint], type[FloatingPoint], type[FloatingPoint]],
    target: Target,
    *,
    precision: Compute = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    options: ProductOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Problem:
    """The product of `a` and `b` as a problem, read and held in `dtypes`: two operands, then the result."""
    problem = Problem(
        Op.MATMUL,
        dtypes,
        (a.shape[0], b.shape[1], a.shape[1]),
        options or ProductOptions.of(target, precision),
        epilogue,
        precision=precision,
        requirement=requirement,
    )
    _refuse_precision(problem, target)
    return problem


def operand(x: Matrix, device: Device) -> Matrix:
    """`x` as a product reads it: widened into a new f16 matrix on the device where `widened` says so."""
    if not widened(x.dtype, device.target):
        return x
    rows, columns = x.shape
    warnings.warn(
        f"matmul widens {rows * columns} {name_of(x.dtype)} elements into a new f16 matrix of {2 * rows * columns} "
        f"bytes: no library and no matrix unit on {device.target.arch} multiplies one as it is stored",
        PerformanceWarning,
        skip_file_prefixes=(PACKAGE,),
    )
    wide = device._empty(f16, rows, columns)
    with device:
        kernels.widened(x, wide)
    return wide


def plane(x: Tensor) -> TypeGuard[Matrix]:
    """Whether a tensor is one matrix; with more axes it is a stack of them."""
    return len(x.shape) == 2


def read_types(a: Matrix, b: Matrix, target: Target) -> tuple[type[fp], type[fp], type[fp]]:
    """The types a product of `a` and `b` reads its operands in and holds its result in.

    A widened operand is read as f16, and the product is then held in f32."""
    left, right = (f16 if widened(x.dtype, target) else x.dtype for x in (a, b))
    held = product_type(a.dtype, b.dtype) if (left, right) == (a.dtype, b.dtype) else f32
    return left, right, held


def refuse_bias(bias: Vector | None, out: Matrix) -> None:
    """Refuse a bias of another type than the product's output, which every body adds it in."""
    if bias is not None and bias.dtype != out.dtype:
        raise TypeError(
            f"matmul's bias is {bias.dtype} and its output {out.dtype}: a bias takes the output's type, so convert the "
            f"bias to {out.dtype}"
        )


def widened(dtype: type[FloatingPoint], target: Target) -> bool:
    """Whether a product on `target` reads an operand of `dtype` after widening it.

    No library and no matrix unit multiplies an element of fewer than 8 bits, nor of 8 bits on an Apple GPU, and each
    value of one is exact in f16."""
    return dtype in NARROW or (isinstance(target, Apple) and dtype in EIGHT)
