"""Prints one checked kernel of the IR as an NVVM module: its parameters are the ABI's slots in `ir.slots` order, then
the launch's error buffer when the kernel can fail, the same order the backend passes its arguments in. Its block-shared
arrays are module globals, and its body is what `Statements` prints, with the failure state of `Failure`. A callable's
captured tensor is a parameter or a field of one, so it has its slots already; aliased returned arrays are refused with
the item that prints them."""

from collections.abc import Iterator

from ...compiler.admission import target_refusal
from ...compiler.contract import ReductionOrder
from ...compiler.dtypes import Kind
from ...compiler.exits import deferred_checks
from ...compiler.ir import (
    BlockBody,
    Blocked,
    Conv,
    Expr,
    Intrinsic,
    Kernel,
    ParamType,
    Reduce,
    Slot,
    TensorType,
    qualified,
    slots,
)
from ...compiler.layout import RING_NAME, SHARED_ALIGNMENT
from ...compiler.matrix import plan_products
from ...compiler.numerics import ORDER_SENSITIVE_REDUCTIONS, expressions
from ...compiler.validity import children, masked_tiles
from ...errors import Span, TargetError
from ...facts.targets import Target
from .argument_block import split
from .collectives import BLOCK_COUNT, BLOCK_VOTES, block_warps
from .dialect import CONSTANT_SPACE, DEVICE_SPACE, Dialect, dialect_for, named_for
from .distribute import TREE_DTYPES, distributed_vars
from .failure import Failure, buffer_parameter, masked_raise_frames
from .function import Function
from .llvm_type import TARGET, ScalarType
from .memory import GLOBAL_SPACE, Memory
from .module import Module
from .names import llvm_name
from .parameter import AirArgument, Parameter
from .pointer import Pointer
from .printing import lines_parameter, prints
from .reduce_tree import PARTIAL, PARTIAL_COUNT, LaneTree, on_tree
from .statements import Statements
from .synchronization import GRID_PARAMETER

CAPTURES_OPEN = (
    "the NVVM printer has no launch slot for a tensor that a callable captures outside the kernel's parameters"
)
ALIAS_OPEN = "the NVVM printer prints returned arrays with aliases in a later item (#nvvm-memory)"
# A `Const` scalar keeps its launch field, packed as the launch record packs it ("q" and "d"), though its body reads the
# value folded at capture.
PY_PARAMETER = {Kind.PY_INT: "i64", Kind.PY_FLOAT: "double"}
# The Metal type each LLVM scalar is reported as, and the bytes it occupies in a constant buffer.
METAL_TYPE = {
    "i1": "bool",
    "i8": "char",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "half": "half",
    "bfloat": "bfloat",  # Metal 3.1 and later; the toolchain check below names the first form it rejects
    "float": "float",
    "double": "double",
    "<4 x i8>": "char4",
    "<2 x i16>": "short2",
    "<2 x i32>": "int2",  # a fraction: its numerator, then its denominator
    "<2 x i64>": "long2",
    "<2 x i8>": "char2",  # a complex value: its real part, then its imaginary part
    "<2 x half>": "half2",
    "<2 x float>": "float2",
}
STORED_BYTES = {
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "half": 2,
    "float": 4,
    "double": 8,
    "<2 x i16>": 4,
    "<4 x i8>": 4,
}


def _uses_lane_tree(kernel: Kernel) -> bool:
    """Whether a reduction of the kernel is printed over the lane tree, which needs the block's partials arrays."""
    return any(on_tree(found) for found in expressions(kernel))


def _counts_blocks(kernel: Kernel) -> bool:
    """Whether the kernel votes over a block's predicates, which a target without a counting barrier takes from
    slots."""
    return any(isinstance(found, Intrinsic) and found.name in BLOCK_VOTES for found in expressions(kernel))


def _nested(found: Expr) -> Iterator[Expr]:
    """`found` and every expression nested in it, none of them a block map's body, which `children` does not visit."""
    yield found
    for child in children(found):
        yield from _nested(child)


def _summed(found: Expr) -> str | None:
    """What a float sum, product or mean of `found` is named as, or None. A block map counts when its body sums, since
    `expressions` does not enter a body. Every other float block template counts too, but a maximum or minimum never."""
    match found:
        case Reduce(op=op, acc=acc) if acc.kind is Kind.FLOAT and op in ORDER_SENSITIVE_REDUCTIONS:
            return str(op)
        case Blocked(template="map", dtype=dtype, body=BlockBody(expr=body)) if dtype.kind is Kind.FLOAT:
            return "`map` block" if any(_summed(inner) is not None for inner in _nested(body)) else None
        case Blocked(template=template, dtype=dtype) if dtype.kind is Kind.FLOAT and template not in ("max", "min"):
            return f"`{template}` block"
        case Conv(dtype=dtype) if dtype.kind is Kind.FLOAT:
            return "`conv` block"
    return None


def _printed(order: ReductionOrder, found: Expr) -> bool:
    """Whether the printer sums `found` under `order`: over the lane tree for a pinned float16, bfloat16 or float32 sum,
    and in index order for a pinned block map. A canonical sum is never printed yet."""
    if order is not ReductionOrder.PINNED:
        return False
    if isinstance(found, Blocked) and found.body is not None:
        return True
    return found.dtype in TREE_DTYPES and on_tree(found)


class KernelPrinter:
    """Prints checked kernels as NVVM modules."""

    @classmethod
    def module(cls, kernel: Kernel, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
        """The module of `kernel`, with each refusal of the shared printer named for the dialect of its target."""
        try:
            return cls._module(kernel, lanes, lineinfo=lineinfo, debug=debug)
        except TargetError as error:
            raise named_for(dialect_for(Target.of(kernel.arch)), error) from error

    @classmethod
    def _module(cls, kernel: Kernel, lanes: int, *, lineinfo: bool = False, debug: bool = False) -> Module:
        """The module whose one kernel is `kernel`, launched with `lanes` threads per block. The order of a float
        reduction's lane tree depends on `lanes`, so the printed text does too. `lineinfo` adds the line tables of the
        kernel's source file, which the cuda-python backend always asks for; without it the text carries no debug
        metadata. `debug` adds the variable records of the named scalars on top. A breakpoint is a trap either way."""
        cls._refuse_open_parts(kernel)
        cls._refuse_unavailable(kernel)
        module = Module(kernel.arch)
        module.block(lanes)
        if lineinfo or debug:
            module.line_tables(kernel.span.file, debug=debug)
        for ref in kernel.shared:
            dtype = Memory.element(ref, kernel.span)
            align = SHARED_ALIGNMENT if ref.path[-1].startswith(RING_NAME) else dtype.storage_bytes
            module.shared(Memory.symbol(ref), ScalarType.of(dtype, kernel.span), ref.extent, align, dtype.storage_bytes)
        if _uses_lane_tree(kernel) and (warps := LaneTree(lanes, module.dialect.target.reduction_warp).warps) > 1:
            module.shared(PARTIAL, "float", warps, 4, 4)
            module.shared(PARTIAL_COUNT, "i32", warps, 4, 4)
        if not module.dialect.counting_barrier and _counts_blocks(kernel):
            module.shared(BLOCK_COUNT, "i32", block_warps(lanes, module.dialect.target.warp_size), 4, 4)
        dialect = module.dialect
        if dialect.grid_loops:
            cls._refuse_host(kernel, dialect)
        parameters = tuple(p for name, kind in kernel.abi for p in cls._parameters(name, kind, kernel, dialect))
        if kernel.errors is not None:
            parameters += (buffer_parameter(dialect),)
        if dialect.typed and prints(kernel):
            parameters += (lines_parameter(dialect),)
        if kernel.cooperative:
            if dialect.typed:
                raise dialect.refuse(
                    f"the cooperative kernel {kernel.name}",
                    "a grid barrier needs NVIDIA's cooperative launch, which Metal has no spelling for",
                    "launch the kernel without a grid barrier, or on an NVIDIA device",
                    span=kernel.span,
                )
            parameters += (GRID_PARAMETER,)
        parameters, block = split(parameters, dialect)
        function = module.function(kernel.name, parameters, kernel.span, block)
        if debug:
            cls._name_scalars(function, kernel)
        failure = (
            None
            if kernel.errors is None
            else Failure(
                function,
                kernel.errors.slots,
                deferred_checks(kernel),
                masked_raise_frames(kernel, lanes, dialect.shared_arguments),
            )
        )
        if failure is not None:
            module.report(failure.record)
        classes = None if kernel.errors is None else kernel.errors.classes
        distributed = distributed_vars(kernel.body, lanes, dialect.shared_arguments)
        target = Target.of(kernel.arch)
        products = plan_products(
            kernel.body,
            lanes=lanes,
            order=kernel.contract.reduction_order,
            budget=target.shared_bytes - module.arrays.total,
            distributed=distributed,
            matrix_dtypes=dialect.matrix_dtypes(),
            matrix_fragments=dialect.matrix_fragments,
            fragment_tile=dialect.simdgroup_matrix,
        )
        for what, route, why in products.decisions:
            module.decide(what, route, why)
        Statements(
            function,
            failure,
            lanes,
            target,
            classes,
            module.arrays,
            distributed,
            masked_tiles(kernel),
            products=products,
        ).run(kernel.body)
        if failure is not None:
            failure.finish()
        return module

    @staticmethod
    def _refuse_host(kernel: Kernel, dialect: Dialect) -> None:
        """The parts of a kernel the host dialect does not print yet: a grid barrier has no cooperative launch, and a
        device print has no sink. Each is refused by name, before any text."""
        if kernel.cooperative:
            raise dialect.refuse(
                f"the cooperative kernel {kernel.name}",
                "a grid barrier needs a cooperative launch, which the CPU backend does not make",
                "launch the kernel without a grid barrier, or on a GPU",
                span=kernel.span,
            )
        if prints(kernel):
            raise dialect.refuse(
                f"the device print in {kernel.name}",
                "the CPU backend has no print sink yet, so printed lines would not reach the host",
                "remove the print, or launch the kernel on a GPU",
                span=kernel.span,
            )

    @classmethod
    def _name_scalars(cls, function: Function, kernel: Kernel) -> None:
        """Gives each scalar parameter a stack slot that its variable record names, numbered as the parameters are."""
        flat = [slot for name, kind in kernel.abi for slot in slots(name, kind)]
        for index, slot in enumerate(flat, start=1):
            if slot.role == "scalar":
                function.argument(slot.name, cls._llvm(slot, kernel), slot.dtype, index, kernel.span)

    @classmethod
    def _parameters(cls, name: str, kind: ParamType, kernel: Kernel, dialect: Dialect) -> tuple[Parameter, ...]:
        """A scalar is one parameter. A tensor is its pointer, then its extents, strides and offset, in the ABI's
        order. A struct's runtime fields are its parameters in declaration order, each a parameter of its own shape, and
        a struct of `Const` fields only is folded at capture and has no launch field."""
        if not dialect.typed:
            return tuple(
                Parameter(
                    type=cls._llvm(slot, kernel),
                    name=slot.name,
                    attributes=cls._access(slot, kernel),
                    folded=cls._dense_stride(slot, kernel),
                )
                for slot in slots(name, kind)
            )
        return tuple(cls._air_parameter(slot, kernel, dialect) for slot in slots(name, kind))

    @staticmethod
    def _access(slot: Slot, kernel: Kernel) -> str:
        """The LLVM attributes of a launch tensor's pointer: `noalias` when the kernel writes it, `readonly` when
        it does not, and `nocapture` always, since a kernel stores no pointer. The launch refuses two arguments that
        overlap
        when one is written, so a written pointer reaches no memory that another argument reaches. A struct's field
        pointers
        carry no attribute: their written paths name the struct, not the slot."""
        tensors = {name for name, kind in kernel.abi if isinstance(kind, TensorType)}
        if slot.role != "ptr" or slot.name not in tensors:
            return ""
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        return " noalias nocapture" if slot.name in written else " readonly nocapture"

    @classmethod
    def _air_parameter(cls, slot: Slot, kernel: Kernel, dialect: Dialect) -> Parameter:
        """An AIR argument. A tensor's pointer is a device buffer, read and written in place. Every other scalar is
        described as a constant buffer of its own size, which `argument_block.split` makes an entry of the block."""
        if slot.role == "ptr":
            below_a_byte = slot.dtype.is_int and slot.dtype.bits < 8  # a flag or a sub-byte integer: one byte
            element = "i8" if below_a_byte else ScalarType.of(slot.dtype.widened, kernel.span)
            type_name = cls._metal_type(element, dialect, kernel.span)
            air = AirArgument(type_name=type_name, space=DEVICE_SPACE, access="air.read_write")
            return Parameter(
                type=dialect.pointer(DEVICE_SPACE), name=slot.name, air=air, attributes=cls._access(slot, kernel)
            )
        scalar = cls._llvm(slot, kernel)
        if scalar == "i1":
            raise dialect.refuse(
                f"the u1 argument {slot.name}",
                "a u1 scalar is a one-byte constant buffer, and the AIR printer does not load bytes as u1 yet",
                "pass the flag as an int, or launch on an NVIDIA device",
                span=kernel.span,
            )
        air = AirArgument(
            type_name=cls._metal_type(scalar, dialect, kernel.span),
            space=CONSTANT_SPACE,
            access="air.read",
            buffer_size=STORED_BYTES[scalar],
            scalar=scalar,
        )
        folded = cls._dense_stride(slot, kernel)
        return Parameter(type=dialect.pointer(CONSTANT_SPACE), name=slot.name, air=air, folded=folded)

    @staticmethod
    def _dense_stride(slot: Slot, kernel: Kernel) -> str:
        """The instruction that gives the stride of an axis of a dense row-major tensor, empty for any other slot.

        Such a tensor's last stride is one and each other stride is the next stride times the next extent, so an
        element's address needs no stride read at run time, which the device's compiler then folds into the index."""
        tensor, marker, axis = slot.name.rpartition("_s")
        ranks = {name: kind.rank for name, kind in kernel.abi if isinstance(kind, TensorType)}
        if slot.role != "stride" or not marker or tensor not in kernel.dense or tensor not in ranks:
            return ""
        following = int(axis) + 1
        if following == ranks[tensor]:
            return "add i64 0, 1"
        return f"mul i64 %{llvm_name(f'{tensor}_s{following}')}, %{llvm_name(f'{tensor}_n{following}')}"

    @staticmethod
    def _metal_type(llvm: str, dialect: Dialect, span: Span | None) -> str:
        """The Metal type name of an LLVM scalar or vector, refused by name where Metal has none for it."""
        if llvm not in METAL_TYPE:
            raise dialect.refuse(
                f"an argument of type {llvm}",
                "the AIR printer has no Metal type name for this element type",
                "pass the lanes as separate scalars, or launch on an NVIDIA device",
                span=span,
            )
        return METAL_TYPE[llvm]

    @staticmethod
    def _llvm(slot: Slot, kernel: Kernel) -> str:
        if slot.role == "ptr":
            return Pointer.of(GLOBAL_SPACE)
        if (
            slot.dtype.kind is Kind.PACKED
        ):  # a packed scalar is passed as its 32-bit word, which its lanes are read from
            return "i32"
        if slot.dtype.kind in PY_PARAMETER:
            return PY_PARAMETER[slot.dtype.kind]
        return ScalarType.of(slot.dtype, kernel.span)

    @staticmethod
    def _refuse_unavailable(kernel: Kernel) -> None:
        """The instructions and features the kernel's architecture lacks, refused as admission refuses them. Capture and
        every backend check them first; a kernel built for an older architecture reaches the printer unchecked, and
        libNVVM aborts the process on an instruction its target cannot select."""
        if (refusal := target_refusal(kernel, Target.of(kernel.arch))) is not None:
            raise refusal.error()

    @staticmethod
    def _refuse_open_parts(kernel: Kernel) -> None:
        roots = {name for name, _ in kernel.abi}
        for capture in kernel.captures:
            if capture.path[0] not in roots:
                raise TargetError(
                    f"the tensor {qualified(capture.path)} that a callable captures",
                    TARGET,
                    CAPTURES_OPEN,
                    "pass the tensor as a kernel argument instead of capturing it in the callable",
                    span=kernel.span,
                )
        if any(handle.aliases for handle in kernel.outputs):
            raise TargetError(
                f"the kernel {kernel.name}",
                TARGET,
                ALIAS_OPEN,
                "return a new array, such as empty_like or a copy, instead of one the kernel aliases",
                span=kernel.span,
            )
        KernelPrinter._refuse_pinned_order(kernel)

    @staticmethod
    def _refuse_pinned_order(kernel: Kernel) -> None:
        """A float sum, product or mean under a canonical order sums in the canonical tree, which the printer does not
        print yet. Under a pinned order the printer prints the lane tree for float16, bfloat16 and float32 sums, and
        each block map's body in index order. Any other float sum is refused by name rather than summed in another
        order."""
        if kernel.contract.reduction_order is ReductionOrder.ROUTINE:
            return
        for found in expressions(kernel):
            summed = _summed(found)
            if summed is not None and not _printed(kernel.contract.reduction_order, found):
                reason = (
                    f"{summed} of {found.dtype} sums in the {kernel.contract.reduction_order} order, not printed yet"
                )
                raise TargetError(
                    f"{summed} of {found.dtype} under reproducibility={kernel.contract.reproducibility}",
                    TARGET,
                    reason,
                    "request reproducibility=native",
                    span=found.span,
                )
