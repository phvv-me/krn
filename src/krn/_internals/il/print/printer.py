"""Prints a legal kernel of the IL as an LLVM module for the dialect of its target.

The legal stage states every node as the target spells it, so the printer only spells: a scalar operation is the
instruction `Scalars` prints for it today, a vendor node is the call its spelling names, and a region is basic blocks.
A `for` or `while` keeps its carried values as phis of its head block, and an `if` that yields joins its arms by a phi,
so no value lives in a stack slot. An operation body is printed once as an internal function that LLVM inlines.
"""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace

from ....compiler.dtypes import F32, I32, I64, PY_INT, Dtype, Kind, denominator_of, part_of
from ....compiler.ir import Fn
from ....compiler.layout import SHARED_ALIGNMENT
from ....compiler.narrow import is_narrow
from ....errors import Span, TargetError
from ...nvvm.collectives import NO_LOWERING as COLLECTIVE_REFUSED
from ...nvvm.coordinates import NO_LOWERING as COORDINATE_REFUSED
from ...nvvm.dialect import Dialect
from ...nvvm.failure import RETURN
from ...nvvm.function import SCALAR_BYTES
from ...nvvm.literal import Literal
from ...nvvm.llvm_type import ScalarType
from ...nvvm.math_functions import NO_LOWERING as MATH_REFUSED
from ...nvvm.names import llvm_name
from ...nvvm.parameter import Parameter
from ...nvvm.scalars import NODE_OPEN, SHIFTS
from ...nvvm.statements import COUNTER_TYPE, LOOP_COMPARE
from ..context import Refusal
from ..ops import (
    AllocLocal,
    AllocShared,
    Atomic,
    Axis,
    Barrier,
    BarrierScope,
    Binary,
    Call,
    Cast,
    CastKind,
    Condition,
    Const,
    Extract,
    FieldKind,
    For,
    FragZero,
    If,
    Index,
    IndexKind,
    Insert,
    Intrinsic,
    Load,
    Math,
    Op,
    Pack,
    PtrAdd,
    Raise,
    Return,
    Select,
    Store,
    Unary,
    VendorOp,
    While,
    Yield,
)
from ..regions import Function, Inline, Kernel, Region
from ..types import FactType, Level, PtrType, VecType, element
from ..values import Value
from .access import Access, stored
from .failure import LaneFailure, is_element_raise, trip_count
from .function import SsaFunction
from .liveness import barriers_in, crossing
from .llvm import Types
from .module import IlModule
from .operand import Operand, build, element_of, lanes
from .scalars import ELEMENT_PREFIXES, LegalScalars
from .spellings import SPELLINGS

# the sreg register and axis name of each launch coordinate; the other index kinds are the scalar printer's names
REGISTERS = {
    IndexKind.BLOCK_ID: "ctaid",
    IndexKind.BLOCK_DIM: "ntid",
    IndexKind.THREAD_ID: "tid",
    IndexKind.GRID_DIM: "nctaid",
}
RANKS = {
    IndexKind.LANE_ID: "warp.lane",
    IndexKind.GROUP_ID: "warp.index",
    IndexKind.THREAD_RANK: "block.thread_rank",
    IndexKind.BLOCK_RANK: "grid.block_rank",
}
INLINE = {Inline.AUTO: "alwaysinline", Inline.ALWAYS: "alwaysinline", Inline.NEVER: "noinline"}
# the reasons today's printer gives for a name or node it has no spelling for: not a kernel the target refuses
NO_SPELLING = (COORDINATE_REFUSED, MATH_REFUSED, COLLECTIVE_REFUSED, NODE_OPEN)
# The planned operations this printer spells itself: the rest of the legal stage is vendor nodes. A barrier is direct at
# block scope only; a group barrier is a vendor node (or nothing) by a legalization row.
DIRECT = frozenset(
    {Const, Unary, Binary, Math, Select, Cast, Pack, Extract, Insert, Index, Load, Store, PtrAdd}
    | {AllocShared, AllocLocal, Atomic}
    | {Barrier, FragZero, Call, Intrinsic, For, If, While, Yield, Condition, Return, Raise}
)


class Printer:
    """Prints the operations of one IL function into one LLVM function, holding each value's printed operand."""

    def __init__(
        self,
        module: IlModule,
        function: SsaFunction,
        kernel: Kernel,
        lanes_: int,
        types: Types,
        root: SsaFunction,
        owner: Function | None = None,
        failure: LaneFailure | None = None,
    ) -> None:
        self.module, self.f, self.kernel, self.types, self.root = module, function, kernel, types, root
        self.owner = owner  # the IL function being printed, None for the kernel itself
        self.failure = failure  # the kernel's failure state when it can fail: a body never has one
        self.scalars = LegalScalars(function, module.target, lanes_, module.arrays)
        self.access = Access(function)
        self.lanes = lanes_
        self.default_span = kernel.origin.span if kernel.origin is not None else None  # for a value that has none
        self.env: dict[Value, Operand] = {}
        self.constants: dict[Value, int | float | bool | str] = {}  # the values a `Const` defines, for steps and counts
        self.slots: dict[Value, str] = {}  # the frame slot of each value that lives across a block barrier
        # a thread that suspends at a barrier (the host's) keeps what a barrier separates from its use in its frame
        self.crossing = crossing(kernel.body) if owner is None and function.dialect.grid_loops else frozenset()

    @property
    def dialect(self) -> Dialect:
        return self.f.dialect

    def bind(self, value: Value, text: str) -> Operand:
        """Binds `value` to the printed `text` of its type."""
        match value.type:
            case Dtype() | VecType() | PtrType():
                dtype = element(value.type)
            case _:
                dtype = None
        space = self.types.space(value.type.space) if isinstance(value.type, PtrType) else None
        return self.define(value, Operand(text, self.types.of(value.type), dtype, space))

    def define(self, value: Value, operand: Operand) -> Operand:
        """Holds `operand` as the printed form of `value`. A value that lives across a block barrier is stored in a slot
        of the thread's frame as it is defined, and every read of it loads the slot."""
        self.env[value] = operand
        if value in self.crossing:
            slot, pointer = f"krn.v{value.id}", operand.is_pointer
            self.f.local(slot, "i64" if pointer else operand.type)
            held = self.f.compute(f"ptrtoint {operand.type} {operand.text} to i64") if pointer else operand.text
            self.f.store(slot, held)
            self.slots[value] = slot
        return operand

    def get(self, value: Value) -> Operand:
        """The printed form of `value`: its operand, or a load of its slot where it lives across a barrier."""
        operand = self.env[value]
        if (slot := self.slots.get(value)) is None:
            return operand
        loaded = self.f.load(slot)
        if operand.is_pointer:
            loaded = self.f.compute(f"inttoptr i64 {loaded} to {operand.type}")
        return replace(operand, text=loaded)

    def region(self, region: Region) -> Op | None:
        """Prints the operations of `region` and returns its terminator, which the construct that owns it reads."""
        for op in region.ops:
            if op.ends_region:
                return op
            with self.f.located(op.span) if op.span is not None else nullcontext():
                self.op(op)
        return None

    def values(self, values: tuple[Value, ...]) -> tuple[Operand, ...]:
        return tuple(self.get(v) for v in values)

    def op(self, op: Op) -> None:
        match op:
            case Const():
                self._const(op)
            case Binary():
                self._binary(op)
            case Unary():
                self._unary(op)
            case Math():
                self._math(op)
            case Select():
                self._select(op)
            case Cast():
                self._cast(op)
            case Pack(values=values):
                self.bind(
                    op.results[0],
                    build(
                        self.f,
                        element_of(self.types.of(op.results[0].type)),
                        tuple(o.text for o in self.values(values)),
                    ),
                )
            case Extract(x=x, lane=lane):
                operand = self.get(x)
                self.bind(op.results[0], self.f.compute(f"extractelement {operand.type} {operand.text}, i32 {lane}"))
            case Insert(x=x, value=value, lane=lane):
                operand, scalar = self.get(x), self.get(value)
                self.bind(
                    op.results[0],
                    self.f.compute(
                        f"insertelement {operand.type} {operand.text}, {scalar.type} {scalar.text}, i32 {lane}"
                    ),
                )
            case Index():
                self._index(op)
            case Load():
                self._load(op)
            case Store():
                self._store(op)
            case PtrAdd():
                self._ptr_add(op)
            case Atomic():
                self._atomic(op)
            case AllocShared():
                self._alloc_shared(op)
            case AllocLocal():
                self._alloc_local(op)
            case Barrier():
                self._barrier(op)
            case FragZero():
                self.bind(op.results[0], "zeroinitializer")
            case Raise():  # a deferred one: the region goes on, and the lane's later effects are held back
                self.fail(op)
            case Call():
                self._call(op)
            case Intrinsic():
                self._intrinsic(op)
            case For():
                self._for(op)
            case If():
                self._if(op)
            case While():
                self._while(op)
            case VendorOp():
                self._vendor(op)
            case _:
                raise Refusal(type(op).__name__, "the printer has no spelling for this operation yet", op.span)

    # scalars, element by element: a vector operation applies the scalar one to each lane, as LLVM would select it

    def _each(self, result: Value, operands: tuple[Operand, ...], emit: Callable[..., str]) -> None:
        """Binds `result` to `emit` of the operands, or of each lane of them when the result is a vector. A scalar
        operand beside a vector is every lane's."""
        kind = result.type
        if not isinstance(kind, VecType):
            self.bind(result, emit(*(o.text for o in operands)))
            return
        split = [lanes(self.f, o) for o in operands]
        values = tuple(emit(*(s[i] if len(s) > 1 else s[0] for s in split)) for i in range(kind.n))
        self.bind(result, build(self.f, ScalarType.of(kind.dtype), values))

    def _const(self, op: Const) -> None:
        result = op.results[0]
        self.constants[result] = op.value
        if isinstance(result.type, FactType):
            return
        dtype = result.type
        if not isinstance(dtype, Dtype) or isinstance(op.value, str):
            raise Refusal("const", f"a constant of type {dtype} has no literal", op.span)
        if is_narrow(dtype):  # a narrow float is a code: the float32 of its value, converted as the scalar printer does
            self.bind(result, self.scalars.convert(F32, dtype, self.scalars.narrow.constant(float(op.value)), op.span))
            return
        self.bind(result, Literal.of(op.value, dtype, op.span))

    def _unified(self, operands: tuple[Operand, ...], span: Span | None) -> tuple[Operand, ...]:
        """The operands of one operation as values of one type: a scalar of exactly the part type of a complex or
        rational operand beside it is that value, with a zero imaginary part or a denominator of one."""
        wide = next((o.dtype for o in operands if o.dtype.part is not None), None)
        if wide is None:
            return operands
        part = part_of(wide)
        return tuple(
            Operand(self._convert(o.dtype, wide, o.text, span), ScalarType.of(wide), wide) if o.dtype == part else o
            for o in operands
        )

    def _convert(self, source: Dtype, target: Dtype, text: str, span: Span | None) -> str:
        """The conversion of the scalar printer, which also takes a complex or rational `target`: a real or an integer
        becomes the value with a zero imaginary part or a denominator of one, and a pair of another width converts part
        by part (a fraction's denominator is unsigned)."""
        if target.part is None or source == target:
            return self.scalars.convert(source, target, text, span)
        pair, to = self.scalars.complex, part_of(target)
        if source.part is None:
            pad = Literal.of(1 if target.kind is Kind.RATIONAL else 0, to, span)
            return pair.joined(target, self.scalars.convert(source, to, text, span), pad, span)
        if source.kind is not target.kind:
            raise Refusal(f"{source} to {target}", "a complex value and a fraction do not convert to each other", span)
        real, imaginary = pair.parts(source, text, span)
        first = self.scalars.convert(part_of(source), to, real, span)
        if target.kind is Kind.RATIONAL:
            imaginary = self.scalars.convert(denominator_of(source), denominator_of(target), imaginary, span)
        else:
            imaginary = self.scalars.convert(part_of(source), to, imaginary, span)
        return pair.joined(target, first, imaginary, span)

    def _binary(self, op: Binary) -> None:
        lhs, rhs = self._unified(self.values((op.lhs, op.rhs)), op.span)
        count = rhs.dtype
        dtype = I64 if lhs.dtype == PY_INT else lhs.dtype
        constant = self.constants.get(op.rhs)

        def emit(left: str, right: str) -> str:
            if op.op in SHIFTS and isinstance(constant, int) and 0 <= constant < dtype.bits:
                return self.scalars.constant_shift(op.op, dtype, left, constant, op.span)
            return self.scalars.binary(op.op, dtype, left, right, op.span, count)

        self._each(op.results[0], (lhs, rhs), emit)

    def _unary(self, op: Unary) -> None:
        (x,) = self.values((op.x,))
        self._each(op.results[0], (x,), lambda text: self.scalars.unary(op.op, x.dtype, text, op.span))

    def _math(self, op: Math) -> None:
        values = self.values(op.args)
        # a complex value is built from two parts: an argument a literal made a complex value gives its real part
        arguments = (
            tuple(self._real(a, op.span) for a in values) if op.fn is Fn.COMPLEX else self._unified(values, op.span)
        )
        dtype = element(op.results[0].type)  # the scalar printer reads the type of the result: a complex of two parts
        self._each(op.results[0], arguments, lambda *texts: self.scalars.math(op.fn, dtype, texts, op.span))

    def _real(self, operand: Operand, span: Span | None) -> Operand:
        """The real part of a complex operand, or the operand itself when it is not one."""
        if operand.dtype.part is None:
            return operand
        part = part_of(operand.dtype)
        return Operand(self.scalars.complex.part(operand.dtype, operand.text, 0, span), ScalarType.of(part), part)

    def _select(self, op: Select) -> None:
        cond, then, other = self._unified(self.values((op.cond, op.then, op.other)), op.span)
        self._each(
            op.results[0], (cond, then, other), lambda c, t, o: self.scalars.select(then.dtype, c, t, o, op.span)
        )

    def _cast(self, op: Cast) -> None:
        (source,) = self.values((op.x,))
        target = element(op.results[0].type)
        convert = {
            CastKind.CONVERT: self._convert,
            CastKind.WRAP: self.scalars.truncate,
            CastKind.BITCAST: self.scalars.bitcast,
        }[op.kind]
        self._each(op.results[0], (source,), lambda text: convert(source.dtype, target, text, op.span))

    def _index(self, op: Index) -> None:
        if op.kind in REGISTERS:
            text = self.dialect.sreg(self.f, REGISTERS[op.kind], Axis(op.axis).value)
        else:
            text = self.scalars.coordinates.value(RANKS[op.kind], op.span)
        result = op.results[0].type
        if isinstance(result, Dtype) and result != I32:
            text = self.scalars.convert(I32, result, text, op.span)
        self.bind(op.results[0], text)

    # memory

    def _i64(self, value: Value, span: Span | None) -> str:
        """An element index as an `i64` operand: a constant as its number, anything else extended by its signedness."""
        if isinstance(constant := self.constants.get(value), int):
            return str(constant)
        operand = self.get(value)
        source = I64 if operand.dtype == PY_INT else operand.dtype
        return self.scalars.convert(source, I64, operand.text, span)

    def _width(self, value: Value) -> int:
        return value.type.n if isinstance(value.type, VecType) else 1

    def _alignment(self, op: Load | Store) -> int | None:
        return next((int(v) for k, v in op.attrs if k == "align"), None)

    def _address(self, ptr: Operand, index: Value, dtype: Dtype, count: int, span: Span | None) -> str:
        return self.access.address(ptr.space or 0, dtype, ptr.text, self._i64(index, span), count, span)

    def _load(self, op: Load) -> None:
        (ptr,) = self.values((op.ptr,))
        result = op.results[0]
        count = self._width(result)

        def load() -> str:
            pointer = self._address(ptr, op.index, ptr.dtype, count, op.span)
            return self.access.load(pointer, ptr.dtype, count, self._alignment(op), op.span)

        if self.failure is None:
            self.bind(result, load())
            return
        zero = "zeroinitializer" if count > 1 else Literal.of(0, ptr.dtype, op.span)  # a failed lane reads nothing
        self.bind(result, self.failure.value_unless_failed(self.types.of(result.type), zero, load))

    def _store(self, op: Store) -> None:
        ptr, value = self.values((op.ptr, op.value))
        count = self._width(op.value)

        def store() -> None:
            pointer = self._address(ptr, op.index, ptr.dtype, count, op.span)
            self.access.store(pointer, value.text, ptr.dtype, count, self._alignment(op), op.span)

        if self.failure is None:
            store()
        else:
            self.failure.skip_if_failed(store)

    def _ptr_add(self, op: PtrAdd) -> None:
        (ptr,) = self.values((op.ptr,))
        if ptr.dtype.sub_byte:
            raise self.dialect.refuse(
                f"a pointer offset over {ptr.dtype} elements",
                "sub-byte elements share their bytes, so an element has no address of its own",
                "address the tensor as i8 or wider",
                span=op.span,
            )
        offset = self._i64(op.offset, op.span)
        nbytes = ptr.dtype.storage_bytes
        bytes_ = (
            str(int(offset) * nbytes) if offset.lstrip("-").isdigit() else self.f.compute(f"mul i64 {offset}, {nbytes}")
        )
        moved = self.f.compute(f"getelementptr i8, {ptr.type} {ptr.text}, i64 {bytes_}")
        self.define(op.results[0], Operand(moved, ptr.type, ptr.dtype, ptr.space))

    def _atomic(self, op: Atomic) -> None:
        """An atomic update of one element, spelled as the scalar printer spells the old IR's: the address and the
        operands are computed in every lane, and a lane that failed takes zero for the value before the update."""
        if isinstance(op.results[0].type, VecType):
            raise Refusal("atomic", "an atomic updates one element, and this one names a vector", op.span)
        ptr, value = self.values((op.ptr, op.value))
        expected = None if op.compare is None else self.get(op.compare).text
        pointer = self._address(ptr, op.index, ptr.dtype, 1, op.span)

        def update() -> str:
            return self.scalars.atomics.update(op.op, op.scope, op.span, ptr.dtype, pointer, value.text, expected)

        if self.failure is None:
            self.bind(op.results[0], update())
            return
        zero = Literal.of(0, ptr.dtype, op.span)
        self.bind(op.results[0], self.failure.value_unless_failed(self.types.of(op.results[0].type), zero, update))

    def _alloc_shared(self, op: AllocShared) -> None:
        """A block-shared array on the house alignment of shared memory, which `ldmatrix`, `cp.async` and vector
        accesses need, whatever the element."""
        dtype = op.dtype
        symbol = f"@{llvm_name(f'shared.{op.results[0].name or op.results[0].id}')}"
        self.module.shared(symbol, stored(dtype, op.span), op.count, SHARED_ALIGNMENT, dtype.storage_bytes)
        self.bind(op.results[0], self.module.arrays.operand(symbol))

    def _alloc_local(self, op: AllocLocal) -> None:
        """A per-thread array: a stack array of the function, viewed as a bare pointer of the dialect's local space."""
        dtype, result = op.dtype, op.results[0]
        name = f"local.{result.name or result.id}"
        element = stored(dtype, op.span)
        if self.dialect.grid_loops and element not in SCALAR_BYTES:  # a host thread keeps its arrays in a sized frame
            raise Refusal("alloc_local", f"a host frame has no size for {element} elements", op.span)
        self.f.array(name, element, op.count)
        view = self.f.local_base(name)
        wanted = self.dialect.pointer(self.dialect.local_space)
        have = self.dialect.local_pointer(element)
        if have != wanted:  # a typed dialect views the array as its element's pointer, and the IL's pointers are bytes
            view = self.f.compute(f"bitcast {have} {view} to {wanted}")
        self.define(result, Operand(view, wanted, dtype, self.dialect.local_space))

    def _barrier(self, op: Barrier) -> None:
        match op.scope:
            case BarrierScope.BLOCK:
                self.f.barrier()
            case BarrierScope.GROUP:
                self.dialect.warp_sync(self.f, "-1")
            case BarrierScope.DEVICE:
                raise Refusal(
                    "barrier(device)",
                    "a grid barrier needs a cooperative launch the IL path does not make yet",
                    op.span,
                )

    # calls

    def _call(self, op: Call) -> None:
        function = self.kernel.function(op.callee)
        helper = self.root.helpers.get(self._symbol(function)) or self._print_helper(function, op)
        arguments = ", ".join(f"{o.type} {o.text}" for o in self.values(op.args))
        returns = helper.returns
        match op.results:
            case ():
                self.f.emit(f"call void @{llvm_name(helper.name)}({arguments})")
            case (single,):
                self.bind(single, self.f.compute(f"call {returns} @{llvm_name(helper.name)}({arguments})"))
            case _:
                packed = self.f.compute(f"call {returns} @{llvm_name(helper.name)}({arguments})")
                for index, result in enumerate(op.results):
                    self.bind(result, self.f.compute(f"extractvalue {returns} {packed}, {index}"))

    @staticmethod
    def _symbol(function: Function) -> str:
        return f"krn.fn.{function.name}"

    def _returns(self, function: Function | None) -> str:
        spelled = [] if function is None else [self.types.of(t) for t in function.results]
        match spelled:
            case []:
                return "void"
            case [single]:
                return single
            case _:
                return "{ " + ", ".join(spelled) + " }"

    def _print_helper(self, function: Function, op: Call) -> SsaFunction:
        parameters = tuple(Parameter(type=self.types.of(p.type), name=f"p{i}") for i, p in enumerate(function.params))
        helper = self.module.helper(
            self.root, self._symbol(function), parameters, self._returns(function), INLINE[function.inline]
        )
        inner = Printer(self.module, helper, self.kernel, self.lanes, self.types, self.root, function)
        for value, parameter in zip(function.params, parameters, strict=True):
            inner.bind(value, f"%{parameter.name}")
        terminator = inner.region(function.body)
        if not isinstance(terminator, Return):
            raise Refusal(f"function {function.name}", "an IL function must end in a return", op.span)
        inner.close_return(terminator)
        if len(helper.arguments) != len(helper.parameters):
            raise Refusal(
                f"function {function.name}",
                "an operation body that reads the launch coordinates cannot be an internal function: pass them in",
                op.span,
            )
        return helper

    def fail(self, terminator: Raise) -> None:
        """The failure of the lane at a `Raise`: its record, and the exit to the return block unless the check is
        deferred. The open block after it is the one a lane that failed already, or a deferred check, goes on in."""
        if self.failure is None:
            raise Refusal("raise", "the kernel has no error record to write the failure to", terminator.span)
        operands = self.values(terminator.values)
        kinds = len(self.failure.sites[terminator.site].kinds)
        item = None if len(operands) == kinds else self._i64(terminator.values[kinds], terminator.span)
        self.failure.fail(
            terminator.site,
            operands[:kinds],
            item,
            deferred=terminator.deferred,
            element=is_element_raise(terminator),
        )

    def close_return(self, terminator: Return) -> None:
        """Ends the open block with the return of the function being printed: a kernel that can fail leaves for its
        return block, so a failed lane is reported, and a body returns its value."""
        values = self.values(terminator.values)
        match values:
            case () if self.failure is not None:
                self.f.emit(f"br label %{RETURN}")
            case ():
                self.f.returning("void", None)
            case (single,):
                self.f.returning(single.type, single.text)
            case _:
                shape = self._returns(self.owner)
                packed = "undef"
                for index, value in enumerate(values):
                    packed = self.f.compute(f"insertvalue {shape} {packed}, {value.type} {value.text}, {index}")
                self.f.returning(shape, packed)

    def _known(self, value: Value) -> int | float | None:
        """The number a constant value holds, else None: a fact has a name for its value, and no number."""
        constant = self.constants.get(value)
        return None if isinstance(constant, str) else constant

    def _intrinsic(self, op: Intrinsic) -> None:
        """A named primitive, spelled by the code of today's printer that reads its name: the same coordinates, fences,
        bit operations, packed and saturating functions, table reads and libm or fast rows, so a name the old path
        spells is never refused here."""
        arguments, result = self.values(op.args), op.results[0]
        span = op.span or self.default_span
        if span is None:
            raise Refusal(op.name, "the primitive has no source span to name it by", None)
        if op.name.startswith(ELEMENT_PREFIXES) or any(argument.is_pointer for argument in arguments):
            # the old printer reads the memory element a `Load` names, which the IL passes as a value and an address
            raise Refusal(op.name, "a primitive on a memory element is lowered by its own operation", op.span)
        dtype = element(result.type)
        known = tuple(self._known(value) for value in op.args)

        def spell(*texts: str) -> str:
            held = tuple(replace(argument, text=text) for argument, text in zip(arguments, texts, strict=True))
            return self.scalars.spell(op.name, dtype, held, known, span)

        try:
            self._each(result, arguments, spell)
        except TargetError as error:
            if error.reason in NO_SPELLING:  # no spelling yet, not a kernel the target refuses
                raise Refusal(op.name, error.reason, op.span) from error
            raise

    def _vendor(self, op: VendorOp) -> None:
        spell = SPELLINGS.get(op.mnemonic)
        if spell is None:
            raise Refusal(op.mnemonic, "the printer has no spelling for this vendor node yet", op.span)
        attributes = {spec.name: getattr(op, spec.name) for spec in op.schema() if spec.kind is FieldKind.ATTR}
        text = spell(self.f, attributes, self.values(op.operands()))
        if op.results:
            self.bind(op.results[0], text)

    # structured control flow

    def _step(self, op: For) -> int:
        """The step of a loop, a constant: its sign is what the exit test reads."""
        step = self.constants.get(op.step)
        if not isinstance(step, int) or step == 0:
            raise Refusal("for", "a loop whose step is not a nonzero constant has no printed exit test", op.span)
        return step

    def _for(self, op: For) -> None:
        if op.level.distributed:
            raise Refusal(
                f"for {op.level}",
                "a distributed loop is lowered to index values before the legal stage, and this one was not",
                op.span,
            )
        f, step = self.f, self._step(op)
        index, *carried = op.body.args
        suspends = self._suspends(op)
        start = self._i64(op.start, op.span)
        stop = None if suspends else self._i64(op.stop, op.span)
        entry = f.here()
        head, inside, end = (f.label(name) for name in ("for.head", "for.body", "for.end"))
        slot = f.generated("count")
        if suspends:  # the trip counter lives in the frame, which the thread's resumed function reads again
            f.local(slot, COUNTER_TYPE)
            f.store(slot, start)
        initial = [operand.text for operand in self.values(op.inits)]  # read before the head: its phis come first
        f.emit(f"br label %{head}")
        f.open(head)
        counter = None if suspends else f.phi(COUNTER_TYPE, start, entry)
        phis = [f.phi(self.types.of(a.type), text, entry) for a, text in zip(carried, initial, strict=True)]
        current = f.load(slot) if counter is None else counter.name
        dtype = element(index.type)
        # a bound that a barrier separates from the loop is read in the head, where the thread resumes
        bound = stop if stop is not None else self._i64(op.stop, op.span)
        test = f.compute(f"icmp {LOOP_COMPARE[dtype.kind, step > 0]} {COUNTER_TYPE} {current}, {bound}")
        f.emit(f"br i1 {test}, label %{inside}, label %{end}")
        f.open(inside)
        self.bind(index, self.scalars.truncate(I64, I64 if dtype == PY_INT else dtype, current, op.span))
        for argument, phi in zip(carried, phis, strict=True):
            self.bind(argument, phi.name)
        yielded = self._trip(op, current, start, step, lambda: self._carried(self.region(op.body), len(phis)))
        if counter is None:
            f.store(slot, f.compute(f"add {COUNTER_TYPE} {f.load(slot)}, {step}"))
        else:
            f.close(counter, f.compute(f"add {COUNTER_TYPE} {counter.name}, {step}"))
        f.emit(f"br label %{head}")
        for phi, value in zip(phis, yielded, strict=True):
            f.close(phi, value)
        f.open(end)
        for result, phi in zip(op.results, phis, strict=True):
            self.bind(result, phi.name)

    def _trip(
        self, op: For, current: str, start: str, step: int, body: Callable[[], tuple[str, ...]]
    ) -> tuple[str, ...]:
        """Prints the body of one trip of `op`. A loop over a thread's elements whose trip count has a declared frame
        prints it as the element its trip names (`Failure.in_element`), so a raise that failed that element holds back
        that element's later work only."""
        frame = None if self.failure is None else self.failure.frames.get(trip_count(op, self.constants) or 0)
        if self.failure is None or frame is None or op.level is not Level.ELEMENTS:
            return body()
        register = current
        if start != "0" or step != 1:
            register = self.f.compute(
                f"sdiv {COUNTER_TYPE} {self.f.compute(f'sub {COUNTER_TYPE} {current}, {start}')}, {step}"
            )
        done: list[tuple[str, ...]] = []
        self.failure.in_element(frame, register, lambda: done.append(body()))
        return done[0]

    def _suspends(self, op: For | While) -> bool:
        """Whether the loop holds a block barrier on a dialect whose thread suspends there."""
        return self.dialect.grid_loops and any(True for _ in barriers_in(op))

    def _carried(self, terminator: Op | None, count: int) -> tuple[str, ...]:
        """The `count` values the end of a loop's body hands to its next trip: its yield, or `undef` where the body ends
        in a failure, which leaves for the return block and never takes the back edge."""
        match terminator:
            case Yield(values=values):
                return tuple(o.text for o in self.values(values))
            case Raise():
                self.fail(terminator)
        return ("undef",) * count

    def _arm(self, region: Region, label: str, join: str) -> tuple[tuple[Operand, ...] | None, str]:
        """Prints one arm of an `if` and branches to `join`: the operands it yields (None when it returns instead) and
        the label of the block it ends in."""
        self.f.open(label)
        terminator = self.region(region)
        match terminator:
            case Return():
                self.close_return(terminator)
                self.f.open(self.f.label("dead"))
                yielded = None
            case Raise():
                self.fail(terminator)
                yielded = None
            case Yield(values=values):
                yielded = self.values(values)
            case _:
                yielded = ()
        end = self.f.here()
        self.f.emit(f"br label %{join}")
        return yielded, end

    def _if(self, op: If) -> None:
        f = self.f
        cond = self.get(op.cond).text
        taken, other, join = (f.label(name) for name in ("if.then", "if.else", "if.end"))
        f.emit(f"br i1 {cond}, label %{taken}, label %{other}")
        first, first_end = self._arm(op.then, taken, join)
        second, second_end = self._arm(op.orelse, other, join)
        f.open(join)
        joined = []
        for index, result in enumerate(op.results):  # every phi first: a spill of a result must not stand between them
            llvm_type = self.types.of(result.type)
            arms = [
                f"[ {values[index].text if values else 'undef'}, %{end} ]"
                for values, end in ((first, first_end), (second, second_end))
            ]
            joined.append(f.compute(f"phi {llvm_type} {', '.join(arms)}"))
        for result, text in zip(op.results, joined, strict=True):
            self.bind(result, text)

    def _while(self, op: While) -> None:
        f = self.f
        entry = f.here()
        head, inside, end = (f.label(name) for name in ("while.head", "while.body", "while.end"))
        initial = [operand.text for operand in self.values(op.inits)]  # read before the head: its phis come first
        f.emit(f"br label %{head}")
        f.open(head)
        phis = [f.phi(self.types.of(a.type), text, entry) for a, text in zip(op.cond.args, initial, strict=True)]
        for argument, phi in zip(op.cond.args, phis, strict=True):
            self.bind(argument, phi.name)
        condition = self.region(op.cond)
        if not isinstance(condition, Condition):
            raise Refusal("while", "the condition region must end in a condition", op.span)
        passed = self.values(condition.values)
        f.emit(f"br i1 {self.get(condition.pred).text}, label %{inside}, label %{end}")
        f.open(inside)
        for argument, operand in zip(op.body.args, passed, strict=True):
            self.define(argument, operand)
        yielded = self._carried(self.region(op.body), len(phis))
        f.emit(f"br label %{head}")
        for phi, value in zip(phis, yielded, strict=True):
            f.close(phi, value)
        f.open(end)
        for result, operand in zip(op.results, passed, strict=True):
            self.define(result, operand)
