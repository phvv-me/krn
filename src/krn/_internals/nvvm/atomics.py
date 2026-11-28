"""Prints the atomic operations on global and block-shared elements as `atomicrmw` and `cmpxchg`. The ordering and the
scope are the frozen contract of `frontend.atomic`: a device scope is `syncscope("device")`, a block scope
`syncscope("block")`, and the system scope takes no syncscope, since it is the default. LLVM 22 prints an integer or
floating-point-add `atomicrmw` without its scope, so a block or system update of those calls the NVVM scoped intrinsic
instead. A float32 add or subtract runs a compare-and-swap loop at every scope, since LLVM prints it as
`atom.add.f32`, which flushes subnormals to zero under every denormal mode, and the contract keeps them. An unsigned
minimum or maximum outside device scope runs one too, since LLVM has no scoped form of it. A floating-point minimum or
maximum follows NVIDIA's PTX `atom.max.f32` on every target, which treats a NaN operand as missing data, so a NaN
contribution is dropped. A NaN-keeping atomic needs a compare-and-swap loop, which costs throughput under contention."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from ...compiler.dtypes import Dtype, Kind
from ...compiler.ir import Atomic, Intrinsic, Load
from ...errors import Span, TargetError
from ...facts.targets import Target
from ...frontend.atomic import AtomicOp, MemoryScope, Strategy, plan
from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType

if TYPE_CHECKING:
    from .failure import Failure
    from .scalars import Scalars

EXTREMA = {AtomicOp.MAX: "maxnum", AtomicOp.MIN: "minnum"}  # the LLVM intrinsic a float extremum's CAS loop folds with
RMW: dict[AtomicOp, dict[Kind, str]] = {
    AtomicOp.ADD: {Kind.SINT: "add", Kind.UINT: "add", Kind.FLOAT: "fadd"},
    AtomicOp.SUB: {Kind.SINT: "sub", Kind.UINT: "sub", Kind.FLOAT: "fsub"},
    AtomicOp.AND: {Kind.SINT: "and", Kind.UINT: "and"},
    AtomicOp.OR: {Kind.SINT: "or", Kind.UINT: "or"},
    AtomicOp.XOR: {Kind.SINT: "xor", Kind.UINT: "xor"},
    AtomicOp.EXCH: {Kind.SINT: "xchg", Kind.UINT: "xchg", Kind.FLOAT: "xchg"},
    AtomicOp.INC: {Kind.UINT: "uinc_wrap"},
    AtomicOp.DEC: {Kind.UINT: "udec_wrap"},
    AtomicOp.MAX: {Kind.SINT: "max", Kind.UINT: "umax", Kind.FLOAT: "fmax"},
    AtomicOp.MIN: {Kind.SINT: "min", Kind.UINT: "umin", Kind.FLOAT: "fmin"},
}
RELAXED = "monotonic"  # every atomic is relaxed; a handoff between threads takes a fence
SCOPES = {MemoryScope.DEVICE: 'syncscope("device") ', MemoryScope.BLOCK: 'syncscope("block") ', MemoryScope.SYSTEM: ""}
SCOPED = {"atomic_block": MemoryScope.BLOCK, "atomic_system": MemoryScope.SYSTEM}  # the scoped intrinsic spellings
SCOPED_PREFIXES = tuple(f"{spelling}." for spelling in SCOPED)
INTRINSIC_SCOPE = {MemoryScope.BLOCK: "cta", MemoryScope.SYSTEM: "sys"}  # the last part of the NVVM intrinsic name
NO_LOWERING = "the NVVM printer has no lowering for this atomic operation on this element type yet"


class Atomics:
    """Prints one atomic operation into a function and returns the SSA name of the element's value before the update."""

    def __init__(self, function: Function, scalars: Scalars, failure: Failure | None, target: Target) -> None:
        self.function = function
        self.scalars = scalars
        self.failure = failure
        self.target = target

    def value(self, expr: Atomic) -> str:
        """The element's value before the update. The address and the operands are computed in every lane, since they
        may hold a collective; only the update itself is suppressed in a failed lane, which takes zero."""
        memory = self.scalars.memory
        dtype = memory.element(expr.tensor, expr.span)
        cells = tuple(memory.index(e) for e in expr.index)
        pointer = memory.address(expr.tensor, cells, expr.span)
        operand = self.scalars.value(expr.value)
        expected = None if expr.compare is None else self.scalars.value(expr.compare)
        if self.failure is None:
            return self.update(expr.op, expr.scope, expr.span, dtype, pointer, operand, expected)
        zero = Literal.of(0, dtype, expr.span)
        llvm_type = ScalarType.of(dtype, expr.span)
        return self.failure.value_unless_failed(
            llvm_type, zero, lambda: self.update(expr.op, expr.scope, expr.span, dtype, pointer, operand, expected)
        )

    def scoped(self, expr: Intrinsic) -> str:
        """A scoped `atomic_block` or `atomic_system` intrinsic prints as the `Atomic` it names. Its element is the
        first operand, and its values follow in the order of the `atomic.<op>` helper: expected then value for a
        compare-and-swap, the value alone otherwise."""
        spelling, _, name = expr.name.partition(".")
        op = AtomicOp(name.removesuffix("_"))
        target, *values = expr.args
        assert isinstance(target, Load)
        compare, value = (values[0], values[1]) if op is AtomicOp.CAS else (None, values[0])
        atomic = Atomic(
            expr.type, op, target.tensor, target.index, value, compare, scope=SCOPED[spelling], span=expr.span
        )
        return self.value(atomic)

    def update(
        self,
        op: AtomicOp,
        scope: MemoryScope,
        span: Span | None,
        dtype: Dtype,
        pointer: str,
        operand: str,
        expected: str | None,
    ) -> str:
        """The element at `pointer` updated by `op` at `scope` with `operand` (and `expected`, for a compare-and-swap),
        and its value before. Every printer that updates an element calls it: the old IR's `Atomic` and the IL's."""
        llvm_type, syncscope = ScalarType.of(dtype, span), self._scope(scope)
        if op is AtomicOp.CAS:
            if expected is None:
                raise TargetError(
                    f"atomic.{op}",
                    TARGET,
                    NO_LOWERING,
                    "give the compare-and-swap its expected value, or use another atomic operation",
                    span=span,
                )
            pair = self.function.compute(
                f"cmpxchg {pointer}, {llvm_type} {expected}, {llvm_type} {operand} {syncscope}{RELAXED} {RELAXED}"
            )
            return self.function.compute(f"extractvalue {{ {llvm_type}, i1 }} {pair}, 0")
        if self._loops(op, scope, dtype):
            return self._loop(op, scope, span, dtype, pointer, operand)
        if scope is MemoryScope.DEVICE:
            return self._rmw(op, scope, span, dtype, llvm_type, pointer, operand)
        intrinsic = self._intrinsic(op, dtype)
        if intrinsic is None or not self.function.dialect.atomic_scoped:
            return self._rmw(op, scope, span, dtype, llvm_type, pointer, operand)
        return self._scoped(intrinsic, op, scope, dtype, llvm_type, pointer, operand)

    def _scope(self, scope: MemoryScope) -> str:
        """The syncscope that names `scope`, which a target with scoped atomics prints and the others leave to the
        atomic's default."""
        return SCOPES[scope] if self.function.dialect.atomic_scoped else ""

    def _as_word(self, pointer: str, llvm_type: str, word: str) -> str:
        """The pointer of a compare-and-swap on an element's bit pattern. A typed target names the pointee, so the
        element pointer is bitcast to a pointer of the word of the same width; an untyped one takes it as it is."""
        typed, name = pointer.rsplit(" ", 1)
        view = typed.replace(llvm_type, word, 1)
        if not self.function.dialect.typed or view == typed:
            return pointer
        return f"{view} {self.function.compute(f'bitcast {typed} {name} to {view}')}"

    def _rmw(
        self,
        op: AtomicOp,
        scope: MemoryScope,
        span: Span | None,
        dtype: Dtype,
        llvm_type: str,
        pointer: str,
        operand: str,
    ) -> str:
        """The read-modify-write of one instruction, `atomicrmw`. A float maximum or minimum is NVIDIA's native `fmax`
        or `fmin`, which treats a NaN operand as missing data, as PTX `atom.max.f32` does; a target without the native
        form folds with a compare-and-swap loop instead (see `_loops`)."""
        opcode = self._opcode(op, dtype, span)
        return self.function.compute(
            f"atomicrmw {opcode} {pointer}, {llvm_type} {operand} {self._scope(scope)}{RELAXED}"
        )

    def _scoped(
        self, intrinsic: str, op: AtomicOp, scope: MemoryScope, dtype: Dtype, llvm_type: str, pointer: str, operand: str
    ) -> str:
        """Calls `llvm.nvvm.atomic.<intrinsic>.gen` on the generic address of the element, so PTX keeps the block or
        system scope. A subtraction adds the negation of its operand."""
        generic = self.function.compute(f"addrspacecast {pointer} to ptr")
        if op is AtomicOp.SUB:
            negated = f"fneg {llvm_type} {operand}" if dtype.kind is Kind.FLOAT else f"sub {llvm_type} 0, {operand}"
            operand = self.function.compute(negated)
        kind = "f" if dtype.kind is Kind.FLOAT else "i"
        symbol = f"llvm.nvvm.atomic.{intrinsic}.gen.{kind}.{INTRINSIC_SCOPE[scope]}"
        return self.function.invoke(symbol, llvm_type, (("ptr", generic), (llvm_type, operand)))

    def _loops(self, op: AtomicOp, scope: MemoryScope, dtype: Dtype) -> bool:
        """Whether the update runs as a compare-and-swap loop of its own: a float add or subtract that the plan does not
        make native, since its instruction flushes subnormals and the noftz form has no LLVM spelling, a float minimum
        or maximum on a target with no atomic one, a wrapping counter on a target without one, or an unsigned minimum or
        maximum outside device scope."""
        chosen = plan(op, str(dtype), self.target)
        floating = dtype.kind is Kind.FLOAT and op in (AtomicOp.ADD, AtomicOp.SUB)
        extremum = dtype.kind is Kind.FLOAT and op in EXTREMA and not self.function.dialect.float_extrema
        wrapping = op in (AtomicOp.INC, AtomicOp.DEC) and not self.function.dialect.wrap_atomics
        unscoped = dtype.kind is Kind.UINT and op in (AtomicOp.MAX, AtomicOp.MIN)
        return (
            (floating and chosen.strategy is not Strategy.NATIVE)
            or extremum
            or wrapping
            or (unscoped and scope is not MemoryScope.DEVICE)
        )

    def _loop(
        self, op: AtomicOp, scope: MemoryScope, span: Span | None, dtype: Dtype, pointer: str, operand: str
    ) -> str:
        """An update as a compare-and-swap loop on the element's bit pattern, which keeps the scope. A 16-bit element
        swaps the word that holds it (`_half_loop`), since a 16-bit compare-and-swap is not a form every target has."""
        if dtype.bits == 16:
            return self._half_loop(op, scope, span, dtype, pointer, operand)
        word, llvm_type = f"i{dtype.bits}", ScalarType.of(dtype, span)
        pointer = self._as_word(pointer, llvm_type, word)
        return self._retry(
            scope, word, pointer, lambda current: self._step(op, dtype, llvm_type, word, current, operand)
        )

    def _half_loop(
        self, op: AtomicOp, scope: MemoryScope, span: Span | None, dtype: Dtype, pointer: str, operand: str
    ) -> str:
        """A 16-bit update as a compare-and-swap of the 32-bit word that holds the element. Metal's pipeline refuses a
        16-bit compare-and-swap (a compiler crash), and every target has the 32-bit one. The address rounds down to 4
        bytes, bit 1 of the address selects the half (low half first), and each attempt reads the half from the word it
        expects, updates it as its own type and merges it back before the swap."""
        llvm_type = ScalarType.of(dtype, span)
        view = pointer.rsplit(" ", 1)[0].replace(llvm_type, "i32", 1)
        base = self.function.compute(f"ptrtoint {pointer} to i64")
        aligned = self.function.compute(f"and i64 {base}, -4")
        odd = self.function.compute(f"and i64 {base}, 2")
        bits = self.function.compute(f"mul i64 {odd}, 8")
        shift = self.function.compute(f"trunc i64 {bits} to i32")
        word_pointer = f"{view} {self.function.compute(f'inttoptr i64 {aligned} to {view}')}"
        keep_mask = self.function.compute(f"xor i32 {self.function.compute(f'shl i32 65535, {shift}')}, -1")

        def step(current: str) -> tuple[str, str]:
            half = self.function.compute(f"trunc i32 {self.function.compute(f'lshr i32 {current}, {shift}')} to i16")
            new, old = self._step(op, dtype, llvm_type, "i16", half, operand)
            kept = self.function.compute(f"and i32 {current}, {keep_mask}")
            placed = self.function.compute(f"shl i32 {self.function.compute(f'zext i16 {new} to i32')}, {shift}")
            return self.function.compute(f"or i32 {kept}, {placed}"), old

        return self._retry(scope, "i32", word_pointer, step)

    def _retry(self, scope: MemoryScope, word: str, pointer: str, step: Callable[[str], tuple[str, str]]) -> str:
        """The compare-and-swap loop on the `word` at `pointer`: each attempt computes the new word and the value before
        the update from the word it expects (`step`), and swaps it in. A failed swap leaves the word the next attempt
        expects. The first attempt expects zero."""
        retry, done = self.function.label("cas.retry"), self.function.label("cas.done")
        start = self.function.here()
        self.function.emit(f"br label %{retry}")
        self.function.open(retry)
        seen = self.function.fresh()
        current = self.function.compute(f"phi {word} [ 0, %{start} ], [ {seen}, %{retry} ]")
        new, old = step(current)
        pair = self.function.compute(
            f"cmpxchg {pointer}, {word} {current}, {word} {new} {self._scope(scope)}{RELAXED} {RELAXED}"
        )
        self.function.emit(f"{seen} = extractvalue {{ {word}, i1 }} {pair}, 0")
        swapped = self.function.compute(f"extractvalue {{ {word}, i1 }} {pair}, 1")
        self.function.emit(f"br i1 {swapped}, label %{done}, label %{retry}")
        self.function.open(done)
        return old

    def _step(
        self, op: AtomicOp, dtype: Dtype, llvm_type: str, word: str, current: str, operand: str
    ) -> tuple[str, str]:
        """The new bits of the element and its value before the update, given the bits `current` it is expected to hold.
        A float adds or subtracts in its own width, and an unsigned minimum or maximum keeps the smaller or larger."""
        if dtype.kind is Kind.FLOAT:
            before = self.function.compute(f"bitcast {word} {current} to {llvm_type}")
            if op in EXTREMA:
                summed = self.function.invoke(
                    f"llvm.{EXTREMA[op]}.f{dtype.bits}", llvm_type, ((llvm_type, before), (llvm_type, operand))
                )
            else:
                summed = self.function.compute(f"{RMW[op][Kind.FLOAT]} {llvm_type} {before}, {operand}")
            return self.function.compute(f"bitcast {llvm_type} {summed} to {word}"), before
        if op in (AtomicOp.INC, AtomicOp.DEC):
            return self._wrapped(op, llvm_type, current, operand), current
        keep = "ugt" if op is AtomicOp.MAX else "ult"
        kept = self.function.compute(f"icmp {keep} {llvm_type} {current}, {operand}")
        new = self.function.compute(f"select i1 {kept}, {llvm_type} {current}, {llvm_type} {operand}")
        return new, current

    def _wrapped(self, op: AtomicOp, llvm_type: str, current: str, operand: str) -> str:
        """The new value of a wrapping counter, which LLVM spells uinc_wrap and udec_wrap: `inc` counts up to `operand`
        and restarts at zero, and `dec` counts down from `operand` and restarts there, or at `operand` when the value
        is zero or above it."""
        if op is AtomicOp.INC:
            wrap = self.function.compute(f"icmp uge {llvm_type} {current}, {operand}")
            step = self.function.compute(f"add {llvm_type} {current}, 1")
            return self.function.compute(f"select i1 {wrap}, {llvm_type} 0, {llvm_type} {step}")
        empty = self.function.compute(f"icmp eq {llvm_type} {current}, 0")
        above = self.function.compute(f"icmp ugt {llvm_type} {current}, {operand}")
        reset = self.function.compute(f"or i1 {empty}, {above}")
        step = self.function.compute(f"sub {llvm_type} {current}, 1")
        return self.function.compute(f"select i1 {reset}, {llvm_type} {operand}, {llvm_type} {step}")

    @staticmethod
    def _intrinsic(op: AtomicOp, dtype: Dtype) -> str | None:
        """The name of the NVVM intrinsic that keeps the scope of `op` on `dtype`, or None where the `atomicrmw` already
        does: a floating-point minimum or maximum and a 64-bit wrap, which LLVM expands into a loop that keeps it. The
        intrinsic is named after the operation, and a subtraction is an addition."""
        if op is AtomicOp.SUB:
            return "add"
        if dtype.kind is Kind.FLOAT:
            return "add" if op is AtomicOp.ADD else None
        if op in (AtomicOp.INC, AtomicOp.DEC):
            return op.value if dtype.bits == 32 else None
        if op in (AtomicOp.MAX, AtomicOp.MIN):
            return op.value if dtype.kind is Kind.SINT else None
        return op.value

    @staticmethod
    def _opcode(op: AtomicOp, dtype: Dtype, span: Span | None) -> str:
        opcode = RMW.get(op, {}).get(dtype.kind)
        if opcode is None:
            raise TargetError(
                f"atomic.{op} on {dtype} elements",
                TARGET,
                NO_LOWERING,
                "use an atomic operation this element type supports on this target",
                span=span,
            )
        return opcode
