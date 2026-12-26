from collections.abc import Callable

from ....compiler.dtypes import Dtype, Kind
from ....errors import Span, TargetError
from ....frontend.atomic import AtomicOp, MemoryScope, Strategy, plan
from .function import Function
from .llvm_type import TARGET, ScalarType

EXTREMA = {AtomicOp.MAX: "maxnum", AtomicOp.MIN: "minnum"}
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
RELAXED = "monotonic"
NO_LOWERING = "the NVVM printer has no lowering for this atomic operation on this element type yet"


class Atomics:
    """Prints one atomic operation into a function and returns the SSA name of the element's value before the update."""

    def __init__(self, function: Function) -> None:
        self.function = function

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
        and its value before."""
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
        if plan(op, str(dtype), self.function.dialect.target).strategy is Strategy.NATIVE:
            return self._rmw(op, scope, span, dtype, llvm_type, pointer, operand)
        return self._loop(op, scope, span, dtype, pointer, operand)

    def _scope(self, scope: MemoryScope) -> str:
        """The syncscope that names `scope` for this vendor, empty where it has none: LLVM then takes the whole system,
        for which AMD's compiler writes a loop in place of its instruction."""
        named = self.function.dialect.syncscopes.get(scope)
        return "" if named is None else f'syncscope("{named}") '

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
        """The read-modify-write of one instruction: `atomicrmw`, or the vendor's function for a float.

        No device subtracts a float in one, so a subtraction adds the negated operand."""
        if op is AtomicOp.SUB and dtype.kind is Kind.FLOAT:
            op, operand = AtomicOp.ADD, self.function.compute(f"fneg {llvm_type} {operand}")
        opcode = self._opcode(op, dtype, span)
        if opcode == "fadd":
            before = self.function.dialect.atomic_fadd(self.function, pointer, operand)
            if before is not None:
                return before
        return self.function.compute(
            f"atomicrmw {opcode} {pointer}, {llvm_type} {operand} {self._scope(scope)}{RELAXED}"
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
        16-bit compare-and-swap (a compiler crash), and every target has the 32-bit one."""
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
        expects."""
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
        A float adds or subtracts in its own width, and an integer minimum or maximum keeps the smaller or larger."""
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
        order = "u" if dtype.kind is Kind.UINT else "s"
        keep = f"{order}gt" if op is AtomicOp.MAX else f"{order}lt"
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
