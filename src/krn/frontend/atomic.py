"""Atomic read-modify-write on one element of a tensor, with the same names and the same result on every vendor.

Every function takes the tensor, the index (an int, or a tuple with one int per axis) and the operand, applies the
operation to `tensor[index]` as one indivisible step and returns the value the element had before:

    atomic.add(counts, bin, 1)              histogram
    atomic.max(best, 0, score)              running maximum
    old = atomic.cas(lock, 0, 0, 1)         try to take a lock: 0 means this thread got it

The eleven names are the ones of numba-cuda-mlir's `cuda.atomic` (`and_` and `or_` keep the underscore of the keyword),
and the accepted element types are a superset of its page: unsigned add, subtract, minimum and maximum are there too,
because the hardware has them. What differs between vendors is only how an operation is lowered, and `plan(...)` says:

    NATIVE     one instruction of the target's atomic unit
    CAS_LOOP   a compare-and-swap loop over the bit pattern of the element, correct but slower under contention
    REFUSED    the capture fails, naming the target and the reason (a 64-bit atomic on Apple, an add on a bool)

A float32 add or subtract on NVIDIA is always a CAS_LOOP. The native instruction flushes subnormals to zero, and the
form that keeps them (`atom.global.add.noftz.f32`) has no spelling in LLVM 22, the IR krn prints for NVIDIA, and inline
PTX is not allowed, so the planner never names it and the loop is the only lowering that keeps every subnormal.

Which instructions exist is an inference from the vendors' documentation and is checked only where a backend can
compile the lowering (CUDA through NVVM).

The contract every lowering meets: the operand is naturally aligned to its element width (every launch tensor and shared
array is); integer results wrap at the element width; float add and subtract are IEEE round to nearest, so NaN
propagates and overflow gives infinity; float max and min are maxNum and minNum; compare-and-swap compares bit patterns
and is strong. Every atomic is relaxed: it orders only its own element, and a handoff that publishes other memory takes
a fence (`thread.fence_*`). The scope is inferred from the memory: BLOCK on a shared array and DEVICE on global memory.
`MemoryScope` and `check_atomic` state the rules that the typed IR carries; a floating atomic promises no order of
updates, so a reduction that must repeat bit for bit cannot use one.
"""

import math
from collections.abc import Iterable
from enum import StrEnum, auto

from krn._internals.dataclass import node
from krn.facts.targets import Feature, Target, all_targets
from krn.types.numbers.integer import Integer
from krn.types.numbers.scalar import Scalar

from .declarations import intercepted_by_capture
from .memory import Space, Tensor
from .tile import Rank


class AtomicOp(StrEnum):
    ADD = auto()
    SUB = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    EXCH = auto()
    INC = auto()  # wraps to zero: 0 if old >= value else old + 1
    DEC = auto()  # wraps to the limit: value if old == 0 or old > value else old - 1
    MAX = auto()
    MIN = auto()
    CAS = auto()

    def apply(self, old: int | float, value: int | float) -> int | float:
        """The new value of the element for every operation except `CAS`, which needs the expected value."""
        match self:
            case AtomicOp.ADD:
                return old + value
            case AtomicOp.SUB:
                return old - value
            case AtomicOp.AND:
                return int(old) & int(value)
            case AtomicOp.OR:
                return int(old) | int(value)
            case AtomicOp.XOR:
                return int(old) ^ int(value)
            case AtomicOp.EXCH:
                return value
            case AtomicOp.INC:
                return 0 if old >= value else old + 1
            case AtomicOp.DEC:
                return value if old == 0 or old > value else old - 1
            case AtomicOp.MAX:
                return _maximum(old, value)
            case AtomicOp.MIN:
                return _minimum(old, value)
            case AtomicOp.CAS:
                raise TypeError("compare-and-swap takes the expected value; use `reference`")


def _maximum(old: int | float, value: int | float) -> int | float:
    """IEEE maxNum: a NaN operand loses to a number, and +0.0 is above -0.0. Integers take the plain maximum."""
    if isinstance(old, int) and isinstance(value, int):
        return max(old, value)
    if math.isnan(old) or math.isnan(value):
        return value if math.isnan(old) else old
    if old == value:
        return old if math.copysign(1.0, old) > 0 else value
    return max(old, value)


def _minimum(old: int | float, value: int | float) -> int | float:
    """IEEE minNum: a NaN operand loses to a number, and -0.0 is below +0.0. Integers take the plain minimum."""
    if isinstance(old, int) and isinstance(value, int):
        return min(old, value)
    if math.isnan(old) or math.isnan(value):
        return value if math.isnan(old) else old
    if old == value:
        return old if math.copysign(1.0, old) < 0 else value
    return min(old, value)


class Strategy(StrEnum):
    NATIVE = auto()
    CAS_LOOP = auto()
    REFUSED = auto()


@node
class Plan:
    strategy: Strategy
    reason: str = ""
    flushes: bool = False  # the instruction exists but flushes subnormals, so a loop runs instead


_INTS = frozenset({"i32", "u32", "i64", "u64"})
_FLOATS = frozenset({"f32", "f64"})
_HALVES = frozenset({"f16", "bf16"})  # floating add, sub, max and min on 16 bits: a 32-bit word CAS, see nvvm
OPERANDS: dict[AtomicOp, frozenset[str]] = {
    AtomicOp.ADD: _INTS | _FLOATS | _HALVES,
    AtomicOp.SUB: _INTS | _FLOATS | _HALVES,
    AtomicOp.AND: _INTS,
    AtomicOp.OR: _INTS,
    AtomicOp.XOR: _INTS,
    AtomicOp.EXCH: _INTS,
    AtomicOp.INC: frozenset({"u32", "u64"}),
    AtomicOp.DEC: frozenset({"u32", "u64"}),
    AtomicOp.MAX: _INTS | _FLOATS | _HALVES,
    AtomicOp.MIN: _INTS | _FLOATS | _HALVES,
    AtomicOp.CAS: _INTS,
}
ORDER_SENSITIVE = frozenset({AtomicOp.ADD, AtomicOp.SUB})  # a floating sum changes with the order its updates arrive


class MemoryScope(StrEnum):
    """Who may observe the operation, narrowest first: the members are listed in the order `covers` compares them."""

    THREAD = auto()
    SUBGROUP = auto()
    BLOCK = auto()
    DEVICE = auto()
    SYSTEM = auto()

    def covers(self, other: MemoryScope) -> bool:
        """Whether an operation at this scope satisfies a request for `other`: device covers block, never system."""
        members = tuple(MemoryScope)
        return members.index(self) >= members.index(other)


SPACE_SCOPES: dict[Space, frozenset[MemoryScope]] = {
    Space.GLOBAL: frozenset({MemoryScope.BLOCK, MemoryScope.DEVICE, MemoryScope.SYSTEM}),
    Space.SHARED: frozenset({MemoryScope.BLOCK}),
}


def default_scope(space: Space) -> MemoryScope:
    """The scope of a public atomic: a block-shared array is seen by one block, global memory by the whole device."""
    return MemoryScope.BLOCK if space is Space.SHARED else MemoryScope.DEVICE


def plan(op: AtomicOp, dtype: str, target: Target) -> Plan:
    """How `op` on elements of `dtype` is lowered for `target`; `dtype` is the name of a number type: `f32`, `u64`.
    A float32 add or subtract on NVIDIA is a loop at every scope, see the module docstring."""
    if dtype not in OPERANDS[op]:
        return Plan(
            Strategy.REFUSED,
            f"atomic.{op} is not defined for {dtype}; it takes {sorted(OPERANDS[op])}",
        )
    if dtype.endswith("64") and not target.has(Feature.ATOMICS_64):
        having = ", ".join(t.arch for t in all_targets() if t.has(Feature.ATOMICS_64))
        return Plan(
            Strategy.REFUSED,
            f"{target.arch} has no 64-bit atomics, and {dtype} is 64 bits wide; targets that have it: {having}",
        )
    if dtype == "f64" and not target.has(Feature.FLOAT64):
        return Plan(Strategy.REFUSED, f"{target.arch} has no float64")
    if dtype in target.atomic_flushing.get(op, frozenset()):
        return Plan(
            Strategy.CAS_LOOP,
            f"{target.arch}'s native {op} for {dtype} flushes subnormal inputs and results to zero",
            flushes=True,
        )
    if dtype in target.atomic_native.get(op, frozenset()):
        return Plan(Strategy.NATIVE)
    return Plan(Strategy.CAS_LOOP, f"{target.arch} has no {op} instruction for {dtype}")


def check_atomic(op: AtomicOp, space: Space, scope: MemoryScope) -> None:
    """The contract of one atomic operation, checked when its typed node is built: the scope is one the memory the
    operation touches can hold. Every atomic is relaxed; a handoff between threads takes a fence."""
    if (legal := SPACE_SCOPES.get(space)) is None:
        raise ValueError(f"atomic.{op} needs global or shared memory, not {space} memory")
    if scope not in legal:
        raise ValueError(f"atomic.{op} cannot use the {scope} scope on {space} memory; it takes {_names(legal)}")


def _names(members: Iterable[StrEnum]) -> str:
    """The values of some members, sorted, for a message."""
    return ", ".join(sorted(members))


type Index = Integer | int | tuple[Integer | int, ...]


class AtomicScope:
    """The eleven operations, called as `atomic.add(...)`. Each returns the element as it was before the update. The
    names that say how they lower are public on the scope too: `atomic.plan(op, dtype, target)` gives the Plan, and
    `atomic.AtomicOp` and `atomic.Strategy` name its operations and strategies."""

    AtomicOp = AtomicOp
    Strategy = Strategy
    plan = staticmethod(plan)

    def add[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """Atomically add, returning the old value.

        Floating-point contenders arrive in nondeterministic order, so the rounded sum
        may differ between runs. A deterministic alternative is a fixed-order sum with
        one writer; sparse products can select Reproducibility.REPEATABLE and a row layout.
        """
        intercepted_by_capture("atomic.add")

    def sub[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] -= value`."""
        intercepted_by_capture("atomic.sub")

    def and_[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] &= value` on integers."""
        intercepted_by_capture("atomic.and_")

    def or_[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] |= value` on integers."""
        intercepted_by_capture("atomic.or_")

    def xor[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] ^= value` on integers."""
        intercepted_by_capture("atomic.xor")

    def exch[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] = value`, and the old value comes back."""
        intercepted_by_capture("atomic.exch")

    def inc[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, limit: T | float) -> T:
        """`tensor[index] = 0 if tensor[index] >= limit else tensor[index] + 1`, a counter that wraps."""
        intercepted_by_capture("atomic.inc")

    def dec[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, limit: T | float) -> T:
        """`tensor[index] = limit if it is 0 or above limit else tensor[index] - 1`."""
        intercepted_by_capture("atomic.dec")

    def max[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] = max(tensor[index], value)`."""
        intercepted_by_capture("atomic.max")

    def min[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, value: T | float) -> T:
        """`tensor[index] = min(tensor[index], value)`."""
        intercepted_by_capture("atomic.min")

    def cas[T: Scalar, D: Rank](self, tensor: Tensor[T, D], index: Index, expected: T | float, value: T | float) -> T:
        """`if tensor[index] == expected: tensor[index] = value`, as one step, and the old value says whether it worked.
        It is strong: it fails only when the element differs, never spuriously.
        """
        intercepted_by_capture("atomic.cas")


atomic = AtomicScope()
