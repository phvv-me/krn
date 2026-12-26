"""How a value joins what stands before it: an element that many trips update, or a total that a loop hands on."""

from ....compiler.ir import Op as Arith
from ....frontend.atomic import AtomicOp
from ...dataclass import node
from ..builder import Builder
from ..ops import CombineOp
from ..types import Type
from ..values import Value
from .collectives import combine

ATOMICS = {CombineOp.ADD: AtomicOp.ADD, CombineOp.MAX: AtomicOp.MAX, CombineOp.MIN: AtomicOp.MIN}


@node
class Join:
    """What joins a value with those before it.

    minus: whether it takes the value away.
    compared: whether a comparison keeps an extreme, `if x > top: top = x`, which a NaN never passes."""

    op: CombineOp
    minus: bool = False
    compared: bool = False

    @property
    def atomic(self) -> AtomicOp | None:
        """The atomic that joins an element with a value in one step, None where there is none."""
        return ATOMICS.get(self.op)

    def given(self, builder: Builder, value: Value, kind: Type) -> Value:
        """`value` as an element of type `kind` takes it, which is its negative where `minus`."""
        given = value if value.type == kind else builder.cast(value, kind)
        return builder.sub(builder.const(0, kind), given) if self.minus else given

    def past(self, builder: Builder, value: Value, other: Value) -> Value:
        """Emit whether `value` lies past `other`, as a new extreme does."""
        return builder.binary(Arith.GT if self.op is CombineOp.MAX else Arith.LT, value, other)

    def total(self, builder: Builder, first: Value, rest: Value) -> Value:
        """The total of a loop, from the value before it and the joined totals of the threads."""
        if self.compared:
            return builder.select(self.past(builder, rest, first), rest, first)
        return combine(builder, self.op, first, rest)

    def update(self, builder: Builder, tensor: Value, place: Value, value: Value) -> None:
        """Join an element with `value` in one step."""
        builder.atomic(ATOMICS[self.op], tensor, place, value)
