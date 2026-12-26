"""The operations of a graph (`krn.ops.graph`), as plain values that every lowering reads: no device code lives here, so
`krn.lang.<vendor>` modules that lower a graph and `krn.ops.graph` that builds it share one description."""

from collections.abc import Sequence

from .._internals.dataclass import node
from ..types.numbers.floating import FloatingPoint

UNARY = frozenset({"relu", "gelu", "silu", "sigmoid", "tanh", "exp", "neg"})
BINARY = frozenset({"add", "sub", "mul"})
REDUCTIONS = frozenset({"sum", "mean", "max"})
OPERATIONS = frozenset({"input", "matmul", "bias", "softmax", "transpose", *UNARY, *BINARY, *REDUCTIONS})


@node
class Op:
    """One operation of a graph: the `id` that later operations name it by, what it does, the ids of its operands, the
    shape and type of its result, and the axis (softmax, reductions) or permutation (transpose) it takes."""

    id: int
    name: str
    inputs: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: type[FloatingPoint]
    axis: int = -1
    perm: tuple[int, ...] = ()


@node
class Net:
    """A graph made ready to run: its operations in the order they run, the ids of the operations that are its inputs
    and those whose results it returns, and a `key` no other graph has."""

    ops: tuple[Op, ...]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    key: int

    def op(self, id: int) -> Op:
        return self.ops[id]

    def shapes(self, ids: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        return tuple(self.ops[each].shape for each in ids)
