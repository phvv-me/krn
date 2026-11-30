"""A graph of host operations, built once and run many times.

A `Graph` records what a user writes with its values: products, element-wise operations, a row bias, a softmax,
reductions, a transpose. Nothing runs while it is written, and every shape and type is known as each operation is made.
`compile()` freezes it, and the compiled graph takes device tensors for its inputs and returns tensors for its outputs:

    graph = Graph()
    x, w, b = graph.input((m, k), T.f16), graph.input((k, n), T.f16), graph.input((n,), T.f16)
    graph.output(((x @ w).bias(b)).gelu())
    ffn = graph.compile()
    (y,) = ffn(x_tensor, w_tensor, b_tensor)     # a call, or ffn.plan(x_tensor, w_tensor, b_tensor)() for a loop

The graph is one `General` host function (`executed`): its portable body replays the operations as krn's own tensor
operations and the library's product, which runs on any device; an Apple GPU adds a body that lowers the whole graph to
one MPSGraph executable (`krn.lang.apple.mpsgraph.graph`), and a body that lowers it to one Neural Engine program
(`krn.lang.apple.npu.graph`) where every operation, type and shape is one the engine takes. As for a product, the first
call of a graph times each body that takes it and keeps the fastest, a pin (`lib=Lib(mode=...)`) limits it to one, and
a body that does not take the graph says why. `explain()` of a compiled graph names the body and the reason of each
refusal.
"""

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial

from .. import Matrix, Vector, items, kernel
from .. import types as T
from .._internals.dataclass import value
from ..facts.targets import Apple
from ..frontend.tensor import Tensor
from ..lang.apple import mpsgraph, npu
from ..types.numbers.floating import FloatingPoint, bf16, f16, f32
from . import tensor_copy
from .candidates import Declined, NoCandidate
from .general import General, mode_pin
from .graph_ir import BINARY, OPERATIONS, REDUCTIONS, UNARY, Net, Op
from .lib import matmul

TYPES = (f16, bf16, f32)
_keys = itertools.count(1)


class GraphError(ValueError):
    """A graph that cannot be built or called, with the reason: a shape, a type, an operation it has none of."""


@dataclass(slots=True, eq=False)
class Value:
    """The result of an operation of a `Graph`, which later operations take. It has a `shape` and a `dtype` already;
    `+`, `-`, `*` and `@` make the operations the symbols name, and the methods make the others."""

    graph: Graph
    id: int

    @property
    def op(self) -> Op:
        return self.graph.ops[self.id]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.op.shape

    @property
    def dtype(self) -> type[FloatingPoint]:
        return self.op.dtype

    def _binary(self, name: str, other: Value) -> Value:
        return self.graph._make(name, (self, other))

    def __add__(self, other: Value) -> Value:
        return self._binary("add", other)

    def __sub__(self, other: Value) -> Value:
        return self._binary("sub", other)

    def __mul__(self, other: Value) -> Value:
        return self._binary("mul", other)

    def __matmul__(self, other: Value) -> Value:
        return self._binary("matmul", other)

    def __neg__(self) -> Value:
        return self.graph._make("neg", (self,))

    def bias(self, row: Value) -> Value:
        """This matrix plus `row`, a vector of its width, added to every row."""
        return self.graph._make("bias", (self, row))

    def relu(self) -> Value:
        return self.graph._make("relu", (self,))

    def gelu(self) -> Value:
        return self.graph._make("gelu", (self,))

    def silu(self) -> Value:
        return self.graph._make("silu", (self,))

    def sigmoid(self) -> Value:
        return self.graph._make("sigmoid", (self,))

    def tanh(self) -> Value:
        return self.graph._make("tanh", (self,))

    def exp(self) -> Value:
        return self.graph._make("exp", (self,))

    def softmax(self, axis: int = -1) -> Value:
        return self.graph._make("softmax", (self,), axis=axis)

    def sum(self, axis: int) -> Value:
        return self.graph._make("sum", (self,), axis=axis)

    def mean(self, axis: int) -> Value:
        return self.graph._make("mean", (self,), axis=axis)

    def max(self, axis: int) -> Value:
        return self.graph._make("max", (self,), axis=axis)

    def transpose(self) -> Value:
        return self.graph._make("transpose", (self,), perm=(1, 0))


@dataclass(slots=True, eq=False)
class Graph:
    """The operations a user has written, in order. `input` makes an operand, the methods of the values make the rest,
    `output` names what a call returns, and `compile` freezes the graph."""

    ops: list[Op] = field(default_factory=list)
    inputs: list[int] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)

    def input(self, shape: Sequence[int], dtype: type[FloatingPoint]) -> Value:
        """An operand of the graph, a tensor of `shape` and `dtype` a call takes, in the order the inputs were made."""
        if dtype not in TYPES:
            raise GraphError(f"a graph takes float16, bfloat16 or float32 tensors, not {dtype.__name__}")
        if not shape or len(shape) > 2 or any(int(extent) < 1 for extent in shape):
            raise GraphError(f"a graph takes vectors and matrices, and {tuple(shape)} is neither")
        made = self._append("input", (), tuple(int(extent) for extent in shape), dtype)
        self.inputs.append(made.id)
        return made

    def output(self, *values: Value) -> None:
        """Name what a call of the compiled graph returns, in this order."""
        for each in values:
            if each.graph is not self:
                raise GraphError("an output belongs to another graph")
            self.outputs.append(each.id)

    def compile(self) -> Compiled:
        """Freeze the graph: the operations, which inputs a call takes and which outputs it returns."""
        if not self.outputs:
            raise GraphError("a graph with no output computes nothing: name one with `output`")
        return Compiled(program=Net(tuple(self.ops), tuple(self.inputs), tuple(self.outputs), next(_keys)))

    def _append(
        self,
        name: str,
        inputs: tuple[Value, ...],
        shape: tuple[int, ...],
        dtype: type[FloatingPoint],
        axis: int = -1,
        perm: tuple[int, ...] = (),
    ) -> Value:
        made = Op(len(self.ops), name, tuple(each.id for each in inputs), shape, dtype, axis, perm)
        self.ops.append(made)
        return Value(self, made.id)

    def _make(self, name: str, operands: tuple[Value, ...], axis: int = -1, perm: tuple[int, ...] = ()) -> Value:
        """The operation `name` of `operands`, its shape and type worked out and its operands checked."""
        if name not in OPERATIONS:
            raise GraphError(f"a graph has no operation {name}")
        if any(each.graph is not self for each in operands):
            raise GraphError(f"{name} takes values of one graph")
        first = operands[0]
        if len({each.dtype for each in operands}) != 1:
            names = ", ".join(each.dtype.__name__ for each in operands)
            raise GraphError(f"{name} takes operands of one type, not {names}: the compiler never mixes precisions")
        dtype, shape = first.dtype, first.shape
        if name == "matmul":
            right = operands[1].shape
            if len(shape) != 2 or len(right) != 2 or shape[1] != right[0]:
                raise GraphError(f"matmul takes matrices (m, k) and (k, n), not {shape} and {right}")
            shape = (shape[0], right[1])
        elif name in BINARY:
            if shape != operands[1].shape:
                raise GraphError(f"{name} takes operands of one shape, not {shape} and {operands[1].shape}")
        elif name == "bias":
            row = operands[1].shape
            if len(shape) != 2 or row != (shape[1],):
                raise GraphError(f"bias adds a vector of the matrix's width, {shape[-1:]}, not {row}")
        elif name in UNARY:
            pass
        elif name == "softmax":
            axis = _axis(name, axis, shape)
        elif name in REDUCTIONS:
            axis = _axis(name, axis, shape)
            shape = (*shape[:axis], *shape[axis + 1 :])
            if not shape:
                raise GraphError(f"{name} of a vector leaves no extent: take the reduction of a matrix")
        elif name == "transpose":
            if len(shape) != 2:
                raise GraphError(f"transpose takes a matrix, not shape {shape}")
            shape = (shape[1], shape[0])
        return self._append(name, operands, shape, dtype, axis, perm)


def _axis(name: str, axis: int, shape: tuple[int, ...]) -> int:
    """The axis `name` runs along, counted from the front, or a refusal."""
    if not -len(shape) <= axis < len(shape):
        raise GraphError(f"{name} takes an axis of {len(shape)} axes, not {axis}")
    return axis % len(shape)


@value
class Compiled:
    """A graph made ready to run on device tensors: `compiled(*inputs)` returns its outputs as a tuple, one tensor for
    each output, and `compiled.plan(*inputs)` makes a plan that runs it again on those tensors with nothing else
    done."""

    program: Net

    def _outputs(self, tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """Check the inputs a call passes against the graph's, and make the tensors it returns."""
        if len(tensors) != len(self.program.inputs):
            raise GraphError(f"this graph takes {len(self.program.inputs)} inputs, and the call passes {len(tensors)}")
        for tensor, id in zip(tensors, self.program.inputs, strict=True):
            made = self.program.op(id)
            if tuple(tensor.shape) != made.shape or tensor.dtype is not made.dtype:
                raise GraphError(f"input {id} is {made.shape} of {made.dtype.__name__}, and the call passes {tensor}")
        device = tensors[0].device
        return tuple(
            device._empty(self.program.op(id).dtype, *self.program.op(id).shape) for id in self.program.outputs
        )

    def __call__(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        outputs = self._outputs(inputs)
        try:
            executed(self.program, *inputs, *outputs)
        except Declined as refused:
            raise NoCandidate(str(refused)) from refused
        return outputs

    def plan(self, *inputs: Tensor) -> GraphPlan:
        """The graph on these tensors as a plan: the fastest body is chosen, what it builds on every call is built
        once, and `plan()` queues the graph again and returns the outputs, reading the tensors as they are when it runs.
        Making the plan runs the graph once."""
        outputs = self._outputs(inputs)
        try:
            run = executed.plan(self.program, *inputs, *outputs)
        except Declined as refused:
            raise NoCandidate(str(refused)) from refused
        return GraphPlan(outputs=outputs, run=run)

    def explain(self, *inputs: Tensor) -> str:
        """The label of the body this graph runs on these inputs: the pin's, the measured winner's after the first call,
        else empty."""
        outputs = self._outputs(inputs)
        return executed.label(self.program, *inputs, *outputs) or executed.own


@value
class GraphPlan:
    """A compiled graph on fixed tensors, ready to run again."""

    outputs: tuple[Tensor, ...]
    run: Callable[[], None]

    def __call__(self) -> tuple[Tensor, ...]:
        self.run()
        return self.outputs


def _key(program: Net, *tensors: Tensor) -> int:
    return program.key


@partial(General, key=_key, pin=mode_pin)
def executed(program: Net, *tensors: Tensor) -> None:
    """The graph on `tensors`, its inputs then its outputs: krn's own operations in order, or on a device with graph
    libraries of its own the body that is fastest for it. A pin that names a library this device has no graph body
    for is refused by name."""
    if (pin := mode_pin()) not in (None, "ours"):
        raise Declined(f"lib.mode={pin} names a body this device has no graph for")
    values: dict[int, Tensor] = {}
    given = iter(tensors)
    for op in program.ops:
        if op.name == "input":
            values[op.id] = next(given)
            continue
        operands = [values[each] for each in op.inputs]
        values[op.id] = _replay(op, operands)
    for id, out in zip(program.outputs, tensors[len(program.inputs) :], strict=True):
        _copy(values[id], out)


def _replay(op: Op, operands: Sequence[Tensor]) -> Tensor:
    """The result of `op` on `operands` by krn's own tensor operations and the library's product."""
    first = operands[0]
    match op.name:
        case "matmul":
            return matmul(first, operands[1])
        case "add":
            return first + operands[1]
        case "sub":
            return first - operands[1]
        case "mul":
            return first * operands[1]
        case "bias":
            return _add_row(first, operands[1])
        case "neg":
            return -first
        case "softmax":
            return first.softmax(axis=op.axis)
        case "sum" | "mean" | "max":
            return getattr(first, op.name)(axis=op.axis)
        case "transpose":
            return first.transpose(*op.perm).copy()
        case name:
            return getattr(first, name)()


@kernel
def add_row[E: T.fp](x: Matrix[E], row: Vector[E], out: Matrix[E]) -> None:
    for i, j in items(out.shape[0], out.shape[1]):
        out[i, j] = x[i, j] + row[j]


def _add_row(matrix: Tensor, row: Tensor) -> Tensor:
    """`matrix` plus `row` on every row."""
    out = matrix.device._empty(matrix.dtype, *matrix.shape)
    add_row(matrix, row, out)
    return out


def _copy(source: Tensor, out: Tensor) -> None:
    """`source` into the tensor `out` the call returns."""
    match tuple(out.shape):
        case (_,):
            tensor_copy.copy_vector(source, out)
        case _:
            tensor_copy.copy_matrix(source, out)


@executed.on(Apple, label="mpsgraph", prepare=mpsgraph.prepare_graph)
def metal_graph(program: Net, *tensors: Tensor) -> None:
    """The whole graph as one compiled MPSGraph executable."""
    mpsgraph.prepare_graph(program, *tensors)()


@executed.on(Apple, label="npu", prepare=npu.prepare_graph)
def neural_engine(program: Net, *tensors: Tensor) -> None:
    """The whole graph as one Neural Engine program, where every operation, type and shape is one the engine takes."""
    npu.prepare_graph(program, *tensors)()


__all__ = ["Compiled", "Graph", "GraphError", "GraphPlan", "Value"]
