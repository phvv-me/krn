"""The text of the Neural Engine's programs in MIL, Core ML's intermediate language: one product, or a whole graph."""

from collections.abc import Iterable, Mapping

from ...ops.candidates import Declined
from ...ops.graph_ir import Net, Op
from ...types.numbers.floating import f16
from .constants import EXTENT, LANE

_HEADER = (
    "program(1.3)\n"
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, '
    '{"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]\n{\n'
)
_CALLS: Mapping[str, str] = {
    "add": "add(x={0}, y={1})",
    "bias": "add(x={0}, y={1})",
    "exp": "exp(x={0})",
    "gelu": 'gelu(x={0}, mode=string("EXACT"))',
    "matmul": "matmul(transpose_x=tx{id}, transpose_y=ty{id}, x={0}, y={1})",
    "mul": "mul(x={0}, y={1})",
    "relu": "relu(x={0})",
    "sigmoid": "sigmoid(x={0})",
    "silu": "mul(x={0}, y=s{id})",
    "softmax": "softmax(x={0}, axis=ax{id})",
    "sub": "sub(x={0}, y={1})",
    "tanh": "tanh(x={0})",
    "transpose": "transpose(x={0}, perm=pm{id})",
}
"""The engine's call for each operation of a graph, on the names of its operands."""


def _false(name: str) -> str:
    return f'bool {name} = const()[name=string("{name}"), val=bool(false)];'


_BEFORE: Mapping[str, tuple[str, ...]] = {
    "matmul": (_false("tx{id}"), _false("ty{id}")),
    "silu": ('{type} s{id} = sigmoid(x={0})[name=string("s{id}")];',),
    "softmax": ('int32 ax{id} = const()[name=string("ax{id}"), val=int32({axis})];',),
    "transpose": ('tensor<int32, [3]> pm{id} = const()[name=string("pm{id}"), val=tensor<int32, [3]>([0, 2, 1])];',),
}
"""The statements a call reads beside its operands."""


def graph(program: Net) -> str:
    """The program of a whole graph, its inputs the arguments and its outputs the results.

    Raises `Declined` naming the first operation, type or shape the engine does not take."""
    lines = [line for op in program.ops for line in _statements(op)]
    arguments = ", ".join(f"{_type(program.ops[id].shape)} v{id}" for id in program.inputs)
    return _function(arguments, lines, (f"v{id}" for id in program.outputs))


def product(m: int, k: int, n: int, *, batches: int = 1, name: str = "mm") -> str:
    """The program of a float16 product over equally sized stacks of matrices.

    name: the operation's, its own in each of two programs that run at once."""
    left, right, result = (f"tensor<fp16, [{batches}, {rows}, {cols}]>" for rows, cols in ((m, k), (k, n), (m, n)))
    lines = [
        _false("tx"),
        _false("ty"),
        f'{result} c = matmul(transpose_x=tx, transpose_y=ty, x=a, y=b)[name=string("{name}")];',
    ]
    return _function(f"{left} a, {right} b", lines, "c")


def _function(arguments: str, lines: Iterable[str], results: Iterable[str]) -> str:
    body = "".join(f"        {line}\n" for line in lines)
    return f"{_HEADER}    func main<ios18>({arguments}) {{\n{body}    }} -> ({', '.join(results)});\n}}\n"


def _statements(op: Op) -> list[str]:
    """The statements that compute `op` into the name `v` and its number, none for an input."""
    if op.name != "input" and op.name not in _CALLS:
        raise Declined(f"the engine has no program for the operation {op.name} of a graph")
    if op.dtype is not f16:
        raise Declined(f"the engine multiplies in float16, and this graph is {op.dtype.__name__}")
    if any(extent % LANE or extent > EXTENT for extent in op.shape):
        raise Declined(f"the engine takes extents up to {EXTENT} in whole rows of {LANE}, and this is {op.shape}")
    if op.name == "input":
        return []
    names = [f"v{each}" for each in op.inputs]
    call = f'{{type}} v{{id}} = {_CALLS[op.name]}[name=string("v{{id}}")];'
    return [
        text.format(*names, id=op.id, axis=op.axis + 3 - len(op.shape), type=_type(op.shape))
        for text in (*_BEFORE.get(op.name, ()), call)
    ]


def _type(shape: tuple[int, ...]) -> str:
    """The type of a vector or a matrix of float16, which the engine reads with a leading axis of 1."""
    return f"tensor<fp16, {[1, *([1] if len(shape) == 1 else []), *shape]}>"
