from collections.abc import Mapping, Sequence
from math import prod

from .._internals.dataclass import value
from ..compiler.dtypes import from_sketch
from ..frontend.tensor import Tensor
from ..hw.devices.base import Adapter
from ..hw.routes import measured
from ..types.numbers.floating import name_of
from .constants import OWN
from .graph_ir import Op

NONE: Mapping[str, float] = {}


@value
class Work:
    """The size of a library call as its bodies' routes read it.

    flops: operations of its type.
    nbytes: bytes moved through memory.
    idle: how many times over the body labeled `idler` pays the work, its grid leaving the device idle.
    case: suffix of the function's name in the measured table, for a form of the call with routes of its own.
    """

    flops: float = 0.0
    nbytes: float = 0.0
    idle: float = 1.0
    idler: str = OWN
    case: str = ""

    @classmethod
    def attention(cls, q: Tensor, k: Tensor, v: Tensor, *, causal: bool) -> Work:
        """The scores and their product with the values, and the bytes of the operands and of the result.

        One query row and a causal call are their own cases."""
        batch, heads, rows, width = q.shape
        cells = (width + v.shape[3]) * (rows + k.shape[2])
        case = "_row" if rows == 1 else "_causal" if causal else ""
        return cls(
            flops=2.0 * batch * heads * rows * k.shape[2] * (width + v.shape[3]),
            nbytes=float(batch * heads * cells * from_sketch(q.dtype).storage_bytes),
            case=case,
        )

    @classmethod
    def convolution(cls, outputs: int, taps: int) -> Work:
        return cls(flops=2.0 * outputs * taps)

    @classmethod
    def graph(cls, ops: Sequence[Op]) -> Work:
        """The operations of the graph's products, and the bytes of every other result read and written."""
        products = [op for op in ops if op.name == "matmul"]
        moved = (op for op in ops if op.name not in ("matmul", "input"))
        return cls(
            flops=sum(2.0 * prod(op.shape) * ops[op.inputs[0]].shape[1] for op in products),
            nbytes=sum(2.0 * prod(op.shape) * from_sketch(op.dtype).storage_bytes for op in moved),
        )

    @classmethod
    def lines(cls, source: Tensor, axis: int) -> Work:
        """A scan or fold along `axis`: the bytes read and written once, the case `across` off the last axis."""
        rank, size = len(source.shape), from_sketch(source.dtype).storage_bytes
        return cls(nbytes=2.0 * prod(source.shape) * size, case="" if axis % rank == rank - 1 else "_across")

    @classmethod
    def product(cls, shape: Sequence[int], itemsize: int, blocks: int, units: int | None) -> Work:
        """An `m` by `k` times `k` by `n` product, `shape` being `(m, n, k)`, run in `blocks` on `units` units."""
        m, n, k = shape
        return cls(
            flops=2.0 * m * n * k,
            nbytes=float((m * k + k * n + m * n) * itemsize),
            idle=max(1.0, units / blocks) if units and blocks else 1.0,
        )

    @classmethod
    def stack(cls, batch: int, rows: int, inner: int, columns: int) -> Work:
        return cls(flops=2.0 * batch * rows * inner * columns)

    def least(self, adapter: Adapter, dtype: str) -> float | None:
        """The device's seconds for this work at its peak rates, None where it reports no rate the work needs."""
        return adapter.peak.seconds(self.flops, dtype, self.nbytes)

    def paid(self, label: str) -> float:
        return self.idle if label == self.idler else 1.0


def seconds(adapter: Adapter, function: str, dtype: str, work: Work) -> Mapping[str, float]:
    """The seconds of each measured body of `function` for `work`, by label; empty with none measured."""
    if (target := adapter.target) is None or not (routes := measured(target.arch, function + work.case, dtype)):
        return NONE
    if (least := work.least(adapter, dtype)) is None:
        return NONE
    return {label: route.seconds(least * work.paid(label)) for label, route in routes.items()}


def tensor_seconds(tensor: Tensor, function: str, work: Work) -> Mapping[str, float]:
    return seconds(tensor.device.adapter, function, name_of(tensor.dtype), work)
