"""Storage declarations and dispatch decisions. No tensor contents or addresses."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields
from math import prod
from typing import TYPE_CHECKING, Self

from ._internals.dataclass import node

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .frontend.tensor import Tensor


@node
class Buffer:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    strides: tuple[int, ...]


@node
class Structure:
    """Logical dimensions and the physical buffers needed to read them."""

    layout: str
    shape: tuple[int, ...]
    buffers: tuple[Buffer, ...]
    parameters: tuple[tuple[str, int], ...] = ()

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self.buffers)


type _Fact = str | int | tuple[str, ...] | tuple[Structure, ...] | tuple[tuple[str, str], ...]


type DecisionDiff = dict[str, tuple[_Fact | None, _Fact | None]]


@node
class Constraint:
    """One measured or declared value and its inclusive scheduling bounds."""

    name: str
    actual: int
    minimum: int | None = None
    maximum: int | None = None

    @property
    def passed(self) -> bool:
        return (self.minimum is None or self.minimum <= self.actual) and (
            self.maximum is None or self.actual <= self.maximum
        )

    def parameters(self) -> tuple[tuple[str, int], ...]:
        """Keep existing schedule IDs and diffs readable without a second serialization format."""
        return tuple(
            (f"{key}.{self.name}", value)
            for key, value in (("check", self.actual), ("minimum", self.minimum), ("maximum", self.maximum))
            if value is not None
        )


def _members(record: Decision | Structure | Buffer) -> dict:
    """Let JSON walk immutable sequences directly without a recursive asdict copy."""
    return {field.name: getattr(record, field.name) for field in fields(record)}


@node
class WarpLane:
    """A lane's relative assignment in one full block of a vector reduction."""

    lane: int
    row_offset: int
    slot_start: int
    slot_step: int
    columns: tuple[int, ...]
    partials: tuple[int, ...]
    outputs: tuple[int, ...]
    partners: tuple[int, ...]


@node
class Decision:
    """A selection with the eligible routes in priority order and excluded routes by reason."""

    operands: tuple[Structure, ...]
    target: str
    mode: str
    operation: str
    algorithm: str
    output_dtype: str
    order: tuple[str, ...]
    refused: tuple[tuple[str, str], ...]
    policy: str
    implementation: str
    bodies: tuple[str, ...] = ()
    parameters: tuple[tuple[str, str | int], ...] = ()

    @classmethod
    def from_dict(cls, record: Mapping, *, schedule_id: str | None = None) -> Self:
        """Restore a recorded choice for inspection without allocating device buffers."""

        def operand(item: Mapping) -> Structure:
            buffers = tuple(
                Buffer(b["name"], b["dtype"], tuple(b["shape"]), b["nbytes"], tuple(b["strides"]))
                for b in item["buffers"]
            )
            params = tuple((k, v) for k, v in item["parameters"])
            return Structure(item["layout"], tuple(item["shape"]), buffers, params)

        values = dict(record)
        values["operands"] = tuple(map(operand, record["operands"]))
        for key in ("order", "bodies"):
            values[key] = tuple(record[key])
        for key in ("refused", "parameters"):
            values[key] = tuple((k, v) for k, v in record[key])
        choice = cls(**values)
        if schedule_id is not None and choice.schedule_id != schedule_id:
            raise ValueError("Recorded decision does not match its schedule ID")
        return choice

    @property
    def schedule_id(self) -> str:
        """Identify these dispatch facts across processes, independent of invocation and timing."""
        data = json.dumps(self, default=_members, sort_keys=True, separators=(",", ":")).encode()
        return "krn-v1-" + hashlib.sha256(data).hexdigest()

    def launch_order(self) -> dict[str, str]:
        """Map reflected grid prefixes to kernel names in submission order."""
        stages = {
            key.removesuffix("kernel"): name
            for key, name in self.parameters
            if key.endswith(".kernel") and isinstance(name, str)
        }
        if not stages:
            return {"": self.implementation} if "threads_per_block" in dict(self.parameters) else {}
        stages[""] = self.implementation
        if not self.bodies:
            return stages
        remaining: dict[str, list[str]] = {}
        for prefix, name in reversed(stages.items()):
            remaining.setdefault(name, []).append(prefix)
        ordered = {}
        for name in self.bodies:
            if not remaining.get(name):
                raise ValueError(f"Missing launch parameters for {name}")
            ordered[remaining[name].pop()] = name
        if len(ordered) != len(stages):
            raise ValueError("Launch parameters do not match the declared bodies")
        return ordered

    def warp_lanes(self, warp: int = 0) -> tuple[WarpLane, ...]:
        """Explain one warp of a striped or reduce-scatter schedule without launching it."""
        reduction = dict(self.parameters).get("reduction")
        if reduction not in ("striped_sum", "reduce_scatter_sum"):
            raise ValueError("This decision has no striped or reduce-scatter lane assignment")
        facts = {k: v for k, v in self.parameters if isinstance(v, int)}
        size, parts, warps = facts["warp"], facts["parts"], facts["warps_per_block"]
        if type(warp) is not int or not 0 <= warp < warps:
            raise ValueError(f"Expected a warp index from 0 to {warps - 1}")
        rows, cols = facts.get("rows_per_warp", 1), facts.get("columns_per_key", 1)
        width = facts["value_width"] if "value_width" in facts else facts["width"]
        stride = rows * cols
        scatter = reduction == "reduce_scatter_sum"
        if (
            min(rows, cols, size, parts, width) <= 0
            or size & (size - 1)
            or size % stride
            or width % cols
            or warps % parts
            or (parts > 1 and (stride != 1 or warps != parts))
            or facts["result_lanes"] != (rows * width if scatter else stride)
            or facts["result_lanes"] > size
        ):
            raise ValueError("Invalid vector reduction geometry")
        group, part = divmod(warp, parts)
        step = size // stride
        offsets = tuple(stride << bit for bit in range(step.bit_length() - 1))
        lanes = []
        for lane in range(size):
            slot, column = divmod(lane // rows, cols)
            columns = tuple(range(column, width, cols))
            partials = columns[slot : slot + 1] if scatter else columns if slot == 0 else ()
            lanes.append(
                WarpLane(
                    lane=lane,
                    row_offset=group * rows + lane % rows,
                    slot_start=part * step + slot,
                    slot_step=parts * step,
                    columns=columns,
                    partials=partials,
                    outputs=() if part else partials,
                    partners=tuple(lane ^ mask for mask in offsets),
                )
            )
        return tuple(lanes)

    def constraints(self) -> dict[str, Constraint]:
        """Return the recorded bounds, including the ones a fallback missed."""
        numbers = {key: value for key, value in self.parameters if isinstance(value, int)}
        return {
            name: Constraint(name, actual, numbers.get(f"minimum.{name}"), numbers.get(f"maximum.{name}"))
            for key, actual in numbers.items()
            if key.startswith("check.") and (name := key.removeprefix("check."))
        }

    def diff(self, other: Decision) -> DecisionDiff:
        """Return changed facts as (before, after). A missing parameter is None."""
        changes: DecisionDiff = {}
        for field in fields(self):
            if field.name != "parameters":
                before, after = getattr(self, field.name), getattr(other, field.name)
                if before != after:
                    changes[field.name] = (before, after)
        left, right = dict(self.parameters), dict(other.parameters)
        for name in sorted(left.keys() | right.keys()):
            if left.get(name) != right.get(name):
                changes[f"parameters.{name}"] = (left.get(name), right.get(name))
        return changes


def schedule_key(schedule: Decision | str) -> str:
    """Normalize a decision or saved ID without selecting unowned launches."""
    if isinstance(schedule, Decision):
        return schedule.schedule_id
    if not isinstance(schedule, str) or not schedule:
        raise ValueError("expected a decision or nonempty schedule ID")
    return schedule


def _parameters(x: DataclassInstance) -> tuple[tuple[str, int], ...]:
    describe = getattr(x, "storage_parameters", None)
    if describe is None:
        return ()
    result = describe()
    if not isinstance(result, Mapping) or any(
        not isinstance(name, str) or type(value) is not int for name, value in result.items()
    ):
        raise TypeError("storage_parameters() must return a mapping of names to Python integers")
    return tuple(result.items())


def _buffer(name: str, x: Tensor) -> Buffer:
    from .compiler.dtypes import from_sketch
    from .types.numbers.floating import name_of

    return Buffer(name, name_of(x.dtype), x.shape, (prod(x.shape) * from_sketch(x.dtype).bits + 7) // 8, x.strides)


def structure(x: Tensor | DataclassInstance) -> Structure:
    """Inspect a declaration without reading or converting its data."""
    from .frontend.records import STORAGE_AXES
    from .frontend.tensor import Tensor

    if isinstance(x, Tensor):
        return Structure("dense", x.shape, (_buffer("values", x),))
    buffers = tuple(
        _buffer(field.name, value) for field in fields(x) if isinstance(value := getattr(x, field.name), Tensor)
    )
    if not (axes := getattr(type(x), STORAGE_AXES, ())):
        raise TypeError(f"{type(x).__name__} declares no tensor storage")
    return Structure(type(x).__name__, tuple(int(getattr(x, axis)) for axis in axes), buffers, _parameters(x))
