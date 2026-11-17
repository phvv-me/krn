"""The buffer bridge: how a buffer one compiler writes reaches another compiler on the same device, and comes back.

A handoff shares the producer's allocation in place only when the consumer can address it: the same physical device and
generation, the same runtime, a dense layout, and an ordering event that the consumer's stream waits on before it reads.
When the runtime or the device differs, the handoff records an explicit copy with its reason. A view that is not dense
is refused, and so is a handoff with no ordering event, which would let the consumer read stale data. DLPack is never
assumed to give a no-copy handoff: an array's exporter names its device, and that is all it tells.

This module decides and records; no launch calls it yet, because the execution path waits for a second adapter.
"""

from typing import TYPE_CHECKING

from krn._internals.dataclass import value

from .._internals.layers import CompilerIdentity, RuntimeIdentity

if TYPE_CHECKING:
    from ..runtime.api import Device


@value
class Endpoint:
    """A compiler that reads a buffer, and the device and runtime its launches run on."""

    compiler: CompilerIdentity
    device: Device
    runtime: RuntimeIdentity


@value
class Buffer:
    """An allocation: the device and runtime that hold its memory and its layout in bytes, row-major or not."""

    device: Device
    runtime: RuntimeIdentity
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    itemsize: int

    def __post_init__(self) -> None:
        if len(self.strides) != len(self.shape) or self.itemsize < 1 or min(self.shape, default=0) < 0:
            raise ValueError(
                f"a buffer needs one stride per axis, a non-negative shape and a positive itemsize, got {self}"
            )

    @property
    def dense(self) -> bool:
        """Row-major and gap-free: one base pointer and one byte count cover every element."""
        return self.strides == _dense_strides(self.shape, self.itemsize)


@value
class Ordering:
    """The stream order of one handoff: the producer's stream records `event` after its last write, and the consumer's
    stream waits on it before its first read. `event` is None when no event was recorded."""

    producer_stream: str
    consumer_stream: str
    event: str | None


@value
class Shared:
    """The consumer reads the producer's allocation in place, after it waits on the ordering event."""

    producer: CompilerIdentity
    consumer: Endpoint
    buffer: Buffer
    ordering: Ordering

    @property
    def held(self) -> Buffer:
        return self.buffer


@value
class Copied:
    """An explicit dense copy into the consumer's device and runtime, because the consumer cannot address the producer's
    allocation. `reason` says why, and the copy is ordered by the same event as a shared handoff would be."""

    producer: CompilerIdentity
    consumer: Endpoint
    buffer: Buffer
    reason: str
    ordering: Ordering

    @property
    def held(self) -> Buffer:
        return Buffer(
            device=self.consumer.device,
            runtime=self.consumer.runtime,
            shape=self.buffer.shape,
            strides=_dense_strides(self.buffer.shape, self.buffer.itemsize),
            itemsize=self.buffer.itemsize,
        )


@value
class Refusal:
    """Why a handoff is not made: the feature in question, the reason and what to do instead."""

    feature: str
    reason: str
    instead: str


@value
class RoundTrip:
    """A compiler A to a compiler B and back: `there` hands the buffer to B, `back` returns what B held to A."""

    there: Shared | Copied
    back: Shared | Copied

    @property
    def route(self) -> tuple[str, str, str]:
        return (self.there.producer.name, self.there.consumer.compiler.name, self.back.consumer.compiler.name)


def hand_off(
    buffer: Buffer, producer: CompilerIdentity, consumer: Endpoint, ordering: Ordering | None
) -> Shared | Copied | Refusal:
    """The handoff of `buffer`, written by `producer`, to `consumer`: shared when the consumer can address it, copied
    when it cannot, and refused when the layout or the ordering makes either unsafe."""
    if not buffer.dense:
        return Refusal(
            feature="strided view",
            reason=f"strides {buffer.strides} are not the row-major strides of shape {buffer.shape}",
            instead="hand off a dense allocation, or make a dense copy of the view first",
        )
    if ordering is None or ordering.event is None:
        return Refusal(
            feature="unordered handoff",
            reason=f"{producer.name} recorded no event after its last write, so {consumer.compiler.name} "
            "could read stale data",
            instead="record an event on the producer's stream after the write, then make the consumer's stream wait",
        )
    if buffer.device.generation != consumer.device.generation:
        return Refusal(
            feature="device generation",
            reason=f"the buffer was made in generation {buffer.device.generation}, and the consumer runs in "
            f"generation {consumer.device.generation}",
            instead="make the buffer again on the device of the current generation",
        )
    if buffer.runtime != consumer.runtime:
        return Copied(
            producer=producer,
            consumer=consumer,
            buffer=buffer,
            reason=f"{consumer.runtime.name} cannot address {buffer.runtime.name} memory",
            ordering=ordering,
        )
    if buffer.device != consumer.device:
        return Copied(
            producer=producer,
            consumer=consumer,
            buffer=buffer,
            reason=f"{consumer.device.token} cannot address the memory of {buffer.device.token}",
            ordering=ordering,
        )
    return Shared(producer=producer, consumer=consumer, buffer=buffer, ordering=ordering)


def round_trip(
    buffer: Buffer,
    producer: CompilerIdentity,
    consumer: Endpoint,
    *,
    there: Ordering | None,
    back: Ordering | None,
) -> RoundTrip | Refusal:
    """A to B and back to A. `there` orders the handoff to B, and `back` orders the return, which B's stream records
    after its last write. The return starts from what B holds, so a copy made on the way out comes back."""
    outbound = hand_off(buffer, producer, consumer, there)
    if isinstance(outbound, Refusal):
        return outbound
    owner = Endpoint(compiler=producer, device=buffer.device, runtime=buffer.runtime)
    inbound = hand_off(outbound.held, consumer.compiler, owner, back)
    if isinstance(inbound, Refusal):
        return inbound
    return RoundTrip(there=outbound, back=inbound)


def _dense_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """The row-major byte strides of `shape`: the last axis steps by one element."""
    strides, step = [], itemsize
    for extent in reversed(shape):
        strides.append(step)
        step *= extent
    return tuple(reversed(strides))
