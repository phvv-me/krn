# CUPTI's one process-wide activity subscription: it hands out buffers and takes each completed
# one back, copying its records into the collector capturing now.

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from krn._internals.dataclass import value

from ...trace import KernelTrace, MemcpyTrace, MemsetTrace
from . import bindings
from .constants import CONCURRENT_KERNEL, MEMCPY, MEMSET

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cupti.records import RawActivity

    from .collector import CUPTICollector

_BUFFER_SIZE = 8 * 1024 * 1024
# The calls still awaiting their record. A call whose record never comes (its activity kind is off) holds its entry
# until the map passes this bound, so the map is bounded whatever a session leaves unrecorded.
_CORRELATION_CAPACITY = 65_536


@value
class RawGeneric:
    """Fields copied from one generic activity before deferred name resolution.

    It stays apart from `ActivityRecord` because it carries what only the name resolution needs:
    the activity kind and the callback id, resolved to a function name after the callback returns.
    """

    kind_id: int
    kind: str
    name: str | None
    cbid: int | None
    start_ns: int
    end_ns: int
    correlation_id: int
    device_id: int | None = None
    context_id: int | None = None
    stream_id: int | None = None


type Record = KernelTrace | MemcpyTrace | MemsetTrace | RawGeneric


class ExternalCorrelations:
    """Which runtime call carried which krn launch span's external id, as CUPTI's external correlation records report.

    A call's id is taken by the one kernel or copy it issued, so the map holds only the calls still awaiting theirs.
    Past `_CORRELATION_CAPACITY` the oldest entries are dropped, and a record that then arrives reads as untagged.
    """

    def __init__(self) -> None:
        self._spans: dict[int, int] = {}

    def absorb(self, activities: Sequence[RawActivity], kind: int) -> int:
        """Remember the pairs of the external correlation records among `activities`, before the records they name.
        Returns how many older entries the bound dropped."""
        self._spans.update(
            (getattr(act, "correlation_id", 0), act.external_id) for act in activities if act.kind == kind
        )
        dropped = max(0, len(self._spans) - _CORRELATION_CAPACITY)
        for correlation_id in list(itertools.islice(self._spans, dropped)):
            del self._spans[correlation_id]
        return dropped

    def take(self, correlation_id: int) -> int:
        """The external id of the runtime call `correlation_id`, 0 when no krn launch span tagged it."""
        return self._spans.pop(correlation_id, 0)


class Delivery:
    """The process's one CUPTI buffer subscription, registered once and never unregistered.

    active: the capturing collectors, the newest receiving every completed buffer.
    labels: each enabled activity kind's friendly label, filled as kinds enable.
    domains: each API activity kind's callback domain, which names a callback id's function.
    correlation_kind: the activity kind of the external correlation records, -1 until registered.
    """

    active: ClassVar[list[CUPTICollector]] = []
    labels: ClassVar[dict[int, str]] = {}
    domains: ClassVar[dict[int, int]] = {}
    correlation_kind: ClassVar[int] = -1
    registered: ClassVar[bool] = False

    @classmethod
    def completed(cls, activities: Sequence[RawActivity]) -> None:
        """Copy bounded raw records while CUPTI still owns the activity objects."""
        if not cls.active:
            return
        target = cls.active[-1]
        with target.lock:
            # Tainted until every record converts, so a failed conversion leaves the collector
            # refusing its evidence rather than handing back a silently shortened trace.
            tainted, target.callback_failed = target.callback_failed, True
            target.dropped_records += target.correlations.absorb(activities, cls.correlation_kind)
            for record in [record for act in activities if (record := cls._copied(act, target.correlations))]:
                target.append(record)
            target.callback_failed = tainted

    @classmethod
    def register(cls) -> None:
        """Subscribe the buffer callbacks, once for the process."""
        if cls.registered:
            return
        api = bindings.cupti
        api.activity_register_callbacks(cls.requested, cls.completed)
        cls.domains[api.ActivityKind.RUNTIME] = api.CallbackDomain.RUNTIME_API
        cls.domains[api.ActivityKind.DRIVER] = api.CallbackDomain.DRIVER_API
        cls.correlation_kind = int(api.ActivityKind.EXTERNAL_CORRELATION)
        cls.registered = True

    @staticmethod
    def _copied(act: RawActivity, correlations: ExternalCorrelations) -> Record | None:
        """The record kept of one activity, None for a kind no capture enabled. A typed record takes the external id
        of the runtime call that issued it."""
        if act.kind == CONCURRENT_KERNEL:
            typed: KernelTrace | MemcpyTrace | MemsetTrace = KernelTrace.from_activity(act)
        elif act.kind == MEMCPY:
            typed = MemcpyTrace.from_activity(act)
        elif act.kind == MEMSET:
            typed = MemsetTrace.from_activity(act)
        elif act.kind not in Delivery.labels:
            return None
        else:
            return Delivery._generic(act)
        return replace(typed, external_id=correlations.take(getattr(act, "correlation_id", 0)))

    @staticmethod
    def _generic(act: RawActivity) -> RawGeneric:
        """One activity of a kind beyond kernel, copy and memset, kept for its deferred name."""
        return RawGeneric(
            kind_id=act.kind,
            kind=Delivery.labels[act.kind],
            name=getattr(act, "name", None),
            cbid=getattr(act, "cbid", None),
            start_ns=act.start,
            end_ns=act.end,
            correlation_id=getattr(act, "correlation_id", 0),
            device_id=getattr(act, "device_id", None),
            context_id=getattr(act, "context_id", None),
            stream_id=getattr(act, "stream_id", None),
        )

    @staticmethod
    def requested() -> tuple[int, int]:
        """The size of a buffer CUPTI asks for, and no record limit within it."""
        return _BUFFER_SIZE, 0
