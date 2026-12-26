import hashlib
from collections.abc import Mapping
from functools import cached_property
from operator import itemgetter
from pathlib import Path
from types import FunctionType, MappingProxyType

from .._internals import operation
from .._internals.dataclass import value
from ..facts.targets import Target
from ..runtime.budget import BoundedMap, Stripes
from ..runtime.settings import Settings, snapshot_scope
from .builder.values import Callee, ConstValues, Number
from .capture import capture
from .dtypes import Arithmetic, Dtype
from .ir import Kernel
from .source import Location, bound_closure, source_closure

COMPOSED: BoundedMap[str, Composed] = BoundedMap()
BUILDS = Stripes()


def _items[V](mapping: Mapping[str, V]) -> tuple[tuple[str, V], ...]:
    """The entries of a mapping by key, so that equal mappings in any insertion order give one tuple."""
    return tuple(sorted(mapping.items(), key=itemgetter(0)))


@value
class Composed:
    """A capture kept by its key, with the operation tables it consulted at their versions: it is reused only while
    those versions hold (BL2, M-2), so a registration changes only the captures that consulted the operation."""

    kernel: Kernel
    stamp: operation.Stamp


@value
class Composition:
    """One capture: the `@kernel` function `name` in the file at `path`, with the arguments of `capture`, under
    `settings`."""

    path: Path
    name: str
    target: Target
    arithmetic: Arithmetic
    settings: Settings
    consts: ConstValues
    dtypes: Mapping[str, Dtype]
    ranks: Mapping[str, int]
    numbers: Mapping[str, Dtype]
    structs: Mapping[str, str]
    values: Mapping[str, Number]
    classes: Mapping[str, type[BaseException]]
    callees: Mapping[str, Callee]
    operations: Mapping[str, FunctionType]
    breakpoints: str | None
    type_arguments: Mapping[str, Dtype]
    site: Location | None = None
    filled: frozenset[str] = frozenset()
    absent: frozenset[str] = frozenset()
    methods: Mapping[str, str] = MappingProxyType({})

    @cached_property
    def key(self) -> str:
        """A digest of every input, normalized: values by their repr, so `0.0`, `-0.0` and `0` differ, classes by their
        qualified name, and the source by the digest of each file it reaches."""
        return hashlib.sha256(
            repr(
                (
                    source_closure(self.path),
                    bound_closure(self.path),
                    self.name,
                    repr(self.target),
                    self.arithmetic.value,
                    self.settings.key,
                    tuple((arg, _items(fields)) for arg, fields in _items(self.consts)),
                    _items(self.dtypes),
                    _items(self.ranks),
                    _items(self.numbers),
                    _items(self.structs),
                    _items(self.values),
                    tuple((name, cls.__module__, cls.__qualname__) for name, cls in _items(self.classes)),
                    tuple((name, source_closure(callee.path), repr(callee)) for name, callee in _items(self.callees)),
                    tuple((name, op.__module__, op.__qualname__) for name, op in _items(self.operations)),
                    self.breakpoints,
                    _items(self.type_arguments),
                    self.site,
                    sorted(self.filled),
                    sorted(self.absent),
                    _items(self.methods),
                )
            ).encode()
        ).hexdigest()

    def capture(self) -> Kernel:
        with snapshot_scope(self.settings):
            return capture(
                self.path,
                self.name,
                consts=self.consts,
                dtypes=self.dtypes,
                ranks=self.ranks,
                numbers=self.numbers,
                structs=self.structs,
                values=self.values,
                target=self.target,
                arithmetic=self.arithmetic,
                classes=self.classes,
                callees=self.callees,
                operations=self.operations,
                type_arguments=self.type_arguments,
                site=self.site,
                filled=self.filled,
                absent=self.absent,
                methods=self.methods,
            )


def composed(composition: Composition) -> Kernel:
    """The IR of `composition`: found under its key while the operations it consulted are unchanged, else captured once
    behind the build lock of that key. Either way the operations it consulted are recorded for the caller."""
    key = composition.key
    with BUILDS(key):
        if key in COMPOSED and operation.current(COMPOSED[key].stamp):
            found = COMPOSED[key]
        else:
            with operation.recording() as consulted:
                kernel = composition.capture()
            found = Composed(kernel=kernel, stamp=operation.stamp_of(consulted))
            COMPOSED[key] = found
    operation.replay(found.stamp)
    return found.kernel
