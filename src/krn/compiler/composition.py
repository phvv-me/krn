"""The composed IR of a kernel, cached by what its capture reads: the source of its file (or of the notebook cell or
`exec` text that defines it) and of the files that file imports, the constants it folds, the element types and struct
classes of its arguments, the target, the settings in force and `PYTHONBREAKPOINT`, which capture reads.
The operations a capture consulted are not in the key:
each cached capture records their versions, and is reused only while they hold. The `krn`
package's own sources are not in the source part: they change with the installed package, not during a run. A capture
reads no buffer contents and no array shape, so they are not in the key. Python object identity is not in it either:
launchers built separately from the same file, constants and settings share one capture, while a different declared
constant or an edited file does not. A Python
literal in a chain is source, so another literal is another capture; a value that changes between calls belongs in a
runtime scalar parameter, which one capture serves. The file path is in the key because the IR keeps source spans, so a
diagnostic names the file it was written in. A capture that fails is not stored, so its error comes back on every call
until the source is fixed."""

import hashlib
from collections.abc import Mapping
from functools import cached_property
from operator import itemgetter
from pathlib import Path
from types import FunctionType

from .._internals import operation
from .._internals.budget import BoundedMap, Stripes
from .._internals.dataclass import value
from ..facts.targets import Target
from ..runtime.settings import Settings, snapshot_scope
from .capture import Callee, ConstValues, Number, capture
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
    structs: Mapping[str, str]
    values: Mapping[str, Number]
    classes: Mapping[str, type[BaseException]]
    callees: Mapping[str, Callee]  # the kernel arguments by parameter name, each keyed by the source of its function
    operations: Mapping[str, FunctionType]  # the krn.math functions passed as arguments, by parameter name
    breakpoints: str | None  # PYTHONBREAKPOINT as capture reads it: `0` drops every breakpoint() of the kernel
    type_arguments: Mapping[str, Dtype]  # the type parameters the call names by keyword, such as `A=T.f16`
    site: Location | None = None  # the specialization body this capture reads, by its definition's file and line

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
                    _items(self.structs),
                    _items(self.values),
                    tuple((name, cls.__module__, cls.__qualname__) for name, cls in _items(self.classes)),
                    tuple((name, source_closure(callee.path), repr(callee)) for name, callee in _items(self.callees)),
                    tuple((name, op.__module__, op.__qualname__) for name, op in _items(self.operations)),
                    self.breakpoints,
                    _items(self.type_arguments),
                    self.site,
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
                structs=self.structs,
                values=self.values,
                target=self.target,
                arithmetic=self.arithmetic,
                classes=self.classes,
                callees=self.callees,
                operations=self.operations,
                type_arguments=self.type_arguments,
                site=self.site,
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
