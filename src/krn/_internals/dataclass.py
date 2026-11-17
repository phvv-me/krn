"""The dataclass shapes krn uses, so a type states its kind once.

`@value` is a value type: a frozen record whose fields are keyword-only. Its invariants go in `__post_init__` and its
derived facts in `functools.cached_property`, which needs a `__dict__`, so a value type has no slots. `Record` is a
value type that subclasses an ABC: the subclass needs no decorator, and its repr lists only the fields that differ
from their defaults. `@node` is an IR node or a small record built in bulk: frozen and slotted, so it has no
`__dict__`. Any other spelling keeps its explicit `@dataclass(...)`, since its arguments are the point.
"""

from dataclasses import MISSING, Field, dataclass, field, fields
from typing import ClassVar, Never, cast, dataclass_transform


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(field,))
def value[C: type](cls: C) -> C:
    """A frozen value type with keyword-only fields."""
    # the checker cannot see that dataclass returns the class it was given
    return cast(C, dataclass(frozen=True, kw_only=True)(cls))


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
def node[C: type](cls: C) -> C:
    """A frozen slotted IR node or record."""
    # the checker cannot see that dataclass returns the class it was given
    return cast(C, dataclass(frozen=True, slots=True)(cls))


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(field,))
class Record:
    """A frozen keyword-only value type by inheritance, for the subclasses of an ABC that repeat value boilerplate.

    Abstract methods are enforced by the ABC the subclass also names (`class Adapter(Record, ABC)`), so the base
    itself stays a plain dataclass. It cannot take `slots` (IR nodes stay `@node`), and it must not combine with
    `patos.Registry`, which writes a `name` class attribute into every subclass.
    """

    # what `fields` reads, declared because __init_subclass__ makes each subclass a dataclass the checker cannot see.
    # The DataclassInstance protocol declares Field[Any]; Never satisfies it under gradual typing, and no Any is
    # written.
    __dataclass_fields__: ClassVar[dict[str, Field[Never]]]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        dataclass(frozen=True, kw_only=True, repr=False)(cls)

    def __repr__(self) -> str:
        shown = [
            f"{f.name}={current!r}" for f in fields(self) if f.repr and _differs(current := getattr(self, f.name), f)
        ]
        return f"{type(self).__name__}({', '.join(shown)})"


def _differs[T](current: T, f: Field[T]) -> bool:
    """Whether a value is off its field's default; a required field, which has none, always shows."""
    if f.default_factory is not MISSING:
        return current != f.default_factory()
    return f.default is MISSING or current != f.default
