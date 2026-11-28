from dataclasses import MISSING, Field, dataclass, field, fields
from typing import ClassVar, Never, cast, dataclass_transform


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(field,))
def value[C: type](cls: C) -> C:
    """A frozen value type with keyword-only fields."""
    return cast(C, dataclass(frozen=True, kw_only=True)(cls))


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
def node[C: type](cls: C) -> C:
    """A frozen slotted IR node or record."""
    return cast(C, dataclass(frozen=True, slots=True)(cls))


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(field,))
class Record:
    """A frozen keyword-only value type by inheritance, for the subclasses of an ABC that repeat value boilerplate.

    Abstract methods are enforced by the ABC the subclass also names (`class Adapter(Record, ABC)`), so the base
    itself stays a plain dataclass. It cannot take `slots` (IR nodes stay `@node`), and it must not combine with
    `patos.Registry`, which writes a `name` class attribute into every subclass.
    """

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
