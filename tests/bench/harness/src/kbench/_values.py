"""The dataclass shapes kbench uses: `value` is a frozen record whose fields are keyword-only, and `node` is a frozen
slotted record, as krn's house helpers are."""

from dataclasses import dataclass, field
from typing import cast, dataclass_transform


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(field,))
def value[C: type](cls: C) -> C:
    """A frozen value type with keyword-only fields."""
    # the checker cannot see that dataclass returns the class it was given
    return cast(C, dataclass(frozen=True, kw_only=True)(cls))


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
def node[C: type](cls: C) -> C:
    """A frozen slotted record, built in bulk."""
    # the checker cannot see that dataclass returns the class it was given
    return cast(C, dataclass(frozen=True, slots=True)(cls))


type Param = int | float | str | bool | list[Param]
"""A value a problem's `params` table gives its versions and its reference."""
