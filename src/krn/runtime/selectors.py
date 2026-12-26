from dataclasses import is_dataclass
from functools import singledispatch
from typing import TYPE_CHECKING

import numpy as np

from .api import Device, Launch

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


type Bracketed = (
    Device | Launch | DataclassInstance | int | np.integer | float | str | slice | tuple[Bracketed, ...] | None
)


@singledispatch
def bracket_refusal(item: Bracketed) -> TypeError:
    """The refusal of a bracket item that is neither a launch geometry nor a tile size."""
    if isinstance(item, bool):
        return TypeError(f"brackets take tile sizes as ints, not the bool {item}; pass a bool by its name")
    if is_dataclass(item):
        return TypeError(
            f"brackets take no struct ({type(item).__name__}); pass it as an argument of the call, and tile sizes as "
            "ints in the brackets"
        )
    return TypeError(
        f"brackets take a launch geometry (Items or Blocks) and tile sizes as ints, not {type(item).__name__}"
    )


@bracket_refusal.register
def _(item: Device) -> TypeError:
    return TypeError(
        f"a call runs where its tensors live, and host arrays run on the current device, so {item} is no bracket item; "
        f"scope the call with `with device:`, or pass tensors made on {item}"
    )


@bracket_refusal.register
def _(item: slice | tuple) -> TypeError:
    return TypeError(
        f"{item!r} in brackets would be a search space of tile sizes, and krn searches nothing at run time: name one "
        "size an int, or leave the brackets out for the sizes the compiler's rules give"
    )
