"""What the brackets of a kernel name: one device, one launch geometry or one declared configuration, never a mix."""

from typing import TYPE_CHECKING

from .api import Device, Launch

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


type Bracketed = Device | Launch | DataclassInstance | int | float | str | tuple[Bracketed, ...] | None


def bracket_refusal(item: Bracketed) -> TypeError:
    """The refusal of a bracket item that is no device, launch geometry or declared record.

    A bare number names no device and a tuple mixes selectors, so both are refused with the form that does name one.
    A `Const` value is never a bracket item: it is named in the call, and the refusal of a bare number says so.
    """
    match item:
        case tuple():
            return TypeError(
                "brackets take one device, one launch geometry or one configuration, not a tuple; "
                "pass the rest in the call"
            )
        case int():
            return TypeError(
                f"a bare integer names no device; select one with krn.device({item}), or pass a `Const` value "
                "by its parameter name in the call"
            )
        case _:
            return TypeError(
                f"brackets take a device from krn.device(id), a launch geometry (Items or Blocks) or a declared "
                f"configuration record, not {type(item).__name__}"
            )
