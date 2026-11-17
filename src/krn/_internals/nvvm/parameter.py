"""A parameter of a printed function: its LLVM type text, the name it is read under, and on AIR the argument metadata of
the buffer or system value it binds to."""

from krn._internals.dataclass import value


@value
class AirArgument:
    """The argument metadata Metal reads for one kernel argument. A buffer names its address space, its access and the
    element type. A constant buffer holds one scalar of `scalar` LLVM type in `buffer_size` bytes, which the function
    loads on entry. A system value names the attribute Metal binds it to, such as `thread_position_in_grid`."""

    type_name: str
    space: int | None = None
    access: str | None = None
    buffer_size: int | None = None
    scalar: str | None = None
    system: str | None = None


@value
class Parameter:
    """A parameter of the function: its LLVM type text and the name it is read under, without the `%`. `air` is set
    only on AIR, where every argument carries its metadata. `attributes` are the LLVM parameter attributes of the entry
    signature (such as `noalias nocapture`, with a leading space); a function type in metadata carries the type alone.
    `folded` is the instruction that defines a constant-buffer scalar in the entry block in place of its load, for a
    value the kernel can compute from its other arguments.
    """

    type: str
    name: str
    air: AirArgument | None = None
    attributes: str = ""
    folded: str = ""
