from ...dataclass import value


@value
class AirArgument:
    """The argument metadata Metal reads for one kernel argument. A buffer names its address space, its access and the
    element type."""

    type_name: str
    space: int | None = None
    access: str | None = None
    buffer_size: int | None = None
    scalar: str | None = None
    system: str | None = None

    @classmethod
    def written(cls, type_name: str, space: int) -> AirArgument:
        """A device buffer of `type_name` elements in `space` that the kernel reads and writes in place."""
        return cls(type_name=type_name, space=space, access="air.read_write")


@value
class Parameter:
    """A parameter of the function: its LLVM type text and the name it is read under, without the `%`. `air` is set only
    on AIR, where every argument carries its metadata."""

    type: str
    name: str
    air: AirArgument | None = None
    attributes: str = ""
    folded: str = ""
