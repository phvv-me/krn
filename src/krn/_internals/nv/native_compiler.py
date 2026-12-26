from ..dataclass import value


@value
class Sass:
    """A SASS listing and the version line of the nvdisasm that wrote it, so a listing from another tool is derived
    again."""

    tool: str
    text: str


@value
class Starved:
    """A link that leaves a multiprocessor few of its threads, as a relink for a launch whose blocks wait reads it.

    A block has `threads` and `shared` bytes, static and dynamic, a multiprocessor holds `held` blocks of the link at
    once, and a thread of it has `local` stack and local bytes."""

    threads: int
    shared: int
    held: int
    local: int


@value
class Build:
    """What one compile of a kernel leaves: its PTX, its linked cubin and the SASS of that cubin once derived.

    `starved` is set where a launch of more blocks than the multiprocessors hold may do better on another link
    (`CoreCompiler.crowded`)."""

    ptx: str
    cubin: bytes
    sass: Sass | None = None
    starved: Starved | None = None


@value
class Linked:
    """A build and the linker's report of it, each the most any of its functions takes.

    `registers` a thread, `shared` the static shared bytes of a block and `local` the stack and local bytes of a
    thread, which a spill grows. A report without them, as the driver's own linker writes, leaves each 0."""

    build: Build
    registers: int
    shared: int
    local: int
