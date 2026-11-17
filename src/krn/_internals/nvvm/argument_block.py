"""The argument block of an AIR kernel: every number of a launch in one constant buffer of 8-byte words. A launch then
binds each tensor's buffer and one block, where one constant buffer a number cost a bind each: 12 binds took 27
microseconds a dispatch on the M4 Pro and two buffers with one block take 14 (2026-11-15). Metal binds buffer indices 0
to 30, so the buffers past the first 30 are entries too, each the buffer's GPU address. The entry block loads each entry
under its parameter's own name, so the body reads it as it reads an argument. The host fills the block and makes the
buffers it reaches resident (`krn.backends._metal`)."""

from krn._internals.dataclass import value

from .dialect import CONSTANT_SPACE, Dialect
from .names import llvm_name
from .parameter import AirArgument, Parameter

BIND_LIMIT = 31  # the buffer indices a kernel binds, 0 to 30 (`air.max_device_buffers`)
BOUND = BIND_LIMIT - 1  # the buffers a kernel with a block binds as arguments, which leaves the block an index
BLOCK = "krn.block"  # the block's parameter, named with a dot as the printer's other generated names are
WORD = 8  # bytes of one entry


@value
class Entry:
    """A parameter a kernel reads from the block: its name, the type the body reads it as, and the bytes a number
    occupies in its word. A buffer has size 0, since its word is its GPU address and its type is the pointer's.
    `folded` is the instruction that defines a number the kernel computes from its other entries: its word is unread."""

    name: str
    type: str
    size: int = 0
    folded: str = ""


@value
class ArgumentBlock:
    """The entries of one block, in the order the host fills them: entry `i` is word `i`."""

    entries: tuple[Entry, ...]

    def loads(self, dialect: Dialect) -> list[str]:
        """The entry block's definition of each entry under its parameter's name.

        A number is loaded as its own type from the start of its word, where the host wrote its low bytes. A buffer's
        word is loaded as an i64 and made a pointer. A folded number is defined by its instruction after the loads, the
        later entries first, since the stride of an axis is computed from the stride of the next one."""
        lines: list[str] = []
        block = f"%{llvm_name(BLOCK)}"
        for index, entry in enumerate(self.entries):
            if entry.folded:
                continue
            size = entry.size or WORD
            element = entry.type if entry.size else "i64"
            typed = dialect.element_type(CONSTANT_SPACE, element)
            base = f"%{llvm_name(f'{entry.name}.base')}"
            slot = f"%{llvm_name(f'{entry.name}.slot')}"
            name = f"%{llvm_name(entry.name)}"
            lines.append(f"  {base} = bitcast {dialect.pointer(CONSTANT_SPACE)} {block} to {typed}")
            lines.append(f"  {slot} = getelementptr {element}, {typed} {base}, i64 {index * WORD // size}")
            if entry.size:
                lines.append(f"  {name} = load {element}, {typed} {slot}, align {size}")
            else:
                word = f"%{llvm_name(f'{entry.name}.word')}"
                lines.append(f"  {word} = load i64, {typed} {slot}, align {WORD}")
                lines.append(f"  {name} = inttoptr i64 {word} to {entry.type}")
        folded = [f"  %{llvm_name(each.name)} = {each.folded}" for each in reversed(self.entries) if each.folded]
        return lines + folded

    def parameter(self, dialect: Dialect) -> Parameter:
        """The block's argument, after the buffers the kernel binds: one constant buffer of words."""
        air = AirArgument(
            type_name="ulong", space=CONSTANT_SPACE, access="air.read", buffer_size=WORD * len(self.entries)
        )
        return Parameter(type=dialect.pointer(CONSTANT_SPACE), name=BLOCK, air=air)


def split(parameters: tuple[Parameter, ...], dialect: Dialect) -> tuple[tuple[Parameter, ...], ArgumentBlock | None]:
    """The parameters Metal binds as arguments, and the block that carries the rest.

    On AIR every number is an entry, then each buffer past the `BOUND` that stay arguments, and the block is the last
    argument. A kernel with no number and at most `BIND_LIMIT` buffers has no block, and NVVM never has one: its
    parameters come back whole."""
    if not dialect.typed:
        return parameters, None
    numbers = tuple(parameter for parameter in parameters if _is_number(parameter))
    buffers = tuple(parameter for parameter in parameters if not _is_number(parameter))
    if not numbers and len(buffers) <= BIND_LIMIT:
        return parameters, None
    block = ArgumentBlock(entries=tuple(_entry(parameter) for parameter in (*numbers, *buffers[BOUND:])))
    return (*buffers[:BOUND], block.parameter(dialect)), block


def _entry(parameter: Parameter) -> Entry:
    """The block entry of a parameter that is a constant buffer of one scalar, or else a buffer."""
    match parameter.air:
        case AirArgument(scalar=str() as scalar, buffer_size=int() as size):
            return Entry(name=parameter.name, type=scalar, size=size, folded=parameter.folded)
        case _:
            return Entry(name=parameter.name, type=parameter.type)


def _is_number(parameter: Parameter) -> bool:
    return parameter.air is not None and parameter.air.scalar is not None
