import builtins

from .._internals.dataclass import value

PAYLOAD_RULE = (
    "a raise passes positional arguments only, each a number, a constant str or an f-string of numbers whose floats "
    "state a format ({x:.3f}), in at most errors.slots words"
)
REFUSED: dict[tuple[type[BaseException], ...], str] = {
    (BaseExceptionGroup, GeneratorExit, KeyboardInterrupt, StopAsyncIteration, StopIteration, SystemExit): (
        "host control flow"
    ),
    (BufferError, EOFError, MemoryError, NameError, RecursionError, ReferenceError, SystemError): "interpreter state",
    (ImportError, OSError): "host resources",
    (SyntaxError, UnicodeError, Warning): "text",
}


@value
class Reason:
    """Why a class cannot be raised on a device: `text` names the construct that cannot run there."""

    text: str


def is_builtin(cls: type) -> bool:
    """Whether cls is the interpreter's own class of that name, whose constructor is C code."""
    return getattr(builtins, cls.__name__, None) is cls


def device_safe(cls: type[BaseException]) -> Reason | None:
    """None when a kernel may raise cls on a device: a built-in error, or a subclass of one with no constructor of its
    own. Otherwise what cannot run there."""
    if not issubclass(cls, Exception):
        return Reason(text=f"{cls.__qualname__} is refused as host control flow")
    for refused, category in REFUSED.items():
        if issubclass(cls, refused):
            return Reason(text=f"{cls.__qualname__} is refused as {category}")
    for klass in cls.__mro__:
        if not is_builtin(klass) and (own := {"__init__", "__new__"} & vars(klass).keys()):
            return Reason(
                text=f"{klass.__qualname__}.{min(own)} is defined in Python, which cannot run on a device: pass the "
                "values as the arguments of the raise"
            )
    return None
