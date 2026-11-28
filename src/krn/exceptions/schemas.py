"""Construction schemas of the builtin exception classes a kernel may raise.

A device passes the recorded arguments to the constructor positionally and unchanged, which is what Python does for the
same call, so `args`, `code`, `errno`, `value` and the repr of a rebuilt error are Python's own. A schema only bounds
the positional count, where the constructor rejects more or documents a bound. A builtin missing here cannot be raised.
ADMITTED names the builtins a kernel may raise and catch; REFUSED gives the category of every other builtin.
"""

import builtins
from enum import StrEnum, auto

from .._internals.dataclass import value


def is_builtin(cls: type) -> bool:
    """Whether cls is the interpreter's own class of that name, whose constructor is C code."""
    return getattr(builtins, cls.__name__, None) is cls


@value
class Schema:
    """The positional arguments a builtin constructor takes from a device: at most `most`, any count when None."""

    most: int | None = None

    def accepts(self, count: int) -> bool:
        return self.most is None or count <= self.most


_ANY = Schema()
_ONE = Schema(most=1)
_OS = Schema(most=5)
# BlockingIOError's third argument, characters_written, must be an int, which a device's float or bool would violate.
_BLOCKING = Schema(most=2)

SCHEMAS: dict[type[BaseException], Schema] = {
    BaseException: _ANY,
    Exception: _ANY,
    GeneratorExit: _ANY,
    KeyboardInterrupt: _ANY,
    SystemExit: _ANY,
    ArithmeticError: _ANY,
    FloatingPointError: _ANY,
    OverflowError: _ANY,
    ZeroDivisionError: _ANY,
    AssertionError: _ANY,
    AttributeError: _ANY,
    BufferError: _ANY,
    EOFError: _ANY,
    ImportError: _ANY,
    ModuleNotFoundError: _ANY,
    LookupError: _ANY,
    IndexError: _ANY,
    KeyError: _ANY,
    MemoryError: _ANY,
    NameError: _ANY,
    UnboundLocalError: _ANY,
    OSError: _OS,
    BlockingIOError: _BLOCKING,
    ChildProcessError: _OS,
    ConnectionError: _OS,
    BrokenPipeError: _OS,
    ConnectionAbortedError: _OS,
    ConnectionRefusedError: _OS,
    ConnectionResetError: _OS,
    FileExistsError: _OS,
    FileNotFoundError: _OS,
    InterruptedError: _OS,
    IsADirectoryError: _OS,
    NotADirectoryError: _OS,
    PermissionError: _OS,
    ProcessLookupError: _OS,
    TimeoutError: _OS,
    ReferenceError: _ANY,
    RuntimeError: _ANY,
    NotImplementedError: _ANY,
    RecursionError: _ANY,
    StopAsyncIteration: _ANY,
    StopIteration: _ANY,
    SyntaxError: _ONE,
    IndentationError: _ONE,
    TabError: _ONE,
    SystemError: _ANY,
    TypeError: _ANY,
    ValueError: _ANY,
    UnicodeError: _ANY,
    Warning: _ANY,
    UserWarning: _ANY,
    DeprecationWarning: _ANY,
    PendingDeprecationWarning: _ANY,
    SyntaxWarning: _ANY,
    RuntimeWarning: _ANY,
    FutureWarning: _ANY,
    ImportWarning: _ANY,
    UnicodeWarning: _ANY,
    BytesWarning: _ANY,
    ResourceWarning: _ANY,
    EncodingWarning: _ANY,
}


class Category(StrEnum):
    """Why a builtin a kernel may not raise is refused, in the words the refusal text uses."""

    HOST_CONTROL = "host control flow"
    INTERPRETER_STATE = "interpreter state"
    HOST_RESOURCES = "host resources"
    TEXT = auto()


ADMITTED: frozenset[type[Exception]] = frozenset(
    {
        Exception,
        ArithmeticError,
        FloatingPointError,
        OverflowError,
        ZeroDivisionError,
        AssertionError,
        AttributeError,
        LookupError,
        IndexError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        NotImplementedError,
    }
)

# The REPL's SyntaxError for unfinished input: a builtin that typeshed does not declare, so it is looked up by name.
INCOMPLETE_INPUT = vars(builtins)["_IncompleteInputError"]

REFUSED: dict[type[BaseException], Category] = {
    **dict.fromkeys(
        (
            BaseException,
            BaseExceptionGroup,
            ExceptionGroup,
            GeneratorExit,
            KeyboardInterrupt,
            StopAsyncIteration,
            StopIteration,
            SystemExit,
        ),
        Category.HOST_CONTROL,
    ),
    **dict.fromkeys(
        (
            BufferError,
            EOFError,
            MemoryError,
            NameError,
            PythonFinalizationError,
            RecursionError,
            ReferenceError,
            SystemError,
            UnboundLocalError,
        ),
        Category.INTERPRETER_STATE,
    ),
    **dict.fromkeys(
        (
            BlockingIOError,
            BrokenPipeError,
            ChildProcessError,
            ConnectionAbortedError,
            ConnectionError,
            ConnectionRefusedError,
            ConnectionResetError,
            FileExistsError,
            FileNotFoundError,
            ImportError,
            InterruptedError,
            IsADirectoryError,
            ModuleNotFoundError,
            NotADirectoryError,
            OSError,
            PermissionError,
            ProcessLookupError,
            TimeoutError,
        ),
        Category.HOST_RESOURCES,
    ),
    **dict.fromkeys(
        (
            IndentationError,
            SyntaxError,
            TabError,
            INCOMPLETE_INPUT,
            UnicodeDecodeError,
            UnicodeEncodeError,
            UnicodeError,
            UnicodeTranslateError,
            Warning,
            BytesWarning,
            DeprecationWarning,
            EncodingWarning,
            FutureWarning,
            ImportWarning,
            PendingDeprecationWarning,
            ResourceWarning,
            RuntimeWarning,
            SyntaxWarning,
            UnicodeWarning,
            UserWarning,
        ),
        Category.TEXT,
    ),
}
