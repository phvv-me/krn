import builtins
from enum import StrEnum, auto


def is_builtin(cls: type) -> bool:
    """Whether cls is the interpreter's own class of that name, whose constructor is C code."""
    return getattr(builtins, cls.__name__, None) is cls


class Category(StrEnum):
    """Why a builtin a kernel may not raise is refused, in the words the refusal text uses."""

    HOST_CONTROL = "host control flow"
    INTERPRETER_STATE = "interpreter state"
    HOST_RESOURCES = "host resources"
    TEXT = auto()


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
