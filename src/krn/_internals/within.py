from types import TracebackType


class Within[O, V]:
    """Gives an attribute of `owner` a value while a block runs, and then what it held before.

    The compiler opens such a block for each operation, where one made by `contextmanager` takes three times as long."""

    __slots__ = ("_before", "_name", "_owner", "_value")

    def __init__(self, owner: O, name: str, value: V) -> None:
        self._owner, self._name, self._value = owner, name, value

    def __enter__(self) -> None:
        self._before: V = getattr(self._owner, self._name)
        setattr(self._owner, self._name, self._value)

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        setattr(self._owner, self._name, self._before)
