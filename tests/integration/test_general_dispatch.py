from collections.abc import Callable

import pytest

from krn.facts.targets import Target
from krn.lib import general


def test_first_dispatch_leaves_the_selected_implementations_output(monkeypatch: pytest.MonkeyPatch) -> None:
    output = [0]

    @general.General
    def operation() -> list[int]:
        output[0] = 1
        return output

    @operation.on(Target)
    def specialized() -> list[int]:
        output[0] = 2
        return output

    def equal_time(run: Callable[[], None], wait: Callable[[], None]) -> float:
        run()
        return 1.0

    monkeypatch.setattr(general, "_fastest", equal_time)
    assert operation()[0] == 2
    assert operation.label() == "specialized"
    assert operation()[0] == 2
