import time
from collections.abc import Callable

import pytest

import krn
from krn.facts.targets import Target
from krn.lib import general
from krn.lib.constants import CONTEST_MILLISECONDS, MILLISECONDS_PER_SECOND


def test_first_dispatch_leaves_the_selected_implementations_output(monkeypatch: pytest.MonkeyPatch) -> None:
    output = [0]

    @general.General
    def operation() -> int:
        output[0] = 1
        return output[0]

    @operation.on(Target)
    def specialized() -> int:
        output[0] = 2
        return output[0]

    def equal_time(run: Callable[[], None], wait: Callable[[], None], first: float) -> float:
        return 1.0

    monkeypatch.setattr(general, "_fastest", equal_time)
    assert (operation(), output[0]) == (2, 2)
    assert operation.label() == "specialized"
    assert (operation(), output[0]) == (2, 2)


def test_a_first_body_past_the_contest_bound_is_kept_without_running_the_later_ones_on_every_device() -> None:
    ran: list[str] = []

    @general.General
    def operation() -> None:
        ran.append("ours")

    @operation.on(Target)
    def specialized() -> None:
        time.sleep(2 * CONTEST_MILLISECONDS / MILLISECONDS_PER_SECOND)
        ran.append("specialized")

    for device in krn.devices():
        with device:
            operation()
            assert operation.label() == "specialized", device
            operation.plan()
        assert set(ran) == {"specialized"}, (device, ran)
