import time

import pytest

import krn
from krn.facts.targets import Target
from krn.lib import general
from krn.lib.constants import CONTEST_MILLISECONDS, MILLISECONDS_PER_SECOND

SLOWER = 5e-4  # seconds the slower body sleeps a call: far above a no-op's call, far below the contest's bound


@pytest.mark.parametrize("slower", ["ours", "specialized"])
def test_the_first_call_returns_and_leaves_the_output_of_the_body_it_selects_on_every_device(slower: str) -> None:
    """The contest times the bodies' rounds in turn, so the body that ran last may be either: the output that stands
    after the first call is still the selected body's."""
    faster, output = "ours" if slower == "specialized" else "specialized", [""]
    for device in krn.devices():

        def ran(label: str) -> str:
            if label == slower:
                time.sleep(SLOWER)
            output[0] = label
            return label

        @general.General
        def operation() -> str:
            return ran("ours")

        @operation.on(Target)
        def specialized() -> str:
            return ran("specialized")

        with device:
            assert (operation(), output[0]) == (faster, faster), device
            assert operation.label() == faster, device
            assert (operation(), output[0]) == (faster, faster), device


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
