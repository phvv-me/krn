import pytest

pytest.importorskip("kbench")

from kbench.host import UNKNOWN_MACHINE

import krn
from krn.profile.bench.host import KrnHost


def test_the_krn_host_machine_names_its_card_on_every_device() -> None:
    for device in krn.devices():
        assert KrnHost(device).machine.hardware_id == device.token


def test_a_machine_that_cannot_name_its_card_says_unknown() -> None:
    assert UNKNOWN_MACHINE.hardware_id == "unknown"
