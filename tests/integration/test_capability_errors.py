import pytest

import krn
from krn.errors import ProbeError, TargetError


def test_a_limit_that_a_device_does_not_meet_is_refused_on_every_device() -> None:
    for device in krn.devices():
        has = device.adapter.limits.shared_memory_per_block
        with pytest.raises(ProbeError if has is None else TargetError, match="smaller tile"):
            device.require_limit("shared_memory_per_block", 2 * (has or 32768), instead="smaller tile")
        if has is not None:
            device.require_limit("shared_memory_per_block", has, instead="smaller tile")
