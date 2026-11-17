"""Capability refusals on every device `krn.devices()` lists. A feature the target table does not list raises
`TargetError` naming the feature, the target and the alternative. A limit the target lacks raises `TargetError` with the
value it has, and a limit the probe cannot read raises `ProbeError` instead, so an unknown limit is never taken for a
pass."""

import re

import pytest

import krn
from krn import Feature
from krn.errors import ProbeError, TargetError

LIMIT_REFUSAL = {
    "apple_m4": (
        TargetError,
        "shared_memory_per_block is not available on apple_m4: Apple M4 Pro has 32768, below the 65536 needed",
    ),
    "neon": (ProbeError, "cannot tell whether shared_memory_per_block >= 65536"),
}


def test_a_feature_the_target_table_lacks_is_refused_by_name_with_the_alternative_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(
            TargetError, match=re.escape(f"async_copy is not available on {device.target.arch}")
        ) as refused:
            device.require(Feature.ASYNC_COPY, instead="use a copy")
        assert type(refused.value) is TargetError
        assert "Instead: use a copy" in str(refused.value)


def test_a_limit_below_the_need_or_unreadable_by_the_probe_is_refused_on_every_device() -> None:
    for device in krn.devices():
        error_type, reason = LIMIT_REFUSAL[device.target.arch]
        with pytest.raises(error_type, match=re.escape(reason)) as refused:
            device.require_limit("shared_memory_per_block", 65536, instead="smaller tile")
        assert type(refused.value) is error_type
        assert "Instead: smaller tile" in str(refused.value)
