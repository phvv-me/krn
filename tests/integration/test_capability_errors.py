"""Capability refusals on every device `krn.devices()` lists. A feature the target table does not list raises
`TargetError` naming the feature, the target and the alternative. A limit the target lacks raises `TargetError` with the
value it has, and a limit the probe cannot read raises `ProbeError` instead, so an unknown limit is never taken for a
pass."""

import re

import pytest

import krn
from krn import Feature
from krn.errors import ProbeError, TargetError


def test_a_feature_the_target_table_lacks_is_refused_by_name_with_the_alternative_on_every_device() -> None:
    for device in krn.devices():
        lacking = next(feature for feature in Feature if not device.target.has(feature))
        with pytest.raises(
            TargetError, match=re.escape(f"{lacking.value} is not available on {device.target.arch}")
        ) as refused:
            device.require(lacking, instead="use a copy")
        assert type(refused.value) is TargetError
        assert "Instead: use a copy" in str(refused.value)


def test_a_limit_below_the_need_or_unreadable_by_the_probe_is_refused_on_every_device() -> None:
    for device in krn.devices():
        has = device.adapter.limits.shared_memory_per_block
        needed = 65536 if has is None else 2 * has
        error_type, reason = (
            (ProbeError, f"cannot tell whether shared_memory_per_block >= {needed}")
            if has is None
            else (
                TargetError,
                f"shared_memory_per_block is not available on {device.target.arch}: {device.adapter.name} has {has}, "
                f"below the {needed} needed",
            )
        )
        with pytest.raises(error_type, match=re.escape(reason)) as refused:
            device.require_limit("shared_memory_per_block", needed, instead="smaller tile")
        assert type(refused.value) is error_type
        assert "Instead: smaller tile" in str(refused.value)
        if has is not None:
            device.require_limit("shared_memory_per_block", has, instead="smaller tile")
