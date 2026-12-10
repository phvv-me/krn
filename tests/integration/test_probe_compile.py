from pathlib import Path

import krn
from krn import Feature
from krn.hw.devices import probe
from krn.hw.devices.probe import probe_compile


def test_every_device_answers_the_features_it_must_have_and_a_second_call_reads_memory() -> None:
    for device in krn.devices():
        found = probe_compile(device)
        assert found[Feature.SHARED_MEMORY] is True, (device.token, found)
        assert found[Feature.WARP_SHUFFLE] is True, (device.token, found)
        assert probe_compile(device) is found


def test_a_feature_the_toolchain_compiles_is_a_feature_the_target_row_lists() -> None:
    for device in krn.devices():
        compiled = {feature for feature, found in probe_compile(device).items() if found}
        assert compiled <= {feature for feature in Feature if device.target.has(feature)}, device.token


def test_a_later_process_reads_the_answers_from_disk_without_compiling_again(tmp_path: Path) -> None:
    with krn.configure(**{"cache.dir": tmp_path}):
        probe.HELD.clear()
        measured = {device.token: probe_compile(device) for device in krn.devices()}
        records = {path: path.stat().st_mtime_ns for path in (tmp_path / "probe").glob("*.json")}
        probe.HELD.clear()
        assert {device.token: probe_compile(device) for device in krn.devices()} == measured
        assert {path: path.stat().st_mtime_ns for path in records} == records
        assert len(records) == len(measured)
