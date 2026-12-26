import krn
from krn import Feature
from krn.hw.devices.probe import probe_compile


def test_every_device_answers_the_features_it_must_have_and_a_second_call_reads_memory() -> None:
    for device in krn.devices():
        found = probe_compile(device)
        assert found[Feature.SHARED_MEMORY] is True, (device.token, found)
        assert found[Feature.WARP_SHUFFLE] is True, (device.token, found)
        assert probe_compile(device) is found
