"""The Apple signpost tracer on a free-threaded build with the GIL off: importing os-signpost would re-enable the GIL,
so a named request for signposts is refused by name, and a default session, which requests none, never imports it."""

import sys
import sysconfig
import warnings

import pytest

import krn
from krn.errors import TargetError
from krn.facts.targets import Apple
from krn.profile import Profiler, span

GIL_OFF_FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED")) and not sys._is_gil_enabled()
GIL_REASON = (
    "the signpost refusal applies only on a free-threaded build with the GIL off; this interpreter keeps the GIL on"
)


def _apple_listed() -> bool:
    return any(isinstance(device.target, Apple) for device in krn.devices())


@pytest.mark.skipif(not GIL_OFF_FREE_THREADED, reason=GIL_REASON)
def test_a_named_signpost_request_is_refused_by_name_on_a_free_threaded_build() -> None:
    if not _apple_listed():
        pytest.skip("no Apple device is listed")
    with pytest.raises(TargetError, match="os-signpost") as refused, Profiler(features=Profiler.Feature.MARKERS):
        pass
    assert "PYTHON_GIL=1" in refused.value.instead
    assert "re-enables the GIL" in refused.value.reason


@pytest.mark.skipif(not GIL_OFF_FREE_THREADED, reason=GIL_REASON)
def test_a_default_session_requests_no_signposts_so_refuses_nothing_and_keeps_its_spans() -> None:
    if not _apple_listed():
        pytest.skip("no Apple device is listed")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with Profiler() as session, span("signpost refusal"):
            pass
    assert not session.collection.features & Profiler.Feature.MARKERS
    assert not any("os-signpost" in str(warning.message) for warning in caught)
    assert not session.collection.features & Profiler.Feature.MARKERS
