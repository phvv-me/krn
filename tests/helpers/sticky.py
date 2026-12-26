import pytest

from krn._internals.driver import CUDAError

STICKY_EXIT = 70


def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """End the session at an error that leaves the CUDA context unusable. Every later test would fail with it."""
    if call.excinfo is not None and isinstance(error := call.excinfo.value, CUDAError) and error.sticky:
        reason = str(error).partition("\n")[0]
        pytest.exit(f"sticky CUDA error: {item.nodeid} ({call.when}): {reason}", returncode=STICKY_EXIT)
