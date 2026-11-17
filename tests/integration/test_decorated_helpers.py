"""A decorated helper is refused by name on every device `krn.devices()` lists, whether the kernel calls it from its own
module or imports it: a decorator returns another function, so krn never expands the undecorated body."""

import pytest

import krn
from krn.debug import capture
from krn.errors import CaptureError
from tests.kernels import decorated_callers as callers


def test_a_decorated_helper_is_refused_by_name_with_the_kernel_advice_on_every_device() -> None:
    for device in krn.devices():
        for entry in (callers.entry_same_module, callers.entry_imported):
            with pytest.raises(CaptureError, match="decorated") as refused:
                capture(entry, target=device)
            assert "decorate it with @kernel" in str(refused.value), str(refused.value)
