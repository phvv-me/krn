import pytest

import krn
from krn.debug import capture
from krn.errors import CaptureError

from ..kernels import decorated_callers as callers


def test_a_decorated_helper_is_refused_by_name_with_the_kernel_advice_on_every_device() -> None:
    for device in krn.devices():
        for entry in (callers.entry_same_module, callers.entry_imported):
            with pytest.raises(CaptureError, match="decorated") as refused:
                capture(entry, target=device)
            assert "decorate it with @kernel" in str(refused.value), str(refused.value)
