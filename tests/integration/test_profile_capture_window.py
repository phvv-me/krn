import numpy as np

import krn
from krn.profile import Profiler

from ..kernels import apple_debug as kernels


def test_a_capture_window_holds_exactly_the_kernels_its_work_launched(device) -> None:
    x = krn.tensor(np.arange(1 << 16, dtype=np.float32), device=device)
    kernels.doubled(x)
    device.sync()

    def five_launches() -> None:
        for _ in range(5):
            kernels.doubled(x)
        device.sync()

    _, first = Profiler.capture(five_launches)
    _, second = Profiler.capture(five_launches)
    assert [record.name for record in first.kernels] == ["doubled"] * 5
    assert len(first.launch_spans) == 5
    assert len(second.kernels) == 5
    assert {record.external_id for record in second.kernels}.isdisjoint(record.external_id for record in first.kernels)
