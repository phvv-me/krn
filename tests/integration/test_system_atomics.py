"""A system-scope atomic reaches host memory coherently, and no target row lists that capability yet, so every device
refuses the kernel by name at capture, before any submission, and the refusal names the way out."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.lang.nv import atomic_system


@kernel
def system_add(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        atomic_system.add(out[0], x[i])


@pytest.mark.hardware
def test_a_system_scope_atomic_is_refused_by_name_on_every_listed_device() -> None:
    for device in krn.devices():
        x = krn.tensor(np.arange(8, dtype=np.uint32), device=device)
        out = krn.tensor(np.zeros(1, dtype=np.uint32), device=device)
        with pytest.raises(TargetError, match="system-scope atomic reaches host memory coherently") as refusal:
            device.launcher(system_add, Items(8))(x, out)
        assert "Instead:" in str(refusal.value)
        assert out.numpy()[0] == 0
