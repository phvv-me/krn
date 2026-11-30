import ml_dtypes
import numpy as np
import pytest

import krn
from krn.facts.targets import Apple
from krn.lib import engines
from krn.lib.candidates import NoCandidate

BOUND = 2e-3  # of the largest entry: a float16 result rounds to 2^-11 of it


def _tensors(device: krn.host.Device, dtype: type) -> tuple:
    rng = np.random.default_rng(3)
    a_host, b_host = rng.uniform(-1, 1, (256, 128)).astype(dtype), rng.uniform(-1, 1, (128, 256)).astype(dtype)
    return krn.tensor(a_host, device=device), krn.tensor(b_host, device=device), a_host, b_host


def test_a_device_lists_the_matrix_engines_its_target_has() -> None:
    """The engines come from the target's facts: an NVIDIA GPU has tensor cores, an Apple GPU the simdgroup matrix and
    where the library has it the Neural Engine, and a CPU none."""
    for device in krn.devices():
        names = [each.name for each in engines.engines(device)]
        target = device.target
        if isinstance(target, Apple):
            assert names[0] == "simdgroup matrix", names
            assert ("neural engine" in names) == ("npu" in target.libraries), names
        elif target.tensor_core:
            assert names == ["tensor core"], names
        else:
            assert names == [], names


def test_a_product_runs_on_each_engine_a_device_has_and_says_which_instruction() -> None:
    """`matmul(engine=...)` multiplies on the unit it names, agrees with NumPy, and `explain` names the unit and what it
    forms the product with."""
    for device in krn.devices():
        for engine in engines.engines(device):
            if ("f16", "f16") not in {(left, right) for left, right, _ in engine.pairs}:
                continue
            a, b, a_host, b_host = _tensors(device, np.float16)
            out = engines.matmul(a, b, engine=engine.name)
            want = a_host.astype(np.float64) @ b_host.astype(np.float64)
            error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
            assert error < BOUND, (device, engine.name, error)
            said = engines.explain(a, b, engine=engine.name)
            assert said.startswith(engine.name), said
            if engine.name == "tensor core":
                assert "mma.sync" in said, said


def test_an_engine_is_refused_by_name_where_the_device_has_none_or_it_does_not_take_the_types() -> None:
    """A name no engine of the device has is refused with the names it has, and a pair of types an engine does not
    multiply is refused with the pairs it does."""
    for device in krn.devices():
        a, b, *_ = _tensors(device, np.float16)
        with pytest.raises(NoCandidate, match="no matrix engine called 'nonesuch'"):
            engines.matmul(a, b, engine="nonesuch")
        for engine in engines.engines(device):
            if engine.name == "neural engine":
                wide, wide_b, *_ = _tensors(device, np.float32)
                with pytest.raises(NoCandidate, match="f16 by f16"):
                    engines.matmul(wide, wide_b, engine=engine.name)
            if engine.name == "simdgroup matrix":
                bytes_, bytes_b, *_ = _tensors(device, ml_dtypes.float8_e4m3fn)
                with pytest.raises(NoCandidate, match="simdgroup matrix"):
                    engines.matmul(bytes_, bytes_b, engine=engine.name)
