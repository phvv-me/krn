import mpmath as mp
import numpy as np
import pytest

import krn
from krn import Feature
from krn.errors import TargetError
from krn.math import pbwa

X = np.array([-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0])


def _truth(a: float, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with mp.workdps(30):
        aa = mp.mpf(a)
        values = [float(mp.pcfw(aa, mp.mpf(x))) for x in xs]
        slopes = [float(mp.diff(lambda t: mp.pcfw(aa, t), mp.mpf(x))) for x in xs]
    return np.array(values), np.array(slopes)


@pytest.mark.parametrize("a", (-4.0, -2.0, 0.0, 1.0, 2.0))
def test_pbwa_matches_mpmath_on_every_device(a: float) -> None:
    want_w, want_p = _truth(a, X)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            got_w, got_p = pbwa(a, X, dtype=np.float64, device=device)
            for got, want in ((got_w, want_w), (got_p, want_p)):
                flat = got.numpy().astype(np.float64)
                assert np.all(np.abs(flat - want) <= 1e-9 * np.maximum(np.abs(want), 1.0)), (a, device.alias)
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                pbwa(a, X, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize(("a", "x"), ((3.0, 1.0), (-5.0, 1.0), (0.5, 7.0)))
def test_pbwa_is_nan_outside_the_validated_region(a: float, x: float) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        value, slope = pbwa(a, np.array([x]), dtype=np.float64, device=device)
        assert np.isnan(value.numpy()).all() and np.isnan(slope.numpy()).all(), (a, x)


@pytest.mark.parametrize("a", (-4.0, -2.0, 0.0, 1.0, 2.0))
def test_pbwa_matches_mpmath_in_float32_on_every_device(a: float) -> None:
    want_w, want_p = _truth(a, X)
    for device in krn.devices():
        got_w, got_p = pbwa(a, X, dtype=np.float32, device=device)
        for got, want in ((got_w, want_w), (got_p, want_p)):
            flat = got.numpy().astype(np.float64)
            assert np.all(np.abs(flat - want) <= 2e-3 * np.maximum(np.abs(want), 1.0)), (a, device.alias)
