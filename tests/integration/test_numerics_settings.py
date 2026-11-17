"""The flat numerical settings: `configure` scopes a reproducibility and an invariance choice that restores on exit, a
choice outside its set is refused by name, an invariance bit outside the flag is refused, and no setting is a fast-math
switch. The settings are not device-specific, so the cases run without a launch."""

import dataclasses

import pytest

import krn
from krn import Invariance, Reproducibility
from krn.errors import SettingError
from krn.runtime.settings import current_settings


def test_configure_scopes_the_reproducibility_and_restores_native_on_exit() -> None:
    with krn.configure(reproducibility="repeatable", invariance=Invariance.TILING | Invariance.PARTITION):
        numerics = current_settings().numerics
        assert numerics.reproducibility is Reproducibility.REPEATABLE
        assert numerics.invariance == Invariance.TILING | Invariance.PARTITION
    assert current_settings().numerics.reproducibility is Reproducibility.NATIVE


def test_a_choice_outside_its_set_and_an_invariance_bit_outside_the_flag_are_refused() -> None:
    with pytest.raises(
        SettingError, match=r"numerics\.reproducibility='fastest': expected native\|repeatable\|portable"
    ):
        krn.configure(reproducibility="fastest")
    with pytest.raises(ValueError, match="invalid value 512"):
        Invariance(1 << 9)


def test_no_numerical_setting_is_a_fast_math_switch() -> None:
    assert not [field.name for field in dataclasses.fields(current_settings().numerics) if "fast" in field.name]
    with pytest.raises(SettingError, match="expected a known setting"):
        krn.configure(fast_math=True)
