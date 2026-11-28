from hypothesis import given
from hypothesis import strategies as st

from krn import MatrixUnit
from krn.facts.targets import NV, Apple, Target, all_targets


def expected_unit(target: Target) -> MatrixUnit:
    if isinstance(target, Apple):
        return MatrixUnit.SIMDGROUP_8X8
    if isinstance(target, NV) and target.sm >= 80:
        return MatrixUnit.MMA_16X8X16
    return MatrixUnit.NONE


@given(st.sampled_from(all_targets()))
def test_the_matrix_unit_follows_the_vendor_and_the_compute_capability(target: Target) -> None:
    assert target.matrix_unit is expected_unit(target), target.arch
