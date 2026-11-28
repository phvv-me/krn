"""`Target.matrix_unit` on every row `all_targets()` lists, against a rule stated here: Apple GPUs use the simdgroup
unit, NVIDIA rows from compute capability 8.0 use the mma, and every other row has none. The oracle reads each row's
class and sm, never its `tensor_core` table, so the printed rows are checked against a separate statement of the rule.
"""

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
