"""The matrix unit a target forms a product on is a capture-time fact of the target.

Apple GPUs use the 8 by 8 simdgroup unit, NVIDIA cards from compute capability 8.0 use the m16n8k16 mma, and every
other target has none. `target.matrix_unit` is a `MatrixUnit`, an enum member known at capture: a `match` on it keeps
only the arm the device's unit selects, and an `==` against a member folds to a constant. The host reads the same
fact from `device.target`, and checks both against a table written from the hardware's matrix instructions, not from
the target tables, so a wrong row fails here. Each unit states the block one product computes, which the dot gate reads.

Milestone: 0
Topics: targets, matrix unit, enum members, match on a target fact
Needs: 018_baseline_read_static_facts_of_the_target
"""

import logging

import numpy as np

import krn
from krn import MatrixUnit, T, items, kernel, target

APPLE = frozenset({"apple_m1", "apple_m2", "apple_m3", "apple_m4", "apple_m5"})
NVIDIA_MMA = frozenset(
    {"sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_107a", "sm_110a", "sm_120a", "sm_121a"}
)
CODE = {MatrixUnit.MMA_16X8X16: 16, MatrixUnit.SIMDGROUP_8X8: 8, MatrixUnit.NONE: 0}

log = logging.getLogger("019_baseline_read_the_matrix_unit_of_each_target")


@kernel
def unit_code(out: T.vu32) -> None:
    """The code of the unit: 16 on an mma target, 8 on a simdgroup target and 0 where no product is formed."""
    for i in items(out):
        match target.matrix_unit:
            case MatrixUnit.MMA_16X8X16:
                out[i] = 16
            case MatrixUnit.SIMDGROUP_8X8:
                out[i] = 8
            case _:
                out[i] = 0


@kernel
def is_simdgroup(out: T.vu32) -> None:
    """1 where the target's unit is the simdgroup unit, else 0. The `==` against a member folds at capture."""
    for i in items(out):
        if target.matrix_unit == MatrixUnit.SIMDGROUP_8X8:
            out[i] = 1
        else:
            out[i] = 0


def _expected_unit(arch: str) -> MatrixUnit:
    if arch in APPLE:
        return MatrixUnit.SIMDGROUP_8X8
    return MatrixUnit.MMA_16X8X16 if arch in NVIDIA_MMA else MatrixUnit.NONE


def main() -> None:
    assert MatrixUnit.MMA_16X8X16.shape == (16, 8, 16)
    assert MatrixUnit.SIMDGROUP_8X8.shape == (8, 8, 8)
    for device in krn.devices():
        with device:
            arch = device.target.arch
            level = f"[device {arch}]"
            want = _expected_unit(arch)
            codes = np.zeros(4, np.uint32)
            unit_code(codes)
            assert codes.tolist() == [CODE[want]] * 4, (arch, codes.tolist())
            simdgroup = np.zeros(4, np.uint32)
            is_simdgroup(simdgroup)
            assert simdgroup.tolist() == [int(want is MatrixUnit.SIMDGROUP_8X8)] * 4, (arch, simdgroup.tolist())
            assert device.target.matrix_unit is want, (arch, device.target.matrix_unit)
            log.info(
                "%s matrix unit %s, with the block %s, agrees with the hardware table", level, want.value, want.shape
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
