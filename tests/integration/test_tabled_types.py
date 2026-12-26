import numpy as np
import pytest

import krn

from ..helpers.narrow_complex import (
    byte_pairs,
    computed_bytes,
    computed_pairs,
    drawn_pairs,
    exact_byte,
    parted,
)
from ..helpers.narrow_grid import Grid, differing


@pytest.mark.parametrize("operation", Grid.OPERATORS)
def test_a_c8_operator_is_the_exact_result_with_each_part_placed_on_its_grid_on_every_device(operation: str) -> None:
    grid = Grid("f4e2m1")
    first, second = byte_pairs()
    kept = np.flatnonzero((second["nibbles"] & 0x77) != 0) if operation == "div" else np.arange(65536)
    lefts, rights = first["nibbles"][kept].tolist(), second["nibbles"][kept].tolist()
    for device in krn.devices():
        got = computed_bytes(device, first, second)[0][Grid.OPERATORS.index(operation)][kept]
        wants = [exact_byte(grid, operation, *row) for row in zip(lefts, rights, got.tolist(), strict=True)]
        wrong = differing(got, wants)
        assert not wrong, (device.target.arch, operation, len(wrong), [(lefts[i], rights[i]) for i in wrong[:3]])


@pytest.mark.parametrize("operation", Grid.OPERATORS)
def test_a_c16_operator_rounds_each_operation_of_a_part_once_on_every_device(operation: str) -> None:
    grid = Grid("f8e4m3fn")
    first, second = drawn_pairs(19, 1500)
    lefts, rights = (operand.view(np.uint8).reshape(-1, 2).tolist() for operand in (first, second))
    wants = [list(parted(grid, operation, (a[0], a[1]), (b[0], b[1]))) for a, b in zip(lefts, rights, strict=True)]
    for device in krn.devices():
        got = computed_pairs(device, first, second)[0][Grid.OPERATORS.index(operation)]
        wrong = [i for i, pair in enumerate(got.view(np.uint8).reshape(-1, 2).tolist()) if pair != wants[i]]
        assert not wrong, (device.target.arch, operation, len(wrong), [(lefts[i], rights[i]) for i in wrong[:3]])
