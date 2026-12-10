from dataclasses import dataclass

import numpy as np
import pytest

import krn
from krn import block, kernel


@kernel
def doubled(x, out, width=64):
    i = block.tile(width)
    out[i] = x[i] * 2


@dataclass(frozen=True)
class Width:
    width: int = 32


def test_ints_in_brackets_fill_the_sizes_a_keyword_or_the_default_would_on_every_device() -> None:
    x = np.arange(200, dtype=np.float32)
    for device in krn.devices():
        with device:
            for run in (doubled, doubled[32], doubled[128], doubled[np.int64(16)]):
                out = np.zeros_like(x)
                run(x, out)
                np.testing.assert_array_equal(out, x * 2, err_msg=f"{run} on {device}")
            out = np.zeros_like(x)
            doubled(x, out, width=16)
            np.testing.assert_array_equal(out, x * 2, err_msg=str(device))


@pytest.mark.parametrize(
    ("item", "fragment"),
    [
        (krn.device, "a call runs where its tensors live"),
        (Width, "brackets take no struct"),
        (lambda: slice(16, 64, 16), "search space of tile sizes"),
        (lambda: ((16, 32), 8), "search space of tile sizes"),
        (lambda: True, "not the bool True"),
        (lambda: (32, 32), "brackets name 2 tile sizes, and the kernel has 1"),
        (lambda: 0, "a tile size is a positive int, not 0"),
    ],
)
def test_a_bracket_that_names_no_geometry_or_size_is_refused_by_what_it_names(item, fragment) -> None:
    with pytest.raises((TypeError, ValueError), match=fragment):
        doubled[item()]


def test_a_second_bracket_of_sizes_is_refused() -> None:
    with pytest.raises(TypeError, match="keep one tile sizes"):
        doubled[32][16]


def test_a_sized_launch_records_and_replays_to_its_bits_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal(200).astype(np.float32)
    for device in krn.devices():
        with device:
            recorded = np.zeros_like(x)
            with krn.record() as receipt:
                doubled[32](x, recorded)
            again = np.zeros_like(x)
            with krn.replay(receipt) as replayed:
                doubled[32](x, again)
            assert not replayed.missing and np.array_equal(again, recorded), str(device)


def test_a_size_named_in_the_brackets_and_in_the_call_is_refused() -> None:
    x = np.zeros(64, np.float32)
    with pytest.raises(TypeError, match="width is named in the brackets and in the call"):
        doubled[32](x, np.zeros_like(x), width=16)


def test_a_bound_launch_keeps_its_bracket_sizes_when_rebound_on_every_device() -> None:
    x = np.arange(200, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            bound = doubled[32].bind(x, out)
            bound.rebind(x + 1, out)
            bound()
            device.sync()
            np.testing.assert_array_equal(out, (x + 1) * 2, err_msg=str(device))
            assert bound.kept == {"width": 32}, bound.kept
            with pytest.raises(TypeError, match="width is named in the brackets and in the call"):
                bound.rebind(x, out, width=16)
