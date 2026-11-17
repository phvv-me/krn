"""A warp operation's participant mask must be the same in every lane of its warp: a mask that reads the lane index is
refused by name at capture on every device `krn.devices()` lists, and a mask that a ballot computed from a lane
predicate is admitted, since the ballot's result is shared by the warp."""

import pytest

import krn
from krn.debug import capture
from krn.errors import CaptureError
from tests.kernels import participant_masks as kernels


def test_a_participant_mask_that_reads_the_lane_index_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="takes a participant mask that the lanes it names must share"):
            capture(kernels.lane_mask_exchange, target=device.target)


def test_a_sub_warp_tile_shuffle_is_admitted_where_the_warp_holds_the_tile_on_every_device() -> None:
    for device in krn.devices():
        if device.target.warp_size >= 8:  # a tile of eight lanes is a power of two up to the warp
            capture(kernels.tile_shuffle, target=device.target)
        else:
            with pytest.raises(CaptureError, match="power of two up to the target warp size"):
                capture(kernels.tile_shuffle, target=device.target)


def test_a_participant_mask_from_a_ballot_is_admitted_and_captures_on_every_device() -> None:
    for device in krn.devices():
        capture(kernels.shared_mask_exchange, target=device.target)
