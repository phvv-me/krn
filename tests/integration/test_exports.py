import numpy as np
import pytest

import krn
import krn.types
from krn.errors import CaptureError

from ..kernels import exports as kernels


@pytest.mark.parametrize("size", [1, 4, 10, 37])
def test_chunks_visit_every_tile_including_a_ragged_last_one(size: int) -> None:
    x = np.arange(size, dtype=np.float32)
    for device in krn.devices():
        with device:
            result = kernels.chunk_plus_one(x, launch=kernels.BLOCKS).numpy()
            np.testing.assert_array_equal(result, x + np.float32(1))


def test_full_stores_its_literal_into_every_lane_of_a_tile() -> None:
    for device in krn.devices():
        with device:
            out = np.zeros((4, 4), np.float32)
            kernels.fill_tile(out, launch=kernels.BLOCKS)
            np.testing.assert_array_equal(out, np.full((4, 4), 2.5, np.float32))


def test_full_keeps_the_sign_bit_of_negative_zero() -> None:
    for device in krn.devices():
        with device:
            out = np.ones((2, 2), np.float32)
            kernels.fill_negative_zero(out, launch=kernels.BLOCKS)
            assert np.signbit(out).all()
            np.testing.assert_array_equal(out, np.zeros((2, 2), np.float32))


def test_requires_imports_on_every_host_and_a_target_without_the_feature_is_refused_by_name() -> None:
    x = np.arange(9, dtype=np.float32)
    for device in krn.devices():
        with device:
            if krn.Feature.BULK_COPY in device.target.features:
                np.testing.assert_array_equal(kernels.bulk_copy(x).numpy(), x)
                continue
            with pytest.raises(CaptureError, match=f"target {device.target.name} lacks BULK_COPY"):
                kernels.bulk_copy(x)


@pytest.mark.parametrize("name", ["intrinsic", "Intrinsic", "ptx", "amdgcn", "msl"])
def test_withheld_escape_names_do_not_import_from_krn(name: str) -> None:
    with pytest.raises(ImportError):
        exec(f"from krn import {name}", {})


def test_full_on_the_host_refuses_by_naming_the_kernel_construct() -> None:
    with pytest.raises(TypeError, match=r"inside a @kernel function; on the host, call `krn\.full"):
        krn.full(krn.types.f32, 2.5, 4, 4)
