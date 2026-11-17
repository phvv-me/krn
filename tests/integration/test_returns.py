"""Returned arrays on a device: NumPy results and device tensors, the extent that sizes a SIMT launch, an explicit
element type, rank-n covers, tuple returns, `full` reductions, and each refusal of the return grammar by its rule."""

import numpy as np
import pytest

import krn
from krn.errors import CaptureError
from tests.kernels import returned_arrays as kernels


def hashed(x: np.ndarray) -> np.ndarray:
    return ((x * np.uint32(40503)) >> np.uint32(4)) ^ x


def test_metal_items_array_matches_numpy_and_comes_back_as_a_device_tensor() -> None:
    integers = np.arange(1000, dtype=np.uint32) * np.uint32(0x9E3779B9)
    result = kernels.hash_u32(integers)
    assert isinstance(result, krn.Tensor)
    np.testing.assert_array_equal(result.numpy(), hashed(integers))


def test_metal_a_device_tensor_argument_returns_its_array_on_its_own_device(device: krn.host.Device) -> None:
    integers = np.arange(1000, dtype=np.uint32) * np.uint32(0x9E3779B9)
    result = kernels.hash_u32(krn.tensor(integers, device=device))
    assert result.device == device
    np.testing.assert_array_equal(result.numpy(), hashed(integers))


@pytest.mark.parametrize("size", [0, 1, 257, 1000])
def test_metal_simt_extent_sizes_the_launch_for_a_ragged_or_empty_array(size: int) -> None:
    rng = np.random.default_rng(size)
    x, y = rng.random(size, dtype=np.float32), rng.random(size, dtype=np.float32)
    result = kernels.scaled_simt(2.0, x, y).numpy()
    np.testing.assert_array_equal(result, np.float32(2.0) * x + y)


def test_metal_a_declared_element_type_is_the_type_of_the_result() -> None:
    data = np.arange(300, dtype=np.uint8)
    result = kernels.widened(data).numpy()
    assert result.dtype == np.uint32
    np.testing.assert_array_equal(result, data.astype(np.uint32) + np.arange(300, dtype=np.uint32))


def test_metal_empty_like_takes_the_input_dtype_unless_a_dtype_is_named() -> None:
    data = np.arange(300, dtype=np.uint8)
    copied = kernels.copy_like(data).numpy()
    assert copied.dtype == np.uint8
    np.testing.assert_array_equal(copied, data)
    named = kernels.copy_named(data).numpy()
    assert named.dtype == np.float32
    np.testing.assert_array_equal(named, data.astype(np.float32))


def test_metal_a_rank_two_array_covered_by_a_block_tile_and_a_pipelined_loop_matches_numpy() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((10, 21)).astype(np.float32)
    result = kernels.scaled_rows(kernels.Tiles(), x)
    assert result.numpy().shape == (10, 21)
    np.testing.assert_array_equal(result.numpy(), np.float32(2) * x)


def test_metal_a_tuple_return_gives_each_array_in_return_order() -> None:
    x = np.arange(257, dtype=np.float32)
    lo, hi = kernels.halves(x)
    np.testing.assert_array_equal(lo.numpy(), x)
    np.testing.assert_array_equal(hi.numpy(), x + np.float32(1))


def test_metal_an_array_without_a_dtype_takes_the_type_of_its_first_typed_store() -> None:
    data = np.arange(300, dtype=np.uint8)
    result = kernels.first_store_types(data).numpy()
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, data)


def test_metal_a_full_reduction_returns_a_one_element_vector_read_with_item() -> None:
    values = np.arange(5000, dtype=np.uint32)
    total = kernels.total(values)
    assert total.numpy().shape == (1,)
    assert total.item() == int(values.sum(dtype=np.uint64))


@pytest.mark.parametrize(
    ("kernel", "args", "rule"),
    [
        (kernels.sized_by_data, (np.arange(8, dtype=np.float32),), "must come from input metadata"),
        (kernels.read_before_write, (np.arange(8, dtype=np.float32),), "uninitialized until each item writes it"),
        (kernels.stored_under_branch, (np.arange(8, dtype=np.float32),), "is written under the `if` at line"),
        (
            kernels.stored_python_number,
            (np.arange(8, dtype=np.float32),),
            "takes its element type from its first typed store",
        ),
        (kernels.stored_other_type, (np.arange(8, dtype=np.float32),), "cannot store f32 into u32 tensor"),
        (kernels.retired_allocation, (np.arange(8, dtype=np.float32),), "`memory.empty` is retired"),
        (kernels.rank_zero, (np.arange(8, dtype=np.float32),), "a returned array has rank 0"),
        (kernels.items_on_rank_two, (np.zeros((3, 4), np.float32),), "has rank 2, so it is written at 2 indices"),
        (kernels.stored_twice, (np.arange(8, dtype=np.float32),), "is written more than once"),
        (kernels.full_without_dtype, (np.arange(8, dtype=np.uint32),), "names its element type with `dtype=`"),
        (kernels.full_of_an_expression, (np.arange(8, dtype=np.float32),), "fills with a Python number literal"),
        (kernels.returns_a_parameter, (np.arange(8, dtype=np.float32),), "is returned but not allocated"),
        (kernels.allocated_not_returned, (np.arange(8, dtype=np.float32),), "is allocated but not returned"),
        (
            kernels.pipelined_wrong_extent,
            (kernels.Tiles(), np.zeros((3, 4), np.float32)),
            r"must cover the output extent `x\.shape\[1\]` of `y`",
        ),
        (kernels.axis_not_covered, (kernels.Tiles(), np.zeros((3, 4), np.float32)), "axis 1 of `y` is not covered"),
        (kernels.tuple_repeats, (np.arange(8, dtype=np.float32),), "is returned more than once"),
        (kernels.breaks_the_loop, (np.arange(8, dtype=np.float32),), "ends the loop or guard that writes `out` early"),
    ],
)
def test_metal_each_return_grammar_refusal_names_its_rule(kernel: krn.Kernel, args: tuple, rule: str) -> None:
    with pytest.raises(CaptureError, match=rule):
        kernel(*args)
