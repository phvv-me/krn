"""`Tensor.ein` on the host, on every device `krn.devices()` lists, against NumPy einsum and NumPy reductions.

Identities and flattened groups are views, a single group of reduced axes runs through the reduction library with sum,
mean, max and min, and a matrix product runs in each orientation. A flatten that the strides cannot express copies and
warns with its bytes. Each form that slice 1 does not run is refused by name on every device, with the form to write."""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

import krn
from krn.errors import EinError, PerformanceWarning
from krn.frontend.ein import Reduction

RNG = np.random.default_rng(3)
QUAD = RNG.standard_normal((2, 3, 4, 5)).astype(np.float32)
CUBE = RNG.standard_normal((3, 4, 5)).astype(np.float32)
TALL = RNG.standard_normal((6, 7)).astype(np.float32)
WIDE = RNG.standard_normal((7, 4)).astype(np.float32)


def test_identities_and_flattened_groups_match_numpy_on_every_device() -> None:
    cube = CUBE.astype(np.float64)
    for device in krn.devices():
        x = krn.tensor(CUBE, device=device)
        np.testing.assert_array_equal(x.ein("a b c -> c b a").numpy(), cube.transpose(2, 1, 0), err_msg=str(device))
        np.testing.assert_array_equal(x.ein("a b c -> a (b c)").numpy(), CUBE.reshape(3, 20), err_msg=str(device))
        np.testing.assert_array_equal(x.ein("a b c -> a 1 b c").numpy(), CUBE[:, None], err_msg=str(device))


def test_a_flatten_the_strides_cannot_express_copies_and_warns_on_every_device() -> None:
    for device in krn.devices():
        x = krn.tensor(CUBE, device=device)
        with pytest.warns(PerformanceWarning, match="copies 60 f32 elements \\(240 bytes\\)"):
            flattened = x.ein("a b c -> (b a) c").numpy()
        np.testing.assert_array_equal(flattened, np.einsum("abc->bac", CUBE).reshape(12, 5), err_msg=str(device))


def test_a_flatten_of_a_rank_four_view_is_refused_by_name_with_the_two_step_way_out_on_every_device() -> None:
    quad = QUAD.astype(np.float64)
    for device in krn.devices():
        x = krn.tensor(QUAD, device=device)
        with pytest.raises(EinError, match="copies only ranks 1 to 3: flatten in two steps"):
            x.ein("a b c d -> (b a) c d")
        with pytest.warns(PerformanceWarning, match="copies 120 f32 elements"):
            staged = x.ein("a b c d -> a b (c d)").ein("a b e -> (b a) e")
        np.testing.assert_array_equal(staged.numpy(), np.einsum("abcd->bacd", quad).reshape(6, 20), err_msg=str(device))


@pytest.mark.parametrize(
    ("op", "reference"),
    [
        ("sum", lambda x: np.einsum("ab->a", x)),
        ("mean", lambda x: x.mean(axis=1)),
        ("max", lambda x: x.max(axis=1)),
        ("min", lambda x: x.min(axis=1)),
    ],
)
def test_a_reduced_group_matches_numpy_on_every_device(
    op: Reduction, reference: Callable[[np.ndarray], np.ndarray]
) -> None:
    want = reference(TALL.astype(np.float64))
    for device in krn.devices():
        got = krn.tensor(TALL, device=device).ein("a [b] -> a", op=op).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5, err_msg=f"{op} on {device}")


def test_several_reduced_axes_and_a_kept_length_one_axis_match_numpy_on_every_device() -> None:
    cube = CUBE.astype(np.float64)
    for device in krn.devices():
        x = krn.tensor(CUBE, device=device)
        np.testing.assert_allclose(
            x.ein("a [b c] -> a", op="sum").numpy(), np.einsum("abc->a", cube), rtol=1e-5, err_msg=str(device)
        )
        np.testing.assert_allclose(
            x.ein("a [c b] -> a 1", op="mean").numpy(),
            cube.mean(axis=(1, 2)).reshape(3, 1),
            rtol=1e-5,
            err_msg=str(device),
        )
        np.testing.assert_array_equal(
            krn.tensor(TALL, device=device).ein("a [b] -> a 1", op="max").numpy(),
            TALL.max(axis=1).reshape(6, 1),
            err_msg=str(device),
        )


def test_matrix_products_match_numpy_einsum_in_each_orientation_on_every_device() -> None:
    tall, wide = TALL.astype(np.float64), WIDE.astype(np.float64)
    cases = [
        ("m k, k n -> m n", tall, wide, "mk,kn->mn"),
        ("k m, k n -> m n", tall.T, wide, "km,kn->mn"),
        ("m k, n k -> m n", tall, wide.T, "mk,nk->mn"),
        ("m k, k n -> n m", tall, wide, "mk,kn->nm"),
    ]
    for device in krn.devices():
        for expr, left, right, reference in cases:
            a = krn.tensor(np.ascontiguousarray(left, dtype=np.float32), device=device)
            b = krn.tensor(np.ascontiguousarray(right, dtype=np.float32), device=device)
            got = a.ein(expr, b).numpy()
            np.testing.assert_allclose(
                got, np.einsum(reference, left, right), rtol=1e-4, atol=1e-4, err_msg=f"{expr} on {device}"
            )


def test_an_integer_mean_is_refused_by_the_reduction_it_lowers_to_on_every_device() -> None:
    counts = np.arange(12, dtype=np.int32).reshape(3, 4)
    for device in krn.devices():
        with pytest.raises(TypeError, match="mean of i32 is refused"):
            krn.tensor(counts, device=device).ein("a [b] -> a", op="mean")


REFUSED = [
    ("a a -> a", None, (), "names an axis twice"),
    ("a [b] -> a", None, (), "brackets name the axes an op reduces"),
    ("a b -> a", "sum", (), "reduces nothing"),
    ("a [b] -> a", "prod", (), "is not run"),
    ("a ... -> a", None, (), "ellipsis"),
    ("a [b] -> a [b]", "sum", (), "the output has `\\[`"),
    ("a -> a b", None, (), "has rank 2"),
    ("m k, k n -> m n", "sum", ("n",), "one input takes a reduction"),
    ("m k, k n -> m k n", None, ("n",), "the output must be"),
    ("m k, m k -> m", None, ("m",), "contracts exactly one"),
]


@pytest.mark.parametrize(("expr", "op", "others", "reason"), REFUSED)
def test_a_form_slice_one_does_not_run_is_refused_by_name_on_every_device(
    expr: str, op: str | None, others: tuple[str, ...], reason: str
) -> None:
    arrays = {"m": TALL, "n": WIDE}
    for device in krn.devices():
        tensor = krn.tensor(arrays["m"], device=device)
        rest = [krn.tensor(arrays[name], device=device) for name in others]
        with pytest.raises(EinError, match=reason):
            tensor.ein(expr, *rest, op=cast(Reduction | None, op))  # an op outside Reduction is the input under test


ELEMENTWISE_A = RNG.standard_normal((5, 6)).astype(np.float32)
ELEMENTWISE_B = RNG.standard_normal((5, 6)).astype(np.float32)


def test_elementwise_subtract_and_multiply_match_numpy_on_every_device() -> None:
    a, b = ELEMENTWISE_A.astype(np.float64), ELEMENTWISE_B.astype(np.float64)
    for device in krn.devices():
        x, y = krn.tensor(ELEMENTWISE_A, device=device), krn.tensor(ELEMENTWISE_B, device=device)
        difference = krn.ein("m n, m n -> m n", x, y, op="subtract").numpy()
        product = x.ein("m n, m n -> m n", y, op="multiply").numpy()
        np.testing.assert_allclose(difference, a - b, rtol=1e-6, atol=1e-6, err_msg=str(device))
        np.testing.assert_allclose(product, a * b, rtol=1e-6, atol=1e-6, err_msg=str(device))


def test_an_elementwise_operand_stored_transposed_is_aligned_by_view_on_every_device() -> None:
    stored = np.ascontiguousarray(ELEMENTWISE_B.T)  # (6, 5): stored[n, m] is ELEMENTWISE_B[m, n]
    want = ELEMENTWISE_A.astype(np.float64) * ELEMENTWISE_B.astype(np.float64)
    for device in krn.devices():
        out = krn.ein(
            "m n, n m -> m n",
            krn.tensor(ELEMENTWISE_A, device=device),
            krn.tensor(stored, device=device),
            op="multiply",
        )
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-6, atol=1e-6, err_msg=str(device))


def test_the_free_function_runs_the_matrix_product_with_no_op_on_every_device() -> None:
    want = TALL.astype(np.float64) @ WIDE.astype(np.float64)
    for device in krn.devices():
        out = krn.ein("m k, k n -> m n", krn.tensor(TALL, device=device), krn.tensor(WIDE, device=device)).numpy()
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-5, err_msg=str(device))


def test_broadcast_a_dropped_axis_and_a_numpy_operand_are_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        x = krn.tensor(ELEMENTWISE_A, device=device)
        row = krn.tensor(ELEMENTWISE_A[0], device=device)
        with pytest.raises(EinError, match="would broadcast"):
            krn.ein("m n, n -> m n", x, row, op="multiply")
        with pytest.raises(EinError, match="drops"):
            krn.ein("m n, m n -> m", x, krn.tensor(ELEMENTWISE_B, device=device), op="subtract")
        with pytest.raises(TypeError, match=r"krn\.ein takes device tensors"):
            krn.ein("m n, m n -> m n", x, ELEMENTWISE_B, op="subtract")
