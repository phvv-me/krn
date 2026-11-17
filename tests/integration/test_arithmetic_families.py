"""The arithmetic record of each family: an explicit requirement is violated by a different effective value and by an
unknown one, an unspecified request accepts any record, and the formats are a closed set that names TF32."""

from krn.compiler.arithmetic_spec import ArithmeticSpec, Family, Format


def test_an_explicit_field_that_the_route_changes_is_named_as_violated() -> None:
    wanted = ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32, partial_storage=Format.F32)
    realized = ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32, partial_storage=Format.F16)
    assert wanted.violated_by(realized) == ("partial_storage",)


def test_an_explicit_field_the_route_does_not_state_is_unverifiable_and_refused() -> None:
    wanted = ArithmeticSpec(family=Family.MATRIX, accumulate=Format.F32)
    assert wanted.violated_by(ArithmeticSpec(family=Family.MATRIX)) == ("accumulate",)


def test_an_unspecified_request_accepts_any_effective_record() -> None:
    realized = ArithmeticSpec(
        family=Family.MATRIX, accumulate=Format.F32, partial_storage=Format.F16, scaling=Format.F8E4M3FN
    )
    assert ArithmeticSpec(family=Family.MATRIX).violated_by(realized) == ()


def test_the_formats_are_closed_and_name_tf32() -> None:
    assert {Format.F64, Format.F32, Format.TF32, Format.BF16, Format.F16, Format.F8E4M3FN, Format.F8E5M2} <= set(Format)
