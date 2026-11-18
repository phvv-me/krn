"""The cells of the math table whose error is a known limit of the function, accepted by the owner on 2026-11-18.

A cell here has a bound past what the ledger otherwise takes for one (`CREDIBLE` units, and no result of another kind
than the reference's): its measured error is recorded as it is, with the reason, and the test holds the cell to twice
that error and to the recorded count of results of another kind. Nothing here is a cell that was not looked at: each
reason says what the function loses and where, and the roadmap (number-tower, T5b) has the numbers.
"""

CANCELLED = (
    "at whole operands next to a zero of the polynomial the recurrence cancels, and an exact operand has no half unit "
    "of its own for the error to be counted against"
)
NEAR_A_ZERO = "next to a zero of the polynomial the recurrence cancels past what half a unit of the operands explains"
HUGE_ANGLE = "at an operand of 2**53 the phase is reduced from a product that a float64 does not hold"
ACCEPTED: dict[str, tuple[frozenset[str], str]] = {
    "assoc_laguerre": (frozenset({"i32", "i64", "u32", "u64"}), CANCELLED),
    "voigt_profile": (
        frozenset({"f64", "i64", "u64"}),
        "the 32-term Weideman fit is exact to 7e-16 of the peak, which is hundreds of units where the profile is small",
    ),
    "sh_jacobi": (frozenset({"f32", "f64"}), NEAR_A_ZERO),
    "eval_sh_jacobi": (frozenset({"f32", "f64"}), NEAR_A_ZERO),
    "pow": (
        frozenset({"c64", "c128"}),
        "exp(y log x) loses the digits of a large exponent: y log x needs its low half kept in a second float",
    ),
    "float_power": (frozenset({"c64", "c128"}), "as the complex pow, which it is"),
    "sph_legendre_p": (frozenset({"i64", "u64"}), HUGE_ANGLE),
    "diric": (frozenset({"i64", "u64"}), HUGE_ANGLE),
    "hyp1f1": (
        frozenset({"i8", "i16", "i32", "i64"}),
        "at whole operands where a terminating series is exactly zero, as 1F1(-2; 3; 2), the sum of its rounded terms "
        "is one unit of its largest term and not zero",
    ),
}


def reason(function: str, label: str) -> str:
    """Why the cell of `function` in the type `label` is accepted with the error it has, or "" where it is not."""
    types, why = ACCEPTED.get(function, (frozenset(), ""))
    return why if label in types else ""
