"""Where each function of `krn.math` is sampled: the kind of value each vector operand of a cell takes.

A function with no entry takes the wide sample of its type with the edges of the type. An entry names, operand by
operand, a narrower kind: a function of an integer order is not asked for an order of 2.7, and a probability is not
asked for 40. An empty kind leaves that operand on the wide sample.
"""

HIGH = "high order"  # whole numbers above every order, so that a pair of the 2 kinds is ordered
SIGNED = "signed order"  # whole numbers of either sign, so that a negative order takes its own convention
QUARTER = "quarter"  # multiples of 1/4, so that a tie of a rounding is among the values and no edge is drawn
ORDER, POSITIVE, UNIT, PROBABILITY, SMALL, ABOVE_ONE, WIDE = (
    "order",
    "positive",
    "unit",
    "probability",
    "small",
    "above one",
    "",
)
# kind, then the half-open range a seeded value is drawn from; an order is a whole number
RANGES = {
    POSITIVE: (0.05, 8.0),
    UNIT: (-0.95, 0.95),
    PROBABILITY: (0.02, 0.98),
    SMALL: (-4.0, 4.0),
    ABOVE_ONE: (1.1, 8.0),
}
ORDERS = 9  # an order is drawn from 0 up to this, excluded
# kind, then the half-open range of whole numbers a seeded value is drawn from and the step each one is multiplied by
STEPPED = {
    ORDER: (0, ORDERS, 1.0),
    HIGH: (ORDERS, 2 * ORDERS, 1.0),
    SIGNED: (-ORDERS, ORDERS, 1.0),
    QUARTER: (-4096, 4096, 0.25),
}
WHOLE_KINDS = frozenset({ORDER, HIGH, SIGNED})  # the kinds of whole numbers, which an integer cell takes too


def _each(names: str, *kinds: str) -> dict[str, tuple[str, ...]]:
    return dict.fromkeys(names.split(), kinds)


DOMAINS: dict[str, tuple[str, ...]] = {
    # a polynomial of a whole order n, on the interval its family is orthogonal over
    **_each(
        "chebyt chebyu chebyc chebys eval_chebyt eval_chebyu eval_chebyc eval_chebys legendre eval_legendre",
        ORDER,
        UNIT,
    ),
    **_each("sh_chebyt sh_chebyu eval_sh_chebyt eval_sh_chebyu sh_legendre eval_sh_legendre", ORDER, PROBABILITY),
    **_each("hermite hermitenorm eval_hermite eval_hermitenorm", ORDER, SMALL),
    **_each("laguerre eval_laguerre", ORDER, POSITIVE),
    **_each("jacobi eval_jacobi", ORDER, POSITIVE, POSITIVE, UNIT),
    **_each("sh_jacobi eval_sh_jacobi", ORDER, ABOVE_ONE, PROBABILITY, PROBABILITY),
    **_each("gegenbauer eval_gegenbauer", ORDER, POSITIVE, UNIT),
    **_each("genlaguerre eval_genlaguerre", ORDER, POSITIVE, POSITIVE),
    "assoc_laguerre": (POSITIVE, ORDER, POSITIVE),
    **_each("chebyshev_polynomial_t chebyshev_polynomial_u chebyshev_polynomial_v chebyshev_polynomial_w", UNIT, ORDER),
    **_each("legendre_polynomial_p", UNIT, ORDER),
    **_each("legendre_p", ORDER, UNIT),
    # the associated Legendre functions of a whole degree and a whole order of either sign, at a point or an angle
    **_each("assoc_legendre_p", ORDER, SIGNED, UNIT),
    **_each("sph_legendre_p", ORDER, SIGNED),
    **_each("hermite_polynomial_h hermite_polynomial_he", SMALL, ORDER),
    "laguerre_polynomial_l": (POSITIVE, ORDER),
    **_each(
        "shifted_chebyshev_polynomial_t shifted_chebyshev_polynomial_u shifted_chebyshev_polynomial_v "
        "shifted_chebyshev_polynomial_w",
        PROBABILITY,
        ORDER,
    ),
    # Bessel functions of a whole order, and of a real one
    **_each("jn yn kn expn", ORDER, POSITIVE),
    **_each("iv jv kv yv", SMALL, POSITIVE),
    # counting
    **_each("binom comb perm", ORDER, ORDER),
    **_each("factorial2", ORDER),
    **_each("factorialk stirling2", ORDER, ORDER),
    # rounding to an integer: whole quarters, since an infinity or a NaN has no integer to round to
    **_each("lrint llrint lround llround", QUARTER),
    "poch": (POSITIVE, ORDER),
    # the beta and gamma families and the distributions over them
    **_each("beta betaln", POSITIVE, POSITIVE),
    **_each("betainc betaincc betaincinv betainccinv", POSITIVE, POSITIVE, PROBABILITY),
    **_each("bdtr bdtrc nbdtr nbdtrc", ORDER, ORDER, PROBABILITY),
    **_each("pdtr pdtrc", ORDER, POSITIVE),
    **_each("chdtr chdtrc gammainc gammaincc", POSITIVE, POSITIVE),
    **_each("gammaincinv gammainccinv", POSITIVE, PROBABILITY),
    **_each("fdtr fdtrc gdtr gdtrc", POSITIVE, POSITIVE, POSITIVE),
    "stdtr": (POSITIVE, SMALL),
    "polygamma": (ORDER, POSITIVE),
    # elliptic integrals, whose parameter m lies below 1
    **_each("ellipe ellipk ellipkm1", PROBABILITY),
    **_each("ellipeinc ellipkinc ellipj", SMALL, PROBABILITY),
    "elliprc": (POSITIVE, POSITIVE),
    **_each("elliprd elliprf elliprg", POSITIVE, POSITIVE, POSITIVE),
    "elliprj": (POSITIVE, POSITIVE, POSITIVE, POSITIVE),
    # inverses and logarithms of a probability, and functions of positive values
    **_each("erfcinv ndtri logit", PROBABILITY),
    "erfinv": (UNIT,),
    **_each("agm kl_div rel_entr", POSITIVE, POSITIVE),
    "entr": (POSITIVE,),
    **_each("powm1 boxcox boxcox1p", POSITIVE, SMALL),
    **_each("inv_boxcox inv_boxcox1p", POSITIVE, POSITIVE),
    "zeta": (ABOVE_ONE, POSITIVE),
    "zetac": (ABOVE_ONE,),
    "lambertw": (POSITIVE,),
    # functions that overflow or lose their meaning far from zero
    **_each("airy airye airy_ai dawsn erfi erfcx wrightomega fresnel sici shichi expi exp1", SMALL),
    **_each("owens_t", SMALL, SMALL),
    "voigt_profile": (SMALL, POSITIVE, POSITIVE),
    "hyp0f1": (POSITIVE, SMALL),
    "hyp1f1": (SMALL, POSITIVE, SMALL),
    "hyp2f1": (SMALL, SMALL, POSITIVE, UNIT),
    "hyperu": (POSITIVE, SMALL, POSITIVE),
    # a value held between 2 bounds, the lower one first
    "clip": (WIDE, ORDER, HIGH),
    # whole operands small enough that no product leaves an 8-bit type
    "lcm": (ORDER, ORDER),
}
