from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _loggamma_one_to_two[F: fp](t: F) -> F:
    """log(gamma(t)) for t in [1, 2]: (t - 1)(t - 2) times a Chebyshev series in s = 2t - 3, evaluated by Clenshaw's
    recurrence. The two factors carry the zeros at 1 and 2 exactly, so the value keeps its relative accuracy there; the
    series fits loggamma(t) / ((t - 1)(t - 2)), and its truncation at degree 22 is below 1e-18."""
    s = 2.0 * t - 3.0
    series = math.chebval(
        s,
        (
            0.49141539302938714,
            -0.07611416167043585,
            0.008432324965932778,
            -0.001079493726328608,
            0.00014900748003692963,
            -2.1512399888556784e-05,
            3.1979329860862186e-06,
            -4.851693012139927e-07,
            7.47148782116316e-08,
            -1.1638296700170518e-08,
            1.829400437118668e-09,
            -2.8969180607129607e-10,
            4.61570140620909e-11,
            -7.392810230497983e-12,
            1.1894280008333085e-12,
            -1.9212068676522805e-13,
            3.113975526387164e-14,
            -5.0628432984486114e-15,
            8.254150281631144e-16,
            -1.3490578987574844e-16,
            2.209876116782623e-17,
            -3.6274129549239766e-18,
            5.965430068821522e-19,
        ),
    )
    return (t - 1.0) * (t - 2.0) * series
