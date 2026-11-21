from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from .polyval import polyval


@kernel
def _erf_near[F: fp](ax: F) -> F:
    """fdlibm's R / S on [0, 0.84375), so that erf(ax) = ax + ax * R / S with z = ax * ax."""
    z = ax * ax
    numerator = polyval(
        z,
        (
            1.28379167095512558561e-01,
            -3.25042107247001499370e-01,
            -2.84817495755985104766e-02,
            -5.77027029648944159157e-03,
            -2.37630166566501626084e-05,
        ),
    )
    denominator = polyval(
        z,
        (
            1.0,
            3.97917223959155352819e-01,
            6.50222499887672944485e-02,
            5.08130628187576562776e-03,
            1.32494738004321644526e-04,
            -3.96022827877536812320e-06,
        ),
    )
    return numerator / denominator
