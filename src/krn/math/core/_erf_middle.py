from ...frontend.kernel import kernel
from ...types.numbers.floating import fp
from .polyval import polyval


@kernel
def _erf_middle[F: fp](ax: F) -> F:
    """fdlibm's P / Q on [0.84375, 1.25), so that erf(ax) = erx + P / Q with s = ax - 1."""
    s = ax - 1.0
    numerator = polyval(
        s,
        (
            -2.36211856075265944077e-03,
            4.14856118683748331666e-01,
            -3.72207876035701323847e-01,
            3.18346619901161753674e-01,
            -1.10894694282396677476e-01,
            3.54783043256182359371e-02,
            -2.16637559486879084300e-03,
        ),
    )
    denominator = polyval(
        s,
        (
            1.0,
            1.06420880400844228286e-01,
            5.40397917702171048937e-01,
            7.18286544141962662868e-02,
            1.26171219808761642112e-01,
            1.36370839120290507362e-02,
            1.19844998467991074170e-02,
        ),
    )
    return numerator / denominator
