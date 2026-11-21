from ...frontend.kernel import kernel
from ...types.numbers.floating import fp


@kernel
def _two_prod[F: fp](a: F, b: F | float) -> tuple[F, F]:
    """The rounded product of a and b and its exact error (Veltkamp's split, then Dekker's product)."""
    c = 4097.0 * a
    ah = c - (c - a)
    al = a - ah
    d = 4097.0 * b
    bh = d - (d - b)
    bl = b - bh
    p = a * b
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl
