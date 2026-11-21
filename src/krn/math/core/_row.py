from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _row[F: fp](j: F, h2: F, k2: F, nu: F, e1: F, e2: F, qq: F) -> tuple[F, F, F]:
    """The coefficients (A_j, B_j, C_j) of w^(j+1), w^j and w^(j-1) in the image of w^j under the Lamé operator, in the
    variable w = h2 - s^2, with B_j free of the eigenvalue (the row equation is A_(k-1) e_(k-1) + (B_k + a) e_k +
    C_(k+1) e_(k+1) = 0). nu is the class exponent (0 or 1/2), e1 and e2 are 0 or 1/2 for the roots of s^2 - h2 and
    s^2 - k2, qq is n (n + 1)."""
    sigma_one = h2 + k2
    diff = k2 - h2
    c2 = 8.0 * nu + 6.0 + 8.0 * e1 + 8.0 * e2
    c1 = -(8.0 * nu + 4.0) * sigma_one - 8.0 * e1 * k2 - 8.0 * e2 * h2
    c0 = (8.0 * nu + 2.0) * h2 * k2
    p2 = c2
    p1 = -2.0 * h2 * c2 - c1
    p0 = c2 * h2 * h2 + c1 * h2 + c0
    p01 = nu * (4.0 * nu + 2.0) + (4.0 * e1 * e1 + 2.0 * e1) + (4.0 * e2 * e2 + 2.0 * e2)
    p01 = p01 + 8.0 * nu * (e1 + e2) + 8.0 * e1 * e2 - qq
    p00 = -4.0 * nu * nu * sigma_one + 4.0 * e1 * e1 * (h2 - k2) - 2.0 * e1 * h2
    p00 = p00 + 4.0 * e2 * e2 * (k2 - h2) - 2.0 * e2 * k2 - 8.0 * nu * e1 * k2 - 8.0 * nu * e2 * h2
    r1 = -p01
    r0 = p01 * h2 + p00
    a_j = -4.0 * j * (j - 1.0) - j * p2 + r1
    b_j = 4.0 * j * (j - 1.0) * (h2 - diff) - j * p1 + r0
    c_j = 4.0 * j * (j - 1.0) * h2 * diff - j * p0
    return a_j, b_j, c_j
