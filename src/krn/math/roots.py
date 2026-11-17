"""The Gauss quadrature nodes and weights of scipy.special's roots_* functions, as host functions that return the node
and weight arrays as device tensors, in ascending node order. Each family is a kernel with one item per node. The node
index is read from a carrier array of length n (its dtype is the precision of the result), so the returned arrays take
their shape from the carrier. The Chebyshev and shifted Chebyshev families are closed forms; Legendre nodes are Newton's
iteration on P_n from Tricomi's starting guess, eight fixed steps, with weights 2 / ((1 - x**2) P_n'(x)**2)."""

import numpy as np

from krn import math
from krn._internals.operation import operation
from krn.frontend.iteration import items
from krn.frontend.kernel import Kernel, kernel
from krn.frontend.memory import Vector, empty_like
from krn.frontend.tensor import Tensor
from krn.runtime.api import Device
from krn.types import i32
from krn.types.numbers.floating import fp


@operation
def _legendre_root[F: fp](n: i32 | int, nf: F, k: F) -> F:
    """The k-th ascending zero of P_n: Tricomi's guess -cos((k + 3/4) pi / (n + 1/2)), then eight Newton steps, each
    dividing P_n by its slope n (x P_n - P_(n-1)) / (x**2 - 1)."""
    x = -math.cos(3.141592653589793 * (k + 0.75) / (nf + 0.5))
    for _ in range(8):
        p = math.legendre(n, x)
        q = math.legendre(n - 1, x)
        x = x - p * (x * x - 1.0) / (nf * (x * p - q))
    return x


@operation
def _legendre_weight[F: fp](n: i32 | int, nf: F, x: F) -> F:
    """The Gauss weight 2 / ((1 - x**2) P_n'(x)**2) at the zero x of P_n, where
    P_n' = n (x P_n - P_(n-1)) / (x**2 - 1)."""
    p = math.legendre(n, x)
    q = math.legendre(n - 1, x)
    slope = nf * (x * p - q) / (x * x - 1.0)
    return 2.0 / ((1.0 - x * x) * slope * slope)


@kernel
def _legendre_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _legendre_weight(n, nf, x)
    return x_out, w_out


@kernel
def _sh_legendre_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _legendre_root(n, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _legendre_weight(n, nf, x) * 0.5
    return x_out, w_out


@kernel
def _chebyt_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = -math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


@kernel
def _chebyc_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = -2.0 * math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))
        w_out[i] = 2.0 * 3.141592653589793 / nf
    return x_out, w_out


@kernel
def _chebyu_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = -math.cos(theta)
        s = math.sin(theta)
        w_out[i] = 3.141592653589793 / (nf + 1.0) * s * s
    return x_out, w_out


@kernel
def _chebys_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = -2.0 * math.cos(theta)
        s = math.sin(theta)
        w_out[i] = 2.0 * 3.141592653589793 / (nf + 1.0) * s * s
    return x_out, w_out


@kernel
def _sh_chebyt_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x_out[i] = (1.0 - math.cos(3.141592653589793 * (2.0 * index[i] + 1.0) / (2.0 * nf))) * 0.5
        w_out[i] = 3.141592653589793 / nf
    return x_out, w_out


@kernel
def _sh_chebyu_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        theta = 3.141592653589793 * (index[i] + 1.0) / (nf + 1.0)
        x_out[i] = (1.0 - math.cos(theta)) * 0.5
        s = math.sin(theta)
        w_out[i] = 3.141592653589793 / (nf + 1.0) * s * s * 0.25
    return x_out, w_out


@operation
def _hermite_start[F: fp](x: F) -> F:
    """The orthonormal Hermite function p_0 = pi**(-1/4) of weight e**(-x**2): the start of the recurrence."""
    return x * 0.0 + 0.7511255444649425


@operation
def _hermite_next[F: fp](k: F, x: F, current: F, previous: F) -> F:
    """The orthonormal Hermite recurrence p_(k+1) = (x p_k - sqrt(k / 2) p_(k-1)) / sqrt((k + 1) / 2), from
    p_(-1) = 0."""
    return (x * current - math.sqrt(k * 0.5) * previous) / math.sqrt((k + 1.0) * 0.5)


@operation
def _hermite_p[F: fp](n: i32 | int, x: F) -> F:
    """The orthonormal Hermite function p_n(x) = H_n(x) / sqrt(2**n n! sqrt(pi)) of weight e**(-x**2)."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    for _ in range(n):
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return current


@operation
def _hermite_christoffel[F: fp](n: i32 | int, x: F) -> F:
    """The Gauss-Hermite weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions."""
    previous = x * 0.0
    current = _hermite_start(x)
    k = x * 0.0
    total = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _hermite_next(k, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total


@operation
def _hermite_root[F: fp](n: i32 | int, nf: F, position: F) -> F:
    """The zero of H_n at the ascending position `position` (0 based). The zeros are symmetric, so the magnitude comes
    from the Plancherel-Rotach start sqrt(2n+1) cos(phi), where phi - sin(2 phi) / 2 = (4k - 1) pi / (4n + 2) for the
    k-th zero from the outside (solved by forty Newton steps from pi / 2, where the function is convex), then thirty
    Newton steps on p_n whose slope is sqrt(2n) p_(n-1). The middle zero of an odd n is zero."""
    last = nf - 1.0
    outer = math.where(position < last - position, position, last - position)
    k = outer + 1.0
    c = (4.0 * k - 1.0) * 3.141592653589793 / (4.0 * nf + 2.0)
    phi = nf * 0.0 + 1.5707963267948966
    for _ in range(40):
        phi = phi - (phi - math.sin(2.0 * phi) * 0.5 - c) / (1.0 - math.cos(2.0 * phi))
    x = math.sqrt(2.0 * nf + 1.0) * math.cos(phi)
    slope_scale = math.sqrt(2.0 * nf)
    for _ in range(30):
        x = x - _hermite_p(n, x) / (slope_scale * _hermite_p(n - 1, x))
    return math.where(2.0 * position < last, -x, math.where(2.0 * position == last, x * 0.0, x))


@kernel
def _hermite_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = x
        w_out[i] = _hermite_christoffel(n, x)
    return x_out, w_out


@kernel
def _hermitenorm_nodes(index):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _hermite_root(n, nf, index[i])
        x_out[i] = 1.4142135623730951 * x
        w_out[i] = 1.4142135623730951 * _hermite_christoffel(n, x)
    return x_out, w_out


@operation
def _sign_change[F: fp](before: F, after: F) -> F:
    """1 where the sign flips between two consecutive values of a Sturm sequence (negative against non-negative), else
    0."""
    flipped = ((before < 0.0) and (after >= 0.0)) or ((before >= 0.0) and (after < 0.0))
    return math.where(flipped, before * 0.0 + 1.0, before * 0.0)


@operation
def _laguerre_start[F: fp](alpha: F, x: F) -> F:
    """The orthonormal start p_0 = 1 / sqrt(Gamma(alpha + 1)) for the weight x**alpha e**(-x)."""
    return x * 0.0 + 1.0 / math.sqrt(math.gamma(alpha + 1.0))


@operation
def _laguerre_next[F: fp](k: F, alpha: F, x: F, current: F, previous: F) -> F:
    """The orthonormal generalized Laguerre recurrence
    p_(k+1) = ((2k + alpha + 1 - x) p_k - sqrt(k (k + alpha)) p_(k-1)) / sqrt((k + 1)(k + alpha + 1)), the orthonormal
    form of (k + 1) L_(k+1) = (2k + alpha + 1 - x) L_k
    - (k + alpha) L_(k-1)."""
    return (((2.0 * k + alpha + 1.0) - x) * current - math.sqrt(k * (k + alpha)) * previous) / math.sqrt(
        (k + 1.0) * (k + alpha + 1.0)
    )


@operation
def _laguerre_p[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The orthonormal generalized Laguerre function p_n(x) for the weight x**alpha e**(-x)."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    k = x * 0.0
    for _ in range(n):
        following = _laguerre_next(k, alpha, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return current


@operation
def _laguerre_weight[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gauss-Laguerre weight 1 / sum over k < n of p_k(x)**2, Christoffel's formula for the orthonormal functions;
    the weights sum to Gamma(alpha + 1)."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        total = total + current * current
        following = _laguerre_next(k, alpha, x, current, previous)
        previous = current
        current = following
        k = k + 1.0
    return 1.0 / total


@operation
def _laguerre_zeros_below[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The number of zeros of L_n^(alpha) less than x, as the sign changes along p_0(x), ..., p_n(x): a Sturm sequence
    for the orthogonal polynomials, since their three-term recurrence has positive off-diagonal coefficients. Every p_k
    is positive below the zeros, so the count starts at zero."""
    previous = x * 0.0
    current = _laguerre_start(alpha, x)
    total = x * 0.0
    k = x * 0.0
    for _ in range(n):
        following = _laguerre_next(k, alpha, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        k = k + 1.0
    return total


@operation
def _laguerre_root[F: fp](n: i32 | int, alpha: F, nf: F, position: F) -> F:
    """The zero of L_n^(alpha) at the ascending position `position` (0 based), by bisection on the number of zeros above
    x (see _laguerre_zeros_above) on [0, 4n + 2 alpha + 2], which holds every zero: eighty halvings."""
    low = position * 0.0
    high = 4.0 * nf + 2.0 * alpha + 2.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _laguerre_zeros_below(n, alpha, middle) <= position
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    return (low + high) * 0.5


@kernel
def _genlaguerre_nodes[F: fp](index: Vector[F], alpha: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _laguerre_root(n, alpha, nf, index[i])
        x_out[i] = x
        w_out[i] = _laguerre_weight(n, alpha, x)
    return x_out, w_out


@operation
def _jacobi_first[F: fp](alpha: F, beta: F, x: F) -> F:
    """P_1^(alpha, beta)(x) = (alpha + 1) + (alpha + beta + 2) (x - 1) / 2, after P_0 = 1."""
    return (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5


@operation
def _jacobi_next[F: fp](m: F, alpha: F, beta: F, x: F, current: F, previous: F) -> F:
    """The standard three-term recurrence for P_m^(alpha, beta), from P_(m-1) = current and P_(m-2) = previous."""
    s = 2.0 * m + alpha + beta
    return (
        (s - 1.0) * (s * (s - 2.0) * x + alpha * alpha - beta * beta) * current
        - 2.0 * (m + alpha - 1.0) * (m + beta - 1.0) * s * previous
    ) / (2.0 * m * (m + alpha + beta) * (s - 2.0))


@operation
def _jacobi_values[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), from P_0 = 1 and P_1 by the three-term recurrence."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        previous = current
        current = following
        m = m + 1.0
    return math.where(n == 0, x * 0.0 + 1.0, current)


@operation
def _jacobi_zeros_above[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The number of zeros of P_n^(alpha, beta) greater than x, as the sign changes along P_0(x), ..., P_n(x): every
    P_k is positive at x = 1, so the sign changes count the zeros between x and 1 (the Sturm property)."""
    previous = x * 0.0 + 1.0
    current = _jacobi_first(alpha, beta, x)
    total = _sign_change(previous, current)
    m = x * 0.0 + 2.0
    for _ in range(n - 1):
        following = _jacobi_next(m, alpha, beta, x, current, previous)
        total = total + _sign_change(current, following)
        previous = current
        current = following
        m = m + 1.0
    return total


@operation
def _jacobi_root[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, position: F) -> F:
    """The zero of P_n^(alpha, beta) at the ascending position `position` (0 based), by bisection on [-1, 1] with the
    count of zeros above x (see _jacobi_zeros_above): eighty halvings."""
    low = position * 0.0 - 1.0
    high = position * 0.0 + 1.0
    for _ in range(80):
        middle = (low + high) * 0.5
        below = _jacobi_zeros_above(n, alpha, beta, middle) >= nf - position
        low = math.where(below, middle, low)
        high = math.where(below, high, middle)
    return (low + high) * 0.5


@operation
def _jacobi_weight[F: fp](n: i32 | int, alpha: F, beta: F, nf: F, x: F) -> F:
    """The Gauss-Jacobi weight 2**(alpha + beta + 1) Gamma(n + alpha + 1) Gamma(n + beta + 1)
    / (Gamma(n + alpha + beta + 1) n!) / ((1 - x**2) P_n'(x)**2), with
    (1 - x**2) P_n' = [n (alpha - beta - (2n + alpha + beta) x) P_n
    + 2 (n + alpha) (n + beta) P_(n-1)] / (2n + alpha + beta)."""
    p = _jacobi_values(n, alpha, beta, x)
    q = _jacobi_values(n - 1, alpha, beta, x)
    s = 2.0 * nf + alpha + beta
    numerator = nf * (alpha - beta - s * x) * p + 2.0 * (nf + alpha) * (nf + beta) * q
    prefactor = math.exp(
        (alpha + beta + 1.0) * 0.6931471805599453
        + math.gammaln(nf + alpha + 1.0)
        + math.gammaln(nf + beta + 1.0)
        - math.gammaln(nf + alpha + beta + 1.0)
        - math.gammaln(nf + 1.0)
    )
    return prefactor * s * s * (1.0 - x * x) / (numerator * numerator)


@kernel
def _jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    for i in items(index.shape[0]):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = x
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x)
    return x_out, w_out


@kernel
def _sh_jacobi_nodes[F: fp](index: Vector[F], alpha: F, beta: F):
    n = index.shape[0]
    nf = index[n - 1] + 1.0
    x_out = empty_like(index)
    w_out = empty_like(index)
    scale = math.exp(-(alpha + beta + 1.0) * 0.6931471805599453)
    for i in items(index.shape[0]):
        x = _jacobi_root(n, alpha, beta, nf, index[i])
        x_out[i] = (1.0 + x) * 0.5
        w_out[i] = _jacobi_weight(n, alpha, beta, nf, x) * scale
    return x_out, w_out


def launch_rule[**P, R](rule: Kernel[P, R], n: int, dtype: type, device: Device | None, *scalars: float) -> R:
    """Run a rule kernel on `device` (the default device when None) over the node index of length n, with the rule's
    scalar parameters converted to the same dtype."""
    if n < 1:
        raise ValueError(f"a quadrature rule needs at least one node, got n = {n}")
    arguments = (np.arange(n, dtype=dtype), *(dtype(value) for value in scalars))
    return rule(*arguments) if device is None else rule[device](*arguments)


def roots_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Legendre nodes and weights, as scipy.special.roots_legendre(n): ascending nodes, weights
    summing to 2. Measured against scipy on n up to 64: float64 on neon nodes within 2e-16 and weights within 4e-12;
    float32 on apple_m4 and neon nodes within 4e-8 and weights within 3.3e-5 relative."""
    return launch_rule(_legendre_nodes, n, dtype, device)


def roots_sh_legendre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Gauss-Legendre rule on [0, 1], as scipy.special.roots_sh_legendre(n): nodes (1 + x) / 2 of
    roots_legendre, and weights that sum to 1."""
    return launch_rule(_sh_legendre_nodes, n, dtype, device)


def roots_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Gauss-Chebyshev rule of the first kind for weight 1 / sqrt(1 - x**2), as scipy.special.roots_chebyt(n): the
    closed-form nodes -cos((2k + 1) pi / (2n)) and the constant weights pi / n."""
    return launch_rule(_chebyt_nodes, n, dtype, device)


def roots_chebyu(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Gauss-Chebyshev rule of the second kind for weight sqrt(1 - x**2), as scipy.special.roots_chebyu(n): nodes
    -cos((k + 1) pi / (n + 1)) and weights pi / (n + 1) sin**2."""
    return launch_rule(_chebyu_nodes, n, dtype, device)


def roots_chebyc(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule for weight 1 / sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebyc(n): nodes
    -2 cos((2k + 1) pi / (2n)) and weights 2 pi / n."""
    return launch_rule(_chebyc_nodes, n, dtype, device)


def roots_chebys(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The Chebyshev rule of the second kind for weight sqrt(4 - x**2) on [-2, 2], as scipy.special.roots_chebys(n):
    nodes -2 cos((k + 1) pi / (n + 1)) and weights 2 pi / (n + 1) sin**2."""
    return launch_rule(_chebys_nodes, n, dtype, device)


def roots_sh_chebyt(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the first kind on [0, 1] for weight 1 / sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyt(n): nodes (1 - cos((2k + 1) pi / (2n))) / 2 and weights pi / n."""
    return launch_rule(_sh_chebyt_nodes, n, dtype, device)


def roots_sh_chebyu(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The shifted Chebyshev rule of the second kind on [0, 1] for weight sqrt(x (1 - x)), as
    scipy.special.roots_sh_chebyu(n): nodes (1 - cos((k + 1) pi / (n + 1))) / 2 and weights pi / (4 (n + 1)) sin**2."""
    return launch_rule(_sh_chebyu_nodes, n, dtype, device)


def roots_hermite(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for weight e**(-x**2), as scipy.special.roots_hermite(n): ascending
    nodes, weights summing to sqrt(pi). Nodes from the Plancherel-Rotach start and Newton on the orthonormal H_n;
    weights from Christoffel's formula. Measured against scipy on n up to 64: float64 on neon nodes within 2e-15 and
    weights within 5e-13; float32 on apple_m4 and neon nodes within 6e-7, and weights within 1e-4 relative wherever
    float32 holds them (the outer weights are near 1e-50 and underflow, as float32 cannot represent them)."""
    return launch_rule(_hermite_nodes, n, dtype, device)


def roots_hermitenorm(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Hermite nodes and weights for the probabilists' weight e**(-x**2 / 2), as
    scipy.special.roots_hermitenorm(n): the nodes sqrt(2) times those of roots_hermite, and weights sqrt(2) times
    theirs, which sum to sqrt(2 pi)."""
    return launch_rule(_hermitenorm_nodes, n, dtype, device)


def roots_laguerre(n: int, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight e**(-x) on [0, inf), as scipy.special.roots_laguerre(n):
    ascending nodes, weights summing to 1. Newton on the orthonormal Laguerre function from the Hilb start; Christoffel
    weights. Measured against scipy: see the test file."""
    return launch_rule(_genlaguerre_nodes, n, dtype, device, 0.0)


def roots_genlaguerre(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Laguerre nodes and weights for weight x**alpha e**(-x) on [0, inf), as
    scipy.special.roots_genlaguerre(n, alpha): ascending nodes, weights summing to Gamma(alpha + 1). Requires
    alpha > -1."""
    if not alpha > -1.0:
        raise ValueError(f"the generalized Laguerre rule needs alpha > -1, got alpha = {alpha}")
    return launch_rule(_genlaguerre_nodes, n, dtype, device, alpha)


def roots_jacobi(n: int, alpha: float, beta: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Jacobi nodes and weights for weight (1 - x)**alpha (1 + x)**beta on [-1, 1], as
    scipy.special.roots_jacobi(n, alpha, beta): ascending nodes. Requires alpha > -1 and beta > -1."""
    if not (alpha > -1.0 and beta > -1.0):
        raise ValueError(f"the Jacobi rule needs alpha > -1 and beta > -1, got alpha = {alpha}, beta = {beta}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha, beta)


def roots_gegenbauer(n: int, alpha: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point Gauss-Gegenbauer nodes and weights for weight (1 - x**2)**(alpha - 1/2) on [-1, 1], as
    scipy.special.roots_gegenbauer(n, alpha): the Jacobi rule with alpha = beta = alpha - 1/2. Requires alpha > -1/2."""
    if not alpha > -0.5:
        raise ValueError(f"the Gegenbauer rule needs alpha > -1/2, got alpha = {alpha}")
    return launch_rule(_jacobi_nodes, n, dtype, device, alpha - 0.5, alpha - 0.5)


def roots_sh_jacobi(n: int, p: float, q: float, dtype: type = np.float64, device=None) -> tuple[Tensor, Tensor]:
    """The n-point shifted Gauss-Jacobi nodes and weights on [0, 1] for weight x**(q - 1) (1 - x)**(p - q), as
    scipy.special.roots_sh_jacobi(n, p, q): nodes (1 + t) / 2 of the Jacobi rule with alpha = p - q (the exponent of
    1 - t) and beta = q - 1 (the exponent of 1 + t), and weights scaled by 2**(-p). Requires q > 0 and p - q > -1."""
    if not (q > 0.0 and p - q > -1.0):
        raise ValueError(f"the shifted Jacobi rule needs q > 0 and p - q > -1, got p = {p}, q = {q}")
    return launch_rule(_sh_jacobi_nodes, n, dtype, device, p - q, q - 1.0)
