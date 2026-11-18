"""The orthogonal polynomials of scipy.special (the eval_* names, without the prefix) and of torch.special (its own
names), each by its three-term recurrence over a runtime integer degree n. A degree below zero gives zero, and the
recurrence is exact in the sense that every step is one multiplication-and-subtraction of the previous two values.
At an infinite x the value is the infinity of the leading power: x**n for a positive leading coefficient, and (-x)**n
for the Laguerre pair, whose leading coefficient is (-1)**n / n!. Gegenbauer and Jacobi stay NaN there, since the sign
of their leading coefficient depends on the parameters.
The torch names take the operand first and the degree second, as torch does; their values equal the scipy functions
named in each docstring, except where torch's definition is a shifted form.

Measured on apple_m4 in float32 against scipy float64, degrees 0 to 15 on each family's domain. Two figures per family:
the largest absolute error, and the largest relative error where |scipy| >= 1e-2 (near a zero of a polynomial the
relative error has no meaning and grows; the absolute figure is then the one to read). The tests assert
|error| <= rtol * max(|scipy|, floor), with rtol and floor as listed.

- chebyt: absolute 5.7e-7, relative 9.6e-6 (rtol 5e-4, floor 1e-5). The review's sample, degree 9 on [-1, 1], gives
  relative 1.55e-4 with absolute 9.9e-7: that relative figure is taken at a zero of T_9, so the absolute one governs.
- chebyu 4.8e-6, relative 5.9e-6 (rtol 2e-4, floor 1e-5); chebyc relative 5.4e-6 (rtol 1e-4, floor 1e-5).
- sh_chebyu absolute 1.4e-5, relative 1.5e-5 (rtol 1e-3, floor 1e-3).
- legendre absolute 8.8e-7, relative 6.4e-6 (rtol 5e-4, floor 1e-5).
- hermite absolute 3.6e8 (on values of that size), relative 2.8e-5 (rtol 1e-4, floor 1e-3); laguerre relative 4.5e-5
  (rtol 2e-4, floor 1e-4).
- genlaguerre absolute 4.2e-4, relative 5.9e-4 (rtol 2e-3, floor 1e-2); gegenbauer relative 1.1e-5 (rtol 1e-4, floor
  1e-3).
- jacobi relative 6.3e-5 (rtol 3e-4, floor 5e-3); sh_jacobi relative 6.5e-6, absolute 3.9e-6 (rtol 1e-4, floor 1e-5).
- The torch V and W kinds against their closed forms: relative 1.3e-5 and 2.2e-5 (rtol 5e-4, floor 1e-5).
- chebys, sh_chebyt, sh_legendre, hermitenorm and the shifted torch names share these recurrences through an affine
  argument map; they are asserted by the tests but not separately measured.

On apple_m4 each sub in these kernels prints the target's float32 subnormal-flush notice at compile time. The notice is
a static fact of the target (sub flushes subnormal operands), not a value effect: the operands here stay in [-1, 1] and
away from the subnormal range."""

from krn import math
from krn._internals.operation import operation, specialize
from krn.compiler.dtypes import F16
from krn.facts.targets import Target
from krn.math.gamma_beta import gammaln
from krn.types import f32, i32
from krn.types.numbers.floating import fp


@operation
def _zero_like[F: fp](x: F) -> F:
    """Zero for every x that is not NaN, and NaN for a NaN x; x * 0.0 would be a NaN at an infinity."""
    return math.where(x == x, 0.0, x * 1.0)


@operation
def _leading_power[F: fp](n: i32 | int, x: F) -> F:
    """The infinity of x**n at an infinite x: +inf for an even n, and x itself for an odd n."""
    return math.where(n % 2 == 0, x * x * 1.0, x * 1.0)


@operation
def _past[F: fp](leading: F, value: F) -> F:
    """`value`, what a recurrence reached at a finite x, with a NaN replaced by the infinity on the side of `leading`.

    Once 2 terms in a row are past the type the recurrence computes inf - inf. That happens where x is beyond every
    zero, so the polynomial is past the type too, with the sign of its leading term; `leading` is x**n or x by the
    parity of n, which has that sign."""
    return math.where(value != value, leading / 0.0, value)


@operation
def _restored[F: fp](value: F, scaled: F) -> F:
    """`value` times 2**scaled, the power of two a recurrence divided its terms by.

    The product is taken in 2 steps, so a value that is back inside the type is exact and one past it is the
    infinity of its sign. A zero stays zero."""
    half = math.exp2(scaled * 0.5)
    return math.where(value == 0.0, value, value * half * half)


@operation
def _chebyshev_t[F: fp](n: i32 | int, x: F) -> F:
    """T_n(x), the Chebyshev polynomial of the first kind: T_0 = 1, T_1 = x, T_(k+1) = 2 x T_k - T_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _chebyshev_u[F: fp](n: i32 | int, x: F) -> F:
    """U_n(x), the Chebyshev polynomial of the second kind: U_0 = 1, U_1 = 2 x, the recurrence of T_n."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _chebyshev_v[F: fp](n: i32 | int, x: F) -> F:
    """V_n(x), the Chebyshev polynomial of the third kind: V_0 = 1, V_1 = 2 x - 1, the recurrence of T_n."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x - 1.0
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _chebyshev_w[F: fp](n: i32 | int, x: F) -> F:
    """W_n(x), the Chebyshev polynomial of the fourth kind: W_0 = 1, W_1 = 2 x + 1, the recurrence of T_n."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x + 1.0
    for _ in range(n - 1):
        following = 2.0 * x * current - previous
        previous = current
        current = following
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _hermite_h[F: fp](n: i32 | int, x: F) -> F:
    """H_n(x), the physicists' Hermite polynomial: H_0 = 1, H_1 = 2 x, H_(k+1) = 2 x H_k - 2 k H_(k-1).

    The 2 terms are divided by 2**60 whenever the new one passes it, and the result is multiplied back
    (`_restored`), so a value past the type is the infinity of its own sign, where 2 infinite terms would give a NaN."""
    one = _zero_like(x) + 1.0
    previous = one
    current = 2.0 * x
    index = one
    scaled = _zero_like(x)
    for _ in range(n - 1):
        following = 2.0 * x * current - 2.0 * index * previous
        large = math.abs(following) > 1.152921504606847e18
        previous = math.where(large, current * 8.673617379884035e-19, current)
        current = math.where(large, following * 8.673617379884035e-19, following)
        scaled = scaled + math.where(large, 60.0, 0.0)
        index = index + 1.0
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, _leading_power(n, x), current), _restored(current, scaled))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _hermite_he[F: fp](n: i32 | int, x: F) -> F:
    """He_n(x), the probabilists' Hermite polynomial: He_0 = 1, He_1 = x, He_(k+1) = x He_k - k He_(k-1).

    The 2 terms are kept inside the type as those of `_hermite_h` are."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    index = one
    scaled = _zero_like(x)
    for _ in range(n - 1):
        following = x * current - index * previous
        large = math.abs(following) > 1.152921504606847e18
        previous = math.where(large, current * 8.673617379884035e-19, current)
        current = math.where(large, following * 8.673617379884035e-19, following)
        scaled = scaled + math.where(large, 60.0, 0.0)
        index = index + 1.0
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, _leading_power(n, x), current), _restored(current, scaled))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _laguerre[F: fp](n: i32 | int, x: F) -> F:
    """L_n(x), the Laguerre polynomial: L_0 = 1, L_1 = 1 - x, (k+1) L_(k+1) = (2k + 1 - x) L_k - k L_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = one - x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0 - x) * current - index * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, -x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _legendre[F: fp](n: i32 | int, x: F) -> F:
    """P_n(x), the Legendre polynomial: P_0 = 1, P_1 = x, (k+1) P_(k+1) = (2k + 1) x P_k - k P_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0) * x * current - index * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), _past(infinite, current))
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """C_n^(alpha)(x), the Gegenbauer polynomial: C_0 = 1, C_1 = 2 alpha x,
    (k+1) C_(k+1) = 2 (k + alpha) x C_k - (k + 2 alpha - 1) C_(k-1)."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = 2.0 * alpha * x
    index = one
    for _ in range(n - 1):
        following = (2.0 * (index + alpha) * x * current - (index + 2.0 * alpha - 1.0) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    return math.where(n < 0, zero, math.where(n == 0, one, current))


@operation
def _genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """L_n^(alpha)(x), the generalized Laguerre polynomial: L_0 = 1, L_1 = 1 + alpha - x,
    (k+1) L_(k+1) = (2k + 1 + alpha - x) L_k - (k + alpha) L_(k-1)."""
    one = _zero_like(x) + 1.0
    previous = one
    current = one + alpha - x
    index = one
    for _ in range(n - 1):
        following = ((2.0 * index + 1.0 + alpha - x) * current - (index + alpha) * previous) / (index + 1.0)
        previous = current
        current = following
        index = index + 1.0
    infinite = _leading_power(n, -x)
    zero = _zero_like(x)
    # x - x is NaN for an infinite x, where the recurrence computes inf - inf, and for a NaN x, which stays one
    reached = math.where(x - x != 0.0, math.where(x == x, infinite, current), current)
    return math.where(n < 0, zero, math.where(n == 0, zero + 1.0, reached))


@operation
def _jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """P_n^(alpha, beta)(x), the Jacobi polynomial, by the standard three-term recurrence from P_0 = 1 and
    P_1 = (alpha + 1) + (alpha + beta + 2)(x - 1) / 2."""
    zero = _zero_like(x)
    one = zero + 1.0
    previous = one
    current = (alpha + 1.0) + (alpha + beta + 2.0) * (x - 1.0) * 0.5
    index = one
    for _ in range(n - 1):
        total = 2.0 * index + alpha + beta
        leading = 2.0 * (index + 1.0) * (index + 1.0 + alpha + beta) * total
        middle = (total + 1.0) * ((total + 2.0) * total * x + alpha * alpha - beta * beta) * current
        trailing = 2.0 * (index + alpha) * (index + beta) * (total + 2.0) * previous
        following = (middle - trailing) / leading
        previous = current
        current = following
        index = index + 1.0
    return math.where(n < 0, zero, math.where(n == 0, one, current))


@operation
def chebyt[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the first kind T_n(x); scipy's eval_chebyt(n, x)."""
    return _chebyshev_t(n, x)


@operation
def chebyu[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial of the second kind U_n(x); scipy's eval_chebyu(n, x)."""
    return _chebyshev_u(n, x)


@operation
def chebyc[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial C_n(x) = 2 T_n(x / 2), the scipy convention; scipy's eval_chebyc(n, x)."""
    return 2.0 * _chebyshev_t(n, x * 0.5)


@operation
def chebys[F: fp](n: i32 | int, x: F) -> F:
    """Chebyshev polynomial S_n(x) = U_n(x / 2), the scipy convention; scipy's eval_chebys(n, x)."""
    return _chebyshev_u(n, x * 0.5)


@operation
def hermite[F: fp](n: i32 | int, x: F) -> F:
    """The physicists' Hermite polynomial H_n(x); scipy's eval_hermite(n, x)."""
    return _hermite_h(n, x)


@operation
def hermitenorm[F: fp](n: i32 | int, x: F) -> F:
    """The probabilists' Hermite polynomial He_n(x); scipy's eval_hermitenorm(n, x)."""
    return _hermite_he(n, x)


@operation
def laguerre[F: fp](n: i32 | int, x: F) -> F:
    """The Laguerre polynomial L_n(x); scipy's eval_laguerre(n, x)."""
    return _laguerre(n, x)


@operation
def legendre[F: fp](n: i32 | int, x: F) -> F:
    """The Legendre polynomial P_n(x); scipy's eval_legendre(n, x)."""
    return _legendre(n, x)


@operation
def gegenbauer[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The Gegenbauer polynomial C_n^(alpha)(x); scipy's eval_gegenbauer(n, alpha, x)."""
    return _gegenbauer(n, alpha, x)


@operation
def genlaguerre[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """The generalized Laguerre polynomial L_n^(alpha)(x); scipy's eval_genlaguerre(n, alpha, x)."""
    return _genlaguerre(n, alpha, x)


@operation
def assoc_laguerre[F: fp](x: F, n: i32 | int, k: F) -> F:
    """The associated Laguerre polynomial L_n^(k)(x), as scipy.special.assoc_laguerre: genlaguerre with alpha = k, in
    scipy's argument order. Measured against scipy on n <= 5 and x in [-2, 6]: relative 1.5e-6 in float32."""
    return genlaguerre(n, k, x)


@operation
def _assoc_legendre_nonnegative[F: fp](n: i32 | int, m: i32 | int, x: F, root: F) -> F:
    """P_n^m(x) for m >= 0, where root = (1 - x**2)**(1/2) is passed in so that an angle supplies its sine without
    the cancellation of 1 - cos**2: the diagonal (-1)**m (2m - 1)!! root**m, then the recurrence in n,
    (k - m) P_k = (2k - 1) x P_(k-1) - (k + m - 1) P_(k-2). Zero for m > n."""
    diagonal = x * 0.0 + 1.0
    odd = x * 0.0 + 1.0
    order = x * 0.0
    for _ in range(m):
        diagonal = diagonal * (-odd) * root
        odd = odd + 2.0
        order = order + 1.0
    previous = diagonal
    current = x * (2.0 * order + 1.0) * diagonal
    index = order + 2.0
    for _ in range(n - m - 1):
        following = (x * (2.0 * index - 1.0) * current - (index + order - 1.0) * previous) / (index - order)
        previous = current
        current = following
        index = index + 1.0
    value = math.where(n == m, diagonal, current)
    return math.where(m > n, x * 0.0, value)


@operation
def assoc_legendre_p[F: fp](n: i32 | int, m: i32 | int, x: F) -> F:
    """The associated Legendre function P_n^m(x) with the Condon-Shortley phase, as scipy.special.assoc_legendre_p: zero
    for |m| > n; a negative order gives (-1)**|m| (n - |m|)! / (n + |m|)! times P_n^|m|, scipy's convention; NaN outside
    [-1, 1]. Measured against scipy on n <= 8 and -4 <= m <= 8: relative 5e-6 in float32 on apple_m4 and neon."""
    count = x * 0.0
    for _ in range(n):
        count = count + 1.0
    order = x * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = math.where(odd, x * 0.0 - 1.0, x * 0.0 + 1.0)
    # (n + |m|)! / (n - |m|)! as the product of the whole numbers between, one rounding per factor
    product = x * 0.0 + 1.0
    factor = count - order + 1.0
    for _ in range(-2 * m):
        product = product * factor
        factor = factor + 1.0
    ratio = 1.0 / product
    root = math.sqrt(1.0 - x * x)
    mirrored = sign * ratio * _assoc_legendre_nonnegative(n, -m, x, root)
    value = math.where(m < 0, mirrored, _assoc_legendre_nonnegative(n, m, x, root))
    return math.where(order > count, x * 0.0, value)


@operation
def sph_legendre_p[F: fp](n: i32 | int, m: i32 | int, theta: F) -> F:
    """The normalized associated Legendre function of scipy.special.sph_legendre_p: sqrt((2n + 1) / (4 pi) (n - |m|)! /
    (n + |m|)!) P_n^m(cos theta), zero for |m| > n. For a negative order the sign (-1)**|m| applies once, and the
    normalization is that of |m|, as scipy has it. The sine is |sin theta|, so the value is even in theta as cos theta
    is. Measured with the measure tool on n <= 8, orders -9 to 8 and the wide sample of theta: largest relative error
    4.1e-6 in float32 on apple_m4 and 2.7e-6 on neon."""
    count = theta * 0.0
    for _ in range(n):
        count = count + 1.0
    order = theta * 0.0
    for _ in range(m):
        order = order + 1.0
    for _ in range(-m):
        order = order + 1.0
    odd = math.floor(order * 0.5) * 2.0 != order
    sign = math.where(odd, theta * 0.0 - 1.0, theta * 0.0 + 1.0)
    ratio = math.exp(0.5 * (math.gammaln(count - order + 1.0) - math.gammaln(count + order + 1.0)))
    norm = math.sqrt((2.0 * count + 1.0) / 12.566370614359172) * ratio
    x = math.cos(theta)
    root = math.abs(math.sin(theta))
    mirrored = sign * _assoc_legendre_nonnegative(n, -m, x, root)
    value = norm * math.where(m < 0, mirrored, _assoc_legendre_nonnegative(n, m, x, root))
    return math.where(order > count, theta * 0.0, value)


@operation
def jacobi[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """The Jacobi polynomial P_n^(alpha, beta)(x); scipy's eval_jacobi(n, alpha, beta, x)."""
    return _jacobi(n, alpha, beta, x)


@operation
def sh_chebyt[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the first kind T_n(2x - 1); scipy's eval_sh_chebyt(n, x)."""
    return _chebyshev_t(n, 2.0 * x - 1.0)


@operation
def sh_chebyu[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Chebyshev polynomial of the second kind U_n(2x - 1); scipy's eval_sh_chebyu(n, x)."""
    return _chebyshev_u(n, 2.0 * x - 1.0)


@operation
def sh_legendre[F: fp](n: i32 | int, x: F) -> F:
    """The shifted Legendre polynomial P_n(2x - 1); scipy's eval_sh_legendre(n, x)."""
    return _legendre(n, 2.0 * x - 1.0)


@operation
def sh_jacobi[F: fp](n: i32 | int, p: F, q: F, x: F) -> F:
    """The shifted Jacobi polynomial G_n(p, q, x) = P_n^(p - q, q - 1)(2x - 1) / binom(2n + p - 1, n), scipy's
    normalization, for p > 0; scipy's eval_sh_jacobi(n, p, q, x). The factor is exp of gammaln differences."""
    degree = _zero_like(x)
    for _ in range(n):
        degree = degree + 1.0
    scale = math.exp(gammaln(degree + 1.0) + gammaln(degree + p) - gammaln(2.0 * degree + p))
    return scale * _jacobi(n, p - q, q - 1.0, 2.0 * x - 1.0)


@operation
def chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_t: T_n(x), the operand first and the degree second, as torch takes them."""
    return _chebyshev_t(n, x)


@operation
def chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_u: U_n(x), with torch's argument order."""
    return _chebyshev_u(n, x)


@operation
def chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_v: V_n(x), the third kind, with torch's argument order."""
    return _chebyshev_v(n, x)


@operation
def chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.chebyshev_polynomial_w: W_n(x), the fourth kind, with torch's argument order."""
    return _chebyshev_w(n, x)


@operation
def shifted_chebyshev_polynomial_t[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_t: T_n(2x - 1), with torch's argument order."""
    return _chebyshev_t(n, 2.0 * x - 1.0)


@operation
def shifted_chebyshev_polynomial_u[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_u: U_n(2x - 1), with torch's argument order."""
    return _chebyshev_u(n, 2.0 * x - 1.0)


@operation
def shifted_chebyshev_polynomial_v[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_v: V_n(2x - 1), with torch's argument order."""
    return _chebyshev_v(n, 2.0 * x - 1.0)


@operation
def shifted_chebyshev_polynomial_w[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.shifted_chebyshev_polynomial_w: W_n(2x - 1), with torch's argument order."""
    return _chebyshev_w(n, 2.0 * x - 1.0)


@operation
def hermite_polynomial_h[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_h: the physicists' H_n(x), with torch's argument order."""
    return _hermite_h(n, x)


@operation
def hermite_polynomial_he[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.hermite_polynomial_he: the probabilists' He_n(x), with torch's argument order."""
    return _hermite_he(n, x)


@operation
def laguerre_polynomial_l[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.laguerre_polynomial_l: L_n(x), with torch's argument order."""
    return _laguerre(n, x)


@operation
def legendre_polynomial_p[F: fp](x: F, n: i32 | int) -> F:
    """torch.special.legendre_polynomial_p: P_n(x), with torch's argument order."""
    return _legendre(n, x)


# a half precision operand of a recurrence: its steps pass values a half cannot hold (H_7(3) is 39,024), so the row
# of that one operand computes in float32 and rounds once, whatever the integer operands are
HALF_OPERAND = {"F": frozenset({F16})}


@specialize(hermite, Target, binds=HALF_OPERAND)
def _hermite_half[F: fp](n: i32 | int, x: F) -> F:
    """`hermite` of a half precision operand, computed in float32 and rounded once."""
    return hermite(n, x.to(f32)).to(x.dtype)


@specialize(hermitenorm, Target, binds=HALF_OPERAND)
def _hermitenorm_half[F: fp](n: i32 | int, x: F) -> F:
    """`hermitenorm` of a half precision operand, computed in float32 and rounded once."""
    return hermitenorm(n, x.to(f32)).to(x.dtype)


@specialize(hermite_polynomial_h, Target, binds=HALF_OPERAND)
def _hermite_polynomial_h_half[F: fp](x: F, n: i32 | int) -> F:
    """`hermite_polynomial_h` of a half precision operand, computed in float32 and rounded once."""
    return hermite_polynomial_h(x.to(f32), n).to(x.dtype)


@specialize(hermite_polynomial_he, Target, binds=HALF_OPERAND)
def _hermite_polynomial_he_half[F: fp](x: F, n: i32 | int) -> F:
    """`hermite_polynomial_he` of a half precision operand, computed in float32 and rounded once."""
    return hermite_polynomial_he(x.to(f32), n).to(x.dtype)


@specialize(genlaguerre, Target, binds=HALF_OPERAND)
def _genlaguerre_half[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """`genlaguerre` of half precision operands, computed in float32 and rounded once."""
    return genlaguerre(n, alpha.to(f32), x.to(f32)).to(x.dtype)


@specialize(assoc_laguerre, Target, binds=HALF_OPERAND)
def _assoc_laguerre_half[F: fp](x: F, n: i32 | int, k: F) -> F:
    """`assoc_laguerre` of a half precision operand, computed in float32 and rounded once."""
    return assoc_laguerre(x.to(f32), n, k.to(f32)).to(x.dtype)


@specialize(assoc_legendre_p, Target, binds=HALF_OPERAND)
def _assoc_legendre_p_half[F: fp](n: i32 | int, m: i32 | int, x: F) -> F:
    """`assoc_legendre_p` of a half precision operand, computed in float32 and rounded once."""
    return assoc_legendre_p(n, m, x.to(f32)).to(x.dtype)


@specialize(gegenbauer, Target, binds=HALF_OPERAND)
def _gegenbauer_half[F: fp](n: i32 | int, alpha: F, x: F) -> F:
    """`gegenbauer` of half precision operands, computed in float32 and rounded once: a term of the recurrence is
    past a half where the value is not."""
    return gegenbauer(n, alpha.to(f32), x.to(f32)).to(x.dtype)


@specialize(jacobi, Target, binds=HALF_OPERAND)
def _jacobi_half[F: fp](n: i32 | int, alpha: F, beta: F, x: F) -> F:
    """`jacobi` of half precision operands, computed in float32 and rounded once."""
    return jacobi(n, alpha.to(f32), beta.to(f32), x.to(f32)).to(x.dtype)


@specialize(sh_jacobi, Target, binds=HALF_OPERAND)
def _sh_jacobi_half[F: fp](n: i32 | int, p: F, q: F, x: F) -> F:
    """`sh_jacobi` of half precision operands, computed in float32 and rounded once."""
    return sh_jacobi(n, p.to(f32), q.to(f32), x.to(f32)).to(x.dtype)
