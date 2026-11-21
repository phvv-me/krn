from ... import math
from ..._internals.operation import operation
from ...types.numbers.floating import fp


@operation
def _q_degree_pair[F: fp](k: F, x: F, count: int) -> tuple[F, F]:
    """Q_k(x) and Q_(k-1)(x) for the degree k (a float), by the recurrence (j + 1) Q_(j+1) = (2j + 1) x Q_j - j Q_(j-1),
    run for count steps and frozen once it reaches k. The step from degree 0 carries the constant term of Q_1 =
    x Q_0 - 1, which the recurrence's j Q_(j-1) term does not supply; Q_(-1) is taken as 0."""
    previous = x * 0.0
    current = 0.5 * math.log((1.0 + x) / (1.0 - x))
    for j in range(count):
        step = x * 0.0 + j
        following = (2.0 * step + 1.0) * x * current - step * previous - math.where(step < 0.5, x * 0.0 + 1.0, x * 0.0)
        following = following / (step + 1.0)
        advance = step < k
        previous = math.where(advance, current, previous)
        current = math.where(advance, following, current)
    return current, previous
