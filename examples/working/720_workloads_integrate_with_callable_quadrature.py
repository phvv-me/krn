"""Callable quadrature: a fixed Gauss rule integrates the function a kernel argument names

`integrate` takes the integrand as `fn`, a kernel argument, and sums the rule in node order on one thread, so each run
gives the same bits. The nodes and weights are data: the Gauss-Legendre rule of NumPy's `leggauss` on [-1, 1], mapped to
[lo, hi] inside the kernel. The result is a one-element vector, since a kernel returns arrays. A rule with five nodes is
exact for every polynomial of degree 9 or less, so the cube on [0, 2] integrates to exactly 4, and two nodes integrate
the square on [0, 1] to 1/3; swapping the bounds flips the sign. The float32 results are checked against those closed
forms and against the same rule in float64. The rule has no error estimate and no adaptive step: it is a building
block, not a solver.

Milestone: 1
Topics: kernel arguments, fixed-order reductions, full, Vector outputs
Needs: 155_language_name_a_specialization
"""

import logging

import numpy as np

import krn
from krn import Kernel, Vector, full, items, kernel
from krn import types as T

log = logging.getLogger("720_workloads_integrate_with_callable_quadrature")


@kernel
def square(x: T.f32) -> T.f32:
    return x * x


@kernel
def cube(x: T.f32) -> T.f32:
    return x * x * x


@kernel
def integrate(
    nodes: Vector[T.f32],
    weights: Vector[T.f32],
    lo: T.f32,
    hi: T.f32,
    fn: Kernel[[T.f32], T.f32],
) -> Vector[T.f32]:
    """The fixed rule: half the width times the sum over nodes of weight * fn(point), summed in node order."""
    total = full(1, 0.0, dtype=T.f32)
    half = (hi - lo) / 2
    for i in items(1):
        acc = T.f32(0.0)
        for k in range(nodes.shape[0]):
            point = (hi + lo) / 2 + half * nodes[k]
            acc = acc + weights[k] * fn(point)
        total[i] = half * acc
    return total


def reference(nodes: np.ndarray, weights: np.ndarray, lo: float, hi: float, fn) -> float:
    """The same rule in float64, which the float32 kernel is measured against."""
    points = (hi + lo) / 2 + (hi - lo) / 2 * nodes.astype(np.float64)
    return float((hi - lo) / 2 * np.sum(weights.astype(np.float64) * fn(points)))


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    nodes2, weights2 = (a.astype(np.float32) for a in np.polynomial.legendre.leggauss(2))
    total = integrate(nodes2, weights2, 0.0, 1.0, fn=square).numpy().item()
    np.testing.assert_allclose(total, 1 / 3, rtol=1e-6)
    flipped = integrate(nodes2, weights2, 1.0, 0.0, fn=square).numpy().item()
    np.testing.assert_allclose(flipped, -1 / 3, rtol=1e-6)

    nodes5, weights5 = (a.astype(np.float32) for a in np.polynomial.legendre.leggauss(5))
    np.testing.assert_allclose(integrate(nodes5, weights5, 0.0, 2.0, fn=cube).numpy().item(), 4.0, rtol=1e-6)

    nodes9, weights9 = (a.astype(np.float32) for a in np.polynomial.legendre.leggauss(9))
    lo, hi = -0.5, 1.5
    kernel_total = integrate(nodes9, weights9, lo, hi, fn=square).numpy().item()
    np.testing.assert_allclose(kernel_total, reference(nodes9, weights9, lo, hi, np.square), rtol=1e-5)
    log.info("%s integrate agrees with the closed forms 1/3, -1/3 and 4 and with the float64 rule", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
