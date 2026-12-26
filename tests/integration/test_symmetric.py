import numpy as np

import krn
from krn import la
from krn import types as T


def bounded(got: krn.Tensor, want: np.ndarray, most: np.ndarray, eps: float) -> None:
    """Every element within 12 roundings of the sum of the magnitudes that make it up."""
    error = np.abs(got.numpy().astype(np.float64) - want)
    assert (error <= 12 * eps * np.maximum(most, 1e-3)).all(), float((error / np.maximum(most, 1e-3)).max() / eps)


def test_a_symmetric_matrix_agrees_with_the_full_one_after_every_operation_on_every_device() -> None:
    rng = np.random.default_rng(3)
    for device in krn.devices():
        for kind in (np.float32, np.float16):
            eps = float(np.finfo(kind).eps)
            for n, k in ((5, 3), (100, 64), (1030, 100), (2048, 64), (3001, 40)):
                x = (rng.uniform(-1, 1, (n, k)) / k**0.5).astype(kind)
                c = np.tril(rng.uniform(-1, 1, (n, n)).astype(kind))
                c += np.tril(c, -1).T
                b = rng.uniform(-1 / n, 1 / n, (n, 5)).astype(kind)
                a = rng.uniform(-1 / n, 1 / n, (37, n)).astype(kind)
                f, d, e, h = (each.astype(np.float64) for each in (x, c, b, a))
                full, most = f @ f.T, np.abs(f) @ np.abs(f).T
                rows, columns = krn.tensor(x, device=device), krn.tensor(np.ascontiguousarray(x.T), device=device)

                s = la.Symmetric.from_dense(krn.tensor(np.tril(c), device=device))
                np.testing.assert_array_equal(s.to_dense().numpy(), c)
                bounded(s @ krn.tensor(b, device=device), d @ e, np.abs(d) @ np.abs(e), eps)
                bounded(s @ krn.tensor(b[:, 0], device=device), d @ e[:, 0], np.abs(d) @ np.abs(e[:, 0]), eps)
                for turn in range(4):
                    s.update_(columns.T if turn % 2 else rows, alpha=0.5, beta=0.5)
                want = d / 16 + 0.9375 * full
                bounded(s.to_dense(), want, np.abs(d) + most, eps)
                np.testing.assert_array_equal(s.to_dense().numpy(), s.to_dense().numpy().T)
                bounded(s.shift_(0.25).diagonal(), np.diag(want) + 0.25, np.diag(np.abs(d) + most), eps)

                g = la.Symmetric.gram(rows)
                bounded((g + 2.0 * g).to_dense(), 3 * full, 3 * most, eps)
                bounded((g @ g).to_dense(), full @ full, most @ most, eps)
                bounded(
                    g.congruence(krn.tensor(a, device=device)).to_dense(),
                    h @ full @ h.T,
                    np.abs(h) @ most @ np.abs(h).T,
                    eps,
                )
                wide = la.Symmetric.zeros(n, T.f32, device).update_(rows)
                bounded(wide.to_dense(), full, most, eps)


def test_a_stack_of_symmetric_matrices_updates_and_multiplies_matrix_by_matrix_on_every_device() -> None:
    rng = np.random.default_rng(5)
    x, v = rng.uniform(-1, 1, (3, 77, 20)).astype(np.float32), rng.uniform(-1, 1, (3, 77, 4)).astype(np.float32)
    f = x.astype(np.float64)
    full, most = f @ f.swapaxes(1, 2), np.abs(f) @ np.abs(f).swapaxes(1, 2)
    eps = float(np.finfo(np.float32).eps)
    for device in krn.devices():
        g = la.Symmetric.gram(krn.tensor(x, device=device))
        bounded(g.to_dense(), full, most, eps)
        bounded(g @ krn.tensor(v, device=device), full @ v, most @ np.abs(v), eps)
        bounded(g.diagonal(), np.einsum("pii->pi", full), np.einsum("pii->pi", most), eps)
