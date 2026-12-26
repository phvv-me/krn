# Symmetric rank-k updates

`krn.la.syrk(x)` returns XXᵀ in FP32 with both triangles written, for a dense X of shape (n, k) or for packed rows.
A dense X also takes an addend.

```python
from krn import la

gram = la.syrk(x)
trailing = la.syrk(panel, trailing, alpha=-1.0, beta=1.0)
```

The formula is **α XXᵀ + β C**. Only the lower triangle of C is read, and the result has the type of C, or FP32 without
one. X may hold halves where C holds FP32.

- With samples in the columns, center each row first and use `alpha=1/(k-1)` for the sample covariance.
- Forming a Gram matrix squares the spectral condition number for full column rank. Use QR or SVD for ill-conditioned
  data when the solve matters.
- A blocked Cholesky trailing update is `la.syrk(panel, trailing, alpha=-1, beta=1)`.

A dense X takes one block a tile of the lower half, which adds C and writes the mirror. On NVIDIA an X of 1,024 columns
or more takes cuBLAS through `la.Symmetric`. Packed rows
(CSR, COO, ELL and BSR of FP8, FP16, BF16 or FP32) take one dot a triangular entry, or a tile of 16 rows a block where
the rows hold aligned runs of 16 columns. The device checks the runs and the keys of each tile, and a tile that fails
merges its rows. `krn.trace()` names the path.

## Keeping the lower half

`la.Symmetric` holds only the lower half of a symmetric matrix and updates it in place.
Use it for sums of many Gram products: covariance, GPTQ and K-FAC statistics, Shampoo.

```python
from krn import la
from krn import types as T

s = la.Symmetric.zeros(n, T.f32, device)
for x in batches:
    s.update_(x.T, alpha=1 / count)
s.shift_(0.01)
y = s @ b
full = s.to_dense()
```

`update_` computes β S + α X Xᵀ. X may be a transposed view and may hold halves where S holds
FP32. A matrix of shape (m, n, k) gives a stack of m symmetric matrices.

| Stays symmetric | Written as | Work against the full form |
|---|---|---|
| Sum and scaling | `s + t`, `0.5 * s`, `s.add_(t, alpha, beta)` | half |
| Gram product and update | `Symmetric.gram(x)`, `s.update_(x)` | half |
| S S | `s @ s` | half, after `to_dense` |
| A S Aᵀ | `s.congruence(a)` | three quarters |
| S T for two different matrices | refused | write `s @ t.to_dense()` |

The buffer `s.values` holds the diagonal blocks, then the squares below them, each level twice the
side of the last. This is the recursive packed format. One level is one batched product. A diagonal
block is halved while the bytes that saves take the device longer to move than one more launch.
Rows are padded to equal blocks, which costs a copy of X where n is no multiple. Any library reads
the buffer through DLPack without a copy.

A product with a dense matrix saves no arithmetic and runs in more, smaller pieces, so it is up to
1.7 times slower than the full one. Accumulate in the half and call `to_dense()` before many products.
Sparse X takes `la.syrk`.
