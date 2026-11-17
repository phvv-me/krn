## [ ] Translated references {#translations-8}
Gate: Code is a proposed contract; independent fixture checks do not establish compilation or hardware execution.

### [ ] Scaled low precision update {#translation-scaled-update}
Depends: #precision-scales #precision-update #precision-error
Refs: 145

Implement the proposed scaled low precision update contract with its independent fixture before optimizing.

- Input: C filled with 100; Uq=\[\[1, 2], \[3, 4]], Vq=\[\[5, 7], \[6, 8]], scales 0.5 and 2.
- Expected: Output \[\[81, 78], \[57, 50]]; these tiny integer operands are exactly representable in E4M3FN.
- Input values are already quantized; packing, rounding and scale creation belong to a separate preparation step.
- Compare to original-input and reconstructed-input references so quantization and arithmetic errors are not conflated.
- Tensor-wide reconstruction scales may factor outside this product; scales varying along K must be applied per reduction block.
- NVFP4, MXFP8 and FNUZ encodings need explicit different representations, not a renamed dtype.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Matrix, T, kernel

@kernel
def update(
    c: Matrix[T.f32], u: Matrix[T.f8e4m3fn], v: Matrix[T.f8e4m3fn],
    scale_u: T.f32, scale_v: T.f32,
) -> Matrix[T.f32]:
    product = u.dot(v.transpose(), acc=T.f32).to(T.f32)
    return c - product * (scale_u * scale_v)
```

### [ ] Block scaled matrix multiplication {#translation-nvfp4}
Depends: #quant-format #precision-update #precision-fp8 #precision-mxfp8 #precision-nvfp4
Refs: 146

Implement the proposed block scaled matrix multiplication contract with its independent fixture before optimizing.

- Input: A has logical shape (128, 64), B has (64, 128); only A\[3, 16:32] and B\[16:32, 7] have unit FP4 codes, with block reconstruction scales 2 and 3, tensor scales 1, alpha=0.5.
- Expected: Only output\[3, 7] is nonzero, with value 48.
- QMatrix carries logical shape, packed codes, block scales, tensor scale and contraction-axis layout; a raw uint8 matrix is insufficient.
- Prepare operands before launch; each 16-value block uses its own reconstruction scale, including correct handling of zero groups.
- Check packed-byte order, scale swizzle, axis choice and padding independently of GEMM; never apply K-varying scales only after the complete dot.
- The chosen extents match the studied sample family; recheck legal dimensions on the exact target and library/compiler version.

Proposed syntax and arithmetic are not execution evidence.

```python
from krn import Matrix, QMatrix, T, block, formats, kernel, memory, pipelined, zeros

@kernel
def nvfp4_gemm(
    a: QMatrix[formats.NVFP4], b: QMatrix[formats.NVFP4], alpha: T.f32
) -> Matrix[T.f32]:
    out = memory.empty((a.shape[0], b.shape[1]), dtype=T.f32, space="global")
    rows, cols = block.tile(128, 128)
    acc = zeros(T.f32, 128, 128)
    for ks in pipelined(a.shape[1], 64):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc * alpha
    return out
```
