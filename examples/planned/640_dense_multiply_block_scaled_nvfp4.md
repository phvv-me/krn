# Block scaled matrix multiplication

Block scaled matrix multiplication translates the linked sources into a proposed krn contract.

:::caution[Planned reference]
This desired API is not runnable yet. Syntax and mathematical fixtures can be checked independently; compilation, type-checking, device support and performance remain unverified.
:::

```python
from krn import Matrix, T, block, kernel, memory, pipelined, quantization, zeros


@kernel
def nvfp4_gemm(a: Matrix[quantization.NVFP4], b: Matrix[quantization.NVFP4], alpha: T.f32) -> Matrix[T.f32]:
    out = memory.empty((a.shape[0], b.shape[1]), dtype=T.f32, space="global")
    rows, cols = block.tile(128, 128)
    acc = zeros(T.f32, 128, 128)
    for ks in pipelined(a.shape[1], 64):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc * alpha
    return out
```

NVFP4 is an element type of the one `Matrix` (CONTRIBUTING rule 46), whose storage construction and lowering remain unfinished. This example makes that contract explicit: the format, not a separate matrix class, carries the codes and the scales.

## Expected result

- Input: A has logical shape (128, 64), B has (64, 128); only A[3, 16:32] and B[16:32, 7] have unit FP4 codes, with block reconstruction scales 2 and 3, tensor scales 1, alpha=0.5.
- Output: Only output[3, 7] is nonzero, with value 48.

## Cases to preserve

- A `Matrix[NVFP4]` carries logical shape, packed codes, block scales, tensor scale and contraction-axis layout; a raw uint8 matrix is insufficient.
- Prepare operands before launch; each 16-value block uses its own reconstruction scale, including correct handling of zero groups.
- Check packed-byte order, scale swizzle, axis choice and padding independently of GEMM; never apply K-varying scales only after the complete dot.
- The chosen extents match the studied sample family; recheck legal dimensions on the exact target and library/compiler version.

## Hardware specialization

- The algorithm consumes logical quantized tiles; the backend owns instruction-specific scale layout and packing adapters.
- A native block-scaled path must be admitted for the exact format and target; do not infer tensor-memory or SM100 instruction support on SM120.
- A separately requested dequantize-and-compute experiment is a distinct measured path, not evidence of native FP4 execution.

See [specialization](https://krn.dev/language/specialization/) for automatic choices, explicit constraints and admission checks.

## Sources

- [nvmath NVFP4 example](https://github.com/NVIDIA/nvmath-python/blob/main/examples/linalg/advanced/matmul/example34_nvfp4.py)

Implementation prerequisites: `quant-format`, `precision-format`, `precision-update`.
