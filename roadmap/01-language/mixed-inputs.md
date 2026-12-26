## [ ] Mixed inputs: layouts, sparsity and precision {#mixed-inputs}
Refs: math-semantics.md, ../08-numeric-formats/dot-precision.md, ../05-profiling/bench-variants.md

### The rule: classify a mix by what it changes
- **Layout** changes only how the same values are read: row-major, column-major, transposed, strided slices, NHWC and NCHW, broadcast views, tiled and swizzled storage. Mixed layouts are always accepted, with no flag: a layout is a view (`.T`, `transpose`, slices already are), the compiler specializes the read (NN, NT, TN and TT GEMM share one source), and a copy happens only where the hardware demands a layout (a TMA descriptor, cuSPARSELt's alignment), is made once and is reported as a `PerformanceWarning` with the bytes copied, never silent.
- **Sparsity** belongs to the operand. Dense matrices, `Csr`, `Coo`, `Ell`, `Bsr`
  and `NM` declare their own storage. Never infer structure by scanning values or
  silently prune or unpack an operand. `NM.from_dense` checks its pattern and
  `NM.prune` explicitly changes values.

### Current device products

`a @ b` uses dense matmul, sparse matrix or vector dispatch, or a two-row
traversal with an FP32 result. A right sparse operand must support row iteration.
COO and 2:4 NM are left-only. Structured execution requires a matching NVIDIA
target and supported dimensions and types. The result is dense. `krn.structure`
reads storage metadata. `krn.la.explain_matmul` reports rules and exclusions.
`krn.trace` distinguishes the planned selection from attempts and replay.
The optional `krn.lang.nv.cusparselt` and `krn.lang.amd.hipsparselt` host
bindings expose library properties. Library-specific packing, execution, sparse
outputs, typed overloads for all supported pairs and right structured kernels
remain open. Preserve named refusals for unsupported combinations.

### Benchmarks
The variant axis of #bench-variants gets a `layout` family (GEMM `nn`, `nt`, `tn`, `tt`; contiguous against strided slices; NHWC against NCHW for pooling and convolution) and mixed-sparsity folders (`S3_matmul_2_4` 2:4 by dense, `S4_spmm` compressed by dense, planned, `S1_spmv_csr`, `S2_spmm_block_sparse`); cells that are refused by design read `refused: mixed precision` in the capability matrix, counted as a correct outcome for krn and listed beside the competitors' silent promotions.

### nvmath-python as a competitor
nvmath-python (cuBLASLt, cuFFT, cuDSS through Python) is registered as the library language `nvmath` for the NVIDIA cards, kept beside torch: GEMM (`nvmath.linalg.advanced.matmul` with an explicit compute type, the fp32 path without TF32, and its fused epilogues such as bias and GELU, which krn's fused kernels are compared with), then FFT and sparse direct solves where a problem exists. It is a reference for speed and capability, never part of the kernel-length ranking.

### Storage in kernel signatures

`Tensor[E, R]` is dense. `Tensor[E, R, Rows[E]]` accepts a row implementation.
The row SpMV and SpMM kernels share this contract. They bind the concrete
representation at capture. `Tensor[T.f16, L[2], NM[T.f16, N2M4]]` binds the
pattern too. A different representation, element, rank or pattern fails before
launch. Physical fields still lower through the struct ABI. Existing nominal
struct arguments remain valid.

A user can declare scalar logical axes and a `values` tensor with `@krn.storage`
above `@krn.struct`. `items(a)` walks logical coordinates. Use
`a.representation.row(i)` for stored entries. The logical declaration does
not supply arbitrary indexing, automatic packing or a product for a new class.
Next, make storage constraints survive nested helper signatures and build
portable rules for mixed pairs. Test each against explicit refusal and replay.

- **Layout stays out of the Python type.** A layout is a permutation of strides, contiguity, alignment and divisibility; Python typing cannot express a permutation without a combinatorial family (`RowMajor`, `ColMajor`, `Strided[...]` per rank), every view would need its result type computed, and the shape packs already stress the type checkers (ty#4984). It is also not what the compiler needs. The compiler needs a small **layout class** per operand at capture time, read from the `ViewDescriptor` that already holds shape and byte strides: the dimension order of the strides (which axis is fastest), whether that axis is unit-stride, whether the base address and the other strides are 16-byte aligned, whether the extents are divisible by 16, and which strides are zero (broadcast). That is the specialization Triton and JAX use, it is cheap, and it is what unlocks vector loads and stores (`ld.global.v4`, 16-byte `cp.async`), TMA eligibility and the right MMA operand order. It goes into the launcher's existing specialization key (`Launcher._key`, the per-argument `_signature`), so a new stride pattern recompiles only when the class changes, never for new extents or offsets.
