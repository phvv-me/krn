# Translated kernel references

These examples show how useful upstream kernels should look in krn: one mathematical body, explicit numerical requirements and small hardware schedules. They are API design references, not working implementations or performance results.

Each page records its sources, desired code, expected output, boundary cases, specialization strategy and current implementation gaps. Code blocks are syntax-checked; mathematical fixtures are checked separately. Neither check establishes krn compilation or device execution.

Use [hardware specialization](https://krn.dev/language/specialization/) to keep schedule choices out of the algorithm. The roadmap owns acceptance; every new example found during implementation must be translated or explicitly deferred with a reason in its task context.

- [M1 Elementwise arrays](https://krn.dev/examples/elementwise/) — [local source](planned/contracts/arrays/elementwise.md).
- [M2 Row softmax](https://krn.dev/examples/softmax/) — [local source](planned/primitives/reductions/softmax.md).
- [M2 Layer normalization](https://krn.dev/examples/normalization/) — [local source](planned/primitives/reductions/normalization.md).
- [M2 Transpose and layout](https://krn.dev/examples/transpose/) — [local source](planned/primitives/layouts/transpose.md).
- [M4 Tiled matrix multiplication](https://krn.dev/examples/gemm/) — [local source](planned/dense/matmul/gemm.md).
- [M5 Asynchronous matrix multiplication](https://krn.dev/examples/pipeline-gemm/) — [local source](planned/async/pipelines/pipeline-gemm.md).
- [M8 Scaled low precision update](https://krn.dev/examples/scaled-update/) — [local source](planned/mixed/updates/scaled-update.md).
- [M8 Block scaled matrix multiplication](https://krn.dev/examples/nvfp4/) — [local source](planned/mixed/updates/nvfp4.md).
- [M11 Online attention](https://krn.dev/examples/online-attention/) — [local source](planned/attention/attention/online-attention.md).
- [M11 Split decoding states](https://krn.dev/examples/split-decode/) — [local source](planned/decoding/attention/split-decode.md).
- [M11 Jagged attention](https://krn.dev/examples/jagged-attention/) — [local source](planned/decoding/attention/jagged-attention.md).
- [M2 Named specialization](https://krn.dev/examples/named-specialization/) — [local source](planned/primitives/composition/named-specialization.md).
- [M1 Kernel methods](https://krn.dev/examples/bound-methods/) — [local source](planned/contracts/composition/bound-methods.md).
- [M11 Flexible attention](https://krn.dev/examples/flexible-attention/) — [local source](planned/attention/attention/flexible-attention.md).
- [M4 Callable quadrature](https://krn.dev/examples/callable-quadrature/) — [local source](planned/scientific/integration/callable-quadrature.md).

This first set covers the core tutorial patterns and TLX GEMM examples. It is not an exhaustive conversion of every linked repository. Remaining source variants are admitted through their feature tasks, with the same contract and evidence fields.
