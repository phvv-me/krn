## [ ] Inference operators {#serving-operators}
Gate: Independent bounded kernels can proceed in parallel after their own prerequisites.

### [ ] Normalization {#serve-normalization}
Depends: #math-surface #reduce-native #serve-version-seal
Refs: 286

Implement unfused RMSNorm and LayerNorm with explicit epsilon, variance convention and accumulator precision before adding residual or quantization fusion.

- Compare a high-precision oracle on constant rows, extreme magnitudes, ragged widths and admitted output aliases.

### [ ] Rotary embedding {#serve-rotary-embedding}
Depends: #math-surface #serve-version-seal
Refs: 287

Implement position-indexed rotary embedding with explicit rotation convention, rotary dimension and scale parameters.

- Offset positions, partial rotation, odd or invalid rotary dimensions and in-place aliasing follow the declared contract.

### [ ] Linear layers {#serve-linear-layers}
Depends: #la-basic-gemm #serve-version-seal
Refs: 288

Compose dense linear and gated activation reference paths from existing krn GEMM and math operators before specializing batch-one and batched execution.

- Weights with non-square dimensions, bias broadcasting and reuse yield the reference result without repacking on every call.

### [ ] Packed linear {#serve-packed-linear}
Depends: #num-config-snapshot #quant-integer-i8 #serve-linear-layers #nn-source-contract
Refs: 288

Implement reusable packed linear weights with a versioned packing descriptor and supported activation/product/accumulator combinations.

- Pack-once reuse matches the decoded reference within a declared error budget and rejects mismatched backend, shape or scale metadata.

The first portable fixture uses the admitted signed-integer codec with explicit scales; FP8 and block-scaled FP4 are separately qualified extensions, not prerequisites for this path.

### [ ] Compressed linear inference comparison {#serve-compressed-linear}
Depends: #serve-packed-linear #quant-w4-linear
Refs: 534, 535, 536, 537, 538

Replay one fixed projection, then a small end-to-end model on owned Apple and NV devices. Start with dense and scalar W4, add each calibrated, sparse or lattice route only when its codec and product receipts exist. Match input tokens, model revision, context, concurrency and accumulator policy. Record effective bytes/weight, resident and temporary bytes, first-token latency, steady decode tokens/s, and held-out perplexity or task accuracy. Report cold conversion separately from warm inference. Retain the reference route if compression saves storage but loses on the measured latency/quality budget. A single-node win needs a separate sharded run with communication bytes and time before it informs the C-Air engine.
