## [ ] Attention algorithms {#attention-algorithms}
Gate: Planned krn attention implementations; exact algebra does not promise bitwise equality across schedules or hardware.

### [ ] FlashAttention {#attention-dense-family}

Implement shared mathematical contracts with target-specific schedules rather than exposing algorithm version names as separate semantics.

#### [ ] Online softmax {#attention-fa12}
Depends: #attention-state-contract #perf-attention
Refs: 320, 241, 343, 344

Implement FA1/FA2-style tiled online softmax with running maxima, normalizers and output state, then compare work partitioning without allocating the full score matrix.

- Rectangular Q/K, ragged tile tails, scale zero and extreme finite scores match a higher-precision reference within the declared tolerance.
- Measure shared-memory traffic and occupancy before selecting tile or warp partitioning.

#### [ ] Hopper pipeline {#attention-hopper}
Depends: #group-progress #pipeline-matrix-completion #pipeline-error-drain #pipeline-overlap-evidence #attention-fa12
Refs: 321, 323, 360, 361, 362

Implement an admitted asynchronous attention schedule inspired by FA3 only after lowering and barrier proofs support its required instructions.

- Measure producer/consumer overlap, register pressure and native versus low-precision error separately.
- Keep unsupported asynchronous MMA or copy primitives as explicit capability failures.

This optional architecture qualification does not block portable dense-attention acceptance; missing hardware remains unverified.

#### [ ] Blackwell pipeline {#attention-blackwell}
Depends: #group-progress #pipeline-matrix-completion #pipeline-error-drain #pipeline-overlap-evidence #attention-fa12
Refs: 322, 323, 324, 360, 361, 364

Study FA4 pipeline and softmax bottlenecks and implement architecture-qualified schedules without generalizing SM100 tensor-memory assumptions to SM120.

- Validate RTX 5080 separately; current SM120 source uses an SM80-style MMA path rather than the B200 path.
- Include exponential approximation error, rescaling choices and compilation cost in each candidate receipt.

This optional architecture qualification does not block portable dense-attention acceptance; missing hardware remains unverified.
