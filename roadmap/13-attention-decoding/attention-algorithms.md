## [ ] Attention algorithms {#attention-algorithms}
Gate: Planned krn attention implementations; exact algebra does not promise bitwise equality across schedules or hardware.

### [ ] FlashAttention {#attention-dense-family}

Implement shared mathematical contracts with target-specific schedules rather than exposing algorithm version names as separate semantics.

#### [ ] Online softmax {#attention-fa12}
Depends: #attention-state-contract #perf-attention
Refs: 320, 241, 343, 344

#### [ ] Hopper pipeline {#attention-hopper}
Depends: #group-progress #pipeline-matrix-completion #pipeline-error-drain #pipeline-overlap-evidence #attention-fa12
Refs: 321, 323, 360, 361, 362

#### [ ] Blackwell pipeline {#attention-blackwell}
Depends: #group-progress #pipeline-matrix-completion #pipeline-error-drain #pipeline-overlap-evidence #attention-fa12
Refs: 322, 323, 324, 360, 361, 364
