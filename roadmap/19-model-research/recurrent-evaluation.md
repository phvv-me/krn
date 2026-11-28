## [ ] Architecture experiments {#recurrent-evaluation}
Gate: Private research is a source of hypotheses; publish generic fixtures and scoped measurements, not unverified scale claims.

### [ ] Causality {#recurrent-causality .research}
Depends: #execution-model #recurrent-reference
Refs: 511, 435, 512

### [ ] Fusion {#recurrent-fusion .research}
Depends: #bench-qualified-envelope #recurrent-scan #recurrent-causality
Refs: 512, 511

### [ ] Memory {#recurrent-memory .research}
Depends: #recurrent-backward
Refs: 511, 514

### [ ] Stability {#recurrent-stability .research}
Depends: #research-admission #recurrent-sphere #recurrent-backward
Refs: 513, 511

### [ ] Precision {#recurrent-precision .research}
Depends: #fp4-training-baseline #recurrent-backward #recurrent-stability
Refs: 512, 513

### [ ] Training {#recurrent-training .research}
Depends: #research-admission #optim-sgd #recurrent-memory #recurrent-stability
Refs: 511, 514, 512
