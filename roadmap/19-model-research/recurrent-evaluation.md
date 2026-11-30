## [ ] Architecture experiments {#recurrent-evaluation}
Gate: Private research is a source of hypotheses; publish generic fixtures and scoped measurements, not unverified scale claims.

### [ ] Causality {#recurrent-causality .research}
Depends: #execution-model #recurrent-reference

### [ ] Fusion {#recurrent-fusion .research}
Depends: #bench-qualified-envelope #recurrent-scan #recurrent-causality

### [ ] Memory {#recurrent-memory .research}
Depends: #recurrent-backward

### [ ] Stability {#recurrent-stability .research}
Depends: #research-admission #recurrent-sphere #recurrent-backward

### [ ] Precision {#recurrent-precision .research}
Depends: #fp4-training-baseline #recurrent-backward #recurrent-stability

### [ ] Training {#recurrent-training .research}
Depends: #research-admission #optim-sgd #recurrent-memory #recurrent-stability
