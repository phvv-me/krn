## [ ] Learned scheduling {#learned-tuning}
Gate: Optional research follows reliable measured search; predictions propose work and never certify correctness.

### [ ] Learned ranking {#tune-learned-ranking .research}
Depends: #tune-history #tune-evaluation

### [ ] Compile cost awareness {#tune-cost-aware .research}
Depends: #tune-objective #tune-learned-ranking

### [ ] Schedule trace model {#tune-trace-model .research}
Depends: #tune-deduplicate #tune-learned-ranking

### [ ] Hardware transfer {#tune-hardware-transfer .research}
Depends: #tune-transfer #tune-learned-ranking

### [ ] Model suggestions {#tune-llm-seeds .research}
Depends: #tune-learned-ranking #tune-cost-aware

### [ ] Holdout validation {#tune-model-validation .verify}
Depends: #tune-cost-aware #tune-hardware-transfer

### [ ] Callable reuse {#tune-composition .research}
Depends: #tune-transfer #tune-trace-model

### [ ] Compiler portfolio {#tune-portfolio .research}
Depends: #tune-backend-space #bench-backend-decision #tune-cost-aware
