## [ ] Learned scheduling {#learned-tuning}
Gate: Optional research follows reliable measured search; predictions propose work and never certify correctness.

### [ ] Learned ranking {#tune-learned-ranking .research}
Depends: #tune-history #tune-evaluation
Refs: 431, 423, 420

### [ ] Compile cost awareness {#tune-cost-aware .research}
Depends: #tune-objective #tune-learned-ranking
Refs: 431, 432, 423

### [ ] Schedule trace model {#tune-trace-model .research}
Depends: #tune-deduplicate #tune-learned-ranking
Refs: 432, 420

### [ ] Hardware transfer {#tune-hardware-transfer .research}
Depends: #tune-transfer #tune-learned-ranking
Refs: 428, 426, 427, 424, 425

### [ ] Model suggestions {#tune-llm-seeds .research}
Depends: #tune-learned-ranking #tune-cost-aware
Refs: 423, 420

### [ ] Holdout validation {#tune-model-validation .verify}
Depends: #tune-cost-aware #tune-hardware-transfer
Refs: 428, 431, 432

### [ ] Callable reuse {#tune-composition .research}
Depends: #tune-transfer #tune-trace-model
Refs: 420, 428, 432

### [ ] Compiler portfolio {#tune-portfolio .research}
Depends: #tune-backend-space #bench-backend-decision #tune-cost-aware
Refs: 423, 421
