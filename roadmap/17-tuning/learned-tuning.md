## [ ] Learned scheduling {#learned-tuning}
Gate: Optional research follows reliable measured search; predictions propose work and never certify correctness.

### [ ] Learned ranking {#tune-learned-ranking .research}
Depends: #tune-history #tune-evaluation
Refs: 431, 423, 420

Compare lightweight LFBO classification and ranking models against the deterministic baseline using only available trial history, diverse candidate batches and calibrated uncertainty, charging training and inference overhead to the search budget.

### [ ] Compile cost awareness {#tune-cost-aware .research}
Depends: #tune-objective #tune-learned-ranking
Refs: 431, 432, 423

Model compilation cost and failure probability alongside likely runtime improvement to prioritize expected gain per search second, retaining exploration so a slow-to-compile but valuable schedule is not excluded forever.

### [ ] Schedule trace model {#tune-trace-model .research}
Depends: #tune-deduplicate #tune-learned-ranking
Refs: 432, 420

Evaluate action-conditioned schedule representations against simpler feature models using the compiler-world-model preprint as a research lead, checking source availability, reproducibility and data separation before relying on reported gains.

### [ ] Hardware transfer {#tune-hardware-transfer .research}
Depends: #tune-transfer #tune-learned-ranking
Refs: 428, 426, 427, 424, 425

Evaluate reusable schedule families and hardware-conditioned priors on held-out devices and shape regimes, comparing zero-history and calibrated starts without equating NVIDIA, AMD, Intel and Apple instruction-level configurations.

### [ ] Model suggestions {#tune-llm-seeds .research}
Depends: #tune-learned-ranking #tune-cost-aware
Refs: 423, 420

Accept optional LLM or RL schedule proposals through the same typed space, compiler checks and bounded measurement pipeline, comparing them with existing Helion seeded search while requiring explicit consent before external source disclosure or paid inference.

### [ ] Holdout validation {#tune-model-validation .verify}
Depends: #tune-cost-aware #tune-hardware-transfer
Refs: 428, 431, 432

Hold out kernel families, shapes and hardware from training and retrieval, report data-collection cost and warm-start advantages separately, and run ablations for pruning, caching, transfer, ranking and compile-cost awareness before claiming innovation.

### [ ] Callable reuse {#tune-composition .research}
Depends: #tune-transfer #tune-trace-model
Refs: 420, 428, 432

Reuse schedule traces and retrieved priors for unchanged regions when a callback or epilogue changes, rechecking the complete fused kernel because altered register pressure, effects and memory traffic invalidate additive performance assumptions.

### [ ] Compiler portfolio {#tune-portfolio .research}
Depends: #tune-backend-space #bench-backend-decision #tune-cost-aware
Refs: 423, 421

Allocate one bounded search budget across explicitly admitted compiler and algorithm families using initial probes and expected benefit, keeping pinned paths fixed and charging installation, compilation and nested tuning costs instead of exhaustively multiplying every backend’s search space.
