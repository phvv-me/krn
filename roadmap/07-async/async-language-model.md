## [ ] Device async model {#async-language-model}
Gate: Host coroutines schedule tasks; device waits establish typed dependencies and resource lifetimes, with no GPU asyncio event loop.

### [x] Async direction {#async-direction-decision .decision}
Refs: 529, 530, 520, 75, 525, 527

### [ ] Execution model {#async-programming-model .research}
Refs: 529, 530, 520, 531

### [ ] Language domains {#async-language-domains .contract}
Depends: #pipeline-token-types #async-programming-model
Refs: 520, 521, 522

### [ ] Issue contract {#async-issue-contract .research}
Depends: #pipeline-await-semantics #async-language-domains
Refs: 521, 523, 75

### [ ] Scope publication {#async-scope-publication .contract}
Depends: #memory-stage #pipeline-copy-groups
Refs: 522, 74, 29, 32

### [ ] Structured stages {#async-structured-stages .research}
Depends: #pipeline-stage-lease #pipeline-cleanup #async-scope-publication
Refs: 520, 524, 75

### [ ] Split barrier {#async-split-barrier .contract}
Depends: #group-uniform #group-progress #pipeline-await-semantics
Refs: 73, 29, 32

### [ ] Two stage reference {#async-two-stage-reference .contract}
Depends: #pipeline-copy-groups #async-structured-stages
Refs: 75, 74, 525

### [ ] Matrix stage {#async-matrix-stage .contract}
Depends: #pipeline-matrix-completion #async-two-stage-reference
Refs: 526, 75

### [ ] Failure protocol {#async-failure-protocol .contract}
Depends: #async-drain-ownership #pipeline-error-drain #async-observer-isolation #async-structured-stages
Refs: 521, 73, 524

### [ ] Target admission {#async-target-admission .contract}
Depends: #pipeline-targets #async-scope-publication
Refs: 525, 527, 366, 29, 528, 32

### [ ] Overlap fixture {#async-overlap-fixture .contract}
Depends: #bench-qualified-envelope #async-matrix-stage #async-target-admission
Refs: 75, 525, 527

### [ ] Syntax comparison {#async-syntax-comparison .research}
Depends: #async-structured-stages #async-two-stage-reference
Refs: 529, 530, 520, 75, 525, 527
