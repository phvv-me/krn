## [ ] Device async model {#async-language-model}
Gate: Host coroutines schedule tasks; device waits establish typed dependencies and resource lifetimes, with no GPU asyncio event loop.

### [x] Async direction {#async-direction-decision .decision}

### [ ] Execution model {#async-programming-model .research}

### [ ] Language domains {#async-language-domains .contract}
Depends: #pipeline-token-types #async-programming-model

### [ ] Issue contract {#async-issue-contract .research}
Depends: #pipeline-await-semantics #async-language-domains

### [ ] Scope publication {#async-scope-publication .contract}
Depends: #memory-stage #pipeline-copy-groups

### [ ] Structured stages {#async-structured-stages .research}
Depends: #pipeline-stage-lease #pipeline-cleanup #async-scope-publication

### [ ] Split barrier {#async-split-barrier .contract}
Depends: #group-uniform #group-progress #pipeline-await-semantics

### [ ] Two stage reference {#async-two-stage-reference .contract}
Depends: #pipeline-copy-groups #async-structured-stages

### [ ] Matrix stage {#async-matrix-stage .contract}
Depends: #pipeline-matrix-completion #async-two-stage-reference

### [ ] Failure protocol {#async-failure-protocol .contract}
Depends: #async-drain-ownership #pipeline-error-drain #async-observer-isolation #async-structured-stages

### [ ] Target admission {#async-target-admission .contract}
Depends: #pipeline-targets #async-scope-publication

### [ ] Overlap fixture {#async-overlap-fixture .contract}
Depends: #bench-qualified-envelope #async-matrix-stage #async-target-admission

### [ ] Syntax comparison {#async-syntax-comparison .research}
Depends: #async-structured-stages #async-two-stage-reference
