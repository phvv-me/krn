## [~] Schedule contracts {#tuning-contracts}
Gate: Define semantics before searching; generating legal variants does not require a learned model or a full tuning campaign.

### [x] Schedule vocabulary {#tune-space}
Depends: #arch-contract #backend-admission
Refs: 420, 421, 422

Represent tile sizes, vector widths, loop orders, launch geometry, unrolling and pipeline depth as typed conditional schedule choices with target constraints, leaving user program logic and ordinary runtime arguments outside the search space.

### [x] Invariant semantics {#tune-semantics}
Depends: #num-dispatch #reduce-repeatable #tune-space
Refs: 422, 420

Reject schedules that change dtype, accumulator, rounding, contraction, exceptions, alias behavior or requested reproducibility, and freeze the selected reduction tree and artifact identity for repeatable execution until explicit retuning.

### [~] Backend choices {#tune-backend-space}
Depends: #backend-route-identity #tune-space
Refs: 421, 423, 424, 425

Translate common schedule intent into each adapter’s admitted choices without pretending that CUDA warps, Intel subgroups and Metal threadgroups have identical limits, and allow upstream tuners to propose candidates through one shared budget controller.

### [!] Replay effects {#tune-replay-contract}
Depends: #backend-buffer-bridge #tune-space
Refs: 422, 421, 419

Classify tunable kernels by replayable reads and writes, requiring isolated snapshots that preserve alias relationships, explicit producer dependencies and private random state while refusing automatic replay of external effects or unsupported communication.
