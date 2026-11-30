## [~] Schedule contracts {#tuning-contracts}
Gate: Define semantics before searching; generating legal variants does not require a learned model or a full tuning campaign.

### [x] Schedule vocabulary {#tune-space}
Depends: #arch-contract #backend-admission

### [x] Invariant semantics {#tune-semantics}
Depends: #num-dispatch #reduce-repeatable #tune-space

### [~] Backend choices {#tune-backend-space}
Depends: #backend-route-identity #tune-space

### [!] Replay effects {#tune-replay-contract}
Depends: #backend-buffer-bridge #tune-space
