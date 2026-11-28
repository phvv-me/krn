## [~] Schedule contracts {#tuning-contracts}
Gate: Define semantics before searching; generating legal variants does not require a learned model or a full tuning campaign.

### [~] Backend choices {#tune-backend-space}
Depends: #backend-route-identity #tune-space
Refs: 421, 423, 424, 425

### [!] Replay effects {#tune-replay-contract}
Depends: #backend-buffer-bridge #tune-space
Refs: 422, 421, 419
