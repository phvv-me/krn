## [~] Owned runners {#initial-runners}

### [x] Owned compute first {#decision-compute .decision}
Refs: 7, 8

Owner decision. No paid campaign or credit consumption until explicitly approved.

### [~] Qualify owned machines {#runner-owned}
Refs: 25, 33

Treat the Mac mini M4 Pro, silo Intel CPU/iGPU and RTX 5080, crimson RTX 3090 GPU 1, and pedro-cvlab RTX 4090 as historical owned candidates through M4, admitting only fresh access receipts and leaving Intel/AMD GPU execution pending while unavailable.

Triage, 2026-11-12: partly built. Missing: a fresh-access receipt per machine; a receipt for the 2026-11-12 Mac run.

#### [x] Mac mini baseline {#runner-mac}
Refs: 25, 33

Use an accessible bare-metal Mac for local Metal admission, recording actual GPU family, OS, compiler, runtime and counters rather than assuming historical device names remain available.

#### [~] Admission probe {#runner-probe}
Depends: #hw-access-ledger
Refs: 25, 33

Qualify each M1 device with one simple typed kernel before adding separate groups, atomics and numerical feature probes as those operations land. Check fresh access before dispatch: Sirius and Pegasus are on hold, and AMD or Intel GPU execution remains pending unless access is re-established; no paid or cluster fallback is automatic.

Triage, 2026-11-12: partly built. Missing: the fresh-access check before dispatch (no evidence).

#### [x] Resource ownership {#runner-locks}
Refs: 25, 33

Use per-device locks for correctness and whole-host exclusion where shared power, memory or PCIe affects performance. Recover from crashes and verify no orphan processes remain.

### [!] Isolate untrusted changes {#runner-isolation}
Refs: 18, 17

Through M4, execute only reviewed exact revisions in restricted owned-runner environments without publishing credentials; add hosted screening after M4 before admitting public pull-request jobs.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): the restricted-revision policy is the M2 control; host hardening comes before any rented or public runner.

#### [!] Clean job environment {#runner-clean}
Refs: 18, 17

Ephemeral runner registration alone does not clean the OS. Reset job state, minimize network access and separate artifact upload from release credentials.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): same as runner-isolation.

#### [x] Track total cost {#runner-cost}
Refs: 18, 17

Through M4, bound owned-runner duration and storage; record hosted and rental estimates only for later admission or approved campaigns.
