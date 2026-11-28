## [~] Hardware admission {#hardware-revalidation}
Gate: Inventory and allocation capabilities precede performance measurements; unavailable targets never become simulated passes.

### [x] Available targets {#hw-access-ledger}
Depends: #device-aliases
Refs: 63, 468, 103

### [x] Probe provenance {#hw-probe-provenance}
Depends: #device-static-facts #device-live-facts
Refs: 63, 468, 103, 469

### [x] Memory capabilities {#hw-memory-contracts}
Depends: #hw-probe-provenance
Refs: 63, 468, 103, 469

### [~] Memory probes {#hw-memory-probes}
Depends: #runner-probe #hw-memory-contracts
Refs: 63, 468, 103, 469
