## [~] Hardware admission {#hardware-revalidation}
Gate: Inventory and allocation capabilities precede performance measurements; unavailable targets never become simulated passes.

### [x] Available targets {#hw-access-ledger}
Depends: #device-aliases

### [x] Probe provenance {#hw-probe-provenance}
Depends: #device-static-facts #device-live-facts

### [x] Memory capabilities {#hw-memory-contracts}
Depends: #hw-probe-provenance

### [~] Memory probes {#hw-memory-probes}
Depends: #runner-probe #hw-memory-contracts
