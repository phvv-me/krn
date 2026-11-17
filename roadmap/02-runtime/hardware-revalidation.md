## [~] Hardware admission {#hardware-revalidation}
Gate: Inventory and allocation capabilities precede performance measurements; unavailable targets never become simulated passes.

### [x] Available targets {#hw-access-ledger}
Depends: #device-aliases
Refs: 63, 468, 103

Record fresh access and admission separately from historical ownership, keeping Sirius and Pegasus unavailable and AMD or Intel GPU execution unverified until an accessible device passes its probe.

### [x] Probe provenance {#hw-probe-provenance}
Depends: #device-static-facts #device-live-facts
Refs: 63, 468, 103, 469

Separate published device specifications, driver-reported capabilities and executable probes, reporting unknown fields and probe errors without inventing zero or unsupported values.

### [x] Memory capabilities {#hw-memory-contracts}
Depends: #hw-probe-provenance
Refs: 63, 468, 103, 469

Represent shared addressability, page migration, coherence, concurrent access, atomics, oversubscription and peer access as separate device and allocation capabilities rather than one unified-memory boolean.

### [~] Memory probes {#hw-memory-probes}
Depends: #runner-probe #hw-memory-contracts
Refs: 63, 468, 103, 469

Probe a tiny host-write and device-read round trip with explicit synchronization for each admitted allocation class, retaining page-fault and unsupported cases without requiring unavailable vendors.

State, 2026-11-13: `tests/integration/test_memory_probes.py` passes on the Mac (host write, device read). Open: each allocation class on a card.
