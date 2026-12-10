## [~] krn.memory factories {#allocation-contracts}

### [~] Allocation owner {#allocator-contract .contract}
Depends: #device-aliases #device-dedup #device-selection

### [x] Space names {#memory-space-names .contract}

### [~] Common factories {#memory-factory-contract .contract}

Use one factory vocabulary for empty, zeros, ones, full, eye and array while validating each device, space, shape and dtype combination.

#### [x] Uninitialized storage {#factory-empty .contract}
Depends: #allocator-contract #memory-space-names

#### [x] Initialized storage {#factory-fill .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [x] Identity storage {#factory-eye .contract}
Depends: #allocator-contract #memory-space-names #factory-fill

#### [~] Input storage {#factory-array .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [~] Torch-like host factories {#host-factories}
Depends: #factory-array #allocator-contract

#### [~] Storage lifetime {#factory-scope .contract}
Depends: #allocator-contract #memory-space-names #factory-empty

#### [~] Unsupported storage {#factory-capability .contract}
Depends: #allocator-contract #memory-space-names #factory-fill #factory-eye #factory-array #factory-scope

### [x] Global output capability {#factory-global-output .contract}
Depends: #allocator-contract #memory-space-names

### [x] Startup settings {#allocator-env .contract}

### [~] Upload lifetime {#upload-lifetime-audit .verify}
Depends: #async-callbacks #async-cancel #async-threads #device-cache

### [~] Unified addressability {#memory-unified}

The owner, 2026-12-09: "I think krn is not dealing well with unified mem systems like Thor and gold. Can you try to
set it up correctly?" Built and measured that day (`tests/hardware/unified/probe.py`):
- **One fact.** `Adapter.shares_host` in `krn.hw`, read as `Device.shares_host`: a unified target (Apple, the CPU), or
  an integrated GPU whose kernels read pageable host memory through the host's page tables (GB10, Thor). Those read
  host pages in place at about 125 GB/s against about 230 GB/s from their own memory on the Thor; the RTX 4090 reports
  pageable access too and reads it at 10 against 900 GB/s, so a discrete card never shares.
- **Arguments in place.** On a device that shares host memory a NumPy argument is a view of the caller's memory
  (`Uploads._copy_in` tries `CUDADevice._share_host` first; a misaligned, packed or unwritable array is copied), and
  `krn.tensor(x, copy=False)` imports a host array instead of refusing. Reading in place beats copying first at one to
  eight rereads on the GB10 and the Thor. `factories._unshared_reason` and `Memory.of` read the same fact.
- **The pool gives memory back.** cuda.core raises the default pool's release threshold to the maximum, so freed
  device memory, which is the host's RAM on these devices, never returned and starved the host. A device that shares
  host memory sets the threshold to 0 (`NativeDevice.return_freed`) at no measured cost; the Thor's L1_059 cell at a
  batch of 100, killed at 122 GB before, passes in four types (docs/leaderboard-bugs.md).
- Open: `frontend/pipeline.py`'s `Memory`, `Transfer` and `route` are never constructed; the integration tests of
  host memory pass on the five devices and the CPU, and a krn-built tensor on the RTX 4090 and 5080 costs about 30 ms
  more than a staged argument for the same array, unexplained.

#### [~] Probe capabilities {#memory-probe}

#### [-] Preserve ordering {#memory-order}

#### [-] Offer residency hints {#memory-residency}

#### [-] Make fallback explicit {#memory-fallback}

#### [-] Test access transitions {#memory-um-cases}
