## [~] Framework memory {#framework-interop}

### [~] DLPack exchange {#framework-memory .contract}
Depends: #allocator-contract #layout-ir-abi #layout-cpu #layout-cuda #layout-metal
Refs: 40

Implement negotiated stream, device, copy and ownership semantics instead of treating an exported pointer as a complete interoperability contract. Record stream handoff, copy permission and ownership independently for each imported tensor before exposing mutating array methods.

State, 2026-11-13: built on the Mac as the interop registry (#array-protocol): negotiated device, copy and ownership through modern DLPack; examples 813, 823, 833 and 825. Open: streams on CUDA.

### [~] Pool coexistence {#allocator-coexistence .contract}
Depends: #framework-memory
Refs: 152, 153, 154

Allow explicit framework-owned outputs and report live, cached and reserved bytes without merging foreign pools or releasing in-flight buffers.

### [~] Immutable inputs {#allocator-jax .contract}
Depends: #framework-memory
Refs: 79, 103, 121

Treat JAX imports as read-only unless an explicit donation or mutation contract transfers ownership and test that krn cannot silently corrupt framework aliases.

### [!] Optional MAX integration {#mod-interop-trial .research}
Refs: 183, 184, 185

Evaluate one documented optional MAX or Mojo interoperation path for a concrete accepted workload without making it a required backend or silently changing numerical guarantees.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): deferred until AMD hardware or an accepted workload exists.

#### [ ] Adapter proposal {#mod-interop-boundary .research}
Depends: #mod-source-boundary
Refs: 183, 184, 185

Identify the public API, package version, component licenses, copy requirements and failure behavior before proposing an isolated optional adapter.

Triage, 2026-11-12: reopened, not built. No proposal document or adapter code in docs or src; references.md holds only links; the item is requirements only, so its [~] status overstates it.

#### [!] Tensor ownership {#mod-interop-lifetime .verify}
Depends: #framework-memory #mod-interop-boundary
Refs: 183, 184, 185

After the adapter proposal is accepted, verify one tensor exchange for lifetime, stream ordering, device identity and copies and reject unsupported numerical requirements.

### [~] One negotiated array protocol {#array-protocol .research}
Depends: #host-factories #framework-memory #allocator-contract
Refs: 7, 8

Owner idea, 2026-11-13: a general array-interface magic method that interoperates with CUDA and the other memory routes at once, instead of one protocol per route (`__array_interface__`, `__cuda_array_interface__`, `__dlpack__`, the buffer protocol). **Research:** does one negotiated export remove copies and refusals that the separate protocols cannot, and will any producer outside krn adopt it?

Proposal: `__krn_array__(request) -> Export`, with the consumer stating what it can take and the producer choosing the route.
- **Request:** the consumer's device or devices, the handle kinds it accepts (host pointer, CUDA device pointer, Metal buffer, IOSurface, DLPack capsule, buffer protocol), whether it needs a view or accepts a copy, whether it will write, and how it orders work (a stream, an event, a shared event, or none).
- **Export:** shape, strides, dtype, including krn element formats (packed sub-byte, block-scaled) that DLPack cannot name; one or more handles that are valid at the same time for the same memory, each tagged with its device and kind (the Apple CPU pointer, the Metal buffer over it and the IOSurface the NPU reads are one allocation with three handles, which none of the existing protocols can say); the ordering primitive to wait on before reading and to signal after writing; the owner that keeps the memory alive and its release; read-only or writable.
- **Negotiation instead of probing:** `krn.tensor(obj)` calls `__krn_array__` first, then falls back to `__dlpack__` (versioned: `max_version`, `dl_device`, `copy`), `__cuda_array_interface__`, `__array_interface__`, the buffer protocol and sequences; each fallback is an adapter in `krn/_devices`, so NumPy, torch and JAX need no change to interoperate.
- **Producer side:** krn's own `Tensor` implements `__krn_array__`, so another library or krn on another device can consume it with the same request; this is what makes `krn.split` and the GPU and NPU shared-buffer example (#apple-shared-alloc) one mechanism instead of an Apple special case.

**Do.** (1) Write the protocol as a typed description (a frozen value type for `Request` and `Export`, an abstract base for the producer) and the table of what each existing protocol cannot express, from measured cases: a strided Fortran view, a read-only buffer, a CUDA array on a stream, a unified-memory allocation seen by three devices, a packed f4 tensor. (2) Implement the consumer in `krn.tensor` and the producer on `Tensor`, with the existing protocols as adapters. (3) Measure copies avoided against the DLPack route on the Mac (CPU, GPU, NPU aliasing) and, in a card round, CUDA. **Check.** Two or more working examples pass a krn tensor between two devices through the protocol with zero copies where the hardware allows, and refuse by name where it does not; the same examples take a NumPy array, a torch tensor and a CUDA array through the fallbacks.

Study of modern DLPack, 2026-11-13 (owner: use modern DLPack for this and look for existing options; it replaces the new-protocol proposal above as the first step). Sources: the dmlc/dlpack releases page and the C API and Python specification pages (latest release v1.4, 2026-11-04), the Python array API standard 2025.12 `__dlpack__`, the Arrow C Device data interface, and cuda.core's `StridedMemoryView`.
- **What DLPack now covers.** v1.0 (2024-09): the versioned `DLManagedTensorVersioned` and flags (`READ_ONLY`, `IS_COPIED`, later `IS_SUBBYTE_TYPE_PADDED`). The Python protocol is `__dlpack__(*, stream, max_version, dl_device, copy)` plus `__dlpack_device__`: the consumer states the newest version it understands, the device it wants (a producer returns a view on that device or raises `BufferError`) and whether it wants a copy, which is most of the negotiation proposed above. v1.1 (2025-03): packed FP8, FP6 and FP4 types (little bit-endian, with the padded flag for the other layout). v1.2 (2025-10): strides never null, Trainium, and the C exchange API. v1.3 (2026-01): that API as a capsule `__dlpack_c_exchange_api__` on the type, a table with `managed_tensor_allocator` (the consumer asks the producer to allocate), no-sync from and to PyObject conversion, and `current_work_stream`. v1.4 (2026-11): `kDLBComplex`, TPU and Huawei Ascend NPU device types. Device types include `kDLMetal`, `kDLCUDAManaged` and `kDLExtDev`; there is no Apple NPU type.
- **What krn does today.** `krn/_devices/owner.py` reads `__dlpack_device__` and passes a stream; `runtime/factories.py` reads `__dlpack__` for a CPU or Metal tensor. A search of the factory, owner and backend modules finds none of `max_version`, `dl_device`, the `copy` argument, the flags or the C exchange API. Closing that gap comes first.
- **Where DLPack still falls short.** (a) Several devices on one allocation: a DLPack capsule has one device. Asking the same producer for `dl_device=cpu`, `metal` and the NPU's type gives views that alias when the producer can, but nothing says the capsules are one allocation. (b) Ordering: `stream` is defined for CUDA and ROCm, not as an event; Metal has no defined handshake. The Arrow C Device interface does carry a `sync_event` (`cudaEvent_t*`, `MTLEvent*`), and CUDA has the `__cuda_stream__` companion protocol. (c) Block-scaled formats (MXFP4, NVFP4) are two tensors, data and scales, with no dtype that ties them. (d) The NPU has no device type; DLPack accepts vendor device types in minor releases (v1.4 added Ascend and TPU).
- **Revised plan, in order.** (1) Implement modern DLPack fully in krn, consumer and producer: `max_version`, `dl_device`, `copy`, the flags, FP8, FP6 and FP4 types, `BufferError` for what cannot be described, and `__dlpack_c_exchange_api__` with the allocator and current-stream functions. (2) Add a krn alias token on our own `Tensor` (`Tensor.views(devices)`), built from repeated `dl_device` exports, for the CPU, GPU and NPU aliasing of #apple-shared-alloc. (3) Companions only where DLPack cannot say it: an event convention for Metal (following Arrow's `sync_event`) and a tied data and scales pair for block-scaled formats. (4) Propose an Apple NPU device type upstream to dmlc/dlpack, with the IOSurface semantics of `data`, after the Mac measurements; until then `kDLExtDev` marks it. A krn-only `__krn_array__` is built only if these four leave a measured copy or refusal that no combination removes.

Standards to implement behind one adapter registry, 2026-11-13 (owner: implement all the most useful standards). `ArrayExport` (shape, strides, dtype including krn formats, handles with device and kind, ordering, owner, read-only) is the internal value type; each standard is an adapter with `read(obj, request)` and `write(tensor, request)` in a patos-style registry, `krn.tensor` tries them in a fixed order, and a krn `Tensor` exposes each protocol from the same adapters, valid where its device allows. An unsupported pairing raises a refusal naming the protocol, device, reason and alternative.
- **Must:** DLPack v1.4 (versioned struct, `max_version`, `dl_device`, `copy`, the flags, FP8, FP6 and FP4, the C exchange API); the buffer protocol (PEP 3118, in and out, CPU and unified memory); `__array_interface__` and `__array__(dtype, copy)`; `__cuda_array_interface__` v3 with `__cuda_stream__` on NVIDIA (written now, measured when the cards are back).
- **Should:** the Arrow C Data and C Device interface with the PyCapsule methods (`__arrow_c_array__`, `__arrow_c_device_array__`), the one standard that already carries a `sync_event` for CUDA and Metal and columnar data with nulls and strings; Apple native handles (`MTLBuffer`, `IOSurface`, a CoreML `MLMultiArray`) for the GPU and NPU routes.
- **Later:** the Array API namespace (`__array_namespace__`, array-api-compat); `multiprocessing.shared_memory`, dma-buf and CUDA IPC across processes; zero-copy file loading (`.npy` mmap, safetensors).
**Check.** Two or more working examples per Must standard take an object in and give a tensor out on both Mac devices, comparing contents against NumPy, with the route logged.

Built, 2026-11-13 (interop lane; read-only consumers, Mac only; CUDA unverified): `src/krn/runtime/interop.py` holds `ArrayExport`, `Handle`, `Request`, `Memory` (a PEP 688 exporter), `host_array` and a patos `Standard` registry in the fixed order DLPack, the CUDA array interface (refused by name), `__array_interface__` and `__array__`, the buffer protocol, nested sequences. The DLPack consumer asks `max_version=(1, 4)`, `dl_device` and `copy`, falls back to the legacy call on `TypeError`, reads the read-only and is-copied flags, names `BufferError`, and maps FP8, FP6 and padded FP4 types; the ABI lives in `src/krn/_internals/dlpack_abi.py`. CPU and Apple tensors export through `HostMemory` (`__array__`, `__array_interface__`, `__buffer__`, `__dlpack__`, `__dlpack_device__`); CUDA tensors refuse `__array__`, `__buffer__` and `__array_interface__` by name, and its `__dlpack__` takes the full signature. `krn.tensor` copies by default and `krn.asarray` views where it can. Examples 813, 823, 833 and 825 exit 0 on `apple_m4` and `neon`; 109 integration files pass. Not built: write adapters (the producer side is `HostMemory` only), Arrow, `__cuda_array_interface__` on producers, ordering events, `__krn_array__`, and the Apple handle exports. Device DLPack exports are done twice (describe, then owner import), which a later pass should merge.

State, 2026-11-13: step 1 is built (the adapter registry and the modern DLPack consumer and producer, see the Built note above). Open, in order: write adapters and the alias token (`Tensor.views`), the Metal event convention, the tied data and scales pair, Arrow, CUDA on a card, the upstream NPU device type.
