# [ ] Superchips in krn: one memory for CPU and GPU, cooperation, and problems larger than the GPU's memory {#superchip}

**Owner, 2026-12-02.** "We also need to list all possible features the GH superchip has that should be made available
to krn so we can start also working on cpu-gpu cooperation examples and think of problems 'larger than vram' where this
could make sense like embedding offloading or such."

Two of the machines krn reaches are superchips: Miyabi-G's GH200 (a Grace CPU and a Hopper GPU, `sm_90a`) and gold's
GB10 (a Grace CPU and a Blackwell GPU, `sm_121a`). In both, the CPU and the GPU share one coherent memory over
NVLink-C2C, and krn already lists both halves as devices: on a GH200 node `krn.devices()` gives `neon` (the Grace CPU)
and `sm_90a`. What follows is every feature of these chips a krn program could use, what krn has of it today, and the
work and examples that would make it available. The Hopper GPU's own instructions (warpgroup products, tensor copies,
clusters) are [hopper.md](../15-backends-bindings/hopper.md).

## The hardware, by the vendor's figures {#superchip-hardware}

- **NVLink-C2C**: 900 GB/s in both directions together (450 GB/s each way), coherent at 64-byte lines, with system-wide
  atomics; 7 times a PCIe 5 x16 link. Measured on CSCS Alps, a Hopper kernel reads CPU memory at 419.5 GB/s, 93% of
  the 450 GB/s bound, and writes at 84%; Grace reading HBM reaches only 53% (Fusco et al., arXiv:2408.11556).
- **Memory tiers of a GH200**: HBM3 96 GB at up to 4 TB/s (HBM3e 144 GB at 4.9 TB/s in the later part) and LPDDR5X up to
  480 GB at up to 500 GB/s (NVIDIA's Grace tuning guide; the installed amount varies by system). Each tier is a NUMA
  node of the operating system.
- **Address Translation Services (ATS)** lets Hopper use CPU page tables to access system allocations on supported
  configurations. Allocation type, first touch, NUMA policy and CUDA advice affect residency. Check ordinary NumPy
  allocations and managed allocations separately. Measure remote reads, migration and explicit prefetch on the assigned node.
- **Grace**: 72 Neoverse V2 cores with SVE2 at 128 bits on GH200; 10 Cortex-X925 and 10 Cortex-A725 cores on GB10.
- **GB10**: 128 GB of LPDDR5X shared by the CPU and the Blackwell GPU, so there is no separate GPU memory at all.
- **Miyabi-G specifics**: a previous compute allocation ran a 64 KiB base-page kernel (`5.14.0-687.26.1.el9_8.aarch64+64k`).
  Measure migration granularity separately. The open 13.5 `nvdisasm` crash is tracked as upstream N4;
  GPUDirect Storage is provisioned (nvidia-fs 2.28.2, GDS 1.17); a quarter GPU is offered as a MIG slice (`debug-mig`).

## Features and what krn has of each {#superchip-features}

| Feature | krn today | Work |
|---|---|---|
| A host array read and written by a GPU kernel in place (ATS) | `krn.hw` reads `coherence_facts` and `system_access`; a launch still stages host arrays | On a coherent device a NumPy array passed to a GPU kernel runs in place, no copy, and `explain()` says so; elsewhere the staging stays |
| Placement of a tensor in HBM or LPDDR5X | `krn.tensor(..., device=)` only | A placement argument (the tier, or the NUMA node), with prefetch and the preferred-location hint |
| Hot pages migrating by access counters | nothing | A measured study first: first touch, counters and explicit prefetch, on an embedding table |
| System-scope atomics and fences between CPU and GPU | `MemoryScope.SYSTEM` behind `Feature.SYSTEM_ATOMICS` | Producer and consumer across devices: a GPU kernel and a CPU kernel on one queue in shared memory |
| CPU and GPU kernels at once on one problem | both devices are listed; launches run on one device each | Co-execution: a split of one problem between `neon` and `sm_90a`, each launch asynchronous, joined by events |
| Copies of pageable memory at C2C speed | staging through the runtime | Use the copy engines directly for host-to-device copies on coherent systems, measured against the staged copy |
| SVE2 on Grace | the CPU target is `neon` | A Neoverse V2 target with SVE2 at 128 bits, so CPU kernels use its vectors |
| GPUDirect Storage | nothing | Reading a dataset from storage into GPU memory in chunks, for streams larger than both memories |
| MIG slices | krn reports the visible slice's CUDA capacity and identity. mb requests the slice through `debug-mig`. | Check enumeration with several visible slices and attribute telemetry to the measured instance. |

## Runtime capability checks and example acceptance

The Miyabi driver identified a GH200 MIG 2g.24gb instance with 24,696,061,952 GPU bytes. PBS granted 25 GiB of host memory.
The corrected benchmark used exactly those respective budgets. The GPU reported pageable system-memory access, use of host
page tables, direct managed access from the CPU, concurrent managed access and native host atomics. Use feature queries
and an allocation receipt to select the tests below. [Measured GPU and CPU budgets](../../evidence/bench/placement-1202/mig-final/capacity.txt)

| What the program can use | Evidence or next check |
|---|---|
| CPU page tables and direct host access to managed memory | `device.adapter.access.host_page_tables` and `direct_managed_access_from_host` expose the two CUDA properties independently. Query alongside `managed`, `system`, `concurrent` and `host_atomics`. An unavailable property stays unknown. Test a synchronized producer write and consumer read for each allocation type. |
| System allocator, mapped files, coherent cache-line access and NUMA placement | Compare CPU-first and GPU-first touch, ordinary pages, managed allocations, explicitly staged copies and NUMA-local placement. Record current memory policy, page size, migration events and actual transfer volume. Provide an explicit borrowed tensor with producer lifetime, layout, permissions and completion covered by tests. |
| Overlap and ordering | Measure concurrent CPU work, GPU work and copies separately. Add a stream/event join first, then a system-scope release/acquire handshake with a bounded queue and a termination condition. |
| Hopper-local instructions | Link tensor-core precision and sparse modes, warpgroup matrix multiply, TMA including cluster multicast, distributed shared memory, transaction barriers, asynchronous pipelines and DPX to feature probes and runnable examples in the [Hopper milestone](../15-backends-bindings/hopper.md). Query limits for each allocation and architecture-specific instruction. |
| Multiple superchips and I/O | Discover peer-access directions, peer atomics, NUMA distance and interconnect topology on multi-GH systems. Exercise peer copies and collectives only on an allocation exposing multiple GPUs. Check NIC or storage DMA on the mounted filesystem with counters. A loaded cuFile library establishes library availability only. |
| Profiling and limits | Save device UUID or MIG identity, driver/toolkit, HBM and host free bytes, cgroup memory limit, topology, and clocks. Use bandwidth measured on that allocation for its comparisons. The 2026-12-02 MIG job reported a physical device named NVIDIA GH200 120GB and a `2g.24gb` slice. |

Hardware and programming references are [NVIDIA's GH200 specifications](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/), the [CUDA Unified Memory guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html), the [Grace performance guide](https://docs.nvidia.com/grace-perf-tuning-guide/index.html) and the [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html).

## Problems larger than the GPU's memory {#superchip-larger}

Each problem below is a leaderboard folder to write, measured on the GH200 and on gold, against torch with managed
memory, CuPy with managed memory and NumPy on Grace, and each one an example first.

1. **Embedding lookup with the table in CPU memory.** Example 725 stages the distinct rows of each batch and checks the restored order against NumPy. On Miyabi, `--larger-than-hbm` initialized a 25,232,932,992-byte host table against 24,696,061,952 bytes of visible Hopper HBM. Process RSS grew from 653,393,920 to 25,882,198,016 bytes within the 25 GiB host allocation. Grace and Hopper each verified 4,097 lookups with 393,344 bytes of embedding rows staged and at most 59,392 bytes of input and output tensors per batch. Next compare staging, direct coherent reads and a bounded hot-row cache with uniform and power-law requests. Record repeated latency and HBM allocator measurements. [Example 725](../../examples/working/725_workloads_gather_offloaded_embeddings.py) · [Allocation and measured run](../../evidence/bench/embedding-1202/miyabi/run.log)
2. **Attention decode with the KV cache offloaded.** Pages of keys and values in LPDDR5X, read by the decode kernel in
   place, the latest pages in HBM.
3. **A streaming reduction over an array larger than HBM.** The simplest case and the one to measure first: the rate
   of a sum read from LPDDR5X against the 419.5 GB/s measured on Alps.
4. **Hash join and group-by with the table in CPU memory.** It reuses `krn.hashlib` and `krn.collections`: build on the
   CPU or the GPU, probe from the GPU with fine-grained loads.
5. **Graph traversal over a CSR larger than HBM.** BFS or PageRank, where fine-grained access over C2C beats page
   migration.
6. **Out-of-core matrix product.** Tiles of a product too large for HBM streamed over C2C, overlapped with compute.
7. **A CPU and GPU pipeline.** The CPU decodes or tokenizes (`krn.data.strings`, cutok) into shared memory while the
   GPU consumes the previous batch, synchronized by system-scope flags.

## Order {#superchip-order}

1. Measure the tiers with krn itself: read and write rates of a krn kernel on HBM, on LPDDR5X through ATS and through
   managed memory, on the GH200 and on gold, kept as evidence.
2. Run a host array in place on a coherent device (the first row of the table), with the streaming reduction as its
   example.
3. Placement and prefetch, with the embedding lookup as its example and its leaderboard folder.
4. Co-execution of a CPU and a GPU kernel on one problem, then the producer and consumer queue.
5. The other problems above, one folder each.
