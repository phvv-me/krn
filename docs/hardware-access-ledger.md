# Hardware access ledger

Milestone 2, task `#hw-access-ledger` (roadmap/02-runtime/hardware-revalidation.md). Fresh access and admission are recorded as separate facts from historical ownership (roadmap/02-runtime/initial-runners.md, #runner-owned). Access is not admission: a target is admitted only when it passes its probe (#runner-probe, one typed kernel per device, and #runner-mac for Metal). No row is admitted yet. This ledger holds no performance receipt.

Probed 2026-11-05 UTC by `mb proc timeout 240 mb host list <hosts> --facts` and `--gpus` (read only), plus one read-only `ssh` per host for pedro-cvlab and silo's PCI list. No job was submitted and no host was set up or changed. miyabi-g was not contacted: its ssh needs the owner's one-time code, which the 72-hour rule keeps for the owner. Receipts: `evidence/krn/hw-access-ledger/` at the workspace root, kept with `mb data lake ingest`.

| Target | Role (roadmap) | Historical ownership | Fresh access, 2026-11-05 UTC | Admission | Receipts |
|---|---|---|---|---|---|
| macmini (this Mac, `local`) | CPU and Metal, daily correctness | Owned candidate through M4 | Yes. Apple M4 Pro, 12 cores, 25.8 GB, macOS 27.0.1 arm64. Metal GPU free, 0% use. | pending (#runner-mac, #runner-probe) | host-facts.txt, local-gpus.txt |
| silo | Intel CPU, RTX 5080 (sm_120), UHD 770 | Owned candidate: CPU/iGPU and RTX 5080 | Yes. i9-14900, Fedora 44, CUDA 13.4 driver. RTX 5080 reported busy (`free False`, 0% use) because the desktop compositor holds 1.0 GB. UHD 770 present at PCI 00:02.0 with render nodes, but `mb` facts do not report it. | RTX 5080 pending; UHD 770 unverified | host-facts.txt, silo-gpus.txt, silo-ssh.txt |
| crimson | RTX 3090 (sm_86), GPU 1 only | Owned candidate: RTX 3090 GPU 1 | Yes. Ubuntu 24.04, CUDA 13.4. Facts list two RTX 3090; `--gpus` lists card 0 only, free, 0% use. GPU 1 is not in the `--gpus` listing. | pending; GPU 1 unverified | host-facts.txt, crimson-gpus.txt |
| pedro-cvlab | RTX 4090 (sm_89) | Owned candidate: RTX 4090 | Reachable by ssh: RTX 4090 idle (0%, 220 MiB). `mb` has no workspace environment there (`mb host setup pedro-cvlab` is needed before any dispatch), so `mb host list` fails for it. Not set up in this session. | pending; not dispatchable until set up | pedro-cvlab-ssh.txt (RTX 4090 probe), pedro-cvlab-facts.txt (the `mb` error) |
| gold | GB10 (sm_121, aarch64), unified 128 GB | CUDA architecture matrix; always-on | Yes. Ubuntu 24.04 aarch64, CUDA 13.4. 70.4 GB of the GB10 is held by root-owned vLLM services running 32 h, so the card is not free. | pending; busy, not usable for timing | gold-facts.txt, gold-gpus.txt |
| purple | RTX A5000 (sm_86), shared | Shared: check the card is idle | Yes. Ubuntu 22.04, three A5000 in facts. Card 0 at 94% use, held by another user's job. Disk 8 GB free, below the 20 GB target. | pending; not eligible while busy | purple-facts.txt, purple-gpus.txt |
| miyabi-g | GH200 (sm_90a), PBS batch | Batch cluster, debug-g and short-g queues | Not probed. Owner's one-time ssh code gates it (72-hour rule). | not probed | none |
| Sirius | AMD MI300A (gfx942) | Historical AMD target | Not probed. On hold (#runner-probe). | unavailable (on hold) | none |
| Pegasus | Sapphire Rapids AMX hosts | Historical | Not probed. On hold (#runner-probe). | unavailable (on hold) | none |
| AMD GPU execution, any target | none accessible now | Sirius only, on hold | No accessible AMD GPU is in this ledger. | unverified | none |
| Intel GPU execution | UHD 770 on silo | iGPU, #intel-gpu | Present on silo; no probe has run. | unverified | silo-ssh.txt |
| Rented: vast, hpcai, runpod, lambda, modal | paid, per job | not owned | Not probed. Needs an owner-approved campaign with a cap. | not in ledger | none |

Notes.

- Access and admission are separate columns. Historical ownership never fills admission.
- A shared or busy card is not eligible for a timing run until its `--gpus` row shows it free.
- `macmini` as an alias has no probed home, so this machine is probed as `local`.
- `mb host list` with no names probes every declared host, including miyabi-g, so hosts are named here. A missing environment on one host (pedro-cvlab) aborted the combined call after three hosts, so the rest were probed in separate calls.
- Dependency #device-aliases has landed in the tree: `tests/devices/test_session.py` and `tests/hw/test_system.py` pass (20 tests, 2026-11-06). Its roadmap checkbox is still open, and only the manager ticks it. This ledger names no alias numbers and does not depend on that code.
