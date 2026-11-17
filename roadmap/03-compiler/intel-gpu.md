## [-] Intel GPU backend {#intel-gpu}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Gate: the Intel UHD 770 on silo runs krn kernels beside silo's CPU and RTX 5080, through one more `Backend` on the patos `Registry`, with no C or C++ written or emitted (route.md).
Files: src/krn/backends/ (one more registered backend), src/krn/facts/targets.py
Depends: #backend-abc #cuda-python-backend #device-cache
Refs: 105, 106, 107, 55

Feature summary: When this feature is done, krn's checked IR is printed as LLVM IR for the SPIR-V target, llvmlite's LLVM writes the SPIR-V module, Level Zero loads and launches it through ctypes or dpctl, and pyzes answers the device facts. The 2026-11-05 route (OpenCL C text built by the driver) and everything it built (the Level Zero bindings, `runtime/intel/`, the `OpenCLRenderer`, the `xe_lp` cells) were deleted with the C route on 2026-11-06; git history before that day keeps the measurements: the driver accepts a module, `inputSize` counts the terminating NUL, and the UHD 770 has no FP64 and no matrix unit.

Nothing here is queued until the CUDA backend passes its gate. Its tasks are written then, in the shape of #cuda-python-trial and #nvvm-printer: a manager trial that proves llvmlite's SPIR-V on the UHD 770 adds two vectors, a printer for the SPIR-V target, and the backend.

Decision, 2026-11-13 (owner: follow the recommendations; releases and commits are out of scope): stays deferred until the ownership of silo's UHD 770 is settled.

Retired, 2026-11-13: Intel is out of scope (owner, 2026-11-13).

### [-] Intel backend {#hw-intel}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #intel-gpu #device-live-facts
Refs: 105, 254

**Do.** Run `saxpy` through the whole path on silo's UHD 770 (`krn.device(2)`, after the RTX 5080 in discovery order), and record the operations the backend refuses apart from the Sysman telemetry of the same run.
**Check.** On silo: `saxpy` over `x = arange(1000, dtype=float32)`, `y = ones(1000, dtype=float32)`, `a = 2` writes `2*x + y` exactly, read back with `to_host()`, and every refused operation names `xe_lp`, why the hardware or backend lacks it, and what to do instead.

Retired, 2026-11-13: Intel is out of scope (owner, 2026-11-13).
