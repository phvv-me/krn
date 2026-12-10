## [ ] krn.debug {#debugging}
Gate: on crimson GPU 1 (RTX 3090, sm_86), pedro-cvlab (RTX 4090, sm_89) and silo (sm_120a), a kernel on the cuda-python backend shows its Python lines in compute-sanitizer and cuda-gdb, prints from the device, delivers its failures with their source sites, and hands over its IR, NVVM, PTX, cubin and SASS (owner scope, 2026-11-06).

### [~] Source stepping on the device {#debug-source}
Depends: #debug-lineinfo #debug-artifacts

### [~] Device debugger on cuda-gdb {#debug-gdb}
Depends: #debug-source

On a whole GH200, CUDA-GDB resolved a pending breakpoint on line 33 of SAXPY after the
JIT loaded the kernel. It stopped at the Python assignment on lane 0 and identified the
active grid, block, and kernel frame. Example 905 independently traced nine PTX locations
and seven source-annotated SASS lines back to its Python file.
[Breakpoint transcript](../../evidence/bench/leaderboard/gh-debug/breakpoint.txt) ·
[Line tables and artifacts](../../evidence/bench/leaderboard/gh-debug/source-lines.txt)

#### CPU and accelerator targets in LLDB

Meta's AMD HIP demonstration keeps a host target and an accelerator target in one LLDB
session. Each target owns its modules, registers, threads and address space. A host runtime
breakpoint initializes the accelerator plug-in. Its remote endpoint lets LLDB resolve a pending
kernel breakpoint as device modules arrive. The upstream remote protocol negotiates
`accelerator-plugins+` and initializes a plug-in with `jAcceleratorPluginInitialize`.
Coherent CPU/GPU memory on GH200 still requires an execution target when inspecting an address.
[Meta's demonstration](https://engineering.fb.com/2026/11/09/developer-tools/extending-lldb-to-debug-applications-that-span-cpus-and-gpus/) ·
[LLDB accelerator packets](https://lldb.llvm.org/resources/lldbgdbremote.html#accelerator-packets) ·
[LLDB server plug-in interface](https://lldb.llvm.org/cpp_reference/classlldb__private_1_1lldb__server_1_1LLDBServerAcceleratorPlugin.html)

Reuse KRN's Python file and line locations, saved artifacts and source-path mapping. First verify a
CPU JIT symbol and Python line under LLDB. Then require an installed server to advertise and
initialize a device plug-in and resolve the same launch into its GPU module. Exercise switching
targets, reading a host frame and identifying a stopped GPU lane before exposing a joint session.
The GH200 job found CUDA-GDB on PATH. Apple LLDB identified the local arm64 Python executable, but
the local launch probe did not establish an accelerator connection. Both vendors still need a
hardware demonstration of the LLDB path. CUDA-GDB provides the verified Hopper breakpoint today.

### [ ] Replay {#debug-replay}

### [ ] Unsupported inspection {#debug-refusal}

### [ ] Diagnostic rules {#debug-rule-records}

### [~] NVVM line info {#debug-lineinfo}
Depends: #cuda-python-backend

### [~] Inspectable lowering {#debug-artifacts}
Depends: #cuda-python-backend

Offline `krn.debug.emit` and `krn.debug.inspect_kernel` accept the launch geometry. For a
two-block cluster, pass `launch=krn.Blocks(2, threads=128, cluster=(2, 1, 1))` to inspect the
distributed shared memory operations. Omitting the cluster shape raises the same diagnostic as a launch.

### [~] Device print {#debug-printf}
Depends: #cuda-python-backend

### [~] Error sites on the cards {#debug-error-sites .verify}
Depends: #cuda-python-backend #nvvm-errors #error-debug
