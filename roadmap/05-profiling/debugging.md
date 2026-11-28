## [ ] krn.debug {#debugging}
Gate: on crimson GPU 1 (RTX 3090, sm_86), pedro-cvlab (RTX 4090, sm_89) and silo (sm_120a), a kernel on the cuda-python backend shows its Python lines in compute-sanitizer and cuda-gdb, prints from the device, delivers its failures with their source sites, and hands over its IR, NVVM, PTX, cubin and SASS (owner scope, 2026-11-06).

### [~] Source stepping on the device {#debug-source}
Depends: #debug-lineinfo #debug-artifacts
Refs: 35, 37, 38

### [ ] Device debugger on cuda-gdb {#debug-gdb}
Depends: #debug-source

### [ ] Replay {#debug-replay}
Refs: 120

### [ ] Unsupported inspection {#debug-refusal}
Refs: 35, 37, 38

### [ ] Diagnostic rules {#debug-rule-records}
Refs: 35, 37, 38

### [~] NVVM line info {#debug-lineinfo}
Depends: #cuda-python-backend

### [~] Inspectable lowering {#debug-artifacts}
Depends: #cuda-python-backend

### [~] Device print {#debug-printf}
Depends: #cuda-python-backend

### [~] Error sites on the cards {#debug-error-sites .verify}
Depends: #cuda-python-backend #nvvm-errors #error-debug
