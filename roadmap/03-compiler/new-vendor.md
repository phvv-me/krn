## [ ] A new vendor or dialect: what it is made of and what to look for {#vendor-kit .contract}
Depends: #ir-levels #backend-contracts #vendor-modules
Refs: 551, 556, 557, route.md, ir-levels.md, vendor-modules.md, ../15-backends-bindings/hardware.md

### What a vendor is today {#vendor-kit-today}
The host CPU is the newest and the smallest: a `CPU` class of facts in `facts/targets.py`, the `HOST` dialect (178 lines of `_internals/nvvm/dialect.py`), `backends/_cpu.py` (325), `runtime/cpu_backend.py` (446) and `_internals/jit.py` (166), about 1,100 lines. NVIDIA is 149 lines of dialect, 791 of backend and 844 of runtime, with `_internals/cuda`; Apple is 287, 557 and 862, with `_internals/air`.
That is the part a vendor should cost. The rest is the problem: its pieces sit in nine places (`facts/targets.py`, `_internals/nvvm/dialect.py`, `backends/_<name>.py` and the `BUILTINS` tuple, `runtime/<name>_backend.py`, `_internals/<name>/`, `hw/`, `lib/lib_<name>.py`, the profile providers, the vendor lists of `runtime/settings.py`), 19 lines in 12 other files still branch on a vendor's identity (5 in `_internals/operation.py`), and the printer lowers and spells in one step, so a new dialect must be taught inside 11,432 lines.

### The kit: six parts, one folder {#vendor-kit-parts .contract}
A vendor is one folder (Proposed: `krn/_internals/vendors/<vendor>/`, with its public vendor-only names in `krn/lang/<vendor>`), and each file holds one class of one abstract base class. Adding a vendor edits nothing outside its folder but one registration line.

### The probe comes before the kit {#vendor-probe}
Trial B1 of 2026-11-06 (NVVM through cuda.core) is the model: one script, no krn code, a day at most, and its answers decide whether the vendor is built.
1. **Text in, program out.** A hand-written saxpy in the IR the vendor takes, compiled from Python with no C written.
2. **A launch.** The program run on a buffer, and the result exact against NumPy.
3. **Three times.** A cold compile, a one-constant edit, and a cached load.
4. **Semantic probes.** Whether a multiply and an add are fused, what happens to subnormals, integer widths and wrapping, a division by zero, `max` and `min` with a NaN, and float to integer conversion out of range.
5. **Cooperation.** A barrier, memory a block shares, one group collective and one atomic, each checked exactly.

### What to look for in a vendor's stack {#vendor-apis}
The first five are required. Each of the others opens a class of kernels, and its absence is a named refusal.

### Plan {#vendor-kit-plan}
#### [ ] V1. The host CPU in the kit's shape {#vendor-kit-cpu}
Depends: #ir-legalization
**Do.** Move the smallest vendor into one folder of six parts with the abstract base classes cut to what it uses. Behavior preserving. **Check.** The examples pass on `neon` unchanged, and `git grep` finds no `CPU` or `"host"` branch outside the folder and `facts`.

#### [ ] V2. Apple and NVIDIA follow {#vendor-kit-move}
Depends: #vendor-kit-cpu
**Do.** The same move, one vendor a round, the base classes growing only where a second vendor needs it. **Check.** The 19 identity branches are 0, and the examples pass on `apple_m4` and one card.

#### [ ] V3. The probe as a script {#vendor-kit-probe}
**Do.** The six steps of #vendor-probe as one script with a result table, run first against the three vendors we have. **Check.** It reproduces the trial B1 figures on a card and gives the Apple and CPU rows.

#### [ ] V4. A third GPU vendor {#vendor-kit-third}
This is step L6 of #ir-levels, when there is hardware to gate it on: a probe, then a folder, and no edit to capture or the planner.
