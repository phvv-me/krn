## [ ] Device pipelines {#device-pipelines}
Gate: M2 effects and group contracts; public spelling remains a small API design task rather than a copy of TLX intrinsics.

### [ ] Copy completion {#pipeline-copy-groups}
Depends: #memory-stage
Refs: 360, 363, 75, 366

Lower typed copy tokens into target completion groups while preserving their exact ordering and visibility scope.

- Define whether each wait targets one token or all but the newest N committed groups; never interpret N as the number to finish.
- Model pointer-based copies, descriptor transfers and synchronous composed copies separately; async_load is not synonymous with TMA.
- Reject invalid alignment, barrier byte counts or participation instead of allowing a wait to hang.

### [ ] Matrix completion {#pipeline-matrix-completion}
Depends: #ir-async-effects #memory-stage
Refs: 361, 364, 73

Track asynchronous matrix operations independently of copy completion until operands may be reused and accumulator results may be read.

- A load wait does not release a shared operand still used by MMA; an accumulator cannot escape its completion boundary.
- Admit WGMMA, tensor-memory MMA or another backend operation only for the exact supported target, shape, layout and dtype.
- Retain native arithmetic defaults and explicit acc/dtype requests; scheduling must preserve the selected numerical contract.

### [ ] Producer roles {#pipeline-warp-roles}
Depends: #group-uniform #group-progress #pipeline-copy-groups
Refs: 362, 75, 73, 29

Assign producer and consumer groups with proven uniform participation and progress before enabling warp-specialized schedules.

- Derive barrier arrival counts and phase generations from participants; account for converged commits and divergent paths.
- Include register, shared-memory and occupancy budgets; a schedule with more producer warps can be slower.
- Require all active roles to reach legal completion points; never spin on a producer that cannot be scheduled.

### [ ] Failure drain {#pipeline-error-drain}
Depends: #error-barriers #error-group-progress #async-drain-ownership #pipeline-matrix-completion #pipeline-warp-roles
Refs: 352, 353, 73, 75, 360, 361

Preserve the accepted lane-local handlers and ExceptionGroup delivery while completing or safely abandoning outstanding device pipeline work.

- A caught error may resume its lane only when remaining collective obligations stay valid; reject handlers or finally paths that strand participants.
- An uncaught error preserves prior writes, invalidates new failed results and reaches host delivery after the required safe completion boundary.
- Host cancellation retains inputs and scratch until device completion; TaskGroup cancellation is not arbitrary device-lane preemption.
- If the backend cannot prove safe early stopping, finish the admitted work before reporting the group rather than releasing storage early.

### [ ] Target lowering {#pipeline-targets}
Depends: #pipeline-copy-groups #pipeline-matrix-completion
Refs: 359, 360, 364, 365, 366, 32

Qualify each pipeline primitive by instruction capability and actual lowering instead of inferring support from a vendor or generation name.

- NVIDIA: distinguish pointer copy, TMA, WGMMA and tensor-memory operations; an RTX 5080 cannot inherit SM100 support from its Blackwell name.
- AMD: inspect direct-to-LDS restrictions and register-load fallback separately from matrix scheduling; attach the actual architecture and instruction evidence.
- Intel and Apple: use their group/barrier and memory rules to establish a valid copy/compute path without promising the NVIDIA instruction set or physical overlap.
- Automatic lowering may use a slower equivalent schedule with its cost disclosed; an explicitly requested unavailable primitive or guarantee raises a source-mapped capability error.

### [ ] Schedule control {#pipeline-scheduling .research}
Depends: #num-config-snapshot #pipeline-warp-roles #pipeline-targets
Refs: 362, 355, 65, 382

Design a small schedule interface that keeps ordinary tile code automatic while allowing explicit stages and producer roles when supported.

- Freeze schedule choices per compilation and distinguish an optimization preference from an explicit hardware requirement.
- Bound the stage and role search by a declared budget and include compilation, registers, scratch and occupancy in selection.
- Require serialized and pipelined implementations to satisfy the same operation contract; stronger reproducibility can exclude otherwise valid native schedules.
- Review proposed krn syntax with a two-stage worked example before freezing it; no tlx imports belong in public krn examples.

- The translated GEMM starts from existing pipelined and Const records; decide producer/consumer units and exact capability predicates before freezing WarpSpecialized syntax.

### [ ] Overlap evidence {#pipeline-overlap-evidence .verify}
Depends: #bench-semantic-admission #bench-sync #memory-pipeline-cases #pipeline-scheduling
Refs: 355, 360, 361, 65

Compare serial, double-buffered and triple-buffered kernels using output checks, generated instructions and a timeline that can establish actual copy/compute overlap.

- Start with staged affine work and ragged GEMM, then use admitted schedules in FlashAttention; include short loops where setup dominates.
- Measure first compilation, warm latency, memory use and matched numerical settings; record a missing profiler capability as unverified overlap.
- Compare ordinary Triton with uTLX only on a compatible admitted runner and version pair; the blog’s H100/MI350 results are hypotheses to test, not krn performance evidence.
- Store raw traces in the lake and publish only reviewed aggregates and plots.

### [ ] Double buffering {#lesson-5-focused-2}
Depends: #memory-stage #pipeline-copy-groups #pipeline-scheduling
Refs: 75, 360

Publish the focused pipeline lesson with an explicit expected output and rejected unsafe schedule.

- Input: x=\[1,2,3,4,5], tile width 2, two reusable shared stages.
- Expected: For y=2\*x+1, output=\[3,5,7,9,11]; loading tile 1 may overlap computing tile 0, and stage 0 is reused for tile 2 only after its consumer completes.
- Failure: The last tile must not expose the old second element of stage 0; reading before a copy wait or reusing before a consumer wait is rejected.

### [ ] Matrix operand lifetime {#lesson-5-focused-3}
Depends: #memory-stage #pipeline-matrix-completion
Refs: 361, 364

Publish the focused pipeline lesson with an explicit expected output and rejected unsafe schedule.

- Input: A=\[\[1,2],\[3,4]], B=\[\[5,6],\[7,8]] and an asynchronous matrix-operation schedule on an admitted tile shape.
- Expected: The logical product is \[\[19,22],\[43,50]]; copy completion permits MMA submission, and MMA completion permits accumulator access and operand reuse.
- Failure: An attempted shared-buffer overwrite between matrix submission and completion fails validation; the 2x2 arithmetic fixture is padded or modeled rather than asserted to be a native MMA shape.

### [ ] Typed completions {#pipeline-token-types}
Depends: #memory-stage
Refs: 360, 390

Distinguish host launch awaitables from device copy, matrix and barrier-phase tokens, retaining issue, scope, visibility and final-consumer effects while evaluating compiler-lowered async syntax without a GPU asyncio event loop.

### [ ] Stage ownership {#pipeline-stage-lease}
Depends: #pipeline-token-types
Refs: 360

Give each staged tile a generation-tagged borrow whose storage cannot be overwritten until every synchronous and asynchronous consumer completes.

### [ ] Issue and wait {#pipeline-await-semantics}
Depends: #group-uniform #pipeline-token-types
Refs: 360, 351

Define regular copy/MMA intrinsics as eager issue with typed completion tokens, distinguish lazy async helper calls, and validate immediate waits and divergent collective paths without promising overlap from await syntax alone.

### [ ] Pipeline cleanup {#pipeline-cleanup}
Depends: #error-group-progress #pipeline-stage-lease
Refs: 360, 352

Drain issued copies and matrix consumers on handler exits before releasing borrowed stages, quarantining resources after device faults that make completion unprovable.

### [ ] Completion subscribers {#async-observer-isolation}
Depends: #async-api
Refs: 351

Ensure one failing completion subscriber cannot prevent other waiters from resolving and report its host error separately from the already-settled kernel result.

### [ ] Progressive overlap {#pipeline-progressive-cases}
Depends: #profile-events #pipeline-cleanup
Refs: 360, 385

Compare serial copy, immediate await, issue/wait, double buffering and role specialization on identical finite and ragged inputs, reporting end-to-end cost and profiler-observed overlap separately.
