## [ ] Device async model {#async-language-model}
Gate: Host coroutines schedule tasks; device waits establish typed dependencies and resource lifetimes, with no GPU asyncio event loop.

### [x] Async direction {#async-direction-decision .decision}
Refs: 529, 530, 520, 75, 525, 527

Accepted: separate host coroutine scheduling from typed device completion, keep ordinary collective barriers simple, and evaluate automatic staging plus an explicit advanced API before fixing its spelling.

- Advanced waits must state completion, visibility, participants and storage-reuse obligations; await alone promises neither concurrency nor a GPU coroutine scheduler.
- The choice among async definitions, lexical stage borrows and explicit issue/release remains a prototype comparison.

### [ ] Execution model {#async-programming-model .research}
Refs: 529, 530, 520, 531

Compare task scheduling, suspension, completion and collective synchronization before selecting syntax, using Python coroutines, CSP rendezvous and cooperative-task literature as design references rather than assuming any one is a GPU scheduler.

### [ ] Language domains {#async-language-domains .contract}
Depends: #pipeline-token-types #async-programming-model
Refs: 520, 521, 522

Define separate host and device awaitable domains and reject accidental cross-domain awaits.

- Host Future inside device kernel rejected with source location.
- Device completion token passed to asyncio rejected.
- Decorated async kernel launches as kernel, not native host coroutine.

### [ ] Issue contract {#async-issue-contract .research}
Depends: #pipeline-await-semantics #async-language-domains
Refs: 521, 523, 75

Specify eager copy/MMA intrinsic issue and lazy ordinary async-helper invocation separately.

- pending=copy issues exactly once before await.
- await same already-complete token is defined or rejected according to token lifetime without reissuing.
- Unawaited device async helper cannot be assumed running.

### [ ] Scope publication {#async-scope-publication .contract}
Depends: #memory-stage #pipeline-copy-groups
Refs: 522, 74, 29, 32

Carry issuers, consumers, phase and memory scope in every device completion token.

- Cross-thread use requires collective-ready lowering.
- Per-thread cp.async wait alone cannot satisfy a block-ready contract.
- Unrelated store publication is not licensed by a copy wait.

### [ ] Structured stages {#async-structured-stages .research}
Depends: #pipeline-stage-lease #pipeline-cleanup #async-scope-publication
Refs: 520, 524, 75

Prototype lexical async stage borrows and an automatic staged iterator using the same ownership IR.

- Two-stage affine output \[3,5,7,9,11].
- Zero tiles issue nothing.
- Break after first tile drains the already-issued next copy.
- Tail does not expose prior-generation values.

### [ ] Split barrier {#async-split-barrier .contract}
Depends: #group-uniform #group-progress #pipeline-await-semantics
Refs: 73, 29, 32

Specify a typed split barrier phase with explicit arrival/drop counts and independent work between arrival and wait.

- All participants arrive once per phase.
- Stale phase refused.
- Conditional wait with differing participant control flow rejected.
- Drop only through admitted explicit transition.

### [ ] Two stage reference {#async-two-stage-reference .contract}
Depends: #pipeline-copy-groups #async-structured-stages
Refs: 75, 74, 525

Build the same serialized and two-stage copy/compute schedule with one independent logical value oracle.

- Immediate-await loop has no promised overlap.
- Next transfer issues before current compute.
- Stage reuse waits for last consumer.
- Two and three stages compare identical math.

Fixture: x=\[1,2,3,4,5], logical tiles of 2, expected y=\[3,5,7,9,11]; empty and ragged paths preserve group participation.

```python
@kernel
async def affine(x, y):
    # Proposed intrinsic syntax; every group participant follows this control flow.
    count = tile_count(x, width=128)
    if count == 0:
        return
    async with pipeline(stages=2, group=group) as p:
        pending = p.copy(x.tile(0), slot=0, fill=0)
        for i in range(count):
            async with pending as tile:
                # Enter waits for this tile and gives a generation-scoped read lease.
                if i + 1 < count:
                    next_pending = p.copy(x.tile(i + 1), slot=(i + 1) % 2, fill=0)
                # The next transfer is now eligible to overlap this computation.
                y.tile(i).store(2 * tile + 1, mask=tile.valid)
            # Exit finishes all consumers, collectively releases the old stage.
            if i + 1 < count:
                pending = next_pending
    # Pipeline exit drains any issued work, including an early-exit path.
```

### [ ] Matrix stage {#async-matrix-stage .contract}
Depends: #pipeline-matrix-completion #async-two-stage-reference
Refs: 526, 75

Extend the reference to asynchronous matrix consumers without releasing operands at copy completion.

- Copy permits issue, MMA completion permits accumulator read.
- Shared overwrite before MMA completion rejected.
- 2x2 logical product is padded or modeled for admitted native shape.

```python
# Proposed compiler-level schedule; not runnable API.
async with current_pair as (a, b):
    next_pair = p.copy_pair(next_a, next_b, slot=next_slot)
    matrix = mma(a, b, accumulator)
    independent_register_work()
    accumulator = await matrix
# Current operands may be reused only after all consumers completed and lease exit.
# Next copy can overlap the current matrix work on a qualified target.
```

### [ ] Failure protocol {#async-failure-protocol .contract}
Depends: #async-drain-ownership #pipeline-error-drain #async-observer-isolation #async-structured-stages
Refs: 521, 73, 524

Validate collective cleanup paths independently from host TaskGroup cancellation.

- Cancelled waiter leaves launch owners alive.
- One failed lane cannot strand outstanding barrier arrivals.
- Unprovable drain quarantines resource.
- Singleton error remains bare under accepted krn contract.

Canceling one observer detaches only that wait; canceling an owning producer/window stops only that scope’s future issues, and two observers on one launch must not cancel each other or release shared work early.

### [ ] Target admission {#async-target-admission .contract}
Depends: #pipeline-targets #async-scope-publication
Refs: 525, 527, 366, 29, 528, 32

Qualify each backend's issue/completion/visibility/reuse translation and distinguish cache prefetch from transferable data readiness.

- AMD exact wait classes recorded.
- Intel wait classes recorded once the Intel backend (llvmlite SPIR-V) returns.
- Apple GPU backend (Mojo) fallback clearly disclosed.
- Unsupported explicitly-required async primitive raises before launch.

### [ ] Overlap fixture {#async-overlap-fixture .contract}
Depends: #bench-qualified-envelope #async-matrix-stage #async-target-admission
Refs: 75, 525, 527

Measure physical overlap only after checking values, ownership and generated operations.

- Report serial/immediate-await/double/triple scheduling.
- Record compile, memory, occupancy, runtime and timeline.
- Keep tiny arithmetic separate from latency-hiding workload.
- Missing timeline support means overlap unverified.

### [ ] Syntax comparison {#async-syntax-comparison .research}
Depends: #async-structured-stages #async-two-stage-reference
Refs: 529, 530, 520, 75, 525, 527

Compare automatic staged loops, explicit issue/await/release and lexical async stage borrows on identical copy/compute examples, measuring readability, ownership diagnostics and generated schedules before freezing the public advanced API.
