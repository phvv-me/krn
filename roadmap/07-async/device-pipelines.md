## [ ] Device pipelines {#device-pipelines}
Gate: M2 effects and group contracts; public spelling remains a small API design task rather than a copy of TLX intrinsics.

### [ ] Copy completion {#pipeline-copy-groups}
Depends: #memory-stage

### [ ] Matrix completion {#pipeline-matrix-completion}
Depends: #ir-async-effects #memory-stage

### [ ] Producer roles {#pipeline-warp-roles}
Depends: #group-uniform #group-progress #pipeline-copy-groups

### [ ] Failure drain {#pipeline-error-drain}
Depends: #error-barriers #error-group-progress #async-drain-ownership #pipeline-matrix-completion #pipeline-warp-roles

### [ ] Target lowering {#pipeline-targets}
Depends: #pipeline-copy-groups #pipeline-matrix-completion

### [ ] Schedule control {#pipeline-scheduling .research}
Depends: #num-config-snapshot #pipeline-warp-roles #pipeline-targets

#### What to adopt from TLX

**Proposal.** Keep the numerical kernel readable as ordinary tile operations. Let a schedule assign
work and choose storage. Give the verifier enough information to prove when a value becomes available
and when its storage can be overwritten. Start with the existing `pipelined` surface. Add public syntax
only when a second real kernel demonstrates a dependency that this surface cannot express.

The TLX paper distinguishes the level at which a programmer describes arithmetic from the level at
which groups coordinate. In SIMT a thread program executes in groups of lanes. Triton's SIMB presents
operations on tiles. A symmetric implementation can give several warps the same instruction stream
on different pieces of a tile. TLX's MIMW gives cooperating warp groups different instruction streams,
such as staging the next tile while another group multiplies the current one. These descriptions can
apply to the same kernel at different levels. The boundaries of a Triton tensor block, a CUDA thread
block and a hardware warp group have different meanings. [Guan et al., §§2–4](https://arxiv.org/pdf/2605.10905)

| A question the compiler must answer | A concrete consequence |
|---|---|
| Which output region does this iteration own? | A prefill iteration owns query rows. A decode partition owns a partial result for one KV range. |
| Who issues an operation and who must participate? | A designated thread can issue a bulk transfer. Hopper WGMMA requires a converged four-warp group. A block-wide barrier inside a producer-only branch can deadlock. |
| Which data must survive, and until when? | A filled K tile is ready for compute. Its shared slot becomes reusable only after the last asynchronous matrix read completes. V may have a different last reader. |
| Where can producers and consumers make progress? | A block can coordinate its own warps. Independent blocks computing decode partitions can finish and publish to global memory before a second launch merges them. A grid-wide spin wait needs a residency guarantee. |

The target-specific lowering must validate these facts together. For example, changing a two-buffer
ring to three buffers changes storage and occupancy. It does not introduce a producer role. Two waves
can also do the same work at different pipeline phases. A rigid hierarchy of execution modes would
obscure these distinctions. [Meta engineering](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/) · [AMD warp pipelining](https://rocm.blogs.amd.com/software-tools-optimization/triton-warp-pipeline/README.html)

**What krn already expresses.** The loop below is taken from working example 645. Tile ownership, the
reduction axis, and the product are visible in the body. On the M4 Pro GPU the uniform two-stage case
passed a 50 × 38 × 70 product. The explicit three-stage request and the explicit warp-specialization
request each returned a target-specific diagnostic. [Example 645](../../examples/working/645_dense_pipeline_gemm_with_async_copies.py)

```python
rows, cols = block.tile(bm, bn)
acc = zeros(T.f32, bm, bn)
for ks in pipelined(a.shape[1], bk, stages=stages, schedule=Uniform()):
    acc += a[rows, ks] @ b[ks, cols]
c[rows, cols] = acc
```

The current matrix pass recognizes a loop containing one eligible dot. Capture explicitly refuses
`WarpSpecialized` and `PingPong` even on a target with bulk copies. krn has mbarriers and descriptor-free
bulk copies. Hopper tensor-map copies, WGMMA and safe shared-stage reuse have separate implementation
items. The existing verifier checks divergent barriers. Preserve that check when roles are introduced.
[Matrix pass](../../src/krn/_internals/il/passes/matrix.py) · [Capture](../../src/krn/compiler/capture.py) · [Verifier](../../src/krn/_internals/il/verify.py) · [Hopper roadmap](../15-backends-bindings/hopper.md)

**Where to draw a function boundary.** Factor repeated arithmetic into named device functions. In the
attention implementation, a single helper updates the running maximum, total mass and weighted value.
Its callers use the same operation for one token or one completed partition. Calling it inside a
kernel inlines its computation. Launching the merge from the host gives independent KV partitions a
real completion boundary. A helper call alone establishes neither completion nor permission to reuse
storage. [Attention implementation](../../src/krn/lib/attention.py)

On M4 Pro, a warmed seven-query, seven-key prefill recorded one Metal kernel. A one-query, 129-key
decode recorded two, one to compute the partitions and one to merge them. The shared arithmetic
helper appears in neither list of launches. Each call returned the expected all-ones tensor.
[Prefill trace](../../evidence/bench/leaderboard/attention-m4.profiles/prefill.json) · [Decode trace](../../evidence/bench/leaderboard/attention-m4.profiles/decode.json)

A source-level kernel can lower to multiple launches. krn already splits a device-wide barrier into
ordered dispatches on targets that require it. Include physical launch count and materialized
intermediates in the explanation. An inlined helper containing a whole-block collective inherits the
caller's participation requirements. [Dispatch phase splitting](../../src/krn/_internals/il/legal/dispatch.py)

**First implementation experiment.** Lower one regular GEMM with the existing `WarpSpecialized()`
request on GH200. Make `explain()` show the actual issuing groups, participating warps, tile storage,
stage depth and completion before reuse. Check generated instructions and a hardware trace alongside
numerical results for ragged tails, an initial fill, a final drain and enough tiles to wrap the ring
twice. Compare independent runs against the uniform schedule on the same target. A correct output
alone cannot establish overlap.

Resolve the units of the existing `consumers=2` spelling first. Two physical warps are too few for
Hopper WGMMA. Two independent consumer groups issuing WGMMA each require four contiguous, aligned
warps. The scheduler can allocate these groups automatically. An expert override must name its units,
verify the register and shared-memory budget, and report the resulting occupancy limit. Exercise a
delayed second consumer to verify the producer cannot reclaim its slot early.
[PTX warp-group definition](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-warpgroup)

**Second experiment.** Use the unmasked prefill case to test whether the same schedule can handle QK,
online softmax and PV, which have different lifetimes. Meta publishes a [Hopper implementation](https://github.com/facebookexperimental/triton/blob/0342f4e7c35b31882daf689048377e2baa855698/third_party/tlx/tutorials/hopper_fa_ws_pipelined_pingpong.py).
Its default forward tile uses 128 keys and requires that tile to fit the head width. The width-128
paper presets give a concrete comparison. Keep ragged offsets, masks and the split-KV merge visible
where they change results. Give an independent reader the body and its schedule explanation and ask
them to identify the output owner, the live buffers and the boundary between launches. An ordering
requirement that a reader can recover only from a comment belongs in the schedule or in the verifier.
The paper's student survey measured perceived clarity of snippets. This exercise measures whether
someone can reason correctly about krn code. [Attention cases and comparison protocol](../13-attention-decoding/attention.md)

Appendix C.3 supplies a counterexample to a universal two-stage interface. One attention kernel keeps
K1 and V1 resident while streaming K2 and V2, with an online reduction and overlapping matrix
products. Use that pattern to test an explicit handoff proposal before exposing it publicly. A
single global depth setting cannot express those different lifetimes. [TLX, Appendix C.3](https://arxiv.org/pdf/2605.10905#page=18)

### [ ] Overlap evidence {#pipeline-overlap-evidence .verify}
Depends: #bench-semantic-admission #bench-sync #memory-pipeline-cases #pipeline-scheduling

### [ ] Double buffering {#lesson-5-focused-2}
Depends: #memory-stage #pipeline-copy-groups #pipeline-scheduling

### [ ] Matrix operand lifetime {#lesson-5-focused-3}
Depends: #memory-stage #pipeline-matrix-completion

### [ ] Typed completions {#pipeline-token-types}
Depends: #memory-stage

### [ ] Stage ownership {#pipeline-stage-lease}
Depends: #pipeline-token-types

### [ ] Issue and wait {#pipeline-await-semantics}
Depends: #group-uniform #pipeline-token-types

### [ ] Pipeline cleanup {#pipeline-cleanup}
Depends: #error-group-progress #pipeline-stage-lease

### [ ] Completion subscribers {#async-observer-isolation}
Depends: #async-api

### [ ] Progressive overlap {#pipeline-progressive-cases}
Depends: #profile-events #pipeline-cleanup
