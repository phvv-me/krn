## [ ] Vector indexes {#retrieval}
Gate: Quantization, distances/top-k and collections.

### [ ] Exact search baseline {#ann-exact}
Refs: 49, 238, 239, 240

Implement distances and stable tie handling; create ground truth outside the approximate index. Specify NaN/Inf rejection or ordering, k>N behavior, empty datasets, stable tie keys, distance accumulation precision and independent exact oracle.

### [ ] Uncompressed IVF {#ann-ivf-base}
Depends: #ann-exact
Refs: 258

Implement centroid assignment, versioned list construction and nprobe candidate selection over uncompressed vectors, exposing a fixed-centroid fixture before adding RaBitQ encoding.

### [ ] IVF–RaBitQ {#ann-ivf}
Depends: #quant-integer #ann-ivf-base #ann-ivf-train
Refs: 239

Implement independently testable IVF training, encoding, list construction, search and reranking stages with versioned centroids and quantizer metadata.

### [ ] CAGRA-style graph {#ann-graph-work}
Refs: 49, 238, 239, 240

Implement these bounded slices independently; the final integration gate preserves the existing stable task ID.

#### [ ] Graph limits {#ann-graph-contract}
Depends: #ann-exact #ann-short-result
Refs: 49, 238, 239, 240

Declare distance metric, graph degree, IDs, candidate and visited capacities, overflow and result validity against an exact search oracle.

#### [ ] Baseline graph {#ann-graph-build}
Depends: #ann-graph-contract
Refs: 49, 238, 239, 240

Build a bounded fixed-degree graph from explicit neighbor candidates with deterministic tiny connectivity fixtures.

#### [ ] Graph refinement {#ann-graph-refine}
Depends: #ann-graph-build
Refs: 49, 238, 239, 240

Prune and refine the candidate graph under documented connectivity limits without promising exact nearest-neighbor recall.

#### [ ] Traversal capabilities {#ann-graph-capabilities}
Depends: #atomic-orders #atomic-scope #atomic-publication
Refs: 49, 238, 239, 240

Qualify the integer compare-exchange, visited-state publication and cooperative operations chosen by traversal on each admitted backend.

#### [ ] Bounded traversal {#ann-graph-traverse}
Depends: #ann-graph-refine #ann-graph-capabilities
Refs: 49, 238, 239, 240

Traverse with bounded visited and candidate storage, unique returned IDs and exact-reference top-k checks while reporting approximate recall separately.

#### [ ] CAGRA-style graph {#ann-graph .verify}
Depends: #ann-graph-contract #ann-graph-build #ann-graph-refine #ann-graph-capabilities #ann-graph-traverse
Refs: 49, 238, 239, 240

Accept graph construction and traversal from their separate correctness, capability and recall receipts at matched memory, build cost and query limits.

### [ ] Index cases {#ann-cases}
Depends: #ann-ivf #ann-graph
Refs: 240, 238, 239

Verify empty and nonfinite inputs, duplicate ties, k>N, filters and query batching, plus mutation sequences only under the accepted index lifecycle.

### [ ] Database boundary {#ann-db}
Depends: #ann-cases #decision-index-lifecycle
Refs: 238, 239

Implement the accepted index persistence and mutation contract while leaving ingestion services, tenancy and database operations outside M10 unless separately admitted.

### [x] Index lifecycle {#decision-index-lifecycle .decision}
Refs: 238, 239

Use immutable versioned index snapshots first, with explicit publication and reader pinning; mutable updates and deletes need a later visibility and crash-recovery contract.

### [ ] Distance ties and metric names {#lesson-10-13}
Depends: #ann-exact
Refs: 260

Publish a focused planned lesson after its APIs are admitted.

- Input: IDs 10→\[0,0],20→\[1,0],30→\[-1,0],40→\[0,0]; q=\[0,0], k=3; squared L2 with ID-ascending ties.
- Expected: IDs=\[10,40,20], squared distances=\[0,0,1]. Explain that inner product is not cosine unless vectors are normalized; zero vectors cannot be cosine-normalized under a strict nonzero-norm contract.
- Failure: NaN/Inf, k>N and zero-vector cosine exercise explicit chosen errors; stable ID tie ordering is krn's selected contract, not a guarantee inherited from Faiss.
- Resolve before implementation: Metric output (L2 versus squared L2), tie key, nonfinite and zero-norm behavior still need explicit API contracts.

### [ ] Why IVF misses a true neighbor {#lesson-10-14}
Depends: #ann-exact #ann-ivf-base
Refs: 258

Publish a focused planned lesson after its APIs are admitted.

- Input: 1D fixed centroids \[0,10]; database ID1=4 assigned left, ID2=9 assigned right; query=6, k=1.
- Expected: Exact squared-L2 nearest is ID1 at distance 4. nprobe=1 visits right centroid and returns ID2 at distance 9; nprobe=2 returns ID1. This isolates candidate omission from quantization; no RaBitQ encoding is needed.
- Failure: An untrained index must refuse search; fewer than k candidates must follow the declared missing-result contract rather than fabricate IDs.
- Resolve before implementation: Expose a fixed-centroid educational construction path or fixture; ordinary IVF should not wait on FP4/FP8 codec implementations.

### [ ] Too few candidates {#ann-short-result .contract}
Refs: 49, 238, 239, 240

Use fixed capacity plus device-resident valid counts by default when fewer than k valid candidates exist, with explicit packed or compact-host alternatives and unreadable invalid tail entries.

- For k=5 and two valid IDs, count is 2 and only the first two entries are results; allocation capacity is not a claim of five neighbors.
- Packed output requires its own offsets/allocation contract and may have different synchronization cost.

### [ ] Centroid training {#ann-ivf-train .contract}
Depends: #random-stream #ann-exact
Refs: 258

Train coarse IVF centroids with a recorded seed, distance, stopping rule, empty-cluster policy and finite work budget, keeping fixed supplied-centroid construction independently usable and testing tiny exact assignments. Reject invalid dimensions, nonfinite training data and insufficient samples under an explicit policy.
