## [ ] Vector indexes {#retrieval}
Gate: Quantization, distances/top-k and collections.

### [ ] Exact search baseline {#ann-exact}
Refs: 49, 238, 239, 240

### [ ] Uncompressed IVF {#ann-ivf-base}
Depends: #ann-exact
Refs: 258

### [ ] IVF–RaBitQ {#ann-ivf}
Depends: #quant-integer #ann-ivf-base #ann-ivf-train
Refs: 239

### [ ] CAGRA-style graph {#ann-graph-work}
Refs: 49, 238, 239, 240

#### [ ] Graph limits {#ann-graph-contract}
Depends: #ann-exact #ann-short-result
Refs: 49, 238, 239, 240

#### [ ] Baseline graph {#ann-graph-build}
Depends: #ann-graph-contract
Refs: 49, 238, 239, 240

#### [ ] Graph refinement {#ann-graph-refine}
Depends: #ann-graph-build
Refs: 49, 238, 239, 240

#### [ ] Traversal capabilities {#ann-graph-capabilities}
Depends: #atomic-orders #atomic-scope #atomic-publication
Refs: 49, 238, 239, 240

#### [ ] Bounded traversal {#ann-graph-traverse}
Depends: #ann-graph-refine #ann-graph-capabilities
Refs: 49, 238, 239, 240

#### [ ] CAGRA-style graph {#ann-graph .verify}
Depends: #ann-graph-contract #ann-graph-build #ann-graph-refine #ann-graph-capabilities #ann-graph-traverse
Refs: 49, 238, 239, 240

### [ ] Index cases {#ann-cases}
Depends: #ann-ivf #ann-graph
Refs: 240, 238, 239

### [ ] Database boundary {#ann-db}
Depends: #ann-cases #decision-index-lifecycle
Refs: 238, 239

### [x] Index lifecycle {#decision-index-lifecycle .decision}
Refs: 238, 239

### [ ] Distance ties and metric names {#lesson-10-13}
Depends: #ann-exact
Refs: 260

### [ ] Why IVF misses a true neighbor {#lesson-10-14}
Depends: #ann-exact #ann-ivf-base
Refs: 258

### [ ] Too few candidates {#ann-short-result .contract}
Refs: 49, 238, 239, 240

### [ ] Centroid training {#ann-ivf-train .contract}
Depends: #random-stream #ann-exact
Refs: 258
