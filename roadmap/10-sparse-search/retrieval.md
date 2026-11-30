## [ ] Vector indexes {#retrieval}
Gate: Quantization, distances/top-k and collections.

### [ ] Exact search baseline {#ann-exact}

### [ ] Uncompressed IVF {#ann-ivf-base}
Depends: #ann-exact

### [ ] IVF–RaBitQ {#ann-ivf}
Depends: #quant-integer #ann-ivf-base #ann-ivf-train

### [ ] CAGRA-style graph {#ann-graph-work}

#### [ ] Graph limits {#ann-graph-contract}
Depends: #ann-exact #ann-short-result

#### [ ] Baseline graph {#ann-graph-build}
Depends: #ann-graph-contract

#### [ ] Graph refinement {#ann-graph-refine}
Depends: #ann-graph-build

#### [ ] Traversal capabilities {#ann-graph-capabilities}
Depends: #atomic-orders #atomic-scope #atomic-publication

#### [ ] Bounded traversal {#ann-graph-traverse}
Depends: #ann-graph-refine #ann-graph-capabilities

#### [ ] CAGRA-style graph {#ann-graph .verify}
Depends: #ann-graph-contract #ann-graph-build #ann-graph-refine #ann-graph-capabilities #ann-graph-traverse

### [ ] Index cases {#ann-cases}
Depends: #ann-ivf #ann-graph

### [ ] Database boundary {#ann-db}
Depends: #ann-cases #decision-index-lifecycle

### [x] Index lifecycle {#decision-index-lifecycle .decision}

### [ ] Distance ties and metric names {#lesson-10-13}
Depends: #ann-exact

### [ ] Why IVF misses a true neighbor {#lesson-10-14}
Depends: #ann-exact #ann-ivf-base

### [ ] Too few candidates {#ann-short-result .contract}

### [ ] Centroid training {#ann-ivf-train .contract}
Depends: #random-stream #ann-exact
