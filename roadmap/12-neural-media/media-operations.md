## [ ] Media operations {#media-operations}
Gate: krn.nn holds programmable tensor operations; fixed-function codec and optical-flow engines need separate optional service adapters and capability receipts.

### [ ] Media layouts {#nn-media-layouts}
Depends: #api-shapes #layout-descriptor #framework-memory

### [ ] Transform contracts {#nn-media-tensors}
Depends: #math-oracles #nn-conv-pooling #nn-media-layouts

### [ ] NVIDIA engines {#media-nvidia .research}
Depends: #async-drain-ownership #nn-media-layouts

### [ ] Intel engines {#media-intel .research}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #async-drain-ownership #nn-media-layouts

### [ ] AMD engines {#media-amd .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #async-drain-ownership #nn-media-layouts

### [ ] Apple engines {#media-apple .research}
Depends: #async-drain-ownership #nn-media-layouts

### [ ] Media benchmark {#media-evidence .benchmark}
Depends: #bench-qualified-envelope #media-convolution #media-resize #media-normalize #media-audio-window #media-engine-admission
Evidence: Actual selected engine qualification receipt and transform correctness receipt for each claimed pipeline.

### [ ] Image convolution {#media-convolution}
Depends: #nn-conv-pooling #nn-media-tensors

### [ ] Nearest resize {#media-resize}
Depends: #nn-media-tensors

### [ ] Channel normalization {#media-normalize}
Depends: #nn-media-tensors

### [ ] Audio windows {#media-audio-window}
Depends: #nn-media-tensors

### [ ] Engine receipt {#media-engine-admission}
Depends: #async-drain-ownership #nn-media-layouts
Evidence: Selected engine adapter implementation and actual device qualification receipt for the exact decode, encode or flow operation; a skipped or absent vendor does not establish support.
