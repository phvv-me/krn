## [ ] Media operations {#media-operations}
Gate: krn.nn holds programmable tensor operations; fixed-function codec and optical-flow engines need separate optional service adapters and capability receipts.

### [ ] Media layouts {#nn-media-layouts}
Depends: #api-shapes #layout-descriptor #framework-memory
Refs: 461, 467

### [ ] Transform contracts {#nn-media-tensors}
Depends: #math-oracles #nn-conv-pooling #nn-media-layouts
Refs: 467, 461

### [ ] NVIDIA engines {#media-nvidia .research}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 462, 463

### [ ] Intel engines {#media-intel .research}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #async-drain-ownership #nn-media-layouts
Refs: 464

### [ ] AMD engines {#media-amd .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #async-drain-ownership #nn-media-layouts
Refs: 465

### [ ] Apple engines {#media-apple .research}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 466

### [ ] Media benchmark {#media-evidence .benchmark}
Depends: #bench-qualified-envelope #media-convolution #media-resize #media-normalize #media-audio-window #media-engine-admission
Refs: 461, 462, 463, 464, 465, 466
Evidence: Actual selected engine qualification receipt and transform correctness receipt for each claimed pipeline.

### [ ] Image convolution {#media-convolution}
Depends: #nn-conv-pooling #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Nearest resize {#media-resize}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Channel normalization {#media-normalize}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Audio windows {#media-audio-window}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

### [ ] Engine receipt {#media-engine-admission}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 461, 462, 463, 464, 465, 466, 467
Evidence: Selected engine adapter implementation and actual device qualification receipt for the exact decode, encode or flow operation; a skipped or absent vendor does not establish support.
