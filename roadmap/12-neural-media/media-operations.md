## [ ] Media operations {#media-operations}
Gate: krn.nn holds programmable tensor operations; fixed-function codec and optical-flow engines need separate optional service adapters and capability receipts.

### [ ] Media layouts {#nn-media-layouts}
Depends: #api-shapes #layout-descriptor #framework-memory
Refs: 461, 467

Define image/video channel order, frame strides, color range, audio sample format and ownership before composing tensor preprocessing with a decoder or encoder.

### [ ] Transform contracts {#nn-media-tensors}
Depends: #math-oracles #nn-conv-pooling #nn-media-layouts
Refs: 467, 461

Define the shared shape, channel, boundary, normalization and output-type contracts used by the four bounded media transform cases, without claiming general torchvision or torchaudio parity.

### [ ] NVIDIA engines {#media-nvidia .research}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 462, 463

Prototype optional PyNvVideoCodec and Optical Flow SDK adapters with per-device codec/format admission, surfaces, completion and error handling, keeping fixed-function execution distinct from compiling a krn kernel.

### [ ] Intel engines {#media-intel .research}

DEFERRED (owner, 2026-11-06): returns with the Intel backend (llvmlite SPIR-V)
Depends: #async-drain-ownership #nn-media-layouts
Refs: 464

Study Intel VPL session, surface and synchronization contracts for admitted Linux media devices with explicit unsupported codec and zero-copy outcomes.

### [ ] AMD engines {#media-amd .research}

DEFERRED (owner, 2026-11-06): returns with the AMD backend (hip-python and FlyDSL)
Depends: #async-drain-ownership #nn-media-layouts
Refs: 465

Study AMF Linux encode and processing capabilities per actual GPU and codec, documenting driver requirements and fallback boundaries without generalizing ROCm compute support to codec support.

### [ ] Apple engines {#media-apple .research}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 466

Study VideoToolbox on the owned Mac for admitted codec, pixel format and surface lifetime while treating hardware acceleration availability as a runtime capability.

### [ ] Media benchmark {#media-evidence .benchmark}
Depends: #bench-qualified-envelope #media-convolution #media-resize #media-normalize #media-audio-window #media-engine-admission
Refs: 461, 462, 463, 464, 465, 466
Evidence: Actual selected engine qualification receipt and transform correctness receipt for each claimed pipeline.

Benchmark admitted decode-transform-encode or optical-flow pipelines for quality, frame latency, throughput and transfers, distinguishing fixed-function engine metrics from shader or compute counters.

### [ ] Image convolution {#media-convolution}
Depends: #nn-conv-pooling #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

Implement valid single-channel 2D convolution for a 3 by 3 image containing 1 through 9 and a 2 by 2 all-one kernel, producing \[\[12,16],\[24,28]] before adding explicit stride and padding cases.

### [ ] Nearest resize {#media-resize}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

Implement an explicit nearest-neighbor 2 by 2 to 4 by 4 image resize that repeats each sample twice in each axis, checking the declared coordinate mapping and refusing undeclared interpolation rules.

### [ ] Channel normalization {#media-normalize}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

Normalize channel values \[0,2,4] with mean 2 and scale 2 to \[-1,0,1], checking layout, accumulation and zero-scale errors under the checked arithmetic contract.

### [ ] Audio windows {#media-audio-window}
Depends: #nn-media-tensors
Refs: 461, 462, 463, 464, 465, 466, 467

Split \[1,2,3,4,5] into length-three hop-two windows \[\[1,2,3],\[3,4,5]] and multiply by \[0,1,0] to obtain \[\[0,2,0],\[0,4,0]], making tail padding and window normalization explicit.

### [ ] Engine receipt {#media-engine-admission}
Depends: #async-drain-ownership #nn-media-layouts
Refs: 461, 462, 463, 464, 465, 466, 467
Evidence: Selected engine adapter implementation and actual device qualification receipt for the exact decode, encode or flow operation; a skipped or absent vendor does not establish support.

Implement per-pipeline admission requiring an actual selected codec or optical-flow engine receipt for device, driver, format, quality settings, surfaces, completion and failure behavior, refusing an engine claim supported only by tensor preprocessing.
