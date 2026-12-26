# Milestone commitments

Trains organize the work we do next. Milestones define what that work must eventually
prove. No milestone is closed by this migration. The four T1 probes exercise mechanisms
shared by the six foundation kernels in M20.

| ID | Entry train | What exists and what still needs proof |
|---|---|---|
| 00 | T0 | Baseline and development tooling. Preserve 0.0.1 reproducibility, isolated attempts, receipts and failing examples. Recheck a clean installation. |
| 01 | T2 | Typed Python capture exists. Qualify numerical guarantees, literals, checked arithmetic, layouts, diagnostics, callable kernels and mixed inputs. |
| 02 | T1 | Preserve device placement, ownership, transfers, returned arrays, streams and error propagation. Test fresh and reused memory on each backend. |
| 03 | T2 | Keep one verified portable IL with explicit target lowering. Check source locations, specialization keys, legality and refusals for NVVM, AIR and CPU. |
| 04 | T1 | Prove groups, atomics, reductions, scans, selection and collective tails from the same source. Cover empty, ragged and strided inputs. |
| 05 | T0 | GPU first. Qualify `krn.trace` stream and native evidence, attribute launches and allocations, replay prior cases. Host time alone proves no GPU work. |
| 06 | T2 | Products and norms exist. Compare dense and batched products to vendor libraries and recheck Cholesky, QR, SVD and solves separately. |
| 07 | T2 | Qualify host completion and device staging with lifetime and failure checks. Measure actual overlap, including partially filled pipelines. |
| 08 | T4 | Check codecs, scale encoding, reconstruction and native packed arithmetic independently. Separate special function accuracy and training recipes. |
| 09 | T3 | Explicit encoded storage, text units, indexing, Unicode, streaming boundaries and invalid input. Tokenizer models remain downstream. |
| 10 | T3 | Sparse formats and products exist. Check duplicates, storage, analysis, convergence, vector search quality and short results. |
| 11 | T3 | Keep mixed precision refinement, contour methods and the solver inventory. Check residuals, conditioning, breakdown and memory for each family. |
| 12 | T3 | Normalization, convolution and loss paths exist. Extend embeddings, experts, media and selected gradients. Verify optional Torch adapters without a core Torch dependency. |
| 13 | T3 | Prefill and decoding exist. Qualify online and jagged attention, masks, score modifiers, empty rows, selected backward paths and cache updates separately. |
| 14 | T3 | State-space research remains open. Match independent scan, chunk and step references for Mamba families, then check gradients and memory. |
| 15 | T4 | CPU, CUDA and Metal run. Qualify experimental HIP and Level Zero independently. Admit each backend, binding, compiler adapter and experimental NPU route by capability. |
| 16 | T4 | Groups, route selection, memory ownership and failure contracts before distributed algorithms. Prove transfers, then collectives on named endpoints. |
| 17 | T5 | Keep learned ranking as research. Compare against fixed schedules with unseen shapes and collection cost. Production compilation stays timing-free. |
| 18 | T5 | Check optimizer state, gradients, failures, learning behavior and full-step cost before promoting training kernels. Preserve Muon and low-precision work. |
| 19 | T5 | Preserve the spectral and recurrent experiments. Start with independent small references and compare quality, uncertainty, peak memory and full iterations. |
| 20 | T1–T4 | Preserve cuBLAS-level matmul, FA1–FA4 and jagged attention. FA1 supplies the recurrence. Measure FA2 first, FA3 on Hopper and FA4 where supported. Separate prefill and decode. |
| 21 | T5 | Check installation safety, package contents, supported Python versions, CPU and GPU wheels, examples, docs and registry receipts. Release version and publication await the owner. |

## Work crossing the trains

The December 10 lanes retain their own evidence. A covers fairness and peak-rate bounds,
B call overhead, C NVFP4 GEMV, D batched Cholesky, E AMD, F Intel and G GH200.
Several branches contain commits outside main. Compare functionality and source before
integrating. Rebase references to the old lib directory when bringing in a lane.

Preserve the outstanding Grace cases, Hopper prefill and decode, GPU versus Neural
Engine projections, out-of-core embedding lookup (725), long jagged inputs, example
coverage, tensor-language audit and upstream reports. Recheck earlier numbers on one
snapshot before prioritizing by estimated speedup. Keep experimental device support,
special function packaging and public API pruning separate from release decisions.
