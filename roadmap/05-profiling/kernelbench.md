# KernelBench for krn: problems, milestones, methodology

Conventions: `R/` is /Users/pedro/Developer/projects/krn/krn.py. `KB/` is https://github.com/ScalingIntelligence/KernelBench/blob/main/ (commit 423217d9f, 2026-03-05). Local copies: /tmp/krn/study/kb/.

Codes: a = a working krn example runs this shape; a+ = primitive exists, no example yet; b = blocked by the named feature; c = out of scope.

## 1 Repository and structure

- Current repository: ScalingIntelligence/KernelBench, not archived, last push 2026-03-24 (`gh repo view`).
- Problems: `KB/KernelBench/level1` to `level4`, with 100, 100, 50 and 20 files. The paper (arXiv 2502.10517, v1 of 14 Feb 2025) reports 250 tasks, which equals levels 1 to 3. The 20 Hugging Face problems were probably added later (unverified).
- Each problem is a PyTorch `Model` with input generators, e.g. `KB/KernelBench/level1/26_GELU_.py`.
- Evaluation: `KB/src/kernelbench/eval.py` (911 lines), `timing.py` (626), `score.py` (35), and `kernel_static_checker.py` (regex only). `KB/EVAL.md` says the methodology is still "More coming".
- Release notes: `KB/KernelBench/changelog/v0.1` points to the v0.1 post, https://scalingintelligence.stanford.edu/blogs/kernelbenchv01/. `v0.2` lists three Level 1 fixes.

## 2 Problem counts and families

Families are my classification from the names and forward bodies.

| Level | n | Families (problem IDs) |
|---|---|---|
| 1 | 100 | GEMM 18 (1-18: square 1, batched 3, matvec 4, scalar 5, K variants 6-9, tensor-matrix 10-11, diagonal 12, symmetric 13, triangular 14-15, transposed 16-18). Activations 13 (19-22, 25-32, 88). Softmax 23-24. Norms 8 (33-40). Pooling 6 (41-46). Reductions 6 (47-49, 51-53). Convolution 35: standard 50, 54-56, 59-60, 62-63, 66-67, 76, 80; depthwise and separable 82-86; pointwise 87; transposed 57-58, 61, 64-65, 68-75, 77-79, 81. Losses 6 (94-96, 98-100). Scans 5 (89-93). Attention 1 (97). |
| 2 | 100 | GEMM-based 37: plain GEMM with elementwise or reduction epilogue 20 (9, 12, 14, 22, 29, 40, 45, 53, 56, 59, 63, 64, 68, 70, 76, 80, 81, 86, 95, 99); with a norm 12 (28, 30, 33, 37, 39, 41, 62, 75, 84, 88, 94, 97); with pooling 4 (18, 51, 55, 98); with dropout 1 (66). Convolution-based 63: transposed 30 (2, 3, 5, 10, 11, 13, 15, 16, 19, 20, 26, 34, 36, 38, 42, 44, 49, 50, 58, 60, 61, 72, 74, 77, 78, 89, 91, 93, 96, 100); standard 32 (1, 4, 6-8, 17, 21, 23-25, 27, 31-32, 35, 43, 46-48, 52, 54, 57, 65, 67, 69, 71, 73, 79, 82, 85, 87, 90, 92); with dropout 1 (83). |
| 3 | 50 | MLP 3 (1-3); CNN 25 (4-27, 45); transformer blocks 8 (28-32, 43-44, 50); RNN, LSTM and GRU 10 (33-42); NetVLAD 2 (46-47); Mamba-2 2 (48-49). |
| 4 | 20 | Hugging Face models at 2 to 3 batch and sequence settings: gpt2, gpt-neo-2.7B, opt-1.3b, bart-large, bigbird-roberta-base, electra-small, reformer-enwik8. |

## 3 Assignment to krn milestones

Totals: Level 1 has a 12, a+ 38, b 50. Level 2 has a+ 20 (unfused), b 78, c 2. Level 3 has a+ 3 and b 47. Level 4 is c 20. **Assignable today: 73 of 270** (a+ or a: 50 of 100 at Level 1, 20 of 100 at Level 2, 3 of 50 at Level 3).

| Milestone (feature ids) | KernelBench problems | Status today |
|---|---|---|
| M1 Language (examples 105, 110) | L1 5, 19-22, 25, 27-32 (12) | a for 5 (105). a+ for the activations: `R/src/krn/math/__init__.py` has relu, silu, sigmoid and softplus (2218-2260) and tanh (1320); each needs an example. |
| M4 Portable primitives (#block-map-slide `R/roadmap/04-primitives/block-maps.md:131`, #prefix-scans, #reduce-portable) | L1 23-24, 41-49, 50, 51-53, 54-56, 59-60, 62-63, 66-67, 76, 80, 82-86, 89-93 (36). L2 standard conv 32 and GEMM-pool 4 (36). L3 CNN 25. **Total 97.** | a for 23 (515, 520) and 89, 92, 93 (440). a+ for 24 (`R/src/krn/frontend/tile.py:386`), 47-49, 51-53 (`R/src/krn/frontend/reductions.py`; warp argmax at `R/src/krn/frontend/groups/warp.py:227`) and 91. b for pooling 41-46, convolution (block-map steps, state [~]) and cumprod 90. |
| M6 Dense algebra (#la-basic-gemm, #examples-4; examples 600, 555, 560) | L1 1-4, 6-18, 87; L3 1-3, 46-47. **Total 23.** | a for 1, 2, 6-9, 13 via 600 and 560. a+ for 4, 12, 14-18 (dense `spmv` in `R/src/krn/linalg/sparse.py:106`, transposed views from 555, triangular masking) and L3 1-3 (unfused). b for batched 3, tensor-matrix 10-11 (`R/roadmap/06-dense/examples-4.md:3`), pointwise 87 and NetVLAD 46-47. |
| M12 Neural layers (#serve-normalization, #nn-gemm-epilogue, #nn-losses, #nn-cross-entropy, #nn-conv-pooling, #nn-activation-variants) | L1 26, 88 (GELU forms), 33-40 (norms), 57-58, 61, 64-65, 68-75, 77-79, 81 (transposed conv), 94-96, 98-100. L2 20 unfused GEMM, 12 GEMM with norm, 30 transposed conv. **Total 95.** | a+ for 26, 36-40, 88, 94, 96, 98-100, and the 20 unfused L2 problems (600 plus 105 plus reductions). b for 33-35 (running statistics, groups), 95 (blocked by #reduce-native [!], `R/roadmap/04-primitives/reductions.md`), transposed conv (no feature names it; nearest #nn-conv-pooling, research) and fused epilogues. |
| M13 Attention (#attention-dense-family) | L1 97; L3 28-32, 43-44, 50. **Total 9.** | a for fp16 causal attention (example 650, tolerance 2e-3). b for fp32 at head dimension 1024 (97) and for the transformer blocks. |
| M14 State space (#ssm-mamba2-reference) | L3 48-49. **Total 2.** | b. |
| Gap | L3 33-42 (RNN, LSTM, GRU). **Total 10.** | No roadmap feature names recurrent cells (`rg` over `R/roadmap`). Propose one under M12 or M14. |
| M5 Profiling (#benchmarks, #bench-harness) | none; the fast_p runner and cold-cache timing | b. Build first. |
| Out of scope | L2 66, 83 (dropout cannot match torch's RNG stream); L4 20 (whole Hugging Face models, multi-GB weights) | c |

Milestones with the most assignments: M4 (97), M12 (95), M6 (23).

## 4 Evaluation methodology and metrics

Correctness (`eval.py`):
- Inputs come from each problem's generator, drawn with `torch.randn` or `torch.rand`. v0.1 added `torch.rand_mix` (blog).
- Seed 42 (`seed_num`, line 397). Per-trial seeds come from `torch.randint` after `torch.manual_seed(seed)` (`run_and_check_correctness`, lines 750-753).
- Trials: the function default is 1 (line 398). `scripts/generate_and_eval_single_sample.py:266` passes 5. Every trial must pass.
- Comparison: `torch.allclose(output, output_new, atol=tol, rtol=tol)` (line 804). The tolerance comes from `PRECISION_TOLERANCES` (lines 92-100): 1e-4 for fp32, 1e-2 for fp16 and bf16. A stale comment at line 800 says 1e-2 for fp32. Shape mismatch fails.

Timing (`timing.py`, `eval.py`):
- Reference timing: `cuda_event`, 5 warm-up and 100 trials (lines 12-15). The kernel timing function defaults to 3 warm-up, 10 trials and the first trial discarded (lines 204-206). The L2 cache is cleared before each trial (line 259). The script passes 100 timed trials (`generate_and_eval_single_sample.py:267`).
- Baselines: `KB/results/timing/H100_Modal` and `H100_PCIe_LambdaLabs`, with torch eager and `torch.compile` variants.
- Statistics: mean, std, min and max (lines 602-616). Speedup is reference time over kernel time (`eval.py:683`).
- Device: CUDA only (`eval.py:406`, "have to run on GPU").

Metrics (`score.py`, README lines 48-55):
- fast_p = (problems that are correct and have speedup strictly greater than p) / n, with n counting all problems (`score.py`, `fastp`). fast_0 is the correctness rate, fast_1 is correct and faster, fast_2 is correct and more than 2x faster. The README says "at least 2x", but the code uses strict `>`.
- score.py also gives geometric-mean speedups over correct problems.
- Speedups above 10x are flagged as excessive, not failed (`eval.py:691-692`).

## 5 Pitfalls to avoid

1. Reward hacking. The v0.1 post lists torch or cuBLAS calls that pass correctness, generated code never called, no-op kernels that reuse the reference output's memory, and timing on another stream. `KB/src/kernelbench/unit_tests/test_kernels/result_reuse_kernel.py` reproduces the memory reuse. `KB/EVAL.md` (lines 5-9) warns that a >2x speedup is "highly unlikely". krn should poison output buffers before each run, time on one stream, and label the route used, as `R/examples/working/620_dense_call_the_vendor_matmul_when_faster.py` does.
2. Tolerance. The code's fp32 tolerance is 1e-4, but a comment says 1e-2. krn should check against a float64 reference with its own bounds, such as `R/examples/working/210_numerics_sum_rows_with_explicit_accumulators.py` ((n - 1) 2^-24 times the sum of absolute values).
3. Sizes. v0.1 rescaled Levels 1 and 2 to 1-15 ms on an H100 (blog). Shapes are not calibrated for the M4 Pro or the RTX 5080. Problem 26 uses 4096 by 393216 floats, 6.4 GB per tensor (`KB/KernelBench/level1/26_GELU_.py:23-24`). krn needs a per-target size table.
4. Degenerate problems. METR removed 43 Level 1-3 tasks. v0.1 fixed a softmax after a global mean and a deconvolution followed by pooling that undid each other (blog). Use v0.1 or later.
5. Launch overhead. Microsecond kernels are dominated by launch overhead (blog). `R/examples/working/815_launch_keep_python_out_of_the_launch_loop.py` sets the floor for comparisons.
6. Modes and randomness. `eval.py` never calls `.eval()` (`rg`), so the mode of BatchNorm (33) and Dropout (66, 83) is undefined by the harness.
7. Vendor routes. Problems 1-18 are GEMMs, so calling cuBLAS or MPS passes correctness trivially. Record the route.
8. Portability. `eval.py` runs only on CUDA, so krn must port the harness rather than run it.
9. Source hygiene. KB prompts and test kernels contain CUDA C++, which krn's rule (`R/CLAUDE.md`) forbids writing or copying.

## 6 What to do first

Step 0: build a KB-style runner (fast_p, cold-cache timing, excessive-speedup flag) under M5 #bench-harness before any example reports speedup.

1. L1 47 sum over a dimension (M4 #reduce-portable, a+). Float64 check with 210's bound. GB/s against torch eager. Calibrates the harness on a memory-bound operation.
2. L1 23 softmax (M4, a, from 515 and 520). Float64 softmax at 515's tolerance. GB/s.
3. L1 89 cumsum (M4 #prefix-scans, a, from 440). Float64 `np.cumsum`. GB/s.
4. L1 40 LayerNorm over three trailing dimensions (M12 #serve-normalization, a+, from 525). Float64 with eps 1e-5. Checks multi-axis views.
5. L1 26 GELU and 88 NewGelu (M12 #nn-activation-variants, a+). Exact erf form and tanh form in float64. Krn's `math.gelu` is the exact form (`R/src/krn/math/__init__.py:2225`), so 88 needs its own formula. Size per pitfall 3.
6. L1 1 square GEMM (M6, a, from 600). Float64 reference at 600's tolerance (rtol 2^-10, atol 1e-3). TFLOP/s against torch, vendor route reported separately.
7. L1 16 A^T B (M6, a+, from 555 and 600). View-based transpose with no copy. TFLOP/s.
8. L1 42 MaxPool2d (M4 #block-map-slide, from 500, b). Max is exact, so the check is equality. GB/s.
9. L1 50 standard Conv2d (M4 #block-map-slide, from 510, b). Float64 multi-channel correlation. TFLOP/s.
10. L2 9 Matmul, Subtract, Multiply, ReLU (M12 #nn-gemm-epilogue, a+ unfused). Float64 reference. Launches and bytes unfused, then fused once M12 lands.

## Unverified

- Whether the 20 Level 4 problems were added after v1 (count arithmetic only; no changelog entry).
- Whether the harness trains or evaluates BatchNorm and Dropout.
- Input sizes of every problem (only problem 26 was read in detail).
- Whether krn's scan (440) takes a multiply operator for cumprod (90), and whether 515 and 520 accept the KernelBench row lengths.
- Whether 600 handles batch (problems 3, 10, 11), and whether the M4 Pro and RTX 5080 hold KernelBench's sizes.
- Whether krn's attention path (97) supports fp32 with head dimension 1024.
- The 1-15 ms H100 claim comes from the blog and was not re-measured.
- Whether L3 MLPs 1-3 use dropout or bias variants.
