# KernelBench for krn: problems, milestones, methodology

Conventions: `R/` is /Users/pedro/Developer/projects/krn/krn.py. `KB/` is https://github.com/ScalingIntelligence/KernelBench/blob/main/ (commit 423217d9f, 2026-03-05). Local copies: /tmp/krn/study/kb/.

## 1 Repository and structure

- Current repository: ScalingIntelligence/KernelBench, not archived, last push 2026-03-24 (`gh repo view`).
- Problems: `KB/KernelBench/level1` to `level4`, with 100, 100, 50 and 20 files. The paper (arXiv 2502.10517, v1 of 14 Feb 2025) reports 250 tasks, which equals levels 1 to 3. The 20 Hugging Face problems were probably added later (unverified).
- Each problem is a PyTorch `Model` with input generators, e.g. `KB/KernelBench/level1/26_GELU_.py`.
- Evaluation: `KB/src/kernelbench/eval.py` (911 lines), `timing.py` (626), `score.py` (35), and `kernel_static_checker.py` (regex only). `KB/EVAL.md` says the methodology is still "More coming".
- Release notes: `KB/KernelBench/changelog/v0.1` points to the v0.1 post, https://scalingintelligence.stanford.edu/blogs/kernelbenchv01/. `v0.2` lists three Level 1 fixes.

## 2 Problem counts and families

Families are my classification from the names and forward bodies.

## 3 Assignment to krn milestones

Totals: Level 1 has a 12, a+ 38, b 50. Level 2 has a+ 20 (unfused), b 78, c 2. Level 3 has a+ 3 and b 47. Level 4 is c 20. **Assignable today: 73 of 270** (a+ or a: 50 of 100 at Level 1, 20 of 100 at Level 2, 3 of 50 at Level 3).

## 4 Evaluation methodology and metrics

Correctness (`eval.py`):
- Inputs come from each problem's generator, drawn with `torch.randn` or `torch.rand`. v0.1 added `torch.rand_mix` (blog).
- Seed 42 (`seed_num`, line 397). Per-trial seeds come from `torch.randint` after `torch.manual_seed(seed)` (`run_and_check_correctness`, lines 750-753).
- Trials: the function default is 1 (line 398). `scripts/generate_and_eval_single_sample.py:266` passes 5. Every trial must pass.
- Comparison: `torch.allclose(output, output_new, atol=tol, rtol=tol)` (line 804). The tolerance comes from `PRECISION_TOLERANCES` (lines 92-100): 1e-4 for fp32, 1e-2 for fp16 and bf16. A stale comment at line 800 says 1e-2 for fp32. Shape mismatch fails.

## 5 Pitfalls to avoid

1. Reward hacking. The v0.1 post lists torch or cuBLAS calls that pass correctness, generated code never called, no-op kernels that reuse the reference output's memory, and timing on another stream. `KB/src/kernelbench/unit_tests/test_kernels/result_reuse_kernel.py` reproduces the memory reuse. `KB/EVAL.md` (lines 5-9) warns that a >2x speedup is "highly unlikely". krn should poison output buffers before each run, time on one stream, and label the route used, as `R/examples/working/620_dense_call_the_vendor_matmul_when_faster.py` does.
2. Tolerance. The code's fp32 tolerance is 1e-4, but a comment says 1e-2. krn should check against a float64 reference with its own bounds, such as `R/examples/working/210_numerics_sum_rows_with_explicit_accumulators.py` ((n - 1) 2^-24 times the sum of absolute values).

## 6 What to do first

Step 0: build a KB-style runner (fast_p, cold-cache timing, excessive-speedup flag) under M5 #bench-harness before any example reports speedup.

## Unverified

- Whether the 20 Level 4 problems were added after v1 (count arithmetic only; no changelog entry).
- Whether the harness trains or evaluates BatchNorm and Dropout.
- Input sizes of every problem (only problem 26 was read in detail).
- Whether krn's scan (440) takes a multiply operator for cumprod (90), and whether 515 and 520 accept the KernelBench row lengths.
- Whether 600 handles batch (problems 3, 10, 11), and whether the M4 Pro and RTX 5080 hold KernelBench's sizes.
- Whether krn's attention path (97) supports fp32 with head dimension 1024.
- The 1-15 ms H100 claim comes from the blog and was not re-measured.
- Whether L3 MLPs 1-3 use dropout or bias variants.
