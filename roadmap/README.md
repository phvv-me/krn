# krn roadmap

26 December 2026 · Experimental 0.0.2 working tree

Write short, fast kernels once in typed Python. Inspect what ran and override
one step without rewriting the kernel for each device.

**January's goal** (owner, December 22): the basic linear algebra operations and the LLM kernels run
extremely fast on every device we have.

**Direction** (owner, December 23): general, easy on any device, with levels of complexity and speed, and never
clunkier than TLX or CuTe. [Levels](compiler.md#levels) says what is missing.

**Now** (owner, December 26): "drop most things and dead code and focus on the bench examples with 7777", with less Python
boilerplate and more from other libraries. The lines are to fall from 154,785 to under 100,000. The functions of `krn.math` stay.

## How we will know

- **Fastest.** Win at least 80% of eligible GPU cases on the [7777 board](benchmark.md)'s seven devices ([rule 54](../CONTRIBUTING.md)).
  Every size counts. Report the rest by cause and confirm with replicated BEST intervals.
- **Shortest.** Count kernel and implementation tokens on the same correct versions.
  Report shortest, fastest and joint shares, complexity and source coverage.
  Vendor wrappers count as library entries.
- **Flexible.** Per family, count variants per body, controls, targets and vendor branches.
  Test an unseen research variation. Record refusals and porting edits.
- **Portable.** Across sizes on M4 Pro and RTX 5080, target ≤1.30× the fastest correct time
  on each with unchanged code. Report separately from wins. CPU checks correctness and replay.

## Where we are

There is no verified 7777 score. [January's screen](../docs/january-screen.md) of December 23 ran nine families
in f16 and f32 at three sizes, one source tree, one process a version, so medians and not BEST. Each entry is
the share of cells where krn is the fastest, and the fastest rival's time over krn's:

| Device | Dense operands, first pass | After the fixes | Attention over a compressed mask |
|---|---|---|---|
| M5 Ultra | 44% of 216, 0.92× | 66% of 216, 1.37× | 100% of 56, 6.57× |
| M4 Pro | 41% of 203, 1.00× | 55% of 203, 1.31× | 81% of 140, 2.62× |
| RTX 4090 | 55% of 198, 1.29× | 57% of 198, 1.31× | 70% of 168, 1.33× |
| RTX 5080 | 57% of 198, 1.28× | 58% of 198, 1.30× | 71% of 168, 1.57× |
| RTX 3090 | 67% of 196, 1.44× |  | 74% of 76, 1.45× |
| Thor | 63% of 204, 1.22× | 65% of 204, 1.24× | 100% of 21, 1.61× |

On NVIDIA about a quarter of the dense cells are ties within 1%, mostly products against cuBLAS.
krn leads in softmax and matrix products, and led 97 to 100% of the older rows of sparse products by 2 to 4×.

**Where the rest is lost**, by worth ([all of it](../docs/january-screen.md#left-to-do)):

| Cause | Measured |
|---|---|
| [Arrays past the cache](hardware.md#m5-matrix-units) on the M5 Ultra | Its memory stays at a third of its speed while the CPU idles. Up to 3.5× behind MLX at 100,000,000 values |
| Small calls on Apple | Of the calls a rival makes in under 10 us, krn wins 39 of 66 on the M5, 14 in the screen |
| Attention at 10,000 tokens | 1.2 to 1.3× behind torch on Thor. With projections 1.2 to 1.8× on the M5. Ahead elsewhere in f16: 448 to 533 us on the M5, MLX 652 |
| Masks with rows of many lengths | The M5, M4 Pro and Thor take [priced schedules](compiler.md#levels), 1.9× faster on the M5. The other cards keep their rules, up to 3.7× behind Triton in the screen |
| A call whose lengths are new, as each step of a decode | 0.58 ms of host time on the M4 Pro, 53 ms or more where rows are folded whole. No board cell shows it |
| Products in stacks, or with a long or short inner side, on Apple | 1.6 to 2.4× behind MLX on the M5, 1.8 to 2.9× on the M4 Pro |
| Matrix units with no printed product | R9700 (WMMA) 2 TFLOP/s, Arc (XMX) 0.44 |
| Dense `la.syrk` at large sizes | 6 to 95× slower than `torch.addmm` on the RTX 4090, from n=2048 with k=256 on. Found December 26, being repaired |
| Dense products on AMD and Intel | The tile is 16x16x8. A trial of 64x32x16 made products of 2048³ 3.4 to 5.9× faster on the R9700 and 15 to 20× on the Arc. Being repaired |
| AMD's instruction scheduler | On a kernel of 7,482 instructions it takes 60 s and spills 1,131 registers. Without it 1.7 s and none. Speed not timed yet |
| Arc | No bf16 (its driver), no integers under a byte, uploads wait for the queue, 8 us a further phase |

CUDA, Metal and CPU support routing and replay. [HIP and Level Zero](hardware.md) are
experimental: they run the suite, refuse by name what they lack and record no graphs.
krn, `mb` and every environment stay on Python 3.14 (owner, December 22).

**Flexibility** has a score since December 25: [`krn-contact`](approach.md#how-we-know-whether-it-gets-better) runs programs
that others wrote. Of 192 that krn had not met, 86% run right on an RTX 5080 and none gives a wrong value, at 66% of the best
speed of any tool. December 11 had 23%, 36 wrong runs and 13%.

## Open work, in order

| Work | State on December 26 | Done when |
|---|---|---|
| Now: a smaller krn | [103,341 lines](structure.md#trend) on December 26, from 154,785 that morning. All 58 folders pass on the RTX 5080, RTX 3090, R9700, Arc, Thor and M4 Pro with no wrong value in `krn-contact`. Old against new is being timed. | Under 100,000 lines and nothing is slower. |
| Now: structured matrices | [`la.Symmetric`](benchmark.md#the-structure-axis), `la.cholesky` and `la.solve_triangular` are in. Cholesky wins 24 of 32 cells against PyTorch, JAX, CuPy and MLX. It loses at n=1,000 on Thor and the RTX 3090, where `_factor` fills 8% of the card and waits for shared memory. | N:M and symmetric replace BSR 2 and BSR 8 on the board, and Cholesky wins at n=1,000. |
| Now: one profiler (owner, December 26: "improve and use our profiler for Python and CUPTI and general profiler") | `mb profile <command>` splits the wall-clock time by cause and names the kernels, the lines behind them, the idle gaps and what an NVIDIA kernel waits for (`--why`). First find: checking the IL took 17% of Cholesky's first call, now gone. | A question about speed starts with it, and each of [five real cases](approach.md#the-issues-in-our-way-of-working) stays a test. |
| 1. [One loop statement](structure.md#the-order-of-work) | Loops, shared elements and kernels of several steps mean what Python means. Four analyses still ask the same question. | One analysis is left, the lines fall, and unseen programs reach 95% right. |
| 2. One full [campaign](campaigns.md#the-loop) | Never run. The GH200 passes all 74 folders on December 26. The M5 Ultra has not run the work since December 25: another project uses it. | Every expected cell has a row, a refusal or a timeout. |
| 3. January's causes | The table above. | krn is the fastest in 80% of the cells of each device. |
| 4. [Levels](compiler.md#levels) | Rows, columns and loops are placed by each chip's measured numbers, and so is attention on the M5, M4 Pro and Thor. Attention on the other cards, products and SYRK still read card names. | No card is named in attention, products or SYRK, and the tile kernel keeps 80% of the call's speed on every device. |
| 5. [Board store](campaigns.md#the-board-store) | Writer, views, manifest and upload are written. The Hub refused the dataset: the token only reads. | Hosts write their own files, and krn.dev reads a tag. |
| 6. [What to drop](structure.md#who-uses-the-lines), then layers | Approved, except the functions of `krn.math`. Dropped on December 26. One import cycle still holds 551 of 728 modules. | The cycle only shrinks. |
| 7. [Kernel form](compiler.md#kernel-form) | Checkers at zero. An untyped signature still only warns. | Untyped signatures are refused. |
| 8. Rivals we lack | TLX compiles each folder's Triton file (59 of 63 pass on Thor) and has its own products and attention. We write it another kernel only where that could be the fastest (owner, December 24). The R9700 and the Arc have no rival, since every environment is built for CUDA. | A board round holds TLX rows. Torch's ROCm and XPU builds run on loki. |

Proposed, not started: torch tensors as kernel arguments
([kernel form](../docs/kernel-form.md)) and one select statement over traces
(`krn.trace()` answers one operation at a time).

**Waiting for the owner:** whether functions of `krn.math` that nothing uses may go too; the float16 allowance of
`L1_056`, where cuDNN on the RTX 3090 misses it in 14 of 32.5 million values, all near zero (off by up to 1.3e-4, allowed 1.0e-4);
a Hugging Face token that may write, for `pvalois/krn-leaderboard`.

## Trains

| Train | Accept when |
|---|---|
| T0 · Evidence | Repeated identical runs agree within measured noise. Failures and missing cases remain visible. |
| T1 · Calls and memory | Fresh and reused tensors pass, including strided tails. Enqueue, allocation, copies and device time are separate. |
| T2 · Control | An author can [inspect and pin](compiler.md) one decision. Unsupported choices explain the missing capability. |
| T3 · Composition | One source with masks and scores works on Apple and NVIDIA, including causal tails, empty rows and nonfinite inputs. |
| T4 · Portability | Ordinary Python vector and tile examples pass on each named device, HIP and Level Zero included. |
| T5 · Adoption | An outside researcher edits a variant, uses it from Torch and reproduces it from a clean installation. |

Every train gets a baseline, candidate, reversal of run order, held-out confirmation and
[measurement record](benchmark.md). A blocked device stays pending. Separate correctness,
a within-krn regression check and a competitive win. Do not close a train with a screen.

## Scope and upkeep

Use [50 families](../tests/bench/families.toml) as the working inventory. Generalize only
after a second workload needs the same primitive. [All 22 milestones](milestones.md) remain
in scope. [Numeric rules](01-language/math-semantics.md) and
[mixed operands](01-language/mixed-inputs.md) remain contracts.
[Vendor reports](../docs/upstream-bugs.md) and [studies](../docs/studies/) live with the
technical documentation.

[How we work](approach.md) says why errors kept coming, how progress is measured and what we do next.

Keep this directory below 200,000 bytes and update this page in place: state, not a diary.
