## [~] krn.nn layers {#neural-fusions}
Gate: Reuse existing normalization, rotary, linear, attention and MoE tasks; add bounded compositions under krn.nn without a model framework or a mandatory PyTorch dependency.

### [ ] Layer inventory {#nn-source-contract .research}
Depends: #serve-version-seal

### [ ] Activation variants {#nn-activation-variants}
Depends: #math-oracles #callable-effects #serve-linear-layers #nn-source-contract

### [ ] Residual normalization {#nn-residual-norm}
Depends: #return-structure #serve-normalization #nn-source-contract

### [ ] GEMM epilogues {#nn-gemm-epilogue}
Depends: #callable-cases #la-basic-gemm #nn-activation-variants

### [ ] Embedding gather {#nn-embedding-gather}
Depends: #return-allocation #nn-source-contract

### [ ] Loss kernels {#nn-losses}

#### [ ] Loss edge cases {#nn-loss-policy .contract}
Depends: #num-softmax-nonfinite #nn-source-contract

#### [ ] Cross entropy {#nn-cross-entropy}
Depends: #reduce-native #nn-loss-policy

#### [ ] Linear cross entropy {#nn-linear-cross-entropy}
Depends: #tune-correctness #la-basic-gemm #nn-cross-entropy

**Do.** Owner, 2026-12-07: turn the leaderboard's cross entropy into cut cross entropy (Wijmans et al., "Cut Your
Losses in Large-Vocabulary Language Models", ICLR 2025, arXiv 2411.09009; code at apple-aiml-research/ml-cross-entropy),
generalizing the function so the board measures the general case and not only the usual one. Row i's loss is
logsumexp over j of C_j · E_i minus C_{x_i} · E_i, from embeddings E (N by D), a classifier C (V by D) and labels x;
L1_095's logits are the case where the product is already taken. The paper's forward fuses the product with an online
log-sum-exp over vocabulary blocks in on-chip memory, so the N by V logits never reach global memory; its backward
recomputes the product, skips blocks whose softmax stays below 2**-12 and orders the vocabulary by mean logit. A new
problem beside L1_095 (which stays): E and C in the board's types, integer labels with an ignore index, sizes from
language-model heads (thousands of tokens, D from 2,048 to 4,096, V from 32,000 to 256,000) with one axis on the
decades, the float64 reference chunked over rows, and as competitors torch (materialized logits and
`F.cross_entropy`), torch_compile, cut_cross_entropy's Triton kernel, Liger's fused linear cross entropy, JAX and MLX.
In krn it is `@` followed by the row statistic, one family kernel whose product route is chosen per device. The
backward is #nn-loss-gradients. **Check.** The folder runs every language on the GH200, the RTX 5080 and the M4 Pro,
each row correct or a named refusal; krn's peak device memory shows no N by V buffer; krn holds its cells by the 1.43
rule. **State, December 7.** `tests/bench/linear_cross_entropy`, staged as `tests/hardware/linear-cross-entropy.diff`:
Llama 3.2 1B's head (D 2,048, V 128,256) with tokens on the decades, labels drawn as floor(u V) from a uniform u since
kbench draws no integer range, versions in krn, numpy, torch (logits taken in float32), torch_compile,
cut_cross_entropy (impl cce) and Liger. krn's version takes the product a chunk of at most 2**28 logits at a time
through `lib.matmul` into a buffer of the operands' type, then reads the logits once in float32: a block keeps a
running maximum and sum of exponentials over a piece of a row, and a block a row folds the pieces and takes off its
class's logit. Its memory is bounded at any token count; a host slice view would spare it holding the embeddings as
row chunks. Its first row statistic, `items` over a `logits[row, :]` tile, ran each line in one thread (16.5 ms at one
token on the GH200 against torch's 0.39), and the compiler's mapping of a wide tile in an `items` loop is the open
fix; `la.log_softmax` then held 9 of the 12 GPU cells and the one pass holds 10 (docs/leaderboard-bugs.md, December
7). GH200, bfloat16 at 1, 100, 10,000 and 100,000 tokens: krn 0.286, 0.297, 9.31 and 92.1 ms, torch_compile 0.188,
0.256 and 8.785, Liger 91.1 where torch runs out of memory and torch_compile passes 600 s. The lost cells were the half
types at one token (1.51 times): cuBLASLt takes 0.26 to 0.28 ms for 1 to 16 tokens in either shape, half the rate of
reading the classifier. On the M4 Pro's GPU, with MPSGraph reading the transposed classifier
(`tests/hardware/mpsgraph-transposed.diff`), krn holds all six cells against torch on MPS and is faster in five (0.84
to 1.01 times). Grace and the M4 Pro's CPU lose to NumPy's BLAS at one token. Fused like the paper, the product and
the row statistic would read the classifier once and never write N by V; a first fused kernel for few tokens, a warp
a class with two-byte loads, read at a third of MPS's rate on the M4 Pro and was not adopted, so the fused version
waits on wide loads and on rows sharing each classifier row. Its warp-a-class loop, which starts at the warp's index
with the warp's reduce inside, is accepted since `tests/hardware/warp-index-loops.diff` (the collectives check refused
it before), and `lib.cross_entropy` runs the folder's one pass in every float type (`cross-entropy-rows.diff`; 18.5 to
0.34 ms at one row of float32 on the M4 Pro's GPU). A bfloat16 product into float32 stays on krn's body on the Mac:
MPSGraph widening both operands was exact but slower from 1 to 256 tokens and 8% faster only at 1,024
(docs/leaderboard-bugs.md). One token now skips the product on every device: `head` gives each class a warp, four
consecutive columns a lane, 16 classes and 128 threads a block (the whole GH200's best in
`tests/hardware/fused_head.py`), and keeps each block's maximum and sum of exponentials; `head_loss` folds them and
takes the class's logit as the dot of its row and the embedding. That took 0.2074 ms in bfloat16 against the product
and pass's 0.286. Its four 2-byte loads a lane bound it (`tests/hardware/head_words.py`: one 8-byte load, 0.170 ms),
and the vector-runs pass (`tests/hardware/vector-runs.diff`) reads a thread's run of consecutive loads as one vector
where one check before the loop around the runs finds them aligned (a check inside the loop made it slower, 0.241).
The GH200 then takes 0.1528, 0.1531 and 0.2857 ms in bfloat16, float16 and float32 against torch_compile's 0.1478,
0.1475 and 0.3016, so krn holds the one-token cells and is fastest in float32. JAX and MLX are written. JAX takes
0.161 ms at one token in bfloat16, its float16 at 100,000 tokens fails in XLA's autotuner (17 configurations of 47.8
GiB each), and its float32 product now runs at `Precision.HIGHEST` (the first rows were TF32). On the M4 Pro krn holds
one token (2.29 against 2.21 ms) and loses 100 tokens to MLX (17.7 against 11.9 ms in bfloat16, up to 1.89 times in
float32). The product is the whole gap: `peaks` and `losses` take under 1.3 ms. Pinned, krn's own product takes 17.7,
17.0 and 18.4 ms in bfloat16, float16 and float32, against 20.1 for MPSGraph, 20.2 and 24.3 for MPS, and 11.4, 11.4 and
12.6 for MLX. krn's own gap was the classifier's layout: the folder multiplies by `w.T`, and Apple's stage of a
transposed right operand was filled one scalar load an element, 24 to 29 percent slower than the stored form at every
size, where MLX times the two alike. `tests/hardware/transposed-stage.diff` stores that stage as memory holds the
operand and reads its blocks transposed, so krn's own body now takes 13.97, 13.92 and 15.08 ms against MLX's 11.37,
11.37 and 12.56 (1.23, 1.22 and 1.20 times, inside the rule). The cells are still lost on the board, since the
library's contest stops after a body that holds the device past 20 ms and the vendor's 19.9 to 23.9 ms sits on that
line, so krn's faster body is never timed (1.75 to 1.91 times MLX). What is left is the contest reaching a later body
past the cut at a bounded cost ([#board-campaigns](../05-profiling/board-campaigns.md) lists the ways). Softcap, an
ignore index and a bias are the generalizations left.

#### [ ] Fused loss gradients {#nn-loss-gradients}
Depends: #nn-linear-cross-entropy #nn-vjp-checks

### [~] Training boundary {#nn-training}

#### [x] Training scope {#nn-training-scope .contract}
Depends: #nn-source-contract

#### [ ] Gradient checks {#nn-vjp-checks}
Depends: #return-structure #async-drain-ownership #nn-training-scope

#### [ ] Framework adapters {#nn-framework-adapters}
Depends: #framework-memory #nn-vjp-checks

### [ ] Optional extensions {#nn-extensions}

#### [ ] Spatial layers {#nn-conv-pooling .research}
Depends: #nn-source-contract

#### [ ] Post-training losses {#nn-posttraining-losses .research}
Depends: #nn-loss-gradients

#### [ ] Hub integration {#nn-hub-boundary .research}
Depends: #release-cpu #release-gpu #nn-source-contract

### [ ] Fusion evidence {#nn-fusion-evidence .verify}
Depends: #bench-workload #nn-residual-norm #nn-gemm-epilogue #nn-linear-cross-entropy

### [ ] Layer guide {#nn-guide .verify}
Depends: #nn-fusion-evidence

### [ ] Layer normalization {#lesson-4-focused-4}
Depends: #num-zero #acc-family-contract #perf-reductions

### [ ] Pinned source map {#serve-version-seal .research}
