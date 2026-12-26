# January screen, December 23, 2026

The first pass of January's board over the devices we have. It directs work and proves nothing: every number is the
median of one process, and only BEST decides a cell. The [roadmap](../roadmap/README.md) names the causes.

- **What ran.** Nine families from [families.toml](../tests/bench/families.toml): matrix products, softmax, attention,
  attention with projections, normalization, reductions, activations, transposition and vector add. Each problem ran at
  100, 10,000 and 1,000,000 on its main axis, in f16 and f32.
- **krn.** One source tree, whose package digest starts with `7949ee0a417f`. The M5 Ultra's copy is `70e3d4e8e644`: it
  differs in two files of the AMD and Intel backends, which no Apple launch reads.
- **Rivals.** MLX 0.33.0 and torch 2.16.0 on Apple. Triton, Helion 1.6.5, torch and cuBLAS through nvmath 1.1.0 on
  NVIDIA. Left out: the versions that tune themselves for minutes (`torch_compile`, `triton_autotune`,
  `helion_autotune`) and sparse products, where krn led every older screen.
- **A cell** is a problem, size, type and layout that krn and a rival both computed correctly. The share is how often
  krn was the fastest. The factor is the geometric mean of the fastest rival's time over krn's. On NVIDIA about a quarter
  of the dense cells are ties within 1%, mostly products against cuBLAS, so a share moves by a few points between runs.
- **Partial.** The rivals' masked attention used up its 50 minutes on the RTX 3090 and Thor, so fewer cells count there.
  The R9700 and the Arc ran krn alone, with 392 and 342 correct rows. Every rival environment is built for CUDA, so these
  two have no cell yet.
- **Known faults.** The rivals on NVIDIA ran without krn's counter guard, so another process on the card would not have
  shown. MLX asks the M5's matrix cores for relaxed precision in f32. Its products miss the board's error bound in 18
  cells where krn passes, and its attention over 10,000 tokens reads as faster than the chip's f32 peak. Those cells
  have no MLX time. Torch's masked attention over 1,000,000 tokens took 84 of Thor's 122 GB and restarted the
  machine, so Thor's last rival sessions ran with torch bounded to half the memory. The harness now always does it.

| Family | M5 Ultra | M4 Pro | RTX 4090 | RTX 5080 | RTX 3090 | Thor |
|---|---|---|---|---|---|---|
| Matrix products | 73% of 56, 1.28× | 59% of 56, 1.23× | 58% of 50, 1.59× | 68% of 50, 1.60× | 59% of 49, 1.72× | 71% of 49, 1.54× |
| Softmax | 70% of 44, 1.50× | 70% of 44, 1.51× | 68% of 44, 1.82× | 73% of 44, 1.81× | 80% of 44, 2.04× | 70% of 44, 1.69× |
| Dense attention | 27% of 11, 0.58× | 0% of 10, 0.49× | 55% of 11, 0.99× | 45% of 11, 0.93× | 60% of 10, 1.01× | 40% of 10, 0.94× |
| Attention with projections | 13% of 8, 0.57× | 0% of 8, 0.56× | 13% of 8, 0.56× | 0% of 8, 0.55× | 13% of 8, 0.62× | 0% of 8, 0.34× |
| Normalization | 39% of 18, 0.80× | 50% of 6, 1.10× | 30% of 10, 0.86× | 30% of 10, 0.94× | 40% of 10, 0.99× | 50% of 18, 1.07× |
| Reductions | 29% of 17, 0.54× | 29% of 17, 0.78× | 46% of 13, 0.93× | 46% of 13, 0.86× | 77% of 13, 1.17× | 62% of 13, 0.91× |
| Activations | 12% of 52, 0.70× | 19% of 52, 0.84× | 58% of 52, 1.17× | 56% of 52, 1.17× | 75% of 52, 1.32× | 77% of 52, 1.16× |
| Transposition | 25% of 4, 0.47× | 25% of 4, 0.66× | 50% of 4, 1.06× | 50% of 4, 1.09× | 50% of 4, 1.22× | 50% of 4, 1.02× |
| Vector add | 0% of 6, 0.55× | 0% of 6, 0.49× | 17% of 6, 0.91× | 17% of 6, 0.85× | 83% of 6, 1.13× | 0% of 6, 0.62× |
| **All of the above** | **44% of 216, 0.92×** | **41% of 203, 1.00×** | **55% of 198, 1.29×** | **57% of 198, 1.28×** | **67% of 196, 1.44×** | **63% of 204, 1.22×** |
| Attention over a compressed mask | 100% of 56, 6.57× | 81% of 140, 2.62× | 29% of 168, 0.66× | 71% of 168, 1.58× | 74% of 76, 1.45× | 100% of 21, 1.60× |

## After the screen

What the screen showed was fixed over the next day, and krn's rows of the dense families were taken again on both Apple
machines, odin's cards and Thor. The M5 Ultra's were taken twice more: on the evening of December 23, with attention cut
by [prices](../roadmap/compiler.md#levels) from the device's own numbers, and that night, with wider reads where a thread
has the work for them and a price that counts heads one after another. Masks were taken again on odin's cards and Thor.
The rivals' rows are the screen's, and a cell not taken again keeps its first time.

| Family | M5 Ultra | M4 Pro | RTX 4090 | RTX 5080 | Thor |
|---|---|---|---|---|---|
| Matrix products | 73% → 73%, 1.28× → 1.38× | 59% → 59%, 1.23× → 1.28× | 58% → 60%, 1.59× → 1.59× | 68% → 60%, 1.60× → 1.59× | 71% → 78%, 1.54× → 1.54× |
| Softmax | 70% → 77%, 1.50× → 1.79× | 70% → 73%, 1.51× → 1.99× | 68% → 68%, 1.82× → 1.83× | 73% → 75%, 1.81× → 1.82× | 70%, 1.69× |
| Dense attention | 27% → 82%, 0.58× → 1.55× | 0% → 20%, 0.49× → 0.78× | 55% → 55%, 0.99× → 1.01× | 45% → 45%, 0.93× → 0.94× | 40% → 40%, 0.94× → 0.95× |
| Attention with projections | 13% → 38%, 0.57× → 0.86× | 0% → 13%, 0.56× → 0.78× | 13% → 13%, 0.56× → 0.56× | 0% → 0%, 0.55× → 0.55× | 0%, 0.34× |
| Normalization | 39% → 67%, 0.80× → 1.19× | 50% → 50%, 1.10× → 1.08× | 30% → 30%, 0.86× → 0.86× | 30% → 30%, 0.94× → 0.94× | 50% → 56%, 1.07× → 1.09× |
| Reductions | 29% → 100%, 0.54× → 1.98× | 29% → 47%, 0.78× → 1.23× | 46% → 77%, 0.93× → 1.18× | 46% → 77%, 0.86× → 1.12× | 62% → 62%, 0.91× → 1.10× |
| Activations | 12% → 48%, 0.70× → 1.17× | 19% → 54%, 0.84× → 1.30× | 58% → 56%, 1.17× → 1.17× | 56% → 60%, 1.17× → 1.17× | 77%, 1.16× |
| Transposition | 25% → 50%, 0.47× → 0.89× | 25% → 25%, 0.66× → 0.66× | 50% → 50%, 1.06× → 1.07× | 50% → 50%, 1.09× → 1.07× | 50%, 1.02× |
| Vector add | 0% → 0%, 0.55× → 0.65× | 0% → 50%, 0.49× → 0.86× | 17% → 17%, 0.91× → 0.92× | 17% → 17%, 0.85× → 0.86× | 0%, 0.62× |
| **All dense** | **44% → 66%, 0.92× → 1.37×** | **41% → 55%, 1.00× → 1.31×** | **55% → 57%, 1.29× → 1.31×** | **57% → 58%, 1.28× → 1.30×** | **63% → 65%, 1.22× → 1.24×** |
| Attention over a compressed mask | 100%, 6.57× | 81%, 2.62× | 29% → 70%, 0.66× → 1.33× | 71% → 71%, 1.58× → 1.57× | 100% → 100%, 1.60× → 1.61× |

## Left to do

By worth, with what was measured. None of it was tried unless a time says so.

- **Arrays past the cache on the M5 Ultra.** Its memory stays at a third of its speed (360 of 1,100 GB/s) while the CPU
  idles and threads read 1 to 4 neighbouring values. One CPU core that reads beside the GPU wakes it, and so do reads of 8
  or more. Every language meets that state, so these cells move between runs. In f32, rows cut into blocks of 65,536
  values took an instance normalization from 58 to 82 ms down to 26 to 29.
- **Small calls on Apple.** A repeated launch costs its host 1.8 us on the M4 Pro, 4.2 in the screen. Of the calls a rival
  makes in under 10 us, krn wins 39 of 66 on the M5 Ultra, 14 in the screen. What is left is the kernels' own time.
  Since then (December 24) lines of 10 to 250 values take a tile of at most 4 lines. The M4 Pro computes 10,000 softmaxes
  of 100 values in 20 us instead of 51, and the M5 Ultra in 5.8 instead of 12.8.
- **Short lines on AMD and Intel.** They take the same tiles, and neither card has timed them.
- **Large dense attention.** Over 10,000 tokens in f16, krn takes 448 to 533 us on the M5 Ultra and MLX 652. Thor takes
  1,726 to 1,813 and torch 1,421 there. In f32 the M5's 2,424 us against torch's 2,361 were Apple's graph:
  the call now takes krn's own tile and needs 1,884. With projections and a causal mask it is 1.4 to 1.8 times behind.
- **Masks whose rows differ in length.** The Apple machines and Thor cut them by price, 1.9 times faster than before over
  768 masks on the M5 Ultra. The RTX cards, the R9700 and the Arc still follow rules measured one card at a time.
- **One thread a line on AMD and Intel.** It made folds up to 4.7 times faster on Apple and 1.8 on NVIDIA. Not measured
  on the R9700 and the Arc.
- **Products of few rows by a matrix stored by column.** The RTX 4090 takes 61 us with 2 rows, and 37 with a narrower tile.
- **Vector add on Thor.** 1,000,000 values take 21.5 us in f16 and in f32, so the cost is per element. Torch takes 5.4
  and 9.2.
- **First calls over 10 seconds.** Attention over 1,000,000 tokens on every device, and masks of 100 tokens in f32 on the
  RTX 3090 and Thor.
- **f16 rivals.** Torch, Triton and Helion need f16 versions of the products and reductions, or krn has nothing to beat.

## Losses of 1.5× or more

What is left after the fixes. Layouts of one compressed problem are merged by geometric mean, and the screen's own time is
shown where it moved by more than 5%.

### Matrix products

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | L1_004_matrix_vector_matmul | m=100,k=100 | float32 | 8.9 | 7.9 | torch | 2.9 | 2.7× |
| M5 Ultra | L1_006_matmul_large_k | m=100,n=100 | float16 |  | 741 | mlx | 309 | 2.4× |
| M5 Ultra | L1_005_matrix_scalar | m=10000,n=10000 | float16 |  | 713 | mlx | 364 | 2.0× |
| M5 Ultra | L1_009_tall_skinny_matmul | m=10000,n=10000 | float16 | 431 | 401 | mlx | 214 | 1.9× |
| M5 Ultra | L1_012_matmul_with_diagonal | n=10000,m=10000 | float16 |  | 739 | mlx | 400 | 1.8× |
| M5 Ultra | L1_007_matmul_small_k | m=10000,n=10000 | float16 |  | 376 | mlx | 236 | 1.6× |
| M4 Pro | L1_003_batched_matmul | batch=100,m=100,k=100,n=100 | float16 |  | 226 | mlx | 79.8 | 2.8× |
| M4 Pro | L1_011_4d_tensor_matrix_matmul | b=100,i=100,j=100,l=100,k=100 | float16 |  | 14,645 | mlx | 5,192 | 2.8× |
| M4 Pro | L1_009_tall_skinny_matmul | m=10000,n=10000 | float16 |  | 3,303 | mlx | 1,220 | 2.7× |
| M4 Pro | L1_003_batched_matmul | batch=100,m=100,k=100,n=100 | float32 |  | 230 | torch | 85.7 | 2.7× |
| M4 Pro | L1_011_4d_tensor_matrix_matmul | b=100,i=100,j=100,l=100,k=100 | float32 |  | 14,894 | mlx | 6,242 | 2.4× |
| M4 Pro | L1_004_matrix_vector_matmul | m=100,k=100 | float32 |  | 8.8 | torch | 3.9 | 2.2× |
| M4 Pro | L1_005_matrix_scalar | m=10000,n=10000 | float16 |  | 3,041 | mlx | 1,705 | 1.8× |

### Softmax

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | L1_024_log_softmax | batch=100,dim=100 | float32 | 9.9 | 4.8 | torch | 2.7 | 1.8× |
| M5 Ultra | L1_024_log_softmax | batch=100,dim=100 | float16 | 10.2 | 4.9 | torch | 2.8 | 1.7× |
| M4 Pro | L1_024_log_softmax | batch=100,dim=100 | float16 | 14.6 | 6.2 | torch | 2.4 | 2.6× |
| M4 Pro | L1_024_log_softmax | batch=100,dim=100 | float32 | 13.7 | 6.3 | torch | 2.7 | 2.4× |
| M4 Pro | L1_023_softmax | batch=100,dim=100 | float16 | 9.8 | 4.2 | torch | 2.4 | 1.8× |
| M4 Pro | L1_023_softmax | batch=100,dim=100 | float32 | 9.8 | 4.2 | torch | 2.4 | 1.7× |
| RTX 4090 | L1_024_log_softmax | batch=100,dim=100 | float32 |  | 7.3 | torch | 3.1 | 2.4× |
| RTX 4090 | L1_024_log_softmax | batch=100,dim=100 | float16 |  | 7.1 | torch | 3.1 | 2.3× |
| RTX 4090 | L1_023_softmax | batch=100,dim=100 | float16 |  | 5.1 | torch | 3.0 | 1.7× |
| RTX 4090 | L1_023_softmax | batch=100,dim=100 | float32 |  | 5.1 | torch | 3.0 | 1.7× |
| RTX 5080 | L1_024_log_softmax | batch=100,dim=100 | float32 |  | 7.4 | torch | 3.1 | 2.4× |
| RTX 5080 | L1_024_log_softmax | batch=100,dim=100 | float16 |  | 7.2 | torch | 3.0 | 2.4× |
| RTX 5080 | L1_023_softmax | batch=100,dim=100 | float16 |  | 5.1 | torch | 3.0 | 1.7× |
| RTX 5080 | L1_023_softmax | batch=100,dim=100 | float32 |  | 5.0 | torch | 3.0 | 1.7× |
| RTX 5080 | exp_log | width=10000 | float16 |  | 4.6 | torch | 2.7 | 1.7× |
| RTX 3090 | L1_024_log_softmax | batch=100,dim=100 | float32 |  | 20.4 | torch | 8.1 | 2.5× |
| RTX 3090 | L1_024_log_softmax | batch=100,dim=100 | float16 |  | 21.4 | torch | 8.9 | 2.4× |
| RTX 3090 | L1_023_softmax | batch=100,dim=100 | float32 |  | 13.6 | torch | 8.6 | 1.6× |
| RTX 3090 | exp_log | width=10000 | float32 |  | 11.4 | torch | 7.3 | 1.6× |
| Thor | L1_024_log_softmax | batch=100,dim=100 | float32 |  | 12.2 | torch | 5.6 | 2.2× |
| Thor | L1_024_log_softmax | batch=100,dim=100 | float16 |  | 12.1 | torch | 5.8 | 2.1× |
| Thor | exp_log | width=10000 | float16 |  | 15.1 | torch | 7.4 | 2.0× |
| Thor | exp_log | width=10000 | float32 |  | 13.7 | torch | 9.0 | 1.5× |
| Thor | L1_023_softmax | batch=100,dim=100 | float16 |  | 8.5 | torch | 5.6 | 1.5× |

### Dense attention

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | flash_decode | keys=1000000 | float32 | 1,120 | 1,998 | mlx | 1,274 | 1.6× |
| M4 Pro | flash_prefill | queries=100,keys=100 | float32 | 24.9 | 23.4 | torch | 11.6 | 2.0× |
| M4 Pro | flash_decode | keys=100 | float32 | 17.2 | 8.1 | torch | 4.7 | 1.7× |
| M4 Pro | flash_decode | keys=10000 | float16 | 32.4 | 28.6 | torch | 16.8 | 1.7× |
| RTX 4090 | flash_prefill | queries=10000,keys=10000 | float16 |  | 1,555 | torch | 555 | 2.8× |
| RTX 5080 | flash_prefill | queries=10000,keys=10000 | float16 |  | 1,517 | torch | 506 | 3.0× |
| RTX 3090 | flash_prefill | queries=10000,keys=10000 | float16 |  | 3,321 | torch | 809 | 4.1× |
| Thor | flash_prefill | queries=10000,keys=10000 | float16 |  | 11,554 | torch | 1,421 | 8.1× |
| Thor | flash_prefill | queries=10000,keys=10000 | float32 |  | 23,623 | torch | 10,414 | 2.3× |

### Attention with projections

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | projected_causal_prefill | tokens=10000 | float32 |  | 59,868 | torch | 32,916 | 1.8× |
| M4 Pro | projected_prefill | tokens=10000 | float32 |  | 897,687 | mlx | 271,945 | 3.3× |
| M4 Pro | projected_causal_prefill | tokens=10000 | float32 |  | 327,114 | mlx | 171,149 | 1.9× |
| RTX 4090 | projected_prefill | tokens=10000 | float16 |  | 47,348 | torch | 7,290 | 6.5× |
| RTX 4090 | projected_causal_prefill | tokens=10000 | float16 |  | 25,981 | torch | 4,858 | 5.3× |
| RTX 4090 | projected_causal_prefill | tokens=10000 | float32 |  | 40,814 | torch | 23,805 | 1.7× |
| RTX 5080 | projected_prefill | tokens=10000 | float16 |  | 67,055 | torch | 11,184 | 6.0× |
| RTX 5080 | projected_causal_prefill | tokens=10000 | float16 |  | 36,604 | torch | 7,227 | 5.1× |
| RTX 5080 | projected_causal_prefill | tokens=10000 | float32 |  | 72,701 | torch | 33,781 | 2.2× |
| RTX 3090 | projected_causal_prefill | tokens=10000 | float16 |  | 56,224 | torch | 11,491 | 4.9× |
| RTX 3090 | projected_prefill | tokens=10000 | float16 |  | 51,929 | torch | 17,052 | 3.0× |
| Thor | projected_causal_prefill | tokens=10000 | float16 |  | 276,440 | torch | 13,042 | 21.2× |
| Thor | projected_prefill | tokens=10000 | float16 |  | 202,358 | torch | 22,591 | 9.0× |
| Thor | projected_causal_prefill | tokens=10000 | float32 |  | 379,279 | torch | 139,541 | 2.7× |
| Thor | projected_causal_prefill | tokens=100 | float16 |  | 267 | torch | 117 | 2.3× |
| Thor | projected_prefill | tokens=100 | float16 |  | 262 | torch | 123 | 2.1× |
| Thor | projected_prefill | tokens=10000 | float32 |  | 373,468 | torch | 221,224 | 1.7× |

### Normalization

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | L1_034_instance_norm | batch=100 | float32 | 50,825 | 78,485 | torch | 18,259 | 4.3× |
| RTX 4090 | L1_039_l2_norm | batch=100 | float16 |  | 47.0 | torch | 19.1 | 2.5× |
| RTX 4090 | L1_038_l1_norm | batch=100 | float16 |  | 44.1 | torch | 25.1 | 1.8× |
| RTX 4090 | L1_039_l2_norm | batch=100 | float32 |  | 34.9 | torch | 23.2 | 1.5× |
| RTX 5080 | L1_039_l2_norm | batch=100 | float16 |  | 57.4 | torch | 25.0 | 2.3× |
| RTX 5080 | L1_038_l1_norm | batch=100 | float16 |  | 53.7 | torch | 30.9 | 1.7× |

### Reductions

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M4 Pro | L1_053_min_reduction_over_a_dimension | batch=100,dim1=100,dim2=100 | float32 | 26.9 | 23.1 | torch | 8.8 | 2.6× |
| M4 Pro | L1_049_max_reduction_over_a_dimension | batch=100,dim1=100,dim2=100 | float32 | 26.9 | 22.0 | torch | 8.9 | 2.5× |
| M4 Pro | L1_047_sum_over_a_dimension | batch=100,dim1=100,dim2=100 | float16 | 20.1 | 13.6 | torch | 6.7 | 2.0× |
| M4 Pro | L1_048_mean_reduction | batch=100,dim1=100,dim2=100 | float32 | 21.0 | 13.7 | torch | 8.8 | 1.6× |
| M4 Pro | L1_047_sum_over_a_dimension | batch=100,dim1=100,dim2=100 | float32 | 21.1 | 13.6 | torch | 8.7 | 1.6× |
| M4 Pro | GM_05_reduction | n=1000000 | float16 | 11.0 | 10.3 | torch | 6.8 | 1.5× |
| RTX 4090 | L1_047_sum_over_a_dimension | batch=100,dim1=100,dim2=100 | float16 | 10.1 | 5.8 | torch | 3.6 | 1.6× |
| RTX 5080 | L1_049_max_reduction_over_a_dimension | batch=100,dim1=100,dim2=100 | float32 | 8.9 | 4.9 | torch | 3.2 | 1.5× |
| RTX 5080 | L1_053_min_reduction_over_a_dimension | batch=100,dim1=100,dim2=100 | float32 | 8.9 | 4.9 | torch | 3.2 | 1.5× |
| RTX 3090 | L1_047_sum_over_a_dimension | batch=100,dim1=100,dim2=100 | float16 |  | 12.7 | torch | 8.3 | 1.5× |
| Thor | L1_047_sum_over_a_dimension | batch=100,dim1=100,dim2=100 | float16 | 17.5 | 10.4 | torch | 5.6 | 1.9× |

### Activations

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | L1_026_gelu | batch=100,dim=100 | float32 | 7.2 | 6.4 | torch | 2.0 | 3.1× |
| M5 Ultra | L1_026_gelu | batch=100,dim=100 | float16 |  | 5.3 | torch | 2.0 | 2.7× |
| M4 Pro | L1_026_gelu | batch=100,dim=100 | float32 |  | 5.1 | torch | 2.4 | 2.2× |
| M4 Pro | L1_026_gelu | batch=100,dim=100 | float16 | 4.7 | 4.3 | torch | 2.3 | 1.8× |

### Transposition

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | GM_07_transpose | m=100,n=100 | float32 | 11.6 | 3.8 | torch | 2.5 | 1.5× |
| M4 Pro | GM_07_transpose | m=100,n=100 | float32 |  | 7.3 | torch | 3.2 | 2.3× |
| M4 Pro | GM_07_transpose | m=100,n=100 | float16 |  | 6.9 | torch | 3.4 | 2.0× |

### Vector add

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M5 Ultra | GM_01_vector_add | n=10000 | float32 | 3.5 | 2.6 | torch | 1.6 | 1.6× |
| M5 Ultra | GM_01_vector_add | n=100 | float16 | 3.6 | 2.7 | torch | 1.6 | 1.6× |
| M5 Ultra | GM_01_vector_add | n=1000000 | float32 | 7.7 | 10.3 | torch | 6.6 | 1.6× |
| M5 Ultra | GM_01_vector_add | n=100 | float32 | 3.5 | 2.8 | torch | 1.8 | 1.5× |
| M5 Ultra | GM_01_vector_add | n=10000 | float16 | 3.6 | 2.5 | torch | 1.7 | 1.5× |
| M4 Pro | GM_01_vector_add | n=1000000 | float16 |  | 34.0 | torch | 15.0 | 2.3× |
| Thor | GM_01_vector_add | n=1000000 | float16 |  | 21.5 | torch | 5.4 | 4.0× |
| Thor | GM_01_vector_add | n=1000000 | float32 |  | 21.5 | torch | 9.2 | 2.3× |

### Attention over a compressed mask

| Device | Problem | Size | Type | In the screen, us | Now, us | Rival | Rival, us | Behind |
|---|---|---|---|---|---|---|---|---|
| M4 Pro | S5_attn_window | n=100 | float16 |  | 701 | mlx | 292 | 2.3× |
| M4 Pro | S5_attn_ragged | n=10000 | float32 |  | 86,634 | mlx | 56,189 | 1.6× |
| M4 Pro | S5_attn_ragged | n=10000 | float16 |  | 86,413 | mlx | 60,190 | 1.5× |
| RTX 4090 | S5_attn_window_irregular | n=10000 | float16 |  | 6,791 | triton | 1,845 | 3.7× |
| RTX 4090 | S5_attn_window_ragged | n=10000 | float16 |  | 5,255 | triton | 1,814 | 3.0× |
| RTX 4090 | S5_attn_window_irregular | n=10000 | float32 |  | 5,430 | triton | 1,851 | 2.6× |
| RTX 4090 | S5_attn_window_ragged | n=10000 | float32 |  | 3,795 | triton | 1,892 | 2.2× |
| RTX 4090 | S5_attn_irregular | n=10000 | float16 |  | 6,802 | triton | 4,367 | 1.9× |
| RTX 5080 | S5_attn_window_irregular | n=10000 | float32 |  | 6,530 | triton | 3,001 | 2.0× |
| RTX 5080 | S5_attn_window_irregular | n=10000 | float16 |  | 4,834 | triton | 2,660 | 1.8× |
| RTX 5080 | S5_attn_window_ragged | n=10000 | float32 |  | 4,363 | triton | 3,005 | 1.6× |
| RTX 5080 | S5_attn_window_ragged | n=10000 | float16 |  | 3,665 | triton | 2,577 | 1.5× |

## Rows by outcome

A rival's unsupported rows are types its folder declares no version for. In f16 that leaves 14 of the 16 matrix products
against cuBLAS alone on NVIDIA and MLX alone on Apple, the activations on NVIDIA against torch alone, and five of the
seven reductions with no rival there. nvmath's 96 come from a first session in an environment without cuBLAS. A row over
capacity would not fit the device's memory.

| Device | Version | Correct | Loose | Failed | Unsupported | Over capacity or skipped | Timed out |
|---|---|---|---|---|---|---|---|
| M5 Ultra | krn | 550 | 0 | 0 | 0 | 130 | 13 |
| M5 Ultra | mlx | 194 | 2 | 222 | 27 | 123 | 2 |
| M5 Ultra | torch | 186 | 0 | 9 | 66 | 355 | 2 |
| M4 Pro | krn | 466 | 0 | 0 | 0 | 262 | 2 |
| M4 Pro | mlx | 293 | 2 | 5 | 24 | 196 | 21 |
| M4 Pro | torch | 173 | 0 | 8 | 63 | 343 | 2 |
| RTX 4090 | helion | 78 | 2 | 3 | 105 | 64 | 0 |
| RTX 4090 | krn | 460 | 2 | 0 | 0 | 226 | 2 |
| RTX 4090 | nvmath | 46 | 2 | 0 | 96 | 48 | 0 |
| RTX 4090 | torch | 314 | 2 | 30 | 66 | 192 | 2 |
| RTX 4090 | triton | 261 | 3 | 1 | 99 | 150 | 2 |
| RTX 5080 | helion | 78 | 2 | 3 | 105 | 64 | 0 |
| RTX 5080 | krn | 460 | 2 | 0 | 0 | 226 | 2 |
| RTX 5080 | nvmath | 46 | 2 | 0 | 96 | 48 | 0 |
| RTX 5080 | torch | 314 | 2 | 30 | 66 | 192 | 2 |
| RTX 5080 | triton | 261 | 3 | 1 | 99 | 150 | 2 |
| RTX 3090 | helion | 77 | 2 | 3 | 102 | 62 | 0 |
| RTX 3090 | krn | 453 | 2 | 0 | 0 | 226 | 9 |
| RTX 3090 | nvmath | 45 | 2 | 1 | 0 | 48 | 0 |
| RTX 3090 | torch | 243 | 2 | 16 | 63 | 134 | 2 |
| RTX 3090 | triton | 175 | 3 | 1 | 96 | 92 | 2 |
| Thor | helion | 77 | 2 | 3 | 102 | 59 | 3 |
| Thor | krn | 359 | 2 | 0 | 0 | 128 | 9 |
| Thor | nvmath | 45 | 2 | 1 | 96 | 48 | 0 |
| Thor | torch | 247 | 2 | 16 | 63 | 94 | 8 |
| Thor | triton | 158 | 3 | 1 | 96 | 61 | 22 |

## Run it again

One session at a time on each machine, from a copy of the tree that nobody edits. The `gpu` mark belongs to krn's
versions only. The rivals run in the `bench` environment (`torch,triton,helion`, then `nvmath`) and in `bench-metal`
on Apple (`mlx,torch`), without it:

```sh
python tests/bench/run.py --family softmax --problem-seconds 3000 --bench-resume --bench-json=<rows>/ \
    --bench-session=<campaign>:krn:1:0 --bench-languages=krn \
    -m "(float16 or float32) and (size_100 or size_10000 or size_1000000) and gpu"
```

Back home [store.py](../tests/bench/store.py) writes the sessions as Parquet in the layout of the
[board store](../roadmap/campaigns.md#the-board-store), and the views of [store.sql](../tests/bench/store.sql) rank them:

```sh
python -m tests.bench.store <rows> <store> --train T0
```

```python
board = duckdb.connect()
board.execute("SET VARIABLE store = '<store>'")
board.execute(Path("tests/bench/store.sql").read_text())
board.sql("FROM standings ORDER BY ALL").show(max_rows=100)
```
