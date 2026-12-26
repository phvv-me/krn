# Bugs the leaderboard found

Ones of December 20, 2026 and later, with what is still open. The lake keeps the older ones (`evidence/archive-1225/docs-before.tar.gz`).

## A chain of products summed every term into one accumulator, and a named refusal failed its cell, read on December 20

| Reproduction | Finding and disposition |
| --- | --- |
| The leaderboard check (`--bench-disable`, `-m size_100`, krn's rows) on the Mac, the RTX 5080, 4090 and 3090, the Radeon R9700 and the Battlemage. | 189 cells failed on the Radeon and 225 on the Battlemage, every one a refusal by name (`TargetError`, `NoCandidate`): a math function with no native row, a kernel that can raise, a bf16 value, a bf16 product, graph replay. `tests/bench/leaderboard.toml` now lists them by a phrase of the message under `[refused]`, a device at a time, and `tests/bench/conftest.py` records a listed refusal as the cell's `unsupported` row with krn's reason. A refusal no phrase names still fails its cell, so a kernel krn stops taking on a device is seen. Each phrase is a debt, not support. Ten folders still convert a narrower refusal of their own in `_krn.py`. |
| The same check twice on one device. | A session with no `--bench-seed` and no campaign draws its inputs from `os.urandom` (`kbench/plugin.py`), so a cell at the edge of its tolerance passes or fails by the draw: L1_058 at batch 100 failed once in 13 Mac sessions (float16, CPU place) and in two of four Battlemage sessions (float32, "max abs error 0.000297 is outside rtol 0.001, atol 0.0001"). Repeats on one draw are bit-identical (25 rounds on the Mac, 8 on the Battlemage). A check that names `--bench-seed` can be repeated. |
| A check of the convolution at batch 100 in float32, on two draws on each device: the absolute tolerance L1_058 needs beside `rtol`. | krn's own kernel needed 9.45e-5 and 7.39e-5 on two draws on the Radeon, the Battlemage and the CPU places, against the folder's 1e-4; cuDNN needed 1.2e-5 to 1.5e-5 and MPSGraph 5.1e-5. Each output sums 3,360 products, and `total += weights @ x[...]` added every term of every product to the one accumulator in k order (`_fold` and `_scalar_products` of the matrix pass), so the error grew with the count of terms. |
| The same with each product summed from zero and added to the accumulator after its k loop, as the kernel reads; the two trees in turn, twice, batch 16. | 1.28e-5 against 6.97e-5 needed, 6.6e-5 against 2.51e-4 at the largest, on the Radeon, the Battlemage and both CPU places; at batch 100 the Mac's CPU place needs 1.84e-5 and 1.86e-5. Times: Radeon 0.0307 against 0.0310 s, Battlemage 0.0395 against 0.0391 s, avx2 0.219 against 0.209 s, neon 0.57 against 0.84 s. The RTX 3090's own kernel (64 scalars a thread, pinned with `dispatch.mode` `ours`) took 0.238 against 0.134 s that way, so a thread whose scalars do not fit its registers twice keeps the one chain. A pinned or canonical reduction order keeps it too: a test that the sums are bit-identical across tilings failed with every product summed apart, since the bits then follow how the kernel tiles k. Built into the matrix pass. |
| L1_058 in bfloat16 at batch 100 on the NVIDIA cards (the cell of December 8 above). | One output of 72,576,000 is outside float32's `atol` on the RTX 5080 (needs 1.39e-4; cuDNN's matrix unit sums a half type's products below float32). The folder states `[tolerance.bfloat16] atol = 0.00078125`, float32's widened as bfloat16's `rtol` is (owner, December 20, over plans that sum in float32, 3.43 times slower at the median). |

## A whole check on the Mac holds 62 GB of Metal buffers, read on December 20

| Reproduction | Finding and disposition |
| --- | --- |
| The leaderboard check (`--bench-disable`, `-m size_100`, krn's rows, seed 20261220) on the M4 Pro (24 GB), reading `footprint -p <pid>` each minute. | The process holds 0.1 GB of `IOAccelerator (graphics)` memory until `L1_convolution`, 39 GB when that folder ends (43 GB when it runs alone) and 62 GB from 43% to the end, against 3 GB of Python heap; swap grows to 48 GB and the disk loses 42 GB until the process exits. One session alone passes (exit 0, the same rows as before). Two at once exhaust the swap and macOS kills both (`memorystatus: killing python3.14 due to low-swap`, exit 247), which is how it was found. The RTX and Radeon sessions hold 7 to 16 GB resident on the host. Who keeps the buffers (krn's stream, the harness's inputs, or a cached reference of another row) is not measured. Open: run one check session on the Mac at a time until it is. |

## Torch's attention ran on the NVIDIA card and stood under the AMD and Intel ones, read on December 24

`flash_attention/_torch.py` and `attention_block/_torch.py` took any GPU that is not Apple's for `cuda`, and the harness
checked only that the work ran on a GPU. On loki, which holds an RTX 3090, an R9700 and an Arc B70, 40 rows of the
January screen hold the RTX 3090's times under the other two cards: `flash_decode` over 1,000,000 f32 keys took 168.4,
168.4 and 168.3 ms. Both versions now name the place's own device or are skipped (`kbench.tensors.torch_device`). The
harness reads the vendor of the card a torch tensor lives on, and a run on another vendor's card is a failed row. The 40
rows are marked so. They had given the two cards, both scored, 14 cells each against a rival that never ran there. Without
them neither card has a cell, since every rival in our environments is built for CUDA.

## Thor runs too many long rows at once, read on December 24

`L1_034_instance_norm` in f16 went from 34 to 52 ms on Thor between two trees of December 23. The plan is the same in
both: a row of 262,144 values is one block of 128 threads that walks it three times. The newer program needs 80
registers a thread where the older one needed 128, so 120 rows run at once and not 80, and the cache keeps less of each
row between two walks. The time follows the rows at once: 57 ms with 120, 38 with 80, and 30 with the 60 that blocks of
512 threads leave. In f32 such blocks take 64 ms against 120, and torch 89. Open: `ChunkPass` should pick the wider
block itself ([compiler, Levels](../roadmap/compiler.md#levels), item 6). Until then a call can name it,
`launch=krn.Blocks(-(-rows // 512), threads=512)`.

## TLX's long half sums passed or failed by the draw, read on December 24

`L1_004_matrix_vector_matmul` in f16 over 2²⁰ values failed two TLX sessions of four, before and after that day's edits.
An unnamed session draws new inputs. A sum of a million signed products sometimes lands near zero, where the check allows
an error of 1e-4. The tensor cores round each step toward zero ([row N8](upstream-bugs.md)), so the error grows with the
length of a chain. The TLX version added 8,192 values a chain, or all of a shorter sum. Sums for a result of up to 16
columns now take chains of 512, in steps of 64. Refused draws of 100 on Thor, and the time in f16:

| Sum | Version | f16 | bf16 | f32 | us |
| --- | --- | --- | --- | --- | --- |
| 10,000 values, 10,000 rows | cuBLAS | 100 | 91 | 1 | 853 |
| | chains of 8,192 | 100 | 86 | 41 | 1,121 |
| | chains of 512 | 0 | 0 | 0 | 861 |
| 2²⁰ values, 256 rows | cuBLAS | 100 | 75 | 28 | 2,137 |
| | chains of 8,192 | 59 | 7 | 26 | 2,804 |
| | chains of 512 | 4 | 0 | 8 | 2,057 |

Several short chains in one block are refused as rarely and take up to 1.6 times as long. A wider result keeps 8,192,
since short chains double its time. The probe and its output are in the lake under `evidence/tlx-long-sums-1224`.

The January screen refuses cuBLAS's f16 row at 10,000 by 10,000 on Thor, so krn had no rival in that cell. TLX is one
now, and probably ahead (krn's row reads 926 us). Over 2²⁰ values the bound refused even cuBLAS's f32 sums in 28 draws
of 100. It now grows with the length (`growth` in `tests/bench/L1_matmul/common.toml`, December 25).

## AMD and Intel walked an uneven row one element at a time, read on December 25

A row whose length its threads do not divide was guarded on every round, and AMD and Intel moved one element an access.
Only the last round is guarded now, and the accesses are 64 and 32 bytes. One row of 1,000,000 values, in us:

| Kernel | R9700 before | R9700 after | Arc B70 before | Arc B70 after |
| --- | --- | --- | --- | --- |
| scaled, f16 | 357 | 16.2 | 254 | 24.4 |
| scaled, f32 | 357 | 28.8 | 238 | 46 |
| normalized, f16 | 258 | 45 | 346 | 56 |
| summed, f16 | 22.6 | 11.3 | 37.7 | 13.7 |

No gate saw it, since a slow plan is still right.
[`choices.py`](../tests/hardware/heuristics/choices.py) now times such rows on every device.

## LLVM ordered AMD kernels for few registers, read on December 25

Attention over 300 keys took longer than over 1,000 on the R9700, with the same plan. LLVM orders an AMD kernel's
instructions so that more waves fit on a unit, and its loads then wait one by one. krn plans the waves itself, so it now
asks for speed (`amdgpu-sched-strategy=max-ilp`) and writes a loop out up to 1,024 operations in place of 4,096. In us:

| Kernel | Before | After |
| --- | --- | --- |
| attention, 1,000 queries, 300 keys, 32 features, f32 | 38 | 13 |
| attention, 4,000 queries, 4,000 keys, 128 features, f16 | 4,850 | 3,300 |
| norms of 100,000 rows of 30, f32 | 40 | 17 |
| sums of 3,000 columns of 5,000, f16 | 31 | 23 |
| norms of 30 rows of 100,000, f16 | 11.7 | 12.9 |
| 100 rows of 100,000 times a vector, f16 | 14.4 | 15.4 |

The 85 cells of the sweeps above 9 us take 5% less time on average. The last two rows are the losses above 7% that a
second measurement confirmed. With 4,096 operations `max-ilp` spills 200 registers to memory, and the last product takes
69 us in f32 against 25.

SHA-256 takes 9.5 s to its first result on loki, whose processor is half as fast as the M4 Pro's, so it stands at the edge
of the board's 10 s. Its 64 rounds are written into the kernel twice, for whole blocks and for the padded end. One loop
over both compiles in 4.3 s. It is as fast on the R9700 and the M4 Pro, but takes 1.3 to 4 times as long on the RTX 3090
and up to 1.5 times on the Arc, so two loops stay. `krn-board` now allows a first call 10 s for each folder that runs
beside it.

Tried and dropped: 32-bit byte offsets. The address of a load costs five vector instructions and a wait for a carry, and
the R9700 can add such an offset to its base by itself. The loop of a fold fell from 460 to 345 instructions, but LLVM
then keeps one running address for each load, and attention over 1,000 keys went from 31 to 62 us.
