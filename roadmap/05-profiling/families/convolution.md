## [ ] Family template: convolution {#family-convolution .contract}
Refs: ../coverage-program.md, matmul.md, elementwise.md

### Precision
float32 at IEEE float32, as in [matmul](matmul.md): `tl.dot(..., input_precision="ieee")`, no TF32. torch 2.15's cuDNN
runs float32 convolutions in TF32 by default; `kbench.tensors`, which every torch-based version imports, sets
`torch.backends.cudnn.conv.fp32_precision = "ieee"`, so torch and torch.compile meet the same contract.

On whole Hopper, FP32 transposed case 71 failed its FP64 oracle at batch 10.
Forcing cuDNN backward-data algorithm 5 on MIG reproduced the whole GPU's error
exactly. Algorithms 0, 1 and 3 passed the same input. KRN excludes algorithm
5 for FP32 transposed convolution. The original case passed on whole Hopper
and MIG after the change.
[Algorithm checks and error bounds](../../../docs/leaderboard-bugs.md#hopper-fp32-transposed-convolution)

### The schedule follows the convolution
- **Dense convolutions and transposed convolutions**: implicit GEMM, the formulation of Inductor's own Triton
  template (`torch/_inductor/kernel/conv.py` in the installed torch, cite its version): output positions times output
  channels as the GEMM's M and N, input channels times kernel taps as K, each A tile gathered from the input with the
  stride, padding and dilation offsets and masks, never materialized as an im2col buffer. The portable kernel maps
  groups and spatial tiles onto the launch's x-axis. On NC(D)HW a program holds its tile as channels by positions
  (W times A transposed), so gathers and stores run along the contiguous columns. The template's positions-by-channels
  tile strides across them.

All eight strided presets use the public `Conv` call. Its portable gather covers forward and transposed
convolutions of ranks one through three, including groups, unequal per-axis strides and dilations, and
output padding. Each output owns its reduction, so overlapping transposed taps need no atomic updates.
The gather also reads permuted inputs and filters. Empty spatial axes are handled before dispatch.
Both behaviors passed on the M4 CPU and Metal. Six FP16, BF16 and FP32 strided kernels compiled
for SM90a. Numerical replay on a physical Hopper is pending.
[Hardware checks](../../../evidence/bench/leaderboard/convolution-layout-checks/)

The depthwise, pointwise and dense tiled kernels now share the bounded launch ranges used by
batched matmul. Benchmark case 59 at batch 10 needs 645,160 output planes. The SM90a build
uses 645,160 × 1 × 1 blocks for FP16, BF16 and FP32. A 65,537-plane depthwise convolution
matched its oracle on the M4 CPU, M4 GPU and Linux Arm CPU. Physical Hopper replay of the large
case is pending. [Grid audit and checks](../../../evidence/bench/leaderboard/convolution-grid/)

Measure a tiled gather against this implementation on Hopper. Keep the same operation, inputs and oracle.

The M4 CPU timed out on the asymmetric transposed 2-D convolution at batch 10 after passing its
output check. A 13-schedule search on one smaller FP32 input selected `(4, 16, 8)` for filter rows,
output columns and channels per step. It also took less time than `(64, 64, 16)` on three held-out
geometries, including FP16 and an irregular forward convolution. The large check used one image.
The ten-image timing series and a Grace replay are still needed before choosing a CPU default.
[CPU schedule diagnostic](../../../evidence/bench/leaderboard/convolution-layout-checks/cpu-schedules.log)

The smaller tile also reduced the three-call median for dilated forward case 80 on the M4 CPU.
For one 512 × 512 FP32 image it fell from 3.64 to 1.99 seconds, and for a held-out 137 × 137 FP16
image it fell from 223 to 126 ms. Twelve spatial/channel samples per input matched a direct float64
reference within the check tolerance. Both schedules timed out on the 512 × 512 case under the
full pytest protocol after passing its numerical check. Test a different CPU convolution
implementation before adopting a default for Grace. [Case 80 evidence](../../../evidence/bench/leaderboard/convolution-layout-checks/case80-cpu-schedules.log)

The small asymmetric transposed 2-D case matched its oracle in FP16, BF16 and FP32 on both M4
targets. Three of these six timing series passed the drift check.
[M4 pytest replay](../../../evidence/bench/leaderboard/apple-convolution-layout/m4pro-20261202T213056Z-98bbe3d7.json)

For transposed 3D convolution, MPSGraph's unpartitioned data gradient exceeded the FP16
bound at one near-zero output of case 58. The Apple route now accumulates channel partitions
in FP32 and rounds the combined result once. The original batch of 100 and the grouped,
odd-channel regression pass. Keep the float64 oracle and its elementwise tolerance when
comparing this route with the portable kernel. [Batch replay](../../../evidence/bench/leaderboard/transposed-convolution-precision/m4-replay.json) ·
[Grouped regression](../../../evidence/bench/leaderboard/transposed-convolution-precision/m4-integration.log)

### What every version holds and the checks
As in [elementwise](elementwise.md): only the algorithm, `kbench.tensors` for devices and number types, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; every row `correct` or a named refusal on the lane's
card; krn rows checked and reported. The leaderboard gives each timing series 180 seconds by default.
If it expires after the output check passes, keep the check and the timeout in the receipt.
