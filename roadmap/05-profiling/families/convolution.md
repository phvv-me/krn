## [ ] Family template: convolution {#family-convolution .contract}
Refs: ../coverage-program.md, matmul.md, elementwise.md

The template every version of a convolution example follows (#coverage-program, step H4). Folders: L1_050 and L1_054
to L1_087 (2-D and 3-D convolutions with square or asymmetric inputs and kernels, strides, padding, dilation, groups;
transposed convolutions in 1-D to 3-D; depthwise, depthwise-separable and pointwise 2-D) and GM_06, a 1-D convolution of
one long signal with a 7-tap kernel.

### Precision
float32 at IEEE float32, as in [matmul](matmul.md): `tl.dot(..., input_precision="ieee")`, no TF32. torch 2.15's cuDNN
runs float32 convolutions in TF32 by default; `kbench.tensors`, which every torch-based version imports, sets
`torch.backends.cudnn.conv.fp32_precision = "ieee"`, so torch and torch.compile meet the same contract.

### The schedule follows the convolution
- **Dense convolutions and transposed convolutions**: implicit GEMM, the formulation of Inductor's own Triton
  template (`torch/_inductor/kernel/conv.py` in the installed torch, cite its version): output positions times output
  channels as the GEMM's M and N, input channels times kernel taps as K, each A tile gathered from the input with the
  stride, padding and dilation offsets and masks, never materialized as an im2col buffer. Groups as the grid's third
  axis. On NC(D)HW a program holds its tile as channels by positions (W times A transposed), so gathers and stores run
  along the contiguous columns; the template's positions-by-channels tile strides across them (lane A measured it 4.2
  times slower at L1_063 on the RTX 4090, 2026-11-24, unrecorded: rerun as an A/B before citing it in a paper). A transposed convolution is the gradient of a convolution: gather the input positions that reach each output
  position (stride as the step between taps that contribute), rather than scattering with atomics. torch 2.15 runs
  Inductor's transposed template (`templates/triton_conv2d_bwd_input.py.jinja`) only for 2-D convolutions and never on
  CUDA (`disable_triton_conv_bwd`), so torch.compile's CUDA rows of transposed convolutions are cuDNN's.
- **Depthwise** (082 to 085): one channel at a time, so no reduction over channels: a direct stencil over the kernel's
  taps per output tile, bandwidth-bound, not a GEMM. **Depthwise-separable** (086): the depthwise stencil then the
  pointwise GEMM, two kernels. **Pointwise** (087): a plain GEMM over channels at every pixel, the matmul template.
- **GM_06**: a 1-D stencil of 7 taps, elementwise in shape (each output reads 7 neighbors), the elementwise template with
  the halo loaded once per block.
- **Helion**: the same formulation with `hl.tile` over output positions and channels and `torch.addmm` (or the stencil's
  sum) inside; a convolution Helion cannot lower is a named refusal with Helion's error.

### What every version holds and the checks
As in [elementwise](elementwise.md): only the algorithm, `kbench.tensors` for devices and number types, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; every row `correct` or a named refusal on the lane's
card; krn rows checked and reported. A convolution whose timed size cannot finish its series in 3 s on a card times
out for every language alike; report which.
