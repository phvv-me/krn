## [ ] Family template: convolution {#family-convolution .contract}
Refs: ../coverage-program.md, matmul.md, elementwise.md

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

### What every version holds and the checks
As in [elementwise](elementwise.md): only the algorithm, `kbench.tensors` for devices and number types, one
`bench(fn)(...)` call, no synchronize; `torch_compile` derived; every row `correct` or a named refusal on the lane's
card; krn rows checked and reported. A convolution whose timed size cannot finish its series in 3 s on a card times
out for every language alike; report which.
