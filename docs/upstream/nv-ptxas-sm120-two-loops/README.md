# nvJitLink: a kernel with two loops reads outside its arrays on sm_120a at optimization level 3

`two_loops.ptx` is one thread that runs two loops over the same array. The first subtracts from element `i - 5`, counted
from the end where that is below 0, and then raises an element that another array names. The second is
`out[i] = out[i] % 50 + out[i - 1] % 50`. NVIDIA's NVVM compiler (13.5.79) wrote the PTX.

Assembled for `sm_120a` at level 0 the kernel leaves the right values. At level 3, the default, the same launch ends in
`CUDA_ERROR_ILLEGAL_ADDRESS`. Either loop alone is right at level 3, and so is the whole kernel on an RTX 4090.

Seen 2026-12-25 by krn's random programs, one of about 6,000.

## Repro

`repro.py` uses only NumPy, `cuda.core` and `cuda.bindings`. It assembles the file at both levels, launches each in a
process of its own and compares the result with the same loops in Python. `output.txt` holds two runs.

Expected: the same values at both levels.

Not yet done: the wrong instruction in the SASS, a smaller PTX file, and the same run on another sm_120 card.
