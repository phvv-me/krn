# What should krn print?

Measured December 24, 2026, on a Jetson AGX Thor (`sm_110a`) and an M4 Pro. The owner asked what would change if krn compiled to C++, Mojo, Rust or a Python DSL instead of LLVM IR text.

**Answer: keep LLVM IR text.** Metal C++ was 6 to 18% faster than krn on 3 Apple kernels, because of faults in krn's own text and plan. They are fixed, and C++ now leads by at most 2%. Triton still leads on one kernel, the product on Thor, because its plan uses tensor memory. Every other route compiles slower or cannot say some of the kernels.

The comparison also found 3 faults in krn's compile time and 3 in its plans. Those were worth more than a new target.

## How it was measured

Seven kernels went through krn's front end once. Two places in the compiler can feed another language:

- the **legal IL**, where threads and vendor instructions are chosen: C++, Mojo, Rust, Numba and Warp can say it;
- the **portable IL**, where a kernel still works on tiles: Triton and cuTile plan the threads themselves.

One small printer a language was written outside krn, and a second agent tried to refute each result. Every answer was compared with NumPy at three shapes. Times are the fastest of many calls taken in turn.

## GPU time

Microseconds. "Before" is krn when the study began, and the C++ and Rust columns print that same plan. "Now" has the fixes below.

| Kernel, Thor | krn before | krn now | C++ (NVRTC) | Rust | Numba-CUDA-MLIR | Triton 3.9 |
|---|---|---|---|---|---|---|
| GELU, f32, 1000² | 30.1 | 30.1 | 32.2 | 32.0 | 49.3 | 43.9 |
| GELU, f16, 1000² | 31.4 | 31.4 | 32.6 | 31.9 | | 44.8 |
| Softmax of 1,000 rows | 25.4 | **11.8** | 30.8 | stops | stops | 12.4 |
| Layer norm of 1,000 rows | 12.4 | **9.9** | 19.3 | stops | stops | 10.7 |
| Product, f16, 1000³ | 364 | 364 | 366 | stops | stops | **155** |
| Histogram of 1M codes | 158 | 160 | 158 | 160 | | 319 |
| Reversed blocks | 18.2 | 18.2 | 18.5 | stops | | stops |

On the M4 Pro both plans were printed in Metal C++, the old one and the new one.

| Kernel, M4 Pro | krn before | C++, same plan | krn now | C++, same plan | Mojo 1.3 |
|---|---|---|---|---|---|
| GELU, f32 | 22.1 | 22.7 | 21.8 | 22.6 | 39.9 |
| GELU, f16 | 21.1 | 21.1 | 20.7 | 20.4 | 38.5 |
| Softmax | 37.4 | 31.6 | 20.9 | 20.9 | wrong values |
| Layer norm | 27.2 | 24.3 | 21.1 | 20.8 | wrong values |
| Product, f16 | 524 | 493 | 435 | 425 | does not compile |
| Histogram | 65.4 | 73.3 | 64.9 | 64.7 | 74.4 |
| Reversed blocks | 19.1 | 19.0 | 19.0 | 19.0 | 22.3 |

The first round read C++'s lead on the softmax, the layer norm and the product as noise. It was not: Metal's front end hid part of the cost of two faults in krn's text. With them gone the two are level on four kernels. C++ keeps 1.5% on the f16 GELU and the layer norm and 2.4% on the product, which is open.

## What each route costs

| Route | Cold compile | Kernels it says | Vendors | Printer written |
|---|---|---|---|---|
| krn's LLVM IR text | 5 to 45 ms, product 195 ms | 7 of 7 | NVIDIA, Apple, AMD, Intel, CPU | |
| C++ | 12 to 25 ms, product 66 ms (Metal 11 to 44 ms, 113 ms) | 7 of 7, with inline PTX | one dialect a vendor | 226 lines CUDA, 138 Metal, 326 shared |
| Mojo 1.3 | 2.3 to 5.1 s | 4 of 7 right | NVIDIA, Apple, AMD | 332 lines |
| Triton 3.9 | 1.0 to 1.4 s | 6 of 7 | NVIDIA, AMD, Intel by plugin | 422 lines |
| Numba-CUDA-MLIR 0.7 | 640 ms | 1 tried | NVIDIA | 201 lines |
| Rust 1.100, `no_core` | 36 to 42 ms | 3 of 7 | NVIDIA, AMD | 287 lines |

None of these printers does what krn's does today: errors with their values and element, device print and breakpoints, debug lines, narrow formats, complex numbers, or a refusal that names the source line.

A C++ route could remove about 6,900 of the 24,400 lines that print and legalize, by reading, and needs its own dialect for each vendor. The Triton route removes nothing, since Apple, AMD and Intel still need those lines. On Apple, C++ would end the need for Xcode's `metal-as`. That is the one advantage left, and the rule against C-family source makes it the owner's decision.

Others by their documentation: [Warp](https://github.com/NVIDIA/warp) writes CUDA C++ itself, [CubeCL](https://github.com/tracel-ai/cubecl) covers CUDA, HIP, Metal and Vulkan from Rust, [Rust-CUDA](https://github.com/Rust-GPU/rust-cuda) needs a pinned nightly, [Slang](https://github.com/shader-slang/slang)'s Metal target is experimental, and Triton has [a proposal](https://github.com/triton-lang/triton/issues/4824) for Apple but no backend. [Mojo](https://max.modular.com/gpu/fundamentals/) lists no Intel GPU.

## Faults this found in krn

Compile time, in milliseconds from text to program:

| Fault | Fix | Before | After |
|---|---|---|---|
| Every NVIDIA compile linked the whole of libdevice | it is added lazily, after the kernel | GELU 51.6 | 14.7 |
| Loads and stores asked whether a lane had failed before anything could fail | guards start at the first raise | softmax 83.2 | 44.7 |
| Apple's `metallib` starts a process for each kernel | krn writes the container itself, byte for byte the same | GELU 39.2 | 21.7 |

GPU time:

| Fault | State |
|---|---|
| `x.softmax()` was built inside the compiler with 3 hidden checks a row and a division an element, while `math.softmax` was krn code | one softmax in krn code: M4 Pro 66 to 25 us at 1000², 102 to 36 us for 10 rows of 100,000 |
| A loop with one block a row checked in every thread that its row lies inside the tensor, though the launch has exactly that many rows | the compiler proves it and drops the check: Thor 15.1 to 11.9 us for the f32 softmax of 1000² and 19.3 to 12.3 for f16, M4 Pro 24.5 to 21.0 |
| krn asked Metal for a wider barrier than a SIMD group needs, which Metal's own compiler never does | the scope is the SIMD group's: M4 Pro product 446 to 435 us |
| The compiler joined a maximum and a sum into one pass, up to 16 times slower for long rows | the pass and its two operations are deleted |
| A product inside a kernel uses the older matrix instructions on Thor, 364 us against Triton's 155 with tensor memory | open, first on the compiler's list |

## Repeat it

The printers, the kernels, the timing kit and every log are in the lake under `krn/krn.py/evidence/compile-targets/`: `mb data lake materialize krn/krn.py/evidence/compile-targets`, then its `kit/README.md`. The second round's texts and logs are beside it in `evidence/metal-text-1224/`.
