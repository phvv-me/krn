# [ ] Foundation kernels {#m-foundation-kernels}

**From the owner, 2026-11-13.** Six operations are fundamental and are krn's first target for compilation time, execution time and memory optimization: a cuBLAS-level matmul and the four FlashAttention generations (FA1, FA2, FA3, FA4), plus jagged attention. Each is written once in krn, runs on every device that can run it, and is measured against the vendor or reference implementation on the same clock. **Research:** How many lines of krn reach the vendor library's speed on each device, and which compiler and runtime features did that need?

## Features

1. [Foundation kernels](foundation-kernels.md)
2. [Schedule and launch: one program](schedule-and-launch.md)
3. [Winning patterns: simple, repeatable schedules](winning-patterns.md)
4. [Milestone review](#review-m-foundation-kernels)
5. [Family batches: the live task list](family-batches.md)

## [ ] Milestone review {#review-m-foundation-kernels .review}
