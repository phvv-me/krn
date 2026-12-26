Title: A branch on the overflow flag of llvm.umul.with.overflow.i16 goes the wrong way on the Apple GPU

Area: Developer Technologies & SDKs > Metal

In a compute kernel given as AIR, `br i1` on the overflow flag of `llvm.umul.with.overflow.i16` is taken where
the wrapped 16-bit product is nonzero, not where the product overflows: `1 * 1` takes the overflow branch and
`256 * 256` does not. The same flag stored with `zext` and no branch is right, and the same branch on the flag of
the i32 intrinsic is right. `metal-as`, `metallib` and the pipeline state report nothing.

Steps (2 attached files, in one folder):

    xcrun metal-as kernel.ll -o kernel.air
    xcrun metallib kernel.air -o kernel.metallib
    swift main.swift

Seen, the same on every run:

    a        [1, 2, 3, 100, 255, 256, 300, 65535]
    b        [1, 2, 3, 100, 255, 256, 300, 1]
    expected [0, 0, 0, 0, 0, 1, 1, 0]
    branch16 [1, 1, 1, 1, 1, 0, 1, 1]
    value16  [0, 0, 0, 0, 0, 1, 1, 0]
    branch32 [0, 0, 0, 0, 0, 1, 1, 0]

Expected: `branch16` prints `[0, 0, 0, 0, 0, 1, 1, 0]` like the 2 controls.

Apple M4 Pro, macOS 27.2.1 (26B131), Xcode 27.1 (27A9275), metal 32023.921, AIR 2.9.
