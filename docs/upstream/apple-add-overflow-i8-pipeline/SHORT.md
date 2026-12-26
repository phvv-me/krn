Title: makeComputePipelineState fails for a kernel that calls llvm.uadd.with.overflow.i8

Area: Developer Technologies & SDKs > Metal

A compute kernel given as AIR that calls `llvm.uadd.with.overflow.i8` cannot be made into a pipeline state on the
Apple GPU. `metal-as` and `metallib` accept it, then the Metal compiler service stops and the error is only
"Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED". The system log has:

    com.apple.MTLCompilerService ... OS_REASON_METAL | unable to legalize instruction: %56:_(s8) = 119

Storing the flag or branching on it fails alike. The same kernel with `llvm.umul.with.overflow.i8` works.

Steps (2 attached files, in one folder):

    xcrun metal-as kernel.ll -o kernel.air
    xcrun metallib kernel.air -o kernel.metallib
    swift main.swift

Seen, the same on every run:

    uadd8_branch pipeline failed: Compilation failed due to an interrupted connection: ...
    uadd8_value  pipeline failed: Compilation failed due to an interrupted connection: ...
    umul8_branch pipeline ok

Expected: all 3 pipelines are created, or `metal-as` or the pipeline error names the instruction it cannot compile.

Apple M4 Pro, macOS 27.2.1 (26B131), Xcode 27.1 (27A9275), metal 32023.921, AIR 2.9.
