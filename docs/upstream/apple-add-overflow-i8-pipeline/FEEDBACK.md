# Creating a compute pipeline fails for a kernel that calls llvm.uadd.with.overflow.i8

Area: Developer Technologies & SDKs > Metal (forum tags: Metal, Metal Shading Language)

## Description

A compute kernel given as AIR that calls `llvm.uadd.with.overflow.i8` cannot be made into a pipeline state on
the Apple GPU. `metal-as` and `metallib` accept the module with no diagnostic, and
`makeComputePipelineState(function:)` then fails with

```
Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. This error occurred after multiple retries.
```

The Metal compiler service stops while it compiles the kernel. The system log has, for each attempt:

```
com.apple.MTLCompilerService ... exited with exit reason (namespace: 21 code: 0x1) - OS_REASON_METAL | unable to legalize instruction: %56:_(s8) = 119
```

It does not matter how the overflow flag is used: a kernel that branches on it and a kernel that only stores
it fail alike. The same kernel with `llvm.umul.with.overflow.i8` compiles and runs. In a larger module the
same failure shows for `llvm.sadd`, `llvm.usub` and `llvm.ssub.with.overflow.i8`, while all 6 of the 16-bit
intrinsics and both 8-bit multiplies compile.

## Steps

Save the 2 files below in an empty folder, then run these commands in that folder. `xcrun` must find the
Metal Toolchain of Xcode, so select Xcode first when the Command Line Tools are the active developer
directory:

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun metal-as kernel.ll -o kernel.air
xcrun metallib kernel.air -o kernel.metallib
swift main.swift
```

`kernel.ll`:

```llvm
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

declare { i8, i1 } @llvm.uadd.with.overflow.i8(i8, i8)
declare { i8, i1 } @llvm.umul.with.overflow.i8(i8, i8)

define void @uadd8_branch(i8 addrspace(1)* readonly nocapture %a, i8 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %count, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i8, i8 addrspace(1)* %a, i64 %i
  %av = load i8, i8 addrspace(1)* %ap, align 1
  %bp = getelementptr i8, i8 addrspace(1)* %b, i64 %i
  %bv = load i8, i8 addrspace(1)* %bp, align 1
  %cp = getelementptr i32, i32 addrspace(1)* %count, i64 %i
  %pair = call { i8, i1 } @llvm.uadd.with.overflow.i8(i8 %av, i8 %bv)
  %over = extractvalue { i8, i1 } %pair, 1
  br i1 %over, label %yes, label %no
yes:
  store i32 1, i32 addrspace(1)* %cp, align 4
  ret void
no:
  ret void
}

define void @uadd8_value(i8 addrspace(1)* readonly nocapture %a, i8 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %count, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i8, i8 addrspace(1)* %a, i64 %i
  %av = load i8, i8 addrspace(1)* %ap, align 1
  %bp = getelementptr i8, i8 addrspace(1)* %b, i64 %i
  %bv = load i8, i8 addrspace(1)* %bp, align 1
  %cp = getelementptr i32, i32 addrspace(1)* %count, i64 %i
  %pair = call { i8, i1 } @llvm.uadd.with.overflow.i8(i8 %av, i8 %bv)
  %over = extractvalue { i8, i1 } %pair, 1
  %wide = zext i1 %over to i32
  store i32 %wide, i32 addrspace(1)* %cp, align 4
  ret void
}

define void @umul8_branch(i8 addrspace(1)* readonly nocapture %a, i8 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %count, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i8, i8 addrspace(1)* %a, i64 %i
  %av = load i8, i8 addrspace(1)* %ap, align 1
  %bp = getelementptr i8, i8 addrspace(1)* %b, i64 %i
  %bv = load i8, i8 addrspace(1)* %bp, align 1
  %cp = getelementptr i32, i32 addrspace(1)* %count, i64 %i
  %pair = call { i8, i1 } @llvm.umul.with.overflow.i8(i8 %av, i8 %bv)
  %over = extractvalue { i8, i1 } %pair, 1
  br i1 %over, label %yes, label %no
yes:
  store i32 1, i32 addrspace(1)* %cp, align 4
  ret void
no:
  ret void
}

!air.kernel = !{!6, !7, !8}
!air.version = !{!9}
!air.language_version = !{!10}
!llvm.module.flags = !{!11, !12, !13, !14, !15, !16, !17}
!0 = !{}
!1 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}
!2 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b"}
!3 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"count"}
!4 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"position"}
!5 = !{!1, !2, !3, !4}
!6 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @uadd8_branch, !0, !5}
!7 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @uadd8_value, !0, !5}
!8 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @umul8_branch, !0, !5}
!9 = !{i32 2, i32 9, i32 0}
!10 = !{!"Metal", i32 4, i32 1, i32 0}
!11 = !{i32 1, !"wchar_size", i32 4}
!12 = !{i32 7, !"air.max_device_buffers", i32 31}
!13 = !{i32 7, !"air.max_constant_buffers", i32 31}
!14 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!15 = !{i32 7, !"air.max_textures", i32 128}
!16 = !{i32 7, !"air.max_read_write_textures", i32 8}
!17 = !{i32 7, !"air.max_samplers", i32 16}
```

`main.swift`:

```swift
import Foundation
import Metal

setvbuf(stdout, nil, _IONBF, 0)
let device = MTLCreateSystemDefaultDevice()!
print(device.name, "/", ProcessInfo.processInfo.operatingSystemVersionString)
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "kernel.metallib"))
print("functions", library.functionNames.sorted())
for name in ["uadd8_branch", "uadd8_value", "umul8_branch"] {
    do {
        _ = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        print(name, "pipeline ok")
    } catch {
        let nsError = error as NSError
        print(name, "pipeline failed:", nsError.localizedDescription)
    }
}
```

## Seen

```
Apple M4 Pro / Version 27.2.1 (Build 26B131)
functions ["uadd8_branch", "uadd8_value", "umul8_branch"]
uadd8_branch pipeline failed: Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. This error occurred after multiple retries.
uadd8_value pipeline failed: Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. This error occurred after multiple retries.
umul8_branch pipeline ok
```

The result is the same on every run.

## Expected

All 3 pipelines are created, as the one of `umul8_branch` is. If the 8-bit add with overflow cannot be
compiled for the GPU, `metal-as` or `metallib` should say so, or the pipeline error should name the
instruction, instead of an interrupted connection.

## Configuration

- Apple M4 Pro
- macOS 27.2.1 (26B131)
- Xcode 27.1 (27A9275), Metal Toolchain: `metal` 32023.921 (metalfe-32023.921.6)
- AIR 2.9, Metal language version 4.1 in the module
