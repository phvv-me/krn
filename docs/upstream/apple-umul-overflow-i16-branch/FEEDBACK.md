# A branch on the overflow flag of a 16-bit unsigned multiply is taken for the wrong operands on the Apple GPU

Area: Developer Technologies & SDKs > Metal (forum tags: Metal, Metal Shading Language)

## Description

In a compute kernel given as AIR, a conditional branch on the overflow flag of
`llvm.umul.with.overflow.i16` goes the wrong way on the GPU. On the 8 pairs of operands below, the branch is
taken exactly where the wrapped 16-bit product is nonzero, not where the product overflows: `1 * 1` takes the
overflow branch and `256 * 256`, which does overflow, does not.

The flag itself is computed right on these pairs. The same kernel that widens the flag with `zext` and stores
it, with no branch, gives the right answer for all 8. The same branch on the flag of
`llvm.umul.with.overflow.i32` is also right for all 8. Only the 16-bit flag used as a branch condition is
wrong.

`metal-as` and `metallib` accept the module with no diagnostic, and the pipeline state is created with no
error, so nothing reports the problem.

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

declare { i16, i1 } @llvm.umul.with.overflow.i16(i16, i16)
declare { i32, i1 } @llvm.umul.with.overflow.i32(i32, i32)

; flag[i] = 1 where the 16-bit product a[i] * b[i] overflows, written by a branch on the overflow flag.
; This one is wrong.
define void @branch16(i16 addrspace(1)* readonly nocapture %a, i16 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %flag, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i16, i16 addrspace(1)* %a, i64 %i
  %av = load i16, i16 addrspace(1)* %ap, align 2
  %bp = getelementptr i16, i16 addrspace(1)* %b, i64 %i
  %bv = load i16, i16 addrspace(1)* %bp, align 2
  %fp = getelementptr i32, i32 addrspace(1)* %flag, i64 %i
  %pair = call { i16, i1 } @llvm.umul.with.overflow.i16(i16 %av, i16 %bv)
  %over = extractvalue { i16, i1 } %pair, 1
  br i1 %over, label %yes, label %no
yes:
  store i32 1, i32 addrspace(1)* %fp, align 4
  ret void
no:
  ret void
}

; Control 1: the same flag, widened and stored with no branch.
define void @value16(i16 addrspace(1)* readonly nocapture %a, i16 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %flag, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i16, i16 addrspace(1)* %a, i64 %i
  %av = load i16, i16 addrspace(1)* %ap, align 2
  %bp = getelementptr i16, i16 addrspace(1)* %b, i64 %i
  %bv = load i16, i16 addrspace(1)* %bp, align 2
  %fp = getelementptr i32, i32 addrspace(1)* %flag, i64 %i
  %pair = call { i16, i1 } @llvm.umul.with.overflow.i16(i16 %av, i16 %bv)
  %over = extractvalue { i16, i1 } %pair, 1
  %wide = zext i1 %over to i32
  store i32 %wide, i32 addrspace(1)* %fp, align 4
  ret void
}

; Control 2: the same branch on the flag of the 32-bit intrinsic. (a << 16) * b overflows 32 bits exactly where
; a * b overflows 16 bits.
define void @branch32(i16 addrspace(1)* readonly nocapture %a, i16 addrspace(1)* readonly nocapture %b, i32 addrspace(1)* %flag, <3 x i32> %position) {
entry:
  %x = extractelement <3 x i32> %position, i64 0
  %i = zext i32 %x to i64
  %ap = getelementptr i16, i16 addrspace(1)* %a, i64 %i
  %av = load i16, i16 addrspace(1)* %ap, align 2
  %bp = getelementptr i16, i16 addrspace(1)* %b, i64 %i
  %bv = load i16, i16 addrspace(1)* %bp, align 2
  %fp = getelementptr i32, i32 addrspace(1)* %flag, i64 %i
  %aw = zext i16 %av to i32
  %as = shl i32 %aw, 16
  %bw = zext i16 %bv to i32
  %pair = call { i32, i1 } @llvm.umul.with.overflow.i32(i32 %as, i32 %bw)
  %over = extractvalue { i32, i1 } %pair, 1
  br i1 %over, label %yes, label %no
yes:
  store i32 1, i32 addrspace(1)* %fp, align 4
  ret void
no:
  ret void
}

!air.kernel = !{!6, !7, !8}
!air.version = !{!9}
!air.language_version = !{!10}
!llvm.module.flags = !{!11, !12, !13, !14, !15, !16, !17}
!0 = !{}
!1 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"ushort", !"air.arg_name", !"a"}
!2 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"ushort", !"air.arg_name", !"b"}
!3 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"flag"}
!4 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"position"}
!5 = !{!1, !2, !3, !4}
!6 = !{void (i16 addrspace(1)*, i16 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @branch16, !0, !5}
!7 = !{void (i16 addrspace(1)*, i16 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @value16, !0, !5}
!8 = !{void (i16 addrspace(1)*, i16 addrspace(1)*, i32 addrspace(1)*, <3 x i32>)* @branch32, !0, !5}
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

// Runs the 3 kernels of kernel.metallib over the same 8 pairs of 16-bit unsigned operands. Each kernel writes 1
// where the product a[i] * b[i] overflows 16 bits: 2 of the 8 do, 256 * 256 and 300 * 300.
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "kernel.metallib"))
let a: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 65535]
let b: [UInt16] = [1, 2, 3, 100, 255, 256, 300, 1]
let queue = device.makeCommandQueue()!
print(device.name, "/", ProcessInfo.processInfo.operatingSystemVersionString)
print("a       ", a)
print("b       ", b)
print("expected", zip(a, b).map { UInt32($0) * UInt32($1) > 65535 ? 1 : 0 })
for name in ["branch16", "value16", "branch32"] {
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let first = device.makeBuffer(bytes: a, length: 2 * a.count, options: .storageModeShared)!
    let second = device.makeBuffer(bytes: b, length: 2 * a.count, options: .storageModeShared)!
    let flag = device.makeBuffer(length: 4 * a.count, options: .storageModeShared)!
    memset(flag.contents(), 0, flag.length)
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(first, offset: 0, index: 0)
    encoder.setBuffer(second, offset: 0, index: 1)
    encoder.setBuffer(flag, offset: 0, index: 2)
    encoder.dispatchThreads(MTLSize(width: a.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: a.count, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    let stored = flag.contents().bindMemory(to: UInt32.self, capacity: a.count)
    print(name, (0..<a.count).map { Int(stored[$0]) })
}
```

## Seen

```
Apple M4 Pro / Version 27.2.1 (Build 26B131)
a        [1, 2, 3, 100, 255, 256, 300, 65535]
b        [1, 2, 3, 100, 255, 256, 300, 1]
expected [0, 0, 0, 0, 0, 1, 1, 0]
branch16 [1, 1, 1, 1, 1, 0, 1, 1]
value16 [0, 0, 0, 0, 0, 1, 1, 0]
branch32 [0, 0, 0, 0, 0, 1, 1, 0]
```

`branch16` writes 1 for the 7 pairs whose wrapped product is nonzero, 6 of which do not overflow, and writes
nothing for `256 * 256`, which overflows and wraps to 0. The result is the same on every run.

## Expected

All 3 kernels print `[0, 0, 0, 0, 0, 1, 1, 0]`, as `value16` and `branch32` do. The second element of the
result of `llvm.umul.with.overflow` says whether the unsigned multiplication overflowed, and a branch on that
value must agree with the same value stored.

## Configuration

- Mac mini, Apple M4 Pro
- macOS 27.2.1 (26B131)
- Xcode 27.1 (27A9275), Metal Toolchain: `metal` 32023.921 (metalfe-32023.921.6)
- AIR 2.9, Metal language version 4.1 in the module
