; krn 0.0.1, kernel map_unary, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare float @__nv_erff(float)
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.z()

define ptx_kernel void @map_unary(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_s0.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_s0.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s0 = add i64 0, 1
  %x_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
  %v.slot = alloca float, !dbg !6
  %x_2.slot = alloca float, !dbg !6
  %damped.slot = alloca float, !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !7
  %t.2 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  %t.3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !7
  %t.4 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.5 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  %t.12 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.13 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.14 = mul i32 %t.12, %t.13, !dbg !7
  %t.15 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.16 = mul i32 %t.14, %t.15, !dbg !7
  %t.17 = zext i32 %t.16 to i64, !dbg !7
  %t.18 = mul i64 %t.11, %t.17, !dbg !7
  %t.19 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !7
  %t.20 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !7
  %t.21 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !7
  %t.22 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.23 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.24 = mul i32 %t.20, %t.22, !dbg !7
  %t.25 = mul i32 %t.21, %t.22, !dbg !7
  %t.26 = mul i32 %t.25, %t.23, !dbg !7
  %t.27 = add i32 %t.19, %t.24, !dbg !7
  %t.28 = add i32 %t.27, %t.26, !dbg !7
  %t.29 = zext i32 %t.28 to i64, !dbg !7
  %t.30 = add i64 %t.18, %t.29, !dbg !7
  store i64 %t.30, ptr %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.head.31:
  %t.34 = load i64, ptr %i.slot, !dbg !7
  %t.35 = icmp slt i64 %t.34, %out_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  %t.36 = load i64, ptr %i.slot, !dbg !8
  %t.37 = mul i64 %t.36, %x_s0, !dbg !8
  %t.38 = add i64 %x_off, %t.37, !dbg !8
  %t.39 = getelementptr float, ptr addrspace(1) %x, i64 %t.38, !dbg !8
  %t.40 = load float, ptr addrspace(1) %t.39, align 4, !dbg !8
  store float %t.40, ptr %v.slot, !dbg !8
  %t.41 = load float, ptr %v.slot, !dbg !9
  store float %t.41, ptr %x_2.slot, !dbg !9
  %t.42 = load float, ptr %x_2.slot, !dbg !12
  %t.43 = fmul float %t.42, 0x3FE6A09E60000000, !dbg !12
  %t.44 = call float @__nv_erff(float %t.43), !dbg !12
  %t.45 = fadd float 0x3FF0000000000000, %t.44, !dbg !12
  store float %t.45, ptr %damped.slot, !dbg !12
  %t.46 = load i64, ptr %i.slot, !dbg !13
  %t.47 = load float, ptr %x_2.slot, !dbg !13
  %t.48 = fmul float 0x3FE0000000000000, %t.47, !dbg !13
  %t.49 = load float, ptr %damped.slot, !dbg !13
  %t.50 = fmul float %t.48, %t.49, !dbg !13
  %t.51 = mul i64 %t.46, %out_s0, !dbg !13
  %t.52 = add i64 %out_off, %t.51, !dbg !13
  %t.53 = getelementptr float, ptr addrspace(1) %out, i64 %t.52, !dbg !13
  store float %t.50, ptr addrspace(1) %t.53, align 4, !dbg !13
  %t.54 = load i64, ptr %i.slot, !dbg !7
  %t.55 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.56 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.57 = mul i32 %t.55, %t.56, !dbg !7
  %t.58 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z(), !dbg !7
  %t.59 = mul i32 %t.57, %t.58, !dbg !7
  %t.60 = zext i32 %t.59 to i64, !dbg !7
  %t.61 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.62 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.63 = mul i32 %t.61, %t.62, !dbg !7
  %t.64 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.65 = mul i32 %t.63, %t.64, !dbg !7
  %t.66 = zext i32 %t.65 to i64, !dbg !7
  %t.67 = mul i64 %t.60, %t.66, !dbg !7
  %t.68 = add i64 %t.54, %t.67, !dbg !7
  store i64 %t.68, ptr %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!14}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_elementwise.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "map_unary", scope: !1, file: !1, line: 23, type: !4, scopeLine: 23, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 23, column: 1, scope: !5)
!7 = !DILocation(line: 24, column: 5, scope: !5)
!8 = !DILocation(line: 25, column: 21, scope: !5)
!9 = !DILocation(line: 42, column: 22, scope: !5)
!10 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/math/__init__.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/math")
!11 = !DILexicalBlockFile(scope: !5, file: !10, discriminator: 0)
!12 = !DILocation(line: 3821, column: 5, scope: !11)
!13 = !DILocation(line: 25, column: 9, scope: !5)
!14 = !{ptr @map_unary, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
