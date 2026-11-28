; krn 0.0.1, kernel combine_offsets, target sm_89, as built for the launch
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

define ptx_kernel void @combine_offsets(ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_s0.arg, i64 %out_off, ptr addrspace(1) readonly nocapture %offsets, i64 %offsets_n0, i64 %offsets_s0.arg, i64 %offsets_off, i64 %product) !dbg !5 {
krn.entry:
  %offsets_s0 = add i64 0, 1
  %out_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
  %chunk.slot = alloca i32, !dbg !6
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
  %t.31 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !8
  %t.32 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !8
  %t.33 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !8
  %t.34 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !8
  %t.35 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !8
  %t.36 = mul i32 %t.32, %t.34, !dbg !8
  %t.37 = mul i32 %t.33, %t.34, !dbg !8
  %t.38 = mul i32 %t.37, %t.35, !dbg !8
  %t.39 = add i32 %t.31, %t.36, !dbg !8
  %t.40 = add i32 %t.39, %t.38, !dbg !8
  store i32 %t.40, ptr %chunk.slot, !dbg !8
  %t.41 = load i64, ptr %i.slot, !dbg !9
  %t.42 = icmp ult i64 %t.41, %out_n0, !dbg !9
  %t.43 = load i32, ptr %chunk.slot, !dbg !9
  %t.44 = icmp ugt i32 %t.43, 0, !dbg !9
  %t.45 = and i1 %t.42, %t.44, !dbg !9
  br i1 %t.45, label %if.then.46, label %if.else.47, !dbg !9
if.then.46:
  %t.49 = load i64, ptr %i.slot, !dbg !10
  %t.50 = load i64, ptr %i.slot, !dbg !10
  %t.51 = mul i64 %t.50, %out_s0, !dbg !10
  %t.52 = add i64 %out_off, %t.51, !dbg !10
  %t.53 = getelementptr float, ptr addrspace(1) %out, i64 %t.52, !dbg !10
  %t.54 = load float, ptr addrspace(1) %t.53, align 4, !dbg !10
  %t.55 = load i32, ptr %chunk.slot, !dbg !10
  %t.56 = sub i32 %t.55, 1, !dbg !10
  %t.57 = zext i32 %t.56 to i64, !dbg !10
  %t.58 = mul i64 %t.57, %offsets_s0, !dbg !10
  %t.59 = add i64 %offsets_off, %t.58, !dbg !10
  %t.60 = getelementptr float, ptr addrspace(1) %offsets, i64 %t.59, !dbg !10
  %t.61 = load float, ptr addrspace(1) %t.60, align 4, !dbg !10
  %t.62 = fadd float %t.54, %t.61, !dbg !10
  %t.63 = mul i64 %t.49, %out_s0, !dbg !10
  %t.64 = add i64 %out_off, %t.63, !dbg !10
  %t.65 = getelementptr float, ptr addrspace(1) %out, i64 %t.64, !dbg !10
  store float %t.62, ptr addrspace(1) %t.65, align 4, !dbg !10
  br label %if.end.48, !dbg !10
if.else.47:
  br label %if.end.48, !dbg !9
if.end.48:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!11}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_prefix.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "combine_offsets", scope: !1, file: !1, line: 52, type: !4, scopeLine: 52, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 52, column: 1, scope: !5)
!7 = !DILocation(line: 54, column: 5, scope: !5)
!8 = !DILocation(line: 55, column: 5, scope: !5)
!9 = !DILocation(line: 56, column: 5, scope: !5)
!10 = !DILocation(line: 60, column: 13, scope: !5)
!11 = !{ptr @combine_offsets, !"maxntidx", i32 1024, !"maxntidy", i32 1, !"maxntidz", i32 1}
