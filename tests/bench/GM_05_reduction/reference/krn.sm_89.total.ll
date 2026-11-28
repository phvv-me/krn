; krn 0.0.1, kernel total, target sm_89, as built for the launch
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
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.z()

define ptx_kernel void @total(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_s0.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_s0.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s0 = add i64 0, 1
  %x_s0 = add i64 0, 1
  %i.slot = alloca i64, !dbg !6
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
  %t.35 = icmp slt i64 %t.34, %x_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  %t.36 = mul i64 0, %out_s0, !dbg !8
  %t.37 = add i64 %out_off, %t.36, !dbg !8
  %t.38 = getelementptr float, ptr addrspace(1) %out, i64 %t.37, !dbg !8
  %t.39 = load i64, ptr %i.slot, !dbg !8
  %t.40 = mul i64 %t.39, %x_s0, !dbg !8
  %t.41 = add i64 %x_off, %t.40, !dbg !8
  %t.42 = getelementptr float, ptr addrspace(1) %x, i64 %t.41, !dbg !8
  %t.43 = load float, ptr addrspace(1) %t.42, align 4, !dbg !8
  br label %cas.retry.44, !dbg !8
cas.retry.44:
  %t.47 = phi i32 [ 0, %while.body.32 ], [ %t.46, %cas.retry.44 ], !dbg !8
  %t.48 = bitcast i32 %t.47 to float, !dbg !8
  %t.49 = fadd float %t.48, %t.43, !dbg !8
  %t.50 = bitcast float %t.49 to i32, !dbg !8
  %t.51 = cmpxchg ptr addrspace(1) %t.38, i32 %t.47, i32 %t.50 syncscope("device") monotonic monotonic, !dbg !8
  %t.46 = extractvalue { i32, i1 } %t.51, 0, !dbg !8
  %t.52 = extractvalue { i32, i1 } %t.51, 1, !dbg !8
  br i1 %t.52, label %cas.done.45, label %cas.retry.44, !dbg !8
cas.done.45:
  %t.53 = load i64, ptr %i.slot, !dbg !7
  %t.54 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.55 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.56 = mul i32 %t.54, %t.55, !dbg !7
  %t.57 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z(), !dbg !7
  %t.58 = mul i32 %t.56, %t.57, !dbg !7
  %t.59 = zext i32 %t.58 to i64, !dbg !7
  %t.60 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.61 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.62 = mul i32 %t.60, %t.61, !dbg !7
  %t.63 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.64 = mul i32 %t.62, %t.63, !dbg !7
  %t.65 = zext i32 %t.64 to i64, !dbg !7
  %t.66 = mul i64 %t.59, %t.65, !dbg !7
  %t.67 = add i64 %t.53, %t.66, !dbg !7
  store i64 %t.67, ptr %i.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!9}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/GM_05_reduction/_krn.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/GM_05_reduction")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "total", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 10, column: 1, scope: !5)
!7 = !DILocation(line: 11, column: 5, scope: !5)
!8 = !DILocation(line: 12, column: 9, scope: !5)
!9 = !{ptr @total, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
