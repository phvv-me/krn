; krn 0.0.1, kernel cumsum_rows-a74d53ff, target sm_89, as built for the launch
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

define ptx_kernel void @cumsum_rows(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %r.slot = alloca i64, !dbg !6
  %total.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
  %krn.count.36.slot = alloca i64, !dbg !6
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
  store i64 %t.30, ptr %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.head.31:
  %t.34 = load i64, ptr %r.slot, !dbg !7
  %t.35 = icmp slt i64 %t.34, %x_n0, !dbg !7
  br i1 %t.35, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  store float 0x0000000000000000, ptr %total.slot, !dbg !8
  store i64 %x_n1, ptr %_stop_2.slot, !dbg !9
  store i64 0, ptr %krn.count.36.slot, !dbg !9
  %t.37 = load i64, ptr %_stop_2.slot, !dbg !9
  br label %for.head.38, !dbg !9
for.head.38:
  %t.41 = load i64, ptr %krn.count.36.slot, !dbg !9
  %t.42 = icmp slt i64 %t.41, %t.37, !dbg !9
  br i1 %t.42, label %for.body.39, label %for.end.40, !dbg !9
for.body.39:
  %t.43 = load i64, ptr %krn.count.36.slot, !dbg !9
  store i64 %t.43, ptr %c.slot, !dbg !9
  %t.44 = load float, ptr %total.slot, !dbg !10
  %t.45 = load i64, ptr %r.slot, !dbg !10
  %t.46 = load i64, ptr %c.slot, !dbg !10
  %t.47 = mul i64 %t.45, %x_s0, !dbg !10
  %t.48 = add i64 %x_off, %t.47, !dbg !10
  %t.49 = mul i64 %t.46, %x_s1, !dbg !10
  %t.50 = add i64 %t.48, %t.49, !dbg !10
  %t.51 = getelementptr float, ptr addrspace(1) %x, i64 %t.50, !dbg !10
  %t.52 = load float, ptr addrspace(1) %t.51, align 4, !dbg !10
  %t.53 = fadd float %t.44, %t.52, !dbg !10
  store float %t.53, ptr %total.slot, !dbg !10
  %t.54 = load i64, ptr %r.slot, !dbg !11
  %t.55 = load i64, ptr %c.slot, !dbg !11
  %t.56 = load float, ptr %total.slot, !dbg !11
  %t.57 = mul i64 %t.54, %out_s0, !dbg !11
  %t.58 = add i64 %out_off, %t.57, !dbg !11
  %t.59 = mul i64 %t.55, %out_s1, !dbg !11
  %t.60 = add i64 %t.58, %t.59, !dbg !11
  %t.61 = getelementptr float, ptr addrspace(1) %out, i64 %t.60, !dbg !11
  store float %t.56, ptr addrspace(1) %t.61, align 4, !dbg !11
  %t.62 = load i64, ptr %krn.count.36.slot, !dbg !11
  %t.63 = add i64 %t.62, 1, !dbg !11
  store i64 %t.63, ptr %krn.count.36.slot, !dbg !11
  br label %for.head.38, !dbg !11
for.end.40:
  %t.64 = load i64, ptr %r.slot, !dbg !7
  %t.65 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.66 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.67 = mul i32 %t.65, %t.66, !dbg !7
  %t.68 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z(), !dbg !7
  %t.69 = mul i32 %t.67, %t.68, !dbg !7
  %t.70 = zext i32 %t.69 to i64, !dbg !7
  %t.71 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.72 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.73 = mul i32 %t.71, %t.72, !dbg !7
  %t.74 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.75 = mul i32 %t.73, %t.74, !dbg !7
  %t.76 = zext i32 %t.75 to i64, !dbg !7
  %t.77 = mul i64 %t.70, %t.76, !dbg !7
  %t.78 = add i64 %t.64, %t.77, !dbg !7
  store i64 %t.78, ptr %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!12}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_089_cumsum/_krn.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_089_cumsum")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "cumsum_rows", scope: !1, file: !1, line: 13, type: !4, scopeLine: 13, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 13, column: 1, scope: !5)
!7 = !DILocation(line: 14, column: 5, scope: !5)
!8 = !DILocation(line: 15, column: 9, scope: !5)
!9 = !DILocation(line: 16, column: 9, scope: !5)
!10 = !DILocation(line: 17, column: 13, scope: !5)
!11 = !DILocation(line: 18, column: 13, scope: !5)
!12 = !{ptr @cumsum_rows, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
