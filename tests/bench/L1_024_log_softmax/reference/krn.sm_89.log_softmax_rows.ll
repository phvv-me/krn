; krn 0.0.1, kernel log_softmax_rows, target sm_89, as built for the launch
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
declare float @__nv_expf(float)
declare float @__nv_logf(float)
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.z()

define ptx_kernel void @log_softmax_rows(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %y, i64 %y_n0, i64 %y_n1, i64 %y_s0.arg, i64 %y_s1.arg, i64 %y_off) !dbg !5 {
krn.entry:
  %y_s1 = add i64 0, 1
  %y_s0 = mul i64 %y_s1, %y_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %r.slot = alloca i64, !dbg !6
  %peak.slot = alloca float, !dbg !6
  %total.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
  %krn.count.43.slot = alloca i64, !dbg !6
  %new.slot = alloca float, !dbg !6
  %_stop_3_2.slot = alloca i64, !dbg !6
  %c_2.slot = alloca i64, !dbg !6
  %krn.count.85.slot = alloca i64, !dbg !6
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
  %t.36 = load i64, ptr %r.slot, !dbg !8
  %t.37 = mul i64 %t.36, %x_s0, !dbg !8
  %t.38 = add i64 %x_off, %t.37, !dbg !8
  %t.39 = mul i64 0, %x_s1, !dbg !8
  %t.40 = add i64 %t.38, %t.39, !dbg !8
  %t.41 = getelementptr float, ptr addrspace(1) %x, i64 %t.40, !dbg !8
  %t.42 = load float, ptr addrspace(1) %t.41, align 4, !dbg !8
  store float %t.42, ptr %peak.slot, !dbg !8
  store float 0x0000000000000000, ptr %total.slot, !dbg !9
  store i64 %x_n1, ptr %_stop_2.slot, !dbg !10
  store i64 0, ptr %krn.count.43.slot, !dbg !10
  %t.44 = load i64, ptr %_stop_2.slot, !dbg !10
  br label %for.head.45, !dbg !10
for.head.45:
  %t.48 = load i64, ptr %krn.count.43.slot, !dbg !10
  %t.49 = icmp slt i64 %t.48, %t.44, !dbg !10
  br i1 %t.49, label %for.body.46, label %for.end.47, !dbg !10
for.body.46:
  %t.50 = load i64, ptr %krn.count.43.slot, !dbg !10
  store i64 %t.50, ptr %c.slot, !dbg !10
  %t.51 = load float, ptr %peak.slot, !dbg !11
  %t.52 = load i64, ptr %r.slot, !dbg !11
  %t.53 = load i64, ptr %c.slot, !dbg !11
  %t.54 = mul i64 %t.52, %x_s0, !dbg !11
  %t.55 = add i64 %x_off, %t.54, !dbg !11
  %t.56 = mul i64 %t.53, %x_s1, !dbg !11
  %t.57 = add i64 %t.55, %t.56, !dbg !11
  %t.58 = getelementptr float, ptr addrspace(1) %x, i64 %t.57, !dbg !11
  %t.59 = load float, ptr addrspace(1) %t.58, align 4, !dbg !11
  %t.60 = fcmp ogt float %t.51, %t.59, !dbg !11
  %t.61 = fcmp une float %t.51, %t.51, !dbg !11
  %t.62 = or i1 %t.60, %t.61, !dbg !11
  %t.63 = select i1 %t.62, float %t.51, float %t.59, !dbg !11
  store float %t.63, ptr %new.slot, !dbg !11
  %t.64 = load float, ptr %total.slot, !dbg !12
  %t.65 = load float, ptr %peak.slot, !dbg !12
  %t.66 = load float, ptr %new.slot, !dbg !12
  %t.67 = fsub float %t.65, %t.66, !dbg !12
  %t.68 = call float @__nv_expf(float %t.67), !dbg !12
  %t.69 = fmul float %t.64, %t.68, !dbg !12
  %t.70 = load i64, ptr %r.slot, !dbg !12
  %t.71 = load i64, ptr %c.slot, !dbg !12
  %t.72 = mul i64 %t.70, %x_s0, !dbg !12
  %t.73 = add i64 %x_off, %t.72, !dbg !12
  %t.74 = mul i64 %t.71, %x_s1, !dbg !12
  %t.75 = add i64 %t.73, %t.74, !dbg !12
  %t.76 = getelementptr float, ptr addrspace(1) %x, i64 %t.75, !dbg !12
  %t.77 = load float, ptr addrspace(1) %t.76, align 4, !dbg !12
  %t.78 = load float, ptr %new.slot, !dbg !12
  %t.79 = fsub float %t.77, %t.78, !dbg !12
  %t.80 = call float @__nv_expf(float %t.79), !dbg !12
  %t.81 = fadd float %t.69, %t.80, !dbg !12
  store float %t.81, ptr %total.slot, !dbg !12
  %t.82 = load float, ptr %new.slot, !dbg !13
  store float %t.82, ptr %peak.slot, !dbg !13
  %t.83 = load i64, ptr %krn.count.43.slot, !dbg !13
  %t.84 = add i64 %t.83, 1, !dbg !13
  store i64 %t.84, ptr %krn.count.43.slot, !dbg !13
  br label %for.head.45, !dbg !13
for.end.47:
  store i64 %x_n1, ptr %_stop_3_2.slot, !dbg !14
  store i64 0, ptr %krn.count.85.slot, !dbg !14
  %t.86 = load i64, ptr %_stop_3_2.slot, !dbg !14
  br label %for.head.87, !dbg !14
for.head.87:
  %t.90 = load i64, ptr %krn.count.85.slot, !dbg !14
  %t.91 = icmp slt i64 %t.90, %t.86, !dbg !14
  br i1 %t.91, label %for.body.88, label %for.end.89, !dbg !14
for.body.88:
  %t.92 = load i64, ptr %krn.count.85.slot, !dbg !14
  store i64 %t.92, ptr %c_2.slot, !dbg !14
  %t.93 = load i64, ptr %r.slot, !dbg !15
  %t.94 = load i64, ptr %c_2.slot, !dbg !15
  %t.95 = load i64, ptr %r.slot, !dbg !15
  %t.96 = load i64, ptr %c_2.slot, !dbg !15
  %t.97 = mul i64 %t.95, %x_s0, !dbg !15
  %t.98 = add i64 %x_off, %t.97, !dbg !15
  %t.99 = mul i64 %t.96, %x_s1, !dbg !15
  %t.100 = add i64 %t.98, %t.99, !dbg !15
  %t.101 = getelementptr float, ptr addrspace(1) %x, i64 %t.100, !dbg !15
  %t.102 = load float, ptr addrspace(1) %t.101, align 4, !dbg !15
  %t.103 = load float, ptr %peak.slot, !dbg !15
  %t.104 = fsub float %t.102, %t.103, !dbg !15
  %t.105 = load float, ptr %total.slot, !dbg !15
  %t.106 = call float @__nv_logf(float %t.105), !dbg !15
  %t.107 = fsub float %t.104, %t.106, !dbg !15
  %t.108 = mul i64 %t.93, %y_s0, !dbg !15
  %t.109 = add i64 %y_off, %t.108, !dbg !15
  %t.110 = mul i64 %t.94, %y_s1, !dbg !15
  %t.111 = add i64 %t.109, %t.110, !dbg !15
  %t.112 = getelementptr float, ptr addrspace(1) %y, i64 %t.111, !dbg !15
  store float %t.107, ptr addrspace(1) %t.112, align 4, !dbg !15
  %t.113 = load i64, ptr %krn.count.85.slot, !dbg !15
  %t.114 = add i64 %t.113, 1, !dbg !15
  store i64 %t.114, ptr %krn.count.85.slot, !dbg !15
  br label %for.head.87, !dbg !15
for.end.89:
  %t.115 = load i64, ptr %r.slot, !dbg !7
  %t.116 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.117 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.118 = mul i32 %t.116, %t.117, !dbg !7
  %t.119 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z(), !dbg !7
  %t.120 = mul i32 %t.118, %t.119, !dbg !7
  %t.121 = zext i32 %t.120 to i64, !dbg !7
  %t.122 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.123 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.124 = mul i32 %t.122, %t.123, !dbg !7
  %t.125 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.126 = mul i32 %t.124, %t.125, !dbg !7
  %t.127 = zext i32 %t.126 to i64, !dbg !7
  %t.128 = mul i64 %t.121, %t.127, !dbg !7
  %t.129 = add i64 %t.115, %t.128, !dbg !7
  store i64 %t.129, ptr %r.slot, !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!16}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_024_log_softmax/_krn.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_024_log_softmax")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "log_softmax_rows", scope: !1, file: !1, line: 12, type: !4, scopeLine: 12, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 12, column: 1, scope: !5)
!7 = !DILocation(line: 13, column: 5, scope: !5)
!8 = !DILocation(line: 14, column: 9, scope: !5)
!9 = !DILocation(line: 15, column: 9, scope: !5)
!10 = !DILocation(line: 16, column: 9, scope: !5)
!11 = !DILocation(line: 17, column: 13, scope: !5)
!12 = !DILocation(line: 18, column: 13, scope: !5)
!13 = !DILocation(line: 19, column: 13, scope: !5)
!14 = !DILocation(line: 20, column: 9, scope: !5)
!15 = !DILocation(line: 21, column: 13, scope: !5)
!16 = !{ptr @log_softmax_rows, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
