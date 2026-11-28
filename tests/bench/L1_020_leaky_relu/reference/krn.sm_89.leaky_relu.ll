; krn 0.0.1, kernel leaky_relu, target sm_89, as built for the launch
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

define ptx_kernel void @leaky_relu(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %y, i64 %y_n0, i64 %y_n1, i64 %y_s0.arg, i64 %y_s1.arg, i64 %y_off) !dbg !5 {
krn.entry:
  %y_s1 = add i64 0, 1
  %y_s0 = mul i64 %y_s1, %y_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %"items().slot" = alloca i64, !dbg !6
  %r.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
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
  store i64 %t.30, ptr %"items().slot", !dbg !7
  br label %while.head.31, !dbg !7
while.head.31:
  %t.34 = load i64, ptr %"items().slot", !dbg !7
  %t.35 = mul i64 %x_n0, %x_n1, !dbg !7
  %t.36 = icmp slt i64 %t.34, %t.35, !dbg !7
  br i1 %t.36, label %while.body.32, label %while.end.33, !dbg !7
while.body.32:
  %t.37 = load i64, ptr %"items().slot", !dbg !7
  %t.38 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.39 = icmp eq i64 %t.37, -9223372036854775808, !dbg !7
  %t.40 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.41 = and i1 %t.39, %t.40, !dbg !7
  %t.42 = or i1 %t.38, %t.41, !dbg !7
  %t.43 = select i1 %t.42, i64 1, i64 %x_n1, !dbg !7
  %t.44 = sdiv i64 %t.37, %t.43, !dbg !7
  %t.45 = srem i64 %t.37, %t.43, !dbg !7
  %t.46 = xor i64 %t.45, %t.43, !dbg !7
  %t.47 = icmp ne i64 %t.45, 0, !dbg !7
  %t.48 = icmp slt i64 %t.46, 0, !dbg !7
  %t.49 = and i1 %t.47, %t.48, !dbg !7
  %t.50 = sub i64 %t.44, 1, !dbg !7
  %t.51 = select i1 %t.49, i64 %t.50, i64 %t.44, !dbg !7
  store i64 %t.51, ptr %r.slot, !dbg !7
  %t.52 = load i64, ptr %"items().slot", !dbg !7
  %t.53 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.54 = icmp eq i64 %t.52, -9223372036854775808, !dbg !7
  %t.55 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.56 = and i1 %t.54, %t.55, !dbg !7
  %t.57 = or i1 %t.53, %t.56, !dbg !7
  %t.58 = select i1 %t.57, i64 1, i64 %x_n1, !dbg !7
  %t.59 = sdiv i64 %t.52, %t.58, !dbg !7
  %t.60 = srem i64 %t.52, %t.58, !dbg !7
  %t.61 = xor i64 %t.60, %t.58, !dbg !7
  %t.62 = icmp ne i64 %t.60, 0, !dbg !7
  %t.63 = icmp slt i64 %t.61, 0, !dbg !7
  %t.64 = and i1 %t.62, %t.63, !dbg !7
  %t.65 = add i64 %t.60, %t.58, !dbg !7
  %t.66 = select i1 %t.64, i64 %t.65, i64 %t.60, !dbg !7
  store i64 %t.66, ptr %c.slot, !dbg !7
  %t.67 = load i64, ptr %r.slot, !dbg !8
  %t.68 = load i64, ptr %c.slot, !dbg !8
  %t.69 = load i64, ptr %r.slot, !dbg !8
  %t.70 = load i64, ptr %c.slot, !dbg !8
  %t.71 = mul i64 %t.69, %x_s0, !dbg !8
  %t.72 = add i64 %x_off, %t.71, !dbg !8
  %t.73 = mul i64 %t.70, %x_s1, !dbg !8
  %t.74 = add i64 %t.72, %t.73, !dbg !8
  %t.75 = getelementptr float, ptr addrspace(1) %x, i64 %t.74, !dbg !8
  %t.76 = load float, ptr addrspace(1) %t.75, align 4, !dbg !8
  %t.77 = fcmp ogt float %t.76, 0x0000000000000000, !dbg !8
  br i1 %t.77, label %select.then.78, label %select.else.79, !dbg !8
select.then.78:
  %t.81 = load i64, ptr %r.slot, !dbg !8
  %t.82 = load i64, ptr %c.slot, !dbg !8
  %t.83 = mul i64 %t.81, %x_s0, !dbg !8
  %t.84 = add i64 %x_off, %t.83, !dbg !8
  %t.85 = mul i64 %t.82, %x_s1, !dbg !8
  %t.86 = add i64 %t.84, %t.85, !dbg !8
  %t.87 = getelementptr float, ptr addrspace(1) %x, i64 %t.86, !dbg !8
  %t.88 = load float, ptr addrspace(1) %t.87, align 4, !dbg !8
  br label %select.end.80, !dbg !8
select.else.79:
  %t.89 = load i64, ptr %r.slot, !dbg !8
  %t.90 = load i64, ptr %c.slot, !dbg !8
  %t.91 = mul i64 %t.89, %x_s0, !dbg !8
  %t.92 = add i64 %x_off, %t.91, !dbg !8
  %t.93 = mul i64 %t.90, %x_s1, !dbg !8
  %t.94 = add i64 %t.92, %t.93, !dbg !8
  %t.95 = getelementptr float, ptr addrspace(1) %x, i64 %t.94, !dbg !8
  %t.96 = load float, ptr addrspace(1) %t.95, align 4, !dbg !8
  %t.97 = fmul float %t.96, 0x3F847AE140000000, !dbg !8
  br label %select.end.80, !dbg !8
select.end.80:
  %t.98 = phi float [ %t.88, %select.then.78 ], [ %t.97, %select.else.79 ], !dbg !8
  %t.99 = mul i64 %t.67, %y_s0, !dbg !8
  %t.100 = add i64 %y_off, %t.99, !dbg !8
  %t.101 = mul i64 %t.68, %y_s1, !dbg !8
  %t.102 = add i64 %t.100, %t.101, !dbg !8
  %t.103 = getelementptr float, ptr addrspace(1) %y, i64 %t.102, !dbg !8
  store float %t.98, ptr addrspace(1) %t.103, align 4, !dbg !8
  %t.104 = load i64, ptr %"items().slot", !dbg !7
  %t.105 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.106 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.107 = mul i32 %t.105, %t.106, !dbg !7
  %t.108 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.z(), !dbg !7
  %t.109 = mul i32 %t.107, %t.108, !dbg !7
  %t.110 = zext i32 %t.109 to i64, !dbg !7
  %t.111 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.112 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.113 = mul i32 %t.111, %t.112, !dbg !7
  %t.114 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.115 = mul i32 %t.113, %t.114, !dbg !7
  %t.116 = zext i32 %t.115 to i64, !dbg !7
  %t.117 = mul i64 %t.110, %t.116, !dbg !7
  %t.118 = add i64 %t.104, %t.117, !dbg !7
  store i64 %t.118, ptr %"items().slot", !dbg !7
  br label %while.head.31, !dbg !7
while.end.33:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!9}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_020_leaky_relu/_krn.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_020_leaky_relu")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "leaky_relu", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 10, column: 1, scope: !5)
!7 = !DILocation(line: 11, column: 5, scope: !5)
!8 = !DILocation(line: 12, column: 9, scope: !5)
!9 = !{ptr @leaky_relu, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
