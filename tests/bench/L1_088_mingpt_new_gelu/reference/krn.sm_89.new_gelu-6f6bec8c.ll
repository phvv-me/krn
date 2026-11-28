; krn 0.0.1, kernel new_gelu-6f6bec8c, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare float @__nv_tanhf(float)

define ptx_kernel void @new_gelu(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %y, i64 %y_n0, i64 %y_n1, i64 %y_s0, i64 %y_s1, i64 %y_off) !dbg !5 {
krn.entry:
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %cs_start.slot = alloca i64, !dbg !6
  %krn.count.1.slot = alloca i64, !dbg !6
  %v.box0.low.slot = alloca i64, !dbg !6
  %v.box0.high.slot = alloca i64, !dbg !6
  %v.box1.low.slot = alloca i64, !dbg !6
  %v.box1.high.slot = alloca i64, !dbg !6
  %krn.count.35.slot = alloca i64, !dbg !6
  %krn.count.82.slot = alloca i64, !dbg !6
  %v.slot = alloca [32 x float], !dbg !6
  %v.valid.slot = alloca [32 x i1], !dbg !6
  %v.local = addrspacecast ptr %v.slot to ptr addrspace(5), !dbg !6
  %v.valid.local = addrspacecast ptr %v.valid.slot to ptr addrspace(5), !dbg !6
  store i64 0, ptr %krn.count.1.slot, !dbg !7
  br label %for.head.2, !dbg !7
for.head.2:
  %t.5 = load i64, ptr %krn.count.1.slot, !dbg !7
  %t.6 = icmp slt i64 %t.5, %x_n1, !dbg !7
  br i1 %t.6, label %for.body.3, label %for.end.4, !dbg !7
for.body.3:
  %t.7 = load i64, ptr %krn.count.1.slot, !dbg !7
  store i64 %t.7, ptr %cs_start.slot, !dbg !7
  %t.8 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !8
  %t.9 = zext i32 %t.8 to i64, !dbg !8
  %t.10 = mul i64 %t.9, 4, !dbg !8
  %t.11 = icmp slt i64 %t.10, 0, !dbg !8
  %t.12 = sub i64 0, %t.10, !dbg !8
  %t.13 = select i1 %t.11, i64 %t.12, i64 0, !dbg !8
  %t.14 = sub i64 %x_n0, %t.10, !dbg !8
  %t.15 = icmp slt i64 4, %t.14, !dbg !8
  %t.16 = select i1 %t.15, i64 4, i64 %t.14, !dbg !8
  %t.17 = load i64, ptr %cs_start.slot, !dbg !8
  %t.18 = icmp slt i64 %t.17, 0, !dbg !8
  %t.19 = sub i64 0, %t.17, !dbg !8
  %t.20 = select i1 %t.18, i64 %t.19, i64 0, !dbg !8
  %t.21 = sub i64 %x_n1, %t.17, !dbg !8
  %t.22 = icmp slt i64 1024, %t.21, !dbg !8
  %t.23 = select i1 %t.22, i64 1024, i64 %t.21, !dbg !8
  store i64 %t.13, ptr %v.box0.low.slot, !dbg !8
  store i64 %t.16, ptr %v.box0.high.slot, !dbg !8
  store i64 %t.20, ptr %v.box1.low.slot, !dbg !8
  store i64 %t.23, ptr %v.box1.high.slot, !dbg !8
  %t.24 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !8
  %t.25 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !8
  %t.26 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !8
  %t.27 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !8
  %t.28 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !8
  %t.29 = mul i32 %t.25, %t.27, !dbg !8
  %t.30 = mul i32 %t.26, %t.27, !dbg !8
  %t.31 = mul i32 %t.30, %t.28, !dbg !8
  %t.32 = add i32 %t.24, %t.29, !dbg !8
  %t.33 = add i32 %t.32, %t.31, !dbg !8
  %t.34 = zext i32 %t.33 to i64, !dbg !8
  store i64 0, ptr %krn.count.35.slot, !dbg !8
  br label %count.head.36, !dbg !8
count.head.36:
  %t.39 = load i64, ptr %krn.count.35.slot, !dbg !8
  %t.40 = icmp slt i64 %t.39, 32, !dbg !8
  br i1 %t.40, label %count.body.37, label %count.end.38, !dbg !8
count.body.37:
  %t.41 = load i64, ptr %krn.count.35.slot, !dbg !8
  %t.42 = mul i64 %t.41, 128, !dbg !8
  %t.43 = add i64 %t.34, %t.42, !dbg !8
  %t.44 = icmp ult i64 %t.43, 4096, !dbg !8
  %t.45 = select i1 %t.44, i64 %t.43, i64 4095, !dbg !8
  %t.46 = urem i64 %t.45, 1024, !dbg !8
  %t.47 = udiv i64 %t.45, 1024, !dbg !8
  %t.48 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !8
  %t.49 = zext i32 %t.48 to i64, !dbg !8
  %t.50 = mul i64 %t.49, 4, !dbg !8
  %t.51 = add i64 %t.50, %t.47, !dbg !8
  %t.52 = icmp ult i64 %t.51, %x_n0, !dbg !8
  %t.53 = load i64, ptr %cs_start.slot, !dbg !8
  %t.54 = add i64 %t.53, %t.46, !dbg !8
  %t.55 = icmp ult i64 %t.54, %x_n1, !dbg !8
  %t.56 = and i1 %t.52, %t.55, !dbg !8
  br i1 %t.56, label %tile.load.57, label %tile.miss.58, !dbg !8
tile.load.57:
  %t.60 = mul i64 %t.51, %x_s0, !dbg !8
  %t.61 = add i64 %x_off, %t.60, !dbg !8
  %t.62 = mul i64 %t.54, %x_s1, !dbg !8
  %t.63 = add i64 %t.61, %t.62, !dbg !8
  %t.64 = getelementptr float, ptr addrspace(1) %x, i64 %t.63, !dbg !8
  %t.65 = load float, ptr addrspace(1) %t.64, align 4, !dbg !8
  br label %tile.end.59, !dbg !8
tile.miss.58:
  br label %tile.end.59, !dbg !8
tile.end.59:
  %t.66 = phi float [ %t.65, %tile.load.57 ], [ 0x0000000000000000, %tile.miss.58 ], !dbg !8
  %t.67 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.41, !dbg !8
  store float %t.66, ptr addrspace(5) %t.67, align 4, !dbg !8
  %t.68 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.41, !dbg !8
  store i1 %t.56, ptr addrspace(5) %t.68, align 1, !dbg !8
  %t.69 = load i64, ptr %krn.count.35.slot, !dbg !8
  %t.70 = add i64 %t.69, 1, !dbg !8
  store i64 %t.70, ptr %krn.count.35.slot, !dbg !8
  br label %count.head.36, !dbg !9
count.end.38:
  %t.71 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.72 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.73 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.74 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.75 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.76 = mul i32 %t.72, %t.74, !dbg !10
  %t.77 = mul i32 %t.73, %t.74, !dbg !10
  %t.78 = mul i32 %t.77, %t.75, !dbg !10
  %t.79 = add i32 %t.71, %t.76, !dbg !10
  %t.80 = add i32 %t.79, %t.78, !dbg !10
  %t.81 = zext i32 %t.80 to i64, !dbg !10
  store i64 0, ptr %krn.count.82.slot, !dbg !10
  br label %count.head.83, !dbg !10
count.head.83:
  %t.86 = load i64, ptr %krn.count.82.slot, !dbg !10
  %t.87 = icmp slt i64 %t.86, 32, !dbg !10
  br i1 %t.87, label %count.body.84, label %count.end.85, !dbg !10
count.body.84:
  %t.88 = load i64, ptr %krn.count.82.slot, !dbg !10
  %t.89 = mul i64 %t.88, 128, !dbg !10
  %t.90 = add i64 %t.81, %t.89, !dbg !10
  %t.91 = icmp ult i64 %t.90, 4096, !dbg !10
  %t.92 = select i1 %t.91, i64 %t.90, i64 4095, !dbg !10
  %t.93 = urem i64 %t.92, 1024, !dbg !10
  %t.94 = udiv i64 %t.92, 1024, !dbg !10
  %t.95 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.88, !dbg !10
  %t.96 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.88, !dbg !10
  %t.97 = load float, ptr addrspace(5) %t.95, align 4, !dbg !10
  %t.98 = load i1, ptr addrspace(5) %t.96, align 1, !dbg !10
  %t.99 = fmul float 0x3FE0000000000000, %t.97, !dbg !10
  %t.100 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.88, !dbg !10
  %t.101 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.88, !dbg !10
  %t.102 = load float, ptr addrspace(5) %t.100, align 4, !dbg !10
  %t.103 = load i1, ptr addrspace(5) %t.101, align 1, !dbg !10
  %t.104 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.88, !dbg !10
  %t.105 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.88, !dbg !10
  %t.106 = load float, ptr addrspace(5) %t.104, align 4, !dbg !10
  %t.107 = load i1, ptr addrspace(5) %t.105, align 1, !dbg !10
  %t.108 = fmul float 0x3FA6E4E260000000, %t.106, !dbg !10
  %t.109 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.88, !dbg !10
  %t.110 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.88, !dbg !10
  %t.111 = load float, ptr addrspace(5) %t.109, align 4, !dbg !10
  %t.112 = load i1, ptr addrspace(5) %t.110, align 1, !dbg !10
  %t.113 = fmul float %t.108, %t.111, !dbg !10
  %t.114 = and i1 %t.107, %t.112, !dbg !10
  %t.115 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.88, !dbg !10
  %t.116 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.88, !dbg !10
  %t.117 = load float, ptr addrspace(5) %t.115, align 4, !dbg !10
  %t.118 = load i1, ptr addrspace(5) %t.116, align 1, !dbg !10
  %t.119 = fmul float %t.113, %t.117, !dbg !10
  %t.120 = and i1 %t.114, %t.118, !dbg !10
  %t.121 = fadd float %t.102, %t.119, !dbg !10
  %t.122 = and i1 %t.103, %t.120, !dbg !10
  %t.123 = fmul float 0x3FE9884540000000, %t.121, !dbg !10
  %t.124 = call float @__nv_tanhf(float %t.123), !dbg !10
  %t.125 = fadd float 0x3FF0000000000000, %t.124, !dbg !10
  %t.126 = fmul float %t.99, %t.125, !dbg !10
  %t.127 = and i1 %t.98, %t.122, !dbg !10
  %t.128 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.129 = zext i32 %t.128 to i64, !dbg !10
  %t.130 = mul i64 %t.129, 4, !dbg !10
  %t.131 = add i64 %t.130, %t.94, !dbg !10
  %t.132 = icmp ult i64 %t.131, %y_n0, !dbg !10
  %t.133 = load i64, ptr %cs_start.slot, !dbg !10
  %t.134 = add i64 %t.133, %t.93, !dbg !10
  %t.135 = icmp ult i64 %t.134, %y_n1, !dbg !10
  %t.136 = and i1 %t.127, %t.91, !dbg !10
  %t.137 = and i1 %t.136, %t.132, !dbg !10
  %t.138 = and i1 %t.137, %t.135, !dbg !10
  br i1 %t.138, label %guard.taken.139, label %guard.skip.140, !dbg !10
guard.taken.139:
  %t.141 = mul i64 %t.131, %y_s0, !dbg !10
  %t.142 = add i64 %y_off, %t.141, !dbg !10
  %t.143 = mul i64 %t.134, %y_s1, !dbg !10
  %t.144 = add i64 %t.142, %t.143, !dbg !10
  %t.145 = getelementptr float, ptr addrspace(1) %y, i64 %t.144, !dbg !10
  store float %t.126, ptr addrspace(1) %t.145, align 4, !dbg !10
  br label %guard.skip.140, !dbg !10
guard.skip.140:
  %t.146 = load i64, ptr %krn.count.82.slot, !dbg !10
  %t.147 = add i64 %t.146, 1, !dbg !10
  store i64 %t.147, ptr %krn.count.82.slot, !dbg !10
  br label %count.head.83, !dbg !9
count.end.85:
  %t.148 = load i64, ptr %krn.count.1.slot, !dbg !10
  %t.149 = add i64 %t.148, 1024, !dbg !10
  store i64 %t.149, ptr %krn.count.1.slot, !dbg !10
  br label %for.head.2, !dbg !10
for.end.4:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!11}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_088_mingpt_new_gelu/_krn_fast.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_088_mingpt_new_gelu")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "new_gelu", scope: !1, file: !1, line: 14, type: !4, scopeLine: 14, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 14, column: 1, scope: !5)
!7 = !DILocation(line: 17, column: 5, scope: !5)
!8 = !DILocation(line: 18, column: 9, scope: !5)
!9 = !DILocation(line: 0, scope: !5)
!10 = !DILocation(line: 19, column: 9, scope: !5)
!11 = !{ptr @new_gelu, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
