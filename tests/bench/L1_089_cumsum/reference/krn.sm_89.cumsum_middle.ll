; krn 0.0.1, kernel cumsum_middle, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()

define ptx_kernel void @cumsum_middle(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_n2, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_s2.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_n2, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_s2.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s2 = add i64 0, 1
  %out_s1 = mul i64 %out_s2, %out_n2
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %_element_2.slot = alloca i32, !dbg !6
  %b.slot = alloca i32, !dbg !6
  %carry.box0.low.slot = alloca i64, !dbg !6
  %carry.box0.high.slot = alloca i64, !dbg !6
  %carry.box1.low.slot = alloca i64, !dbg !6
  %carry.box1.high.slot = alloca i64, !dbg !6
  %krn.count.14.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.31.slot = alloca i64, !dbg !6
  %krn.count.77.slot = alloca i64, !dbg !6
  %krn.count.136.slot = alloca i64, !dbg !6
  %carry.slot = alloca [1 x float], !dbg !6
  %carry.valid.slot = alloca [1 x i1], !dbg !6
  %carry.local = addrspacecast ptr %carry.slot to ptr addrspace(5), !dbg !6
  %carry.valid.local = addrspacecast ptr %carry.valid.slot to ptr addrspace(5), !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  store i32 %t.1, ptr %_element_2.slot, !dbg !7
  %t.2 = load i32, ptr %_element_2.slot, !dbg !8
  store i32 %t.2, ptr %b.slot, !dbg !8
  store i64 0, ptr %carry.box0.low.slot, !dbg !9
  store i64 1, ptr %carry.box0.high.slot, !dbg !9
  store i64 0, ptr %carry.box1.low.slot, !dbg !9
  store i64 64, ptr %carry.box1.high.slot, !dbg !9
  %t.3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !9
  %t.4 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !9
  %t.5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !9
  %t.6 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !9
  %t.7 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !9
  %t.8 = mul i32 %t.4, %t.6, !dbg !9
  %t.9 = mul i32 %t.5, %t.6, !dbg !9
  %t.10 = mul i32 %t.9, %t.7, !dbg !9
  %t.11 = add i32 %t.3, %t.8, !dbg !9
  %t.12 = add i32 %t.11, %t.10, !dbg !9
  %t.13 = zext i32 %t.12 to i64, !dbg !9
  store i64 0, ptr %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !9
count.head.15:
  %t.18 = load i64, ptr %krn.count.14.slot, !dbg !9
  %t.19 = icmp slt i64 %t.18, 1, !dbg !9
  br i1 %t.19, label %count.body.16, label %count.end.17, !dbg !9
count.body.16:
  %t.20 = load i64, ptr %krn.count.14.slot, !dbg !9
  %t.21 = mul i64 %t.20, 128, !dbg !9
  %t.22 = add i64 %t.13, %t.21, !dbg !9
  %t.23 = icmp ult i64 %t.22, 64, !dbg !9
  %t.24 = select i1 %t.23, i64 %t.22, i64 63, !dbg !9
  %t.25 = urem i64 %t.24, 64, !dbg !9
  %t.26 = udiv i64 %t.24, 64, !dbg !9
  %t.27 = getelementptr float, ptr addrspace(5) %carry.local, i64 %t.20, !dbg !9
  store float 0x0000000000000000, ptr addrspace(5) %t.27, align 4, !dbg !9
  %t.28 = getelementptr i1, ptr addrspace(5) %carry.valid.local, i64 %t.20, !dbg !9
  store i1 true, ptr addrspace(5) %t.28, align 1, !dbg !9
  %t.29 = load i64, ptr %krn.count.14.slot, !dbg !9
  %t.30 = add i64 %t.29, 1, !dbg !9
  store i64 %t.30, ptr %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !10
count.end.17:
  store i64 0, ptr %krn.count.31.slot, !dbg !11
  br label %for.head.32, !dbg !11
for.head.32:
  %t.35 = load i64, ptr %krn.count.31.slot, !dbg !11
  %t.36 = icmp slt i64 %t.35, %x_n1, !dbg !11
  br i1 %t.36, label %for.body.33, label %for.end.34, !dbg !11
for.body.33:
  %t.37 = load i64, ptr %krn.count.31.slot, !dbg !11
  store i64 %t.37, ptr %r_start.slot, !dbg !11
  %t.38 = load i64, ptr %carry.box0.low.slot, !dbg !12
  %t.39 = load i64, ptr %carry.box0.high.slot, !dbg !12
  %t.40 = load i64, ptr %carry.box1.low.slot, !dbg !12
  %t.41 = load i64, ptr %carry.box1.high.slot, !dbg !12
  %t.42 = load i64, ptr %r_start.slot, !dbg !12
  %t.43 = icmp slt i64 %t.42, 0, !dbg !12
  %t.44 = sub i64 0, %t.42, !dbg !12
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !12
  %t.46 = sub i64 %x_n1, %t.42, !dbg !12
  %t.47 = icmp slt i64 1, %t.46, !dbg !12
  %t.48 = select i1 %t.47, i64 1, i64 %t.46, !dbg !12
  %t.49 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.50 = zext i32 %t.49 to i64, !dbg !12
  %t.51 = mul i64 %t.50, 64, !dbg !12
  %t.52 = icmp slt i64 %t.51, 0, !dbg !12
  %t.53 = sub i64 0, %t.51, !dbg !12
  %t.54 = select i1 %t.52, i64 %t.53, i64 0, !dbg !12
  %t.55 = sub i64 %x_n2, %t.51, !dbg !12
  %t.56 = icmp slt i64 64, %t.55, !dbg !12
  %t.57 = select i1 %t.56, i64 64, i64 %t.55, !dbg !12
  %t.58 = icmp sgt i64 %t.38, %t.45, !dbg !12
  %t.59 = select i1 %t.58, i64 %t.38, i64 %t.45, !dbg !12
  %t.60 = icmp slt i64 %t.48, %t.39, !dbg !12
  %t.61 = select i1 %t.60, i64 %t.48, i64 %t.39, !dbg !12
  %t.62 = icmp sgt i64 %t.40, %t.54, !dbg !12
  %t.63 = select i1 %t.62, i64 %t.40, i64 %t.54, !dbg !12
  %t.64 = icmp slt i64 %t.57, %t.41, !dbg !12
  %t.65 = select i1 %t.64, i64 %t.57, i64 %t.41, !dbg !12
  store i64 %t.59, ptr %carry.box0.low.slot, !dbg !12
  store i64 %t.61, ptr %carry.box0.high.slot, !dbg !12
  store i64 %t.63, ptr %carry.box1.low.slot, !dbg !12
  store i64 %t.65, ptr %carry.box1.high.slot, !dbg !12
  %t.66 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.67 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.68 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.69 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.70 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.71 = mul i32 %t.67, %t.69, !dbg !12
  %t.72 = mul i32 %t.68, %t.69, !dbg !12
  %t.73 = mul i32 %t.72, %t.70, !dbg !12
  %t.74 = add i32 %t.66, %t.71, !dbg !12
  %t.75 = add i32 %t.74, %t.73, !dbg !12
  %t.76 = zext i32 %t.75 to i64, !dbg !12
  store i64 0, ptr %krn.count.77.slot, !dbg !12
  br label %count.head.78, !dbg !12
count.head.78:
  %t.81 = load i64, ptr %krn.count.77.slot, !dbg !12
  %t.82 = icmp slt i64 %t.81, 1, !dbg !12
  br i1 %t.82, label %count.body.79, label %count.end.80, !dbg !12
count.body.79:
  %t.83 = load i64, ptr %krn.count.77.slot, !dbg !12
  %t.84 = mul i64 %t.83, 128, !dbg !12
  %t.85 = add i64 %t.76, %t.84, !dbg !12
  %t.86 = icmp ult i64 %t.85, 64, !dbg !12
  %t.87 = select i1 %t.86, i64 %t.85, i64 63, !dbg !12
  %t.88 = urem i64 %t.87, 64, !dbg !12
  %t.89 = udiv i64 %t.87, 64, !dbg !12
  %t.90 = getelementptr float, ptr addrspace(5) %carry.local, i64 %t.83, !dbg !12
  %t.91 = getelementptr i1, ptr addrspace(5) %carry.valid.local, i64 %t.83, !dbg !12
  %t.92 = load float, ptr addrspace(5) %t.90, align 4, !dbg !12
  %t.93 = load i1, ptr addrspace(5) %t.91, align 1, !dbg !12
  %t.94 = load i32, ptr %b.slot, !dbg !12
  %t.95 = zext i32 %t.94 to i64, !dbg !12
  %t.96 = icmp ult i64 %t.95, %x_n0, !dbg !12
  %t.97 = load i64, ptr %r_start.slot, !dbg !12
  %t.98 = add i64 %t.97, 0, !dbg !12
  %t.99 = icmp ult i64 %t.98, %x_n1, !dbg !12
  %t.100 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.101 = zext i32 %t.100 to i64, !dbg !12
  %t.102 = mul i64 %t.101, 64, !dbg !12
  %t.103 = add i64 %t.102, %t.88, !dbg !12
  %t.104 = icmp ult i64 %t.103, %x_n2, !dbg !12
  %t.105 = and i1 %t.96, %t.99, !dbg !12
  %t.106 = and i1 %t.105, %t.104, !dbg !12
  br i1 %t.106, label %tile.load.107, label %tile.miss.108, !dbg !12
tile.load.107:
  %t.110 = mul i64 %t.95, %x_s0, !dbg !12
  %t.111 = add i64 %x_off, %t.110, !dbg !12
  %t.112 = mul i64 %t.98, %x_s1, !dbg !12
  %t.113 = add i64 %t.111, %t.112, !dbg !12
  %t.114 = mul i64 %t.103, %x_s2, !dbg !12
  %t.115 = add i64 %t.113, %t.114, !dbg !12
  %t.116 = getelementptr float, ptr addrspace(1) %x, i64 %t.115, !dbg !12
  %t.117 = load float, ptr addrspace(1) %t.116, align 4, !dbg !12
  br label %tile.end.109, !dbg !12
tile.miss.108:
  br label %tile.end.109, !dbg !12
tile.end.109:
  %t.118 = phi float [ %t.117, %tile.load.107 ], [ 0x0000000000000000, %tile.miss.108 ], !dbg !12
  %t.119 = fadd float %t.92, %t.118, !dbg !12
  %t.120 = and i1 %t.93, %t.106, !dbg !12
  %t.121 = getelementptr float, ptr addrspace(5) %carry.local, i64 %t.83, !dbg !12
  store float %t.119, ptr addrspace(5) %t.121, align 4, !dbg !12
  %t.122 = getelementptr i1, ptr addrspace(5) %carry.valid.local, i64 %t.83, !dbg !12
  store i1 %t.120, ptr addrspace(5) %t.122, align 1, !dbg !12
  %t.123 = load i64, ptr %krn.count.77.slot, !dbg !12
  %t.124 = add i64 %t.123, 1, !dbg !12
  store i64 %t.124, ptr %krn.count.77.slot, !dbg !12
  br label %count.head.78, !dbg !10
count.end.80:
  %t.125 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.126 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.127 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.128 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.129 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.130 = mul i32 %t.126, %t.128, !dbg !13
  %t.131 = mul i32 %t.127, %t.128, !dbg !13
  %t.132 = mul i32 %t.131, %t.129, !dbg !13
  %t.133 = add i32 %t.125, %t.130, !dbg !13
  %t.134 = add i32 %t.133, %t.132, !dbg !13
  %t.135 = zext i32 %t.134 to i64, !dbg !13
  store i64 0, ptr %krn.count.136.slot, !dbg !13
  br label %count.head.137, !dbg !13
count.head.137:
  %t.140 = load i64, ptr %krn.count.136.slot, !dbg !13
  %t.141 = icmp slt i64 %t.140, 1, !dbg !13
  br i1 %t.141, label %count.body.138, label %count.end.139, !dbg !13
count.body.138:
  %t.142 = load i64, ptr %krn.count.136.slot, !dbg !13
  %t.143 = mul i64 %t.142, 128, !dbg !13
  %t.144 = add i64 %t.135, %t.143, !dbg !13
  %t.145 = icmp ult i64 %t.144, 64, !dbg !13
  %t.146 = select i1 %t.145, i64 %t.144, i64 63, !dbg !13
  %t.147 = urem i64 %t.146, 64, !dbg !13
  %t.148 = udiv i64 %t.146, 64, !dbg !13
  %t.149 = getelementptr float, ptr addrspace(5) %carry.local, i64 %t.142, !dbg !13
  %t.150 = getelementptr i1, ptr addrspace(5) %carry.valid.local, i64 %t.142, !dbg !13
  %t.151 = load float, ptr addrspace(5) %t.149, align 4, !dbg !13
  %t.152 = load i1, ptr addrspace(5) %t.150, align 1, !dbg !13
  %t.153 = load i32, ptr %b.slot, !dbg !13
  %t.154 = zext i32 %t.153 to i64, !dbg !13
  %t.155 = icmp ult i64 %t.154, %out_n0, !dbg !13
  %t.156 = load i64, ptr %r_start.slot, !dbg !13
  %t.157 = add i64 %t.156, %t.148, !dbg !13
  %t.158 = icmp ult i64 %t.157, %out_n1, !dbg !13
  %t.159 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.160 = zext i32 %t.159 to i64, !dbg !13
  %t.161 = mul i64 %t.160, 64, !dbg !13
  %t.162 = add i64 %t.161, %t.147, !dbg !13
  %t.163 = icmp ult i64 %t.162, %out_n2, !dbg !13
  %t.164 = and i1 %t.152, %t.145, !dbg !13
  %t.165 = and i1 %t.164, %t.155, !dbg !13
  %t.166 = and i1 %t.165, %t.158, !dbg !13
  %t.167 = and i1 %t.166, %t.163, !dbg !13
  br i1 %t.167, label %guard.taken.168, label %guard.skip.169, !dbg !13
guard.taken.168:
  %t.170 = mul i64 %t.154, %out_s0, !dbg !13
  %t.171 = add i64 %out_off, %t.170, !dbg !13
  %t.172 = mul i64 %t.157, %out_s1, !dbg !13
  %t.173 = add i64 %t.171, %t.172, !dbg !13
  %t.174 = mul i64 %t.162, %out_s2, !dbg !13
  %t.175 = add i64 %t.173, %t.174, !dbg !13
  %t.176 = getelementptr float, ptr addrspace(1) %out, i64 %t.175, !dbg !13
  store float %t.151, ptr addrspace(1) %t.176, align 4, !dbg !13
  br label %guard.skip.169, !dbg !13
guard.skip.169:
  %t.177 = load i64, ptr %krn.count.136.slot, !dbg !13
  %t.178 = add i64 %t.177, 1, !dbg !13
  store i64 %t.178, ptr %krn.count.136.slot, !dbg !13
  br label %count.head.137, !dbg !10
count.end.139:
  %t.179 = load i64, ptr %krn.count.31.slot, !dbg !13
  %t.180 = add i64 %t.179, 1, !dbg !13
  store i64 %t.180, ptr %krn.count.31.slot, !dbg !13
  br label %for.head.32, !dbg !13
for.end.34:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!14}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "cumsum_middle", scope: !1, file: !1, line: 59, type: !4, scopeLine: 59, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 59, column: 1, scope: !5)
!7 = !DILocation(line: 60, column: 15, scope: !5)
!8 = !DILocation(line: 60, column: 5, scope: !5)
!9 = !DILocation(line: 61, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 62, column: 5, scope: !5)
!12 = !DILocation(line: 63, column: 9, scope: !5)
!13 = !DILocation(line: 64, column: 9, scope: !5)
!14 = !{ptr @cumsum_middle, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
