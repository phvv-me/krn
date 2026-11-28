; krn 0.0.1, kernel sum_exp_middle, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare float @__nv_expf(float)
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()

define ptx_kernel void @sum_exp_middle(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_n2, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_s2.arg, i64 %x_off, ptr addrspace(1) readonly nocapture %peak, i64 %peak_n0, i64 %peak_n1, i64 %peak_n2, i64 %peak_s0.arg, i64 %peak_s1.arg, i64 %peak_s2.arg, i64 %peak_off, ptr addrspace(1) noalias nocapture %total, i64 %total_n0, i64 %total_n1, i64 %total_n2, i64 %total_s0.arg, i64 %total_s1.arg, i64 %total_s2.arg, i64 %total_off) !dbg !5 {
krn.entry:
  %total_s2 = add i64 0, 1
  %total_s1 = mul i64 %total_s2, %total_n2
  %total_s0 = mul i64 %total_s1, %total_n1
  %peak_s2 = add i64 0, 1
  %peak_s1 = mul i64 %peak_s2, %peak_n2
  %peak_s0 = mul i64 %peak_s1, %peak_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %_element_2.slot = alloca i32, !dbg !6
  %b.slot = alloca i32, !dbg !6
  %top.box0.low.slot = alloca i64, !dbg !6
  %top.box0.high.slot = alloca i64, !dbg !6
  %top.box1.low.slot = alloca i64, !dbg !6
  %top.box1.high.slot = alloca i64, !dbg !6
  %krn.tile.axis.18.slot = alloca i64, !dbg !6
  %krn.tile.axis.25.slot = alloca i64, !dbg !6
  %acc.box0.low.slot = alloca i64, !dbg !6
  %acc.box0.high.slot = alloca i64, !dbg !6
  %acc.box1.low.slot = alloca i64, !dbg !6
  %acc.box1.high.slot = alloca i64, !dbg !6
  %krn.count.75.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.92.slot = alloca i64, !dbg !6
  %krn.tile.axis.144.slot = alloca i64, !dbg !6
  %krn.tile.axis.151.slot = alloca i64, !dbg !6
  %krn.lane.acc.170.slot = alloca float, !dbg !6
  %krn.lane.acc.267.slot = alloca i32, !dbg !6
  %krn.count.363.slot = alloca i64, !dbg !6
  %krn.count.405.slot = alloca i64, !dbg !6
  %top.slot = alloca [64 x float], !dbg !6
  %top.valid.slot = alloca [64 x i1], !dbg !6
  %acc.slot = alloca [1 x float], !dbg !6
  %acc.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.143.slot = alloca [64 x float], !dbg !6
  %krn.table.143.valid.slot = alloca [64 x i1], !dbg !6
  %top.local = addrspacecast ptr %top.slot to ptr addrspace(5), !dbg !6
  %top.valid.local = addrspacecast ptr %top.valid.slot to ptr addrspace(5), !dbg !6
  %acc.local = addrspacecast ptr %acc.slot to ptr addrspace(5), !dbg !6
  %acc.valid.local = addrspacecast ptr %acc.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.143.local = addrspacecast ptr %krn.table.143.slot to ptr addrspace(5), !dbg !6
  %krn.table.143.valid.local = addrspacecast ptr %krn.table.143.valid.slot to ptr addrspace(5), !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  store i32 %t.1, ptr %_element_2.slot, !dbg !7
  %t.2 = load i32, ptr %_element_2.slot, !dbg !8
  store i32 %t.2, ptr %b.slot, !dbg !8
  %t.3 = icmp slt i64 0, 0, !dbg !9
  %t.4 = sub i64 0, 0, !dbg !9
  %t.5 = select i1 %t.3, i64 %t.4, i64 0, !dbg !9
  %t.6 = sub i64 %peak_n1, 0, !dbg !9
  %t.7 = icmp slt i64 1, %t.6, !dbg !9
  %t.8 = select i1 %t.7, i64 1, i64 %t.6, !dbg !9
  %t.9 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !9
  %t.10 = zext i32 %t.9 to i64, !dbg !9
  %t.11 = mul i64 %t.10, 64, !dbg !9
  %t.12 = icmp slt i64 %t.11, 0, !dbg !9
  %t.13 = sub i64 0, %t.11, !dbg !9
  %t.14 = select i1 %t.12, i64 %t.13, i64 0, !dbg !9
  %t.15 = sub i64 %peak_n2, %t.11, !dbg !9
  %t.16 = icmp slt i64 64, %t.15, !dbg !9
  %t.17 = select i1 %t.16, i64 64, i64 %t.15, !dbg !9
  store i64 %t.5, ptr %top.box0.low.slot, !dbg !9
  store i64 %t.8, ptr %top.box0.high.slot, !dbg !9
  store i64 %t.14, ptr %top.box1.low.slot, !dbg !9
  store i64 %t.17, ptr %top.box1.high.slot, !dbg !9
  store i64 0, ptr %krn.tile.axis.18.slot, !dbg !9
  br label %tile.head.19, !dbg !9
tile.head.19:
  %t.22 = load i64, ptr %krn.tile.axis.18.slot, !dbg !9
  %t.23 = icmp slt i64 %t.22, 1, !dbg !9
  br i1 %t.23, label %tile.body.20, label %tile.end.21, !dbg !9
tile.body.20:
  %t.24 = load i64, ptr %krn.tile.axis.18.slot, !dbg !9
  store i64 0, ptr %krn.tile.axis.25.slot, !dbg !9
  br label %tile.head.26, !dbg !9
tile.head.26:
  %t.29 = load i64, ptr %krn.tile.axis.25.slot, !dbg !9
  %t.30 = icmp slt i64 %t.29, 64, !dbg !9
  br i1 %t.30, label %tile.body.27, label %tile.end.28, !dbg !9
tile.body.27:
  %t.31 = load i64, ptr %krn.tile.axis.25.slot, !dbg !9
  %t.32 = mul i64 %t.24, 64, !dbg !9
  %t.33 = add i64 %t.32, %t.31, !dbg !9
  %t.34 = load i32, ptr %b.slot, !dbg !9
  %t.35 = zext i32 %t.34 to i64, !dbg !9
  %t.36 = icmp ult i64 %t.35, %peak_n0, !dbg !9
  %t.37 = add i64 0, %t.24, !dbg !9
  %t.38 = icmp ult i64 %t.37, %peak_n1, !dbg !9
  %t.39 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !9
  %t.40 = zext i32 %t.39 to i64, !dbg !9
  %t.41 = mul i64 %t.40, 64, !dbg !9
  %t.42 = add i64 %t.41, %t.31, !dbg !9
  %t.43 = icmp ult i64 %t.42, %peak_n2, !dbg !9
  %t.44 = and i1 %t.36, %t.38, !dbg !9
  %t.45 = and i1 %t.44, %t.43, !dbg !9
  br i1 %t.45, label %tile.load.46, label %tile.miss.47, !dbg !9
tile.load.46:
  %t.49 = mul i64 %t.35, %peak_s0, !dbg !9
  %t.50 = add i64 %peak_off, %t.49, !dbg !9
  %t.51 = mul i64 %t.37, %peak_s1, !dbg !9
  %t.52 = add i64 %t.50, %t.51, !dbg !9
  %t.53 = mul i64 %t.42, %peak_s2, !dbg !9
  %t.54 = add i64 %t.52, %t.53, !dbg !9
  %t.55 = getelementptr float, ptr addrspace(1) %peak, i64 %t.54, !dbg !9
  %t.56 = load float, ptr addrspace(1) %t.55, align 4, !dbg !9
  br label %tile.end.48, !dbg !9
tile.miss.47:
  br label %tile.end.48, !dbg !9
tile.end.48:
  %t.57 = phi float [ %t.56, %tile.load.46 ], [ 0x0000000000000000, %tile.miss.47 ], !dbg !9
  %t.58 = getelementptr float, ptr addrspace(5) %top.local, i64 %t.33, !dbg !9
  store float %t.57, ptr addrspace(5) %t.58, align 4, !dbg !9
  %t.59 = getelementptr i1, ptr addrspace(5) %top.valid.local, i64 %t.33, !dbg !9
  store i1 %t.45, ptr addrspace(5) %t.59, align 1, !dbg !9
  %t.60 = load i64, ptr %krn.tile.axis.25.slot, !dbg !9
  %t.61 = add i64 %t.60, 1, !dbg !9
  store i64 %t.61, ptr %krn.tile.axis.25.slot, !dbg !9
  br label %tile.head.26, !dbg !10
tile.end.28:
  %t.62 = load i64, ptr %krn.tile.axis.18.slot, !dbg !9
  %t.63 = add i64 %t.62, 1, !dbg !9
  store i64 %t.63, ptr %krn.tile.axis.18.slot, !dbg !9
  br label %tile.head.19, !dbg !10
tile.end.21:
  store i64 0, ptr %acc.box0.low.slot, !dbg !11
  store i64 1, ptr %acc.box0.high.slot, !dbg !11
  store i64 0, ptr %acc.box1.low.slot, !dbg !11
  store i64 64, ptr %acc.box1.high.slot, !dbg !11
  %t.64 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !11
  %t.65 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !11
  %t.66 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !11
  %t.67 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !11
  %t.68 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !11
  %t.69 = mul i32 %t.65, %t.67, !dbg !11
  %t.70 = mul i32 %t.66, %t.67, !dbg !11
  %t.71 = mul i32 %t.70, %t.68, !dbg !11
  %t.72 = add i32 %t.64, %t.69, !dbg !11
  %t.73 = add i32 %t.72, %t.71, !dbg !11
  %t.74 = zext i32 %t.73 to i64, !dbg !11
  store i64 0, ptr %krn.count.75.slot, !dbg !11
  br label %count.head.76, !dbg !11
count.head.76:
  %t.79 = load i64, ptr %krn.count.75.slot, !dbg !11
  %t.80 = icmp slt i64 %t.79, 1, !dbg !11
  br i1 %t.80, label %count.body.77, label %count.end.78, !dbg !11
count.body.77:
  %t.81 = load i64, ptr %krn.count.75.slot, !dbg !11
  %t.82 = mul i64 %t.81, 128, !dbg !11
  %t.83 = add i64 %t.74, %t.82, !dbg !11
  %t.84 = icmp ult i64 %t.83, 64, !dbg !11
  %t.85 = select i1 %t.84, i64 %t.83, i64 63, !dbg !11
  %t.86 = urem i64 %t.85, 64, !dbg !11
  %t.87 = udiv i64 %t.85, 64, !dbg !11
  %t.88 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.81, !dbg !11
  store float 0x0000000000000000, ptr addrspace(5) %t.88, align 4, !dbg !11
  %t.89 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.81, !dbg !11
  store i1 true, ptr addrspace(5) %t.89, align 1, !dbg !11
  %t.90 = load i64, ptr %krn.count.75.slot, !dbg !11
  %t.91 = add i64 %t.90, 1, !dbg !11
  store i64 %t.91, ptr %krn.count.75.slot, !dbg !11
  br label %count.head.76, !dbg !10
count.end.78:
  store i64 0, ptr %krn.count.92.slot, !dbg !12
  br label %for.head.93, !dbg !12
for.head.93:
  %t.96 = load i64, ptr %krn.count.92.slot, !dbg !12
  %t.97 = icmp slt i64 %t.96, %x_n1, !dbg !12
  br i1 %t.97, label %for.body.94, label %for.end.95, !dbg !12
for.body.94:
  %t.98 = load i64, ptr %krn.count.92.slot, !dbg !12
  store i64 %t.98, ptr %r_start.slot, !dbg !12
  %t.99 = load i64, ptr %acc.box0.low.slot, !dbg !13
  %t.100 = load i64, ptr %acc.box0.high.slot, !dbg !13
  %t.101 = load i64, ptr %acc.box1.low.slot, !dbg !13
  %t.102 = load i64, ptr %acc.box1.high.slot, !dbg !13
  %t.103 = load i64, ptr %r_start.slot, !dbg !13
  %t.104 = icmp slt i64 %t.103, 0, !dbg !13
  %t.105 = sub i64 0, %t.103, !dbg !13
  %t.106 = select i1 %t.104, i64 %t.105, i64 0, !dbg !13
  %t.107 = sub i64 %x_n1, %t.103, !dbg !13
  %t.108 = icmp slt i64 64, %t.107, !dbg !13
  %t.109 = select i1 %t.108, i64 64, i64 %t.107, !dbg !13
  %t.110 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.111 = zext i32 %t.110 to i64, !dbg !13
  %t.112 = mul i64 %t.111, 64, !dbg !13
  %t.113 = icmp slt i64 %t.112, 0, !dbg !13
  %t.114 = sub i64 0, %t.112, !dbg !13
  %t.115 = select i1 %t.113, i64 %t.114, i64 0, !dbg !13
  %t.116 = sub i64 %x_n2, %t.112, !dbg !13
  %t.117 = icmp slt i64 64, %t.116, !dbg !13
  %t.118 = select i1 %t.117, i64 64, i64 %t.116, !dbg !13
  %t.119 = load i64, ptr %top.box0.low.slot, !dbg !13
  %t.120 = load i64, ptr %top.box0.high.slot, !dbg !13
  %t.121 = load i64, ptr %top.box1.low.slot, !dbg !13
  %t.122 = load i64, ptr %top.box1.high.slot, !dbg !13
  %t.123 = icmp slt i64 %t.119, %t.120, !dbg !13
  %t.124 = select i1 %t.123, i64 64, i64 0, !dbg !13
  %t.125 = icmp sgt i64 %t.106, 0, !dbg !13
  %t.126 = select i1 %t.125, i64 %t.106, i64 0, !dbg !13
  %t.127 = icmp slt i64 %t.124, %t.109, !dbg !13
  %t.128 = select i1 %t.127, i64 %t.124, i64 %t.109, !dbg !13
  %t.129 = icmp sgt i64 %t.115, %t.121, !dbg !13
  %t.130 = select i1 %t.129, i64 %t.115, i64 %t.121, !dbg !13
  %t.131 = icmp slt i64 %t.122, %t.118, !dbg !13
  %t.132 = select i1 %t.131, i64 %t.122, i64 %t.118, !dbg !13
  %t.133 = icmp slt i64 %t.126, %t.128, !dbg !13
  %t.134 = select i1 %t.133, i64 1, i64 0, !dbg !13
  %t.135 = icmp sgt i64 %t.99, 0, !dbg !13
  %t.136 = select i1 %t.135, i64 %t.99, i64 0, !dbg !13
  %t.137 = icmp slt i64 %t.134, %t.100, !dbg !13
  %t.138 = select i1 %t.137, i64 %t.134, i64 %t.100, !dbg !13
  %t.139 = icmp sgt i64 %t.101, %t.130, !dbg !13
  %t.140 = select i1 %t.139, i64 %t.101, i64 %t.130, !dbg !13
  %t.141 = icmp slt i64 %t.132, %t.102, !dbg !13
  %t.142 = select i1 %t.141, i64 %t.132, i64 %t.102, !dbg !13
  store i64 %t.136, ptr %acc.box0.low.slot, !dbg !13
  store i64 %t.138, ptr %acc.box0.high.slot, !dbg !13
  store i64 %t.140, ptr %acc.box1.low.slot, !dbg !13
  store i64 %t.142, ptr %acc.box1.high.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.144.slot, !dbg !13
  br label %tile.head.145, !dbg !13
tile.head.145:
  %t.148 = load i64, ptr %krn.tile.axis.144.slot, !dbg !13
  %t.149 = icmp slt i64 %t.148, 1, !dbg !13
  br i1 %t.149, label %tile.body.146, label %tile.end.147, !dbg !13
tile.body.146:
  %t.150 = load i64, ptr %krn.tile.axis.144.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.151.slot, !dbg !13
  br label %tile.head.152, !dbg !13
tile.head.152:
  %t.155 = load i64, ptr %krn.tile.axis.151.slot, !dbg !13
  %t.156 = icmp slt i64 %t.155, 64, !dbg !13
  br i1 %t.156, label %tile.body.153, label %tile.end.154, !dbg !13
tile.body.153:
  %t.157 = load i64, ptr %krn.tile.axis.151.slot, !dbg !13
  %t.158 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.159 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.160 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.161 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.162 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.163 = mul i32 %t.159, %t.161, !dbg !13
  %t.164 = mul i32 %t.160, %t.161, !dbg !13
  %t.165 = mul i32 %t.164, %t.162, !dbg !13
  %t.166 = add i32 %t.158, %t.163, !dbg !13
  %t.167 = add i32 %t.166, %t.165, !dbg !13
  %t.168 = zext i32 %t.167 to i64, !dbg !13
  %t.169 = trunc i64 %t.168 to i32, !dbg !13
  store float 0x8000000000000000, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.171 = icmp ult i64 %t.168, 64, !dbg !13
  %t.172 = select i1 %t.171, i64 %t.168, i64 0, !dbg !13
  %t.173 = load i32, ptr %b.slot, !dbg !13
  %t.174 = zext i32 %t.173 to i64, !dbg !13
  %t.175 = icmp ult i64 %t.174, %x_n0, !dbg !13
  %t.176 = load i64, ptr %r_start.slot, !dbg !13
  %t.177 = add i64 %t.176, %t.172, !dbg !13
  %t.178 = icmp ult i64 %t.177, %x_n1, !dbg !13
  %t.179 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.180 = zext i32 %t.179 to i64, !dbg !13
  %t.181 = mul i64 %t.180, 64, !dbg !13
  %t.182 = add i64 %t.181, %t.157, !dbg !13
  %t.183 = icmp ult i64 %t.182, %x_n2, !dbg !13
  %t.184 = and i1 %t.175, %t.178, !dbg !13
  %t.185 = and i1 %t.184, %t.183, !dbg !13
  br i1 %t.185, label %tile.load.186, label %tile.miss.187, !dbg !13
tile.load.186:
  %t.189 = mul i64 %t.174, %x_s0, !dbg !13
  %t.190 = add i64 %x_off, %t.189, !dbg !13
  %t.191 = mul i64 %t.177, %x_s1, !dbg !13
  %t.192 = add i64 %t.190, %t.191, !dbg !13
  %t.193 = mul i64 %t.182, %x_s2, !dbg !13
  %t.194 = add i64 %t.192, %t.193, !dbg !13
  %t.195 = getelementptr float, ptr addrspace(1) %x, i64 %t.194, !dbg !13
  %t.196 = load float, ptr addrspace(1) %t.195, align 4, !dbg !13
  br label %tile.end.188, !dbg !13
tile.miss.187:
  br label %tile.end.188, !dbg !13
tile.end.188:
  %t.197 = phi float [ %t.196, %tile.load.186 ], [ 0x0000000000000000, %tile.miss.187 ], !dbg !13
  %t.198 = mul i64 0, 64, !dbg !13
  %t.199 = add i64 %t.198, %t.157, !dbg !13
  %t.200 = getelementptr float, ptr addrspace(5) %top.local, i64 %t.199, !dbg !13
  %t.201 = getelementptr i1, ptr addrspace(5) %top.valid.local, i64 %t.199, !dbg !13
  %t.202 = load float, ptr addrspace(5) %t.200, align 4, !dbg !13
  %t.203 = load i1, ptr addrspace(5) %t.201, align 1, !dbg !13
  %t.204 = fsub float %t.197, %t.202, !dbg !13
  %t.205 = and i1 %t.185, %t.203, !dbg !13
  %t.206 = call float @__nv_expf(float %t.204), !dbg !13
  %t.207 = and i1 %t.205, %t.171, !dbg !13
  %t.208 = and i1 %t.207, %t.171, !dbg !13
  %t.209 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.210 = fadd float %t.209, %t.206, !dbg !13
  %t.211 = select i1 %t.208, float %t.210, float %t.209, !dbg !13
  store float %t.211, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.212 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.213 = bitcast float %t.212 to i32, !dbg !13
  %t.214 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.213, i32 16, i32 31), !dbg !13
  %t.215 = bitcast i32 %t.214 to float, !dbg !13
  %t.216 = fadd float %t.212, %t.215, !dbg !13
  store float %t.216, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.217 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.218 = bitcast float %t.217 to i32, !dbg !13
  %t.219 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.218, i32 8, i32 31), !dbg !13
  %t.220 = bitcast i32 %t.219 to float, !dbg !13
  %t.221 = fadd float %t.217, %t.220, !dbg !13
  store float %t.221, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.222 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.223 = bitcast float %t.222 to i32, !dbg !13
  %t.224 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.223, i32 4, i32 31), !dbg !13
  %t.225 = bitcast i32 %t.224 to float, !dbg !13
  %t.226 = fadd float %t.222, %t.225, !dbg !13
  store float %t.226, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.227 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.228 = bitcast float %t.227 to i32, !dbg !13
  %t.229 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.228, i32 2, i32 31), !dbg !13
  %t.230 = bitcast i32 %t.229 to float, !dbg !13
  %t.231 = fadd float %t.227, %t.230, !dbg !13
  store float %t.231, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.232 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.233 = bitcast float %t.232 to i32, !dbg !13
  %t.234 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.233, i32 1, i32 31), !dbg !13
  %t.235 = bitcast i32 %t.234 to float, !dbg !13
  %t.236 = fadd float %t.232, %t.235, !dbg !13
  store float %t.236, ptr %krn.lane.acc.170.slot, !dbg !13
  %t.237 = lshr i32 %t.169, 5, !dbg !13
  %t.238 = and i32 %t.169, 31, !dbg !13
  %t.239 = icmp eq i32 %t.238, 0, !dbg !13
  br i1 %t.239, label %lane.lead.240, label %lane.merged.241, !dbg !13
lane.lead.240:
  %t.242 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.237, !dbg !13
  %t.243 = load float, ptr %krn.lane.acc.170.slot, !dbg !13
  store float %t.243, ptr addrspace(3) %t.242, align 4, !dbg !13
  br label %lane.merged.241, !dbg !13
lane.merged.241:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.244 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !13
  %t.245 = load float, ptr addrspace(3) %t.244, align 4, !dbg !13
  %t.246 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !13
  %t.247 = load float, ptr addrspace(3) %t.246, align 4, !dbg !13
  %t.248 = fadd float %t.245, %t.247, !dbg !13
  %t.249 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !13
  %t.250 = load float, ptr addrspace(3) %t.249, align 4, !dbg !13
  %t.251 = fadd float %t.248, %t.250, !dbg !13
  %t.252 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !13
  %t.253 = load float, ptr addrspace(3) %t.252, align 4, !dbg !13
  %t.254 = fadd float %t.251, %t.253, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.255 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.256 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.257 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.258 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.259 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.260 = mul i32 %t.256, %t.258, !dbg !13
  %t.261 = mul i32 %t.257, %t.258, !dbg !13
  %t.262 = mul i32 %t.261, %t.259, !dbg !13
  %t.263 = add i32 %t.255, %t.260, !dbg !13
  %t.264 = add i32 %t.263, %t.262, !dbg !13
  %t.265 = zext i32 %t.264 to i64, !dbg !13
  %t.266 = trunc i64 %t.265 to i32, !dbg !13
  store i32 0, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.268 = icmp ult i64 %t.265, 64, !dbg !13
  %t.269 = select i1 %t.268, i64 %t.265, i64 0, !dbg !13
  %t.270 = load i32, ptr %b.slot, !dbg !13
  %t.271 = zext i32 %t.270 to i64, !dbg !13
  %t.272 = icmp ult i64 %t.271, %x_n0, !dbg !13
  %t.273 = load i64, ptr %r_start.slot, !dbg !13
  %t.274 = add i64 %t.273, %t.269, !dbg !13
  %t.275 = icmp ult i64 %t.274, %x_n1, !dbg !13
  %t.276 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.277 = zext i32 %t.276 to i64, !dbg !13
  %t.278 = mul i64 %t.277, 64, !dbg !13
  %t.279 = add i64 %t.278, %t.157, !dbg !13
  %t.280 = icmp ult i64 %t.279, %x_n2, !dbg !13
  %t.281 = and i1 %t.272, %t.275, !dbg !13
  %t.282 = and i1 %t.281, %t.280, !dbg !13
  br i1 %t.282, label %tile.load.283, label %tile.miss.284, !dbg !13
tile.load.283:
  %t.286 = mul i64 %t.271, %x_s0, !dbg !13
  %t.287 = add i64 %x_off, %t.286, !dbg !13
  %t.288 = mul i64 %t.274, %x_s1, !dbg !13
  %t.289 = add i64 %t.287, %t.288, !dbg !13
  %t.290 = mul i64 %t.279, %x_s2, !dbg !13
  %t.291 = add i64 %t.289, %t.290, !dbg !13
  %t.292 = getelementptr float, ptr addrspace(1) %x, i64 %t.291, !dbg !13
  %t.293 = load float, ptr addrspace(1) %t.292, align 4, !dbg !13
  br label %tile.end.285, !dbg !13
tile.miss.284:
  br label %tile.end.285, !dbg !13
tile.end.285:
  %t.294 = phi float [ %t.293, %tile.load.283 ], [ 0x0000000000000000, %tile.miss.284 ], !dbg !13
  %t.295 = mul i64 0, 64, !dbg !13
  %t.296 = add i64 %t.295, %t.157, !dbg !13
  %t.297 = getelementptr float, ptr addrspace(5) %top.local, i64 %t.296, !dbg !13
  %t.298 = getelementptr i1, ptr addrspace(5) %top.valid.local, i64 %t.296, !dbg !13
  %t.299 = load float, ptr addrspace(5) %t.297, align 4, !dbg !13
  %t.300 = load i1, ptr addrspace(5) %t.298, align 1, !dbg !13
  %t.301 = fsub float %t.294, %t.299, !dbg !13
  %t.302 = and i1 %t.282, %t.300, !dbg !13
  %t.303 = call float @__nv_expf(float %t.301), !dbg !13
  %t.304 = zext i1 %t.302 to i32, !dbg !13
  %t.305 = and i1 %t.268, %t.268, !dbg !13
  %t.306 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.307 = add i32 %t.306, %t.304, !dbg !13
  %t.308 = select i1 %t.305, i32 %t.307, i32 %t.306, !dbg !13
  store i32 %t.308, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.309 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.310 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.309, i32 16, i32 31), !dbg !13
  %t.311 = add i32 %t.309, %t.310, !dbg !13
  store i32 %t.311, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.312 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.313 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.312, i32 8, i32 31), !dbg !13
  %t.314 = add i32 %t.312, %t.313, !dbg !13
  store i32 %t.314, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.315 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.316 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.315, i32 4, i32 31), !dbg !13
  %t.317 = add i32 %t.315, %t.316, !dbg !13
  store i32 %t.317, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.318 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.319 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.318, i32 2, i32 31), !dbg !13
  %t.320 = add i32 %t.318, %t.319, !dbg !13
  store i32 %t.320, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.321 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.322 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.321, i32 1, i32 31), !dbg !13
  %t.323 = add i32 %t.321, %t.322, !dbg !13
  store i32 %t.323, ptr %krn.lane.acc.267.slot, !dbg !13
  %t.324 = lshr i32 %t.266, 5, !dbg !13
  %t.325 = and i32 %t.266, 31, !dbg !13
  %t.326 = icmp eq i32 %t.325, 0, !dbg !13
  br i1 %t.326, label %lane.lead.327, label %lane.merged.328, !dbg !13
lane.lead.327:
  %t.329 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.324, !dbg !13
  %t.330 = load i32, ptr %krn.lane.acc.267.slot, !dbg !13
  store i32 %t.330, ptr addrspace(3) %t.329, align 4, !dbg !13
  br label %lane.merged.328, !dbg !13
lane.merged.328:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.331 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !13
  %t.332 = load i32, ptr addrspace(3) %t.331, align 4, !dbg !13
  %t.333 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !13
  %t.334 = load i32, ptr addrspace(3) %t.333, align 4, !dbg !13
  %t.335 = add i32 %t.332, %t.334, !dbg !13
  %t.336 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !13
  %t.337 = load i32, ptr addrspace(3) %t.336, align 4, !dbg !13
  %t.338 = add i32 %t.335, %t.337, !dbg !13
  %t.339 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !13
  %t.340 = load i32, ptr addrspace(3) %t.339, align 4, !dbg !13
  %t.341 = add i32 %t.338, %t.340, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.342 = icmp ne i32 %t.341, 0, !dbg !13
  %t.343 = select i1 %t.342, float %t.254, float 0x0000000000000000, !dbg !13
  %t.344 = mul i64 %t.150, 64, !dbg !13
  %t.345 = add i64 %t.344, %t.157, !dbg !13
  %t.346 = getelementptr float, ptr addrspace(5) %krn.table.143.local, i64 %t.345, !dbg !13
  store float %t.343, ptr addrspace(5) %t.346, align 4, !dbg !13
  %t.347 = getelementptr i1, ptr addrspace(5) %krn.table.143.valid.local, i64 %t.345, !dbg !13
  store i1 %t.342, ptr addrspace(5) %t.347, align 1, !dbg !13
  %t.348 = load i64, ptr %krn.tile.axis.151.slot, !dbg !13
  %t.349 = add i64 %t.348, 1, !dbg !13
  store i64 %t.349, ptr %krn.tile.axis.151.slot, !dbg !13
  br label %tile.head.152, !dbg !10
tile.end.154:
  %t.350 = load i64, ptr %krn.tile.axis.144.slot, !dbg !13
  %t.351 = add i64 %t.350, 1, !dbg !13
  store i64 %t.351, ptr %krn.tile.axis.144.slot, !dbg !13
  br label %tile.head.145, !dbg !10
tile.end.147:
  %t.352 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.353 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.354 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.355 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.356 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.357 = mul i32 %t.353, %t.355, !dbg !13
  %t.358 = mul i32 %t.354, %t.355, !dbg !13
  %t.359 = mul i32 %t.358, %t.356, !dbg !13
  %t.360 = add i32 %t.352, %t.357, !dbg !13
  %t.361 = add i32 %t.360, %t.359, !dbg !13
  %t.362 = zext i32 %t.361 to i64, !dbg !13
  store i64 0, ptr %krn.count.363.slot, !dbg !13
  br label %count.head.364, !dbg !13
count.head.364:
  %t.367 = load i64, ptr %krn.count.363.slot, !dbg !13
  %t.368 = icmp slt i64 %t.367, 1, !dbg !13
  br i1 %t.368, label %count.body.365, label %count.end.366, !dbg !13
count.body.365:
  %t.369 = load i64, ptr %krn.count.363.slot, !dbg !13
  %t.370 = mul i64 %t.369, 128, !dbg !13
  %t.371 = add i64 %t.362, %t.370, !dbg !13
  %t.372 = icmp ult i64 %t.371, 64, !dbg !13
  %t.373 = select i1 %t.372, i64 %t.371, i64 63, !dbg !13
  %t.374 = urem i64 %t.373, 64, !dbg !13
  %t.375 = udiv i64 %t.373, 64, !dbg !13
  %t.376 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.369, !dbg !13
  %t.377 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.369, !dbg !13
  %t.378 = load float, ptr addrspace(5) %t.376, align 4, !dbg !13
  %t.379 = load i1, ptr addrspace(5) %t.377, align 1, !dbg !13
  %t.380 = mul i64 0, 64, !dbg !13
  %t.381 = add i64 %t.380, %t.374, !dbg !13
  %t.382 = getelementptr float, ptr addrspace(5) %krn.table.143.local, i64 %t.381, !dbg !13
  %t.383 = getelementptr i1, ptr addrspace(5) %krn.table.143.valid.local, i64 %t.381, !dbg !13
  %t.384 = load float, ptr addrspace(5) %t.382, align 4, !dbg !13
  %t.385 = load i1, ptr addrspace(5) %t.383, align 1, !dbg !13
  %t.386 = fadd float %t.378, %t.384, !dbg !13
  %t.387 = and i1 %t.379, %t.385, !dbg !13
  %t.388 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.369, !dbg !13
  store float %t.386, ptr addrspace(5) %t.388, align 4, !dbg !13
  %t.389 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.369, !dbg !13
  store i1 %t.387, ptr addrspace(5) %t.389, align 1, !dbg !13
  %t.390 = load i64, ptr %krn.count.363.slot, !dbg !13
  %t.391 = add i64 %t.390, 1, !dbg !13
  store i64 %t.391, ptr %krn.count.363.slot, !dbg !13
  br label %count.head.364, !dbg !10
count.end.366:
  %t.392 = load i64, ptr %krn.count.92.slot, !dbg !13
  %t.393 = add i64 %t.392, 64, !dbg !13
  store i64 %t.393, ptr %krn.count.92.slot, !dbg !13
  br label %for.head.93, !dbg !13
for.end.95:
  %t.394 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.395 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.396 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.397 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.398 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.399 = mul i32 %t.395, %t.397, !dbg !14
  %t.400 = mul i32 %t.396, %t.397, !dbg !14
  %t.401 = mul i32 %t.400, %t.398, !dbg !14
  %t.402 = add i32 %t.394, %t.399, !dbg !14
  %t.403 = add i32 %t.402, %t.401, !dbg !14
  %t.404 = zext i32 %t.403 to i64, !dbg !14
  store i64 0, ptr %krn.count.405.slot, !dbg !14
  br label %count.head.406, !dbg !14
count.head.406:
  %t.409 = load i64, ptr %krn.count.405.slot, !dbg !14
  %t.410 = icmp slt i64 %t.409, 1, !dbg !14
  br i1 %t.410, label %count.body.407, label %count.end.408, !dbg !14
count.body.407:
  %t.411 = load i64, ptr %krn.count.405.slot, !dbg !14
  %t.412 = mul i64 %t.411, 128, !dbg !14
  %t.413 = add i64 %t.404, %t.412, !dbg !14
  %t.414 = icmp ult i64 %t.413, 64, !dbg !14
  %t.415 = select i1 %t.414, i64 %t.413, i64 63, !dbg !14
  %t.416 = urem i64 %t.415, 64, !dbg !14
  %t.417 = udiv i64 %t.415, 64, !dbg !14
  %t.418 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.411, !dbg !14
  %t.419 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.411, !dbg !14
  %t.420 = load float, ptr addrspace(5) %t.418, align 4, !dbg !14
  %t.421 = load i1, ptr addrspace(5) %t.419, align 1, !dbg !14
  %t.422 = load i32, ptr %b.slot, !dbg !14
  %t.423 = zext i32 %t.422 to i64, !dbg !14
  %t.424 = icmp ult i64 %t.423, %total_n0, !dbg !14
  %t.425 = add i64 0, %t.417, !dbg !14
  %t.426 = icmp ult i64 %t.425, %total_n1, !dbg !14
  %t.427 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %t.428 = zext i32 %t.427 to i64, !dbg !14
  %t.429 = mul i64 %t.428, 64, !dbg !14
  %t.430 = add i64 %t.429, %t.416, !dbg !14
  %t.431 = icmp ult i64 %t.430, %total_n2, !dbg !14
  %t.432 = and i1 %t.421, %t.414, !dbg !14
  %t.433 = and i1 %t.432, %t.424, !dbg !14
  %t.434 = and i1 %t.433, %t.426, !dbg !14
  %t.435 = and i1 %t.434, %t.431, !dbg !14
  br i1 %t.435, label %guard.taken.436, label %guard.skip.437, !dbg !14
guard.taken.436:
  %t.438 = mul i64 %t.423, %total_s0, !dbg !14
  %t.439 = add i64 %total_off, %t.438, !dbg !14
  %t.440 = mul i64 %t.425, %total_s1, !dbg !14
  %t.441 = add i64 %t.439, %t.440, !dbg !14
  %t.442 = mul i64 %t.430, %total_s2, !dbg !14
  %t.443 = add i64 %t.441, %t.442, !dbg !14
  %t.444 = getelementptr float, ptr addrspace(1) %total, i64 %t.443, !dbg !14
  store float %t.420, ptr addrspace(1) %t.444, align 4, !dbg !14
  br label %guard.skip.437, !dbg !14
guard.skip.437:
  %t.445 = load i64, ptr %krn.count.405.slot, !dbg !14
  %t.446 = add i64 %t.445, 1, !dbg !14
  store i64 %t.446, ptr %krn.count.405.slot, !dbg !14
  br label %count.head.406, !dbg !10
count.end.408:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!15}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "sum_exp_middle", scope: !1, file: !1, line: 33, type: !4, scopeLine: 33, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 33, column: 1, scope: !5)
!7 = !DILocation(line: 36, column: 15, scope: !5)
!8 = !DILocation(line: 36, column: 5, scope: !5)
!9 = !DILocation(line: 37, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 38, column: 5, scope: !5)
!12 = !DILocation(line: 39, column: 5, scope: !5)
!13 = !DILocation(line: 40, column: 9, scope: !5)
!14 = !DILocation(line: 41, column: 5, scope: !5)
!15 = !{ptr @sum_exp_middle, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
