; krn 0.0.1, kernel softmax_middle, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.stage.144 = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.144.valid = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.193 = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.193.valid = internal addrspace(3) global [256 x i8] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare void @llvm.nvvm.barrier0()
declare float @__nv_expf(float)

define ptx_kernel void @softmax_middle(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_n2, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_s2.arg, i64 %x_off, ptr addrspace(1) readonly nocapture %peak, i64 %peak_n0, i64 %peak_n1, i64 %peak_n2, i64 %peak_s0.arg, i64 %peak_s1.arg, i64 %peak_s2.arg, i64 %peak_off, ptr addrspace(1) readonly nocapture %total, i64 %total_n0, i64 %total_n1, i64 %total_n2, i64 %total_s0.arg, i64 %total_s1.arg, i64 %total_s2.arg, i64 %total_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_n2, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_s2.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s2 = add i64 0, 1
  %out_s1 = mul i64 %out_s2, %out_n2
  %out_s0 = mul i64 %out_s1, %out_n1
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
  %krn.count.29.slot = alloca i64, !dbg !6
  %norm.box0.low.slot = alloca i64, !dbg !6
  %norm.box0.high.slot = alloca i64, !dbg !6
  %norm.box1.low.slot = alloca i64, !dbg !6
  %norm.box1.high.slot = alloca i64, !dbg !6
  %krn.count.96.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.137.slot = alloca i64, !dbg !6
  %krn.count.156.slot = alloca i64, !dbg !6
  %krn.count.205.slot = alloca i64, !dbg !6
  %krn.count.253.slot = alloca i64, !dbg !6
  %top.slot = alloca [1 x float], !dbg !6
  %top.valid.slot = alloca [1 x i1], !dbg !6
  %norm.slot = alloca [1 x float], !dbg !6
  %norm.valid.slot = alloca [1 x i1], !dbg !6
  %top.local = addrspacecast ptr %top.slot to ptr addrspace(5), !dbg !6
  %top.valid.local = addrspacecast ptr %top.valid.slot to ptr addrspace(5), !dbg !6
  %norm.local = addrspacecast ptr %norm.slot to ptr addrspace(5), !dbg !6
  %norm.valid.local = addrspacecast ptr %norm.valid.slot to ptr addrspace(5), !dbg !6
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
  %t.18 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !9
  %t.19 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !9
  %t.20 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !9
  %t.21 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !9
  %t.22 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !9
  %t.23 = mul i32 %t.19, %t.21, !dbg !9
  %t.24 = mul i32 %t.20, %t.21, !dbg !9
  %t.25 = mul i32 %t.24, %t.22, !dbg !9
  %t.26 = add i32 %t.18, %t.23, !dbg !9
  %t.27 = add i32 %t.26, %t.25, !dbg !9
  %t.28 = zext i32 %t.27 to i64, !dbg !9
  store i64 0, ptr %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !9
count.head.30:
  %t.33 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, 1, !dbg !9
  br i1 %t.34, label %count.body.31, label %count.end.32, !dbg !9
count.body.31:
  %t.35 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.36 = mul i64 %t.35, 128, !dbg !9
  %t.37 = add i64 %t.28, %t.36, !dbg !9
  %t.38 = icmp ult i64 %t.37, 64, !dbg !9
  %t.39 = select i1 %t.38, i64 %t.37, i64 63, !dbg !9
  %t.40 = urem i64 %t.39, 64, !dbg !9
  %t.41 = udiv i64 %t.39, 64, !dbg !9
  %t.42 = load i32, ptr %b.slot, !dbg !9
  %t.43 = zext i32 %t.42 to i64, !dbg !9
  %t.44 = icmp ult i64 %t.43, %peak_n0, !dbg !9
  %t.45 = add i64 0, %t.41, !dbg !9
  %t.46 = icmp ult i64 %t.45, %peak_n1, !dbg !9
  %t.47 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !9
  %t.48 = zext i32 %t.47 to i64, !dbg !9
  %t.49 = mul i64 %t.48, 64, !dbg !9
  %t.50 = add i64 %t.49, %t.40, !dbg !9
  %t.51 = icmp ult i64 %t.50, %peak_n2, !dbg !9
  %t.52 = and i1 %t.44, %t.46, !dbg !9
  %t.53 = and i1 %t.52, %t.51, !dbg !9
  br i1 %t.53, label %tile.load.54, label %tile.miss.55, !dbg !9
tile.load.54:
  %t.57 = mul i64 %t.43, %peak_s0, !dbg !9
  %t.58 = add i64 %peak_off, %t.57, !dbg !9
  %t.59 = mul i64 %t.45, %peak_s1, !dbg !9
  %t.60 = add i64 %t.58, %t.59, !dbg !9
  %t.61 = mul i64 %t.50, %peak_s2, !dbg !9
  %t.62 = add i64 %t.60, %t.61, !dbg !9
  %t.63 = getelementptr float, ptr addrspace(1) %peak, i64 %t.62, !dbg !9
  %t.64 = load float, ptr addrspace(1) %t.63, align 4, !dbg !9
  br label %tile.end.56, !dbg !9
tile.miss.55:
  br label %tile.end.56, !dbg !9
tile.end.56:
  %t.65 = phi float [ %t.64, %tile.load.54 ], [ 0x0000000000000000, %tile.miss.55 ], !dbg !9
  %t.66 = getelementptr float, ptr addrspace(5) %top.local, i64 %t.35, !dbg !9
  store float %t.65, ptr addrspace(5) %t.66, align 4, !dbg !9
  %t.67 = getelementptr i1, ptr addrspace(5) %top.valid.local, i64 %t.35, !dbg !9
  store i1 %t.53, ptr addrspace(5) %t.67, align 1, !dbg !9
  %t.68 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.69 = add i64 %t.68, 1, !dbg !9
  store i64 %t.69, ptr %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !10
count.end.32:
  %t.70 = icmp slt i64 0, 0, !dbg !11
  %t.71 = sub i64 0, 0, !dbg !11
  %t.72 = select i1 %t.70, i64 %t.71, i64 0, !dbg !11
  %t.73 = sub i64 %total_n1, 0, !dbg !11
  %t.74 = icmp slt i64 1, %t.73, !dbg !11
  %t.75 = select i1 %t.74, i64 1, i64 %t.73, !dbg !11
  %t.76 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !11
  %t.77 = zext i32 %t.76 to i64, !dbg !11
  %t.78 = mul i64 %t.77, 64, !dbg !11
  %t.79 = icmp slt i64 %t.78, 0, !dbg !11
  %t.80 = sub i64 0, %t.78, !dbg !11
  %t.81 = select i1 %t.79, i64 %t.80, i64 0, !dbg !11
  %t.82 = sub i64 %total_n2, %t.78, !dbg !11
  %t.83 = icmp slt i64 64, %t.82, !dbg !11
  %t.84 = select i1 %t.83, i64 64, i64 %t.82, !dbg !11
  store i64 %t.72, ptr %norm.box0.low.slot, !dbg !11
  store i64 %t.75, ptr %norm.box0.high.slot, !dbg !11
  store i64 %t.81, ptr %norm.box1.low.slot, !dbg !11
  store i64 %t.84, ptr %norm.box1.high.slot, !dbg !11
  %t.85 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !11
  %t.86 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !11
  %t.87 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !11
  %t.88 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !11
  %t.89 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !11
  %t.90 = mul i32 %t.86, %t.88, !dbg !11
  %t.91 = mul i32 %t.87, %t.88, !dbg !11
  %t.92 = mul i32 %t.91, %t.89, !dbg !11
  %t.93 = add i32 %t.85, %t.90, !dbg !11
  %t.94 = add i32 %t.93, %t.92, !dbg !11
  %t.95 = zext i32 %t.94 to i64, !dbg !11
  store i64 0, ptr %krn.count.96.slot, !dbg !11
  br label %count.head.97, !dbg !11
count.head.97:
  %t.100 = load i64, ptr %krn.count.96.slot, !dbg !11
  %t.101 = icmp slt i64 %t.100, 1, !dbg !11
  br i1 %t.101, label %count.body.98, label %count.end.99, !dbg !11
count.body.98:
  %t.102 = load i64, ptr %krn.count.96.slot, !dbg !11
  %t.103 = mul i64 %t.102, 128, !dbg !11
  %t.104 = add i64 %t.95, %t.103, !dbg !11
  %t.105 = icmp ult i64 %t.104, 64, !dbg !11
  %t.106 = select i1 %t.105, i64 %t.104, i64 63, !dbg !11
  %t.107 = urem i64 %t.106, 64, !dbg !11
  %t.108 = udiv i64 %t.106, 64, !dbg !11
  %t.109 = load i32, ptr %b.slot, !dbg !11
  %t.110 = zext i32 %t.109 to i64, !dbg !11
  %t.111 = icmp ult i64 %t.110, %total_n0, !dbg !11
  %t.112 = add i64 0, %t.108, !dbg !11
  %t.113 = icmp ult i64 %t.112, %total_n1, !dbg !11
  %t.114 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !11
  %t.115 = zext i32 %t.114 to i64, !dbg !11
  %t.116 = mul i64 %t.115, 64, !dbg !11
  %t.117 = add i64 %t.116, %t.107, !dbg !11
  %t.118 = icmp ult i64 %t.117, %total_n2, !dbg !11
  %t.119 = and i1 %t.111, %t.113, !dbg !11
  %t.120 = and i1 %t.119, %t.118, !dbg !11
  br i1 %t.120, label %tile.load.121, label %tile.miss.122, !dbg !11
tile.load.121:
  %t.124 = mul i64 %t.110, %total_s0, !dbg !11
  %t.125 = add i64 %total_off, %t.124, !dbg !11
  %t.126 = mul i64 %t.112, %total_s1, !dbg !11
  %t.127 = add i64 %t.125, %t.126, !dbg !11
  %t.128 = mul i64 %t.117, %total_s2, !dbg !11
  %t.129 = add i64 %t.127, %t.128, !dbg !11
  %t.130 = getelementptr float, ptr addrspace(1) %total, i64 %t.129, !dbg !11
  %t.131 = load float, ptr addrspace(1) %t.130, align 4, !dbg !11
  br label %tile.end.123, !dbg !11
tile.miss.122:
  br label %tile.end.123, !dbg !11
tile.end.123:
  %t.132 = phi float [ %t.131, %tile.load.121 ], [ 0x0000000000000000, %tile.miss.122 ], !dbg !11
  %t.133 = getelementptr float, ptr addrspace(5) %norm.local, i64 %t.102, !dbg !11
  store float %t.132, ptr addrspace(5) %t.133, align 4, !dbg !11
  %t.134 = getelementptr i1, ptr addrspace(5) %norm.valid.local, i64 %t.102, !dbg !11
  store i1 %t.120, ptr addrspace(5) %t.134, align 1, !dbg !11
  %t.135 = load i64, ptr %krn.count.96.slot, !dbg !11
  %t.136 = add i64 %t.135, 1, !dbg !11
  store i64 %t.136, ptr %krn.count.96.slot, !dbg !11
  br label %count.head.97, !dbg !10
count.end.99:
  store i64 0, ptr %krn.count.137.slot, !dbg !12
  br label %for.head.138, !dbg !12
for.head.138:
  %t.141 = load i64, ptr %krn.count.137.slot, !dbg !12
  %t.142 = icmp slt i64 %t.141, %x_n1, !dbg !12
  br i1 %t.142, label %for.body.139, label %for.end.140, !dbg !12
for.body.139:
  %t.143 = load i64, ptr %krn.count.137.slot, !dbg !12
  store i64 %t.143, ptr %r_start.slot, !dbg !12
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.145 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.146 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.147 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.148 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.149 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.150 = mul i32 %t.146, %t.148, !dbg !13
  %t.151 = mul i32 %t.147, %t.148, !dbg !13
  %t.152 = mul i32 %t.151, %t.149, !dbg !13
  %t.153 = add i32 %t.145, %t.150, !dbg !13
  %t.154 = add i32 %t.153, %t.152, !dbg !13
  %t.155 = zext i32 %t.154 to i64, !dbg !13
  store i64 0, ptr %krn.count.156.slot, !dbg !13
  br label %count.head.157, !dbg !13
count.head.157:
  %t.160 = load i64, ptr %krn.count.156.slot, !dbg !13
  %t.161 = icmp slt i64 %t.160, 1, !dbg !13
  br i1 %t.161, label %count.body.158, label %count.end.159, !dbg !13
count.body.158:
  %t.162 = load i64, ptr %krn.count.156.slot, !dbg !13
  %t.163 = mul i64 %t.162, 128, !dbg !13
  %t.164 = add i64 %t.155, %t.163, !dbg !13
  %t.165 = icmp ult i64 %t.164, 64, !dbg !13
  %t.166 = select i1 %t.165, i64 %t.164, i64 63, !dbg !13
  %t.167 = urem i64 %t.166, 64, !dbg !13
  %t.168 = udiv i64 %t.166, 64, !dbg !13
  %t.169 = getelementptr float, ptr addrspace(5) %top.local, i64 %t.162, !dbg !13
  %t.170 = getelementptr i1, ptr addrspace(5) %top.valid.local, i64 %t.162, !dbg !13
  %t.171 = load float, ptr addrspace(5) %t.169, align 4, !dbg !13
  %t.172 = load i1, ptr addrspace(5) %t.170, align 1, !dbg !13
  br i1 %t.165, label %stage.store.173, label %stage.skip.174, !dbg !13
stage.store.173:
  %t.175 = mul i64 %t.168, 256, !dbg !13
  %t.176 = mul i64 %t.167, 4, !dbg !13
  %t.177 = add i64 %t.175, %t.176, !dbg !13
  %t.178 = lshr i64 %t.177, 2, !dbg !13
  %t.179 = and i64 %t.177, 3, !dbg !13
  %t.180 = shl i64 %t.178, 2, !dbg !13
  %t.181 = add i64 %t.180, %t.179, !dbg !13
  %t.182 = getelementptr i8, ptr addrspace(3) @krn.stage.144, i64 %t.181, !dbg !13
  store float %t.171, ptr addrspace(3) %t.182, align 4, !dbg !13
  %t.183 = mul i64 %t.168, 256, !dbg !13
  %t.184 = mul i64 %t.167, 4, !dbg !13
  %t.185 = add i64 %t.183, %t.184, !dbg !13
  %t.186 = lshr i64 %t.185, 2, !dbg !13
  %t.187 = and i64 %t.185, 3, !dbg !13
  %t.188 = shl i64 %t.186, 2, !dbg !13
  %t.189 = add i64 %t.188, %t.187, !dbg !13
  %t.190 = getelementptr i8, ptr addrspace(3) @krn.stage.144.valid, i64 %t.189, !dbg !13
  store i1 %t.172, ptr addrspace(3) %t.190, align 1, !dbg !13
  br label %stage.skip.174, !dbg !13
stage.skip.174:
  %t.191 = load i64, ptr %krn.count.156.slot, !dbg !13
  %t.192 = add i64 %t.191, 1, !dbg !13
  store i64 %t.192, ptr %krn.count.156.slot, !dbg !13
  br label %count.head.157, !dbg !10
count.end.159:
  call void @llvm.nvvm.barrier0(), !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.194 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.195 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.196 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.197 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.198 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.199 = mul i32 %t.195, %t.197, !dbg !13
  %t.200 = mul i32 %t.196, %t.197, !dbg !13
  %t.201 = mul i32 %t.200, %t.198, !dbg !13
  %t.202 = add i32 %t.194, %t.199, !dbg !13
  %t.203 = add i32 %t.202, %t.201, !dbg !13
  %t.204 = zext i32 %t.203 to i64, !dbg !13
  store i64 0, ptr %krn.count.205.slot, !dbg !13
  br label %count.head.206, !dbg !13
count.head.206:
  %t.209 = load i64, ptr %krn.count.205.slot, !dbg !13
  %t.210 = icmp slt i64 %t.209, 1, !dbg !13
  br i1 %t.210, label %count.body.207, label %count.end.208, !dbg !13
count.body.207:
  %t.211 = load i64, ptr %krn.count.205.slot, !dbg !13
  %t.212 = mul i64 %t.211, 128, !dbg !13
  %t.213 = add i64 %t.204, %t.212, !dbg !13
  %t.214 = icmp ult i64 %t.213, 64, !dbg !13
  %t.215 = select i1 %t.214, i64 %t.213, i64 63, !dbg !13
  %t.216 = urem i64 %t.215, 64, !dbg !13
  %t.217 = udiv i64 %t.215, 64, !dbg !13
  %t.218 = getelementptr float, ptr addrspace(5) %norm.local, i64 %t.211, !dbg !13
  %t.219 = getelementptr i1, ptr addrspace(5) %norm.valid.local, i64 %t.211, !dbg !13
  %t.220 = load float, ptr addrspace(5) %t.218, align 4, !dbg !13
  %t.221 = load i1, ptr addrspace(5) %t.219, align 1, !dbg !13
  br i1 %t.214, label %stage.store.222, label %stage.skip.223, !dbg !13
stage.store.222:
  %t.224 = mul i64 %t.217, 256, !dbg !13
  %t.225 = mul i64 %t.216, 4, !dbg !13
  %t.226 = add i64 %t.224, %t.225, !dbg !13
  %t.227 = lshr i64 %t.226, 2, !dbg !13
  %t.228 = and i64 %t.226, 3, !dbg !13
  %t.229 = shl i64 %t.227, 2, !dbg !13
  %t.230 = add i64 %t.229, %t.228, !dbg !13
  %t.231 = getelementptr i8, ptr addrspace(3) @krn.stage.193, i64 %t.230, !dbg !13
  store float %t.220, ptr addrspace(3) %t.231, align 4, !dbg !13
  %t.232 = mul i64 %t.217, 256, !dbg !13
  %t.233 = mul i64 %t.216, 4, !dbg !13
  %t.234 = add i64 %t.232, %t.233, !dbg !13
  %t.235 = lshr i64 %t.234, 2, !dbg !13
  %t.236 = and i64 %t.234, 3, !dbg !13
  %t.237 = shl i64 %t.235, 2, !dbg !13
  %t.238 = add i64 %t.237, %t.236, !dbg !13
  %t.239 = getelementptr i8, ptr addrspace(3) @krn.stage.193.valid, i64 %t.238, !dbg !13
  store i1 %t.221, ptr addrspace(3) %t.239, align 1, !dbg !13
  br label %stage.skip.223, !dbg !13
stage.skip.223:
  %t.240 = load i64, ptr %krn.count.205.slot, !dbg !13
  %t.241 = add i64 %t.240, 1, !dbg !13
  store i64 %t.241, ptr %krn.count.205.slot, !dbg !13
  br label %count.head.206, !dbg !10
count.end.208:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.242 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.243 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.244 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.245 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.246 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.247 = mul i32 %t.243, %t.245, !dbg !13
  %t.248 = mul i32 %t.244, %t.245, !dbg !13
  %t.249 = mul i32 %t.248, %t.246, !dbg !13
  %t.250 = add i32 %t.242, %t.247, !dbg !13
  %t.251 = add i32 %t.250, %t.249, !dbg !13
  %t.252 = zext i32 %t.251 to i64, !dbg !13
  store i64 0, ptr %krn.count.253.slot, !dbg !13
  br label %count.head.254, !dbg !13
count.head.254:
  %t.257 = load i64, ptr %krn.count.253.slot, !dbg !13
  %t.258 = icmp slt i64 %t.257, 32, !dbg !13
  br i1 %t.258, label %count.body.255, label %count.end.256, !dbg !13
count.body.255:
  %t.259 = load i64, ptr %krn.count.253.slot, !dbg !13
  %t.260 = mul i64 %t.259, 128, !dbg !13
  %t.261 = add i64 %t.252, %t.260, !dbg !13
  %t.262 = icmp ult i64 %t.261, 4096, !dbg !13
  %t.263 = select i1 %t.262, i64 %t.261, i64 4095, !dbg !13
  %t.264 = urem i64 %t.263, 64, !dbg !13
  %t.265 = udiv i64 %t.263, 64, !dbg !13
  %t.266 = load i32, ptr %b.slot, !dbg !13
  %t.267 = zext i32 %t.266 to i64, !dbg !13
  %t.268 = icmp ult i64 %t.267, %x_n0, !dbg !13
  %t.269 = load i64, ptr %r_start.slot, !dbg !13
  %t.270 = add i64 %t.269, %t.265, !dbg !13
  %t.271 = icmp ult i64 %t.270, %x_n1, !dbg !13
  %t.272 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.273 = zext i32 %t.272 to i64, !dbg !13
  %t.274 = mul i64 %t.273, 64, !dbg !13
  %t.275 = add i64 %t.274, %t.264, !dbg !13
  %t.276 = icmp ult i64 %t.275, %x_n2, !dbg !13
  %t.277 = and i1 %t.268, %t.271, !dbg !13
  %t.278 = and i1 %t.277, %t.276, !dbg !13
  br i1 %t.278, label %tile.load.279, label %tile.miss.280, !dbg !13
tile.load.279:
  %t.282 = mul i64 %t.267, %x_s0, !dbg !13
  %t.283 = add i64 %x_off, %t.282, !dbg !13
  %t.284 = mul i64 %t.270, %x_s1, !dbg !13
  %t.285 = add i64 %t.283, %t.284, !dbg !13
  %t.286 = mul i64 %t.275, %x_s2, !dbg !13
  %t.287 = add i64 %t.285, %t.286, !dbg !13
  %t.288 = getelementptr float, ptr addrspace(1) %x, i64 %t.287, !dbg !13
  %t.289 = load float, ptr addrspace(1) %t.288, align 4, !dbg !13
  br label %tile.end.281, !dbg !13
tile.miss.280:
  br label %tile.end.281, !dbg !13
tile.end.281:
  %t.290 = phi float [ %t.289, %tile.load.279 ], [ 0x0000000000000000, %tile.miss.280 ], !dbg !13
  %t.291 = mul i64 0, 256, !dbg !13
  %t.292 = mul i64 %t.264, 4, !dbg !13
  %t.293 = add i64 %t.291, %t.292, !dbg !13
  %t.294 = lshr i64 %t.293, 2, !dbg !13
  %t.295 = and i64 %t.293, 3, !dbg !13
  %t.296 = shl i64 %t.294, 2, !dbg !13
  %t.297 = add i64 %t.296, %t.295, !dbg !13
  %t.298 = getelementptr i8, ptr addrspace(3) @krn.stage.144, i64 %t.297, !dbg !13
  %t.299 = load float, ptr addrspace(3) %t.298, align 4, !dbg !13
  %t.300 = mul i64 0, 256, !dbg !13
  %t.301 = mul i64 %t.264, 4, !dbg !13
  %t.302 = add i64 %t.300, %t.301, !dbg !13
  %t.303 = lshr i64 %t.302, 2, !dbg !13
  %t.304 = and i64 %t.302, 3, !dbg !13
  %t.305 = shl i64 %t.303, 2, !dbg !13
  %t.306 = add i64 %t.305, %t.304, !dbg !13
  %t.307 = getelementptr i8, ptr addrspace(3) @krn.stage.144.valid, i64 %t.306, !dbg !13
  %t.308 = load i1, ptr addrspace(3) %t.307, align 1, !dbg !13
  %t.309 = fsub float %t.290, %t.299, !dbg !13
  %t.310 = and i1 %t.278, %t.308, !dbg !13
  %t.311 = call float @__nv_expf(float %t.309), !dbg !13
  %t.312 = mul i64 0, 256, !dbg !13
  %t.313 = mul i64 %t.264, 4, !dbg !13
  %t.314 = add i64 %t.312, %t.313, !dbg !13
  %t.315 = lshr i64 %t.314, 2, !dbg !13
  %t.316 = and i64 %t.314, 3, !dbg !13
  %t.317 = shl i64 %t.315, 2, !dbg !13
  %t.318 = add i64 %t.317, %t.316, !dbg !13
  %t.319 = getelementptr i8, ptr addrspace(3) @krn.stage.193, i64 %t.318, !dbg !13
  %t.320 = load float, ptr addrspace(3) %t.319, align 4, !dbg !13
  %t.321 = mul i64 0, 256, !dbg !13
  %t.322 = mul i64 %t.264, 4, !dbg !13
  %t.323 = add i64 %t.321, %t.322, !dbg !13
  %t.324 = lshr i64 %t.323, 2, !dbg !13
  %t.325 = and i64 %t.323, 3, !dbg !13
  %t.326 = shl i64 %t.324, 2, !dbg !13
  %t.327 = add i64 %t.326, %t.325, !dbg !13
  %t.328 = getelementptr i8, ptr addrspace(3) @krn.stage.193.valid, i64 %t.327, !dbg !13
  %t.329 = load i1, ptr addrspace(3) %t.328, align 1, !dbg !13
  %t.330 = fdiv float %t.311, %t.320, !dbg !13
  %t.331 = and i1 %t.310, %t.329, !dbg !13
  %t.332 = load i32, ptr %b.slot, !dbg !13
  %t.333 = zext i32 %t.332 to i64, !dbg !13
  %t.334 = icmp ult i64 %t.333, %out_n0, !dbg !13
  %t.335 = load i64, ptr %r_start.slot, !dbg !13
  %t.336 = add i64 %t.335, %t.265, !dbg !13
  %t.337 = icmp ult i64 %t.336, %out_n1, !dbg !13
  %t.338 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.339 = zext i32 %t.338 to i64, !dbg !13
  %t.340 = mul i64 %t.339, 64, !dbg !13
  %t.341 = add i64 %t.340, %t.264, !dbg !13
  %t.342 = icmp ult i64 %t.341, %out_n2, !dbg !13
  %t.343 = and i1 %t.331, %t.262, !dbg !13
  %t.344 = and i1 %t.343, %t.334, !dbg !13
  %t.345 = and i1 %t.344, %t.337, !dbg !13
  %t.346 = and i1 %t.345, %t.342, !dbg !13
  br i1 %t.346, label %guard.taken.347, label %guard.skip.348, !dbg !13
guard.taken.347:
  %t.349 = mul i64 %t.333, %out_s0, !dbg !13
  %t.350 = add i64 %out_off, %t.349, !dbg !13
  %t.351 = mul i64 %t.336, %out_s1, !dbg !13
  %t.352 = add i64 %t.350, %t.351, !dbg !13
  %t.353 = mul i64 %t.341, %out_s2, !dbg !13
  %t.354 = add i64 %t.352, %t.353, !dbg !13
  %t.355 = getelementptr float, ptr addrspace(1) %out, i64 %t.354, !dbg !13
  store float %t.330, ptr addrspace(1) %t.355, align 4, !dbg !13
  br label %guard.skip.348, !dbg !13
guard.skip.348:
  %t.356 = load i64, ptr %krn.count.253.slot, !dbg !13
  %t.357 = add i64 %t.356, 1, !dbg !13
  store i64 %t.357, ptr %krn.count.253.slot, !dbg !13
  br label %count.head.254, !dbg !10
count.end.256:
  %t.358 = load i64, ptr %krn.count.137.slot, !dbg !13
  %t.359 = add i64 %t.358, 64, !dbg !13
  store i64 %t.359, ptr %krn.count.137.slot, !dbg !13
  br label %for.head.138, !dbg !13
for.end.140:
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
!5 = distinct !DISubprogram(name: "softmax_middle", scope: !1, file: !1, line: 45, type: !4, scopeLine: 45, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 45, column: 1, scope: !5)
!7 = !DILocation(line: 51, column: 15, scope: !5)
!8 = !DILocation(line: 51, column: 5, scope: !5)
!9 = !DILocation(line: 52, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 53, column: 5, scope: !5)
!12 = !DILocation(line: 54, column: 5, scope: !5)
!13 = !DILocation(line: 55, column: 9, scope: !5)
!14 = !{ptr @softmax_middle, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
