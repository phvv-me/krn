; krn 0.0.1, kernel matmul_epilogue, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.stage.36 = internal addrspace(3) global [512 x i8] undef, align 16
@krn.stage.93 = internal addrspace(3) global [512 x i8] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare void @llvm.nvvm.barrier0()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare float @llvm.fma.f32(float, float, float)

define ptx_kernel void @matmul_epilogue(ptr addrspace(1) readonly nocapture %a, i64 %a_n0, i64 %a_n1, i64 %a_s0.arg, i64 %a_s1.arg, i64 %a_off, ptr addrspace(1) readonly nocapture %b, i64 %b_n0, i64 %b_n1, i64 %b_s0.arg, i64 %b_s1.arg, i64 %b_off, ptr addrspace(1) readonly nocapture %bias, i64 %bias_n0, i64 %bias_s0.arg, i64 %bias_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_off) !dbg !5 {
krn.entry:
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %bias_s0 = add i64 0, 1
  %b_s1 = add i64 0, 1
  %b_s0 = mul i64 %b_s1, %b_n1
  %a_s1 = add i64 0, 1
  %a_s0 = mul i64 %a_s1, %a_n1
  %acc.box0.low.slot = alloca i64, !dbg !6
  %acc.box0.high.slot = alloca i64, !dbg !6
  %acc.box1.low.slot = alloca i64, !dbg !6
  %acc.box1.high.slot = alloca i64, !dbg !6
  %krn.count.12.slot = alloca i64, !dbg !6
  %ks_start.slot = alloca i64, !dbg !6
  %krn.count.29.slot = alloca i64, !dbg !6
  %krn.count.48.slot = alloca i64, !dbg !6
  %krn.count.105.slot = alloca i64, !dbg !6
  %krn.count.197.slot = alloca i64, !dbg !6
  %product.sum.222.slot = alloca float, !dbg !6
  %krn.tile.axis.223.slot = alloca i64, !dbg !6
  %krn.count.319.slot = alloca i64, !dbg !6
  %acc.slot = alloca [2 x float], !dbg !6
  %acc.valid.slot = alloca [2 x i1], !dbg !6
  %acc.local = addrspacecast ptr %acc.slot to ptr addrspace(5), !dbg !6
  %acc.valid.local = addrspacecast ptr %acc.valid.slot to ptr addrspace(5), !dbg !6
  store i64 0, ptr %acc.box0.low.slot, !dbg !7
  store i64 16, ptr %acc.box0.high.slot, !dbg !7
  store i64 0, ptr %acc.box1.low.slot, !dbg !7
  store i64 16, ptr %acc.box1.high.slot, !dbg !7
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !7
  %t.2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !7
  %t.3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !7
  %t.4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  store i64 0, ptr %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !7
count.head.13:
  %t.16 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.17 = icmp slt i64 %t.16, 2, !dbg !7
  br i1 %t.17, label %count.body.14, label %count.end.15, !dbg !7
count.body.14:
  %t.18 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.19 = mul i64 %t.18, 128, !dbg !7
  %t.20 = add i64 %t.11, %t.19, !dbg !7
  %t.21 = icmp ult i64 %t.20, 256, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 255, !dbg !7
  %t.23 = urem i64 %t.22, 16, !dbg !7
  %t.24 = udiv i64 %t.22, 16, !dbg !7
  %t.25 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.18, !dbg !7
  store float 0x0000000000000000, ptr addrspace(5) %t.25, align 4, !dbg !7
  %t.26 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.18, !dbg !7
  store i1 true, ptr addrspace(5) %t.26, align 1, !dbg !7
  %t.27 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.28 = add i64 %t.27, 1, !dbg !7
  store i64 %t.28, ptr %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !8
count.end.15:
  store i64 0, ptr %krn.count.29.slot, !dbg !9
  br label %for.head.30, !dbg !9
for.head.30:
  %t.33 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, %a_n1, !dbg !9
  br i1 %t.34, label %for.body.31, label %for.end.32, !dbg !9
for.body.31:
  %t.35 = load i64, ptr %krn.count.29.slot, !dbg !9
  store i64 %t.35, ptr %ks_start.slot, !dbg !9
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.37 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.38 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.39 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.40 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.41 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.42 = mul i32 %t.38, %t.40, !dbg !10
  %t.43 = mul i32 %t.39, %t.40, !dbg !10
  %t.44 = mul i32 %t.43, %t.41, !dbg !10
  %t.45 = add i32 %t.37, %t.42, !dbg !10
  %t.46 = add i32 %t.45, %t.44, !dbg !10
  %t.47 = zext i32 %t.46 to i64, !dbg !10
  store i64 0, ptr %krn.count.48.slot, !dbg !10
  br label %count.head.49, !dbg !10
count.head.49:
  %t.52 = load i64, ptr %krn.count.48.slot, !dbg !10
  %t.53 = icmp slt i64 %t.52, 1, !dbg !10
  br i1 %t.53, label %count.body.50, label %count.end.51, !dbg !10
count.body.50:
  %t.54 = load i64, ptr %krn.count.48.slot, !dbg !10
  %t.55 = mul i64 %t.54, 128, !dbg !10
  %t.56 = add i64 %t.47, %t.55, !dbg !10
  %t.57 = icmp ult i64 %t.56, 128, !dbg !10
  %t.58 = select i1 %t.57, i64 %t.56, i64 127, !dbg !10
  %t.59 = urem i64 %t.58, 8, !dbg !10
  %t.60 = udiv i64 %t.58, 8, !dbg !10
  %t.61 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !10
  %t.62 = zext i32 %t.61 to i64, !dbg !10
  %t.63 = mul i64 %t.62, 16, !dbg !10
  %t.64 = add i64 %t.63, %t.60, !dbg !10
  %t.65 = icmp ult i64 %t.64, %a_n0, !dbg !10
  %t.66 = load i64, ptr %ks_start.slot, !dbg !10
  %t.67 = add i64 %t.66, %t.59, !dbg !10
  %t.68 = icmp ult i64 %t.67, %a_n1, !dbg !10
  %t.69 = and i1 %t.65, %t.68, !dbg !10
  br i1 %t.69, label %tile.load.70, label %tile.miss.71, !dbg !10
tile.load.70:
  %t.73 = mul i64 %t.64, %a_s0, !dbg !10
  %t.74 = add i64 %a_off, %t.73, !dbg !10
  %t.75 = mul i64 %t.67, %a_s1, !dbg !10
  %t.76 = add i64 %t.74, %t.75, !dbg !10
  %t.77 = getelementptr float, ptr addrspace(1) %a, i64 %t.76, !dbg !10
  %t.78 = load float, ptr addrspace(1) %t.77, align 4, !dbg !10
  br label %tile.end.72, !dbg !10
tile.miss.71:
  br label %tile.end.72, !dbg !10
tile.end.72:
  %t.79 = phi float [ %t.78, %tile.load.70 ], [ 0x0000000000000000, %tile.miss.71 ], !dbg !10
  %t.80 = select i1 %t.69, float %t.79, float 0x0000000000000000, !dbg !10
  br i1 %t.57, label %stage.store.81, label %stage.skip.82, !dbg !10
stage.store.81:
  %t.83 = mul i64 %t.60, 32, !dbg !10
  %t.84 = mul i64 %t.59, 4, !dbg !10
  %t.85 = add i64 %t.83, %t.84, !dbg !10
  %t.86 = lshr i64 %t.85, 2, !dbg !10
  %t.87 = and i64 %t.85, 3, !dbg !10
  %t.88 = shl i64 %t.86, 2, !dbg !10
  %t.89 = add i64 %t.88, %t.87, !dbg !10
  %t.90 = getelementptr i8, ptr addrspace(3) @krn.stage.36, i64 %t.89, !dbg !10
  store float %t.80, ptr addrspace(3) %t.90, align 4, !dbg !10
  br label %stage.skip.82, !dbg !10
stage.skip.82:
  %t.91 = load i64, ptr %krn.count.48.slot, !dbg !10
  %t.92 = add i64 %t.91, 1, !dbg !10
  store i64 %t.92, ptr %krn.count.48.slot, !dbg !10
  br label %count.head.49, !dbg !8
count.end.51:
  %t.94 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.95 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.96 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.97 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.98 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.99 = mul i32 %t.95, %t.97, !dbg !10
  %t.100 = mul i32 %t.96, %t.97, !dbg !10
  %t.101 = mul i32 %t.100, %t.98, !dbg !10
  %t.102 = add i32 %t.94, %t.99, !dbg !10
  %t.103 = add i32 %t.102, %t.101, !dbg !10
  %t.104 = zext i32 %t.103 to i64, !dbg !10
  store i64 0, ptr %krn.count.105.slot, !dbg !10
  br label %count.head.106, !dbg !10
count.head.106:
  %t.109 = load i64, ptr %krn.count.105.slot, !dbg !10
  %t.110 = icmp slt i64 %t.109, 1, !dbg !10
  br i1 %t.110, label %count.body.107, label %count.end.108, !dbg !10
count.body.107:
  %t.111 = load i64, ptr %krn.count.105.slot, !dbg !10
  %t.112 = mul i64 %t.111, 128, !dbg !10
  %t.113 = add i64 %t.104, %t.112, !dbg !10
  %t.114 = icmp ult i64 %t.113, 128, !dbg !10
  %t.115 = select i1 %t.114, i64 %t.113, i64 127, !dbg !10
  %t.116 = urem i64 %t.115, 16, !dbg !10
  %t.117 = udiv i64 %t.115, 16, !dbg !10
  %t.118 = load i64, ptr %ks_start.slot, !dbg !10
  %t.119 = add i64 %t.118, %t.117, !dbg !10
  %t.120 = icmp ult i64 %t.119, %b_n0, !dbg !10
  %t.121 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.122 = zext i32 %t.121 to i64, !dbg !10
  %t.123 = mul i64 %t.122, 16, !dbg !10
  %t.124 = add i64 %t.123, %t.116, !dbg !10
  %t.125 = icmp ult i64 %t.124, %b_n1, !dbg !10
  %t.126 = and i1 %t.120, %t.125, !dbg !10
  br i1 %t.126, label %tile.load.127, label %tile.miss.128, !dbg !10
tile.load.127:
  %t.130 = mul i64 %t.119, %b_s0, !dbg !10
  %t.131 = add i64 %b_off, %t.130, !dbg !10
  %t.132 = mul i64 %t.124, %b_s1, !dbg !10
  %t.133 = add i64 %t.131, %t.132, !dbg !10
  %t.134 = getelementptr float, ptr addrspace(1) %b, i64 %t.133, !dbg !10
  %t.135 = load float, ptr addrspace(1) %t.134, align 4, !dbg !10
  br label %tile.end.129, !dbg !10
tile.miss.128:
  br label %tile.end.129, !dbg !10
tile.end.129:
  %t.136 = phi float [ %t.135, %tile.load.127 ], [ 0x0000000000000000, %tile.miss.128 ], !dbg !10
  %t.137 = select i1 %t.126, float %t.136, float 0x0000000000000000, !dbg !10
  br i1 %t.114, label %stage.store.138, label %stage.skip.139, !dbg !10
stage.store.138:
  %t.140 = mul i64 %t.117, 64, !dbg !10
  %t.141 = mul i64 %t.116, 4, !dbg !10
  %t.142 = add i64 %t.140, %t.141, !dbg !10
  %t.143 = lshr i64 %t.142, 2, !dbg !10
  %t.144 = and i64 %t.142, 3, !dbg !10
  %t.145 = shl i64 %t.143, 2, !dbg !10
  %t.146 = add i64 %t.145, %t.144, !dbg !10
  %t.147 = getelementptr i8, ptr addrspace(3) @krn.stage.93, i64 %t.146, !dbg !10
  store float %t.137, ptr addrspace(3) %t.147, align 4, !dbg !10
  br label %stage.skip.139, !dbg !10
stage.skip.139:
  %t.148 = load i64, ptr %krn.count.105.slot, !dbg !10
  %t.149 = add i64 %t.148, 1, !dbg !10
  store i64 %t.149, ptr %krn.count.105.slot, !dbg !10
  br label %count.head.106, !dbg !8
count.end.108:
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.150 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !10
  %t.151 = zext i32 %t.150 to i64, !dbg !10
  %t.152 = mul i64 %t.151, 16, !dbg !10
  %t.153 = icmp slt i64 %t.152, 0, !dbg !10
  %t.154 = sub i64 0, %t.152, !dbg !10
  %t.155 = select i1 %t.153, i64 %t.154, i64 0, !dbg !10
  %t.156 = sub i64 %a_n0, %t.152, !dbg !10
  %t.157 = icmp slt i64 16, %t.156, !dbg !10
  %t.158 = select i1 %t.157, i64 16, i64 %t.156, !dbg !10
  %t.159 = load i64, ptr %ks_start.slot, !dbg !10
  %t.160 = icmp slt i64 %t.159, 0, !dbg !10
  %t.161 = sub i64 0, %t.159, !dbg !10
  %t.162 = select i1 %t.160, i64 %t.161, i64 0, !dbg !10
  %t.163 = sub i64 %a_n1, %t.159, !dbg !10
  %t.164 = icmp slt i64 8, %t.163, !dbg !10
  %t.165 = select i1 %t.164, i64 8, i64 %t.163, !dbg !10
  %t.166 = load i64, ptr %ks_start.slot, !dbg !10
  %t.167 = icmp slt i64 %t.166, 0, !dbg !10
  %t.168 = sub i64 0, %t.166, !dbg !10
  %t.169 = select i1 %t.167, i64 %t.168, i64 0, !dbg !10
  %t.170 = sub i64 %b_n0, %t.166, !dbg !10
  %t.171 = icmp slt i64 8, %t.170, !dbg !10
  %t.172 = select i1 %t.171, i64 8, i64 %t.170, !dbg !10
  %t.173 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.174 = zext i32 %t.173 to i64, !dbg !10
  %t.175 = mul i64 %t.174, 16, !dbg !10
  %t.176 = icmp slt i64 %t.175, 0, !dbg !10
  %t.177 = sub i64 0, %t.175, !dbg !10
  %t.178 = select i1 %t.176, i64 %t.177, i64 0, !dbg !10
  %t.179 = sub i64 %b_n1, %t.175, !dbg !10
  %t.180 = icmp slt i64 16, %t.179, !dbg !10
  %t.181 = select i1 %t.180, i64 16, i64 %t.179, !dbg !10
  %t.182 = icmp slt i64 %t.162, %t.165, !dbg !10
  %t.183 = select i1 %t.182, i64 %t.158, i64 0, !dbg !10
  %t.184 = icmp slt i64 %t.169, %t.172, !dbg !10
  %t.185 = select i1 %t.184, i64 %t.181, i64 0, !dbg !10
  %t.186 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.187 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.188 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.189 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.190 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.191 = mul i32 %t.187, %t.189, !dbg !10
  %t.192 = mul i32 %t.188, %t.189, !dbg !10
  %t.193 = mul i32 %t.192, %t.190, !dbg !10
  %t.194 = add i32 %t.186, %t.191, !dbg !10
  %t.195 = add i32 %t.194, %t.193, !dbg !10
  %t.196 = zext i32 %t.195 to i64, !dbg !10
  store i64 0, ptr %krn.count.197.slot, !dbg !10
  br label %count.head.198, !dbg !10
count.head.198:
  %t.201 = load i64, ptr %krn.count.197.slot, !dbg !10
  %t.202 = icmp slt i64 %t.201, 2, !dbg !10
  br i1 %t.202, label %count.body.199, label %count.end.200, !dbg !10
count.body.199:
  %t.203 = load i64, ptr %krn.count.197.slot, !dbg !10
  %t.204 = mul i64 %t.203, 128, !dbg !10
  %t.205 = add i64 %t.196, %t.204, !dbg !10
  %t.206 = icmp ult i64 %t.205, 256, !dbg !10
  %t.207 = select i1 %t.206, i64 %t.205, i64 255, !dbg !10
  %t.208 = urem i64 %t.207, 16, !dbg !10
  %t.209 = udiv i64 %t.207, 16, !dbg !10
  %t.210 = icmp sle i64 %t.155, %t.209, !dbg !10
  %t.211 = icmp slt i64 %t.209, %t.183, !dbg !10
  %t.212 = icmp sle i64 %t.178, %t.208, !dbg !10
  %t.213 = icmp slt i64 %t.208, %t.185, !dbg !10
  %t.214 = and i1 %t.210, %t.211, !dbg !10
  %t.215 = and i1 %t.214, %t.212, !dbg !10
  %t.216 = and i1 %t.215, %t.213, !dbg !10
  %t.217 = and i1 %t.216, %t.206, !dbg !10
  %t.218 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.203, !dbg !10
  %t.219 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.203, !dbg !10
  %t.220 = load float, ptr addrspace(5) %t.218, align 4, !dbg !10
  %t.221 = load i1, ptr addrspace(5) %t.219, align 1, !dbg !10
  store float %t.220, ptr %product.sum.222.slot, !dbg !10
  store i64 0, ptr %krn.tile.axis.223.slot, !dbg !10
  br label %tile.head.224, !dbg !10
tile.head.224:
  %t.227 = load i64, ptr %krn.tile.axis.223.slot, !dbg !10
  %t.228 = icmp slt i64 %t.227, 8, !dbg !10
  br i1 %t.228, label %tile.body.225, label %tile.end.226, !dbg !10
tile.body.225:
  %t.229 = load i64, ptr %krn.tile.axis.223.slot, !dbg !10
  %t.230 = mul i64 %t.209, 32, !dbg !10
  %t.231 = mul i64 %t.229, 4, !dbg !10
  %t.232 = add i64 %t.230, %t.231, !dbg !10
  %t.233 = lshr i64 %t.232, 2, !dbg !10
  %t.234 = and i64 %t.232, 3, !dbg !10
  %t.235 = shl i64 %t.233, 2, !dbg !10
  %t.236 = add i64 %t.235, %t.234, !dbg !10
  %t.237 = getelementptr i8, ptr addrspace(3) @krn.stage.36, i64 %t.236, !dbg !10
  %t.238 = load float, ptr addrspace(3) %t.237, align 4, !dbg !10
  %t.239 = mul i64 %t.229, 64, !dbg !10
  %t.240 = mul i64 %t.208, 4, !dbg !10
  %t.241 = add i64 %t.239, %t.240, !dbg !10
  %t.242 = lshr i64 %t.241, 2, !dbg !10
  %t.243 = and i64 %t.241, 3, !dbg !10
  %t.244 = shl i64 %t.242, 2, !dbg !10
  %t.245 = add i64 %t.244, %t.243, !dbg !10
  %t.246 = getelementptr i8, ptr addrspace(3) @krn.stage.93, i64 %t.245, !dbg !10
  %t.247 = load float, ptr addrspace(3) %t.246, align 4, !dbg !10
  %t.248 = load float, ptr %product.sum.222.slot, !dbg !10
  %t.249 = call float @llvm.fma.f32(float %t.238, float %t.247, float %t.248), !dbg !10
  store float %t.249, ptr %product.sum.222.slot, !dbg !10
  %t.250 = load i64, ptr %krn.tile.axis.223.slot, !dbg !10
  %t.251 = add i64 %t.250, 1, !dbg !10
  store i64 %t.251, ptr %krn.tile.axis.223.slot, !dbg !10
  br label %tile.head.224, !dbg !8
tile.end.226:
  %t.252 = load float, ptr %product.sum.222.slot, !dbg !10
  %t.253 = and i1 %t.221, %t.217, !dbg !10
  %t.254 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.203, !dbg !10
  store float %t.252, ptr addrspace(5) %t.254, align 4, !dbg !10
  %t.255 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.203, !dbg !10
  store i1 %t.253, ptr addrspace(5) %t.255, align 1, !dbg !10
  %t.256 = load i64, ptr %krn.count.197.slot, !dbg !10
  %t.257 = add i64 %t.256, 1, !dbg !10
  store i64 %t.257, ptr %krn.count.197.slot, !dbg !10
  br label %count.head.198, !dbg !8
count.end.200:
  %t.258 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !10
  %t.259 = zext i32 %t.258 to i64, !dbg !10
  %t.260 = mul i64 %t.259, 16, !dbg !10
  %t.261 = icmp slt i64 %t.260, 0, !dbg !10
  %t.262 = sub i64 0, %t.260, !dbg !10
  %t.263 = select i1 %t.261, i64 %t.262, i64 0, !dbg !10
  %t.264 = sub i64 %a_n0, %t.260, !dbg !10
  %t.265 = icmp slt i64 16, %t.264, !dbg !10
  %t.266 = select i1 %t.265, i64 16, i64 %t.264, !dbg !10
  %t.267 = load i64, ptr %ks_start.slot, !dbg !10
  %t.268 = icmp slt i64 %t.267, 0, !dbg !10
  %t.269 = sub i64 0, %t.267, !dbg !10
  %t.270 = select i1 %t.268, i64 %t.269, i64 0, !dbg !10
  %t.271 = sub i64 %a_n1, %t.267, !dbg !10
  %t.272 = icmp slt i64 8, %t.271, !dbg !10
  %t.273 = select i1 %t.272, i64 8, i64 %t.271, !dbg !10
  %t.274 = load i64, ptr %ks_start.slot, !dbg !10
  %t.275 = icmp slt i64 %t.274, 0, !dbg !10
  %t.276 = sub i64 0, %t.274, !dbg !10
  %t.277 = select i1 %t.275, i64 %t.276, i64 0, !dbg !10
  %t.278 = sub i64 %b_n0, %t.274, !dbg !10
  %t.279 = icmp slt i64 8, %t.278, !dbg !10
  %t.280 = select i1 %t.279, i64 8, i64 %t.278, !dbg !10
  %t.281 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.282 = zext i32 %t.281 to i64, !dbg !10
  %t.283 = mul i64 %t.282, 16, !dbg !10
  %t.284 = icmp slt i64 %t.283, 0, !dbg !10
  %t.285 = sub i64 0, %t.283, !dbg !10
  %t.286 = select i1 %t.284, i64 %t.285, i64 0, !dbg !10
  %t.287 = sub i64 %b_n1, %t.283, !dbg !10
  %t.288 = icmp slt i64 16, %t.287, !dbg !10
  %t.289 = select i1 %t.288, i64 16, i64 %t.287, !dbg !10
  %t.290 = icmp slt i64 %t.270, %t.273, !dbg !10
  %t.291 = select i1 %t.290, i64 %t.266, i64 0, !dbg !10
  %t.292 = icmp slt i64 %t.277, %t.280, !dbg !10
  %t.293 = select i1 %t.292, i64 %t.289, i64 0, !dbg !10
  %t.294 = load i64, ptr %acc.box0.low.slot, !dbg !10
  %t.295 = load i64, ptr %acc.box0.high.slot, !dbg !10
  %t.296 = load i64, ptr %acc.box1.low.slot, !dbg !10
  %t.297 = load i64, ptr %acc.box1.high.slot, !dbg !10
  %t.298 = icmp sgt i64 %t.294, %t.263, !dbg !10
  %t.299 = select i1 %t.298, i64 %t.294, i64 %t.263, !dbg !10
  %t.300 = icmp slt i64 %t.291, %t.295, !dbg !10
  %t.301 = select i1 %t.300, i64 %t.291, i64 %t.295, !dbg !10
  %t.302 = icmp sgt i64 %t.296, %t.286, !dbg !10
  %t.303 = select i1 %t.302, i64 %t.296, i64 %t.286, !dbg !10
  %t.304 = icmp slt i64 %t.293, %t.297, !dbg !10
  %t.305 = select i1 %t.304, i64 %t.293, i64 %t.297, !dbg !10
  store i64 %t.299, ptr %acc.box0.low.slot, !dbg !10
  store i64 %t.301, ptr %acc.box0.high.slot, !dbg !10
  store i64 %t.303, ptr %acc.box1.low.slot, !dbg !10
  store i64 %t.305, ptr %acc.box1.high.slot, !dbg !10
  %t.306 = load i64, ptr %krn.count.29.slot, !dbg !10
  %t.307 = add i64 %t.306, 8, !dbg !10
  store i64 %t.307, ptr %krn.count.29.slot, !dbg !10
  br label %for.head.30, !dbg !10
for.end.32:
  %t.308 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !11
  %t.309 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !11
  %t.310 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !11
  %t.311 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !11
  %t.312 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !11
  %t.313 = mul i32 %t.309, %t.311, !dbg !11
  %t.314 = mul i32 %t.310, %t.311, !dbg !11
  %t.315 = mul i32 %t.314, %t.312, !dbg !11
  %t.316 = add i32 %t.308, %t.313, !dbg !11
  %t.317 = add i32 %t.316, %t.315, !dbg !11
  %t.318 = zext i32 %t.317 to i64, !dbg !11
  store i64 0, ptr %krn.count.319.slot, !dbg !11
  br label %count.head.320, !dbg !11
count.head.320:
  %t.323 = load i64, ptr %krn.count.319.slot, !dbg !11
  %t.324 = icmp slt i64 %t.323, 2, !dbg !11
  br i1 %t.324, label %count.body.321, label %count.end.322, !dbg !11
count.body.321:
  %t.325 = load i64, ptr %krn.count.319.slot, !dbg !11
  %t.326 = mul i64 %t.325, 128, !dbg !11
  %t.327 = add i64 %t.318, %t.326, !dbg !11
  %t.328 = icmp ult i64 %t.327, 256, !dbg !11
  %t.329 = select i1 %t.328, i64 %t.327, i64 255, !dbg !11
  %t.330 = urem i64 %t.329, 16, !dbg !11
  %t.331 = udiv i64 %t.329, 16, !dbg !11
  %t.332 = getelementptr float, ptr addrspace(5) %acc.local, i64 %t.325, !dbg !11
  %t.333 = getelementptr i1, ptr addrspace(5) %acc.valid.local, i64 %t.325, !dbg !11
  %t.334 = load float, ptr addrspace(5) %t.332, align 4, !dbg !11
  %t.335 = load i1, ptr addrspace(5) %t.333, align 1, !dbg !11
  %t.336 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !11
  %t.337 = zext i32 %t.336 to i64, !dbg !11
  %t.338 = mul i64 %t.337, 16, !dbg !11
  %t.339 = add i64 %t.338, %t.331, !dbg !11
  %t.340 = icmp ult i64 %t.339, %out_n0, !dbg !11
  %t.341 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !11
  %t.342 = zext i32 %t.341 to i64, !dbg !11
  %t.343 = mul i64 %t.342, 16, !dbg !11
  %t.344 = add i64 %t.343, %t.330, !dbg !11
  %t.345 = icmp ult i64 %t.344, %out_n1, !dbg !11
  %t.346 = and i1 %t.335, %t.328, !dbg !11
  %t.347 = and i1 %t.346, %t.340, !dbg !11
  %t.348 = and i1 %t.347, %t.345, !dbg !11
  br i1 %t.348, label %guard.taken.349, label %guard.skip.350, !dbg !11
guard.taken.349:
  %t.351 = mul i64 %t.339, %out_s0, !dbg !11
  %t.352 = add i64 %out_off, %t.351, !dbg !11
  %t.353 = mul i64 %t.344, %out_s1, !dbg !11
  %t.354 = add i64 %t.352, %t.353, !dbg !11
  %t.355 = getelementptr float, ptr addrspace(1) %out, i64 %t.354, !dbg !11
  store float %t.334, ptr addrspace(1) %t.355, align 4, !dbg !11
  br label %guard.skip.350, !dbg !11
guard.skip.350:
  %t.356 = load i64, ptr %krn.count.319.slot, !dbg !11
  %t.357 = add i64 %t.356, 1, !dbg !11
  store i64 %t.357, ptr %krn.count.319.slot, !dbg !11
  br label %count.head.320, !dbg !8
count.end.322:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!12}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/lib_kernels.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "matmul_epilogue", scope: !1, file: !1, line: 33, type: !4, scopeLine: 33, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 33, column: 1, scope: !5)
!7 = !DILocation(line: 41, column: 9, scope: !5)
!8 = !DILocation(line: 0, scope: !5)
!9 = !DILocation(line: 42, column: 5, scope: !5)
!10 = !DILocation(line: 43, column: 9, scope: !5)
!11 = !DILocation(line: 55, column: 5, scope: !5)
!12 = !{ptr @matmul_epilogue, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
