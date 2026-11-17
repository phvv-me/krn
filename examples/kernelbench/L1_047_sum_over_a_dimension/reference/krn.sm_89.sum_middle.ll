; krn 0.0.1, kernel sum_middle, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()

define ptx_kernel void @sum_middle(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_n2, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_s2.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %partial, i64 %partial_n0, i64 %partial_n1, i64 %partial_n2, i64 %partial_s0.arg, i64 %partial_s1.arg, i64 %partial_s2.arg, i64 %partial_off) !dbg !5 {
krn.entry:
  %partial_s2 = add i64 0, 1
  %partial_s1 = mul i64 %partial_s2, %partial_n2
  %partial_s0 = mul i64 %partial_s1, %partial_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %_element_2.slot = alloca i32, !dbg !6
  %b.slot = alloca i32, !dbg !6
  %total.box0.low.slot = alloca i64, !dbg !6
  %total.box0.high.slot = alloca i64, !dbg !6
  %total.box1.low.slot = alloca i64, !dbg !6
  %total.box1.high.slot = alloca i64, !dbg !6
  %krn.count.14.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.31.slot = alloca i64, !dbg !6
  %krn.tile.axis.69.slot = alloca i64, !dbg !6
  %krn.tile.axis.76.slot = alloca i64, !dbg !6
  %krn.lane.acc.95.slot = alloca float, !dbg !6
  %krn.lane.acc.183.slot = alloca i32, !dbg !6
  %krn.count.270.slot = alloca i64, !dbg !6
  %krn.count.312.slot = alloca i64, !dbg !6
  %total.slot = alloca [1 x float], !dbg !6
  %total.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.68.slot = alloca [64 x float], !dbg !6
  %krn.table.68.valid.slot = alloca [64 x i1], !dbg !6
  %total.local = addrspacecast ptr %total.slot to ptr addrspace(5), !dbg !6
  %total.valid.local = addrspacecast ptr %total.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.68.local = addrspacecast ptr %krn.table.68.slot to ptr addrspace(5), !dbg !6
  %krn.table.68.valid.local = addrspacecast ptr %krn.table.68.valid.slot to ptr addrspace(5), !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  store i32 %t.1, ptr %_element_2.slot, !dbg !7
  %t.2 = load i32, ptr %_element_2.slot, !dbg !8
  store i32 %t.2, ptr %b.slot, !dbg !8
  store i64 0, ptr %total.box0.low.slot, !dbg !9
  store i64 1, ptr %total.box0.high.slot, !dbg !9
  store i64 0, ptr %total.box1.low.slot, !dbg !9
  store i64 64, ptr %total.box1.high.slot, !dbg !9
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
  %t.27 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.20, !dbg !9
  store float 0x0000000000000000, ptr addrspace(5) %t.27, align 4, !dbg !9
  %t.28 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.20, !dbg !9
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
  %t.38 = load i64, ptr %total.box0.low.slot, !dbg !12
  %t.39 = load i64, ptr %total.box0.high.slot, !dbg !12
  %t.40 = load i64, ptr %total.box1.low.slot, !dbg !12
  %t.41 = load i64, ptr %total.box1.high.slot, !dbg !12
  %t.42 = load i64, ptr %r_start.slot, !dbg !12
  %t.43 = icmp slt i64 %t.42, 0, !dbg !12
  %t.44 = sub i64 0, %t.42, !dbg !12
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !12
  %t.46 = sub i64 %x_n1, %t.42, !dbg !12
  %t.47 = icmp slt i64 64, %t.46, !dbg !12
  %t.48 = select i1 %t.47, i64 64, i64 %t.46, !dbg !12
  %t.49 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.50 = zext i32 %t.49 to i64, !dbg !12
  %t.51 = mul i64 %t.50, 64, !dbg !12
  %t.52 = icmp slt i64 %t.51, 0, !dbg !12
  %t.53 = sub i64 0, %t.51, !dbg !12
  %t.54 = select i1 %t.52, i64 %t.53, i64 0, !dbg !12
  %t.55 = sub i64 %x_n2, %t.51, !dbg !12
  %t.56 = icmp slt i64 64, %t.55, !dbg !12
  %t.57 = select i1 %t.56, i64 64, i64 %t.55, !dbg !12
  %t.58 = icmp slt i64 %t.45, %t.48, !dbg !12
  %t.59 = select i1 %t.58, i64 1, i64 0, !dbg !12
  %t.60 = icmp sgt i64 %t.38, 0, !dbg !12
  %t.61 = select i1 %t.60, i64 %t.38, i64 0, !dbg !12
  %t.62 = icmp slt i64 %t.59, %t.39, !dbg !12
  %t.63 = select i1 %t.62, i64 %t.59, i64 %t.39, !dbg !12
  %t.64 = icmp sgt i64 %t.40, %t.54, !dbg !12
  %t.65 = select i1 %t.64, i64 %t.40, i64 %t.54, !dbg !12
  %t.66 = icmp slt i64 %t.57, %t.41, !dbg !12
  %t.67 = select i1 %t.66, i64 %t.57, i64 %t.41, !dbg !12
  store i64 %t.61, ptr %total.box0.low.slot, !dbg !12
  store i64 %t.63, ptr %total.box0.high.slot, !dbg !12
  store i64 %t.65, ptr %total.box1.low.slot, !dbg !12
  store i64 %t.67, ptr %total.box1.high.slot, !dbg !12
  store i64 0, ptr %krn.tile.axis.69.slot, !dbg !12
  br label %tile.head.70, !dbg !12
tile.head.70:
  %t.73 = load i64, ptr %krn.tile.axis.69.slot, !dbg !12
  %t.74 = icmp slt i64 %t.73, 1, !dbg !12
  br i1 %t.74, label %tile.body.71, label %tile.end.72, !dbg !12
tile.body.71:
  %t.75 = load i64, ptr %krn.tile.axis.69.slot, !dbg !12
  store i64 0, ptr %krn.tile.axis.76.slot, !dbg !12
  br label %tile.head.77, !dbg !12
tile.head.77:
  %t.80 = load i64, ptr %krn.tile.axis.76.slot, !dbg !12
  %t.81 = icmp slt i64 %t.80, 64, !dbg !12
  br i1 %t.81, label %tile.body.78, label %tile.end.79, !dbg !12
tile.body.78:
  %t.82 = load i64, ptr %krn.tile.axis.76.slot, !dbg !12
  %t.83 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.84 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.85 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.86 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.87 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.88 = mul i32 %t.84, %t.86, !dbg !12
  %t.89 = mul i32 %t.85, %t.86, !dbg !12
  %t.90 = mul i32 %t.89, %t.87, !dbg !12
  %t.91 = add i32 %t.83, %t.88, !dbg !12
  %t.92 = add i32 %t.91, %t.90, !dbg !12
  %t.93 = zext i32 %t.92 to i64, !dbg !12
  %t.94 = trunc i64 %t.93 to i32, !dbg !12
  store float 0x8000000000000000, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.96 = icmp ult i64 %t.93, 64, !dbg !12
  %t.97 = select i1 %t.96, i64 %t.93, i64 0, !dbg !12
  %t.98 = load i32, ptr %b.slot, !dbg !12
  %t.99 = zext i32 %t.98 to i64, !dbg !12
  %t.100 = icmp ult i64 %t.99, %x_n0, !dbg !12
  %t.101 = load i64, ptr %r_start.slot, !dbg !12
  %t.102 = add i64 %t.101, %t.97, !dbg !12
  %t.103 = icmp ult i64 %t.102, %x_n1, !dbg !12
  %t.104 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.105 = zext i32 %t.104 to i64, !dbg !12
  %t.106 = mul i64 %t.105, 64, !dbg !12
  %t.107 = add i64 %t.106, %t.82, !dbg !12
  %t.108 = icmp ult i64 %t.107, %x_n2, !dbg !12
  %t.109 = and i1 %t.100, %t.103, !dbg !12
  %t.110 = and i1 %t.109, %t.108, !dbg !12
  br i1 %t.110, label %tile.load.111, label %tile.miss.112, !dbg !12
tile.load.111:
  %t.114 = mul i64 %t.99, %x_s0, !dbg !12
  %t.115 = add i64 %x_off, %t.114, !dbg !12
  %t.116 = mul i64 %t.102, %x_s1, !dbg !12
  %t.117 = add i64 %t.115, %t.116, !dbg !12
  %t.118 = mul i64 %t.107, %x_s2, !dbg !12
  %t.119 = add i64 %t.117, %t.118, !dbg !12
  %t.120 = getelementptr float, ptr addrspace(1) %x, i64 %t.119, !dbg !12
  %t.121 = load float, ptr addrspace(1) %t.120, align 4, !dbg !12
  br label %tile.end.113, !dbg !12
tile.miss.112:
  br label %tile.end.113, !dbg !12
tile.end.113:
  %t.122 = phi float [ %t.121, %tile.load.111 ], [ 0x0000000000000000, %tile.miss.112 ], !dbg !12
  %t.123 = and i1 %t.110, %t.96, !dbg !12
  %t.124 = and i1 %t.123, %t.96, !dbg !12
  %t.125 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.126 = fadd float %t.125, %t.122, !dbg !12
  %t.127 = select i1 %t.124, float %t.126, float %t.125, !dbg !12
  store float %t.127, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.128 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.129 = bitcast float %t.128 to i32, !dbg !12
  %t.130 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.129, i32 16, i32 31), !dbg !12
  %t.131 = bitcast i32 %t.130 to float, !dbg !12
  %t.132 = fadd float %t.128, %t.131, !dbg !12
  store float %t.132, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.133 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.134 = bitcast float %t.133 to i32, !dbg !12
  %t.135 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.134, i32 8, i32 31), !dbg !12
  %t.136 = bitcast i32 %t.135 to float, !dbg !12
  %t.137 = fadd float %t.133, %t.136, !dbg !12
  store float %t.137, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.138 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.139 = bitcast float %t.138 to i32, !dbg !12
  %t.140 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.139, i32 4, i32 31), !dbg !12
  %t.141 = bitcast i32 %t.140 to float, !dbg !12
  %t.142 = fadd float %t.138, %t.141, !dbg !12
  store float %t.142, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.143 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.144 = bitcast float %t.143 to i32, !dbg !12
  %t.145 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.144, i32 2, i32 31), !dbg !12
  %t.146 = bitcast i32 %t.145 to float, !dbg !12
  %t.147 = fadd float %t.143, %t.146, !dbg !12
  store float %t.147, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.148 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.149 = bitcast float %t.148 to i32, !dbg !12
  %t.150 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.149, i32 1, i32 31), !dbg !12
  %t.151 = bitcast i32 %t.150 to float, !dbg !12
  %t.152 = fadd float %t.148, %t.151, !dbg !12
  store float %t.152, ptr %krn.lane.acc.95.slot, !dbg !12
  %t.153 = lshr i32 %t.94, 5, !dbg !12
  %t.154 = and i32 %t.94, 31, !dbg !12
  %t.155 = icmp eq i32 %t.154, 0, !dbg !12
  br i1 %t.155, label %lane.lead.156, label %lane.merged.157, !dbg !12
lane.lead.156:
  %t.158 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.153, !dbg !12
  %t.159 = load float, ptr %krn.lane.acc.95.slot, !dbg !12
  store float %t.159, ptr addrspace(3) %t.158, align 4, !dbg !12
  br label %lane.merged.157, !dbg !12
lane.merged.157:
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.160 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !12
  %t.161 = load float, ptr addrspace(3) %t.160, align 4, !dbg !12
  %t.162 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !12
  %t.163 = load float, ptr addrspace(3) %t.162, align 4, !dbg !12
  %t.164 = fadd float %t.161, %t.163, !dbg !12
  %t.165 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !12
  %t.166 = load float, ptr addrspace(3) %t.165, align 4, !dbg !12
  %t.167 = fadd float %t.164, %t.166, !dbg !12
  %t.168 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !12
  %t.169 = load float, ptr addrspace(3) %t.168, align 4, !dbg !12
  %t.170 = fadd float %t.167, %t.169, !dbg !12
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.171 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.172 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.173 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.174 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.175 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.176 = mul i32 %t.172, %t.174, !dbg !12
  %t.177 = mul i32 %t.173, %t.174, !dbg !12
  %t.178 = mul i32 %t.177, %t.175, !dbg !12
  %t.179 = add i32 %t.171, %t.176, !dbg !12
  %t.180 = add i32 %t.179, %t.178, !dbg !12
  %t.181 = zext i32 %t.180 to i64, !dbg !12
  %t.182 = trunc i64 %t.181 to i32, !dbg !12
  store i32 0, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.184 = icmp ult i64 %t.181, 64, !dbg !12
  %t.185 = select i1 %t.184, i64 %t.181, i64 0, !dbg !12
  %t.186 = load i32, ptr %b.slot, !dbg !12
  %t.187 = zext i32 %t.186 to i64, !dbg !12
  %t.188 = icmp ult i64 %t.187, %x_n0, !dbg !12
  %t.189 = load i64, ptr %r_start.slot, !dbg !12
  %t.190 = add i64 %t.189, %t.185, !dbg !12
  %t.191 = icmp ult i64 %t.190, %x_n1, !dbg !12
  %t.192 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.193 = zext i32 %t.192 to i64, !dbg !12
  %t.194 = mul i64 %t.193, 64, !dbg !12
  %t.195 = add i64 %t.194, %t.82, !dbg !12
  %t.196 = icmp ult i64 %t.195, %x_n2, !dbg !12
  %t.197 = and i1 %t.188, %t.191, !dbg !12
  %t.198 = and i1 %t.197, %t.196, !dbg !12
  br i1 %t.198, label %tile.load.199, label %tile.miss.200, !dbg !12
tile.load.199:
  %t.202 = mul i64 %t.187, %x_s0, !dbg !12
  %t.203 = add i64 %x_off, %t.202, !dbg !12
  %t.204 = mul i64 %t.190, %x_s1, !dbg !12
  %t.205 = add i64 %t.203, %t.204, !dbg !12
  %t.206 = mul i64 %t.195, %x_s2, !dbg !12
  %t.207 = add i64 %t.205, %t.206, !dbg !12
  %t.208 = getelementptr float, ptr addrspace(1) %x, i64 %t.207, !dbg !12
  %t.209 = load float, ptr addrspace(1) %t.208, align 4, !dbg !12
  br label %tile.end.201, !dbg !12
tile.miss.200:
  br label %tile.end.201, !dbg !12
tile.end.201:
  %t.210 = phi float [ %t.209, %tile.load.199 ], [ 0x0000000000000000, %tile.miss.200 ], !dbg !12
  %t.211 = zext i1 %t.198 to i32, !dbg !12
  %t.212 = and i1 %t.184, %t.184, !dbg !12
  %t.213 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.214 = add i32 %t.213, %t.211, !dbg !12
  %t.215 = select i1 %t.212, i32 %t.214, i32 %t.213, !dbg !12
  store i32 %t.215, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.216 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.217 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.216, i32 16, i32 31), !dbg !12
  %t.218 = add i32 %t.216, %t.217, !dbg !12
  store i32 %t.218, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.219 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.220 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.219, i32 8, i32 31), !dbg !12
  %t.221 = add i32 %t.219, %t.220, !dbg !12
  store i32 %t.221, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.222 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.223 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.222, i32 4, i32 31), !dbg !12
  %t.224 = add i32 %t.222, %t.223, !dbg !12
  store i32 %t.224, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.225 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.226 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.225, i32 2, i32 31), !dbg !12
  %t.227 = add i32 %t.225, %t.226, !dbg !12
  store i32 %t.227, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.228 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.229 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.228, i32 1, i32 31), !dbg !12
  %t.230 = add i32 %t.228, %t.229, !dbg !12
  store i32 %t.230, ptr %krn.lane.acc.183.slot, !dbg !12
  %t.231 = lshr i32 %t.182, 5, !dbg !12
  %t.232 = and i32 %t.182, 31, !dbg !12
  %t.233 = icmp eq i32 %t.232, 0, !dbg !12
  br i1 %t.233, label %lane.lead.234, label %lane.merged.235, !dbg !12
lane.lead.234:
  %t.236 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.231, !dbg !12
  %t.237 = load i32, ptr %krn.lane.acc.183.slot, !dbg !12
  store i32 %t.237, ptr addrspace(3) %t.236, align 4, !dbg !12
  br label %lane.merged.235, !dbg !12
lane.merged.235:
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.238 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !12
  %t.239 = load i32, ptr addrspace(3) %t.238, align 4, !dbg !12
  %t.240 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !12
  %t.241 = load i32, ptr addrspace(3) %t.240, align 4, !dbg !12
  %t.242 = add i32 %t.239, %t.241, !dbg !12
  %t.243 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !12
  %t.244 = load i32, ptr addrspace(3) %t.243, align 4, !dbg !12
  %t.245 = add i32 %t.242, %t.244, !dbg !12
  %t.246 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !12
  %t.247 = load i32, ptr addrspace(3) %t.246, align 4, !dbg !12
  %t.248 = add i32 %t.245, %t.247, !dbg !12
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.249 = icmp ne i32 %t.248, 0, !dbg !12
  %t.250 = select i1 %t.249, float %t.170, float 0x0000000000000000, !dbg !12
  %t.251 = mul i64 %t.75, 64, !dbg !12
  %t.252 = add i64 %t.251, %t.82, !dbg !12
  %t.253 = getelementptr float, ptr addrspace(5) %krn.table.68.local, i64 %t.252, !dbg !12
  store float %t.250, ptr addrspace(5) %t.253, align 4, !dbg !12
  %t.254 = getelementptr i1, ptr addrspace(5) %krn.table.68.valid.local, i64 %t.252, !dbg !12
  store i1 %t.249, ptr addrspace(5) %t.254, align 1, !dbg !12
  %t.255 = load i64, ptr %krn.tile.axis.76.slot, !dbg !12
  %t.256 = add i64 %t.255, 1, !dbg !12
  store i64 %t.256, ptr %krn.tile.axis.76.slot, !dbg !12
  br label %tile.head.77, !dbg !10
tile.end.79:
  %t.257 = load i64, ptr %krn.tile.axis.69.slot, !dbg !12
  %t.258 = add i64 %t.257, 1, !dbg !12
  store i64 %t.258, ptr %krn.tile.axis.69.slot, !dbg !12
  br label %tile.head.70, !dbg !10
tile.end.72:
  %t.259 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.260 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.261 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.262 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.263 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.264 = mul i32 %t.260, %t.262, !dbg !12
  %t.265 = mul i32 %t.261, %t.262, !dbg !12
  %t.266 = mul i32 %t.265, %t.263, !dbg !12
  %t.267 = add i32 %t.259, %t.264, !dbg !12
  %t.268 = add i32 %t.267, %t.266, !dbg !12
  %t.269 = zext i32 %t.268 to i64, !dbg !12
  store i64 0, ptr %krn.count.270.slot, !dbg !12
  br label %count.head.271, !dbg !12
count.head.271:
  %t.274 = load i64, ptr %krn.count.270.slot, !dbg !12
  %t.275 = icmp slt i64 %t.274, 1, !dbg !12
  br i1 %t.275, label %count.body.272, label %count.end.273, !dbg !12
count.body.272:
  %t.276 = load i64, ptr %krn.count.270.slot, !dbg !12
  %t.277 = mul i64 %t.276, 128, !dbg !12
  %t.278 = add i64 %t.269, %t.277, !dbg !12
  %t.279 = icmp ult i64 %t.278, 64, !dbg !12
  %t.280 = select i1 %t.279, i64 %t.278, i64 63, !dbg !12
  %t.281 = urem i64 %t.280, 64, !dbg !12
  %t.282 = udiv i64 %t.280, 64, !dbg !12
  %t.283 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.276, !dbg !12
  %t.284 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.276, !dbg !12
  %t.285 = load float, ptr addrspace(5) %t.283, align 4, !dbg !12
  %t.286 = load i1, ptr addrspace(5) %t.284, align 1, !dbg !12
  %t.287 = mul i64 0, 64, !dbg !12
  %t.288 = add i64 %t.287, %t.281, !dbg !12
  %t.289 = getelementptr float, ptr addrspace(5) %krn.table.68.local, i64 %t.288, !dbg !12
  %t.290 = getelementptr i1, ptr addrspace(5) %krn.table.68.valid.local, i64 %t.288, !dbg !12
  %t.291 = load float, ptr addrspace(5) %t.289, align 4, !dbg !12
  %t.292 = load i1, ptr addrspace(5) %t.290, align 1, !dbg !12
  %t.293 = fadd float %t.285, %t.291, !dbg !12
  %t.294 = and i1 %t.286, %t.292, !dbg !12
  %t.295 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.276, !dbg !12
  store float %t.293, ptr addrspace(5) %t.295, align 4, !dbg !12
  %t.296 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.276, !dbg !12
  store i1 %t.294, ptr addrspace(5) %t.296, align 1, !dbg !12
  %t.297 = load i64, ptr %krn.count.270.slot, !dbg !12
  %t.298 = add i64 %t.297, 1, !dbg !12
  store i64 %t.298, ptr %krn.count.270.slot, !dbg !12
  br label %count.head.271, !dbg !10
count.end.273:
  %t.299 = load i64, ptr %krn.count.31.slot, !dbg !12
  %t.300 = add i64 %t.299, 64, !dbg !12
  store i64 %t.300, ptr %krn.count.31.slot, !dbg !12
  br label %for.head.32, !dbg !12
for.end.34:
  %t.301 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.302 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.303 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.304 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.305 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.306 = mul i32 %t.302, %t.304, !dbg !13
  %t.307 = mul i32 %t.303, %t.304, !dbg !13
  %t.308 = mul i32 %t.307, %t.305, !dbg !13
  %t.309 = add i32 %t.301, %t.306, !dbg !13
  %t.310 = add i32 %t.309, %t.308, !dbg !13
  %t.311 = zext i32 %t.310 to i64, !dbg !13
  store i64 0, ptr %krn.count.312.slot, !dbg !13
  br label %count.head.313, !dbg !13
count.head.313:
  %t.316 = load i64, ptr %krn.count.312.slot, !dbg !13
  %t.317 = icmp slt i64 %t.316, 1, !dbg !13
  br i1 %t.317, label %count.body.314, label %count.end.315, !dbg !13
count.body.314:
  %t.318 = load i64, ptr %krn.count.312.slot, !dbg !13
  %t.319 = mul i64 %t.318, 128, !dbg !13
  %t.320 = add i64 %t.311, %t.319, !dbg !13
  %t.321 = icmp ult i64 %t.320, 64, !dbg !13
  %t.322 = select i1 %t.321, i64 %t.320, i64 63, !dbg !13
  %t.323 = urem i64 %t.322, 64, !dbg !13
  %t.324 = udiv i64 %t.322, 64, !dbg !13
  %t.325 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.318, !dbg !13
  %t.326 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.318, !dbg !13
  %t.327 = load float, ptr addrspace(5) %t.325, align 4, !dbg !13
  %t.328 = load i1, ptr addrspace(5) %t.326, align 1, !dbg !13
  %t.329 = load i32, ptr %b.slot, !dbg !13
  %t.330 = zext i32 %t.329 to i64, !dbg !13
  %t.331 = icmp ult i64 %t.330, %partial_n0, !dbg !13
  %t.332 = add i64 0, %t.324, !dbg !13
  %t.333 = icmp ult i64 %t.332, %partial_n1, !dbg !13
  %t.334 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.335 = zext i32 %t.334 to i64, !dbg !13
  %t.336 = mul i64 %t.335, 64, !dbg !13
  %t.337 = add i64 %t.336, %t.323, !dbg !13
  %t.338 = icmp ult i64 %t.337, %partial_n2, !dbg !13
  %t.339 = and i1 %t.328, %t.321, !dbg !13
  %t.340 = and i1 %t.339, %t.331, !dbg !13
  %t.341 = and i1 %t.340, %t.333, !dbg !13
  %t.342 = and i1 %t.341, %t.338, !dbg !13
  br i1 %t.342, label %guard.taken.343, label %guard.skip.344, !dbg !13
guard.taken.343:
  %t.345 = mul i64 %t.330, %partial_s0, !dbg !13
  %t.346 = add i64 %partial_off, %t.345, !dbg !13
  %t.347 = mul i64 %t.332, %partial_s1, !dbg !13
  %t.348 = add i64 %t.346, %t.347, !dbg !13
  %t.349 = mul i64 %t.337, %partial_s2, !dbg !13
  %t.350 = add i64 %t.348, %t.349, !dbg !13
  %t.351 = getelementptr float, ptr addrspace(1) %partial, i64 %t.350, !dbg !13
  store float %t.327, ptr addrspace(1) %t.351, align 4, !dbg !13
  br label %guard.skip.344, !dbg !13
guard.skip.344:
  %t.352 = load i64, ptr %krn.count.312.slot, !dbg !13
  %t.353 = add i64 %t.352, 1, !dbg !13
  store i64 %t.353, ptr %krn.count.312.slot, !dbg !13
  br label %count.head.313, !dbg !10
count.end.315:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!14}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_reduce.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "sum_middle", scope: !1, file: !1, line: 26, type: !4, scopeLine: 26, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 26, column: 1, scope: !5)
!7 = !DILocation(line: 27, column: 15, scope: !5)
!8 = !DILocation(line: 27, column: 5, scope: !5)
!9 = !DILocation(line: 28, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 29, column: 5, scope: !5)
!12 = !DILocation(line: 30, column: 9, scope: !5)
!13 = !DILocation(line: 31, column: 5, scope: !5)
!14 = !{ptr @sum_middle, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
