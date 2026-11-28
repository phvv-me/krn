; krn 0.0.1, kernel sum_middle, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)

define void @sum_middle(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %partial, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n1.slot = getelementptr i64, i64 addrspace(2)* %x_n1.base, i64 1
  %x_n1 = load i64, i64 addrspace(2)* %x_n1.slot, align 8
  %x_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n2.slot = getelementptr i64, i64 addrspace(2)* %x_n2.base, i64 2
  %x_n2 = load i64, i64 addrspace(2)* %x_n2.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 6
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %partial_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %partial_n0.slot = getelementptr i64, i64 addrspace(2)* %partial_n0.base, i64 7
  %partial_n0 = load i64, i64 addrspace(2)* %partial_n0.slot, align 8
  %partial_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %partial_n1.slot = getelementptr i64, i64 addrspace(2)* %partial_n1.base, i64 8
  %partial_n1 = load i64, i64 addrspace(2)* %partial_n1.slot, align 8
  %partial_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %partial_n2.slot = getelementptr i64, i64 addrspace(2)* %partial_n2.base, i64 9
  %partial_n2 = load i64, i64 addrspace(2)* %partial_n2.slot, align 8
  %partial_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %partial_off.slot = getelementptr i64, i64 addrspace(2)* %partial_off.base, i64 13
  %partial_off = load i64, i64 addrspace(2)* %partial_off.slot, align 8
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
  %krn.lane.acc.200.slot = alloca i32, !dbg !6
  %krn.count.304.slot = alloca i64, !dbg !6
  %krn.count.346.slot = alloca i64, !dbg !6
  %total.slot = alloca [1 x float], !dbg !6
  %total.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.68.slot = alloca [64 x float], !dbg !6
  %krn.table.68.valid.slot = alloca [64 x i1], !dbg !6
  %total.local = bitcast [1 x float]* %total.slot to float*, !dbg !6
  %total.valid.local = bitcast [1 x i1]* %total.valid.slot to i1*, !dbg !6
  %krn.table.68.local = bitcast [64 x float]* %krn.table.68.slot to float*, !dbg !6
  %krn.table.68.valid.local = bitcast [64 x i1]* %krn.table.68.valid.slot to i1*, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  store i32 %t.1, i32* %_element_2.slot, !dbg !7
  %t.2 = load i32, i32* %_element_2.slot, !dbg !8
  store i32 %t.2, i32* %b.slot, !dbg !8
  store i64 0, i64* %total.box0.low.slot, !dbg !9
  store i64 1, i64* %total.box0.high.slot, !dbg !9
  store i64 0, i64* %total.box1.low.slot, !dbg !9
  store i64 64, i64* %total.box1.high.slot, !dbg !9
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.4 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.5 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.6 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.7 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.8 = mul i32 %t.4, %t.6, !dbg !9
  %t.9 = mul i32 %t.5, %t.6, !dbg !9
  %t.10 = mul i32 %t.9, %t.7, !dbg !9
  %t.11 = add i32 %t.3, %t.8, !dbg !9
  %t.12 = add i32 %t.11, %t.10, !dbg !9
  %t.13 = zext i32 %t.12 to i64, !dbg !9
  store i64 0, i64* %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !9
count.head.15:
  %t.18 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.19 = icmp slt i64 %t.18, 1, !dbg !9
  br i1 %t.19, label %count.body.16, label %count.end.17, !dbg !9
count.body.16:
  %t.20 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.21 = mul i64 %t.20, 128, !dbg !9
  %t.22 = add i64 %t.13, %t.21, !dbg !9
  %t.23 = icmp ult i64 %t.22, 64, !dbg !9
  %t.24 = select i1 %t.23, i64 %t.22, i64 63, !dbg !9
  %t.25 = urem i64 %t.24, 64, !dbg !9
  %t.26 = udiv i64 %t.24, 64, !dbg !9
  %t.27 = getelementptr float, float* %total.local, i64 %t.20, !dbg !9
  store float 0x0000000000000000, float* %t.27, align 4, !dbg !9
  %t.28 = getelementptr i1, i1* %total.valid.local, i64 %t.20, !dbg !9
  store i1 true, i1* %t.28, align 1, !dbg !9
  %t.29 = load i64, i64* %krn.count.14.slot, !dbg !9
  %t.30 = add i64 %t.29, 1, !dbg !9
  store i64 %t.30, i64* %krn.count.14.slot, !dbg !9
  br label %count.head.15, !dbg !10
count.end.17:
  store i64 0, i64* %krn.count.31.slot, !dbg !11
  br label %for.head.32, !dbg !11
for.head.32:
  %t.35 = load i64, i64* %krn.count.31.slot, !dbg !11
  %t.36 = icmp slt i64 %t.35, %x_n1, !dbg !11
  br i1 %t.36, label %for.body.33, label %for.end.34, !dbg !11
for.body.33:
  %t.37 = load i64, i64* %krn.count.31.slot, !dbg !11
  store i64 %t.37, i64* %r_start.slot, !dbg !11
  %t.38 = load i64, i64* %total.box0.low.slot, !dbg !12
  %t.39 = load i64, i64* %total.box0.high.slot, !dbg !12
  %t.40 = load i64, i64* %total.box1.low.slot, !dbg !12
  %t.41 = load i64, i64* %total.box1.high.slot, !dbg !12
  %t.42 = load i64, i64* %r_start.slot, !dbg !12
  %t.43 = icmp slt i64 %t.42, 0, !dbg !12
  %t.44 = sub i64 0, %t.42, !dbg !12
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !12
  %t.46 = sub i64 %x_n1, %t.42, !dbg !12
  %t.47 = icmp slt i64 64, %t.46, !dbg !12
  %t.48 = select i1 %t.47, i64 64, i64 %t.46, !dbg !12
  %t.49 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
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
  store i64 %t.61, i64* %total.box0.low.slot, !dbg !12
  store i64 %t.63, i64* %total.box0.high.slot, !dbg !12
  store i64 %t.65, i64* %total.box1.low.slot, !dbg !12
  store i64 %t.67, i64* %total.box1.high.slot, !dbg !12
  store i64 0, i64* %krn.tile.axis.69.slot, !dbg !12
  br label %tile.head.70, !dbg !12
tile.head.70:
  %t.73 = load i64, i64* %krn.tile.axis.69.slot, !dbg !12
  %t.74 = icmp slt i64 %t.73, 1, !dbg !12
  br i1 %t.74, label %tile.body.71, label %tile.end.72, !dbg !12
tile.body.71:
  %t.75 = load i64, i64* %krn.tile.axis.69.slot, !dbg !12
  store i64 0, i64* %krn.tile.axis.76.slot, !dbg !12
  br label %tile.head.77, !dbg !12
tile.head.77:
  %t.80 = load i64, i64* %krn.tile.axis.76.slot, !dbg !12
  %t.81 = icmp slt i64 %t.80, 64, !dbg !12
  br i1 %t.81, label %tile.body.78, label %tile.end.79, !dbg !12
tile.body.78:
  %t.82 = load i64, i64* %krn.tile.axis.76.slot, !dbg !12
  %t.83 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.84 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.85 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.86 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.87 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.88 = mul i32 %t.84, %t.86, !dbg !12
  %t.89 = mul i32 %t.85, %t.86, !dbg !12
  %t.90 = mul i32 %t.89, %t.87, !dbg !12
  %t.91 = add i32 %t.83, %t.88, !dbg !12
  %t.92 = add i32 %t.91, %t.90, !dbg !12
  %t.93 = zext i32 %t.92 to i64, !dbg !12
  %t.94 = trunc i64 %t.93 to i32, !dbg !12
  store float 0x8000000000000000, float* %krn.lane.acc.95.slot, !dbg !12
  %t.96 = icmp ult i64 %t.93, 64, !dbg !12
  %t.97 = select i1 %t.96, i64 %t.93, i64 0, !dbg !12
  %t.98 = load i32, i32* %b.slot, !dbg !12
  %t.99 = zext i32 %t.98 to i64, !dbg !12
  %t.100 = icmp ult i64 %t.99, %x_n0, !dbg !12
  %t.101 = load i64, i64* %r_start.slot, !dbg !12
  %t.102 = add i64 %t.101, %t.97, !dbg !12
  %t.103 = icmp ult i64 %t.102, %x_n1, !dbg !12
  %t.104 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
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
  %t.120 = mul i64 %t.119, 4, !dbg !12
  %t.121 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.120, !dbg !12
  %t.122 = bitcast i8 addrspace(1)* %t.121 to float addrspace(1)*, !dbg !12
  %t.123 = load float, float addrspace(1)* %t.122, align 4, !dbg !12
  br label %tile.end.113, !dbg !12
tile.miss.112:
  br label %tile.end.113, !dbg !12
tile.end.113:
  %t.124 = phi float [ %t.123, %tile.load.111 ], [ 0x0000000000000000, %tile.miss.112 ], !dbg !12
  %t.125 = and i1 %t.110, %t.96, !dbg !12
  %t.126 = and i1 %t.125, %t.96, !dbg !12
  %t.127 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.128 = fadd float %t.127, %t.124, !dbg !12
  %t.129 = select i1 %t.126, float %t.128, float %t.127, !dbg !12
  store float %t.129, float* %krn.lane.acc.95.slot, !dbg !12
  %t.130 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.131 = bitcast float %t.130 to i32, !dbg !12
  %t.132 = trunc i32 16 to i16, !dbg !12
  %t.133 = call i32 @air.simd_shuffle_xor.i32(i32 %t.131, i16 %t.132), !dbg !12
  %t.134 = bitcast i32 %t.133 to float, !dbg !12
  %t.135 = fadd float %t.130, %t.134, !dbg !12
  store float %t.135, float* %krn.lane.acc.95.slot, !dbg !12
  %t.136 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.137 = bitcast float %t.136 to i32, !dbg !12
  %t.138 = trunc i32 8 to i16, !dbg !12
  %t.139 = call i32 @air.simd_shuffle_xor.i32(i32 %t.137, i16 %t.138), !dbg !12
  %t.140 = bitcast i32 %t.139 to float, !dbg !12
  %t.141 = fadd float %t.136, %t.140, !dbg !12
  store float %t.141, float* %krn.lane.acc.95.slot, !dbg !12
  %t.142 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.143 = bitcast float %t.142 to i32, !dbg !12
  %t.144 = trunc i32 4 to i16, !dbg !12
  %t.145 = call i32 @air.simd_shuffle_xor.i32(i32 %t.143, i16 %t.144), !dbg !12
  %t.146 = bitcast i32 %t.145 to float, !dbg !12
  %t.147 = fadd float %t.142, %t.146, !dbg !12
  store float %t.147, float* %krn.lane.acc.95.slot, !dbg !12
  %t.148 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.149 = bitcast float %t.148 to i32, !dbg !12
  %t.150 = trunc i32 2 to i16, !dbg !12
  %t.151 = call i32 @air.simd_shuffle_xor.i32(i32 %t.149, i16 %t.150), !dbg !12
  %t.152 = bitcast i32 %t.151 to float, !dbg !12
  %t.153 = fadd float %t.148, %t.152, !dbg !12
  store float %t.153, float* %krn.lane.acc.95.slot, !dbg !12
  %t.154 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  %t.155 = bitcast float %t.154 to i32, !dbg !12
  %t.156 = trunc i32 1 to i16, !dbg !12
  %t.157 = call i32 @air.simd_shuffle_xor.i32(i32 %t.155, i16 %t.156), !dbg !12
  %t.158 = bitcast i32 %t.157 to float, !dbg !12
  %t.159 = fadd float %t.154, %t.158, !dbg !12
  store float %t.159, float* %krn.lane.acc.95.slot, !dbg !12
  %t.160 = lshr i32 %t.94, 5, !dbg !12
  %t.161 = and i32 %t.94, 31, !dbg !12
  %t.162 = icmp eq i32 %t.161, 0, !dbg !12
  br i1 %t.162, label %lane.lead.163, label %lane.merged.164, !dbg !12
lane.lead.163:
  %t.165 = mul i32 %t.160, 4, !dbg !12
  %t.166 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.165, !dbg !12
  %t.167 = bitcast i8 addrspace(3)* %t.166 to float addrspace(3)*, !dbg !12
  %t.168 = load float, float* %krn.lane.acc.95.slot, !dbg !12
  store float %t.168, float addrspace(3)* %t.167, align 4, !dbg !12
  br label %lane.merged.164, !dbg !12
lane.merged.164:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.169 = mul i32 0, 4, !dbg !12
  %t.170 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.169, !dbg !12
  %t.171 = bitcast i8 addrspace(3)* %t.170 to float addrspace(3)*, !dbg !12
  %t.172 = load float, float addrspace(3)* %t.171, align 4, !dbg !12
  %t.173 = mul i32 1, 4, !dbg !12
  %t.174 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.173, !dbg !12
  %t.175 = bitcast i8 addrspace(3)* %t.174 to float addrspace(3)*, !dbg !12
  %t.176 = load float, float addrspace(3)* %t.175, align 4, !dbg !12
  %t.177 = fadd float %t.172, %t.176, !dbg !12
  %t.178 = mul i32 2, 4, !dbg !12
  %t.179 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.178, !dbg !12
  %t.180 = bitcast i8 addrspace(3)* %t.179 to float addrspace(3)*, !dbg !12
  %t.181 = load float, float addrspace(3)* %t.180, align 4, !dbg !12
  %t.182 = fadd float %t.177, %t.181, !dbg !12
  %t.183 = mul i32 3, 4, !dbg !12
  %t.184 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.183, !dbg !12
  %t.185 = bitcast i8 addrspace(3)* %t.184 to float addrspace(3)*, !dbg !12
  %t.186 = load float, float addrspace(3)* %t.185, align 4, !dbg !12
  %t.187 = fadd float %t.182, %t.186, !dbg !12
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.188 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.189 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.190 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.191 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.192 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.193 = mul i32 %t.189, %t.191, !dbg !12
  %t.194 = mul i32 %t.190, %t.191, !dbg !12
  %t.195 = mul i32 %t.194, %t.192, !dbg !12
  %t.196 = add i32 %t.188, %t.193, !dbg !12
  %t.197 = add i32 %t.196, %t.195, !dbg !12
  %t.198 = zext i32 %t.197 to i64, !dbg !12
  %t.199 = trunc i64 %t.198 to i32, !dbg !12
  store i32 0, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.201 = icmp ult i64 %t.198, 64, !dbg !12
  %t.202 = select i1 %t.201, i64 %t.198, i64 0, !dbg !12
  %t.203 = load i32, i32* %b.slot, !dbg !12
  %t.204 = zext i32 %t.203 to i64, !dbg !12
  %t.205 = icmp ult i64 %t.204, %x_n0, !dbg !12
  %t.206 = load i64, i64* %r_start.slot, !dbg !12
  %t.207 = add i64 %t.206, %t.202, !dbg !12
  %t.208 = icmp ult i64 %t.207, %x_n1, !dbg !12
  %t.209 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.210 = zext i32 %t.209 to i64, !dbg !12
  %t.211 = mul i64 %t.210, 64, !dbg !12
  %t.212 = add i64 %t.211, %t.82, !dbg !12
  %t.213 = icmp ult i64 %t.212, %x_n2, !dbg !12
  %t.214 = and i1 %t.205, %t.208, !dbg !12
  %t.215 = and i1 %t.214, %t.213, !dbg !12
  br i1 %t.215, label %tile.load.216, label %tile.miss.217, !dbg !12
tile.load.216:
  %t.219 = mul i64 %t.204, %x_s0, !dbg !12
  %t.220 = add i64 %x_off, %t.219, !dbg !12
  %t.221 = mul i64 %t.207, %x_s1, !dbg !12
  %t.222 = add i64 %t.220, %t.221, !dbg !12
  %t.223 = mul i64 %t.212, %x_s2, !dbg !12
  %t.224 = add i64 %t.222, %t.223, !dbg !12
  %t.225 = mul i64 %t.224, 4, !dbg !12
  %t.226 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.225, !dbg !12
  %t.227 = bitcast i8 addrspace(1)* %t.226 to float addrspace(1)*, !dbg !12
  %t.228 = load float, float addrspace(1)* %t.227, align 4, !dbg !12
  br label %tile.end.218, !dbg !12
tile.miss.217:
  br label %tile.end.218, !dbg !12
tile.end.218:
  %t.229 = phi float [ %t.228, %tile.load.216 ], [ 0x0000000000000000, %tile.miss.217 ], !dbg !12
  %t.230 = zext i1 %t.215 to i32, !dbg !12
  %t.231 = and i1 %t.201, %t.201, !dbg !12
  %t.232 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.233 = add i32 %t.232, %t.230, !dbg !12
  %t.234 = select i1 %t.231, i32 %t.233, i32 %t.232, !dbg !12
  store i32 %t.234, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.235 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.236 = trunc i32 16 to i16, !dbg !12
  %t.237 = call i32 @air.simd_shuffle_xor.i32(i32 %t.235, i16 %t.236), !dbg !12
  %t.238 = add i32 %t.235, %t.237, !dbg !12
  store i32 %t.238, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.239 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.240 = trunc i32 8 to i16, !dbg !12
  %t.241 = call i32 @air.simd_shuffle_xor.i32(i32 %t.239, i16 %t.240), !dbg !12
  %t.242 = add i32 %t.239, %t.241, !dbg !12
  store i32 %t.242, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.243 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.244 = trunc i32 4 to i16, !dbg !12
  %t.245 = call i32 @air.simd_shuffle_xor.i32(i32 %t.243, i16 %t.244), !dbg !12
  %t.246 = add i32 %t.243, %t.245, !dbg !12
  store i32 %t.246, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.247 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.248 = trunc i32 2 to i16, !dbg !12
  %t.249 = call i32 @air.simd_shuffle_xor.i32(i32 %t.247, i16 %t.248), !dbg !12
  %t.250 = add i32 %t.247, %t.249, !dbg !12
  store i32 %t.250, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.251 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.252 = trunc i32 1 to i16, !dbg !12
  %t.253 = call i32 @air.simd_shuffle_xor.i32(i32 %t.251, i16 %t.252), !dbg !12
  %t.254 = add i32 %t.251, %t.253, !dbg !12
  store i32 %t.254, i32* %krn.lane.acc.200.slot, !dbg !12
  %t.255 = lshr i32 %t.199, 5, !dbg !12
  %t.256 = and i32 %t.199, 31, !dbg !12
  %t.257 = icmp eq i32 %t.256, 0, !dbg !12
  br i1 %t.257, label %lane.lead.258, label %lane.merged.259, !dbg !12
lane.lead.258:
  %t.260 = mul i32 %t.255, 4, !dbg !12
  %t.261 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.260, !dbg !12
  %t.262 = bitcast i8 addrspace(3)* %t.261 to i32 addrspace(3)*, !dbg !12
  %t.263 = load i32, i32* %krn.lane.acc.200.slot, !dbg !12
  store i32 %t.263, i32 addrspace(3)* %t.262, align 4, !dbg !12
  br label %lane.merged.259, !dbg !12
lane.merged.259:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.264 = mul i32 0, 4, !dbg !12
  %t.265 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.264, !dbg !12
  %t.266 = bitcast i8 addrspace(3)* %t.265 to i32 addrspace(3)*, !dbg !12
  %t.267 = load i32, i32 addrspace(3)* %t.266, align 4, !dbg !12
  %t.268 = mul i32 1, 4, !dbg !12
  %t.269 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.268, !dbg !12
  %t.270 = bitcast i8 addrspace(3)* %t.269 to i32 addrspace(3)*, !dbg !12
  %t.271 = load i32, i32 addrspace(3)* %t.270, align 4, !dbg !12
  %t.272 = add i32 %t.267, %t.271, !dbg !12
  %t.273 = mul i32 2, 4, !dbg !12
  %t.274 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.273, !dbg !12
  %t.275 = bitcast i8 addrspace(3)* %t.274 to i32 addrspace(3)*, !dbg !12
  %t.276 = load i32, i32 addrspace(3)* %t.275, align 4, !dbg !12
  %t.277 = add i32 %t.272, %t.276, !dbg !12
  %t.278 = mul i32 3, 4, !dbg !12
  %t.279 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.278, !dbg !12
  %t.280 = bitcast i8 addrspace(3)* %t.279 to i32 addrspace(3)*, !dbg !12
  %t.281 = load i32, i32 addrspace(3)* %t.280, align 4, !dbg !12
  %t.282 = add i32 %t.277, %t.281, !dbg !12
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.283 = icmp ne i32 %t.282, 0, !dbg !12
  %t.284 = select i1 %t.283, float %t.187, float 0x0000000000000000, !dbg !12
  %t.285 = mul i64 %t.75, 64, !dbg !12
  %t.286 = add i64 %t.285, %t.82, !dbg !12
  %t.287 = getelementptr float, float* %krn.table.68.local, i64 %t.286, !dbg !12
  store float %t.284, float* %t.287, align 4, !dbg !12
  %t.288 = getelementptr i1, i1* %krn.table.68.valid.local, i64 %t.286, !dbg !12
  store i1 %t.283, i1* %t.288, align 1, !dbg !12
  %t.289 = load i64, i64* %krn.tile.axis.76.slot, !dbg !12
  %t.290 = add i64 %t.289, 1, !dbg !12
  store i64 %t.290, i64* %krn.tile.axis.76.slot, !dbg !12
  br label %tile.head.77, !dbg !10
tile.end.79:
  %t.291 = load i64, i64* %krn.tile.axis.69.slot, !dbg !12
  %t.292 = add i64 %t.291, 1, !dbg !12
  store i64 %t.292, i64* %krn.tile.axis.69.slot, !dbg !12
  br label %tile.head.70, !dbg !10
tile.end.72:
  %t.293 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.294 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.295 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.296 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.297 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.298 = mul i32 %t.294, %t.296, !dbg !12
  %t.299 = mul i32 %t.295, %t.296, !dbg !12
  %t.300 = mul i32 %t.299, %t.297, !dbg !12
  %t.301 = add i32 %t.293, %t.298, !dbg !12
  %t.302 = add i32 %t.301, %t.300, !dbg !12
  %t.303 = zext i32 %t.302 to i64, !dbg !12
  store i64 0, i64* %krn.count.304.slot, !dbg !12
  br label %count.head.305, !dbg !12
count.head.305:
  %t.308 = load i64, i64* %krn.count.304.slot, !dbg !12
  %t.309 = icmp slt i64 %t.308, 1, !dbg !12
  br i1 %t.309, label %count.body.306, label %count.end.307, !dbg !12
count.body.306:
  %t.310 = load i64, i64* %krn.count.304.slot, !dbg !12
  %t.311 = mul i64 %t.310, 128, !dbg !12
  %t.312 = add i64 %t.303, %t.311, !dbg !12
  %t.313 = icmp ult i64 %t.312, 64, !dbg !12
  %t.314 = select i1 %t.313, i64 %t.312, i64 63, !dbg !12
  %t.315 = urem i64 %t.314, 64, !dbg !12
  %t.316 = udiv i64 %t.314, 64, !dbg !12
  %t.317 = getelementptr float, float* %total.local, i64 %t.310, !dbg !12
  %t.318 = getelementptr i1, i1* %total.valid.local, i64 %t.310, !dbg !12
  %t.319 = load float, float* %t.317, align 4, !dbg !12
  %t.320 = load i1, i1* %t.318, align 1, !dbg !12
  %t.321 = mul i64 0, 64, !dbg !12
  %t.322 = add i64 %t.321, %t.315, !dbg !12
  %t.323 = getelementptr float, float* %krn.table.68.local, i64 %t.322, !dbg !12
  %t.324 = getelementptr i1, i1* %krn.table.68.valid.local, i64 %t.322, !dbg !12
  %t.325 = load float, float* %t.323, align 4, !dbg !12
  %t.326 = load i1, i1* %t.324, align 1, !dbg !12
  %t.327 = fadd float %t.319, %t.325, !dbg !12
  %t.328 = and i1 %t.320, %t.326, !dbg !12
  %t.329 = getelementptr float, float* %total.local, i64 %t.310, !dbg !12
  store float %t.327, float* %t.329, align 4, !dbg !12
  %t.330 = getelementptr i1, i1* %total.valid.local, i64 %t.310, !dbg !12
  store i1 %t.328, i1* %t.330, align 1, !dbg !12
  %t.331 = load i64, i64* %krn.count.304.slot, !dbg !12
  %t.332 = add i64 %t.331, 1, !dbg !12
  store i64 %t.332, i64* %krn.count.304.slot, !dbg !12
  br label %count.head.305, !dbg !10
count.end.307:
  %t.333 = load i64, i64* %krn.count.31.slot, !dbg !12
  %t.334 = add i64 %t.333, 64, !dbg !12
  store i64 %t.334, i64* %krn.count.31.slot, !dbg !12
  br label %for.head.32, !dbg !12
for.end.34:
  %t.335 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.336 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.337 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.338 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.339 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.340 = mul i32 %t.336, %t.338, !dbg !13
  %t.341 = mul i32 %t.337, %t.338, !dbg !13
  %t.342 = mul i32 %t.341, %t.339, !dbg !13
  %t.343 = add i32 %t.335, %t.340, !dbg !13
  %t.344 = add i32 %t.343, %t.342, !dbg !13
  %t.345 = zext i32 %t.344 to i64, !dbg !13
  store i64 0, i64* %krn.count.346.slot, !dbg !13
  br label %count.head.347, !dbg !13
count.head.347:
  %t.350 = load i64, i64* %krn.count.346.slot, !dbg !13
  %t.351 = icmp slt i64 %t.350, 1, !dbg !13
  br i1 %t.351, label %count.body.348, label %count.end.349, !dbg !13
count.body.348:
  %t.352 = load i64, i64* %krn.count.346.slot, !dbg !13
  %t.353 = mul i64 %t.352, 128, !dbg !13
  %t.354 = add i64 %t.345, %t.353, !dbg !13
  %t.355 = icmp ult i64 %t.354, 64, !dbg !13
  %t.356 = select i1 %t.355, i64 %t.354, i64 63, !dbg !13
  %t.357 = urem i64 %t.356, 64, !dbg !13
  %t.358 = udiv i64 %t.356, 64, !dbg !13
  %t.359 = getelementptr float, float* %total.local, i64 %t.352, !dbg !13
  %t.360 = getelementptr i1, i1* %total.valid.local, i64 %t.352, !dbg !13
  %t.361 = load float, float* %t.359, align 4, !dbg !13
  %t.362 = load i1, i1* %t.360, align 1, !dbg !13
  %t.363 = load i32, i32* %b.slot, !dbg !13
  %t.364 = zext i32 %t.363 to i64, !dbg !13
  %t.365 = icmp ult i64 %t.364, %partial_n0, !dbg !13
  %t.366 = add i64 0, %t.358, !dbg !13
  %t.367 = icmp ult i64 %t.366, %partial_n1, !dbg !13
  %t.368 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.369 = zext i32 %t.368 to i64, !dbg !13
  %t.370 = mul i64 %t.369, 64, !dbg !13
  %t.371 = add i64 %t.370, %t.357, !dbg !13
  %t.372 = icmp ult i64 %t.371, %partial_n2, !dbg !13
  %t.373 = and i1 %t.362, %t.355, !dbg !13
  %t.374 = and i1 %t.373, %t.365, !dbg !13
  %t.375 = and i1 %t.374, %t.367, !dbg !13
  %t.376 = and i1 %t.375, %t.372, !dbg !13
  br i1 %t.376, label %guard.taken.377, label %guard.skip.378, !dbg !13
guard.taken.377:
  %t.379 = mul i64 %t.364, %partial_s0, !dbg !13
  %t.380 = add i64 %partial_off, %t.379, !dbg !13
  %t.381 = mul i64 %t.366, %partial_s1, !dbg !13
  %t.382 = add i64 %t.380, %t.381, !dbg !13
  %t.383 = mul i64 %t.371, %partial_s2, !dbg !13
  %t.384 = add i64 %t.382, %t.383, !dbg !13
  %t.385 = mul i64 %t.384, 4, !dbg !13
  %t.386 = getelementptr i8, i8 addrspace(1)* %partial, i64 %t.385, !dbg !13
  %t.387 = bitcast i8 addrspace(1)* %t.386 to float addrspace(1)*, !dbg !13
  store float %t.361, float addrspace(1)* %t.387, align 4, !dbg !13
  br label %guard.skip.378, !dbg !13
guard.skip.378:
  %t.388 = load i64, i64* %krn.count.346.slot, !dbg !13
  %t.389 = add i64 %t.388, 1, !dbg !13
  store i64 %t.389, i64* %krn.count.346.slot, !dbg !13
  br label %count.head.347, !dbg !10
count.end.349:
  ret void, !dbg !6
}
!air.kernel = !{!22}
!air.version = !{!23}
!air.language_version = !{!24}
!air.compile_options = !{!25, !26}
!llvm.module.flags = !{!27, !28, !29, !30, !31, !32, !33}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_reduce.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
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
!14 = !{}
!15 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!18 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!19 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!20 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!21 = !{!15, !16, !17, !18, !19, !20}
!22 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_middle, !14, !21}
!23 = !{i32 2, i32 9, i32 0}
!24 = !{!"Metal", i32 4, i32 1, i32 0}
!25 = !{!"air.compile.denorms_disable"}
!26 = !{!"air.compile.fast_math_disable"}
!27 = !{i32 1, !"wchar_size", i32 4}
!28 = !{i32 7, !"air.max_device_buffers", i32 31}
!29 = !{i32 7, !"air.max_constant_buffers", i32 31}
!30 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!31 = !{i32 7, !"air.max_textures", i32 128}
!32 = !{i32 7, !"air.max_read_write_textures", i32 8}
!33 = !{i32 7, !"air.max_samplers", i32 16}
