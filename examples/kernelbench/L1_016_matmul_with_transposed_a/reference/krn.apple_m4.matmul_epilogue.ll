; krn 0.0.1, kernel matmul_epilogue, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.stage.36 = internal addrspace(3) global [512 x i8] undef, align 16
@krn.stage.179 = internal addrspace(3) global [512 x i8] undef, align 16
declare void @air.wg.barrier(i32, i32, i32)
declare float @llvm.fma.f32(float, float, float)

define void @matmul_epilogue(i8 addrspace(1)* readonly nocapture %a, i8 addrspace(1)* readonly nocapture %b, i8 addrspace(1)* readonly nocapture %bias, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid) !dbg !5 {
krn.entry:
  %a_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n0.slot = getelementptr i64, i64 addrspace(2)* %a_n0.base, i64 0
  %a_n0 = load i64, i64 addrspace(2)* %a_n0.slot, align 8
  %a_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n1.slot = getelementptr i64, i64 addrspace(2)* %a_n1.base, i64 1
  %a_n1 = load i64, i64 addrspace(2)* %a_n1.slot, align 8
  %a_s0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_s0.slot = getelementptr i64, i64 addrspace(2)* %a_s0.base, i64 2
  %a_s0 = load i64, i64 addrspace(2)* %a_s0.slot, align 8
  %a_s1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_s1.slot = getelementptr i64, i64 addrspace(2)* %a_s1.base, i64 3
  %a_s1 = load i64, i64 addrspace(2)* %a_s1.slot, align 8
  %a_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_off.slot = getelementptr i64, i64 addrspace(2)* %a_off.base, i64 4
  %a_off = load i64, i64 addrspace(2)* %a_off.slot, align 8
  %b_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %b_n0.slot = getelementptr i64, i64 addrspace(2)* %b_n0.base, i64 5
  %b_n0 = load i64, i64 addrspace(2)* %b_n0.slot, align 8
  %b_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %b_n1.slot = getelementptr i64, i64 addrspace(2)* %b_n1.base, i64 6
  %b_n1 = load i64, i64 addrspace(2)* %b_n1.slot, align 8
  %b_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %b_off.slot = getelementptr i64, i64 addrspace(2)* %b_off.base, i64 9
  %b_off = load i64, i64 addrspace(2)* %b_off.slot, align 8
  %bias_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %bias_n0.slot = getelementptr i64, i64 addrspace(2)* %bias_n0.base, i64 10
  %bias_n0 = load i64, i64 addrspace(2)* %bias_n0.slot, align 8
  %bias_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %bias_off.slot = getelementptr i64, i64 addrspace(2)* %bias_off.base, i64 12
  %bias_off = load i64, i64 addrspace(2)* %bias_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 13
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 14
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 17
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %bias_s0 = add i64 0, 1
  %b_s1 = add i64 0, 1
  %b_s0 = mul i64 %b_s1, %b_n1
  %acc.box0.low.slot = alloca i64, !dbg !6
  %acc.box0.high.slot = alloca i64, !dbg !6
  %acc.box1.low.slot = alloca i64, !dbg !6
  %acc.box1.high.slot = alloca i64, !dbg !6
  %krn.count.12.slot = alloca i64, !dbg !6
  %ks_start.slot = alloca i64, !dbg !6
  %krn.count.29.slot = alloca i64, !dbg !6
  %krn.count.76.slot = alloca i64, !dbg !6
  %krn.count.131.slot = alloca i64, !dbg !6
  %krn.count.219.slot = alloca i64, !dbg !6
  %krn.count.274.slot = alloca i64, !dbg !6
  %krn.count.369.slot = alloca i64, !dbg !6
  %product.sum.394.slot = alloca float, !dbg !6
  %krn.tile.axis.395.slot = alloca i64, !dbg !6
  %krn.count.493.slot = alloca i64, !dbg !6
  %acc.slot = alloca [2 x float], !dbg !6
  %acc.valid.slot = alloca [2 x i1], !dbg !6
  %acc.local = bitcast [2 x float]* %acc.slot to float*, !dbg !6
  %acc.valid.local = bitcast [2 x i1]* %acc.valid.slot to i1*, !dbg !6
  store i64 0, i64* %acc.box0.low.slot, !dbg !7
  store i64 16, i64* %acc.box0.high.slot, !dbg !7
  store i64 0, i64* %acc.box1.low.slot, !dbg !7
  store i64 16, i64* %acc.box1.high.slot, !dbg !7
  %t.1 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !7
  %t.2 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !7
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !7
  %t.4 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.5 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  store i64 0, i64* %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !7
count.head.13:
  %t.16 = load i64, i64* %krn.count.12.slot, !dbg !7
  %t.17 = icmp slt i64 %t.16, 2, !dbg !7
  br i1 %t.17, label %count.body.14, label %count.end.15, !dbg !7
count.body.14:
  %t.18 = load i64, i64* %krn.count.12.slot, !dbg !7
  %t.19 = mul i64 %t.18, 128, !dbg !7
  %t.20 = add i64 %t.11, %t.19, !dbg !7
  %t.21 = icmp ult i64 %t.20, 256, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 255, !dbg !7
  %t.23 = urem i64 %t.22, 16, !dbg !7
  %t.24 = udiv i64 %t.22, 16, !dbg !7
  %t.25 = getelementptr float, float* %acc.local, i64 %t.18, !dbg !7
  store float 0x0000000000000000, float* %t.25, align 4, !dbg !7
  %t.26 = getelementptr i1, i1* %acc.valid.local, i64 %t.18, !dbg !7
  store i1 true, i1* %t.26, align 1, !dbg !7
  %t.27 = load i64, i64* %krn.count.12.slot, !dbg !7
  %t.28 = add i64 %t.27, 1, !dbg !7
  store i64 %t.28, i64* %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !8
count.end.15:
  store i64 0, i64* %krn.count.29.slot, !dbg !9
  br label %for.head.30, !dbg !9
for.head.30:
  %t.33 = load i64, i64* %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, %a_n1, !dbg !9
  br i1 %t.34, label %for.body.31, label %for.end.32, !dbg !9
for.body.31:
  %t.35 = load i64, i64* %krn.count.29.slot, !dbg !9
  store i64 %t.35, i64* %ks_start.slot, !dbg !9
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.37 = icmp eq i64 %a_s1, 1, !dbg !10
  %t.38 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !10
  %t.39 = zext i32 %t.38 to i64, !dbg !10
  %t.40 = mul i64 %t.39, 16, !dbg !10
  %t.41 = icmp slt i64 %t.40, 0, !dbg !10
  %t.42 = sub i64 0, %t.40, !dbg !10
  %t.43 = select i1 %t.41, i64 %t.42, i64 0, !dbg !10
  %t.44 = sub i64 %a_n0, %t.40, !dbg !10
  %t.45 = icmp slt i64 16, %t.44, !dbg !10
  %t.46 = select i1 %t.45, i64 16, i64 %t.44, !dbg !10
  %t.47 = load i64, i64* %ks_start.slot, !dbg !10
  %t.48 = icmp slt i64 %t.47, 0, !dbg !10
  %t.49 = sub i64 0, %t.47, !dbg !10
  %t.50 = select i1 %t.48, i64 %t.49, i64 0, !dbg !10
  %t.51 = sub i64 %a_n1, %t.47, !dbg !10
  %t.52 = icmp slt i64 8, %t.51, !dbg !10
  %t.53 = select i1 %t.52, i64 8, i64 %t.51, !dbg !10
  %t.54 = icmp eq i64 %t.43, 0, !dbg !10
  %t.55 = icmp eq i64 %t.46, 16, !dbg !10
  %t.56 = icmp eq i64 %t.50, 0, !dbg !10
  %t.57 = icmp eq i64 %t.53, 8, !dbg !10
  %t.58 = and i1 %t.54, %t.55, !dbg !10
  %t.59 = and i1 %t.58, %t.56, !dbg !10
  %t.60 = and i1 %t.59, %t.57, !dbg !10
  %t.61 = and i1 %t.60, %t.37, !dbg !10
  br i1 %t.61, label %choose.taken.62, label %choose.missed.63, !dbg !10
choose.taken.62:
  %t.65 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.66 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.67 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.68 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.69 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.70 = mul i32 %t.66, %t.68, !dbg !10
  %t.71 = mul i32 %t.67, %t.68, !dbg !10
  %t.72 = mul i32 %t.71, %t.69, !dbg !10
  %t.73 = add i32 %t.65, %t.70, !dbg !10
  %t.74 = add i32 %t.73, %t.72, !dbg !10
  %t.75 = zext i32 %t.74 to i64, !dbg !10
  store i64 0, i64* %krn.count.76.slot, !dbg !10
  br label %count.head.77, !dbg !10
count.head.77:
  %t.80 = load i64, i64* %krn.count.76.slot, !dbg !10
  %t.81 = icmp slt i64 %t.80, 1, !dbg !10
  br i1 %t.81, label %count.body.78, label %count.end.79, !dbg !10
count.body.78:
  %t.82 = load i64, i64* %krn.count.76.slot, !dbg !10
  %t.83 = mul i64 %t.82, 128, !dbg !10
  %t.84 = add i64 %t.75, %t.83, !dbg !10
  %t.85 = icmp ult i64 %t.84, 16, !dbg !10
  %t.86 = select i1 %t.85, i64 %t.84, i64 15, !dbg !10
  %t.87 = urem i64 %t.86, 1, !dbg !10
  %t.88 = udiv i64 %t.86, 1, !dbg !10
  %t.89 = mul i64 %t.87, 8, !dbg !10
  %t.90 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !10
  %t.91 = zext i32 %t.90 to i64, !dbg !10
  %t.92 = mul i64 %t.91, 16, !dbg !10
  %t.93 = add i64 %t.92, %t.88, !dbg !10
  %t.94 = icmp ult i64 %t.93, %a_n0, !dbg !10
  %t.95 = load i64, i64* %ks_start.slot, !dbg !10
  %t.96 = add i64 %t.95, %t.89, !dbg !10
  %t.97 = icmp ult i64 %t.96, %a_n1, !dbg !10
  %t.98 = mul i64 %t.93, %a_s0, !dbg !10
  %t.99 = add i64 %a_off, %t.98, !dbg !10
  %t.100 = mul i64 %t.96, %a_s1, !dbg !10
  %t.101 = add i64 %t.99, %t.100, !dbg !10
  %t.102 = mul i64 %t.101, 4, !dbg !10
  %t.103 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.102, !dbg !10
  %t.104 = bitcast i8 addrspace(1)* %t.103 to float addrspace(1)*, !dbg !10
  %t.105 = bitcast float addrspace(1)* %t.104 to <8 x float> addrspace(1)*, !dbg !10
  %t.106 = mul i64 %t.88, 32, !dbg !10
  %t.107 = mul i64 %t.89, 4, !dbg !10
  %t.108 = add i64 %t.106, %t.107, !dbg !10
  %t.109 = lshr i64 %t.108, 2, !dbg !10
  %t.110 = and i64 %t.108, 3, !dbg !10
  %t.111 = shl i64 %t.109, 2, !dbg !10
  %t.112 = add i64 %t.111, %t.110, !dbg !10
  %t.113 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.36 to i8 addrspace(3)*), i64 %t.112, !dbg !10
  %t.114 = bitcast i8 addrspace(3)* %t.113 to <8 x float> addrspace(3)*, !dbg !10
  br i1 %t.85, label %guard.taken.115, label %guard.skip.116, !dbg !10
guard.taken.115:
  %t.117 = load <8 x float>, <8 x float> addrspace(1)* %t.105, align 4, !dbg !10
  store <8 x float> %t.117, <8 x float> addrspace(3)* %t.114, align 4, !dbg !10
  br label %guard.skip.116, !dbg !10
guard.skip.116:
  %t.118 = load i64, i64* %krn.count.76.slot, !dbg !10
  %t.119 = add i64 %t.118, 1, !dbg !10
  store i64 %t.119, i64* %krn.count.76.slot, !dbg !10
  br label %count.head.77, !dbg !8
count.end.79:
  br label %choose.end.64, !dbg !10
choose.missed.63:
  %t.120 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.121 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.122 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.123 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.124 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.125 = mul i32 %t.121, %t.123, !dbg !10
  %t.126 = mul i32 %t.122, %t.123, !dbg !10
  %t.127 = mul i32 %t.126, %t.124, !dbg !10
  %t.128 = add i32 %t.120, %t.125, !dbg !10
  %t.129 = add i32 %t.128, %t.127, !dbg !10
  %t.130 = zext i32 %t.129 to i64, !dbg !10
  store i64 0, i64* %krn.count.131.slot, !dbg !10
  br label %count.head.132, !dbg !10
count.head.132:
  %t.135 = load i64, i64* %krn.count.131.slot, !dbg !10
  %t.136 = icmp slt i64 %t.135, 1, !dbg !10
  br i1 %t.136, label %count.body.133, label %count.end.134, !dbg !10
count.body.133:
  %t.137 = load i64, i64* %krn.count.131.slot, !dbg !10
  %t.138 = mul i64 %t.137, 128, !dbg !10
  %t.139 = add i64 %t.130, %t.138, !dbg !10
  %t.140 = icmp ult i64 %t.139, 128, !dbg !10
  %t.141 = select i1 %t.140, i64 %t.139, i64 127, !dbg !10
  %t.142 = urem i64 %t.141, 8, !dbg !10
  %t.143 = udiv i64 %t.141, 8, !dbg !10
  %t.144 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !10
  %t.145 = zext i32 %t.144 to i64, !dbg !10
  %t.146 = mul i64 %t.145, 16, !dbg !10
  %t.147 = add i64 %t.146, %t.143, !dbg !10
  %t.148 = icmp ult i64 %t.147, %a_n0, !dbg !10
  %t.149 = load i64, i64* %ks_start.slot, !dbg !10
  %t.150 = add i64 %t.149, %t.142, !dbg !10
  %t.151 = icmp ult i64 %t.150, %a_n1, !dbg !10
  %t.152 = and i1 %t.148, %t.151, !dbg !10
  br i1 %t.152, label %tile.load.153, label %tile.miss.154, !dbg !10
tile.load.153:
  %t.156 = mul i64 %t.147, %a_s0, !dbg !10
  %t.157 = add i64 %a_off, %t.156, !dbg !10
  %t.158 = mul i64 %t.150, %a_s1, !dbg !10
  %t.159 = add i64 %t.157, %t.158, !dbg !10
  %t.160 = mul i64 %t.159, 4, !dbg !10
  %t.161 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.160, !dbg !10
  %t.162 = bitcast i8 addrspace(1)* %t.161 to float addrspace(1)*, !dbg !10
  %t.163 = load float, float addrspace(1)* %t.162, align 4, !dbg !10
  br label %tile.end.155, !dbg !10
tile.miss.154:
  br label %tile.end.155, !dbg !10
tile.end.155:
  %t.164 = phi float [ %t.163, %tile.load.153 ], [ 0x0000000000000000, %tile.miss.154 ], !dbg !10
  %t.165 = select i1 %t.152, float %t.164, float 0x0000000000000000, !dbg !10
  br i1 %t.140, label %stage.store.166, label %stage.skip.167, !dbg !10
stage.store.166:
  %t.168 = mul i64 %t.143, 32, !dbg !10
  %t.169 = mul i64 %t.142, 4, !dbg !10
  %t.170 = add i64 %t.168, %t.169, !dbg !10
  %t.171 = lshr i64 %t.170, 2, !dbg !10
  %t.172 = and i64 %t.170, 3, !dbg !10
  %t.173 = shl i64 %t.171, 2, !dbg !10
  %t.174 = add i64 %t.173, %t.172, !dbg !10
  %t.175 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.36 to i8 addrspace(3)*), i64 %t.174, !dbg !10
  %t.176 = bitcast i8 addrspace(3)* %t.175 to float addrspace(3)*, !dbg !10
  store float %t.165, float addrspace(3)* %t.176, align 4, !dbg !10
  br label %stage.skip.167, !dbg !10
stage.skip.167:
  %t.177 = load i64, i64* %krn.count.131.slot, !dbg !10
  %t.178 = add i64 %t.177, 1, !dbg !10
  store i64 %t.178, i64* %krn.count.131.slot, !dbg !10
  br label %count.head.132, !dbg !8
count.end.134:
  br label %choose.end.64, !dbg !10
choose.end.64:
  %t.180 = icmp eq i64 %b_s1, 1, !dbg !10
  %t.181 = load i64, i64* %ks_start.slot, !dbg !10
  %t.182 = icmp slt i64 %t.181, 0, !dbg !10
  %t.183 = sub i64 0, %t.181, !dbg !10
  %t.184 = select i1 %t.182, i64 %t.183, i64 0, !dbg !10
  %t.185 = sub i64 %b_n0, %t.181, !dbg !10
  %t.186 = icmp slt i64 8, %t.185, !dbg !10
  %t.187 = select i1 %t.186, i64 8, i64 %t.185, !dbg !10
  %t.188 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.189 = zext i32 %t.188 to i64, !dbg !10
  %t.190 = mul i64 %t.189, 16, !dbg !10
  %t.191 = icmp slt i64 %t.190, 0, !dbg !10
  %t.192 = sub i64 0, %t.190, !dbg !10
  %t.193 = select i1 %t.191, i64 %t.192, i64 0, !dbg !10
  %t.194 = sub i64 %b_n1, %t.190, !dbg !10
  %t.195 = icmp slt i64 16, %t.194, !dbg !10
  %t.196 = select i1 %t.195, i64 16, i64 %t.194, !dbg !10
  %t.197 = icmp eq i64 %t.184, 0, !dbg !10
  %t.198 = icmp eq i64 %t.187, 8, !dbg !10
  %t.199 = icmp eq i64 %t.193, 0, !dbg !10
  %t.200 = icmp eq i64 %t.196, 16, !dbg !10
  %t.201 = and i1 %t.197, %t.198, !dbg !10
  %t.202 = and i1 %t.201, %t.199, !dbg !10
  %t.203 = and i1 %t.202, %t.200, !dbg !10
  %t.204 = and i1 %t.203, %t.180, !dbg !10
  br i1 %t.204, label %choose.taken.205, label %choose.missed.206, !dbg !10
choose.taken.205:
  %t.208 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.209 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.210 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.211 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.212 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.213 = mul i32 %t.209, %t.211, !dbg !10
  %t.214 = mul i32 %t.210, %t.211, !dbg !10
  %t.215 = mul i32 %t.214, %t.212, !dbg !10
  %t.216 = add i32 %t.208, %t.213, !dbg !10
  %t.217 = add i32 %t.216, %t.215, !dbg !10
  %t.218 = zext i32 %t.217 to i64, !dbg !10
  store i64 0, i64* %krn.count.219.slot, !dbg !10
  br label %count.head.220, !dbg !10
count.head.220:
  %t.223 = load i64, i64* %krn.count.219.slot, !dbg !10
  %t.224 = icmp slt i64 %t.223, 1, !dbg !10
  br i1 %t.224, label %count.body.221, label %count.end.222, !dbg !10
count.body.221:
  %t.225 = load i64, i64* %krn.count.219.slot, !dbg !10
  %t.226 = mul i64 %t.225, 128, !dbg !10
  %t.227 = add i64 %t.218, %t.226, !dbg !10
  %t.228 = icmp ult i64 %t.227, 16, !dbg !10
  %t.229 = select i1 %t.228, i64 %t.227, i64 15, !dbg !10
  %t.230 = urem i64 %t.229, 2, !dbg !10
  %t.231 = udiv i64 %t.229, 2, !dbg !10
  %t.232 = mul i64 %t.230, 8, !dbg !10
  %t.233 = load i64, i64* %ks_start.slot, !dbg !10
  %t.234 = add i64 %t.233, %t.231, !dbg !10
  %t.235 = icmp ult i64 %t.234, %b_n0, !dbg !10
  %t.236 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.237 = zext i32 %t.236 to i64, !dbg !10
  %t.238 = mul i64 %t.237, 16, !dbg !10
  %t.239 = add i64 %t.238, %t.232, !dbg !10
  %t.240 = icmp ult i64 %t.239, %b_n1, !dbg !10
  %t.241 = mul i64 %t.234, %b_s0, !dbg !10
  %t.242 = add i64 %b_off, %t.241, !dbg !10
  %t.243 = mul i64 %t.239, %b_s1, !dbg !10
  %t.244 = add i64 %t.242, %t.243, !dbg !10
  %t.245 = mul i64 %t.244, 4, !dbg !10
  %t.246 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.245, !dbg !10
  %t.247 = bitcast i8 addrspace(1)* %t.246 to float addrspace(1)*, !dbg !10
  %t.248 = bitcast float addrspace(1)* %t.247 to <8 x float> addrspace(1)*, !dbg !10
  %t.249 = mul i64 %t.231, 64, !dbg !10
  %t.250 = mul i64 %t.232, 4, !dbg !10
  %t.251 = add i64 %t.249, %t.250, !dbg !10
  %t.252 = lshr i64 %t.251, 2, !dbg !10
  %t.253 = and i64 %t.251, 3, !dbg !10
  %t.254 = shl i64 %t.252, 2, !dbg !10
  %t.255 = add i64 %t.254, %t.253, !dbg !10
  %t.256 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.179 to i8 addrspace(3)*), i64 %t.255, !dbg !10
  %t.257 = bitcast i8 addrspace(3)* %t.256 to <8 x float> addrspace(3)*, !dbg !10
  br i1 %t.228, label %guard.taken.258, label %guard.skip.259, !dbg !10
guard.taken.258:
  %t.260 = load <8 x float>, <8 x float> addrspace(1)* %t.248, align 4, !dbg !10
  store <8 x float> %t.260, <8 x float> addrspace(3)* %t.257, align 4, !dbg !10
  br label %guard.skip.259, !dbg !10
guard.skip.259:
  %t.261 = load i64, i64* %krn.count.219.slot, !dbg !10
  %t.262 = add i64 %t.261, 1, !dbg !10
  store i64 %t.262, i64* %krn.count.219.slot, !dbg !10
  br label %count.head.220, !dbg !8
count.end.222:
  br label %choose.end.207, !dbg !10
choose.missed.206:
  %t.263 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.264 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.265 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.266 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.267 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.268 = mul i32 %t.264, %t.266, !dbg !10
  %t.269 = mul i32 %t.265, %t.266, !dbg !10
  %t.270 = mul i32 %t.269, %t.267, !dbg !10
  %t.271 = add i32 %t.263, %t.268, !dbg !10
  %t.272 = add i32 %t.271, %t.270, !dbg !10
  %t.273 = zext i32 %t.272 to i64, !dbg !10
  store i64 0, i64* %krn.count.274.slot, !dbg !10
  br label %count.head.275, !dbg !10
count.head.275:
  %t.278 = load i64, i64* %krn.count.274.slot, !dbg !10
  %t.279 = icmp slt i64 %t.278, 1, !dbg !10
  br i1 %t.279, label %count.body.276, label %count.end.277, !dbg !10
count.body.276:
  %t.280 = load i64, i64* %krn.count.274.slot, !dbg !10
  %t.281 = mul i64 %t.280, 128, !dbg !10
  %t.282 = add i64 %t.273, %t.281, !dbg !10
  %t.283 = icmp ult i64 %t.282, 128, !dbg !10
  %t.284 = select i1 %t.283, i64 %t.282, i64 127, !dbg !10
  %t.285 = urem i64 %t.284, 16, !dbg !10
  %t.286 = udiv i64 %t.284, 16, !dbg !10
  %t.287 = load i64, i64* %ks_start.slot, !dbg !10
  %t.288 = add i64 %t.287, %t.286, !dbg !10
  %t.289 = icmp ult i64 %t.288, %b_n0, !dbg !10
  %t.290 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.291 = zext i32 %t.290 to i64, !dbg !10
  %t.292 = mul i64 %t.291, 16, !dbg !10
  %t.293 = add i64 %t.292, %t.285, !dbg !10
  %t.294 = icmp ult i64 %t.293, %b_n1, !dbg !10
  %t.295 = and i1 %t.289, %t.294, !dbg !10
  br i1 %t.295, label %tile.load.296, label %tile.miss.297, !dbg !10
tile.load.296:
  %t.299 = mul i64 %t.288, %b_s0, !dbg !10
  %t.300 = add i64 %b_off, %t.299, !dbg !10
  %t.301 = mul i64 %t.293, %b_s1, !dbg !10
  %t.302 = add i64 %t.300, %t.301, !dbg !10
  %t.303 = mul i64 %t.302, 4, !dbg !10
  %t.304 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.303, !dbg !10
  %t.305 = bitcast i8 addrspace(1)* %t.304 to float addrspace(1)*, !dbg !10
  %t.306 = load float, float addrspace(1)* %t.305, align 4, !dbg !10
  br label %tile.end.298, !dbg !10
tile.miss.297:
  br label %tile.end.298, !dbg !10
tile.end.298:
  %t.307 = phi float [ %t.306, %tile.load.296 ], [ 0x0000000000000000, %tile.miss.297 ], !dbg !10
  %t.308 = select i1 %t.295, float %t.307, float 0x0000000000000000, !dbg !10
  br i1 %t.283, label %stage.store.309, label %stage.skip.310, !dbg !10
stage.store.309:
  %t.311 = mul i64 %t.286, 64, !dbg !10
  %t.312 = mul i64 %t.285, 4, !dbg !10
  %t.313 = add i64 %t.311, %t.312, !dbg !10
  %t.314 = lshr i64 %t.313, 2, !dbg !10
  %t.315 = and i64 %t.313, 3, !dbg !10
  %t.316 = shl i64 %t.314, 2, !dbg !10
  %t.317 = add i64 %t.316, %t.315, !dbg !10
  %t.318 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.179 to i8 addrspace(3)*), i64 %t.317, !dbg !10
  %t.319 = bitcast i8 addrspace(3)* %t.318 to float addrspace(3)*, !dbg !10
  store float %t.308, float addrspace(3)* %t.319, align 4, !dbg !10
  br label %stage.skip.310, !dbg !10
stage.skip.310:
  %t.320 = load i64, i64* %krn.count.274.slot, !dbg !10
  %t.321 = add i64 %t.320, 1, !dbg !10
  store i64 %t.321, i64* %krn.count.274.slot, !dbg !10
  br label %count.head.275, !dbg !8
count.end.277:
  br label %choose.end.207, !dbg !10
choose.end.207:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.322 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !10
  %t.323 = zext i32 %t.322 to i64, !dbg !10
  %t.324 = mul i64 %t.323, 16, !dbg !10
  %t.325 = icmp slt i64 %t.324, 0, !dbg !10
  %t.326 = sub i64 0, %t.324, !dbg !10
  %t.327 = select i1 %t.325, i64 %t.326, i64 0, !dbg !10
  %t.328 = sub i64 %a_n0, %t.324, !dbg !10
  %t.329 = icmp slt i64 16, %t.328, !dbg !10
  %t.330 = select i1 %t.329, i64 16, i64 %t.328, !dbg !10
  %t.331 = load i64, i64* %ks_start.slot, !dbg !10
  %t.332 = icmp slt i64 %t.331, 0, !dbg !10
  %t.333 = sub i64 0, %t.331, !dbg !10
  %t.334 = select i1 %t.332, i64 %t.333, i64 0, !dbg !10
  %t.335 = sub i64 %a_n1, %t.331, !dbg !10
  %t.336 = icmp slt i64 8, %t.335, !dbg !10
  %t.337 = select i1 %t.336, i64 8, i64 %t.335, !dbg !10
  %t.338 = load i64, i64* %ks_start.slot, !dbg !10
  %t.339 = icmp slt i64 %t.338, 0, !dbg !10
  %t.340 = sub i64 0, %t.338, !dbg !10
  %t.341 = select i1 %t.339, i64 %t.340, i64 0, !dbg !10
  %t.342 = sub i64 %b_n0, %t.338, !dbg !10
  %t.343 = icmp slt i64 8, %t.342, !dbg !10
  %t.344 = select i1 %t.343, i64 8, i64 %t.342, !dbg !10
  %t.345 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.346 = zext i32 %t.345 to i64, !dbg !10
  %t.347 = mul i64 %t.346, 16, !dbg !10
  %t.348 = icmp slt i64 %t.347, 0, !dbg !10
  %t.349 = sub i64 0, %t.347, !dbg !10
  %t.350 = select i1 %t.348, i64 %t.349, i64 0, !dbg !10
  %t.351 = sub i64 %b_n1, %t.347, !dbg !10
  %t.352 = icmp slt i64 16, %t.351, !dbg !10
  %t.353 = select i1 %t.352, i64 16, i64 %t.351, !dbg !10
  %t.354 = icmp slt i64 %t.334, %t.337, !dbg !10
  %t.355 = select i1 %t.354, i64 %t.330, i64 0, !dbg !10
  %t.356 = icmp slt i64 %t.341, %t.344, !dbg !10
  %t.357 = select i1 %t.356, i64 %t.353, i64 0, !dbg !10
  %t.358 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.359 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.360 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.361 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.362 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.363 = mul i32 %t.359, %t.361, !dbg !10
  %t.364 = mul i32 %t.360, %t.361, !dbg !10
  %t.365 = mul i32 %t.364, %t.362, !dbg !10
  %t.366 = add i32 %t.358, %t.363, !dbg !10
  %t.367 = add i32 %t.366, %t.365, !dbg !10
  %t.368 = zext i32 %t.367 to i64, !dbg !10
  store i64 0, i64* %krn.count.369.slot, !dbg !10
  br label %count.head.370, !dbg !10
count.head.370:
  %t.373 = load i64, i64* %krn.count.369.slot, !dbg !10
  %t.374 = icmp slt i64 %t.373, 2, !dbg !10
  br i1 %t.374, label %count.body.371, label %count.end.372, !dbg !10
count.body.371:
  %t.375 = load i64, i64* %krn.count.369.slot, !dbg !10
  %t.376 = mul i64 %t.375, 128, !dbg !10
  %t.377 = add i64 %t.368, %t.376, !dbg !10
  %t.378 = icmp ult i64 %t.377, 256, !dbg !10
  %t.379 = select i1 %t.378, i64 %t.377, i64 255, !dbg !10
  %t.380 = urem i64 %t.379, 16, !dbg !10
  %t.381 = udiv i64 %t.379, 16, !dbg !10
  %t.382 = icmp sle i64 %t.327, %t.381, !dbg !10
  %t.383 = icmp slt i64 %t.381, %t.355, !dbg !10
  %t.384 = icmp sle i64 %t.350, %t.380, !dbg !10
  %t.385 = icmp slt i64 %t.380, %t.357, !dbg !10
  %t.386 = and i1 %t.382, %t.383, !dbg !10
  %t.387 = and i1 %t.386, %t.384, !dbg !10
  %t.388 = and i1 %t.387, %t.385, !dbg !10
  %t.389 = and i1 %t.388, %t.378, !dbg !10
  %t.390 = getelementptr float, float* %acc.local, i64 %t.375, !dbg !10
  %t.391 = getelementptr i1, i1* %acc.valid.local, i64 %t.375, !dbg !10
  %t.392 = load float, float* %t.390, align 4, !dbg !10
  %t.393 = load i1, i1* %t.391, align 1, !dbg !10
  store float %t.392, float* %product.sum.394.slot, !dbg !10
  store i64 0, i64* %krn.tile.axis.395.slot, !dbg !10
  br label %tile.head.396, !dbg !10
tile.head.396:
  %t.399 = load i64, i64* %krn.tile.axis.395.slot, !dbg !10
  %t.400 = icmp slt i64 %t.399, 8, !dbg !10
  br i1 %t.400, label %tile.body.397, label %tile.end.398, !dbg !10
tile.body.397:
  %t.401 = load i64, i64* %krn.tile.axis.395.slot, !dbg !10
  %t.402 = mul i64 %t.381, 32, !dbg !10
  %t.403 = mul i64 %t.401, 4, !dbg !10
  %t.404 = add i64 %t.402, %t.403, !dbg !10
  %t.405 = lshr i64 %t.404, 2, !dbg !10
  %t.406 = and i64 %t.404, 3, !dbg !10
  %t.407 = shl i64 %t.405, 2, !dbg !10
  %t.408 = add i64 %t.407, %t.406, !dbg !10
  %t.409 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.36 to i8 addrspace(3)*), i64 %t.408, !dbg !10
  %t.410 = bitcast i8 addrspace(3)* %t.409 to float addrspace(3)*, !dbg !10
  %t.411 = load float, float addrspace(3)* %t.410, align 4, !dbg !10
  %t.412 = mul i64 %t.401, 64, !dbg !10
  %t.413 = mul i64 %t.380, 4, !dbg !10
  %t.414 = add i64 %t.412, %t.413, !dbg !10
  %t.415 = lshr i64 %t.414, 2, !dbg !10
  %t.416 = and i64 %t.414, 3, !dbg !10
  %t.417 = shl i64 %t.415, 2, !dbg !10
  %t.418 = add i64 %t.417, %t.416, !dbg !10
  %t.419 = getelementptr i8, i8 addrspace(3)* bitcast ([512 x i8] addrspace(3)* @krn.stage.179 to i8 addrspace(3)*), i64 %t.418, !dbg !10
  %t.420 = bitcast i8 addrspace(3)* %t.419 to float addrspace(3)*, !dbg !10
  %t.421 = load float, float addrspace(3)* %t.420, align 4, !dbg !10
  %t.422 = load float, float* %product.sum.394.slot, !dbg !10
  %t.423 = call float @llvm.fma.f32(float %t.411, float %t.421, float %t.422), !dbg !10
  store float %t.423, float* %product.sum.394.slot, !dbg !10
  %t.424 = load i64, i64* %krn.tile.axis.395.slot, !dbg !10
  %t.425 = add i64 %t.424, 1, !dbg !10
  store i64 %t.425, i64* %krn.tile.axis.395.slot, !dbg !10
  br label %tile.head.396, !dbg !8
tile.end.398:
  %t.426 = load float, float* %product.sum.394.slot, !dbg !10
  %t.427 = and i1 %t.393, %t.389, !dbg !10
  %t.428 = getelementptr float, float* %acc.local, i64 %t.375, !dbg !10
  store float %t.426, float* %t.428, align 4, !dbg !10
  %t.429 = getelementptr i1, i1* %acc.valid.local, i64 %t.375, !dbg !10
  store i1 %t.427, i1* %t.429, align 1, !dbg !10
  %t.430 = load i64, i64* %krn.count.369.slot, !dbg !10
  %t.431 = add i64 %t.430, 1, !dbg !10
  store i64 %t.431, i64* %krn.count.369.slot, !dbg !10
  br label %count.head.370, !dbg !8
count.end.372:
  %t.432 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !10
  %t.433 = zext i32 %t.432 to i64, !dbg !10
  %t.434 = mul i64 %t.433, 16, !dbg !10
  %t.435 = icmp slt i64 %t.434, 0, !dbg !10
  %t.436 = sub i64 0, %t.434, !dbg !10
  %t.437 = select i1 %t.435, i64 %t.436, i64 0, !dbg !10
  %t.438 = sub i64 %a_n0, %t.434, !dbg !10
  %t.439 = icmp slt i64 16, %t.438, !dbg !10
  %t.440 = select i1 %t.439, i64 16, i64 %t.438, !dbg !10
  %t.441 = load i64, i64* %ks_start.slot, !dbg !10
  %t.442 = icmp slt i64 %t.441, 0, !dbg !10
  %t.443 = sub i64 0, %t.441, !dbg !10
  %t.444 = select i1 %t.442, i64 %t.443, i64 0, !dbg !10
  %t.445 = sub i64 %a_n1, %t.441, !dbg !10
  %t.446 = icmp slt i64 8, %t.445, !dbg !10
  %t.447 = select i1 %t.446, i64 8, i64 %t.445, !dbg !10
  %t.448 = load i64, i64* %ks_start.slot, !dbg !10
  %t.449 = icmp slt i64 %t.448, 0, !dbg !10
  %t.450 = sub i64 0, %t.448, !dbg !10
  %t.451 = select i1 %t.449, i64 %t.450, i64 0, !dbg !10
  %t.452 = sub i64 %b_n0, %t.448, !dbg !10
  %t.453 = icmp slt i64 8, %t.452, !dbg !10
  %t.454 = select i1 %t.453, i64 8, i64 %t.452, !dbg !10
  %t.455 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.456 = zext i32 %t.455 to i64, !dbg !10
  %t.457 = mul i64 %t.456, 16, !dbg !10
  %t.458 = icmp slt i64 %t.457, 0, !dbg !10
  %t.459 = sub i64 0, %t.457, !dbg !10
  %t.460 = select i1 %t.458, i64 %t.459, i64 0, !dbg !10
  %t.461 = sub i64 %b_n1, %t.457, !dbg !10
  %t.462 = icmp slt i64 16, %t.461, !dbg !10
  %t.463 = select i1 %t.462, i64 16, i64 %t.461, !dbg !10
  %t.464 = icmp slt i64 %t.444, %t.447, !dbg !10
  %t.465 = select i1 %t.464, i64 %t.440, i64 0, !dbg !10
  %t.466 = icmp slt i64 %t.451, %t.454, !dbg !10
  %t.467 = select i1 %t.466, i64 %t.463, i64 0, !dbg !10
  %t.468 = load i64, i64* %acc.box0.low.slot, !dbg !10
  %t.469 = load i64, i64* %acc.box0.high.slot, !dbg !10
  %t.470 = load i64, i64* %acc.box1.low.slot, !dbg !10
  %t.471 = load i64, i64* %acc.box1.high.slot, !dbg !10
  %t.472 = icmp sgt i64 %t.468, %t.437, !dbg !10
  %t.473 = select i1 %t.472, i64 %t.468, i64 %t.437, !dbg !10
  %t.474 = icmp slt i64 %t.465, %t.469, !dbg !10
  %t.475 = select i1 %t.474, i64 %t.465, i64 %t.469, !dbg !10
  %t.476 = icmp sgt i64 %t.470, %t.460, !dbg !10
  %t.477 = select i1 %t.476, i64 %t.470, i64 %t.460, !dbg !10
  %t.478 = icmp slt i64 %t.467, %t.471, !dbg !10
  %t.479 = select i1 %t.478, i64 %t.467, i64 %t.471, !dbg !10
  store i64 %t.473, i64* %acc.box0.low.slot, !dbg !10
  store i64 %t.475, i64* %acc.box0.high.slot, !dbg !10
  store i64 %t.477, i64* %acc.box1.low.slot, !dbg !10
  store i64 %t.479, i64* %acc.box1.high.slot, !dbg !10
  %t.480 = load i64, i64* %krn.count.29.slot, !dbg !10
  %t.481 = add i64 %t.480, 8, !dbg !10
  store i64 %t.481, i64* %krn.count.29.slot, !dbg !10
  br label %for.head.30, !dbg !10
for.end.32:
  %t.482 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.483 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.484 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.485 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.486 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.487 = mul i32 %t.483, %t.485, !dbg !11
  %t.488 = mul i32 %t.484, %t.485, !dbg !11
  %t.489 = mul i32 %t.488, %t.486, !dbg !11
  %t.490 = add i32 %t.482, %t.487, !dbg !11
  %t.491 = add i32 %t.490, %t.489, !dbg !11
  %t.492 = zext i32 %t.491 to i64, !dbg !11
  store i64 0, i64* %krn.count.493.slot, !dbg !11
  br label %count.head.494, !dbg !11
count.head.494:
  %t.497 = load i64, i64* %krn.count.493.slot, !dbg !11
  %t.498 = icmp slt i64 %t.497, 2, !dbg !11
  br i1 %t.498, label %count.body.495, label %count.end.496, !dbg !11
count.body.495:
  %t.499 = load i64, i64* %krn.count.493.slot, !dbg !11
  %t.500 = mul i64 %t.499, 128, !dbg !11
  %t.501 = add i64 %t.492, %t.500, !dbg !11
  %t.502 = icmp ult i64 %t.501, 256, !dbg !11
  %t.503 = select i1 %t.502, i64 %t.501, i64 255, !dbg !11
  %t.504 = urem i64 %t.503, 16, !dbg !11
  %t.505 = udiv i64 %t.503, 16, !dbg !11
  %t.506 = getelementptr float, float* %acc.local, i64 %t.499, !dbg !11
  %t.507 = getelementptr i1, i1* %acc.valid.local, i64 %t.499, !dbg !11
  %t.508 = load float, float* %t.506, align 4, !dbg !11
  %t.509 = load i1, i1* %t.507, align 1, !dbg !11
  %t.510 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.511 = zext i32 %t.510 to i64, !dbg !11
  %t.512 = mul i64 %t.511, 16, !dbg !11
  %t.513 = add i64 %t.512, %t.505, !dbg !11
  %t.514 = icmp ult i64 %t.513, %out_n0, !dbg !11
  %t.515 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.516 = zext i32 %t.515 to i64, !dbg !11
  %t.517 = mul i64 %t.516, 16, !dbg !11
  %t.518 = add i64 %t.517, %t.504, !dbg !11
  %t.519 = icmp ult i64 %t.518, %out_n1, !dbg !11
  %t.520 = and i1 %t.509, %t.502, !dbg !11
  %t.521 = and i1 %t.520, %t.514, !dbg !11
  %t.522 = and i1 %t.521, %t.519, !dbg !11
  br i1 %t.522, label %guard.taken.523, label %guard.skip.524, !dbg !11
guard.taken.523:
  %t.525 = mul i64 %t.513, %out_s0, !dbg !11
  %t.526 = add i64 %out_off, %t.525, !dbg !11
  %t.527 = mul i64 %t.518, %out_s1, !dbg !11
  %t.528 = add i64 %t.526, %t.527, !dbg !11
  %t.529 = mul i64 %t.528, 4, !dbg !11
  %t.530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.529, !dbg !11
  %t.531 = bitcast i8 addrspace(1)* %t.530 to float addrspace(1)*, !dbg !11
  store float %t.508, float addrspace(1)* %t.531, align 4, !dbg !11
  br label %guard.skip.524, !dbg !11
guard.skip.524:
  %t.532 = load i64, i64* %krn.count.493.slot, !dbg !11
  %t.533 = add i64 %t.532, 1, !dbg !11
  store i64 %t.533, i64* %krn.count.493.slot, !dbg !11
  br label %count.head.494, !dbg !8
count.end.496:
  ret void, !dbg !6
}
!air.kernel = !{!22}
!air.version = !{!23}
!air.language_version = !{!24}
!air.compile_options = !{!25, !26}
!llvm.module.flags = !{!27, !28, !29, !30, !31, !32, !33}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/lib_kernels.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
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
!12 = !{}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!16 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 144, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!18 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!19 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!20 = !{i32 7, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!21 = !{!13, !14, !15, !16, !17, !18, !19, !20}
!22 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @matmul_epilogue, !12, !21}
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
