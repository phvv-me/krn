; krn 0.0.1, kernel matmul, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.stage.8 = internal addrspace(3) global [4096 x i8] undef, align 16
@krn.stage.151 = internal addrspace(3) global [4096 x i8] undef, align 16
@krn.scratch.501 = internal addrspace(3) global [1024 x i8] undef, align 16
declare void @air.wg.barrier(i32, i32, i32)
declare <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, float addrspace(1)*, <2 x i64>, <2 x i64>, <2 x i64>)
declare void @air.simdgroup.barrier(i32, i32, i32)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, float addrspace(3)*, <2 x i64>, <2 x i64>, <2 x i64>)

define void @matmul(i8 addrspace(1)* readonly nocapture %a, i8 addrspace(1)* readonly nocapture %b, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
krn.entry:
  %a_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n0.slot = getelementptr i64, i64 addrspace(2)* %a_n0.base, i64 0
  %a_n0 = load i64, i64 addrspace(2)* %a_n0.slot, align 8
  %a_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %a_n1.slot = getelementptr i64, i64 addrspace(2)* %a_n1.base, i64 1
  %a_n1 = load i64, i64 addrspace(2)* %a_n1.slot, align 8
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
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 10
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 11
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 14
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %b_s1 = add i64 0, 1
  %b_s0 = mul i64 %b_s1, %b_n1
  %a_s1 = add i64 0, 1
  %a_s0 = mul i64 %a_s1, %a_n1
  %acc.box0.low.slot = alloca i64, !dbg !6
  %acc.box0.high.slot = alloca i64, !dbg !6
  %acc.box1.low.slot = alloca i64, !dbg !6
  %acc.box1.high.slot = alloca i64, !dbg !6
  %acc.simd.0.slot = alloca <64 x float>, !dbg !6
  %acc.simd.1.slot = alloca <64 x float>, !dbg !6
  %acc.simd.2.slot = alloca <64 x float>, !dbg !6
  %acc.simd.3.slot = alloca <64 x float>, !dbg !6
  %acc.simd.4.slot = alloca <64 x float>, !dbg !6
  %acc.simd.5.slot = alloca <64 x float>, !dbg !6
  %acc.simd.6.slot = alloca <64 x float>, !dbg !6
  %acc.simd.7.slot = alloca <64 x float>, !dbg !6
  %acc.simd.8.slot = alloca <64 x float>, !dbg !6
  %acc.simd.9.slot = alloca <64 x float>, !dbg !6
  %acc.simd.10.slot = alloca <64 x float>, !dbg !6
  %acc.simd.11.slot = alloca <64 x float>, !dbg !6
  %acc.simd.12.slot = alloca <64 x float>, !dbg !6
  %acc.simd.13.slot = alloca <64 x float>, !dbg !6
  %acc.simd.14.slot = alloca <64 x float>, !dbg !6
  %acc.simd.15.slot = alloca <64 x float>, !dbg !6
  %ks_start.slot = alloca i64, !dbg !6
  %krn.count.1.slot = alloca i64, !dbg !6
  %krn.count.48.slot = alloca i64, !dbg !6
  %krn.count.103.slot = alloca i64, !dbg !6
  %krn.count.191.slot = alloca i64, !dbg !6
  %krn.count.246.slot = alloca i64, !dbg !6
  %krn.tile.axis.309.slot = alloca i64, !dbg !6
  store i64 0, i64* %acc.box0.low.slot, !dbg !7
  store i64 64, i64* %acc.box0.high.slot, !dbg !7
  store i64 0, i64* %acc.box1.low.slot, !dbg !7
  store i64 64, i64* %acc.box1.high.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.0.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.1.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.2.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.3.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.4.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.5.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.6.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.7.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.8.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.9.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.10.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.11.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.12.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.13.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.14.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.15.slot, !dbg !7
  store i64 0, i64* %krn.count.1.slot, !dbg !8
  br label %for.head.2, !dbg !8
for.head.2:
  %t.5 = load i64, i64* %krn.count.1.slot, !dbg !8
  %t.6 = icmp slt i64 %t.5, %a_n1, !dbg !8
  br i1 %t.6, label %for.body.3, label %for.end.4, !dbg !8
for.body.3:
  %t.7 = load i64, i64* %krn.count.1.slot, !dbg !8
  store i64 %t.7, i64* %ks_start.slot, !dbg !8
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !9
  %t.9 = icmp eq i64 %a_s1, 1, !dbg !9
  %t.10 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.11 = zext i32 %t.10 to i64, !dbg !9
  %t.12 = mul i64 %t.11, 64, !dbg !9
  %t.13 = icmp slt i64 %t.12, 0, !dbg !9
  %t.14 = sub i64 0, %t.12, !dbg !9
  %t.15 = select i1 %t.13, i64 %t.14, i64 0, !dbg !9
  %t.16 = sub i64 %a_n0, %t.12, !dbg !9
  %t.17 = icmp slt i64 64, %t.16, !dbg !9
  %t.18 = select i1 %t.17, i64 64, i64 %t.16, !dbg !9
  %t.19 = load i64, i64* %ks_start.slot, !dbg !9
  %t.20 = icmp slt i64 %t.19, 0, !dbg !9
  %t.21 = sub i64 0, %t.19, !dbg !9
  %t.22 = select i1 %t.20, i64 %t.21, i64 0, !dbg !9
  %t.23 = sub i64 %a_n1, %t.19, !dbg !9
  %t.24 = icmp slt i64 16, %t.23, !dbg !9
  %t.25 = select i1 %t.24, i64 16, i64 %t.23, !dbg !9
  %t.26 = icmp eq i64 %t.15, 0, !dbg !9
  %t.27 = icmp eq i64 %t.18, 64, !dbg !9
  %t.28 = icmp eq i64 %t.22, 0, !dbg !9
  %t.29 = icmp eq i64 %t.25, 16, !dbg !9
  %t.30 = and i1 %t.26, %t.27, !dbg !9
  %t.31 = and i1 %t.30, %t.28, !dbg !9
  %t.32 = and i1 %t.31, %t.29, !dbg !9
  %t.33 = and i1 %t.32, %t.9, !dbg !9
  br i1 %t.33, label %choose.taken.34, label %choose.missed.35, !dbg !9
choose.taken.34:
  %t.37 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.38 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.39 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.40 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.41 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.42 = mul i32 %t.38, %t.40, !dbg !9
  %t.43 = mul i32 %t.39, %t.40, !dbg !9
  %t.44 = mul i32 %t.43, %t.41, !dbg !9
  %t.45 = add i32 %t.37, %t.42, !dbg !9
  %t.46 = add i32 %t.45, %t.44, !dbg !9
  %t.47 = zext i32 %t.46 to i64, !dbg !9
  store i64 0, i64* %krn.count.48.slot, !dbg !9
  br label %count.head.49, !dbg !9
count.head.49:
  %t.52 = load i64, i64* %krn.count.48.slot, !dbg !9
  %t.53 = icmp slt i64 %t.52, 1, !dbg !9
  br i1 %t.53, label %count.body.50, label %count.end.51, !dbg !9
count.body.50:
  %t.54 = load i64, i64* %krn.count.48.slot, !dbg !9
  %t.55 = mul i64 %t.54, 128, !dbg !9
  %t.56 = add i64 %t.47, %t.55, !dbg !9
  %t.57 = icmp ult i64 %t.56, 128, !dbg !9
  %t.58 = select i1 %t.57, i64 %t.56, i64 127, !dbg !9
  %t.59 = urem i64 %t.58, 2, !dbg !9
  %t.60 = udiv i64 %t.58, 2, !dbg !9
  %t.61 = mul i64 %t.59, 8, !dbg !9
  %t.62 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.63 = zext i32 %t.62 to i64, !dbg !9
  %t.64 = mul i64 %t.63, 64, !dbg !9
  %t.65 = add i64 %t.64, %t.60, !dbg !9
  %t.66 = icmp ult i64 %t.65, %a_n0, !dbg !9
  %t.67 = load i64, i64* %ks_start.slot, !dbg !9
  %t.68 = add i64 %t.67, %t.61, !dbg !9
  %t.69 = icmp ult i64 %t.68, %a_n1, !dbg !9
  %t.70 = mul i64 %t.65, %a_s0, !dbg !9
  %t.71 = add i64 %a_off, %t.70, !dbg !9
  %t.72 = mul i64 %t.68, %a_s1, !dbg !9
  %t.73 = add i64 %t.71, %t.72, !dbg !9
  %t.74 = mul i64 %t.73, 4, !dbg !9
  %t.75 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.74, !dbg !9
  %t.76 = bitcast i8 addrspace(1)* %t.75 to float addrspace(1)*, !dbg !9
  %t.77 = bitcast float addrspace(1)* %t.76 to <8 x float> addrspace(1)*, !dbg !9
  %t.78 = mul i64 %t.60, 64, !dbg !9
  %t.79 = mul i64 %t.61, 4, !dbg !9
  %t.80 = add i64 %t.78, %t.79, !dbg !9
  %t.81 = lshr i64 %t.80, 2, !dbg !9
  %t.82 = and i64 %t.80, 3, !dbg !9
  %t.83 = shl i64 %t.81, 2, !dbg !9
  %t.84 = add i64 %t.83, %t.82, !dbg !9
  %t.85 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.84, !dbg !9
  %t.86 = bitcast i8 addrspace(3)* %t.85 to <8 x float> addrspace(3)*, !dbg !9
  br i1 %t.57, label %guard.taken.87, label %guard.skip.88, !dbg !9
guard.taken.87:
  %t.89 = load <8 x float>, <8 x float> addrspace(1)* %t.77, align 4, !dbg !9
  store <8 x float> %t.89, <8 x float> addrspace(3)* %t.86, align 4, !dbg !9
  br label %guard.skip.88, !dbg !9
guard.skip.88:
  %t.90 = load i64, i64* %krn.count.48.slot, !dbg !9
  %t.91 = add i64 %t.90, 1, !dbg !9
  store i64 %t.91, i64* %krn.count.48.slot, !dbg !9
  br label %count.head.49, !dbg !10
count.end.51:
  br label %choose.end.36, !dbg !9
choose.missed.35:
  %t.92 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.93 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.94 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.95 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.96 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.97 = mul i32 %t.93, %t.95, !dbg !9
  %t.98 = mul i32 %t.94, %t.95, !dbg !9
  %t.99 = mul i32 %t.98, %t.96, !dbg !9
  %t.100 = add i32 %t.92, %t.97, !dbg !9
  %t.101 = add i32 %t.100, %t.99, !dbg !9
  %t.102 = zext i32 %t.101 to i64, !dbg !9
  store i64 0, i64* %krn.count.103.slot, !dbg !9
  br label %count.head.104, !dbg !9
count.head.104:
  %t.107 = load i64, i64* %krn.count.103.slot, !dbg !9
  %t.108 = icmp slt i64 %t.107, 8, !dbg !9
  br i1 %t.108, label %count.body.105, label %count.end.106, !dbg !9
count.body.105:
  %t.109 = load i64, i64* %krn.count.103.slot, !dbg !9
  %t.110 = mul i64 %t.109, 128, !dbg !9
  %t.111 = add i64 %t.102, %t.110, !dbg !9
  %t.112 = icmp ult i64 %t.111, 1024, !dbg !9
  %t.113 = select i1 %t.112, i64 %t.111, i64 1023, !dbg !9
  %t.114 = urem i64 %t.113, 16, !dbg !9
  %t.115 = udiv i64 %t.113, 16, !dbg !9
  %t.116 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.117 = zext i32 %t.116 to i64, !dbg !9
  %t.118 = mul i64 %t.117, 64, !dbg !9
  %t.119 = add i64 %t.118, %t.115, !dbg !9
  %t.120 = icmp ult i64 %t.119, %a_n0, !dbg !9
  %t.121 = load i64, i64* %ks_start.slot, !dbg !9
  %t.122 = add i64 %t.121, %t.114, !dbg !9
  %t.123 = icmp ult i64 %t.122, %a_n1, !dbg !9
  %t.124 = and i1 %t.120, %t.123, !dbg !9
  br i1 %t.124, label %tile.load.125, label %tile.miss.126, !dbg !9
tile.load.125:
  %t.128 = mul i64 %t.119, %a_s0, !dbg !9
  %t.129 = add i64 %a_off, %t.128, !dbg !9
  %t.130 = mul i64 %t.122, %a_s1, !dbg !9
  %t.131 = add i64 %t.129, %t.130, !dbg !9
  %t.132 = mul i64 %t.131, 4, !dbg !9
  %t.133 = getelementptr i8, i8 addrspace(1)* %a, i64 %t.132, !dbg !9
  %t.134 = bitcast i8 addrspace(1)* %t.133 to float addrspace(1)*, !dbg !9
  %t.135 = load float, float addrspace(1)* %t.134, align 4, !dbg !9
  br label %tile.end.127, !dbg !9
tile.miss.126:
  br label %tile.end.127, !dbg !9
tile.end.127:
  %t.136 = phi float [ %t.135, %tile.load.125 ], [ 0x0000000000000000, %tile.miss.126 ], !dbg !9
  %t.137 = select i1 %t.124, float %t.136, float 0x0000000000000000, !dbg !9
  br i1 %t.112, label %stage.store.138, label %stage.skip.139, !dbg !9
stage.store.138:
  %t.140 = mul i64 %t.115, 64, !dbg !9
  %t.141 = mul i64 %t.114, 4, !dbg !9
  %t.142 = add i64 %t.140, %t.141, !dbg !9
  %t.143 = lshr i64 %t.142, 2, !dbg !9
  %t.144 = and i64 %t.142, 3, !dbg !9
  %t.145 = shl i64 %t.143, 2, !dbg !9
  %t.146 = add i64 %t.145, %t.144, !dbg !9
  %t.147 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.146, !dbg !9
  %t.148 = bitcast i8 addrspace(3)* %t.147 to float addrspace(3)*, !dbg !9
  store float %t.137, float addrspace(3)* %t.148, align 4, !dbg !9
  br label %stage.skip.139, !dbg !9
stage.skip.139:
  %t.149 = load i64, i64* %krn.count.103.slot, !dbg !9
  %t.150 = add i64 %t.149, 1, !dbg !9
  store i64 %t.150, i64* %krn.count.103.slot, !dbg !9
  br label %count.head.104, !dbg !10
count.end.106:
  br label %choose.end.36, !dbg !9
choose.end.36:
  %t.152 = icmp eq i64 %b_s1, 1, !dbg !9
  %t.153 = load i64, i64* %ks_start.slot, !dbg !9
  %t.154 = icmp slt i64 %t.153, 0, !dbg !9
  %t.155 = sub i64 0, %t.153, !dbg !9
  %t.156 = select i1 %t.154, i64 %t.155, i64 0, !dbg !9
  %t.157 = sub i64 %b_n0, %t.153, !dbg !9
  %t.158 = icmp slt i64 16, %t.157, !dbg !9
  %t.159 = select i1 %t.158, i64 16, i64 %t.157, !dbg !9
  %t.160 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.161 = zext i32 %t.160 to i64, !dbg !9
  %t.162 = mul i64 %t.161, 64, !dbg !9
  %t.163 = icmp slt i64 %t.162, 0, !dbg !9
  %t.164 = sub i64 0, %t.162, !dbg !9
  %t.165 = select i1 %t.163, i64 %t.164, i64 0, !dbg !9
  %t.166 = sub i64 %b_n1, %t.162, !dbg !9
  %t.167 = icmp slt i64 64, %t.166, !dbg !9
  %t.168 = select i1 %t.167, i64 64, i64 %t.166, !dbg !9
  %t.169 = icmp eq i64 %t.156, 0, !dbg !9
  %t.170 = icmp eq i64 %t.159, 16, !dbg !9
  %t.171 = icmp eq i64 %t.165, 0, !dbg !9
  %t.172 = icmp eq i64 %t.168, 64, !dbg !9
  %t.173 = and i1 %t.169, %t.170, !dbg !9
  %t.174 = and i1 %t.173, %t.171, !dbg !9
  %t.175 = and i1 %t.174, %t.172, !dbg !9
  %t.176 = and i1 %t.175, %t.152, !dbg !9
  br i1 %t.176, label %choose.taken.177, label %choose.missed.178, !dbg !9
choose.taken.177:
  %t.180 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.181 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.182 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.183 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.184 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.185 = mul i32 %t.181, %t.183, !dbg !9
  %t.186 = mul i32 %t.182, %t.183, !dbg !9
  %t.187 = mul i32 %t.186, %t.184, !dbg !9
  %t.188 = add i32 %t.180, %t.185, !dbg !9
  %t.189 = add i32 %t.188, %t.187, !dbg !9
  %t.190 = zext i32 %t.189 to i64, !dbg !9
  store i64 0, i64* %krn.count.191.slot, !dbg !9
  br label %count.head.192, !dbg !9
count.head.192:
  %t.195 = load i64, i64* %krn.count.191.slot, !dbg !9
  %t.196 = icmp slt i64 %t.195, 1, !dbg !9
  br i1 %t.196, label %count.body.193, label %count.end.194, !dbg !9
count.body.193:
  %t.197 = load i64, i64* %krn.count.191.slot, !dbg !9
  %t.198 = mul i64 %t.197, 128, !dbg !9
  %t.199 = add i64 %t.190, %t.198, !dbg !9
  %t.200 = icmp ult i64 %t.199, 128, !dbg !9
  %t.201 = select i1 %t.200, i64 %t.199, i64 127, !dbg !9
  %t.202 = urem i64 %t.201, 8, !dbg !9
  %t.203 = udiv i64 %t.201, 8, !dbg !9
  %t.204 = mul i64 %t.202, 8, !dbg !9
  %t.205 = load i64, i64* %ks_start.slot, !dbg !9
  %t.206 = add i64 %t.205, %t.203, !dbg !9
  %t.207 = icmp ult i64 %t.206, %b_n0, !dbg !9
  %t.208 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.209 = zext i32 %t.208 to i64, !dbg !9
  %t.210 = mul i64 %t.209, 64, !dbg !9
  %t.211 = add i64 %t.210, %t.204, !dbg !9
  %t.212 = icmp ult i64 %t.211, %b_n1, !dbg !9
  %t.213 = mul i64 %t.206, %b_s0, !dbg !9
  %t.214 = add i64 %b_off, %t.213, !dbg !9
  %t.215 = mul i64 %t.211, %b_s1, !dbg !9
  %t.216 = add i64 %t.214, %t.215, !dbg !9
  %t.217 = mul i64 %t.216, 4, !dbg !9
  %t.218 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.217, !dbg !9
  %t.219 = bitcast i8 addrspace(1)* %t.218 to float addrspace(1)*, !dbg !9
  %t.220 = bitcast float addrspace(1)* %t.219 to <8 x float> addrspace(1)*, !dbg !9
  %t.221 = mul i64 %t.203, 256, !dbg !9
  %t.222 = mul i64 %t.204, 4, !dbg !9
  %t.223 = add i64 %t.221, %t.222, !dbg !9
  %t.224 = lshr i64 %t.223, 2, !dbg !9
  %t.225 = and i64 %t.223, 3, !dbg !9
  %t.226 = shl i64 %t.224, 2, !dbg !9
  %t.227 = add i64 %t.226, %t.225, !dbg !9
  %t.228 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.227, !dbg !9
  %t.229 = bitcast i8 addrspace(3)* %t.228 to <8 x float> addrspace(3)*, !dbg !9
  br i1 %t.200, label %guard.taken.230, label %guard.skip.231, !dbg !9
guard.taken.230:
  %t.232 = load <8 x float>, <8 x float> addrspace(1)* %t.220, align 4, !dbg !9
  store <8 x float> %t.232, <8 x float> addrspace(3)* %t.229, align 4, !dbg !9
  br label %guard.skip.231, !dbg !9
guard.skip.231:
  %t.233 = load i64, i64* %krn.count.191.slot, !dbg !9
  %t.234 = add i64 %t.233, 1, !dbg !9
  store i64 %t.234, i64* %krn.count.191.slot, !dbg !9
  br label %count.head.192, !dbg !10
count.end.194:
  br label %choose.end.179, !dbg !9
choose.missed.178:
  %t.235 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.236 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.237 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.238 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.239 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.240 = mul i32 %t.236, %t.238, !dbg !9
  %t.241 = mul i32 %t.237, %t.238, !dbg !9
  %t.242 = mul i32 %t.241, %t.239, !dbg !9
  %t.243 = add i32 %t.235, %t.240, !dbg !9
  %t.244 = add i32 %t.243, %t.242, !dbg !9
  %t.245 = zext i32 %t.244 to i64, !dbg !9
  store i64 0, i64* %krn.count.246.slot, !dbg !9
  br label %count.head.247, !dbg !9
count.head.247:
  %t.250 = load i64, i64* %krn.count.246.slot, !dbg !9
  %t.251 = icmp slt i64 %t.250, 8, !dbg !9
  br i1 %t.251, label %count.body.248, label %count.end.249, !dbg !9
count.body.248:
  %t.252 = load i64, i64* %krn.count.246.slot, !dbg !9
  %t.253 = mul i64 %t.252, 128, !dbg !9
  %t.254 = add i64 %t.245, %t.253, !dbg !9
  %t.255 = icmp ult i64 %t.254, 1024, !dbg !9
  %t.256 = select i1 %t.255, i64 %t.254, i64 1023, !dbg !9
  %t.257 = urem i64 %t.256, 64, !dbg !9
  %t.258 = udiv i64 %t.256, 64, !dbg !9
  %t.259 = load i64, i64* %ks_start.slot, !dbg !9
  %t.260 = add i64 %t.259, %t.258, !dbg !9
  %t.261 = icmp ult i64 %t.260, %b_n0, !dbg !9
  %t.262 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.263 = zext i32 %t.262 to i64, !dbg !9
  %t.264 = mul i64 %t.263, 64, !dbg !9
  %t.265 = add i64 %t.264, %t.257, !dbg !9
  %t.266 = icmp ult i64 %t.265, %b_n1, !dbg !9
  %t.267 = and i1 %t.261, %t.266, !dbg !9
  br i1 %t.267, label %tile.load.268, label %tile.miss.269, !dbg !9
tile.load.268:
  %t.271 = mul i64 %t.260, %b_s0, !dbg !9
  %t.272 = add i64 %b_off, %t.271, !dbg !9
  %t.273 = mul i64 %t.265, %b_s1, !dbg !9
  %t.274 = add i64 %t.272, %t.273, !dbg !9
  %t.275 = mul i64 %t.274, 4, !dbg !9
  %t.276 = getelementptr i8, i8 addrspace(1)* %b, i64 %t.275, !dbg !9
  %t.277 = bitcast i8 addrspace(1)* %t.276 to float addrspace(1)*, !dbg !9
  %t.278 = load float, float addrspace(1)* %t.277, align 4, !dbg !9
  br label %tile.end.270, !dbg !9
tile.miss.269:
  br label %tile.end.270, !dbg !9
tile.end.270:
  %t.279 = phi float [ %t.278, %tile.load.268 ], [ 0x0000000000000000, %tile.miss.269 ], !dbg !9
  %t.280 = select i1 %t.267, float %t.279, float 0x0000000000000000, !dbg !9
  br i1 %t.255, label %stage.store.281, label %stage.skip.282, !dbg !9
stage.store.281:
  %t.283 = mul i64 %t.258, 256, !dbg !9
  %t.284 = mul i64 %t.257, 4, !dbg !9
  %t.285 = add i64 %t.283, %t.284, !dbg !9
  %t.286 = lshr i64 %t.285, 2, !dbg !9
  %t.287 = and i64 %t.285, 3, !dbg !9
  %t.288 = shl i64 %t.286, 2, !dbg !9
  %t.289 = add i64 %t.288, %t.287, !dbg !9
  %t.290 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.289, !dbg !9
  %t.291 = bitcast i8 addrspace(3)* %t.290 to float addrspace(3)*, !dbg !9
  store float %t.280, float addrspace(3)* %t.291, align 4, !dbg !9
  br label %stage.skip.282, !dbg !9
stage.skip.282:
  %t.292 = load i64, i64* %krn.count.246.slot, !dbg !9
  %t.293 = add i64 %t.292, 1, !dbg !9
  store i64 %t.293, i64* %krn.count.246.slot, !dbg !9
  br label %count.head.247, !dbg !10
count.end.249:
  br label %choose.end.179, !dbg !9
choose.end.179:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !9
  %t.294 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.295 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.296 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.297 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.298 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.299 = mul i32 %t.295, %t.297, !dbg !9
  %t.300 = mul i32 %t.296, %t.297, !dbg !9
  %t.301 = mul i32 %t.300, %t.298, !dbg !9
  %t.302 = add i32 %t.294, %t.299, !dbg !9
  %t.303 = add i32 %t.302, %t.301, !dbg !9
  %t.304 = zext i32 %t.303 to i64, !dbg !9
  %t.305 = and i64 %t.304, 31, !dbg !9
  %t.306 = lshr i64 %t.304, 5, !dbg !9
  %t.307 = mul i64 %t.306, 8, !dbg !9
  %t.308 = add i64 %t.307, 32, !dbg !9
  store i64 0, i64* %krn.tile.axis.309.slot, !dbg !9
  br label %tile.head.310, !dbg !9
tile.head.310:
  %t.313 = load i64, i64* %krn.tile.axis.309.slot, !dbg !9
  %t.314 = icmp slt i64 %t.313, 2, !dbg !9
  br i1 %t.314, label %tile.body.311, label %tile.end.312, !dbg !9
tile.body.311:
  %t.315 = load i64, i64* %krn.tile.axis.309.slot, !dbg !9
  %t.316 = mul i64 %t.315, 8, !dbg !9
  %t.317 = mul i64 0, 64, !dbg !9
  %t.318 = mul i64 %t.316, 4, !dbg !9
  %t.319 = add i64 %t.317, %t.318, !dbg !9
  %t.320 = lshr i64 %t.319, 2, !dbg !9
  %t.321 = and i64 %t.319, 3, !dbg !9
  %t.322 = shl i64 %t.320, 2, !dbg !9
  %t.323 = add i64 %t.322, %t.321, !dbg !9
  %t.324 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.323, !dbg !9
  %t.325 = bitcast i8 addrspace(3)* %t.324 to float addrspace(3)*, !dbg !9
  %t.326 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.325, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.327 = mul i64 %t.316, 256, !dbg !9
  %t.328 = mul i64 %t.307, 4, !dbg !9
  %t.329 = add i64 %t.327, %t.328, !dbg !9
  %t.330 = lshr i64 %t.329, 2, !dbg !9
  %t.331 = and i64 %t.329, 3, !dbg !9
  %t.332 = shl i64 %t.330, 2, !dbg !9
  %t.333 = add i64 %t.332, %t.331, !dbg !9
  %t.334 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.333, !dbg !9
  %t.335 = bitcast i8 addrspace(3)* %t.334 to float addrspace(3)*, !dbg !9
  %t.336 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.335, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer), !dbg !9
  %t.337 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !9
  %t.338 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.326, <64 x float> %t.336, <64 x float> %t.337), !dbg !9
  store <64 x float> %t.338, <64 x float>* %acc.simd.0.slot, !dbg !9
  %t.339 = mul i64 8, 64, !dbg !9
  %t.340 = mul i64 %t.316, 4, !dbg !9
  %t.341 = add i64 %t.339, %t.340, !dbg !9
  %t.342 = lshr i64 %t.341, 2, !dbg !9
  %t.343 = and i64 %t.341, 3, !dbg !9
  %t.344 = shl i64 %t.342, 2, !dbg !9
  %t.345 = add i64 %t.344, %t.343, !dbg !9
  %t.346 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.345, !dbg !9
  %t.347 = bitcast i8 addrspace(3)* %t.346 to float addrspace(3)*, !dbg !9
  %t.348 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.347, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.349 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !9
  %t.350 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.348, <64 x float> %t.336, <64 x float> %t.349), !dbg !9
  store <64 x float> %t.350, <64 x float>* %acc.simd.1.slot, !dbg !9
  %t.351 = mul i64 %t.316, 256, !dbg !9
  %t.352 = mul i64 %t.308, 4, !dbg !9
  %t.353 = add i64 %t.351, %t.352, !dbg !9
  %t.354 = lshr i64 %t.353, 2, !dbg !9
  %t.355 = and i64 %t.353, 3, !dbg !9
  %t.356 = shl i64 %t.354, 2, !dbg !9
  %t.357 = add i64 %t.356, %t.355, !dbg !9
  %t.358 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.357, !dbg !9
  %t.359 = bitcast i8 addrspace(3)* %t.358 to float addrspace(3)*, !dbg !9
  %t.360 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.359, <2 x i64> <i64 64, i64 8>, <2 x i64> <i64 1, i64 64>, <2 x i64> zeroinitializer), !dbg !9
  %t.361 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !9
  %t.362 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.326, <64 x float> %t.360, <64 x float> %t.361), !dbg !9
  store <64 x float> %t.362, <64 x float>* %acc.simd.2.slot, !dbg !9
  %t.363 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !9
  %t.364 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.348, <64 x float> %t.360, <64 x float> %t.363), !dbg !9
  store <64 x float> %t.364, <64 x float>* %acc.simd.3.slot, !dbg !9
  %t.365 = mul i64 16, 64, !dbg !9
  %t.366 = mul i64 %t.316, 4, !dbg !9
  %t.367 = add i64 %t.365, %t.366, !dbg !9
  %t.368 = lshr i64 %t.367, 2, !dbg !9
  %t.369 = and i64 %t.367, 3, !dbg !9
  %t.370 = shl i64 %t.368, 2, !dbg !9
  %t.371 = add i64 %t.370, %t.369, !dbg !9
  %t.372 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.371, !dbg !9
  %t.373 = bitcast i8 addrspace(3)* %t.372 to float addrspace(3)*, !dbg !9
  %t.374 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.373, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.375 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !9
  %t.376 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.374, <64 x float> %t.336, <64 x float> %t.375), !dbg !9
  store <64 x float> %t.376, <64 x float>* %acc.simd.4.slot, !dbg !9
  %t.377 = mul i64 24, 64, !dbg !9
  %t.378 = mul i64 %t.316, 4, !dbg !9
  %t.379 = add i64 %t.377, %t.378, !dbg !9
  %t.380 = lshr i64 %t.379, 2, !dbg !9
  %t.381 = and i64 %t.379, 3, !dbg !9
  %t.382 = shl i64 %t.380, 2, !dbg !9
  %t.383 = add i64 %t.382, %t.381, !dbg !9
  %t.384 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.383, !dbg !9
  %t.385 = bitcast i8 addrspace(3)* %t.384 to float addrspace(3)*, !dbg !9
  %t.386 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.385, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.387 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !9
  %t.388 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.386, <64 x float> %t.336, <64 x float> %t.387), !dbg !9
  store <64 x float> %t.388, <64 x float>* %acc.simd.5.slot, !dbg !9
  %t.389 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !9
  %t.390 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.374, <64 x float> %t.360, <64 x float> %t.389), !dbg !9
  store <64 x float> %t.390, <64 x float>* %acc.simd.6.slot, !dbg !9
  %t.391 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !9
  %t.392 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.386, <64 x float> %t.360, <64 x float> %t.391), !dbg !9
  store <64 x float> %t.392, <64 x float>* %acc.simd.7.slot, !dbg !9
  %t.393 = mul i64 32, 64, !dbg !9
  %t.394 = mul i64 %t.316, 4, !dbg !9
  %t.395 = add i64 %t.393, %t.394, !dbg !9
  %t.396 = lshr i64 %t.395, 2, !dbg !9
  %t.397 = and i64 %t.395, 3, !dbg !9
  %t.398 = shl i64 %t.396, 2, !dbg !9
  %t.399 = add i64 %t.398, %t.397, !dbg !9
  %t.400 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.399, !dbg !9
  %t.401 = bitcast i8 addrspace(3)* %t.400 to float addrspace(3)*, !dbg !9
  %t.402 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.401, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.403 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !9
  %t.404 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.402, <64 x float> %t.336, <64 x float> %t.403), !dbg !9
  store <64 x float> %t.404, <64 x float>* %acc.simd.8.slot, !dbg !9
  %t.405 = mul i64 40, 64, !dbg !9
  %t.406 = mul i64 %t.316, 4, !dbg !9
  %t.407 = add i64 %t.405, %t.406, !dbg !9
  %t.408 = lshr i64 %t.407, 2, !dbg !9
  %t.409 = and i64 %t.407, 3, !dbg !9
  %t.410 = shl i64 %t.408, 2, !dbg !9
  %t.411 = add i64 %t.410, %t.409, !dbg !9
  %t.412 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.411, !dbg !9
  %t.413 = bitcast i8 addrspace(3)* %t.412 to float addrspace(3)*, !dbg !9
  %t.414 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.413, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.415 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !9
  %t.416 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.414, <64 x float> %t.336, <64 x float> %t.415), !dbg !9
  store <64 x float> %t.416, <64 x float>* %acc.simd.9.slot, !dbg !9
  %t.417 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !9
  %t.418 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.402, <64 x float> %t.360, <64 x float> %t.417), !dbg !9
  store <64 x float> %t.418, <64 x float>* %acc.simd.10.slot, !dbg !9
  %t.419 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !9
  %t.420 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.414, <64 x float> %t.360, <64 x float> %t.419), !dbg !9
  store <64 x float> %t.420, <64 x float>* %acc.simd.11.slot, !dbg !9
  %t.421 = mul i64 48, 64, !dbg !9
  %t.422 = mul i64 %t.316, 4, !dbg !9
  %t.423 = add i64 %t.421, %t.422, !dbg !9
  %t.424 = lshr i64 %t.423, 2, !dbg !9
  %t.425 = and i64 %t.423, 3, !dbg !9
  %t.426 = shl i64 %t.424, 2, !dbg !9
  %t.427 = add i64 %t.426, %t.425, !dbg !9
  %t.428 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.427, !dbg !9
  %t.429 = bitcast i8 addrspace(3)* %t.428 to float addrspace(3)*, !dbg !9
  %t.430 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.429, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.431 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !9
  %t.432 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.430, <64 x float> %t.336, <64 x float> %t.431), !dbg !9
  store <64 x float> %t.432, <64 x float>* %acc.simd.12.slot, !dbg !9
  %t.433 = mul i64 56, 64, !dbg !9
  %t.434 = mul i64 %t.316, 4, !dbg !9
  %t.435 = add i64 %t.433, %t.434, !dbg !9
  %t.436 = lshr i64 %t.435, 2, !dbg !9
  %t.437 = and i64 %t.435, 3, !dbg !9
  %t.438 = shl i64 %t.436, 2, !dbg !9
  %t.439 = add i64 %t.438, %t.437, !dbg !9
  %t.440 = getelementptr i8, i8 addrspace(3)* bitcast ([4096 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.439, !dbg !9
  %t.441 = bitcast i8 addrspace(3)* %t.440 to float addrspace(3)*, !dbg !9
  %t.442 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.441, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.443 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !9
  %t.444 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.442, <64 x float> %t.336, <64 x float> %t.443), !dbg !9
  store <64 x float> %t.444, <64 x float>* %acc.simd.13.slot, !dbg !9
  %t.445 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !9
  %t.446 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.430, <64 x float> %t.360, <64 x float> %t.445), !dbg !9
  store <64 x float> %t.446, <64 x float>* %acc.simd.14.slot, !dbg !9
  %t.447 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !9
  %t.448 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.442, <64 x float> %t.360, <64 x float> %t.447), !dbg !9
  store <64 x float> %t.448, <64 x float>* %acc.simd.15.slot, !dbg !9
  %t.449 = load i64, i64* %krn.tile.axis.309.slot, !dbg !9
  %t.450 = add i64 %t.449, 1, !dbg !9
  store i64 %t.450, i64* %krn.tile.axis.309.slot, !dbg !9
  br label %tile.head.310, !dbg !10
tile.end.312:
  %t.451 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.452 = zext i32 %t.451 to i64, !dbg !9
  %t.453 = mul i64 %t.452, 64, !dbg !9
  %t.454 = icmp slt i64 %t.453, 0, !dbg !9
  %t.455 = sub i64 0, %t.453, !dbg !9
  %t.456 = select i1 %t.454, i64 %t.455, i64 0, !dbg !9
  %t.457 = sub i64 %a_n0, %t.453, !dbg !9
  %t.458 = icmp slt i64 64, %t.457, !dbg !9
  %t.459 = select i1 %t.458, i64 64, i64 %t.457, !dbg !9
  %t.460 = load i64, i64* %ks_start.slot, !dbg !9
  %t.461 = icmp slt i64 %t.460, 0, !dbg !9
  %t.462 = sub i64 0, %t.460, !dbg !9
  %t.463 = select i1 %t.461, i64 %t.462, i64 0, !dbg !9
  %t.464 = sub i64 %a_n1, %t.460, !dbg !9
  %t.465 = icmp slt i64 16, %t.464, !dbg !9
  %t.466 = select i1 %t.465, i64 16, i64 %t.464, !dbg !9
  %t.467 = load i64, i64* %ks_start.slot, !dbg !9
  %t.468 = icmp slt i64 %t.467, 0, !dbg !9
  %t.469 = sub i64 0, %t.467, !dbg !9
  %t.470 = select i1 %t.468, i64 %t.469, i64 0, !dbg !9
  %t.471 = sub i64 %b_n0, %t.467, !dbg !9
  %t.472 = icmp slt i64 16, %t.471, !dbg !9
  %t.473 = select i1 %t.472, i64 16, i64 %t.471, !dbg !9
  %t.474 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.475 = zext i32 %t.474 to i64, !dbg !9
  %t.476 = mul i64 %t.475, 64, !dbg !9
  %t.477 = icmp slt i64 %t.476, 0, !dbg !9
  %t.478 = sub i64 0, %t.476, !dbg !9
  %t.479 = select i1 %t.477, i64 %t.478, i64 0, !dbg !9
  %t.480 = sub i64 %b_n1, %t.476, !dbg !9
  %t.481 = icmp slt i64 64, %t.480, !dbg !9
  %t.482 = select i1 %t.481, i64 64, i64 %t.480, !dbg !9
  %t.483 = icmp slt i64 %t.463, %t.466, !dbg !9
  %t.484 = select i1 %t.483, i64 %t.459, i64 0, !dbg !9
  %t.485 = icmp slt i64 %t.470, %t.473, !dbg !9
  %t.486 = select i1 %t.485, i64 %t.482, i64 0, !dbg !9
  %t.487 = load i64, i64* %acc.box0.low.slot, !dbg !9
  %t.488 = load i64, i64* %acc.box0.high.slot, !dbg !9
  %t.489 = load i64, i64* %acc.box1.low.slot, !dbg !9
  %t.490 = load i64, i64* %acc.box1.high.slot, !dbg !9
  %t.491 = icmp sgt i64 %t.487, %t.456, !dbg !9
  %t.492 = select i1 %t.491, i64 %t.487, i64 %t.456, !dbg !9
  %t.493 = icmp slt i64 %t.484, %t.488, !dbg !9
  %t.494 = select i1 %t.493, i64 %t.484, i64 %t.488, !dbg !9
  %t.495 = icmp sgt i64 %t.489, %t.479, !dbg !9
  %t.496 = select i1 %t.495, i64 %t.489, i64 %t.479, !dbg !9
  %t.497 = icmp slt i64 %t.486, %t.490, !dbg !9
  %t.498 = select i1 %t.497, i64 %t.486, i64 %t.490, !dbg !9
  store i64 %t.492, i64* %acc.box0.low.slot, !dbg !9
  store i64 %t.494, i64* %acc.box0.high.slot, !dbg !9
  store i64 %t.496, i64* %acc.box1.low.slot, !dbg !9
  store i64 %t.498, i64* %acc.box1.high.slot, !dbg !9
  %t.499 = load i64, i64* %krn.count.1.slot, !dbg !9
  %t.500 = add i64 %t.499, 16, !dbg !9
  store i64 %t.500, i64* %krn.count.1.slot, !dbg !9
  br label %for.head.2, !dbg !9
for.end.4:
  %t.502 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.503 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.504 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.505 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.506 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.507 = mul i32 %t.503, %t.505, !dbg !11
  %t.508 = mul i32 %t.504, %t.505, !dbg !11
  %t.509 = mul i32 %t.508, %t.506, !dbg !11
  %t.510 = add i32 %t.502, %t.507, !dbg !11
  %t.511 = add i32 %t.510, %t.509, !dbg !11
  %t.512 = zext i32 %t.511 to i64, !dbg !11
  %t.513 = and i64 %t.512, 31, !dbg !11
  %t.514 = lshr i64 %t.512, 5, !dbg !11
  %t.515 = mul i64 %t.514, 8, !dbg !11
  %t.516 = load i64, i64* %acc.box0.low.slot, !dbg !11
  %t.517 = load i64, i64* %acc.box0.high.slot, !dbg !11
  %t.518 = load i64, i64* %acc.box1.low.slot, !dbg !11
  %t.519 = load i64, i64* %acc.box1.high.slot, !dbg !11
  %t.520 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.521 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.522 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.523 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.524 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.525 = mul i32 %t.521, %t.523, !dbg !11
  %t.526 = mul i32 %t.522, %t.523, !dbg !11
  %t.527 = mul i32 %t.526, %t.524, !dbg !11
  %t.528 = add i32 %t.520, %t.525, !dbg !11
  %t.529 = add i32 %t.528, %t.527, !dbg !11
  %t.530 = zext i32 %t.529 to i64, !dbg !11
  %t.531 = and i64 %t.530, 31, !dbg !11
  %t.532 = lshr i64 %t.530, 5, !dbg !11
  %t.533 = mul i64 %t.532, 8, !dbg !11
  %t.534 = add i64 %t.533, 32, !dbg !11
  %t.535 = add i64 0, 7, !dbg !11
  %t.536 = add i64 %t.533, 7, !dbg !11
  %t.537 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.538 = zext i32 %t.537 to i64, !dbg !11
  %t.539 = mul i64 %t.538, 64, !dbg !11
  %t.540 = add i64 %t.539, 0, !dbg !11
  %t.541 = icmp ult i64 %t.540, %out_n0, !dbg !11
  %t.542 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.543 = zext i32 %t.542 to i64, !dbg !11
  %t.544 = mul i64 %t.543, 64, !dbg !11
  %t.545 = add i64 %t.544, %t.533, !dbg !11
  %t.546 = icmp ult i64 %t.545, %out_n1, !dbg !11
  %t.547 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.548 = zext i32 %t.547 to i64, !dbg !11
  %t.549 = mul i64 %t.548, 64, !dbg !11
  %t.550 = add i64 %t.549, %t.535, !dbg !11
  %t.551 = icmp ult i64 %t.550, %out_n0, !dbg !11
  %t.552 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.553 = zext i32 %t.552 to i64, !dbg !11
  %t.554 = mul i64 %t.553, 64, !dbg !11
  %t.555 = add i64 %t.554, %t.536, !dbg !11
  %t.556 = icmp ult i64 %t.555, %out_n1, !dbg !11
  %t.557 = icmp sle i64 %t.516, 0, !dbg !11
  %t.558 = icmp slt i64 0, %t.517, !dbg !11
  %t.559 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.560 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.561 = and i1 %t.557, %t.558, !dbg !11
  %t.562 = and i1 %t.561, %t.559, !dbg !11
  %t.563 = and i1 %t.562, %t.560, !dbg !11
  %t.564 = icmp sle i64 %t.516, %t.535, !dbg !11
  %t.565 = icmp slt i64 %t.535, %t.517, !dbg !11
  %t.566 = icmp sle i64 %t.518, %t.536, !dbg !11
  %t.567 = icmp slt i64 %t.536, %t.519, !dbg !11
  %t.568 = and i1 %t.564, %t.565, !dbg !11
  %t.569 = and i1 %t.568, %t.566, !dbg !11
  %t.570 = and i1 %t.569, %t.567, !dbg !11
  %t.571 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.572 = and i1 %t.541, %t.546, !dbg !11
  %t.573 = and i1 %t.572, %t.551, !dbg !11
  %t.574 = and i1 %t.573, %t.556, !dbg !11
  %t.575 = and i1 %t.574, %t.563, !dbg !11
  %t.576 = and i1 %t.575, %t.570, !dbg !11
  %t.577 = and i1 %t.576, %t.571, !dbg !11
  br i1 %t.577, label %choose.taken.578, label %choose.missed.579, !dbg !11
choose.taken.578:
  %t.581 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.582 = zext i32 %t.581 to i64, !dbg !11
  %t.583 = mul i64 %t.582, 64, !dbg !11
  %t.584 = add i64 %t.583, 0, !dbg !11
  %t.585 = icmp ult i64 %t.584, %out_n0, !dbg !11
  %t.586 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.587 = zext i32 %t.586 to i64, !dbg !11
  %t.588 = mul i64 %t.587, 64, !dbg !11
  %t.589 = add i64 %t.588, %t.533, !dbg !11
  %t.590 = icmp ult i64 %t.589, %out_n1, !dbg !11
  %t.591 = mul i64 %t.584, %out_s0, !dbg !11
  %t.592 = add i64 %out_off, %t.591, !dbg !11
  %t.593 = mul i64 %t.589, %out_s1, !dbg !11
  %t.594 = add i64 %t.592, %t.593, !dbg !11
  %t.595 = mul i64 %t.594, 4, !dbg !11
  %t.596 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.595, !dbg !11
  %t.597 = bitcast i8 addrspace(1)* %t.596 to float addrspace(1)*, !dbg !11
  %t.598 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !11
  %t.599 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.600 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.598, float addrspace(1)* %t.597, <2 x i64> %t.599, <2 x i64> %t.600, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.580, !dbg !11
choose.missed.579:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.601 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !11
  %t.602 = mul i64 %t.515, 32, !dbg !11
  %t.603 = mul i64 0, 4, !dbg !11
  %t.604 = add i64 %t.602, %t.603, !dbg !11
  %t.605 = lshr i64 %t.604, 2, !dbg !11
  %t.606 = and i64 %t.604, 3, !dbg !11
  %t.607 = shl i64 %t.605, 2, !dbg !11
  %t.608 = add i64 %t.607, %t.606, !dbg !11
  %t.609 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.608, !dbg !11
  %t.610 = bitcast i8 addrspace(3)* %t.609 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.601, float addrspace(3)* %t.610, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.611 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.612 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.613 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.614 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.615 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.616 = mul i32 %t.612, %t.614, !dbg !11
  %t.617 = mul i32 %t.613, %t.614, !dbg !11
  %t.618 = mul i32 %t.617, %t.615, !dbg !11
  %t.619 = add i32 %t.611, %t.616, !dbg !11
  %t.620 = add i32 %t.619, %t.618, !dbg !11
  %t.621 = zext i32 %t.620 to i64, !dbg !11
  %t.622 = and i64 %t.621, 31, !dbg !11
  %t.623 = lshr i64 %t.621, 5, !dbg !11
  %t.624 = add i64 %t.622, 0, !dbg !11
  %t.625 = lshr i64 %t.624, 3, !dbg !11
  %t.626 = and i64 %t.624, 7, !dbg !11
  %t.627 = add i64 %t.515, %t.625, !dbg !11
  %t.628 = mul i64 %t.627, 32, !dbg !11
  %t.629 = mul i64 %t.626, 4, !dbg !11
  %t.630 = add i64 %t.628, %t.629, !dbg !11
  %t.631 = lshr i64 %t.630, 2, !dbg !11
  %t.632 = and i64 %t.630, 3, !dbg !11
  %t.633 = shl i64 %t.631, 2, !dbg !11
  %t.634 = add i64 %t.633, %t.632, !dbg !11
  %t.635 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.634, !dbg !11
  %t.636 = bitcast i8 addrspace(3)* %t.635 to float addrspace(3)*, !dbg !11
  %t.637 = add i64 0, %t.625, !dbg !11
  %t.638 = add i64 %t.533, %t.626, !dbg !11
  %t.639 = load float, float addrspace(3)* %t.636, align 4, !dbg !11
  %t.640 = icmp sle i64 %t.516, %t.637, !dbg !11
  %t.641 = icmp slt i64 %t.637, %t.517, !dbg !11
  %t.642 = icmp sle i64 %t.518, %t.638, !dbg !11
  %t.643 = icmp slt i64 %t.638, %t.519, !dbg !11
  %t.644 = and i1 %t.640, %t.641, !dbg !11
  %t.645 = and i1 %t.644, %t.642, !dbg !11
  %t.646 = and i1 %t.645, %t.643, !dbg !11
  %t.647 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.648 = zext i32 %t.647 to i64, !dbg !11
  %t.649 = mul i64 %t.648, 64, !dbg !11
  %t.650 = add i64 %t.649, %t.637, !dbg !11
  %t.651 = icmp ult i64 %t.650, %out_n0, !dbg !11
  %t.652 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.653 = zext i32 %t.652 to i64, !dbg !11
  %t.654 = mul i64 %t.653, 64, !dbg !11
  %t.655 = add i64 %t.654, %t.638, !dbg !11
  %t.656 = icmp ult i64 %t.655, %out_n1, !dbg !11
  %t.657 = and i1 %t.646, %t.651, !dbg !11
  %t.658 = and i1 %t.657, %t.656, !dbg !11
  br i1 %t.658, label %guard.taken.659, label %guard.skip.660, !dbg !11
guard.taken.659:
  %t.661 = mul i64 %t.650, %out_s0, !dbg !11
  %t.662 = add i64 %out_off, %t.661, !dbg !11
  %t.663 = mul i64 %t.655, %out_s1, !dbg !11
  %t.664 = add i64 %t.662, %t.663, !dbg !11
  %t.665 = mul i64 %t.664, 4, !dbg !11
  %t.666 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.665, !dbg !11
  %t.667 = bitcast i8 addrspace(1)* %t.666 to float addrspace(1)*, !dbg !11
  store float %t.639, float addrspace(1)* %t.667, align 4, !dbg !11
  br label %guard.skip.660, !dbg !11
guard.skip.660:
  %t.668 = add i64 %t.622, 32, !dbg !11
  %t.669 = lshr i64 %t.668, 3, !dbg !11
  %t.670 = and i64 %t.668, 7, !dbg !11
  %t.671 = add i64 %t.515, %t.669, !dbg !11
  %t.672 = mul i64 %t.671, 32, !dbg !11
  %t.673 = mul i64 %t.670, 4, !dbg !11
  %t.674 = add i64 %t.672, %t.673, !dbg !11
  %t.675 = lshr i64 %t.674, 2, !dbg !11
  %t.676 = and i64 %t.674, 3, !dbg !11
  %t.677 = shl i64 %t.675, 2, !dbg !11
  %t.678 = add i64 %t.677, %t.676, !dbg !11
  %t.679 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.678, !dbg !11
  %t.680 = bitcast i8 addrspace(3)* %t.679 to float addrspace(3)*, !dbg !11
  %t.681 = add i64 0, %t.669, !dbg !11
  %t.682 = add i64 %t.533, %t.670, !dbg !11
  %t.683 = load float, float addrspace(3)* %t.680, align 4, !dbg !11
  %t.684 = icmp sle i64 %t.516, %t.681, !dbg !11
  %t.685 = icmp slt i64 %t.681, %t.517, !dbg !11
  %t.686 = icmp sle i64 %t.518, %t.682, !dbg !11
  %t.687 = icmp slt i64 %t.682, %t.519, !dbg !11
  %t.688 = and i1 %t.684, %t.685, !dbg !11
  %t.689 = and i1 %t.688, %t.686, !dbg !11
  %t.690 = and i1 %t.689, %t.687, !dbg !11
  %t.691 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.692 = zext i32 %t.691 to i64, !dbg !11
  %t.693 = mul i64 %t.692, 64, !dbg !11
  %t.694 = add i64 %t.693, %t.681, !dbg !11
  %t.695 = icmp ult i64 %t.694, %out_n0, !dbg !11
  %t.696 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.697 = zext i32 %t.696 to i64, !dbg !11
  %t.698 = mul i64 %t.697, 64, !dbg !11
  %t.699 = add i64 %t.698, %t.682, !dbg !11
  %t.700 = icmp ult i64 %t.699, %out_n1, !dbg !11
  %t.701 = and i1 %t.690, %t.695, !dbg !11
  %t.702 = and i1 %t.701, %t.700, !dbg !11
  br i1 %t.702, label %guard.taken.703, label %guard.skip.704, !dbg !11
guard.taken.703:
  %t.705 = mul i64 %t.694, %out_s0, !dbg !11
  %t.706 = add i64 %out_off, %t.705, !dbg !11
  %t.707 = mul i64 %t.699, %out_s1, !dbg !11
  %t.708 = add i64 %t.706, %t.707, !dbg !11
  %t.709 = mul i64 %t.708, 4, !dbg !11
  %t.710 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.709, !dbg !11
  %t.711 = bitcast i8 addrspace(1)* %t.710 to float addrspace(1)*, !dbg !11
  store float %t.683, float addrspace(1)* %t.711, align 4, !dbg !11
  br label %guard.skip.704, !dbg !11
guard.skip.704:
  br label %choose.end.580, !dbg !11
choose.end.580:
  %t.712 = add i64 8, 7, !dbg !11
  %t.713 = add i64 %t.533, 7, !dbg !11
  %t.714 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.715 = zext i32 %t.714 to i64, !dbg !11
  %t.716 = mul i64 %t.715, 64, !dbg !11
  %t.717 = add i64 %t.716, 8, !dbg !11
  %t.718 = icmp ult i64 %t.717, %out_n0, !dbg !11
  %t.719 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.720 = zext i32 %t.719 to i64, !dbg !11
  %t.721 = mul i64 %t.720, 64, !dbg !11
  %t.722 = add i64 %t.721, %t.533, !dbg !11
  %t.723 = icmp ult i64 %t.722, %out_n1, !dbg !11
  %t.724 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.725 = zext i32 %t.724 to i64, !dbg !11
  %t.726 = mul i64 %t.725, 64, !dbg !11
  %t.727 = add i64 %t.726, %t.712, !dbg !11
  %t.728 = icmp ult i64 %t.727, %out_n0, !dbg !11
  %t.729 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.730 = zext i32 %t.729 to i64, !dbg !11
  %t.731 = mul i64 %t.730, 64, !dbg !11
  %t.732 = add i64 %t.731, %t.713, !dbg !11
  %t.733 = icmp ult i64 %t.732, %out_n1, !dbg !11
  %t.734 = icmp sle i64 %t.516, 8, !dbg !11
  %t.735 = icmp slt i64 8, %t.517, !dbg !11
  %t.736 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.737 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.738 = and i1 %t.734, %t.735, !dbg !11
  %t.739 = and i1 %t.738, %t.736, !dbg !11
  %t.740 = and i1 %t.739, %t.737, !dbg !11
  %t.741 = icmp sle i64 %t.516, %t.712, !dbg !11
  %t.742 = icmp slt i64 %t.712, %t.517, !dbg !11
  %t.743 = icmp sle i64 %t.518, %t.713, !dbg !11
  %t.744 = icmp slt i64 %t.713, %t.519, !dbg !11
  %t.745 = and i1 %t.741, %t.742, !dbg !11
  %t.746 = and i1 %t.745, %t.743, !dbg !11
  %t.747 = and i1 %t.746, %t.744, !dbg !11
  %t.748 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.749 = and i1 %t.718, %t.723, !dbg !11
  %t.750 = and i1 %t.749, %t.728, !dbg !11
  %t.751 = and i1 %t.750, %t.733, !dbg !11
  %t.752 = and i1 %t.751, %t.740, !dbg !11
  %t.753 = and i1 %t.752, %t.747, !dbg !11
  %t.754 = and i1 %t.753, %t.748, !dbg !11
  br i1 %t.754, label %choose.taken.755, label %choose.missed.756, !dbg !11
choose.taken.755:
  %t.758 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.759 = zext i32 %t.758 to i64, !dbg !11
  %t.760 = mul i64 %t.759, 64, !dbg !11
  %t.761 = add i64 %t.760, 8, !dbg !11
  %t.762 = icmp ult i64 %t.761, %out_n0, !dbg !11
  %t.763 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.764 = zext i32 %t.763 to i64, !dbg !11
  %t.765 = mul i64 %t.764, 64, !dbg !11
  %t.766 = add i64 %t.765, %t.533, !dbg !11
  %t.767 = icmp ult i64 %t.766, %out_n1, !dbg !11
  %t.768 = mul i64 %t.761, %out_s0, !dbg !11
  %t.769 = add i64 %out_off, %t.768, !dbg !11
  %t.770 = mul i64 %t.766, %out_s1, !dbg !11
  %t.771 = add i64 %t.769, %t.770, !dbg !11
  %t.772 = mul i64 %t.771, 4, !dbg !11
  %t.773 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.772, !dbg !11
  %t.774 = bitcast i8 addrspace(1)* %t.773 to float addrspace(1)*, !dbg !11
  %t.775 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !11
  %t.776 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.777 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.775, float addrspace(1)* %t.774, <2 x i64> %t.776, <2 x i64> %t.777, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.757, !dbg !11
choose.missed.756:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.778 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !11
  %t.779 = mul i64 %t.515, 32, !dbg !11
  %t.780 = mul i64 0, 4, !dbg !11
  %t.781 = add i64 %t.779, %t.780, !dbg !11
  %t.782 = lshr i64 %t.781, 2, !dbg !11
  %t.783 = and i64 %t.781, 3, !dbg !11
  %t.784 = shl i64 %t.782, 2, !dbg !11
  %t.785 = add i64 %t.784, %t.783, !dbg !11
  %t.786 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.785, !dbg !11
  %t.787 = bitcast i8 addrspace(3)* %t.786 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.778, float addrspace(3)* %t.787, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.788 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.789 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.790 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.791 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.792 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.793 = mul i32 %t.789, %t.791, !dbg !11
  %t.794 = mul i32 %t.790, %t.791, !dbg !11
  %t.795 = mul i32 %t.794, %t.792, !dbg !11
  %t.796 = add i32 %t.788, %t.793, !dbg !11
  %t.797 = add i32 %t.796, %t.795, !dbg !11
  %t.798 = zext i32 %t.797 to i64, !dbg !11
  %t.799 = and i64 %t.798, 31, !dbg !11
  %t.800 = lshr i64 %t.798, 5, !dbg !11
  %t.801 = add i64 %t.799, 0, !dbg !11
  %t.802 = lshr i64 %t.801, 3, !dbg !11
  %t.803 = and i64 %t.801, 7, !dbg !11
  %t.804 = add i64 %t.515, %t.802, !dbg !11
  %t.805 = mul i64 %t.804, 32, !dbg !11
  %t.806 = mul i64 %t.803, 4, !dbg !11
  %t.807 = add i64 %t.805, %t.806, !dbg !11
  %t.808 = lshr i64 %t.807, 2, !dbg !11
  %t.809 = and i64 %t.807, 3, !dbg !11
  %t.810 = shl i64 %t.808, 2, !dbg !11
  %t.811 = add i64 %t.810, %t.809, !dbg !11
  %t.812 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.811, !dbg !11
  %t.813 = bitcast i8 addrspace(3)* %t.812 to float addrspace(3)*, !dbg !11
  %t.814 = add i64 8, %t.802, !dbg !11
  %t.815 = add i64 %t.533, %t.803, !dbg !11
  %t.816 = load float, float addrspace(3)* %t.813, align 4, !dbg !11
  %t.817 = icmp sle i64 %t.516, %t.814, !dbg !11
  %t.818 = icmp slt i64 %t.814, %t.517, !dbg !11
  %t.819 = icmp sle i64 %t.518, %t.815, !dbg !11
  %t.820 = icmp slt i64 %t.815, %t.519, !dbg !11
  %t.821 = and i1 %t.817, %t.818, !dbg !11
  %t.822 = and i1 %t.821, %t.819, !dbg !11
  %t.823 = and i1 %t.822, %t.820, !dbg !11
  %t.824 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.825 = zext i32 %t.824 to i64, !dbg !11
  %t.826 = mul i64 %t.825, 64, !dbg !11
  %t.827 = add i64 %t.826, %t.814, !dbg !11
  %t.828 = icmp ult i64 %t.827, %out_n0, !dbg !11
  %t.829 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.830 = zext i32 %t.829 to i64, !dbg !11
  %t.831 = mul i64 %t.830, 64, !dbg !11
  %t.832 = add i64 %t.831, %t.815, !dbg !11
  %t.833 = icmp ult i64 %t.832, %out_n1, !dbg !11
  %t.834 = and i1 %t.823, %t.828, !dbg !11
  %t.835 = and i1 %t.834, %t.833, !dbg !11
  br i1 %t.835, label %guard.taken.836, label %guard.skip.837, !dbg !11
guard.taken.836:
  %t.838 = mul i64 %t.827, %out_s0, !dbg !11
  %t.839 = add i64 %out_off, %t.838, !dbg !11
  %t.840 = mul i64 %t.832, %out_s1, !dbg !11
  %t.841 = add i64 %t.839, %t.840, !dbg !11
  %t.842 = mul i64 %t.841, 4, !dbg !11
  %t.843 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.842, !dbg !11
  %t.844 = bitcast i8 addrspace(1)* %t.843 to float addrspace(1)*, !dbg !11
  store float %t.816, float addrspace(1)* %t.844, align 4, !dbg !11
  br label %guard.skip.837, !dbg !11
guard.skip.837:
  %t.845 = add i64 %t.799, 32, !dbg !11
  %t.846 = lshr i64 %t.845, 3, !dbg !11
  %t.847 = and i64 %t.845, 7, !dbg !11
  %t.848 = add i64 %t.515, %t.846, !dbg !11
  %t.849 = mul i64 %t.848, 32, !dbg !11
  %t.850 = mul i64 %t.847, 4, !dbg !11
  %t.851 = add i64 %t.849, %t.850, !dbg !11
  %t.852 = lshr i64 %t.851, 2, !dbg !11
  %t.853 = and i64 %t.851, 3, !dbg !11
  %t.854 = shl i64 %t.852, 2, !dbg !11
  %t.855 = add i64 %t.854, %t.853, !dbg !11
  %t.856 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.855, !dbg !11
  %t.857 = bitcast i8 addrspace(3)* %t.856 to float addrspace(3)*, !dbg !11
  %t.858 = add i64 8, %t.846, !dbg !11
  %t.859 = add i64 %t.533, %t.847, !dbg !11
  %t.860 = load float, float addrspace(3)* %t.857, align 4, !dbg !11
  %t.861 = icmp sle i64 %t.516, %t.858, !dbg !11
  %t.862 = icmp slt i64 %t.858, %t.517, !dbg !11
  %t.863 = icmp sle i64 %t.518, %t.859, !dbg !11
  %t.864 = icmp slt i64 %t.859, %t.519, !dbg !11
  %t.865 = and i1 %t.861, %t.862, !dbg !11
  %t.866 = and i1 %t.865, %t.863, !dbg !11
  %t.867 = and i1 %t.866, %t.864, !dbg !11
  %t.868 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.869 = zext i32 %t.868 to i64, !dbg !11
  %t.870 = mul i64 %t.869, 64, !dbg !11
  %t.871 = add i64 %t.870, %t.858, !dbg !11
  %t.872 = icmp ult i64 %t.871, %out_n0, !dbg !11
  %t.873 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.874 = zext i32 %t.873 to i64, !dbg !11
  %t.875 = mul i64 %t.874, 64, !dbg !11
  %t.876 = add i64 %t.875, %t.859, !dbg !11
  %t.877 = icmp ult i64 %t.876, %out_n1, !dbg !11
  %t.878 = and i1 %t.867, %t.872, !dbg !11
  %t.879 = and i1 %t.878, %t.877, !dbg !11
  br i1 %t.879, label %guard.taken.880, label %guard.skip.881, !dbg !11
guard.taken.880:
  %t.882 = mul i64 %t.871, %out_s0, !dbg !11
  %t.883 = add i64 %out_off, %t.882, !dbg !11
  %t.884 = mul i64 %t.876, %out_s1, !dbg !11
  %t.885 = add i64 %t.883, %t.884, !dbg !11
  %t.886 = mul i64 %t.885, 4, !dbg !11
  %t.887 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.886, !dbg !11
  %t.888 = bitcast i8 addrspace(1)* %t.887 to float addrspace(1)*, !dbg !11
  store float %t.860, float addrspace(1)* %t.888, align 4, !dbg !11
  br label %guard.skip.881, !dbg !11
guard.skip.881:
  br label %choose.end.757, !dbg !11
choose.end.757:
  %t.889 = add i64 0, 7, !dbg !11
  %t.890 = add i64 %t.534, 7, !dbg !11
  %t.891 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.892 = zext i32 %t.891 to i64, !dbg !11
  %t.893 = mul i64 %t.892, 64, !dbg !11
  %t.894 = add i64 %t.893, 0, !dbg !11
  %t.895 = icmp ult i64 %t.894, %out_n0, !dbg !11
  %t.896 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.897 = zext i32 %t.896 to i64, !dbg !11
  %t.898 = mul i64 %t.897, 64, !dbg !11
  %t.899 = add i64 %t.898, %t.534, !dbg !11
  %t.900 = icmp ult i64 %t.899, %out_n1, !dbg !11
  %t.901 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.902 = zext i32 %t.901 to i64, !dbg !11
  %t.903 = mul i64 %t.902, 64, !dbg !11
  %t.904 = add i64 %t.903, %t.889, !dbg !11
  %t.905 = icmp ult i64 %t.904, %out_n0, !dbg !11
  %t.906 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.907 = zext i32 %t.906 to i64, !dbg !11
  %t.908 = mul i64 %t.907, 64, !dbg !11
  %t.909 = add i64 %t.908, %t.890, !dbg !11
  %t.910 = icmp ult i64 %t.909, %out_n1, !dbg !11
  %t.911 = icmp sle i64 %t.516, 0, !dbg !11
  %t.912 = icmp slt i64 0, %t.517, !dbg !11
  %t.913 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.914 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.915 = and i1 %t.911, %t.912, !dbg !11
  %t.916 = and i1 %t.915, %t.913, !dbg !11
  %t.917 = and i1 %t.916, %t.914, !dbg !11
  %t.918 = icmp sle i64 %t.516, %t.889, !dbg !11
  %t.919 = icmp slt i64 %t.889, %t.517, !dbg !11
  %t.920 = icmp sle i64 %t.518, %t.890, !dbg !11
  %t.921 = icmp slt i64 %t.890, %t.519, !dbg !11
  %t.922 = and i1 %t.918, %t.919, !dbg !11
  %t.923 = and i1 %t.922, %t.920, !dbg !11
  %t.924 = and i1 %t.923, %t.921, !dbg !11
  %t.925 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.926 = and i1 %t.895, %t.900, !dbg !11
  %t.927 = and i1 %t.926, %t.905, !dbg !11
  %t.928 = and i1 %t.927, %t.910, !dbg !11
  %t.929 = and i1 %t.928, %t.917, !dbg !11
  %t.930 = and i1 %t.929, %t.924, !dbg !11
  %t.931 = and i1 %t.930, %t.925, !dbg !11
  br i1 %t.931, label %choose.taken.932, label %choose.missed.933, !dbg !11
choose.taken.932:
  %t.935 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.936 = zext i32 %t.935 to i64, !dbg !11
  %t.937 = mul i64 %t.936, 64, !dbg !11
  %t.938 = add i64 %t.937, 0, !dbg !11
  %t.939 = icmp ult i64 %t.938, %out_n0, !dbg !11
  %t.940 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.941 = zext i32 %t.940 to i64, !dbg !11
  %t.942 = mul i64 %t.941, 64, !dbg !11
  %t.943 = add i64 %t.942, %t.534, !dbg !11
  %t.944 = icmp ult i64 %t.943, %out_n1, !dbg !11
  %t.945 = mul i64 %t.938, %out_s0, !dbg !11
  %t.946 = add i64 %out_off, %t.945, !dbg !11
  %t.947 = mul i64 %t.943, %out_s1, !dbg !11
  %t.948 = add i64 %t.946, %t.947, !dbg !11
  %t.949 = mul i64 %t.948, 4, !dbg !11
  %t.950 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.949, !dbg !11
  %t.951 = bitcast i8 addrspace(1)* %t.950 to float addrspace(1)*, !dbg !11
  %t.952 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !11
  %t.953 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.954 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.952, float addrspace(1)* %t.951, <2 x i64> %t.953, <2 x i64> %t.954, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.934, !dbg !11
choose.missed.933:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.955 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !11
  %t.956 = mul i64 %t.515, 32, !dbg !11
  %t.957 = mul i64 0, 4, !dbg !11
  %t.958 = add i64 %t.956, %t.957, !dbg !11
  %t.959 = lshr i64 %t.958, 2, !dbg !11
  %t.960 = and i64 %t.958, 3, !dbg !11
  %t.961 = shl i64 %t.959, 2, !dbg !11
  %t.962 = add i64 %t.961, %t.960, !dbg !11
  %t.963 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.962, !dbg !11
  %t.964 = bitcast i8 addrspace(3)* %t.963 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.955, float addrspace(3)* %t.964, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.965 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.966 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.967 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.968 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.969 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.970 = mul i32 %t.966, %t.968, !dbg !11
  %t.971 = mul i32 %t.967, %t.968, !dbg !11
  %t.972 = mul i32 %t.971, %t.969, !dbg !11
  %t.973 = add i32 %t.965, %t.970, !dbg !11
  %t.974 = add i32 %t.973, %t.972, !dbg !11
  %t.975 = zext i32 %t.974 to i64, !dbg !11
  %t.976 = and i64 %t.975, 31, !dbg !11
  %t.977 = lshr i64 %t.975, 5, !dbg !11
  %t.978 = add i64 %t.976, 0, !dbg !11
  %t.979 = lshr i64 %t.978, 3, !dbg !11
  %t.980 = and i64 %t.978, 7, !dbg !11
  %t.981 = add i64 %t.515, %t.979, !dbg !11
  %t.982 = mul i64 %t.981, 32, !dbg !11
  %t.983 = mul i64 %t.980, 4, !dbg !11
  %t.984 = add i64 %t.982, %t.983, !dbg !11
  %t.985 = lshr i64 %t.984, 2, !dbg !11
  %t.986 = and i64 %t.984, 3, !dbg !11
  %t.987 = shl i64 %t.985, 2, !dbg !11
  %t.988 = add i64 %t.987, %t.986, !dbg !11
  %t.989 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.988, !dbg !11
  %t.990 = bitcast i8 addrspace(3)* %t.989 to float addrspace(3)*, !dbg !11
  %t.991 = add i64 0, %t.979, !dbg !11
  %t.992 = add i64 %t.534, %t.980, !dbg !11
  %t.993 = load float, float addrspace(3)* %t.990, align 4, !dbg !11
  %t.994 = icmp sle i64 %t.516, %t.991, !dbg !11
  %t.995 = icmp slt i64 %t.991, %t.517, !dbg !11
  %t.996 = icmp sle i64 %t.518, %t.992, !dbg !11
  %t.997 = icmp slt i64 %t.992, %t.519, !dbg !11
  %t.998 = and i1 %t.994, %t.995, !dbg !11
  %t.999 = and i1 %t.998, %t.996, !dbg !11
  %t.1000 = and i1 %t.999, %t.997, !dbg !11
  %t.1001 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1002 = zext i32 %t.1001 to i64, !dbg !11
  %t.1003 = mul i64 %t.1002, 64, !dbg !11
  %t.1004 = add i64 %t.1003, %t.991, !dbg !11
  %t.1005 = icmp ult i64 %t.1004, %out_n0, !dbg !11
  %t.1006 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1007 = zext i32 %t.1006 to i64, !dbg !11
  %t.1008 = mul i64 %t.1007, 64, !dbg !11
  %t.1009 = add i64 %t.1008, %t.992, !dbg !11
  %t.1010 = icmp ult i64 %t.1009, %out_n1, !dbg !11
  %t.1011 = and i1 %t.1000, %t.1005, !dbg !11
  %t.1012 = and i1 %t.1011, %t.1010, !dbg !11
  br i1 %t.1012, label %guard.taken.1013, label %guard.skip.1014, !dbg !11
guard.taken.1013:
  %t.1015 = mul i64 %t.1004, %out_s0, !dbg !11
  %t.1016 = add i64 %out_off, %t.1015, !dbg !11
  %t.1017 = mul i64 %t.1009, %out_s1, !dbg !11
  %t.1018 = add i64 %t.1016, %t.1017, !dbg !11
  %t.1019 = mul i64 %t.1018, 4, !dbg !11
  %t.1020 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1019, !dbg !11
  %t.1021 = bitcast i8 addrspace(1)* %t.1020 to float addrspace(1)*, !dbg !11
  store float %t.993, float addrspace(1)* %t.1021, align 4, !dbg !11
  br label %guard.skip.1014, !dbg !11
guard.skip.1014:
  %t.1022 = add i64 %t.976, 32, !dbg !11
  %t.1023 = lshr i64 %t.1022, 3, !dbg !11
  %t.1024 = and i64 %t.1022, 7, !dbg !11
  %t.1025 = add i64 %t.515, %t.1023, !dbg !11
  %t.1026 = mul i64 %t.1025, 32, !dbg !11
  %t.1027 = mul i64 %t.1024, 4, !dbg !11
  %t.1028 = add i64 %t.1026, %t.1027, !dbg !11
  %t.1029 = lshr i64 %t.1028, 2, !dbg !11
  %t.1030 = and i64 %t.1028, 3, !dbg !11
  %t.1031 = shl i64 %t.1029, 2, !dbg !11
  %t.1032 = add i64 %t.1031, %t.1030, !dbg !11
  %t.1033 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1032, !dbg !11
  %t.1034 = bitcast i8 addrspace(3)* %t.1033 to float addrspace(3)*, !dbg !11
  %t.1035 = add i64 0, %t.1023, !dbg !11
  %t.1036 = add i64 %t.534, %t.1024, !dbg !11
  %t.1037 = load float, float addrspace(3)* %t.1034, align 4, !dbg !11
  %t.1038 = icmp sle i64 %t.516, %t.1035, !dbg !11
  %t.1039 = icmp slt i64 %t.1035, %t.517, !dbg !11
  %t.1040 = icmp sle i64 %t.518, %t.1036, !dbg !11
  %t.1041 = icmp slt i64 %t.1036, %t.519, !dbg !11
  %t.1042 = and i1 %t.1038, %t.1039, !dbg !11
  %t.1043 = and i1 %t.1042, %t.1040, !dbg !11
  %t.1044 = and i1 %t.1043, %t.1041, !dbg !11
  %t.1045 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1046 = zext i32 %t.1045 to i64, !dbg !11
  %t.1047 = mul i64 %t.1046, 64, !dbg !11
  %t.1048 = add i64 %t.1047, %t.1035, !dbg !11
  %t.1049 = icmp ult i64 %t.1048, %out_n0, !dbg !11
  %t.1050 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1051 = zext i32 %t.1050 to i64, !dbg !11
  %t.1052 = mul i64 %t.1051, 64, !dbg !11
  %t.1053 = add i64 %t.1052, %t.1036, !dbg !11
  %t.1054 = icmp ult i64 %t.1053, %out_n1, !dbg !11
  %t.1055 = and i1 %t.1044, %t.1049, !dbg !11
  %t.1056 = and i1 %t.1055, %t.1054, !dbg !11
  br i1 %t.1056, label %guard.taken.1057, label %guard.skip.1058, !dbg !11
guard.taken.1057:
  %t.1059 = mul i64 %t.1048, %out_s0, !dbg !11
  %t.1060 = add i64 %out_off, %t.1059, !dbg !11
  %t.1061 = mul i64 %t.1053, %out_s1, !dbg !11
  %t.1062 = add i64 %t.1060, %t.1061, !dbg !11
  %t.1063 = mul i64 %t.1062, 4, !dbg !11
  %t.1064 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1063, !dbg !11
  %t.1065 = bitcast i8 addrspace(1)* %t.1064 to float addrspace(1)*, !dbg !11
  store float %t.1037, float addrspace(1)* %t.1065, align 4, !dbg !11
  br label %guard.skip.1058, !dbg !11
guard.skip.1058:
  br label %choose.end.934, !dbg !11
choose.end.934:
  %t.1066 = add i64 8, 7, !dbg !11
  %t.1067 = add i64 %t.534, 7, !dbg !11
  %t.1068 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1069 = zext i32 %t.1068 to i64, !dbg !11
  %t.1070 = mul i64 %t.1069, 64, !dbg !11
  %t.1071 = add i64 %t.1070, 8, !dbg !11
  %t.1072 = icmp ult i64 %t.1071, %out_n0, !dbg !11
  %t.1073 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1074 = zext i32 %t.1073 to i64, !dbg !11
  %t.1075 = mul i64 %t.1074, 64, !dbg !11
  %t.1076 = add i64 %t.1075, %t.534, !dbg !11
  %t.1077 = icmp ult i64 %t.1076, %out_n1, !dbg !11
  %t.1078 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1079 = zext i32 %t.1078 to i64, !dbg !11
  %t.1080 = mul i64 %t.1079, 64, !dbg !11
  %t.1081 = add i64 %t.1080, %t.1066, !dbg !11
  %t.1082 = icmp ult i64 %t.1081, %out_n0, !dbg !11
  %t.1083 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1084 = zext i32 %t.1083 to i64, !dbg !11
  %t.1085 = mul i64 %t.1084, 64, !dbg !11
  %t.1086 = add i64 %t.1085, %t.1067, !dbg !11
  %t.1087 = icmp ult i64 %t.1086, %out_n1, !dbg !11
  %t.1088 = icmp sle i64 %t.516, 8, !dbg !11
  %t.1089 = icmp slt i64 8, %t.517, !dbg !11
  %t.1090 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.1091 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.1092 = and i1 %t.1088, %t.1089, !dbg !11
  %t.1093 = and i1 %t.1092, %t.1090, !dbg !11
  %t.1094 = and i1 %t.1093, %t.1091, !dbg !11
  %t.1095 = icmp sle i64 %t.516, %t.1066, !dbg !11
  %t.1096 = icmp slt i64 %t.1066, %t.517, !dbg !11
  %t.1097 = icmp sle i64 %t.518, %t.1067, !dbg !11
  %t.1098 = icmp slt i64 %t.1067, %t.519, !dbg !11
  %t.1099 = and i1 %t.1095, %t.1096, !dbg !11
  %t.1100 = and i1 %t.1099, %t.1097, !dbg !11
  %t.1101 = and i1 %t.1100, %t.1098, !dbg !11
  %t.1102 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1103 = and i1 %t.1072, %t.1077, !dbg !11
  %t.1104 = and i1 %t.1103, %t.1082, !dbg !11
  %t.1105 = and i1 %t.1104, %t.1087, !dbg !11
  %t.1106 = and i1 %t.1105, %t.1094, !dbg !11
  %t.1107 = and i1 %t.1106, %t.1101, !dbg !11
  %t.1108 = and i1 %t.1107, %t.1102, !dbg !11
  br i1 %t.1108, label %choose.taken.1109, label %choose.missed.1110, !dbg !11
choose.taken.1109:
  %t.1112 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1113 = zext i32 %t.1112 to i64, !dbg !11
  %t.1114 = mul i64 %t.1113, 64, !dbg !11
  %t.1115 = add i64 %t.1114, 8, !dbg !11
  %t.1116 = icmp ult i64 %t.1115, %out_n0, !dbg !11
  %t.1117 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1118 = zext i32 %t.1117 to i64, !dbg !11
  %t.1119 = mul i64 %t.1118, 64, !dbg !11
  %t.1120 = add i64 %t.1119, %t.534, !dbg !11
  %t.1121 = icmp ult i64 %t.1120, %out_n1, !dbg !11
  %t.1122 = mul i64 %t.1115, %out_s0, !dbg !11
  %t.1123 = add i64 %out_off, %t.1122, !dbg !11
  %t.1124 = mul i64 %t.1120, %out_s1, !dbg !11
  %t.1125 = add i64 %t.1123, %t.1124, !dbg !11
  %t.1126 = mul i64 %t.1125, 4, !dbg !11
  %t.1127 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1126, !dbg !11
  %t.1128 = bitcast i8 addrspace(1)* %t.1127 to float addrspace(1)*, !dbg !11
  %t.1129 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !11
  %t.1130 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1131 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1129, float addrspace(1)* %t.1128, <2 x i64> %t.1130, <2 x i64> %t.1131, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1111, !dbg !11
choose.missed.1110:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1132 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !11
  %t.1133 = mul i64 %t.515, 32, !dbg !11
  %t.1134 = mul i64 0, 4, !dbg !11
  %t.1135 = add i64 %t.1133, %t.1134, !dbg !11
  %t.1136 = lshr i64 %t.1135, 2, !dbg !11
  %t.1137 = and i64 %t.1135, 3, !dbg !11
  %t.1138 = shl i64 %t.1136, 2, !dbg !11
  %t.1139 = add i64 %t.1138, %t.1137, !dbg !11
  %t.1140 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1139, !dbg !11
  %t.1141 = bitcast i8 addrspace(3)* %t.1140 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1132, float addrspace(3)* %t.1141, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1142 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1143 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1144 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1145 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1146 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1147 = mul i32 %t.1143, %t.1145, !dbg !11
  %t.1148 = mul i32 %t.1144, %t.1145, !dbg !11
  %t.1149 = mul i32 %t.1148, %t.1146, !dbg !11
  %t.1150 = add i32 %t.1142, %t.1147, !dbg !11
  %t.1151 = add i32 %t.1150, %t.1149, !dbg !11
  %t.1152 = zext i32 %t.1151 to i64, !dbg !11
  %t.1153 = and i64 %t.1152, 31, !dbg !11
  %t.1154 = lshr i64 %t.1152, 5, !dbg !11
  %t.1155 = add i64 %t.1153, 0, !dbg !11
  %t.1156 = lshr i64 %t.1155, 3, !dbg !11
  %t.1157 = and i64 %t.1155, 7, !dbg !11
  %t.1158 = add i64 %t.515, %t.1156, !dbg !11
  %t.1159 = mul i64 %t.1158, 32, !dbg !11
  %t.1160 = mul i64 %t.1157, 4, !dbg !11
  %t.1161 = add i64 %t.1159, %t.1160, !dbg !11
  %t.1162 = lshr i64 %t.1161, 2, !dbg !11
  %t.1163 = and i64 %t.1161, 3, !dbg !11
  %t.1164 = shl i64 %t.1162, 2, !dbg !11
  %t.1165 = add i64 %t.1164, %t.1163, !dbg !11
  %t.1166 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1165, !dbg !11
  %t.1167 = bitcast i8 addrspace(3)* %t.1166 to float addrspace(3)*, !dbg !11
  %t.1168 = add i64 8, %t.1156, !dbg !11
  %t.1169 = add i64 %t.534, %t.1157, !dbg !11
  %t.1170 = load float, float addrspace(3)* %t.1167, align 4, !dbg !11
  %t.1171 = icmp sle i64 %t.516, %t.1168, !dbg !11
  %t.1172 = icmp slt i64 %t.1168, %t.517, !dbg !11
  %t.1173 = icmp sle i64 %t.518, %t.1169, !dbg !11
  %t.1174 = icmp slt i64 %t.1169, %t.519, !dbg !11
  %t.1175 = and i1 %t.1171, %t.1172, !dbg !11
  %t.1176 = and i1 %t.1175, %t.1173, !dbg !11
  %t.1177 = and i1 %t.1176, %t.1174, !dbg !11
  %t.1178 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1179 = zext i32 %t.1178 to i64, !dbg !11
  %t.1180 = mul i64 %t.1179, 64, !dbg !11
  %t.1181 = add i64 %t.1180, %t.1168, !dbg !11
  %t.1182 = icmp ult i64 %t.1181, %out_n0, !dbg !11
  %t.1183 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1184 = zext i32 %t.1183 to i64, !dbg !11
  %t.1185 = mul i64 %t.1184, 64, !dbg !11
  %t.1186 = add i64 %t.1185, %t.1169, !dbg !11
  %t.1187 = icmp ult i64 %t.1186, %out_n1, !dbg !11
  %t.1188 = and i1 %t.1177, %t.1182, !dbg !11
  %t.1189 = and i1 %t.1188, %t.1187, !dbg !11
  br i1 %t.1189, label %guard.taken.1190, label %guard.skip.1191, !dbg !11
guard.taken.1190:
  %t.1192 = mul i64 %t.1181, %out_s0, !dbg !11
  %t.1193 = add i64 %out_off, %t.1192, !dbg !11
  %t.1194 = mul i64 %t.1186, %out_s1, !dbg !11
  %t.1195 = add i64 %t.1193, %t.1194, !dbg !11
  %t.1196 = mul i64 %t.1195, 4, !dbg !11
  %t.1197 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1196, !dbg !11
  %t.1198 = bitcast i8 addrspace(1)* %t.1197 to float addrspace(1)*, !dbg !11
  store float %t.1170, float addrspace(1)* %t.1198, align 4, !dbg !11
  br label %guard.skip.1191, !dbg !11
guard.skip.1191:
  %t.1199 = add i64 %t.1153, 32, !dbg !11
  %t.1200 = lshr i64 %t.1199, 3, !dbg !11
  %t.1201 = and i64 %t.1199, 7, !dbg !11
  %t.1202 = add i64 %t.515, %t.1200, !dbg !11
  %t.1203 = mul i64 %t.1202, 32, !dbg !11
  %t.1204 = mul i64 %t.1201, 4, !dbg !11
  %t.1205 = add i64 %t.1203, %t.1204, !dbg !11
  %t.1206 = lshr i64 %t.1205, 2, !dbg !11
  %t.1207 = and i64 %t.1205, 3, !dbg !11
  %t.1208 = shl i64 %t.1206, 2, !dbg !11
  %t.1209 = add i64 %t.1208, %t.1207, !dbg !11
  %t.1210 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1209, !dbg !11
  %t.1211 = bitcast i8 addrspace(3)* %t.1210 to float addrspace(3)*, !dbg !11
  %t.1212 = add i64 8, %t.1200, !dbg !11
  %t.1213 = add i64 %t.534, %t.1201, !dbg !11
  %t.1214 = load float, float addrspace(3)* %t.1211, align 4, !dbg !11
  %t.1215 = icmp sle i64 %t.516, %t.1212, !dbg !11
  %t.1216 = icmp slt i64 %t.1212, %t.517, !dbg !11
  %t.1217 = icmp sle i64 %t.518, %t.1213, !dbg !11
  %t.1218 = icmp slt i64 %t.1213, %t.519, !dbg !11
  %t.1219 = and i1 %t.1215, %t.1216, !dbg !11
  %t.1220 = and i1 %t.1219, %t.1217, !dbg !11
  %t.1221 = and i1 %t.1220, %t.1218, !dbg !11
  %t.1222 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1223 = zext i32 %t.1222 to i64, !dbg !11
  %t.1224 = mul i64 %t.1223, 64, !dbg !11
  %t.1225 = add i64 %t.1224, %t.1212, !dbg !11
  %t.1226 = icmp ult i64 %t.1225, %out_n0, !dbg !11
  %t.1227 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1228 = zext i32 %t.1227 to i64, !dbg !11
  %t.1229 = mul i64 %t.1228, 64, !dbg !11
  %t.1230 = add i64 %t.1229, %t.1213, !dbg !11
  %t.1231 = icmp ult i64 %t.1230, %out_n1, !dbg !11
  %t.1232 = and i1 %t.1221, %t.1226, !dbg !11
  %t.1233 = and i1 %t.1232, %t.1231, !dbg !11
  br i1 %t.1233, label %guard.taken.1234, label %guard.skip.1235, !dbg !11
guard.taken.1234:
  %t.1236 = mul i64 %t.1225, %out_s0, !dbg !11
  %t.1237 = add i64 %out_off, %t.1236, !dbg !11
  %t.1238 = mul i64 %t.1230, %out_s1, !dbg !11
  %t.1239 = add i64 %t.1237, %t.1238, !dbg !11
  %t.1240 = mul i64 %t.1239, 4, !dbg !11
  %t.1241 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1240, !dbg !11
  %t.1242 = bitcast i8 addrspace(1)* %t.1241 to float addrspace(1)*, !dbg !11
  store float %t.1214, float addrspace(1)* %t.1242, align 4, !dbg !11
  br label %guard.skip.1235, !dbg !11
guard.skip.1235:
  br label %choose.end.1111, !dbg !11
choose.end.1111:
  %t.1243 = add i64 16, 7, !dbg !11
  %t.1244 = add i64 %t.533, 7, !dbg !11
  %t.1245 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1246 = zext i32 %t.1245 to i64, !dbg !11
  %t.1247 = mul i64 %t.1246, 64, !dbg !11
  %t.1248 = add i64 %t.1247, 16, !dbg !11
  %t.1249 = icmp ult i64 %t.1248, %out_n0, !dbg !11
  %t.1250 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1251 = zext i32 %t.1250 to i64, !dbg !11
  %t.1252 = mul i64 %t.1251, 64, !dbg !11
  %t.1253 = add i64 %t.1252, %t.533, !dbg !11
  %t.1254 = icmp ult i64 %t.1253, %out_n1, !dbg !11
  %t.1255 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1256 = zext i32 %t.1255 to i64, !dbg !11
  %t.1257 = mul i64 %t.1256, 64, !dbg !11
  %t.1258 = add i64 %t.1257, %t.1243, !dbg !11
  %t.1259 = icmp ult i64 %t.1258, %out_n0, !dbg !11
  %t.1260 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1261 = zext i32 %t.1260 to i64, !dbg !11
  %t.1262 = mul i64 %t.1261, 64, !dbg !11
  %t.1263 = add i64 %t.1262, %t.1244, !dbg !11
  %t.1264 = icmp ult i64 %t.1263, %out_n1, !dbg !11
  %t.1265 = icmp sle i64 %t.516, 16, !dbg !11
  %t.1266 = icmp slt i64 16, %t.517, !dbg !11
  %t.1267 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.1268 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.1269 = and i1 %t.1265, %t.1266, !dbg !11
  %t.1270 = and i1 %t.1269, %t.1267, !dbg !11
  %t.1271 = and i1 %t.1270, %t.1268, !dbg !11
  %t.1272 = icmp sle i64 %t.516, %t.1243, !dbg !11
  %t.1273 = icmp slt i64 %t.1243, %t.517, !dbg !11
  %t.1274 = icmp sle i64 %t.518, %t.1244, !dbg !11
  %t.1275 = icmp slt i64 %t.1244, %t.519, !dbg !11
  %t.1276 = and i1 %t.1272, %t.1273, !dbg !11
  %t.1277 = and i1 %t.1276, %t.1274, !dbg !11
  %t.1278 = and i1 %t.1277, %t.1275, !dbg !11
  %t.1279 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1280 = and i1 %t.1249, %t.1254, !dbg !11
  %t.1281 = and i1 %t.1280, %t.1259, !dbg !11
  %t.1282 = and i1 %t.1281, %t.1264, !dbg !11
  %t.1283 = and i1 %t.1282, %t.1271, !dbg !11
  %t.1284 = and i1 %t.1283, %t.1278, !dbg !11
  %t.1285 = and i1 %t.1284, %t.1279, !dbg !11
  br i1 %t.1285, label %choose.taken.1286, label %choose.missed.1287, !dbg !11
choose.taken.1286:
  %t.1289 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1290 = zext i32 %t.1289 to i64, !dbg !11
  %t.1291 = mul i64 %t.1290, 64, !dbg !11
  %t.1292 = add i64 %t.1291, 16, !dbg !11
  %t.1293 = icmp ult i64 %t.1292, %out_n0, !dbg !11
  %t.1294 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1295 = zext i32 %t.1294 to i64, !dbg !11
  %t.1296 = mul i64 %t.1295, 64, !dbg !11
  %t.1297 = add i64 %t.1296, %t.533, !dbg !11
  %t.1298 = icmp ult i64 %t.1297, %out_n1, !dbg !11
  %t.1299 = mul i64 %t.1292, %out_s0, !dbg !11
  %t.1300 = add i64 %out_off, %t.1299, !dbg !11
  %t.1301 = mul i64 %t.1297, %out_s1, !dbg !11
  %t.1302 = add i64 %t.1300, %t.1301, !dbg !11
  %t.1303 = mul i64 %t.1302, 4, !dbg !11
  %t.1304 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1303, !dbg !11
  %t.1305 = bitcast i8 addrspace(1)* %t.1304 to float addrspace(1)*, !dbg !11
  %t.1306 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !11
  %t.1307 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1308 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1306, float addrspace(1)* %t.1305, <2 x i64> %t.1307, <2 x i64> %t.1308, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1288, !dbg !11
choose.missed.1287:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1309 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !11
  %t.1310 = mul i64 %t.515, 32, !dbg !11
  %t.1311 = mul i64 0, 4, !dbg !11
  %t.1312 = add i64 %t.1310, %t.1311, !dbg !11
  %t.1313 = lshr i64 %t.1312, 2, !dbg !11
  %t.1314 = and i64 %t.1312, 3, !dbg !11
  %t.1315 = shl i64 %t.1313, 2, !dbg !11
  %t.1316 = add i64 %t.1315, %t.1314, !dbg !11
  %t.1317 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1316, !dbg !11
  %t.1318 = bitcast i8 addrspace(3)* %t.1317 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1309, float addrspace(3)* %t.1318, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1319 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1320 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1321 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1322 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1323 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1324 = mul i32 %t.1320, %t.1322, !dbg !11
  %t.1325 = mul i32 %t.1321, %t.1322, !dbg !11
  %t.1326 = mul i32 %t.1325, %t.1323, !dbg !11
  %t.1327 = add i32 %t.1319, %t.1324, !dbg !11
  %t.1328 = add i32 %t.1327, %t.1326, !dbg !11
  %t.1329 = zext i32 %t.1328 to i64, !dbg !11
  %t.1330 = and i64 %t.1329, 31, !dbg !11
  %t.1331 = lshr i64 %t.1329, 5, !dbg !11
  %t.1332 = add i64 %t.1330, 0, !dbg !11
  %t.1333 = lshr i64 %t.1332, 3, !dbg !11
  %t.1334 = and i64 %t.1332, 7, !dbg !11
  %t.1335 = add i64 %t.515, %t.1333, !dbg !11
  %t.1336 = mul i64 %t.1335, 32, !dbg !11
  %t.1337 = mul i64 %t.1334, 4, !dbg !11
  %t.1338 = add i64 %t.1336, %t.1337, !dbg !11
  %t.1339 = lshr i64 %t.1338, 2, !dbg !11
  %t.1340 = and i64 %t.1338, 3, !dbg !11
  %t.1341 = shl i64 %t.1339, 2, !dbg !11
  %t.1342 = add i64 %t.1341, %t.1340, !dbg !11
  %t.1343 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1342, !dbg !11
  %t.1344 = bitcast i8 addrspace(3)* %t.1343 to float addrspace(3)*, !dbg !11
  %t.1345 = add i64 16, %t.1333, !dbg !11
  %t.1346 = add i64 %t.533, %t.1334, !dbg !11
  %t.1347 = load float, float addrspace(3)* %t.1344, align 4, !dbg !11
  %t.1348 = icmp sle i64 %t.516, %t.1345, !dbg !11
  %t.1349 = icmp slt i64 %t.1345, %t.517, !dbg !11
  %t.1350 = icmp sle i64 %t.518, %t.1346, !dbg !11
  %t.1351 = icmp slt i64 %t.1346, %t.519, !dbg !11
  %t.1352 = and i1 %t.1348, %t.1349, !dbg !11
  %t.1353 = and i1 %t.1352, %t.1350, !dbg !11
  %t.1354 = and i1 %t.1353, %t.1351, !dbg !11
  %t.1355 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1356 = zext i32 %t.1355 to i64, !dbg !11
  %t.1357 = mul i64 %t.1356, 64, !dbg !11
  %t.1358 = add i64 %t.1357, %t.1345, !dbg !11
  %t.1359 = icmp ult i64 %t.1358, %out_n0, !dbg !11
  %t.1360 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1361 = zext i32 %t.1360 to i64, !dbg !11
  %t.1362 = mul i64 %t.1361, 64, !dbg !11
  %t.1363 = add i64 %t.1362, %t.1346, !dbg !11
  %t.1364 = icmp ult i64 %t.1363, %out_n1, !dbg !11
  %t.1365 = and i1 %t.1354, %t.1359, !dbg !11
  %t.1366 = and i1 %t.1365, %t.1364, !dbg !11
  br i1 %t.1366, label %guard.taken.1367, label %guard.skip.1368, !dbg !11
guard.taken.1367:
  %t.1369 = mul i64 %t.1358, %out_s0, !dbg !11
  %t.1370 = add i64 %out_off, %t.1369, !dbg !11
  %t.1371 = mul i64 %t.1363, %out_s1, !dbg !11
  %t.1372 = add i64 %t.1370, %t.1371, !dbg !11
  %t.1373 = mul i64 %t.1372, 4, !dbg !11
  %t.1374 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1373, !dbg !11
  %t.1375 = bitcast i8 addrspace(1)* %t.1374 to float addrspace(1)*, !dbg !11
  store float %t.1347, float addrspace(1)* %t.1375, align 4, !dbg !11
  br label %guard.skip.1368, !dbg !11
guard.skip.1368:
  %t.1376 = add i64 %t.1330, 32, !dbg !11
  %t.1377 = lshr i64 %t.1376, 3, !dbg !11
  %t.1378 = and i64 %t.1376, 7, !dbg !11
  %t.1379 = add i64 %t.515, %t.1377, !dbg !11
  %t.1380 = mul i64 %t.1379, 32, !dbg !11
  %t.1381 = mul i64 %t.1378, 4, !dbg !11
  %t.1382 = add i64 %t.1380, %t.1381, !dbg !11
  %t.1383 = lshr i64 %t.1382, 2, !dbg !11
  %t.1384 = and i64 %t.1382, 3, !dbg !11
  %t.1385 = shl i64 %t.1383, 2, !dbg !11
  %t.1386 = add i64 %t.1385, %t.1384, !dbg !11
  %t.1387 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1386, !dbg !11
  %t.1388 = bitcast i8 addrspace(3)* %t.1387 to float addrspace(3)*, !dbg !11
  %t.1389 = add i64 16, %t.1377, !dbg !11
  %t.1390 = add i64 %t.533, %t.1378, !dbg !11
  %t.1391 = load float, float addrspace(3)* %t.1388, align 4, !dbg !11
  %t.1392 = icmp sle i64 %t.516, %t.1389, !dbg !11
  %t.1393 = icmp slt i64 %t.1389, %t.517, !dbg !11
  %t.1394 = icmp sle i64 %t.518, %t.1390, !dbg !11
  %t.1395 = icmp slt i64 %t.1390, %t.519, !dbg !11
  %t.1396 = and i1 %t.1392, %t.1393, !dbg !11
  %t.1397 = and i1 %t.1396, %t.1394, !dbg !11
  %t.1398 = and i1 %t.1397, %t.1395, !dbg !11
  %t.1399 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1400 = zext i32 %t.1399 to i64, !dbg !11
  %t.1401 = mul i64 %t.1400, 64, !dbg !11
  %t.1402 = add i64 %t.1401, %t.1389, !dbg !11
  %t.1403 = icmp ult i64 %t.1402, %out_n0, !dbg !11
  %t.1404 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1405 = zext i32 %t.1404 to i64, !dbg !11
  %t.1406 = mul i64 %t.1405, 64, !dbg !11
  %t.1407 = add i64 %t.1406, %t.1390, !dbg !11
  %t.1408 = icmp ult i64 %t.1407, %out_n1, !dbg !11
  %t.1409 = and i1 %t.1398, %t.1403, !dbg !11
  %t.1410 = and i1 %t.1409, %t.1408, !dbg !11
  br i1 %t.1410, label %guard.taken.1411, label %guard.skip.1412, !dbg !11
guard.taken.1411:
  %t.1413 = mul i64 %t.1402, %out_s0, !dbg !11
  %t.1414 = add i64 %out_off, %t.1413, !dbg !11
  %t.1415 = mul i64 %t.1407, %out_s1, !dbg !11
  %t.1416 = add i64 %t.1414, %t.1415, !dbg !11
  %t.1417 = mul i64 %t.1416, 4, !dbg !11
  %t.1418 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1417, !dbg !11
  %t.1419 = bitcast i8 addrspace(1)* %t.1418 to float addrspace(1)*, !dbg !11
  store float %t.1391, float addrspace(1)* %t.1419, align 4, !dbg !11
  br label %guard.skip.1412, !dbg !11
guard.skip.1412:
  br label %choose.end.1288, !dbg !11
choose.end.1288:
  %t.1420 = add i64 24, 7, !dbg !11
  %t.1421 = add i64 %t.533, 7, !dbg !11
  %t.1422 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1423 = zext i32 %t.1422 to i64, !dbg !11
  %t.1424 = mul i64 %t.1423, 64, !dbg !11
  %t.1425 = add i64 %t.1424, 24, !dbg !11
  %t.1426 = icmp ult i64 %t.1425, %out_n0, !dbg !11
  %t.1427 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1428 = zext i32 %t.1427 to i64, !dbg !11
  %t.1429 = mul i64 %t.1428, 64, !dbg !11
  %t.1430 = add i64 %t.1429, %t.533, !dbg !11
  %t.1431 = icmp ult i64 %t.1430, %out_n1, !dbg !11
  %t.1432 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1433 = zext i32 %t.1432 to i64, !dbg !11
  %t.1434 = mul i64 %t.1433, 64, !dbg !11
  %t.1435 = add i64 %t.1434, %t.1420, !dbg !11
  %t.1436 = icmp ult i64 %t.1435, %out_n0, !dbg !11
  %t.1437 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1438 = zext i32 %t.1437 to i64, !dbg !11
  %t.1439 = mul i64 %t.1438, 64, !dbg !11
  %t.1440 = add i64 %t.1439, %t.1421, !dbg !11
  %t.1441 = icmp ult i64 %t.1440, %out_n1, !dbg !11
  %t.1442 = icmp sle i64 %t.516, 24, !dbg !11
  %t.1443 = icmp slt i64 24, %t.517, !dbg !11
  %t.1444 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.1445 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.1446 = and i1 %t.1442, %t.1443, !dbg !11
  %t.1447 = and i1 %t.1446, %t.1444, !dbg !11
  %t.1448 = and i1 %t.1447, %t.1445, !dbg !11
  %t.1449 = icmp sle i64 %t.516, %t.1420, !dbg !11
  %t.1450 = icmp slt i64 %t.1420, %t.517, !dbg !11
  %t.1451 = icmp sle i64 %t.518, %t.1421, !dbg !11
  %t.1452 = icmp slt i64 %t.1421, %t.519, !dbg !11
  %t.1453 = and i1 %t.1449, %t.1450, !dbg !11
  %t.1454 = and i1 %t.1453, %t.1451, !dbg !11
  %t.1455 = and i1 %t.1454, %t.1452, !dbg !11
  %t.1456 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1457 = and i1 %t.1426, %t.1431, !dbg !11
  %t.1458 = and i1 %t.1457, %t.1436, !dbg !11
  %t.1459 = and i1 %t.1458, %t.1441, !dbg !11
  %t.1460 = and i1 %t.1459, %t.1448, !dbg !11
  %t.1461 = and i1 %t.1460, %t.1455, !dbg !11
  %t.1462 = and i1 %t.1461, %t.1456, !dbg !11
  br i1 %t.1462, label %choose.taken.1463, label %choose.missed.1464, !dbg !11
choose.taken.1463:
  %t.1466 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1467 = zext i32 %t.1466 to i64, !dbg !11
  %t.1468 = mul i64 %t.1467, 64, !dbg !11
  %t.1469 = add i64 %t.1468, 24, !dbg !11
  %t.1470 = icmp ult i64 %t.1469, %out_n0, !dbg !11
  %t.1471 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1472 = zext i32 %t.1471 to i64, !dbg !11
  %t.1473 = mul i64 %t.1472, 64, !dbg !11
  %t.1474 = add i64 %t.1473, %t.533, !dbg !11
  %t.1475 = icmp ult i64 %t.1474, %out_n1, !dbg !11
  %t.1476 = mul i64 %t.1469, %out_s0, !dbg !11
  %t.1477 = add i64 %out_off, %t.1476, !dbg !11
  %t.1478 = mul i64 %t.1474, %out_s1, !dbg !11
  %t.1479 = add i64 %t.1477, %t.1478, !dbg !11
  %t.1480 = mul i64 %t.1479, 4, !dbg !11
  %t.1481 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1480, !dbg !11
  %t.1482 = bitcast i8 addrspace(1)* %t.1481 to float addrspace(1)*, !dbg !11
  %t.1483 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !11
  %t.1484 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1485 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1483, float addrspace(1)* %t.1482, <2 x i64> %t.1484, <2 x i64> %t.1485, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1465, !dbg !11
choose.missed.1464:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1486 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !11
  %t.1487 = mul i64 %t.515, 32, !dbg !11
  %t.1488 = mul i64 0, 4, !dbg !11
  %t.1489 = add i64 %t.1487, %t.1488, !dbg !11
  %t.1490 = lshr i64 %t.1489, 2, !dbg !11
  %t.1491 = and i64 %t.1489, 3, !dbg !11
  %t.1492 = shl i64 %t.1490, 2, !dbg !11
  %t.1493 = add i64 %t.1492, %t.1491, !dbg !11
  %t.1494 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1493, !dbg !11
  %t.1495 = bitcast i8 addrspace(3)* %t.1494 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1486, float addrspace(3)* %t.1495, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1496 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1497 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1498 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1499 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1500 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1501 = mul i32 %t.1497, %t.1499, !dbg !11
  %t.1502 = mul i32 %t.1498, %t.1499, !dbg !11
  %t.1503 = mul i32 %t.1502, %t.1500, !dbg !11
  %t.1504 = add i32 %t.1496, %t.1501, !dbg !11
  %t.1505 = add i32 %t.1504, %t.1503, !dbg !11
  %t.1506 = zext i32 %t.1505 to i64, !dbg !11
  %t.1507 = and i64 %t.1506, 31, !dbg !11
  %t.1508 = lshr i64 %t.1506, 5, !dbg !11
  %t.1509 = add i64 %t.1507, 0, !dbg !11
  %t.1510 = lshr i64 %t.1509, 3, !dbg !11
  %t.1511 = and i64 %t.1509, 7, !dbg !11
  %t.1512 = add i64 %t.515, %t.1510, !dbg !11
  %t.1513 = mul i64 %t.1512, 32, !dbg !11
  %t.1514 = mul i64 %t.1511, 4, !dbg !11
  %t.1515 = add i64 %t.1513, %t.1514, !dbg !11
  %t.1516 = lshr i64 %t.1515, 2, !dbg !11
  %t.1517 = and i64 %t.1515, 3, !dbg !11
  %t.1518 = shl i64 %t.1516, 2, !dbg !11
  %t.1519 = add i64 %t.1518, %t.1517, !dbg !11
  %t.1520 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1519, !dbg !11
  %t.1521 = bitcast i8 addrspace(3)* %t.1520 to float addrspace(3)*, !dbg !11
  %t.1522 = add i64 24, %t.1510, !dbg !11
  %t.1523 = add i64 %t.533, %t.1511, !dbg !11
  %t.1524 = load float, float addrspace(3)* %t.1521, align 4, !dbg !11
  %t.1525 = icmp sle i64 %t.516, %t.1522, !dbg !11
  %t.1526 = icmp slt i64 %t.1522, %t.517, !dbg !11
  %t.1527 = icmp sle i64 %t.518, %t.1523, !dbg !11
  %t.1528 = icmp slt i64 %t.1523, %t.519, !dbg !11
  %t.1529 = and i1 %t.1525, %t.1526, !dbg !11
  %t.1530 = and i1 %t.1529, %t.1527, !dbg !11
  %t.1531 = and i1 %t.1530, %t.1528, !dbg !11
  %t.1532 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1533 = zext i32 %t.1532 to i64, !dbg !11
  %t.1534 = mul i64 %t.1533, 64, !dbg !11
  %t.1535 = add i64 %t.1534, %t.1522, !dbg !11
  %t.1536 = icmp ult i64 %t.1535, %out_n0, !dbg !11
  %t.1537 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1538 = zext i32 %t.1537 to i64, !dbg !11
  %t.1539 = mul i64 %t.1538, 64, !dbg !11
  %t.1540 = add i64 %t.1539, %t.1523, !dbg !11
  %t.1541 = icmp ult i64 %t.1540, %out_n1, !dbg !11
  %t.1542 = and i1 %t.1531, %t.1536, !dbg !11
  %t.1543 = and i1 %t.1542, %t.1541, !dbg !11
  br i1 %t.1543, label %guard.taken.1544, label %guard.skip.1545, !dbg !11
guard.taken.1544:
  %t.1546 = mul i64 %t.1535, %out_s0, !dbg !11
  %t.1547 = add i64 %out_off, %t.1546, !dbg !11
  %t.1548 = mul i64 %t.1540, %out_s1, !dbg !11
  %t.1549 = add i64 %t.1547, %t.1548, !dbg !11
  %t.1550 = mul i64 %t.1549, 4, !dbg !11
  %t.1551 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1550, !dbg !11
  %t.1552 = bitcast i8 addrspace(1)* %t.1551 to float addrspace(1)*, !dbg !11
  store float %t.1524, float addrspace(1)* %t.1552, align 4, !dbg !11
  br label %guard.skip.1545, !dbg !11
guard.skip.1545:
  %t.1553 = add i64 %t.1507, 32, !dbg !11
  %t.1554 = lshr i64 %t.1553, 3, !dbg !11
  %t.1555 = and i64 %t.1553, 7, !dbg !11
  %t.1556 = add i64 %t.515, %t.1554, !dbg !11
  %t.1557 = mul i64 %t.1556, 32, !dbg !11
  %t.1558 = mul i64 %t.1555, 4, !dbg !11
  %t.1559 = add i64 %t.1557, %t.1558, !dbg !11
  %t.1560 = lshr i64 %t.1559, 2, !dbg !11
  %t.1561 = and i64 %t.1559, 3, !dbg !11
  %t.1562 = shl i64 %t.1560, 2, !dbg !11
  %t.1563 = add i64 %t.1562, %t.1561, !dbg !11
  %t.1564 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1563, !dbg !11
  %t.1565 = bitcast i8 addrspace(3)* %t.1564 to float addrspace(3)*, !dbg !11
  %t.1566 = add i64 24, %t.1554, !dbg !11
  %t.1567 = add i64 %t.533, %t.1555, !dbg !11
  %t.1568 = load float, float addrspace(3)* %t.1565, align 4, !dbg !11
  %t.1569 = icmp sle i64 %t.516, %t.1566, !dbg !11
  %t.1570 = icmp slt i64 %t.1566, %t.517, !dbg !11
  %t.1571 = icmp sle i64 %t.518, %t.1567, !dbg !11
  %t.1572 = icmp slt i64 %t.1567, %t.519, !dbg !11
  %t.1573 = and i1 %t.1569, %t.1570, !dbg !11
  %t.1574 = and i1 %t.1573, %t.1571, !dbg !11
  %t.1575 = and i1 %t.1574, %t.1572, !dbg !11
  %t.1576 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1577 = zext i32 %t.1576 to i64, !dbg !11
  %t.1578 = mul i64 %t.1577, 64, !dbg !11
  %t.1579 = add i64 %t.1578, %t.1566, !dbg !11
  %t.1580 = icmp ult i64 %t.1579, %out_n0, !dbg !11
  %t.1581 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1582 = zext i32 %t.1581 to i64, !dbg !11
  %t.1583 = mul i64 %t.1582, 64, !dbg !11
  %t.1584 = add i64 %t.1583, %t.1567, !dbg !11
  %t.1585 = icmp ult i64 %t.1584, %out_n1, !dbg !11
  %t.1586 = and i1 %t.1575, %t.1580, !dbg !11
  %t.1587 = and i1 %t.1586, %t.1585, !dbg !11
  br i1 %t.1587, label %guard.taken.1588, label %guard.skip.1589, !dbg !11
guard.taken.1588:
  %t.1590 = mul i64 %t.1579, %out_s0, !dbg !11
  %t.1591 = add i64 %out_off, %t.1590, !dbg !11
  %t.1592 = mul i64 %t.1584, %out_s1, !dbg !11
  %t.1593 = add i64 %t.1591, %t.1592, !dbg !11
  %t.1594 = mul i64 %t.1593, 4, !dbg !11
  %t.1595 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1594, !dbg !11
  %t.1596 = bitcast i8 addrspace(1)* %t.1595 to float addrspace(1)*, !dbg !11
  store float %t.1568, float addrspace(1)* %t.1596, align 4, !dbg !11
  br label %guard.skip.1589, !dbg !11
guard.skip.1589:
  br label %choose.end.1465, !dbg !11
choose.end.1465:
  %t.1597 = add i64 16, 7, !dbg !11
  %t.1598 = add i64 %t.534, 7, !dbg !11
  %t.1599 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1600 = zext i32 %t.1599 to i64, !dbg !11
  %t.1601 = mul i64 %t.1600, 64, !dbg !11
  %t.1602 = add i64 %t.1601, 16, !dbg !11
  %t.1603 = icmp ult i64 %t.1602, %out_n0, !dbg !11
  %t.1604 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1605 = zext i32 %t.1604 to i64, !dbg !11
  %t.1606 = mul i64 %t.1605, 64, !dbg !11
  %t.1607 = add i64 %t.1606, %t.534, !dbg !11
  %t.1608 = icmp ult i64 %t.1607, %out_n1, !dbg !11
  %t.1609 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1610 = zext i32 %t.1609 to i64, !dbg !11
  %t.1611 = mul i64 %t.1610, 64, !dbg !11
  %t.1612 = add i64 %t.1611, %t.1597, !dbg !11
  %t.1613 = icmp ult i64 %t.1612, %out_n0, !dbg !11
  %t.1614 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1615 = zext i32 %t.1614 to i64, !dbg !11
  %t.1616 = mul i64 %t.1615, 64, !dbg !11
  %t.1617 = add i64 %t.1616, %t.1598, !dbg !11
  %t.1618 = icmp ult i64 %t.1617, %out_n1, !dbg !11
  %t.1619 = icmp sle i64 %t.516, 16, !dbg !11
  %t.1620 = icmp slt i64 16, %t.517, !dbg !11
  %t.1621 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.1622 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.1623 = and i1 %t.1619, %t.1620, !dbg !11
  %t.1624 = and i1 %t.1623, %t.1621, !dbg !11
  %t.1625 = and i1 %t.1624, %t.1622, !dbg !11
  %t.1626 = icmp sle i64 %t.516, %t.1597, !dbg !11
  %t.1627 = icmp slt i64 %t.1597, %t.517, !dbg !11
  %t.1628 = icmp sle i64 %t.518, %t.1598, !dbg !11
  %t.1629 = icmp slt i64 %t.1598, %t.519, !dbg !11
  %t.1630 = and i1 %t.1626, %t.1627, !dbg !11
  %t.1631 = and i1 %t.1630, %t.1628, !dbg !11
  %t.1632 = and i1 %t.1631, %t.1629, !dbg !11
  %t.1633 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1634 = and i1 %t.1603, %t.1608, !dbg !11
  %t.1635 = and i1 %t.1634, %t.1613, !dbg !11
  %t.1636 = and i1 %t.1635, %t.1618, !dbg !11
  %t.1637 = and i1 %t.1636, %t.1625, !dbg !11
  %t.1638 = and i1 %t.1637, %t.1632, !dbg !11
  %t.1639 = and i1 %t.1638, %t.1633, !dbg !11
  br i1 %t.1639, label %choose.taken.1640, label %choose.missed.1641, !dbg !11
choose.taken.1640:
  %t.1643 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1644 = zext i32 %t.1643 to i64, !dbg !11
  %t.1645 = mul i64 %t.1644, 64, !dbg !11
  %t.1646 = add i64 %t.1645, 16, !dbg !11
  %t.1647 = icmp ult i64 %t.1646, %out_n0, !dbg !11
  %t.1648 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1649 = zext i32 %t.1648 to i64, !dbg !11
  %t.1650 = mul i64 %t.1649, 64, !dbg !11
  %t.1651 = add i64 %t.1650, %t.534, !dbg !11
  %t.1652 = icmp ult i64 %t.1651, %out_n1, !dbg !11
  %t.1653 = mul i64 %t.1646, %out_s0, !dbg !11
  %t.1654 = add i64 %out_off, %t.1653, !dbg !11
  %t.1655 = mul i64 %t.1651, %out_s1, !dbg !11
  %t.1656 = add i64 %t.1654, %t.1655, !dbg !11
  %t.1657 = mul i64 %t.1656, 4, !dbg !11
  %t.1658 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1657, !dbg !11
  %t.1659 = bitcast i8 addrspace(1)* %t.1658 to float addrspace(1)*, !dbg !11
  %t.1660 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !11
  %t.1661 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1662 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1660, float addrspace(1)* %t.1659, <2 x i64> %t.1661, <2 x i64> %t.1662, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1642, !dbg !11
choose.missed.1641:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1663 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !11
  %t.1664 = mul i64 %t.515, 32, !dbg !11
  %t.1665 = mul i64 0, 4, !dbg !11
  %t.1666 = add i64 %t.1664, %t.1665, !dbg !11
  %t.1667 = lshr i64 %t.1666, 2, !dbg !11
  %t.1668 = and i64 %t.1666, 3, !dbg !11
  %t.1669 = shl i64 %t.1667, 2, !dbg !11
  %t.1670 = add i64 %t.1669, %t.1668, !dbg !11
  %t.1671 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1670, !dbg !11
  %t.1672 = bitcast i8 addrspace(3)* %t.1671 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1663, float addrspace(3)* %t.1672, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1673 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1674 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1675 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1676 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1677 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1678 = mul i32 %t.1674, %t.1676, !dbg !11
  %t.1679 = mul i32 %t.1675, %t.1676, !dbg !11
  %t.1680 = mul i32 %t.1679, %t.1677, !dbg !11
  %t.1681 = add i32 %t.1673, %t.1678, !dbg !11
  %t.1682 = add i32 %t.1681, %t.1680, !dbg !11
  %t.1683 = zext i32 %t.1682 to i64, !dbg !11
  %t.1684 = and i64 %t.1683, 31, !dbg !11
  %t.1685 = lshr i64 %t.1683, 5, !dbg !11
  %t.1686 = add i64 %t.1684, 0, !dbg !11
  %t.1687 = lshr i64 %t.1686, 3, !dbg !11
  %t.1688 = and i64 %t.1686, 7, !dbg !11
  %t.1689 = add i64 %t.515, %t.1687, !dbg !11
  %t.1690 = mul i64 %t.1689, 32, !dbg !11
  %t.1691 = mul i64 %t.1688, 4, !dbg !11
  %t.1692 = add i64 %t.1690, %t.1691, !dbg !11
  %t.1693 = lshr i64 %t.1692, 2, !dbg !11
  %t.1694 = and i64 %t.1692, 3, !dbg !11
  %t.1695 = shl i64 %t.1693, 2, !dbg !11
  %t.1696 = add i64 %t.1695, %t.1694, !dbg !11
  %t.1697 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1696, !dbg !11
  %t.1698 = bitcast i8 addrspace(3)* %t.1697 to float addrspace(3)*, !dbg !11
  %t.1699 = add i64 16, %t.1687, !dbg !11
  %t.1700 = add i64 %t.534, %t.1688, !dbg !11
  %t.1701 = load float, float addrspace(3)* %t.1698, align 4, !dbg !11
  %t.1702 = icmp sle i64 %t.516, %t.1699, !dbg !11
  %t.1703 = icmp slt i64 %t.1699, %t.517, !dbg !11
  %t.1704 = icmp sle i64 %t.518, %t.1700, !dbg !11
  %t.1705 = icmp slt i64 %t.1700, %t.519, !dbg !11
  %t.1706 = and i1 %t.1702, %t.1703, !dbg !11
  %t.1707 = and i1 %t.1706, %t.1704, !dbg !11
  %t.1708 = and i1 %t.1707, %t.1705, !dbg !11
  %t.1709 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1710 = zext i32 %t.1709 to i64, !dbg !11
  %t.1711 = mul i64 %t.1710, 64, !dbg !11
  %t.1712 = add i64 %t.1711, %t.1699, !dbg !11
  %t.1713 = icmp ult i64 %t.1712, %out_n0, !dbg !11
  %t.1714 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1715 = zext i32 %t.1714 to i64, !dbg !11
  %t.1716 = mul i64 %t.1715, 64, !dbg !11
  %t.1717 = add i64 %t.1716, %t.1700, !dbg !11
  %t.1718 = icmp ult i64 %t.1717, %out_n1, !dbg !11
  %t.1719 = and i1 %t.1708, %t.1713, !dbg !11
  %t.1720 = and i1 %t.1719, %t.1718, !dbg !11
  br i1 %t.1720, label %guard.taken.1721, label %guard.skip.1722, !dbg !11
guard.taken.1721:
  %t.1723 = mul i64 %t.1712, %out_s0, !dbg !11
  %t.1724 = add i64 %out_off, %t.1723, !dbg !11
  %t.1725 = mul i64 %t.1717, %out_s1, !dbg !11
  %t.1726 = add i64 %t.1724, %t.1725, !dbg !11
  %t.1727 = mul i64 %t.1726, 4, !dbg !11
  %t.1728 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1727, !dbg !11
  %t.1729 = bitcast i8 addrspace(1)* %t.1728 to float addrspace(1)*, !dbg !11
  store float %t.1701, float addrspace(1)* %t.1729, align 4, !dbg !11
  br label %guard.skip.1722, !dbg !11
guard.skip.1722:
  %t.1730 = add i64 %t.1684, 32, !dbg !11
  %t.1731 = lshr i64 %t.1730, 3, !dbg !11
  %t.1732 = and i64 %t.1730, 7, !dbg !11
  %t.1733 = add i64 %t.515, %t.1731, !dbg !11
  %t.1734 = mul i64 %t.1733, 32, !dbg !11
  %t.1735 = mul i64 %t.1732, 4, !dbg !11
  %t.1736 = add i64 %t.1734, %t.1735, !dbg !11
  %t.1737 = lshr i64 %t.1736, 2, !dbg !11
  %t.1738 = and i64 %t.1736, 3, !dbg !11
  %t.1739 = shl i64 %t.1737, 2, !dbg !11
  %t.1740 = add i64 %t.1739, %t.1738, !dbg !11
  %t.1741 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1740, !dbg !11
  %t.1742 = bitcast i8 addrspace(3)* %t.1741 to float addrspace(3)*, !dbg !11
  %t.1743 = add i64 16, %t.1731, !dbg !11
  %t.1744 = add i64 %t.534, %t.1732, !dbg !11
  %t.1745 = load float, float addrspace(3)* %t.1742, align 4, !dbg !11
  %t.1746 = icmp sle i64 %t.516, %t.1743, !dbg !11
  %t.1747 = icmp slt i64 %t.1743, %t.517, !dbg !11
  %t.1748 = icmp sle i64 %t.518, %t.1744, !dbg !11
  %t.1749 = icmp slt i64 %t.1744, %t.519, !dbg !11
  %t.1750 = and i1 %t.1746, %t.1747, !dbg !11
  %t.1751 = and i1 %t.1750, %t.1748, !dbg !11
  %t.1752 = and i1 %t.1751, %t.1749, !dbg !11
  %t.1753 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1754 = zext i32 %t.1753 to i64, !dbg !11
  %t.1755 = mul i64 %t.1754, 64, !dbg !11
  %t.1756 = add i64 %t.1755, %t.1743, !dbg !11
  %t.1757 = icmp ult i64 %t.1756, %out_n0, !dbg !11
  %t.1758 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1759 = zext i32 %t.1758 to i64, !dbg !11
  %t.1760 = mul i64 %t.1759, 64, !dbg !11
  %t.1761 = add i64 %t.1760, %t.1744, !dbg !11
  %t.1762 = icmp ult i64 %t.1761, %out_n1, !dbg !11
  %t.1763 = and i1 %t.1752, %t.1757, !dbg !11
  %t.1764 = and i1 %t.1763, %t.1762, !dbg !11
  br i1 %t.1764, label %guard.taken.1765, label %guard.skip.1766, !dbg !11
guard.taken.1765:
  %t.1767 = mul i64 %t.1756, %out_s0, !dbg !11
  %t.1768 = add i64 %out_off, %t.1767, !dbg !11
  %t.1769 = mul i64 %t.1761, %out_s1, !dbg !11
  %t.1770 = add i64 %t.1768, %t.1769, !dbg !11
  %t.1771 = mul i64 %t.1770, 4, !dbg !11
  %t.1772 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1771, !dbg !11
  %t.1773 = bitcast i8 addrspace(1)* %t.1772 to float addrspace(1)*, !dbg !11
  store float %t.1745, float addrspace(1)* %t.1773, align 4, !dbg !11
  br label %guard.skip.1766, !dbg !11
guard.skip.1766:
  br label %choose.end.1642, !dbg !11
choose.end.1642:
  %t.1774 = add i64 24, 7, !dbg !11
  %t.1775 = add i64 %t.534, 7, !dbg !11
  %t.1776 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1777 = zext i32 %t.1776 to i64, !dbg !11
  %t.1778 = mul i64 %t.1777, 64, !dbg !11
  %t.1779 = add i64 %t.1778, 24, !dbg !11
  %t.1780 = icmp ult i64 %t.1779, %out_n0, !dbg !11
  %t.1781 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1782 = zext i32 %t.1781 to i64, !dbg !11
  %t.1783 = mul i64 %t.1782, 64, !dbg !11
  %t.1784 = add i64 %t.1783, %t.534, !dbg !11
  %t.1785 = icmp ult i64 %t.1784, %out_n1, !dbg !11
  %t.1786 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1787 = zext i32 %t.1786 to i64, !dbg !11
  %t.1788 = mul i64 %t.1787, 64, !dbg !11
  %t.1789 = add i64 %t.1788, %t.1774, !dbg !11
  %t.1790 = icmp ult i64 %t.1789, %out_n0, !dbg !11
  %t.1791 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1792 = zext i32 %t.1791 to i64, !dbg !11
  %t.1793 = mul i64 %t.1792, 64, !dbg !11
  %t.1794 = add i64 %t.1793, %t.1775, !dbg !11
  %t.1795 = icmp ult i64 %t.1794, %out_n1, !dbg !11
  %t.1796 = icmp sle i64 %t.516, 24, !dbg !11
  %t.1797 = icmp slt i64 24, %t.517, !dbg !11
  %t.1798 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.1799 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.1800 = and i1 %t.1796, %t.1797, !dbg !11
  %t.1801 = and i1 %t.1800, %t.1798, !dbg !11
  %t.1802 = and i1 %t.1801, %t.1799, !dbg !11
  %t.1803 = icmp sle i64 %t.516, %t.1774, !dbg !11
  %t.1804 = icmp slt i64 %t.1774, %t.517, !dbg !11
  %t.1805 = icmp sle i64 %t.518, %t.1775, !dbg !11
  %t.1806 = icmp slt i64 %t.1775, %t.519, !dbg !11
  %t.1807 = and i1 %t.1803, %t.1804, !dbg !11
  %t.1808 = and i1 %t.1807, %t.1805, !dbg !11
  %t.1809 = and i1 %t.1808, %t.1806, !dbg !11
  %t.1810 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1811 = and i1 %t.1780, %t.1785, !dbg !11
  %t.1812 = and i1 %t.1811, %t.1790, !dbg !11
  %t.1813 = and i1 %t.1812, %t.1795, !dbg !11
  %t.1814 = and i1 %t.1813, %t.1802, !dbg !11
  %t.1815 = and i1 %t.1814, %t.1809, !dbg !11
  %t.1816 = and i1 %t.1815, %t.1810, !dbg !11
  br i1 %t.1816, label %choose.taken.1817, label %choose.missed.1818, !dbg !11
choose.taken.1817:
  %t.1820 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1821 = zext i32 %t.1820 to i64, !dbg !11
  %t.1822 = mul i64 %t.1821, 64, !dbg !11
  %t.1823 = add i64 %t.1822, 24, !dbg !11
  %t.1824 = icmp ult i64 %t.1823, %out_n0, !dbg !11
  %t.1825 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1826 = zext i32 %t.1825 to i64, !dbg !11
  %t.1827 = mul i64 %t.1826, 64, !dbg !11
  %t.1828 = add i64 %t.1827, %t.534, !dbg !11
  %t.1829 = icmp ult i64 %t.1828, %out_n1, !dbg !11
  %t.1830 = mul i64 %t.1823, %out_s0, !dbg !11
  %t.1831 = add i64 %out_off, %t.1830, !dbg !11
  %t.1832 = mul i64 %t.1828, %out_s1, !dbg !11
  %t.1833 = add i64 %t.1831, %t.1832, !dbg !11
  %t.1834 = mul i64 %t.1833, 4, !dbg !11
  %t.1835 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1834, !dbg !11
  %t.1836 = bitcast i8 addrspace(1)* %t.1835 to float addrspace(1)*, !dbg !11
  %t.1837 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !11
  %t.1838 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1839 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1837, float addrspace(1)* %t.1836, <2 x i64> %t.1838, <2 x i64> %t.1839, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1819, !dbg !11
choose.missed.1818:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1840 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !11
  %t.1841 = mul i64 %t.515, 32, !dbg !11
  %t.1842 = mul i64 0, 4, !dbg !11
  %t.1843 = add i64 %t.1841, %t.1842, !dbg !11
  %t.1844 = lshr i64 %t.1843, 2, !dbg !11
  %t.1845 = and i64 %t.1843, 3, !dbg !11
  %t.1846 = shl i64 %t.1844, 2, !dbg !11
  %t.1847 = add i64 %t.1846, %t.1845, !dbg !11
  %t.1848 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1847, !dbg !11
  %t.1849 = bitcast i8 addrspace(3)* %t.1848 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1840, float addrspace(3)* %t.1849, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1850 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1851 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1852 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1853 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1854 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1855 = mul i32 %t.1851, %t.1853, !dbg !11
  %t.1856 = mul i32 %t.1852, %t.1853, !dbg !11
  %t.1857 = mul i32 %t.1856, %t.1854, !dbg !11
  %t.1858 = add i32 %t.1850, %t.1855, !dbg !11
  %t.1859 = add i32 %t.1858, %t.1857, !dbg !11
  %t.1860 = zext i32 %t.1859 to i64, !dbg !11
  %t.1861 = and i64 %t.1860, 31, !dbg !11
  %t.1862 = lshr i64 %t.1860, 5, !dbg !11
  %t.1863 = add i64 %t.1861, 0, !dbg !11
  %t.1864 = lshr i64 %t.1863, 3, !dbg !11
  %t.1865 = and i64 %t.1863, 7, !dbg !11
  %t.1866 = add i64 %t.515, %t.1864, !dbg !11
  %t.1867 = mul i64 %t.1866, 32, !dbg !11
  %t.1868 = mul i64 %t.1865, 4, !dbg !11
  %t.1869 = add i64 %t.1867, %t.1868, !dbg !11
  %t.1870 = lshr i64 %t.1869, 2, !dbg !11
  %t.1871 = and i64 %t.1869, 3, !dbg !11
  %t.1872 = shl i64 %t.1870, 2, !dbg !11
  %t.1873 = add i64 %t.1872, %t.1871, !dbg !11
  %t.1874 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1873, !dbg !11
  %t.1875 = bitcast i8 addrspace(3)* %t.1874 to float addrspace(3)*, !dbg !11
  %t.1876 = add i64 24, %t.1864, !dbg !11
  %t.1877 = add i64 %t.534, %t.1865, !dbg !11
  %t.1878 = load float, float addrspace(3)* %t.1875, align 4, !dbg !11
  %t.1879 = icmp sle i64 %t.516, %t.1876, !dbg !11
  %t.1880 = icmp slt i64 %t.1876, %t.517, !dbg !11
  %t.1881 = icmp sle i64 %t.518, %t.1877, !dbg !11
  %t.1882 = icmp slt i64 %t.1877, %t.519, !dbg !11
  %t.1883 = and i1 %t.1879, %t.1880, !dbg !11
  %t.1884 = and i1 %t.1883, %t.1881, !dbg !11
  %t.1885 = and i1 %t.1884, %t.1882, !dbg !11
  %t.1886 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1887 = zext i32 %t.1886 to i64, !dbg !11
  %t.1888 = mul i64 %t.1887, 64, !dbg !11
  %t.1889 = add i64 %t.1888, %t.1876, !dbg !11
  %t.1890 = icmp ult i64 %t.1889, %out_n0, !dbg !11
  %t.1891 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1892 = zext i32 %t.1891 to i64, !dbg !11
  %t.1893 = mul i64 %t.1892, 64, !dbg !11
  %t.1894 = add i64 %t.1893, %t.1877, !dbg !11
  %t.1895 = icmp ult i64 %t.1894, %out_n1, !dbg !11
  %t.1896 = and i1 %t.1885, %t.1890, !dbg !11
  %t.1897 = and i1 %t.1896, %t.1895, !dbg !11
  br i1 %t.1897, label %guard.taken.1898, label %guard.skip.1899, !dbg !11
guard.taken.1898:
  %t.1900 = mul i64 %t.1889, %out_s0, !dbg !11
  %t.1901 = add i64 %out_off, %t.1900, !dbg !11
  %t.1902 = mul i64 %t.1894, %out_s1, !dbg !11
  %t.1903 = add i64 %t.1901, %t.1902, !dbg !11
  %t.1904 = mul i64 %t.1903, 4, !dbg !11
  %t.1905 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1904, !dbg !11
  %t.1906 = bitcast i8 addrspace(1)* %t.1905 to float addrspace(1)*, !dbg !11
  store float %t.1878, float addrspace(1)* %t.1906, align 4, !dbg !11
  br label %guard.skip.1899, !dbg !11
guard.skip.1899:
  %t.1907 = add i64 %t.1861, 32, !dbg !11
  %t.1908 = lshr i64 %t.1907, 3, !dbg !11
  %t.1909 = and i64 %t.1907, 7, !dbg !11
  %t.1910 = add i64 %t.515, %t.1908, !dbg !11
  %t.1911 = mul i64 %t.1910, 32, !dbg !11
  %t.1912 = mul i64 %t.1909, 4, !dbg !11
  %t.1913 = add i64 %t.1911, %t.1912, !dbg !11
  %t.1914 = lshr i64 %t.1913, 2, !dbg !11
  %t.1915 = and i64 %t.1913, 3, !dbg !11
  %t.1916 = shl i64 %t.1914, 2, !dbg !11
  %t.1917 = add i64 %t.1916, %t.1915, !dbg !11
  %t.1918 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.1917, !dbg !11
  %t.1919 = bitcast i8 addrspace(3)* %t.1918 to float addrspace(3)*, !dbg !11
  %t.1920 = add i64 24, %t.1908, !dbg !11
  %t.1921 = add i64 %t.534, %t.1909, !dbg !11
  %t.1922 = load float, float addrspace(3)* %t.1919, align 4, !dbg !11
  %t.1923 = icmp sle i64 %t.516, %t.1920, !dbg !11
  %t.1924 = icmp slt i64 %t.1920, %t.517, !dbg !11
  %t.1925 = icmp sle i64 %t.518, %t.1921, !dbg !11
  %t.1926 = icmp slt i64 %t.1921, %t.519, !dbg !11
  %t.1927 = and i1 %t.1923, %t.1924, !dbg !11
  %t.1928 = and i1 %t.1927, %t.1925, !dbg !11
  %t.1929 = and i1 %t.1928, %t.1926, !dbg !11
  %t.1930 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1931 = zext i32 %t.1930 to i64, !dbg !11
  %t.1932 = mul i64 %t.1931, 64, !dbg !11
  %t.1933 = add i64 %t.1932, %t.1920, !dbg !11
  %t.1934 = icmp ult i64 %t.1933, %out_n0, !dbg !11
  %t.1935 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1936 = zext i32 %t.1935 to i64, !dbg !11
  %t.1937 = mul i64 %t.1936, 64, !dbg !11
  %t.1938 = add i64 %t.1937, %t.1921, !dbg !11
  %t.1939 = icmp ult i64 %t.1938, %out_n1, !dbg !11
  %t.1940 = and i1 %t.1929, %t.1934, !dbg !11
  %t.1941 = and i1 %t.1940, %t.1939, !dbg !11
  br i1 %t.1941, label %guard.taken.1942, label %guard.skip.1943, !dbg !11
guard.taken.1942:
  %t.1944 = mul i64 %t.1933, %out_s0, !dbg !11
  %t.1945 = add i64 %out_off, %t.1944, !dbg !11
  %t.1946 = mul i64 %t.1938, %out_s1, !dbg !11
  %t.1947 = add i64 %t.1945, %t.1946, !dbg !11
  %t.1948 = mul i64 %t.1947, 4, !dbg !11
  %t.1949 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1948, !dbg !11
  %t.1950 = bitcast i8 addrspace(1)* %t.1949 to float addrspace(1)*, !dbg !11
  store float %t.1922, float addrspace(1)* %t.1950, align 4, !dbg !11
  br label %guard.skip.1943, !dbg !11
guard.skip.1943:
  br label %choose.end.1819, !dbg !11
choose.end.1819:
  %t.1951 = add i64 32, 7, !dbg !11
  %t.1952 = add i64 %t.533, 7, !dbg !11
  %t.1953 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1954 = zext i32 %t.1953 to i64, !dbg !11
  %t.1955 = mul i64 %t.1954, 64, !dbg !11
  %t.1956 = add i64 %t.1955, 32, !dbg !11
  %t.1957 = icmp ult i64 %t.1956, %out_n0, !dbg !11
  %t.1958 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1959 = zext i32 %t.1958 to i64, !dbg !11
  %t.1960 = mul i64 %t.1959, 64, !dbg !11
  %t.1961 = add i64 %t.1960, %t.533, !dbg !11
  %t.1962 = icmp ult i64 %t.1961, %out_n1, !dbg !11
  %t.1963 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1964 = zext i32 %t.1963 to i64, !dbg !11
  %t.1965 = mul i64 %t.1964, 64, !dbg !11
  %t.1966 = add i64 %t.1965, %t.1951, !dbg !11
  %t.1967 = icmp ult i64 %t.1966, %out_n0, !dbg !11
  %t.1968 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1969 = zext i32 %t.1968 to i64, !dbg !11
  %t.1970 = mul i64 %t.1969, 64, !dbg !11
  %t.1971 = add i64 %t.1970, %t.1952, !dbg !11
  %t.1972 = icmp ult i64 %t.1971, %out_n1, !dbg !11
  %t.1973 = icmp sle i64 %t.516, 32, !dbg !11
  %t.1974 = icmp slt i64 32, %t.517, !dbg !11
  %t.1975 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.1976 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.1977 = and i1 %t.1973, %t.1974, !dbg !11
  %t.1978 = and i1 %t.1977, %t.1975, !dbg !11
  %t.1979 = and i1 %t.1978, %t.1976, !dbg !11
  %t.1980 = icmp sle i64 %t.516, %t.1951, !dbg !11
  %t.1981 = icmp slt i64 %t.1951, %t.517, !dbg !11
  %t.1982 = icmp sle i64 %t.518, %t.1952, !dbg !11
  %t.1983 = icmp slt i64 %t.1952, %t.519, !dbg !11
  %t.1984 = and i1 %t.1980, %t.1981, !dbg !11
  %t.1985 = and i1 %t.1984, %t.1982, !dbg !11
  %t.1986 = and i1 %t.1985, %t.1983, !dbg !11
  %t.1987 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1988 = and i1 %t.1957, %t.1962, !dbg !11
  %t.1989 = and i1 %t.1988, %t.1967, !dbg !11
  %t.1990 = and i1 %t.1989, %t.1972, !dbg !11
  %t.1991 = and i1 %t.1990, %t.1979, !dbg !11
  %t.1992 = and i1 %t.1991, %t.1986, !dbg !11
  %t.1993 = and i1 %t.1992, %t.1987, !dbg !11
  br i1 %t.1993, label %choose.taken.1994, label %choose.missed.1995, !dbg !11
choose.taken.1994:
  %t.1997 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1998 = zext i32 %t.1997 to i64, !dbg !11
  %t.1999 = mul i64 %t.1998, 64, !dbg !11
  %t.2000 = add i64 %t.1999, 32, !dbg !11
  %t.2001 = icmp ult i64 %t.2000, %out_n0, !dbg !11
  %t.2002 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2003 = zext i32 %t.2002 to i64, !dbg !11
  %t.2004 = mul i64 %t.2003, 64, !dbg !11
  %t.2005 = add i64 %t.2004, %t.533, !dbg !11
  %t.2006 = icmp ult i64 %t.2005, %out_n1, !dbg !11
  %t.2007 = mul i64 %t.2000, %out_s0, !dbg !11
  %t.2008 = add i64 %out_off, %t.2007, !dbg !11
  %t.2009 = mul i64 %t.2005, %out_s1, !dbg !11
  %t.2010 = add i64 %t.2008, %t.2009, !dbg !11
  %t.2011 = mul i64 %t.2010, 4, !dbg !11
  %t.2012 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2011, !dbg !11
  %t.2013 = bitcast i8 addrspace(1)* %t.2012 to float addrspace(1)*, !dbg !11
  %t.2014 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !11
  %t.2015 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2016 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2014, float addrspace(1)* %t.2013, <2 x i64> %t.2015, <2 x i64> %t.2016, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1996, !dbg !11
choose.missed.1995:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2017 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !11
  %t.2018 = mul i64 %t.515, 32, !dbg !11
  %t.2019 = mul i64 0, 4, !dbg !11
  %t.2020 = add i64 %t.2018, %t.2019, !dbg !11
  %t.2021 = lshr i64 %t.2020, 2, !dbg !11
  %t.2022 = and i64 %t.2020, 3, !dbg !11
  %t.2023 = shl i64 %t.2021, 2, !dbg !11
  %t.2024 = add i64 %t.2023, %t.2022, !dbg !11
  %t.2025 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2024, !dbg !11
  %t.2026 = bitcast i8 addrspace(3)* %t.2025 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2017, float addrspace(3)* %t.2026, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2027 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2028 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2029 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2030 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2031 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2032 = mul i32 %t.2028, %t.2030, !dbg !11
  %t.2033 = mul i32 %t.2029, %t.2030, !dbg !11
  %t.2034 = mul i32 %t.2033, %t.2031, !dbg !11
  %t.2035 = add i32 %t.2027, %t.2032, !dbg !11
  %t.2036 = add i32 %t.2035, %t.2034, !dbg !11
  %t.2037 = zext i32 %t.2036 to i64, !dbg !11
  %t.2038 = and i64 %t.2037, 31, !dbg !11
  %t.2039 = lshr i64 %t.2037, 5, !dbg !11
  %t.2040 = add i64 %t.2038, 0, !dbg !11
  %t.2041 = lshr i64 %t.2040, 3, !dbg !11
  %t.2042 = and i64 %t.2040, 7, !dbg !11
  %t.2043 = add i64 %t.515, %t.2041, !dbg !11
  %t.2044 = mul i64 %t.2043, 32, !dbg !11
  %t.2045 = mul i64 %t.2042, 4, !dbg !11
  %t.2046 = add i64 %t.2044, %t.2045, !dbg !11
  %t.2047 = lshr i64 %t.2046, 2, !dbg !11
  %t.2048 = and i64 %t.2046, 3, !dbg !11
  %t.2049 = shl i64 %t.2047, 2, !dbg !11
  %t.2050 = add i64 %t.2049, %t.2048, !dbg !11
  %t.2051 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2050, !dbg !11
  %t.2052 = bitcast i8 addrspace(3)* %t.2051 to float addrspace(3)*, !dbg !11
  %t.2053 = add i64 32, %t.2041, !dbg !11
  %t.2054 = add i64 %t.533, %t.2042, !dbg !11
  %t.2055 = load float, float addrspace(3)* %t.2052, align 4, !dbg !11
  %t.2056 = icmp sle i64 %t.516, %t.2053, !dbg !11
  %t.2057 = icmp slt i64 %t.2053, %t.517, !dbg !11
  %t.2058 = icmp sle i64 %t.518, %t.2054, !dbg !11
  %t.2059 = icmp slt i64 %t.2054, %t.519, !dbg !11
  %t.2060 = and i1 %t.2056, %t.2057, !dbg !11
  %t.2061 = and i1 %t.2060, %t.2058, !dbg !11
  %t.2062 = and i1 %t.2061, %t.2059, !dbg !11
  %t.2063 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2064 = zext i32 %t.2063 to i64, !dbg !11
  %t.2065 = mul i64 %t.2064, 64, !dbg !11
  %t.2066 = add i64 %t.2065, %t.2053, !dbg !11
  %t.2067 = icmp ult i64 %t.2066, %out_n0, !dbg !11
  %t.2068 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2069 = zext i32 %t.2068 to i64, !dbg !11
  %t.2070 = mul i64 %t.2069, 64, !dbg !11
  %t.2071 = add i64 %t.2070, %t.2054, !dbg !11
  %t.2072 = icmp ult i64 %t.2071, %out_n1, !dbg !11
  %t.2073 = and i1 %t.2062, %t.2067, !dbg !11
  %t.2074 = and i1 %t.2073, %t.2072, !dbg !11
  br i1 %t.2074, label %guard.taken.2075, label %guard.skip.2076, !dbg !11
guard.taken.2075:
  %t.2077 = mul i64 %t.2066, %out_s0, !dbg !11
  %t.2078 = add i64 %out_off, %t.2077, !dbg !11
  %t.2079 = mul i64 %t.2071, %out_s1, !dbg !11
  %t.2080 = add i64 %t.2078, %t.2079, !dbg !11
  %t.2081 = mul i64 %t.2080, 4, !dbg !11
  %t.2082 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2081, !dbg !11
  %t.2083 = bitcast i8 addrspace(1)* %t.2082 to float addrspace(1)*, !dbg !11
  store float %t.2055, float addrspace(1)* %t.2083, align 4, !dbg !11
  br label %guard.skip.2076, !dbg !11
guard.skip.2076:
  %t.2084 = add i64 %t.2038, 32, !dbg !11
  %t.2085 = lshr i64 %t.2084, 3, !dbg !11
  %t.2086 = and i64 %t.2084, 7, !dbg !11
  %t.2087 = add i64 %t.515, %t.2085, !dbg !11
  %t.2088 = mul i64 %t.2087, 32, !dbg !11
  %t.2089 = mul i64 %t.2086, 4, !dbg !11
  %t.2090 = add i64 %t.2088, %t.2089, !dbg !11
  %t.2091 = lshr i64 %t.2090, 2, !dbg !11
  %t.2092 = and i64 %t.2090, 3, !dbg !11
  %t.2093 = shl i64 %t.2091, 2, !dbg !11
  %t.2094 = add i64 %t.2093, %t.2092, !dbg !11
  %t.2095 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2094, !dbg !11
  %t.2096 = bitcast i8 addrspace(3)* %t.2095 to float addrspace(3)*, !dbg !11
  %t.2097 = add i64 32, %t.2085, !dbg !11
  %t.2098 = add i64 %t.533, %t.2086, !dbg !11
  %t.2099 = load float, float addrspace(3)* %t.2096, align 4, !dbg !11
  %t.2100 = icmp sle i64 %t.516, %t.2097, !dbg !11
  %t.2101 = icmp slt i64 %t.2097, %t.517, !dbg !11
  %t.2102 = icmp sle i64 %t.518, %t.2098, !dbg !11
  %t.2103 = icmp slt i64 %t.2098, %t.519, !dbg !11
  %t.2104 = and i1 %t.2100, %t.2101, !dbg !11
  %t.2105 = and i1 %t.2104, %t.2102, !dbg !11
  %t.2106 = and i1 %t.2105, %t.2103, !dbg !11
  %t.2107 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2108 = zext i32 %t.2107 to i64, !dbg !11
  %t.2109 = mul i64 %t.2108, 64, !dbg !11
  %t.2110 = add i64 %t.2109, %t.2097, !dbg !11
  %t.2111 = icmp ult i64 %t.2110, %out_n0, !dbg !11
  %t.2112 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2113 = zext i32 %t.2112 to i64, !dbg !11
  %t.2114 = mul i64 %t.2113, 64, !dbg !11
  %t.2115 = add i64 %t.2114, %t.2098, !dbg !11
  %t.2116 = icmp ult i64 %t.2115, %out_n1, !dbg !11
  %t.2117 = and i1 %t.2106, %t.2111, !dbg !11
  %t.2118 = and i1 %t.2117, %t.2116, !dbg !11
  br i1 %t.2118, label %guard.taken.2119, label %guard.skip.2120, !dbg !11
guard.taken.2119:
  %t.2121 = mul i64 %t.2110, %out_s0, !dbg !11
  %t.2122 = add i64 %out_off, %t.2121, !dbg !11
  %t.2123 = mul i64 %t.2115, %out_s1, !dbg !11
  %t.2124 = add i64 %t.2122, %t.2123, !dbg !11
  %t.2125 = mul i64 %t.2124, 4, !dbg !11
  %t.2126 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2125, !dbg !11
  %t.2127 = bitcast i8 addrspace(1)* %t.2126 to float addrspace(1)*, !dbg !11
  store float %t.2099, float addrspace(1)* %t.2127, align 4, !dbg !11
  br label %guard.skip.2120, !dbg !11
guard.skip.2120:
  br label %choose.end.1996, !dbg !11
choose.end.1996:
  %t.2128 = add i64 40, 7, !dbg !11
  %t.2129 = add i64 %t.533, 7, !dbg !11
  %t.2130 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2131 = zext i32 %t.2130 to i64, !dbg !11
  %t.2132 = mul i64 %t.2131, 64, !dbg !11
  %t.2133 = add i64 %t.2132, 40, !dbg !11
  %t.2134 = icmp ult i64 %t.2133, %out_n0, !dbg !11
  %t.2135 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2136 = zext i32 %t.2135 to i64, !dbg !11
  %t.2137 = mul i64 %t.2136, 64, !dbg !11
  %t.2138 = add i64 %t.2137, %t.533, !dbg !11
  %t.2139 = icmp ult i64 %t.2138, %out_n1, !dbg !11
  %t.2140 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2141 = zext i32 %t.2140 to i64, !dbg !11
  %t.2142 = mul i64 %t.2141, 64, !dbg !11
  %t.2143 = add i64 %t.2142, %t.2128, !dbg !11
  %t.2144 = icmp ult i64 %t.2143, %out_n0, !dbg !11
  %t.2145 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2146 = zext i32 %t.2145 to i64, !dbg !11
  %t.2147 = mul i64 %t.2146, 64, !dbg !11
  %t.2148 = add i64 %t.2147, %t.2129, !dbg !11
  %t.2149 = icmp ult i64 %t.2148, %out_n1, !dbg !11
  %t.2150 = icmp sle i64 %t.516, 40, !dbg !11
  %t.2151 = icmp slt i64 40, %t.517, !dbg !11
  %t.2152 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.2153 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.2154 = and i1 %t.2150, %t.2151, !dbg !11
  %t.2155 = and i1 %t.2154, %t.2152, !dbg !11
  %t.2156 = and i1 %t.2155, %t.2153, !dbg !11
  %t.2157 = icmp sle i64 %t.516, %t.2128, !dbg !11
  %t.2158 = icmp slt i64 %t.2128, %t.517, !dbg !11
  %t.2159 = icmp sle i64 %t.518, %t.2129, !dbg !11
  %t.2160 = icmp slt i64 %t.2129, %t.519, !dbg !11
  %t.2161 = and i1 %t.2157, %t.2158, !dbg !11
  %t.2162 = and i1 %t.2161, %t.2159, !dbg !11
  %t.2163 = and i1 %t.2162, %t.2160, !dbg !11
  %t.2164 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2165 = and i1 %t.2134, %t.2139, !dbg !11
  %t.2166 = and i1 %t.2165, %t.2144, !dbg !11
  %t.2167 = and i1 %t.2166, %t.2149, !dbg !11
  %t.2168 = and i1 %t.2167, %t.2156, !dbg !11
  %t.2169 = and i1 %t.2168, %t.2163, !dbg !11
  %t.2170 = and i1 %t.2169, %t.2164, !dbg !11
  br i1 %t.2170, label %choose.taken.2171, label %choose.missed.2172, !dbg !11
choose.taken.2171:
  %t.2174 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2175 = zext i32 %t.2174 to i64, !dbg !11
  %t.2176 = mul i64 %t.2175, 64, !dbg !11
  %t.2177 = add i64 %t.2176, 40, !dbg !11
  %t.2178 = icmp ult i64 %t.2177, %out_n0, !dbg !11
  %t.2179 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2180 = zext i32 %t.2179 to i64, !dbg !11
  %t.2181 = mul i64 %t.2180, 64, !dbg !11
  %t.2182 = add i64 %t.2181, %t.533, !dbg !11
  %t.2183 = icmp ult i64 %t.2182, %out_n1, !dbg !11
  %t.2184 = mul i64 %t.2177, %out_s0, !dbg !11
  %t.2185 = add i64 %out_off, %t.2184, !dbg !11
  %t.2186 = mul i64 %t.2182, %out_s1, !dbg !11
  %t.2187 = add i64 %t.2185, %t.2186, !dbg !11
  %t.2188 = mul i64 %t.2187, 4, !dbg !11
  %t.2189 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2188, !dbg !11
  %t.2190 = bitcast i8 addrspace(1)* %t.2189 to float addrspace(1)*, !dbg !11
  %t.2191 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !11
  %t.2192 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2193 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2191, float addrspace(1)* %t.2190, <2 x i64> %t.2192, <2 x i64> %t.2193, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2173, !dbg !11
choose.missed.2172:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2194 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !11
  %t.2195 = mul i64 %t.515, 32, !dbg !11
  %t.2196 = mul i64 0, 4, !dbg !11
  %t.2197 = add i64 %t.2195, %t.2196, !dbg !11
  %t.2198 = lshr i64 %t.2197, 2, !dbg !11
  %t.2199 = and i64 %t.2197, 3, !dbg !11
  %t.2200 = shl i64 %t.2198, 2, !dbg !11
  %t.2201 = add i64 %t.2200, %t.2199, !dbg !11
  %t.2202 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2201, !dbg !11
  %t.2203 = bitcast i8 addrspace(3)* %t.2202 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2194, float addrspace(3)* %t.2203, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2204 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2205 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2206 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2207 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2208 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2209 = mul i32 %t.2205, %t.2207, !dbg !11
  %t.2210 = mul i32 %t.2206, %t.2207, !dbg !11
  %t.2211 = mul i32 %t.2210, %t.2208, !dbg !11
  %t.2212 = add i32 %t.2204, %t.2209, !dbg !11
  %t.2213 = add i32 %t.2212, %t.2211, !dbg !11
  %t.2214 = zext i32 %t.2213 to i64, !dbg !11
  %t.2215 = and i64 %t.2214, 31, !dbg !11
  %t.2216 = lshr i64 %t.2214, 5, !dbg !11
  %t.2217 = add i64 %t.2215, 0, !dbg !11
  %t.2218 = lshr i64 %t.2217, 3, !dbg !11
  %t.2219 = and i64 %t.2217, 7, !dbg !11
  %t.2220 = add i64 %t.515, %t.2218, !dbg !11
  %t.2221 = mul i64 %t.2220, 32, !dbg !11
  %t.2222 = mul i64 %t.2219, 4, !dbg !11
  %t.2223 = add i64 %t.2221, %t.2222, !dbg !11
  %t.2224 = lshr i64 %t.2223, 2, !dbg !11
  %t.2225 = and i64 %t.2223, 3, !dbg !11
  %t.2226 = shl i64 %t.2224, 2, !dbg !11
  %t.2227 = add i64 %t.2226, %t.2225, !dbg !11
  %t.2228 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2227, !dbg !11
  %t.2229 = bitcast i8 addrspace(3)* %t.2228 to float addrspace(3)*, !dbg !11
  %t.2230 = add i64 40, %t.2218, !dbg !11
  %t.2231 = add i64 %t.533, %t.2219, !dbg !11
  %t.2232 = load float, float addrspace(3)* %t.2229, align 4, !dbg !11
  %t.2233 = icmp sle i64 %t.516, %t.2230, !dbg !11
  %t.2234 = icmp slt i64 %t.2230, %t.517, !dbg !11
  %t.2235 = icmp sle i64 %t.518, %t.2231, !dbg !11
  %t.2236 = icmp slt i64 %t.2231, %t.519, !dbg !11
  %t.2237 = and i1 %t.2233, %t.2234, !dbg !11
  %t.2238 = and i1 %t.2237, %t.2235, !dbg !11
  %t.2239 = and i1 %t.2238, %t.2236, !dbg !11
  %t.2240 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2241 = zext i32 %t.2240 to i64, !dbg !11
  %t.2242 = mul i64 %t.2241, 64, !dbg !11
  %t.2243 = add i64 %t.2242, %t.2230, !dbg !11
  %t.2244 = icmp ult i64 %t.2243, %out_n0, !dbg !11
  %t.2245 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2246 = zext i32 %t.2245 to i64, !dbg !11
  %t.2247 = mul i64 %t.2246, 64, !dbg !11
  %t.2248 = add i64 %t.2247, %t.2231, !dbg !11
  %t.2249 = icmp ult i64 %t.2248, %out_n1, !dbg !11
  %t.2250 = and i1 %t.2239, %t.2244, !dbg !11
  %t.2251 = and i1 %t.2250, %t.2249, !dbg !11
  br i1 %t.2251, label %guard.taken.2252, label %guard.skip.2253, !dbg !11
guard.taken.2252:
  %t.2254 = mul i64 %t.2243, %out_s0, !dbg !11
  %t.2255 = add i64 %out_off, %t.2254, !dbg !11
  %t.2256 = mul i64 %t.2248, %out_s1, !dbg !11
  %t.2257 = add i64 %t.2255, %t.2256, !dbg !11
  %t.2258 = mul i64 %t.2257, 4, !dbg !11
  %t.2259 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2258, !dbg !11
  %t.2260 = bitcast i8 addrspace(1)* %t.2259 to float addrspace(1)*, !dbg !11
  store float %t.2232, float addrspace(1)* %t.2260, align 4, !dbg !11
  br label %guard.skip.2253, !dbg !11
guard.skip.2253:
  %t.2261 = add i64 %t.2215, 32, !dbg !11
  %t.2262 = lshr i64 %t.2261, 3, !dbg !11
  %t.2263 = and i64 %t.2261, 7, !dbg !11
  %t.2264 = add i64 %t.515, %t.2262, !dbg !11
  %t.2265 = mul i64 %t.2264, 32, !dbg !11
  %t.2266 = mul i64 %t.2263, 4, !dbg !11
  %t.2267 = add i64 %t.2265, %t.2266, !dbg !11
  %t.2268 = lshr i64 %t.2267, 2, !dbg !11
  %t.2269 = and i64 %t.2267, 3, !dbg !11
  %t.2270 = shl i64 %t.2268, 2, !dbg !11
  %t.2271 = add i64 %t.2270, %t.2269, !dbg !11
  %t.2272 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2271, !dbg !11
  %t.2273 = bitcast i8 addrspace(3)* %t.2272 to float addrspace(3)*, !dbg !11
  %t.2274 = add i64 40, %t.2262, !dbg !11
  %t.2275 = add i64 %t.533, %t.2263, !dbg !11
  %t.2276 = load float, float addrspace(3)* %t.2273, align 4, !dbg !11
  %t.2277 = icmp sle i64 %t.516, %t.2274, !dbg !11
  %t.2278 = icmp slt i64 %t.2274, %t.517, !dbg !11
  %t.2279 = icmp sle i64 %t.518, %t.2275, !dbg !11
  %t.2280 = icmp slt i64 %t.2275, %t.519, !dbg !11
  %t.2281 = and i1 %t.2277, %t.2278, !dbg !11
  %t.2282 = and i1 %t.2281, %t.2279, !dbg !11
  %t.2283 = and i1 %t.2282, %t.2280, !dbg !11
  %t.2284 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2285 = zext i32 %t.2284 to i64, !dbg !11
  %t.2286 = mul i64 %t.2285, 64, !dbg !11
  %t.2287 = add i64 %t.2286, %t.2274, !dbg !11
  %t.2288 = icmp ult i64 %t.2287, %out_n0, !dbg !11
  %t.2289 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2290 = zext i32 %t.2289 to i64, !dbg !11
  %t.2291 = mul i64 %t.2290, 64, !dbg !11
  %t.2292 = add i64 %t.2291, %t.2275, !dbg !11
  %t.2293 = icmp ult i64 %t.2292, %out_n1, !dbg !11
  %t.2294 = and i1 %t.2283, %t.2288, !dbg !11
  %t.2295 = and i1 %t.2294, %t.2293, !dbg !11
  br i1 %t.2295, label %guard.taken.2296, label %guard.skip.2297, !dbg !11
guard.taken.2296:
  %t.2298 = mul i64 %t.2287, %out_s0, !dbg !11
  %t.2299 = add i64 %out_off, %t.2298, !dbg !11
  %t.2300 = mul i64 %t.2292, %out_s1, !dbg !11
  %t.2301 = add i64 %t.2299, %t.2300, !dbg !11
  %t.2302 = mul i64 %t.2301, 4, !dbg !11
  %t.2303 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2302, !dbg !11
  %t.2304 = bitcast i8 addrspace(1)* %t.2303 to float addrspace(1)*, !dbg !11
  store float %t.2276, float addrspace(1)* %t.2304, align 4, !dbg !11
  br label %guard.skip.2297, !dbg !11
guard.skip.2297:
  br label %choose.end.2173, !dbg !11
choose.end.2173:
  %t.2305 = add i64 32, 7, !dbg !11
  %t.2306 = add i64 %t.534, 7, !dbg !11
  %t.2307 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2308 = zext i32 %t.2307 to i64, !dbg !11
  %t.2309 = mul i64 %t.2308, 64, !dbg !11
  %t.2310 = add i64 %t.2309, 32, !dbg !11
  %t.2311 = icmp ult i64 %t.2310, %out_n0, !dbg !11
  %t.2312 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2313 = zext i32 %t.2312 to i64, !dbg !11
  %t.2314 = mul i64 %t.2313, 64, !dbg !11
  %t.2315 = add i64 %t.2314, %t.534, !dbg !11
  %t.2316 = icmp ult i64 %t.2315, %out_n1, !dbg !11
  %t.2317 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2318 = zext i32 %t.2317 to i64, !dbg !11
  %t.2319 = mul i64 %t.2318, 64, !dbg !11
  %t.2320 = add i64 %t.2319, %t.2305, !dbg !11
  %t.2321 = icmp ult i64 %t.2320, %out_n0, !dbg !11
  %t.2322 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2323 = zext i32 %t.2322 to i64, !dbg !11
  %t.2324 = mul i64 %t.2323, 64, !dbg !11
  %t.2325 = add i64 %t.2324, %t.2306, !dbg !11
  %t.2326 = icmp ult i64 %t.2325, %out_n1, !dbg !11
  %t.2327 = icmp sle i64 %t.516, 32, !dbg !11
  %t.2328 = icmp slt i64 32, %t.517, !dbg !11
  %t.2329 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.2330 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.2331 = and i1 %t.2327, %t.2328, !dbg !11
  %t.2332 = and i1 %t.2331, %t.2329, !dbg !11
  %t.2333 = and i1 %t.2332, %t.2330, !dbg !11
  %t.2334 = icmp sle i64 %t.516, %t.2305, !dbg !11
  %t.2335 = icmp slt i64 %t.2305, %t.517, !dbg !11
  %t.2336 = icmp sle i64 %t.518, %t.2306, !dbg !11
  %t.2337 = icmp slt i64 %t.2306, %t.519, !dbg !11
  %t.2338 = and i1 %t.2334, %t.2335, !dbg !11
  %t.2339 = and i1 %t.2338, %t.2336, !dbg !11
  %t.2340 = and i1 %t.2339, %t.2337, !dbg !11
  %t.2341 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2342 = and i1 %t.2311, %t.2316, !dbg !11
  %t.2343 = and i1 %t.2342, %t.2321, !dbg !11
  %t.2344 = and i1 %t.2343, %t.2326, !dbg !11
  %t.2345 = and i1 %t.2344, %t.2333, !dbg !11
  %t.2346 = and i1 %t.2345, %t.2340, !dbg !11
  %t.2347 = and i1 %t.2346, %t.2341, !dbg !11
  br i1 %t.2347, label %choose.taken.2348, label %choose.missed.2349, !dbg !11
choose.taken.2348:
  %t.2351 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2352 = zext i32 %t.2351 to i64, !dbg !11
  %t.2353 = mul i64 %t.2352, 64, !dbg !11
  %t.2354 = add i64 %t.2353, 32, !dbg !11
  %t.2355 = icmp ult i64 %t.2354, %out_n0, !dbg !11
  %t.2356 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2357 = zext i32 %t.2356 to i64, !dbg !11
  %t.2358 = mul i64 %t.2357, 64, !dbg !11
  %t.2359 = add i64 %t.2358, %t.534, !dbg !11
  %t.2360 = icmp ult i64 %t.2359, %out_n1, !dbg !11
  %t.2361 = mul i64 %t.2354, %out_s0, !dbg !11
  %t.2362 = add i64 %out_off, %t.2361, !dbg !11
  %t.2363 = mul i64 %t.2359, %out_s1, !dbg !11
  %t.2364 = add i64 %t.2362, %t.2363, !dbg !11
  %t.2365 = mul i64 %t.2364, 4, !dbg !11
  %t.2366 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2365, !dbg !11
  %t.2367 = bitcast i8 addrspace(1)* %t.2366 to float addrspace(1)*, !dbg !11
  %t.2368 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !11
  %t.2369 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2370 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2368, float addrspace(1)* %t.2367, <2 x i64> %t.2369, <2 x i64> %t.2370, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2350, !dbg !11
choose.missed.2349:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2371 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !11
  %t.2372 = mul i64 %t.515, 32, !dbg !11
  %t.2373 = mul i64 0, 4, !dbg !11
  %t.2374 = add i64 %t.2372, %t.2373, !dbg !11
  %t.2375 = lshr i64 %t.2374, 2, !dbg !11
  %t.2376 = and i64 %t.2374, 3, !dbg !11
  %t.2377 = shl i64 %t.2375, 2, !dbg !11
  %t.2378 = add i64 %t.2377, %t.2376, !dbg !11
  %t.2379 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2378, !dbg !11
  %t.2380 = bitcast i8 addrspace(3)* %t.2379 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2371, float addrspace(3)* %t.2380, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2381 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2382 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2383 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2384 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2385 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2386 = mul i32 %t.2382, %t.2384, !dbg !11
  %t.2387 = mul i32 %t.2383, %t.2384, !dbg !11
  %t.2388 = mul i32 %t.2387, %t.2385, !dbg !11
  %t.2389 = add i32 %t.2381, %t.2386, !dbg !11
  %t.2390 = add i32 %t.2389, %t.2388, !dbg !11
  %t.2391 = zext i32 %t.2390 to i64, !dbg !11
  %t.2392 = and i64 %t.2391, 31, !dbg !11
  %t.2393 = lshr i64 %t.2391, 5, !dbg !11
  %t.2394 = add i64 %t.2392, 0, !dbg !11
  %t.2395 = lshr i64 %t.2394, 3, !dbg !11
  %t.2396 = and i64 %t.2394, 7, !dbg !11
  %t.2397 = add i64 %t.515, %t.2395, !dbg !11
  %t.2398 = mul i64 %t.2397, 32, !dbg !11
  %t.2399 = mul i64 %t.2396, 4, !dbg !11
  %t.2400 = add i64 %t.2398, %t.2399, !dbg !11
  %t.2401 = lshr i64 %t.2400, 2, !dbg !11
  %t.2402 = and i64 %t.2400, 3, !dbg !11
  %t.2403 = shl i64 %t.2401, 2, !dbg !11
  %t.2404 = add i64 %t.2403, %t.2402, !dbg !11
  %t.2405 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2404, !dbg !11
  %t.2406 = bitcast i8 addrspace(3)* %t.2405 to float addrspace(3)*, !dbg !11
  %t.2407 = add i64 32, %t.2395, !dbg !11
  %t.2408 = add i64 %t.534, %t.2396, !dbg !11
  %t.2409 = load float, float addrspace(3)* %t.2406, align 4, !dbg !11
  %t.2410 = icmp sle i64 %t.516, %t.2407, !dbg !11
  %t.2411 = icmp slt i64 %t.2407, %t.517, !dbg !11
  %t.2412 = icmp sle i64 %t.518, %t.2408, !dbg !11
  %t.2413 = icmp slt i64 %t.2408, %t.519, !dbg !11
  %t.2414 = and i1 %t.2410, %t.2411, !dbg !11
  %t.2415 = and i1 %t.2414, %t.2412, !dbg !11
  %t.2416 = and i1 %t.2415, %t.2413, !dbg !11
  %t.2417 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2418 = zext i32 %t.2417 to i64, !dbg !11
  %t.2419 = mul i64 %t.2418, 64, !dbg !11
  %t.2420 = add i64 %t.2419, %t.2407, !dbg !11
  %t.2421 = icmp ult i64 %t.2420, %out_n0, !dbg !11
  %t.2422 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2423 = zext i32 %t.2422 to i64, !dbg !11
  %t.2424 = mul i64 %t.2423, 64, !dbg !11
  %t.2425 = add i64 %t.2424, %t.2408, !dbg !11
  %t.2426 = icmp ult i64 %t.2425, %out_n1, !dbg !11
  %t.2427 = and i1 %t.2416, %t.2421, !dbg !11
  %t.2428 = and i1 %t.2427, %t.2426, !dbg !11
  br i1 %t.2428, label %guard.taken.2429, label %guard.skip.2430, !dbg !11
guard.taken.2429:
  %t.2431 = mul i64 %t.2420, %out_s0, !dbg !11
  %t.2432 = add i64 %out_off, %t.2431, !dbg !11
  %t.2433 = mul i64 %t.2425, %out_s1, !dbg !11
  %t.2434 = add i64 %t.2432, %t.2433, !dbg !11
  %t.2435 = mul i64 %t.2434, 4, !dbg !11
  %t.2436 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2435, !dbg !11
  %t.2437 = bitcast i8 addrspace(1)* %t.2436 to float addrspace(1)*, !dbg !11
  store float %t.2409, float addrspace(1)* %t.2437, align 4, !dbg !11
  br label %guard.skip.2430, !dbg !11
guard.skip.2430:
  %t.2438 = add i64 %t.2392, 32, !dbg !11
  %t.2439 = lshr i64 %t.2438, 3, !dbg !11
  %t.2440 = and i64 %t.2438, 7, !dbg !11
  %t.2441 = add i64 %t.515, %t.2439, !dbg !11
  %t.2442 = mul i64 %t.2441, 32, !dbg !11
  %t.2443 = mul i64 %t.2440, 4, !dbg !11
  %t.2444 = add i64 %t.2442, %t.2443, !dbg !11
  %t.2445 = lshr i64 %t.2444, 2, !dbg !11
  %t.2446 = and i64 %t.2444, 3, !dbg !11
  %t.2447 = shl i64 %t.2445, 2, !dbg !11
  %t.2448 = add i64 %t.2447, %t.2446, !dbg !11
  %t.2449 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2448, !dbg !11
  %t.2450 = bitcast i8 addrspace(3)* %t.2449 to float addrspace(3)*, !dbg !11
  %t.2451 = add i64 32, %t.2439, !dbg !11
  %t.2452 = add i64 %t.534, %t.2440, !dbg !11
  %t.2453 = load float, float addrspace(3)* %t.2450, align 4, !dbg !11
  %t.2454 = icmp sle i64 %t.516, %t.2451, !dbg !11
  %t.2455 = icmp slt i64 %t.2451, %t.517, !dbg !11
  %t.2456 = icmp sle i64 %t.518, %t.2452, !dbg !11
  %t.2457 = icmp slt i64 %t.2452, %t.519, !dbg !11
  %t.2458 = and i1 %t.2454, %t.2455, !dbg !11
  %t.2459 = and i1 %t.2458, %t.2456, !dbg !11
  %t.2460 = and i1 %t.2459, %t.2457, !dbg !11
  %t.2461 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2462 = zext i32 %t.2461 to i64, !dbg !11
  %t.2463 = mul i64 %t.2462, 64, !dbg !11
  %t.2464 = add i64 %t.2463, %t.2451, !dbg !11
  %t.2465 = icmp ult i64 %t.2464, %out_n0, !dbg !11
  %t.2466 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2467 = zext i32 %t.2466 to i64, !dbg !11
  %t.2468 = mul i64 %t.2467, 64, !dbg !11
  %t.2469 = add i64 %t.2468, %t.2452, !dbg !11
  %t.2470 = icmp ult i64 %t.2469, %out_n1, !dbg !11
  %t.2471 = and i1 %t.2460, %t.2465, !dbg !11
  %t.2472 = and i1 %t.2471, %t.2470, !dbg !11
  br i1 %t.2472, label %guard.taken.2473, label %guard.skip.2474, !dbg !11
guard.taken.2473:
  %t.2475 = mul i64 %t.2464, %out_s0, !dbg !11
  %t.2476 = add i64 %out_off, %t.2475, !dbg !11
  %t.2477 = mul i64 %t.2469, %out_s1, !dbg !11
  %t.2478 = add i64 %t.2476, %t.2477, !dbg !11
  %t.2479 = mul i64 %t.2478, 4, !dbg !11
  %t.2480 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2479, !dbg !11
  %t.2481 = bitcast i8 addrspace(1)* %t.2480 to float addrspace(1)*, !dbg !11
  store float %t.2453, float addrspace(1)* %t.2481, align 4, !dbg !11
  br label %guard.skip.2474, !dbg !11
guard.skip.2474:
  br label %choose.end.2350, !dbg !11
choose.end.2350:
  %t.2482 = add i64 40, 7, !dbg !11
  %t.2483 = add i64 %t.534, 7, !dbg !11
  %t.2484 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2485 = zext i32 %t.2484 to i64, !dbg !11
  %t.2486 = mul i64 %t.2485, 64, !dbg !11
  %t.2487 = add i64 %t.2486, 40, !dbg !11
  %t.2488 = icmp ult i64 %t.2487, %out_n0, !dbg !11
  %t.2489 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2490 = zext i32 %t.2489 to i64, !dbg !11
  %t.2491 = mul i64 %t.2490, 64, !dbg !11
  %t.2492 = add i64 %t.2491, %t.534, !dbg !11
  %t.2493 = icmp ult i64 %t.2492, %out_n1, !dbg !11
  %t.2494 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2495 = zext i32 %t.2494 to i64, !dbg !11
  %t.2496 = mul i64 %t.2495, 64, !dbg !11
  %t.2497 = add i64 %t.2496, %t.2482, !dbg !11
  %t.2498 = icmp ult i64 %t.2497, %out_n0, !dbg !11
  %t.2499 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2500 = zext i32 %t.2499 to i64, !dbg !11
  %t.2501 = mul i64 %t.2500, 64, !dbg !11
  %t.2502 = add i64 %t.2501, %t.2483, !dbg !11
  %t.2503 = icmp ult i64 %t.2502, %out_n1, !dbg !11
  %t.2504 = icmp sle i64 %t.516, 40, !dbg !11
  %t.2505 = icmp slt i64 40, %t.517, !dbg !11
  %t.2506 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.2507 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.2508 = and i1 %t.2504, %t.2505, !dbg !11
  %t.2509 = and i1 %t.2508, %t.2506, !dbg !11
  %t.2510 = and i1 %t.2509, %t.2507, !dbg !11
  %t.2511 = icmp sle i64 %t.516, %t.2482, !dbg !11
  %t.2512 = icmp slt i64 %t.2482, %t.517, !dbg !11
  %t.2513 = icmp sle i64 %t.518, %t.2483, !dbg !11
  %t.2514 = icmp slt i64 %t.2483, %t.519, !dbg !11
  %t.2515 = and i1 %t.2511, %t.2512, !dbg !11
  %t.2516 = and i1 %t.2515, %t.2513, !dbg !11
  %t.2517 = and i1 %t.2516, %t.2514, !dbg !11
  %t.2518 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2519 = and i1 %t.2488, %t.2493, !dbg !11
  %t.2520 = and i1 %t.2519, %t.2498, !dbg !11
  %t.2521 = and i1 %t.2520, %t.2503, !dbg !11
  %t.2522 = and i1 %t.2521, %t.2510, !dbg !11
  %t.2523 = and i1 %t.2522, %t.2517, !dbg !11
  %t.2524 = and i1 %t.2523, %t.2518, !dbg !11
  br i1 %t.2524, label %choose.taken.2525, label %choose.missed.2526, !dbg !11
choose.taken.2525:
  %t.2528 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2529 = zext i32 %t.2528 to i64, !dbg !11
  %t.2530 = mul i64 %t.2529, 64, !dbg !11
  %t.2531 = add i64 %t.2530, 40, !dbg !11
  %t.2532 = icmp ult i64 %t.2531, %out_n0, !dbg !11
  %t.2533 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2534 = zext i32 %t.2533 to i64, !dbg !11
  %t.2535 = mul i64 %t.2534, 64, !dbg !11
  %t.2536 = add i64 %t.2535, %t.534, !dbg !11
  %t.2537 = icmp ult i64 %t.2536, %out_n1, !dbg !11
  %t.2538 = mul i64 %t.2531, %out_s0, !dbg !11
  %t.2539 = add i64 %out_off, %t.2538, !dbg !11
  %t.2540 = mul i64 %t.2536, %out_s1, !dbg !11
  %t.2541 = add i64 %t.2539, %t.2540, !dbg !11
  %t.2542 = mul i64 %t.2541, 4, !dbg !11
  %t.2543 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2542, !dbg !11
  %t.2544 = bitcast i8 addrspace(1)* %t.2543 to float addrspace(1)*, !dbg !11
  %t.2545 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !11
  %t.2546 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2547 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2545, float addrspace(1)* %t.2544, <2 x i64> %t.2546, <2 x i64> %t.2547, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2527, !dbg !11
choose.missed.2526:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2548 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !11
  %t.2549 = mul i64 %t.515, 32, !dbg !11
  %t.2550 = mul i64 0, 4, !dbg !11
  %t.2551 = add i64 %t.2549, %t.2550, !dbg !11
  %t.2552 = lshr i64 %t.2551, 2, !dbg !11
  %t.2553 = and i64 %t.2551, 3, !dbg !11
  %t.2554 = shl i64 %t.2552, 2, !dbg !11
  %t.2555 = add i64 %t.2554, %t.2553, !dbg !11
  %t.2556 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2555, !dbg !11
  %t.2557 = bitcast i8 addrspace(3)* %t.2556 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2548, float addrspace(3)* %t.2557, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2558 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2559 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2560 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2561 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2562 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2563 = mul i32 %t.2559, %t.2561, !dbg !11
  %t.2564 = mul i32 %t.2560, %t.2561, !dbg !11
  %t.2565 = mul i32 %t.2564, %t.2562, !dbg !11
  %t.2566 = add i32 %t.2558, %t.2563, !dbg !11
  %t.2567 = add i32 %t.2566, %t.2565, !dbg !11
  %t.2568 = zext i32 %t.2567 to i64, !dbg !11
  %t.2569 = and i64 %t.2568, 31, !dbg !11
  %t.2570 = lshr i64 %t.2568, 5, !dbg !11
  %t.2571 = add i64 %t.2569, 0, !dbg !11
  %t.2572 = lshr i64 %t.2571, 3, !dbg !11
  %t.2573 = and i64 %t.2571, 7, !dbg !11
  %t.2574 = add i64 %t.515, %t.2572, !dbg !11
  %t.2575 = mul i64 %t.2574, 32, !dbg !11
  %t.2576 = mul i64 %t.2573, 4, !dbg !11
  %t.2577 = add i64 %t.2575, %t.2576, !dbg !11
  %t.2578 = lshr i64 %t.2577, 2, !dbg !11
  %t.2579 = and i64 %t.2577, 3, !dbg !11
  %t.2580 = shl i64 %t.2578, 2, !dbg !11
  %t.2581 = add i64 %t.2580, %t.2579, !dbg !11
  %t.2582 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2581, !dbg !11
  %t.2583 = bitcast i8 addrspace(3)* %t.2582 to float addrspace(3)*, !dbg !11
  %t.2584 = add i64 40, %t.2572, !dbg !11
  %t.2585 = add i64 %t.534, %t.2573, !dbg !11
  %t.2586 = load float, float addrspace(3)* %t.2583, align 4, !dbg !11
  %t.2587 = icmp sle i64 %t.516, %t.2584, !dbg !11
  %t.2588 = icmp slt i64 %t.2584, %t.517, !dbg !11
  %t.2589 = icmp sle i64 %t.518, %t.2585, !dbg !11
  %t.2590 = icmp slt i64 %t.2585, %t.519, !dbg !11
  %t.2591 = and i1 %t.2587, %t.2588, !dbg !11
  %t.2592 = and i1 %t.2591, %t.2589, !dbg !11
  %t.2593 = and i1 %t.2592, %t.2590, !dbg !11
  %t.2594 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2595 = zext i32 %t.2594 to i64, !dbg !11
  %t.2596 = mul i64 %t.2595, 64, !dbg !11
  %t.2597 = add i64 %t.2596, %t.2584, !dbg !11
  %t.2598 = icmp ult i64 %t.2597, %out_n0, !dbg !11
  %t.2599 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2600 = zext i32 %t.2599 to i64, !dbg !11
  %t.2601 = mul i64 %t.2600, 64, !dbg !11
  %t.2602 = add i64 %t.2601, %t.2585, !dbg !11
  %t.2603 = icmp ult i64 %t.2602, %out_n1, !dbg !11
  %t.2604 = and i1 %t.2593, %t.2598, !dbg !11
  %t.2605 = and i1 %t.2604, %t.2603, !dbg !11
  br i1 %t.2605, label %guard.taken.2606, label %guard.skip.2607, !dbg !11
guard.taken.2606:
  %t.2608 = mul i64 %t.2597, %out_s0, !dbg !11
  %t.2609 = add i64 %out_off, %t.2608, !dbg !11
  %t.2610 = mul i64 %t.2602, %out_s1, !dbg !11
  %t.2611 = add i64 %t.2609, %t.2610, !dbg !11
  %t.2612 = mul i64 %t.2611, 4, !dbg !11
  %t.2613 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2612, !dbg !11
  %t.2614 = bitcast i8 addrspace(1)* %t.2613 to float addrspace(1)*, !dbg !11
  store float %t.2586, float addrspace(1)* %t.2614, align 4, !dbg !11
  br label %guard.skip.2607, !dbg !11
guard.skip.2607:
  %t.2615 = add i64 %t.2569, 32, !dbg !11
  %t.2616 = lshr i64 %t.2615, 3, !dbg !11
  %t.2617 = and i64 %t.2615, 7, !dbg !11
  %t.2618 = add i64 %t.515, %t.2616, !dbg !11
  %t.2619 = mul i64 %t.2618, 32, !dbg !11
  %t.2620 = mul i64 %t.2617, 4, !dbg !11
  %t.2621 = add i64 %t.2619, %t.2620, !dbg !11
  %t.2622 = lshr i64 %t.2621, 2, !dbg !11
  %t.2623 = and i64 %t.2621, 3, !dbg !11
  %t.2624 = shl i64 %t.2622, 2, !dbg !11
  %t.2625 = add i64 %t.2624, %t.2623, !dbg !11
  %t.2626 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2625, !dbg !11
  %t.2627 = bitcast i8 addrspace(3)* %t.2626 to float addrspace(3)*, !dbg !11
  %t.2628 = add i64 40, %t.2616, !dbg !11
  %t.2629 = add i64 %t.534, %t.2617, !dbg !11
  %t.2630 = load float, float addrspace(3)* %t.2627, align 4, !dbg !11
  %t.2631 = icmp sle i64 %t.516, %t.2628, !dbg !11
  %t.2632 = icmp slt i64 %t.2628, %t.517, !dbg !11
  %t.2633 = icmp sle i64 %t.518, %t.2629, !dbg !11
  %t.2634 = icmp slt i64 %t.2629, %t.519, !dbg !11
  %t.2635 = and i1 %t.2631, %t.2632, !dbg !11
  %t.2636 = and i1 %t.2635, %t.2633, !dbg !11
  %t.2637 = and i1 %t.2636, %t.2634, !dbg !11
  %t.2638 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2639 = zext i32 %t.2638 to i64, !dbg !11
  %t.2640 = mul i64 %t.2639, 64, !dbg !11
  %t.2641 = add i64 %t.2640, %t.2628, !dbg !11
  %t.2642 = icmp ult i64 %t.2641, %out_n0, !dbg !11
  %t.2643 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2644 = zext i32 %t.2643 to i64, !dbg !11
  %t.2645 = mul i64 %t.2644, 64, !dbg !11
  %t.2646 = add i64 %t.2645, %t.2629, !dbg !11
  %t.2647 = icmp ult i64 %t.2646, %out_n1, !dbg !11
  %t.2648 = and i1 %t.2637, %t.2642, !dbg !11
  %t.2649 = and i1 %t.2648, %t.2647, !dbg !11
  br i1 %t.2649, label %guard.taken.2650, label %guard.skip.2651, !dbg !11
guard.taken.2650:
  %t.2652 = mul i64 %t.2641, %out_s0, !dbg !11
  %t.2653 = add i64 %out_off, %t.2652, !dbg !11
  %t.2654 = mul i64 %t.2646, %out_s1, !dbg !11
  %t.2655 = add i64 %t.2653, %t.2654, !dbg !11
  %t.2656 = mul i64 %t.2655, 4, !dbg !11
  %t.2657 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2656, !dbg !11
  %t.2658 = bitcast i8 addrspace(1)* %t.2657 to float addrspace(1)*, !dbg !11
  store float %t.2630, float addrspace(1)* %t.2658, align 4, !dbg !11
  br label %guard.skip.2651, !dbg !11
guard.skip.2651:
  br label %choose.end.2527, !dbg !11
choose.end.2527:
  %t.2659 = add i64 48, 7, !dbg !11
  %t.2660 = add i64 %t.533, 7, !dbg !11
  %t.2661 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2662 = zext i32 %t.2661 to i64, !dbg !11
  %t.2663 = mul i64 %t.2662, 64, !dbg !11
  %t.2664 = add i64 %t.2663, 48, !dbg !11
  %t.2665 = icmp ult i64 %t.2664, %out_n0, !dbg !11
  %t.2666 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2667 = zext i32 %t.2666 to i64, !dbg !11
  %t.2668 = mul i64 %t.2667, 64, !dbg !11
  %t.2669 = add i64 %t.2668, %t.533, !dbg !11
  %t.2670 = icmp ult i64 %t.2669, %out_n1, !dbg !11
  %t.2671 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2672 = zext i32 %t.2671 to i64, !dbg !11
  %t.2673 = mul i64 %t.2672, 64, !dbg !11
  %t.2674 = add i64 %t.2673, %t.2659, !dbg !11
  %t.2675 = icmp ult i64 %t.2674, %out_n0, !dbg !11
  %t.2676 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2677 = zext i32 %t.2676 to i64, !dbg !11
  %t.2678 = mul i64 %t.2677, 64, !dbg !11
  %t.2679 = add i64 %t.2678, %t.2660, !dbg !11
  %t.2680 = icmp ult i64 %t.2679, %out_n1, !dbg !11
  %t.2681 = icmp sle i64 %t.516, 48, !dbg !11
  %t.2682 = icmp slt i64 48, %t.517, !dbg !11
  %t.2683 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.2684 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.2685 = and i1 %t.2681, %t.2682, !dbg !11
  %t.2686 = and i1 %t.2685, %t.2683, !dbg !11
  %t.2687 = and i1 %t.2686, %t.2684, !dbg !11
  %t.2688 = icmp sle i64 %t.516, %t.2659, !dbg !11
  %t.2689 = icmp slt i64 %t.2659, %t.517, !dbg !11
  %t.2690 = icmp sle i64 %t.518, %t.2660, !dbg !11
  %t.2691 = icmp slt i64 %t.2660, %t.519, !dbg !11
  %t.2692 = and i1 %t.2688, %t.2689, !dbg !11
  %t.2693 = and i1 %t.2692, %t.2690, !dbg !11
  %t.2694 = and i1 %t.2693, %t.2691, !dbg !11
  %t.2695 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2696 = and i1 %t.2665, %t.2670, !dbg !11
  %t.2697 = and i1 %t.2696, %t.2675, !dbg !11
  %t.2698 = and i1 %t.2697, %t.2680, !dbg !11
  %t.2699 = and i1 %t.2698, %t.2687, !dbg !11
  %t.2700 = and i1 %t.2699, %t.2694, !dbg !11
  %t.2701 = and i1 %t.2700, %t.2695, !dbg !11
  br i1 %t.2701, label %choose.taken.2702, label %choose.missed.2703, !dbg !11
choose.taken.2702:
  %t.2705 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2706 = zext i32 %t.2705 to i64, !dbg !11
  %t.2707 = mul i64 %t.2706, 64, !dbg !11
  %t.2708 = add i64 %t.2707, 48, !dbg !11
  %t.2709 = icmp ult i64 %t.2708, %out_n0, !dbg !11
  %t.2710 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2711 = zext i32 %t.2710 to i64, !dbg !11
  %t.2712 = mul i64 %t.2711, 64, !dbg !11
  %t.2713 = add i64 %t.2712, %t.533, !dbg !11
  %t.2714 = icmp ult i64 %t.2713, %out_n1, !dbg !11
  %t.2715 = mul i64 %t.2708, %out_s0, !dbg !11
  %t.2716 = add i64 %out_off, %t.2715, !dbg !11
  %t.2717 = mul i64 %t.2713, %out_s1, !dbg !11
  %t.2718 = add i64 %t.2716, %t.2717, !dbg !11
  %t.2719 = mul i64 %t.2718, 4, !dbg !11
  %t.2720 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2719, !dbg !11
  %t.2721 = bitcast i8 addrspace(1)* %t.2720 to float addrspace(1)*, !dbg !11
  %t.2722 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !11
  %t.2723 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2724 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2722, float addrspace(1)* %t.2721, <2 x i64> %t.2723, <2 x i64> %t.2724, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2704, !dbg !11
choose.missed.2703:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2725 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !11
  %t.2726 = mul i64 %t.515, 32, !dbg !11
  %t.2727 = mul i64 0, 4, !dbg !11
  %t.2728 = add i64 %t.2726, %t.2727, !dbg !11
  %t.2729 = lshr i64 %t.2728, 2, !dbg !11
  %t.2730 = and i64 %t.2728, 3, !dbg !11
  %t.2731 = shl i64 %t.2729, 2, !dbg !11
  %t.2732 = add i64 %t.2731, %t.2730, !dbg !11
  %t.2733 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2732, !dbg !11
  %t.2734 = bitcast i8 addrspace(3)* %t.2733 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2725, float addrspace(3)* %t.2734, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2735 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2736 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2737 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2738 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2739 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2740 = mul i32 %t.2736, %t.2738, !dbg !11
  %t.2741 = mul i32 %t.2737, %t.2738, !dbg !11
  %t.2742 = mul i32 %t.2741, %t.2739, !dbg !11
  %t.2743 = add i32 %t.2735, %t.2740, !dbg !11
  %t.2744 = add i32 %t.2743, %t.2742, !dbg !11
  %t.2745 = zext i32 %t.2744 to i64, !dbg !11
  %t.2746 = and i64 %t.2745, 31, !dbg !11
  %t.2747 = lshr i64 %t.2745, 5, !dbg !11
  %t.2748 = add i64 %t.2746, 0, !dbg !11
  %t.2749 = lshr i64 %t.2748, 3, !dbg !11
  %t.2750 = and i64 %t.2748, 7, !dbg !11
  %t.2751 = add i64 %t.515, %t.2749, !dbg !11
  %t.2752 = mul i64 %t.2751, 32, !dbg !11
  %t.2753 = mul i64 %t.2750, 4, !dbg !11
  %t.2754 = add i64 %t.2752, %t.2753, !dbg !11
  %t.2755 = lshr i64 %t.2754, 2, !dbg !11
  %t.2756 = and i64 %t.2754, 3, !dbg !11
  %t.2757 = shl i64 %t.2755, 2, !dbg !11
  %t.2758 = add i64 %t.2757, %t.2756, !dbg !11
  %t.2759 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2758, !dbg !11
  %t.2760 = bitcast i8 addrspace(3)* %t.2759 to float addrspace(3)*, !dbg !11
  %t.2761 = add i64 48, %t.2749, !dbg !11
  %t.2762 = add i64 %t.533, %t.2750, !dbg !11
  %t.2763 = load float, float addrspace(3)* %t.2760, align 4, !dbg !11
  %t.2764 = icmp sle i64 %t.516, %t.2761, !dbg !11
  %t.2765 = icmp slt i64 %t.2761, %t.517, !dbg !11
  %t.2766 = icmp sle i64 %t.518, %t.2762, !dbg !11
  %t.2767 = icmp slt i64 %t.2762, %t.519, !dbg !11
  %t.2768 = and i1 %t.2764, %t.2765, !dbg !11
  %t.2769 = and i1 %t.2768, %t.2766, !dbg !11
  %t.2770 = and i1 %t.2769, %t.2767, !dbg !11
  %t.2771 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2772 = zext i32 %t.2771 to i64, !dbg !11
  %t.2773 = mul i64 %t.2772, 64, !dbg !11
  %t.2774 = add i64 %t.2773, %t.2761, !dbg !11
  %t.2775 = icmp ult i64 %t.2774, %out_n0, !dbg !11
  %t.2776 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2777 = zext i32 %t.2776 to i64, !dbg !11
  %t.2778 = mul i64 %t.2777, 64, !dbg !11
  %t.2779 = add i64 %t.2778, %t.2762, !dbg !11
  %t.2780 = icmp ult i64 %t.2779, %out_n1, !dbg !11
  %t.2781 = and i1 %t.2770, %t.2775, !dbg !11
  %t.2782 = and i1 %t.2781, %t.2780, !dbg !11
  br i1 %t.2782, label %guard.taken.2783, label %guard.skip.2784, !dbg !11
guard.taken.2783:
  %t.2785 = mul i64 %t.2774, %out_s0, !dbg !11
  %t.2786 = add i64 %out_off, %t.2785, !dbg !11
  %t.2787 = mul i64 %t.2779, %out_s1, !dbg !11
  %t.2788 = add i64 %t.2786, %t.2787, !dbg !11
  %t.2789 = mul i64 %t.2788, 4, !dbg !11
  %t.2790 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2789, !dbg !11
  %t.2791 = bitcast i8 addrspace(1)* %t.2790 to float addrspace(1)*, !dbg !11
  store float %t.2763, float addrspace(1)* %t.2791, align 4, !dbg !11
  br label %guard.skip.2784, !dbg !11
guard.skip.2784:
  %t.2792 = add i64 %t.2746, 32, !dbg !11
  %t.2793 = lshr i64 %t.2792, 3, !dbg !11
  %t.2794 = and i64 %t.2792, 7, !dbg !11
  %t.2795 = add i64 %t.515, %t.2793, !dbg !11
  %t.2796 = mul i64 %t.2795, 32, !dbg !11
  %t.2797 = mul i64 %t.2794, 4, !dbg !11
  %t.2798 = add i64 %t.2796, %t.2797, !dbg !11
  %t.2799 = lshr i64 %t.2798, 2, !dbg !11
  %t.2800 = and i64 %t.2798, 3, !dbg !11
  %t.2801 = shl i64 %t.2799, 2, !dbg !11
  %t.2802 = add i64 %t.2801, %t.2800, !dbg !11
  %t.2803 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2802, !dbg !11
  %t.2804 = bitcast i8 addrspace(3)* %t.2803 to float addrspace(3)*, !dbg !11
  %t.2805 = add i64 48, %t.2793, !dbg !11
  %t.2806 = add i64 %t.533, %t.2794, !dbg !11
  %t.2807 = load float, float addrspace(3)* %t.2804, align 4, !dbg !11
  %t.2808 = icmp sle i64 %t.516, %t.2805, !dbg !11
  %t.2809 = icmp slt i64 %t.2805, %t.517, !dbg !11
  %t.2810 = icmp sle i64 %t.518, %t.2806, !dbg !11
  %t.2811 = icmp slt i64 %t.2806, %t.519, !dbg !11
  %t.2812 = and i1 %t.2808, %t.2809, !dbg !11
  %t.2813 = and i1 %t.2812, %t.2810, !dbg !11
  %t.2814 = and i1 %t.2813, %t.2811, !dbg !11
  %t.2815 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2816 = zext i32 %t.2815 to i64, !dbg !11
  %t.2817 = mul i64 %t.2816, 64, !dbg !11
  %t.2818 = add i64 %t.2817, %t.2805, !dbg !11
  %t.2819 = icmp ult i64 %t.2818, %out_n0, !dbg !11
  %t.2820 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2821 = zext i32 %t.2820 to i64, !dbg !11
  %t.2822 = mul i64 %t.2821, 64, !dbg !11
  %t.2823 = add i64 %t.2822, %t.2806, !dbg !11
  %t.2824 = icmp ult i64 %t.2823, %out_n1, !dbg !11
  %t.2825 = and i1 %t.2814, %t.2819, !dbg !11
  %t.2826 = and i1 %t.2825, %t.2824, !dbg !11
  br i1 %t.2826, label %guard.taken.2827, label %guard.skip.2828, !dbg !11
guard.taken.2827:
  %t.2829 = mul i64 %t.2818, %out_s0, !dbg !11
  %t.2830 = add i64 %out_off, %t.2829, !dbg !11
  %t.2831 = mul i64 %t.2823, %out_s1, !dbg !11
  %t.2832 = add i64 %t.2830, %t.2831, !dbg !11
  %t.2833 = mul i64 %t.2832, 4, !dbg !11
  %t.2834 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2833, !dbg !11
  %t.2835 = bitcast i8 addrspace(1)* %t.2834 to float addrspace(1)*, !dbg !11
  store float %t.2807, float addrspace(1)* %t.2835, align 4, !dbg !11
  br label %guard.skip.2828, !dbg !11
guard.skip.2828:
  br label %choose.end.2704, !dbg !11
choose.end.2704:
  %t.2836 = add i64 56, 7, !dbg !11
  %t.2837 = add i64 %t.533, 7, !dbg !11
  %t.2838 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2839 = zext i32 %t.2838 to i64, !dbg !11
  %t.2840 = mul i64 %t.2839, 64, !dbg !11
  %t.2841 = add i64 %t.2840, 56, !dbg !11
  %t.2842 = icmp ult i64 %t.2841, %out_n0, !dbg !11
  %t.2843 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2844 = zext i32 %t.2843 to i64, !dbg !11
  %t.2845 = mul i64 %t.2844, 64, !dbg !11
  %t.2846 = add i64 %t.2845, %t.533, !dbg !11
  %t.2847 = icmp ult i64 %t.2846, %out_n1, !dbg !11
  %t.2848 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2849 = zext i32 %t.2848 to i64, !dbg !11
  %t.2850 = mul i64 %t.2849, 64, !dbg !11
  %t.2851 = add i64 %t.2850, %t.2836, !dbg !11
  %t.2852 = icmp ult i64 %t.2851, %out_n0, !dbg !11
  %t.2853 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2854 = zext i32 %t.2853 to i64, !dbg !11
  %t.2855 = mul i64 %t.2854, 64, !dbg !11
  %t.2856 = add i64 %t.2855, %t.2837, !dbg !11
  %t.2857 = icmp ult i64 %t.2856, %out_n1, !dbg !11
  %t.2858 = icmp sle i64 %t.516, 56, !dbg !11
  %t.2859 = icmp slt i64 56, %t.517, !dbg !11
  %t.2860 = icmp sle i64 %t.518, %t.533, !dbg !11
  %t.2861 = icmp slt i64 %t.533, %t.519, !dbg !11
  %t.2862 = and i1 %t.2858, %t.2859, !dbg !11
  %t.2863 = and i1 %t.2862, %t.2860, !dbg !11
  %t.2864 = and i1 %t.2863, %t.2861, !dbg !11
  %t.2865 = icmp sle i64 %t.516, %t.2836, !dbg !11
  %t.2866 = icmp slt i64 %t.2836, %t.517, !dbg !11
  %t.2867 = icmp sle i64 %t.518, %t.2837, !dbg !11
  %t.2868 = icmp slt i64 %t.2837, %t.519, !dbg !11
  %t.2869 = and i1 %t.2865, %t.2866, !dbg !11
  %t.2870 = and i1 %t.2869, %t.2867, !dbg !11
  %t.2871 = and i1 %t.2870, %t.2868, !dbg !11
  %t.2872 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2873 = and i1 %t.2842, %t.2847, !dbg !11
  %t.2874 = and i1 %t.2873, %t.2852, !dbg !11
  %t.2875 = and i1 %t.2874, %t.2857, !dbg !11
  %t.2876 = and i1 %t.2875, %t.2864, !dbg !11
  %t.2877 = and i1 %t.2876, %t.2871, !dbg !11
  %t.2878 = and i1 %t.2877, %t.2872, !dbg !11
  br i1 %t.2878, label %choose.taken.2879, label %choose.missed.2880, !dbg !11
choose.taken.2879:
  %t.2882 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2883 = zext i32 %t.2882 to i64, !dbg !11
  %t.2884 = mul i64 %t.2883, 64, !dbg !11
  %t.2885 = add i64 %t.2884, 56, !dbg !11
  %t.2886 = icmp ult i64 %t.2885, %out_n0, !dbg !11
  %t.2887 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2888 = zext i32 %t.2887 to i64, !dbg !11
  %t.2889 = mul i64 %t.2888, 64, !dbg !11
  %t.2890 = add i64 %t.2889, %t.533, !dbg !11
  %t.2891 = icmp ult i64 %t.2890, %out_n1, !dbg !11
  %t.2892 = mul i64 %t.2885, %out_s0, !dbg !11
  %t.2893 = add i64 %out_off, %t.2892, !dbg !11
  %t.2894 = mul i64 %t.2890, %out_s1, !dbg !11
  %t.2895 = add i64 %t.2893, %t.2894, !dbg !11
  %t.2896 = mul i64 %t.2895, 4, !dbg !11
  %t.2897 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2896, !dbg !11
  %t.2898 = bitcast i8 addrspace(1)* %t.2897 to float addrspace(1)*, !dbg !11
  %t.2899 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !11
  %t.2900 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2901 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2899, float addrspace(1)* %t.2898, <2 x i64> %t.2900, <2 x i64> %t.2901, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2881, !dbg !11
choose.missed.2880:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2902 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !11
  %t.2903 = mul i64 %t.515, 32, !dbg !11
  %t.2904 = mul i64 0, 4, !dbg !11
  %t.2905 = add i64 %t.2903, %t.2904, !dbg !11
  %t.2906 = lshr i64 %t.2905, 2, !dbg !11
  %t.2907 = and i64 %t.2905, 3, !dbg !11
  %t.2908 = shl i64 %t.2906, 2, !dbg !11
  %t.2909 = add i64 %t.2908, %t.2907, !dbg !11
  %t.2910 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2909, !dbg !11
  %t.2911 = bitcast i8 addrspace(3)* %t.2910 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2902, float addrspace(3)* %t.2911, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2912 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2913 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2914 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2915 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2916 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2917 = mul i32 %t.2913, %t.2915, !dbg !11
  %t.2918 = mul i32 %t.2914, %t.2915, !dbg !11
  %t.2919 = mul i32 %t.2918, %t.2916, !dbg !11
  %t.2920 = add i32 %t.2912, %t.2917, !dbg !11
  %t.2921 = add i32 %t.2920, %t.2919, !dbg !11
  %t.2922 = zext i32 %t.2921 to i64, !dbg !11
  %t.2923 = and i64 %t.2922, 31, !dbg !11
  %t.2924 = lshr i64 %t.2922, 5, !dbg !11
  %t.2925 = add i64 %t.2923, 0, !dbg !11
  %t.2926 = lshr i64 %t.2925, 3, !dbg !11
  %t.2927 = and i64 %t.2925, 7, !dbg !11
  %t.2928 = add i64 %t.515, %t.2926, !dbg !11
  %t.2929 = mul i64 %t.2928, 32, !dbg !11
  %t.2930 = mul i64 %t.2927, 4, !dbg !11
  %t.2931 = add i64 %t.2929, %t.2930, !dbg !11
  %t.2932 = lshr i64 %t.2931, 2, !dbg !11
  %t.2933 = and i64 %t.2931, 3, !dbg !11
  %t.2934 = shl i64 %t.2932, 2, !dbg !11
  %t.2935 = add i64 %t.2934, %t.2933, !dbg !11
  %t.2936 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2935, !dbg !11
  %t.2937 = bitcast i8 addrspace(3)* %t.2936 to float addrspace(3)*, !dbg !11
  %t.2938 = add i64 56, %t.2926, !dbg !11
  %t.2939 = add i64 %t.533, %t.2927, !dbg !11
  %t.2940 = load float, float addrspace(3)* %t.2937, align 4, !dbg !11
  %t.2941 = icmp sle i64 %t.516, %t.2938, !dbg !11
  %t.2942 = icmp slt i64 %t.2938, %t.517, !dbg !11
  %t.2943 = icmp sle i64 %t.518, %t.2939, !dbg !11
  %t.2944 = icmp slt i64 %t.2939, %t.519, !dbg !11
  %t.2945 = and i1 %t.2941, %t.2942, !dbg !11
  %t.2946 = and i1 %t.2945, %t.2943, !dbg !11
  %t.2947 = and i1 %t.2946, %t.2944, !dbg !11
  %t.2948 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2949 = zext i32 %t.2948 to i64, !dbg !11
  %t.2950 = mul i64 %t.2949, 64, !dbg !11
  %t.2951 = add i64 %t.2950, %t.2938, !dbg !11
  %t.2952 = icmp ult i64 %t.2951, %out_n0, !dbg !11
  %t.2953 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2954 = zext i32 %t.2953 to i64, !dbg !11
  %t.2955 = mul i64 %t.2954, 64, !dbg !11
  %t.2956 = add i64 %t.2955, %t.2939, !dbg !11
  %t.2957 = icmp ult i64 %t.2956, %out_n1, !dbg !11
  %t.2958 = and i1 %t.2947, %t.2952, !dbg !11
  %t.2959 = and i1 %t.2958, %t.2957, !dbg !11
  br i1 %t.2959, label %guard.taken.2960, label %guard.skip.2961, !dbg !11
guard.taken.2960:
  %t.2962 = mul i64 %t.2951, %out_s0, !dbg !11
  %t.2963 = add i64 %out_off, %t.2962, !dbg !11
  %t.2964 = mul i64 %t.2956, %out_s1, !dbg !11
  %t.2965 = add i64 %t.2963, %t.2964, !dbg !11
  %t.2966 = mul i64 %t.2965, 4, !dbg !11
  %t.2967 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2966, !dbg !11
  %t.2968 = bitcast i8 addrspace(1)* %t.2967 to float addrspace(1)*, !dbg !11
  store float %t.2940, float addrspace(1)* %t.2968, align 4, !dbg !11
  br label %guard.skip.2961, !dbg !11
guard.skip.2961:
  %t.2969 = add i64 %t.2923, 32, !dbg !11
  %t.2970 = lshr i64 %t.2969, 3, !dbg !11
  %t.2971 = and i64 %t.2969, 7, !dbg !11
  %t.2972 = add i64 %t.515, %t.2970, !dbg !11
  %t.2973 = mul i64 %t.2972, 32, !dbg !11
  %t.2974 = mul i64 %t.2971, 4, !dbg !11
  %t.2975 = add i64 %t.2973, %t.2974, !dbg !11
  %t.2976 = lshr i64 %t.2975, 2, !dbg !11
  %t.2977 = and i64 %t.2975, 3, !dbg !11
  %t.2978 = shl i64 %t.2976, 2, !dbg !11
  %t.2979 = add i64 %t.2978, %t.2977, !dbg !11
  %t.2980 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.2979, !dbg !11
  %t.2981 = bitcast i8 addrspace(3)* %t.2980 to float addrspace(3)*, !dbg !11
  %t.2982 = add i64 56, %t.2970, !dbg !11
  %t.2983 = add i64 %t.533, %t.2971, !dbg !11
  %t.2984 = load float, float addrspace(3)* %t.2981, align 4, !dbg !11
  %t.2985 = icmp sle i64 %t.516, %t.2982, !dbg !11
  %t.2986 = icmp slt i64 %t.2982, %t.517, !dbg !11
  %t.2987 = icmp sle i64 %t.518, %t.2983, !dbg !11
  %t.2988 = icmp slt i64 %t.2983, %t.519, !dbg !11
  %t.2989 = and i1 %t.2985, %t.2986, !dbg !11
  %t.2990 = and i1 %t.2989, %t.2987, !dbg !11
  %t.2991 = and i1 %t.2990, %t.2988, !dbg !11
  %t.2992 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2993 = zext i32 %t.2992 to i64, !dbg !11
  %t.2994 = mul i64 %t.2993, 64, !dbg !11
  %t.2995 = add i64 %t.2994, %t.2982, !dbg !11
  %t.2996 = icmp ult i64 %t.2995, %out_n0, !dbg !11
  %t.2997 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2998 = zext i32 %t.2997 to i64, !dbg !11
  %t.2999 = mul i64 %t.2998, 64, !dbg !11
  %t.3000 = add i64 %t.2999, %t.2983, !dbg !11
  %t.3001 = icmp ult i64 %t.3000, %out_n1, !dbg !11
  %t.3002 = and i1 %t.2991, %t.2996, !dbg !11
  %t.3003 = and i1 %t.3002, %t.3001, !dbg !11
  br i1 %t.3003, label %guard.taken.3004, label %guard.skip.3005, !dbg !11
guard.taken.3004:
  %t.3006 = mul i64 %t.2995, %out_s0, !dbg !11
  %t.3007 = add i64 %out_off, %t.3006, !dbg !11
  %t.3008 = mul i64 %t.3000, %out_s1, !dbg !11
  %t.3009 = add i64 %t.3007, %t.3008, !dbg !11
  %t.3010 = mul i64 %t.3009, 4, !dbg !11
  %t.3011 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3010, !dbg !11
  %t.3012 = bitcast i8 addrspace(1)* %t.3011 to float addrspace(1)*, !dbg !11
  store float %t.2984, float addrspace(1)* %t.3012, align 4, !dbg !11
  br label %guard.skip.3005, !dbg !11
guard.skip.3005:
  br label %choose.end.2881, !dbg !11
choose.end.2881:
  %t.3013 = add i64 48, 7, !dbg !11
  %t.3014 = add i64 %t.534, 7, !dbg !11
  %t.3015 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3016 = zext i32 %t.3015 to i64, !dbg !11
  %t.3017 = mul i64 %t.3016, 64, !dbg !11
  %t.3018 = add i64 %t.3017, 48, !dbg !11
  %t.3019 = icmp ult i64 %t.3018, %out_n0, !dbg !11
  %t.3020 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3021 = zext i32 %t.3020 to i64, !dbg !11
  %t.3022 = mul i64 %t.3021, 64, !dbg !11
  %t.3023 = add i64 %t.3022, %t.534, !dbg !11
  %t.3024 = icmp ult i64 %t.3023, %out_n1, !dbg !11
  %t.3025 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3026 = zext i32 %t.3025 to i64, !dbg !11
  %t.3027 = mul i64 %t.3026, 64, !dbg !11
  %t.3028 = add i64 %t.3027, %t.3013, !dbg !11
  %t.3029 = icmp ult i64 %t.3028, %out_n0, !dbg !11
  %t.3030 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3031 = zext i32 %t.3030 to i64, !dbg !11
  %t.3032 = mul i64 %t.3031, 64, !dbg !11
  %t.3033 = add i64 %t.3032, %t.3014, !dbg !11
  %t.3034 = icmp ult i64 %t.3033, %out_n1, !dbg !11
  %t.3035 = icmp sle i64 %t.516, 48, !dbg !11
  %t.3036 = icmp slt i64 48, %t.517, !dbg !11
  %t.3037 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.3038 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.3039 = and i1 %t.3035, %t.3036, !dbg !11
  %t.3040 = and i1 %t.3039, %t.3037, !dbg !11
  %t.3041 = and i1 %t.3040, %t.3038, !dbg !11
  %t.3042 = icmp sle i64 %t.516, %t.3013, !dbg !11
  %t.3043 = icmp slt i64 %t.3013, %t.517, !dbg !11
  %t.3044 = icmp sle i64 %t.518, %t.3014, !dbg !11
  %t.3045 = icmp slt i64 %t.3014, %t.519, !dbg !11
  %t.3046 = and i1 %t.3042, %t.3043, !dbg !11
  %t.3047 = and i1 %t.3046, %t.3044, !dbg !11
  %t.3048 = and i1 %t.3047, %t.3045, !dbg !11
  %t.3049 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3050 = and i1 %t.3019, %t.3024, !dbg !11
  %t.3051 = and i1 %t.3050, %t.3029, !dbg !11
  %t.3052 = and i1 %t.3051, %t.3034, !dbg !11
  %t.3053 = and i1 %t.3052, %t.3041, !dbg !11
  %t.3054 = and i1 %t.3053, %t.3048, !dbg !11
  %t.3055 = and i1 %t.3054, %t.3049, !dbg !11
  br i1 %t.3055, label %choose.taken.3056, label %choose.missed.3057, !dbg !11
choose.taken.3056:
  %t.3059 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3060 = zext i32 %t.3059 to i64, !dbg !11
  %t.3061 = mul i64 %t.3060, 64, !dbg !11
  %t.3062 = add i64 %t.3061, 48, !dbg !11
  %t.3063 = icmp ult i64 %t.3062, %out_n0, !dbg !11
  %t.3064 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3065 = zext i32 %t.3064 to i64, !dbg !11
  %t.3066 = mul i64 %t.3065, 64, !dbg !11
  %t.3067 = add i64 %t.3066, %t.534, !dbg !11
  %t.3068 = icmp ult i64 %t.3067, %out_n1, !dbg !11
  %t.3069 = mul i64 %t.3062, %out_s0, !dbg !11
  %t.3070 = add i64 %out_off, %t.3069, !dbg !11
  %t.3071 = mul i64 %t.3067, %out_s1, !dbg !11
  %t.3072 = add i64 %t.3070, %t.3071, !dbg !11
  %t.3073 = mul i64 %t.3072, 4, !dbg !11
  %t.3074 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3073, !dbg !11
  %t.3075 = bitcast i8 addrspace(1)* %t.3074 to float addrspace(1)*, !dbg !11
  %t.3076 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !11
  %t.3077 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3078 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3076, float addrspace(1)* %t.3075, <2 x i64> %t.3077, <2 x i64> %t.3078, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3058, !dbg !11
choose.missed.3057:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3079 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !11
  %t.3080 = mul i64 %t.515, 32, !dbg !11
  %t.3081 = mul i64 0, 4, !dbg !11
  %t.3082 = add i64 %t.3080, %t.3081, !dbg !11
  %t.3083 = lshr i64 %t.3082, 2, !dbg !11
  %t.3084 = and i64 %t.3082, 3, !dbg !11
  %t.3085 = shl i64 %t.3083, 2, !dbg !11
  %t.3086 = add i64 %t.3085, %t.3084, !dbg !11
  %t.3087 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3086, !dbg !11
  %t.3088 = bitcast i8 addrspace(3)* %t.3087 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3079, float addrspace(3)* %t.3088, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3089 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3090 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3091 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3092 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3093 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3094 = mul i32 %t.3090, %t.3092, !dbg !11
  %t.3095 = mul i32 %t.3091, %t.3092, !dbg !11
  %t.3096 = mul i32 %t.3095, %t.3093, !dbg !11
  %t.3097 = add i32 %t.3089, %t.3094, !dbg !11
  %t.3098 = add i32 %t.3097, %t.3096, !dbg !11
  %t.3099 = zext i32 %t.3098 to i64, !dbg !11
  %t.3100 = and i64 %t.3099, 31, !dbg !11
  %t.3101 = lshr i64 %t.3099, 5, !dbg !11
  %t.3102 = add i64 %t.3100, 0, !dbg !11
  %t.3103 = lshr i64 %t.3102, 3, !dbg !11
  %t.3104 = and i64 %t.3102, 7, !dbg !11
  %t.3105 = add i64 %t.515, %t.3103, !dbg !11
  %t.3106 = mul i64 %t.3105, 32, !dbg !11
  %t.3107 = mul i64 %t.3104, 4, !dbg !11
  %t.3108 = add i64 %t.3106, %t.3107, !dbg !11
  %t.3109 = lshr i64 %t.3108, 2, !dbg !11
  %t.3110 = and i64 %t.3108, 3, !dbg !11
  %t.3111 = shl i64 %t.3109, 2, !dbg !11
  %t.3112 = add i64 %t.3111, %t.3110, !dbg !11
  %t.3113 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3112, !dbg !11
  %t.3114 = bitcast i8 addrspace(3)* %t.3113 to float addrspace(3)*, !dbg !11
  %t.3115 = add i64 48, %t.3103, !dbg !11
  %t.3116 = add i64 %t.534, %t.3104, !dbg !11
  %t.3117 = load float, float addrspace(3)* %t.3114, align 4, !dbg !11
  %t.3118 = icmp sle i64 %t.516, %t.3115, !dbg !11
  %t.3119 = icmp slt i64 %t.3115, %t.517, !dbg !11
  %t.3120 = icmp sle i64 %t.518, %t.3116, !dbg !11
  %t.3121 = icmp slt i64 %t.3116, %t.519, !dbg !11
  %t.3122 = and i1 %t.3118, %t.3119, !dbg !11
  %t.3123 = and i1 %t.3122, %t.3120, !dbg !11
  %t.3124 = and i1 %t.3123, %t.3121, !dbg !11
  %t.3125 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3126 = zext i32 %t.3125 to i64, !dbg !11
  %t.3127 = mul i64 %t.3126, 64, !dbg !11
  %t.3128 = add i64 %t.3127, %t.3115, !dbg !11
  %t.3129 = icmp ult i64 %t.3128, %out_n0, !dbg !11
  %t.3130 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3131 = zext i32 %t.3130 to i64, !dbg !11
  %t.3132 = mul i64 %t.3131, 64, !dbg !11
  %t.3133 = add i64 %t.3132, %t.3116, !dbg !11
  %t.3134 = icmp ult i64 %t.3133, %out_n1, !dbg !11
  %t.3135 = and i1 %t.3124, %t.3129, !dbg !11
  %t.3136 = and i1 %t.3135, %t.3134, !dbg !11
  br i1 %t.3136, label %guard.taken.3137, label %guard.skip.3138, !dbg !11
guard.taken.3137:
  %t.3139 = mul i64 %t.3128, %out_s0, !dbg !11
  %t.3140 = add i64 %out_off, %t.3139, !dbg !11
  %t.3141 = mul i64 %t.3133, %out_s1, !dbg !11
  %t.3142 = add i64 %t.3140, %t.3141, !dbg !11
  %t.3143 = mul i64 %t.3142, 4, !dbg !11
  %t.3144 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3143, !dbg !11
  %t.3145 = bitcast i8 addrspace(1)* %t.3144 to float addrspace(1)*, !dbg !11
  store float %t.3117, float addrspace(1)* %t.3145, align 4, !dbg !11
  br label %guard.skip.3138, !dbg !11
guard.skip.3138:
  %t.3146 = add i64 %t.3100, 32, !dbg !11
  %t.3147 = lshr i64 %t.3146, 3, !dbg !11
  %t.3148 = and i64 %t.3146, 7, !dbg !11
  %t.3149 = add i64 %t.515, %t.3147, !dbg !11
  %t.3150 = mul i64 %t.3149, 32, !dbg !11
  %t.3151 = mul i64 %t.3148, 4, !dbg !11
  %t.3152 = add i64 %t.3150, %t.3151, !dbg !11
  %t.3153 = lshr i64 %t.3152, 2, !dbg !11
  %t.3154 = and i64 %t.3152, 3, !dbg !11
  %t.3155 = shl i64 %t.3153, 2, !dbg !11
  %t.3156 = add i64 %t.3155, %t.3154, !dbg !11
  %t.3157 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3156, !dbg !11
  %t.3158 = bitcast i8 addrspace(3)* %t.3157 to float addrspace(3)*, !dbg !11
  %t.3159 = add i64 48, %t.3147, !dbg !11
  %t.3160 = add i64 %t.534, %t.3148, !dbg !11
  %t.3161 = load float, float addrspace(3)* %t.3158, align 4, !dbg !11
  %t.3162 = icmp sle i64 %t.516, %t.3159, !dbg !11
  %t.3163 = icmp slt i64 %t.3159, %t.517, !dbg !11
  %t.3164 = icmp sle i64 %t.518, %t.3160, !dbg !11
  %t.3165 = icmp slt i64 %t.3160, %t.519, !dbg !11
  %t.3166 = and i1 %t.3162, %t.3163, !dbg !11
  %t.3167 = and i1 %t.3166, %t.3164, !dbg !11
  %t.3168 = and i1 %t.3167, %t.3165, !dbg !11
  %t.3169 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3170 = zext i32 %t.3169 to i64, !dbg !11
  %t.3171 = mul i64 %t.3170, 64, !dbg !11
  %t.3172 = add i64 %t.3171, %t.3159, !dbg !11
  %t.3173 = icmp ult i64 %t.3172, %out_n0, !dbg !11
  %t.3174 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3175 = zext i32 %t.3174 to i64, !dbg !11
  %t.3176 = mul i64 %t.3175, 64, !dbg !11
  %t.3177 = add i64 %t.3176, %t.3160, !dbg !11
  %t.3178 = icmp ult i64 %t.3177, %out_n1, !dbg !11
  %t.3179 = and i1 %t.3168, %t.3173, !dbg !11
  %t.3180 = and i1 %t.3179, %t.3178, !dbg !11
  br i1 %t.3180, label %guard.taken.3181, label %guard.skip.3182, !dbg !11
guard.taken.3181:
  %t.3183 = mul i64 %t.3172, %out_s0, !dbg !11
  %t.3184 = add i64 %out_off, %t.3183, !dbg !11
  %t.3185 = mul i64 %t.3177, %out_s1, !dbg !11
  %t.3186 = add i64 %t.3184, %t.3185, !dbg !11
  %t.3187 = mul i64 %t.3186, 4, !dbg !11
  %t.3188 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3187, !dbg !11
  %t.3189 = bitcast i8 addrspace(1)* %t.3188 to float addrspace(1)*, !dbg !11
  store float %t.3161, float addrspace(1)* %t.3189, align 4, !dbg !11
  br label %guard.skip.3182, !dbg !11
guard.skip.3182:
  br label %choose.end.3058, !dbg !11
choose.end.3058:
  %t.3190 = add i64 56, 7, !dbg !11
  %t.3191 = add i64 %t.534, 7, !dbg !11
  %t.3192 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3193 = zext i32 %t.3192 to i64, !dbg !11
  %t.3194 = mul i64 %t.3193, 64, !dbg !11
  %t.3195 = add i64 %t.3194, 56, !dbg !11
  %t.3196 = icmp ult i64 %t.3195, %out_n0, !dbg !11
  %t.3197 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3198 = zext i32 %t.3197 to i64, !dbg !11
  %t.3199 = mul i64 %t.3198, 64, !dbg !11
  %t.3200 = add i64 %t.3199, %t.534, !dbg !11
  %t.3201 = icmp ult i64 %t.3200, %out_n1, !dbg !11
  %t.3202 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3203 = zext i32 %t.3202 to i64, !dbg !11
  %t.3204 = mul i64 %t.3203, 64, !dbg !11
  %t.3205 = add i64 %t.3204, %t.3190, !dbg !11
  %t.3206 = icmp ult i64 %t.3205, %out_n0, !dbg !11
  %t.3207 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3208 = zext i32 %t.3207 to i64, !dbg !11
  %t.3209 = mul i64 %t.3208, 64, !dbg !11
  %t.3210 = add i64 %t.3209, %t.3191, !dbg !11
  %t.3211 = icmp ult i64 %t.3210, %out_n1, !dbg !11
  %t.3212 = icmp sle i64 %t.516, 56, !dbg !11
  %t.3213 = icmp slt i64 56, %t.517, !dbg !11
  %t.3214 = icmp sle i64 %t.518, %t.534, !dbg !11
  %t.3215 = icmp slt i64 %t.534, %t.519, !dbg !11
  %t.3216 = and i1 %t.3212, %t.3213, !dbg !11
  %t.3217 = and i1 %t.3216, %t.3214, !dbg !11
  %t.3218 = and i1 %t.3217, %t.3215, !dbg !11
  %t.3219 = icmp sle i64 %t.516, %t.3190, !dbg !11
  %t.3220 = icmp slt i64 %t.3190, %t.517, !dbg !11
  %t.3221 = icmp sle i64 %t.518, %t.3191, !dbg !11
  %t.3222 = icmp slt i64 %t.3191, %t.519, !dbg !11
  %t.3223 = and i1 %t.3219, %t.3220, !dbg !11
  %t.3224 = and i1 %t.3223, %t.3221, !dbg !11
  %t.3225 = and i1 %t.3224, %t.3222, !dbg !11
  %t.3226 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3227 = and i1 %t.3196, %t.3201, !dbg !11
  %t.3228 = and i1 %t.3227, %t.3206, !dbg !11
  %t.3229 = and i1 %t.3228, %t.3211, !dbg !11
  %t.3230 = and i1 %t.3229, %t.3218, !dbg !11
  %t.3231 = and i1 %t.3230, %t.3225, !dbg !11
  %t.3232 = and i1 %t.3231, %t.3226, !dbg !11
  br i1 %t.3232, label %choose.taken.3233, label %choose.missed.3234, !dbg !11
choose.taken.3233:
  %t.3236 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3237 = zext i32 %t.3236 to i64, !dbg !11
  %t.3238 = mul i64 %t.3237, 64, !dbg !11
  %t.3239 = add i64 %t.3238, 56, !dbg !11
  %t.3240 = icmp ult i64 %t.3239, %out_n0, !dbg !11
  %t.3241 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3242 = zext i32 %t.3241 to i64, !dbg !11
  %t.3243 = mul i64 %t.3242, 64, !dbg !11
  %t.3244 = add i64 %t.3243, %t.534, !dbg !11
  %t.3245 = icmp ult i64 %t.3244, %out_n1, !dbg !11
  %t.3246 = mul i64 %t.3239, %out_s0, !dbg !11
  %t.3247 = add i64 %out_off, %t.3246, !dbg !11
  %t.3248 = mul i64 %t.3244, %out_s1, !dbg !11
  %t.3249 = add i64 %t.3247, %t.3248, !dbg !11
  %t.3250 = mul i64 %t.3249, 4, !dbg !11
  %t.3251 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3250, !dbg !11
  %t.3252 = bitcast i8 addrspace(1)* %t.3251 to float addrspace(1)*, !dbg !11
  %t.3253 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !11
  %t.3254 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3255 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3253, float addrspace(1)* %t.3252, <2 x i64> %t.3254, <2 x i64> %t.3255, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3235, !dbg !11
choose.missed.3234:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3256 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !11
  %t.3257 = mul i64 %t.515, 32, !dbg !11
  %t.3258 = mul i64 0, 4, !dbg !11
  %t.3259 = add i64 %t.3257, %t.3258, !dbg !11
  %t.3260 = lshr i64 %t.3259, 2, !dbg !11
  %t.3261 = and i64 %t.3259, 3, !dbg !11
  %t.3262 = shl i64 %t.3260, 2, !dbg !11
  %t.3263 = add i64 %t.3262, %t.3261, !dbg !11
  %t.3264 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3263, !dbg !11
  %t.3265 = bitcast i8 addrspace(3)* %t.3264 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3256, float addrspace(3)* %t.3265, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3266 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3267 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3268 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3269 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3270 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3271 = mul i32 %t.3267, %t.3269, !dbg !11
  %t.3272 = mul i32 %t.3268, %t.3269, !dbg !11
  %t.3273 = mul i32 %t.3272, %t.3270, !dbg !11
  %t.3274 = add i32 %t.3266, %t.3271, !dbg !11
  %t.3275 = add i32 %t.3274, %t.3273, !dbg !11
  %t.3276 = zext i32 %t.3275 to i64, !dbg !11
  %t.3277 = and i64 %t.3276, 31, !dbg !11
  %t.3278 = lshr i64 %t.3276, 5, !dbg !11
  %t.3279 = add i64 %t.3277, 0, !dbg !11
  %t.3280 = lshr i64 %t.3279, 3, !dbg !11
  %t.3281 = and i64 %t.3279, 7, !dbg !11
  %t.3282 = add i64 %t.515, %t.3280, !dbg !11
  %t.3283 = mul i64 %t.3282, 32, !dbg !11
  %t.3284 = mul i64 %t.3281, 4, !dbg !11
  %t.3285 = add i64 %t.3283, %t.3284, !dbg !11
  %t.3286 = lshr i64 %t.3285, 2, !dbg !11
  %t.3287 = and i64 %t.3285, 3, !dbg !11
  %t.3288 = shl i64 %t.3286, 2, !dbg !11
  %t.3289 = add i64 %t.3288, %t.3287, !dbg !11
  %t.3290 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3289, !dbg !11
  %t.3291 = bitcast i8 addrspace(3)* %t.3290 to float addrspace(3)*, !dbg !11
  %t.3292 = add i64 56, %t.3280, !dbg !11
  %t.3293 = add i64 %t.534, %t.3281, !dbg !11
  %t.3294 = load float, float addrspace(3)* %t.3291, align 4, !dbg !11
  %t.3295 = icmp sle i64 %t.516, %t.3292, !dbg !11
  %t.3296 = icmp slt i64 %t.3292, %t.517, !dbg !11
  %t.3297 = icmp sle i64 %t.518, %t.3293, !dbg !11
  %t.3298 = icmp slt i64 %t.3293, %t.519, !dbg !11
  %t.3299 = and i1 %t.3295, %t.3296, !dbg !11
  %t.3300 = and i1 %t.3299, %t.3297, !dbg !11
  %t.3301 = and i1 %t.3300, %t.3298, !dbg !11
  %t.3302 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3303 = zext i32 %t.3302 to i64, !dbg !11
  %t.3304 = mul i64 %t.3303, 64, !dbg !11
  %t.3305 = add i64 %t.3304, %t.3292, !dbg !11
  %t.3306 = icmp ult i64 %t.3305, %out_n0, !dbg !11
  %t.3307 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3308 = zext i32 %t.3307 to i64, !dbg !11
  %t.3309 = mul i64 %t.3308, 64, !dbg !11
  %t.3310 = add i64 %t.3309, %t.3293, !dbg !11
  %t.3311 = icmp ult i64 %t.3310, %out_n1, !dbg !11
  %t.3312 = and i1 %t.3301, %t.3306, !dbg !11
  %t.3313 = and i1 %t.3312, %t.3311, !dbg !11
  br i1 %t.3313, label %guard.taken.3314, label %guard.skip.3315, !dbg !11
guard.taken.3314:
  %t.3316 = mul i64 %t.3305, %out_s0, !dbg !11
  %t.3317 = add i64 %out_off, %t.3316, !dbg !11
  %t.3318 = mul i64 %t.3310, %out_s1, !dbg !11
  %t.3319 = add i64 %t.3317, %t.3318, !dbg !11
  %t.3320 = mul i64 %t.3319, 4, !dbg !11
  %t.3321 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3320, !dbg !11
  %t.3322 = bitcast i8 addrspace(1)* %t.3321 to float addrspace(1)*, !dbg !11
  store float %t.3294, float addrspace(1)* %t.3322, align 4, !dbg !11
  br label %guard.skip.3315, !dbg !11
guard.skip.3315:
  %t.3323 = add i64 %t.3277, 32, !dbg !11
  %t.3324 = lshr i64 %t.3323, 3, !dbg !11
  %t.3325 = and i64 %t.3323, 7, !dbg !11
  %t.3326 = add i64 %t.515, %t.3324, !dbg !11
  %t.3327 = mul i64 %t.3326, 32, !dbg !11
  %t.3328 = mul i64 %t.3325, 4, !dbg !11
  %t.3329 = add i64 %t.3327, %t.3328, !dbg !11
  %t.3330 = lshr i64 %t.3329, 2, !dbg !11
  %t.3331 = and i64 %t.3329, 3, !dbg !11
  %t.3332 = shl i64 %t.3330, 2, !dbg !11
  %t.3333 = add i64 %t.3332, %t.3331, !dbg !11
  %t.3334 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.501 to i8 addrspace(3)*), i64 %t.3333, !dbg !11
  %t.3335 = bitcast i8 addrspace(3)* %t.3334 to float addrspace(3)*, !dbg !11
  %t.3336 = add i64 56, %t.3324, !dbg !11
  %t.3337 = add i64 %t.534, %t.3325, !dbg !11
  %t.3338 = load float, float addrspace(3)* %t.3335, align 4, !dbg !11
  %t.3339 = icmp sle i64 %t.516, %t.3336, !dbg !11
  %t.3340 = icmp slt i64 %t.3336, %t.517, !dbg !11
  %t.3341 = icmp sle i64 %t.518, %t.3337, !dbg !11
  %t.3342 = icmp slt i64 %t.3337, %t.519, !dbg !11
  %t.3343 = and i1 %t.3339, %t.3340, !dbg !11
  %t.3344 = and i1 %t.3343, %t.3341, !dbg !11
  %t.3345 = and i1 %t.3344, %t.3342, !dbg !11
  %t.3346 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3347 = zext i32 %t.3346 to i64, !dbg !11
  %t.3348 = mul i64 %t.3347, 64, !dbg !11
  %t.3349 = add i64 %t.3348, %t.3336, !dbg !11
  %t.3350 = icmp ult i64 %t.3349, %out_n0, !dbg !11
  %t.3351 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3352 = zext i32 %t.3351 to i64, !dbg !11
  %t.3353 = mul i64 %t.3352, 64, !dbg !11
  %t.3354 = add i64 %t.3353, %t.3337, !dbg !11
  %t.3355 = icmp ult i64 %t.3354, %out_n1, !dbg !11
  %t.3356 = and i1 %t.3345, %t.3350, !dbg !11
  %t.3357 = and i1 %t.3356, %t.3355, !dbg !11
  br i1 %t.3357, label %guard.taken.3358, label %guard.skip.3359, !dbg !11
guard.taken.3358:
  %t.3360 = mul i64 %t.3349, %out_s0, !dbg !11
  %t.3361 = add i64 %out_off, %t.3360, !dbg !11
  %t.3362 = mul i64 %t.3354, %out_s1, !dbg !11
  %t.3363 = add i64 %t.3361, %t.3362, !dbg !11
  %t.3364 = mul i64 %t.3363, 4, !dbg !11
  %t.3365 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3364, !dbg !11
  %t.3366 = bitcast i8 addrspace(1)* %t.3365 to float addrspace(1)*, !dbg !11
  store float %t.3338, float addrspace(1)* %t.3366, align 4, !dbg !11
  br label %guard.skip.3359, !dbg !11
guard.skip.3359:
  br label %choose.end.3235, !dbg !11
choose.end.3235:
  ret void, !dbg !6
}
!air.kernel = !{!21}
!air.version = !{!22}
!air.language_version = !{!23}
!air.compile_options = !{!24, !25}
!llvm.module.flags = !{!26, !27, !28, !29, !30, !31, !32}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_001_square_matmul/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_001_square_matmul")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "matmul", scope: !1, file: !1, line: 16, type: !4, scopeLine: 16, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 16, column: 1, scope: !5)
!7 = !DILocation(line: 18, column: 5, scope: !5)
!8 = !DILocation(line: 19, column: 5, scope: !5)
!9 = !DILocation(line: 20, column: 9, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 21, column: 5, scope: !5)
!12 = !{}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!16 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 120, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!17 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!18 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!19 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!20 = !{!13, !14, !15, !16, !17, !18, !19}
!21 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @matmul, !12, !20}
!22 = !{i32 2, i32 9, i32 0}
!23 = !{!"Metal", i32 4, i32 1, i32 0}
!24 = !{!"air.compile.denorms_disable"}
!25 = !{!"air.compile.fast_math_disable"}
!26 = !{i32 1, !"wchar_size", i32 4}
!27 = !{i32 7, !"air.max_device_buffers", i32 31}
!28 = !{i32 7, !"air.max_constant_buffers", i32 31}
!29 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!30 = !{i32 7, !"air.max_textures", i32 128}
!31 = !{i32 7, !"air.max_read_write_textures", i32 8}
!32 = !{i32 7, !"air.max_samplers", i32 16}
