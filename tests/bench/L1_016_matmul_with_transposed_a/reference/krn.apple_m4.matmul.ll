; krn 0.0.1, kernel matmul, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.stage.8 = internal addrspace(3) global [8192 x i8] undef, align 16
@krn.stage.151 = internal addrspace(3) global [8192 x i8] undef, align 16
@krn.scratch.699 = internal addrspace(3) global [1024 x i8] undef, align 16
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
  %acc.simd.16.slot = alloca <64 x float>, !dbg !6
  %acc.simd.17.slot = alloca <64 x float>, !dbg !6
  %acc.simd.18.slot = alloca <64 x float>, !dbg !6
  %acc.simd.19.slot = alloca <64 x float>, !dbg !6
  %acc.simd.20.slot = alloca <64 x float>, !dbg !6
  %acc.simd.21.slot = alloca <64 x float>, !dbg !6
  %acc.simd.22.slot = alloca <64 x float>, !dbg !6
  %acc.simd.23.slot = alloca <64 x float>, !dbg !6
  %acc.simd.24.slot = alloca <64 x float>, !dbg !6
  %acc.simd.25.slot = alloca <64 x float>, !dbg !6
  %acc.simd.26.slot = alloca <64 x float>, !dbg !6
  %acc.simd.27.slot = alloca <64 x float>, !dbg !6
  %acc.simd.28.slot = alloca <64 x float>, !dbg !6
  %acc.simd.29.slot = alloca <64 x float>, !dbg !6
  %acc.simd.30.slot = alloca <64 x float>, !dbg !6
  %acc.simd.31.slot = alloca <64 x float>, !dbg !6
  %acc.simd.32.slot = alloca <64 x float>, !dbg !6
  %acc.simd.33.slot = alloca <64 x float>, !dbg !6
  %acc.simd.34.slot = alloca <64 x float>, !dbg !6
  %acc.simd.35.slot = alloca <64 x float>, !dbg !6
  %acc.simd.36.slot = alloca <64 x float>, !dbg !6
  %acc.simd.37.slot = alloca <64 x float>, !dbg !6
  %acc.simd.38.slot = alloca <64 x float>, !dbg !6
  %acc.simd.39.slot = alloca <64 x float>, !dbg !6
  %acc.simd.40.slot = alloca <64 x float>, !dbg !6
  %acc.simd.41.slot = alloca <64 x float>, !dbg !6
  %acc.simd.42.slot = alloca <64 x float>, !dbg !6
  %acc.simd.43.slot = alloca <64 x float>, !dbg !6
  %acc.simd.44.slot = alloca <64 x float>, !dbg !6
  %acc.simd.45.slot = alloca <64 x float>, !dbg !6
  %acc.simd.46.slot = alloca <64 x float>, !dbg !6
  %acc.simd.47.slot = alloca <64 x float>, !dbg !6
  %acc.simd.48.slot = alloca <64 x float>, !dbg !6
  %acc.simd.49.slot = alloca <64 x float>, !dbg !6
  %acc.simd.50.slot = alloca <64 x float>, !dbg !6
  %acc.simd.51.slot = alloca <64 x float>, !dbg !6
  %acc.simd.52.slot = alloca <64 x float>, !dbg !6
  %acc.simd.53.slot = alloca <64 x float>, !dbg !6
  %acc.simd.54.slot = alloca <64 x float>, !dbg !6
  %acc.simd.55.slot = alloca <64 x float>, !dbg !6
  %acc.simd.56.slot = alloca <64 x float>, !dbg !6
  %acc.simd.57.slot = alloca <64 x float>, !dbg !6
  %acc.simd.58.slot = alloca <64 x float>, !dbg !6
  %acc.simd.59.slot = alloca <64 x float>, !dbg !6
  %acc.simd.60.slot = alloca <64 x float>, !dbg !6
  %acc.simd.61.slot = alloca <64 x float>, !dbg !6
  %acc.simd.62.slot = alloca <64 x float>, !dbg !6
  %acc.simd.63.slot = alloca <64 x float>, !dbg !6
  %ks_start.slot = alloca i64, !dbg !6
  %krn.count.1.slot = alloca i64, !dbg !6
  %krn.count.48.slot = alloca i64, !dbg !6
  %krn.count.103.slot = alloca i64, !dbg !6
  %krn.count.191.slot = alloca i64, !dbg !6
  %krn.count.246.slot = alloca i64, !dbg !6
  %krn.tile.axis.311.slot = alloca i64, !dbg !6
  store i64 0, i64* %acc.box0.low.slot, !dbg !7
  store i64 128, i64* %acc.box0.high.slot, !dbg !7
  store i64 0, i64* %acc.box1.low.slot, !dbg !7
  store i64 128, i64* %acc.box1.high.slot, !dbg !7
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
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.16.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.17.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.18.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.19.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.20.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.21.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.22.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.23.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.24.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.25.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.26.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.27.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.28.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.29.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.30.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.31.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.32.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.33.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.34.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.35.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.36.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.37.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.38.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.39.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.40.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.41.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.42.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.43.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.44.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.45.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.46.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.47.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.48.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.49.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.50.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.51.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.52.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.53.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.54.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.55.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.56.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.57.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.58.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.59.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.60.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.61.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.62.slot, !dbg !7
  store <64 x float> zeroinitializer, <64 x float>* %acc.simd.63.slot, !dbg !7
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
  %t.12 = mul i64 %t.11, 128, !dbg !9
  %t.13 = icmp slt i64 %t.12, 0, !dbg !9
  %t.14 = sub i64 0, %t.12, !dbg !9
  %t.15 = select i1 %t.13, i64 %t.14, i64 0, !dbg !9
  %t.16 = sub i64 %a_n0, %t.12, !dbg !9
  %t.17 = icmp slt i64 128, %t.16, !dbg !9
  %t.18 = select i1 %t.17, i64 128, i64 %t.16, !dbg !9
  %t.19 = load i64, i64* %ks_start.slot, !dbg !9
  %t.20 = icmp slt i64 %t.19, 0, !dbg !9
  %t.21 = sub i64 0, %t.19, !dbg !9
  %t.22 = select i1 %t.20, i64 %t.21, i64 0, !dbg !9
  %t.23 = sub i64 %a_n1, %t.19, !dbg !9
  %t.24 = icmp slt i64 16, %t.23, !dbg !9
  %t.25 = select i1 %t.24, i64 16, i64 %t.23, !dbg !9
  %t.26 = icmp eq i64 %t.15, 0, !dbg !9
  %t.27 = icmp eq i64 %t.18, 128, !dbg !9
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
  %t.53 = icmp slt i64 %t.52, 2, !dbg !9
  br i1 %t.53, label %count.body.50, label %count.end.51, !dbg !9
count.body.50:
  %t.54 = load i64, i64* %krn.count.48.slot, !dbg !9
  %t.55 = mul i64 %t.54, 128, !dbg !9
  %t.56 = add i64 %t.47, %t.55, !dbg !9
  %t.57 = icmp ult i64 %t.56, 256, !dbg !9
  %t.58 = select i1 %t.57, i64 %t.56, i64 255, !dbg !9
  %t.59 = urem i64 %t.58, 2, !dbg !9
  %t.60 = udiv i64 %t.58, 2, !dbg !9
  %t.61 = mul i64 %t.59, 8, !dbg !9
  %t.62 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.63 = zext i32 %t.62 to i64, !dbg !9
  %t.64 = mul i64 %t.63, 128, !dbg !9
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
  %t.85 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.84, !dbg !9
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
  %t.108 = icmp slt i64 %t.107, 16, !dbg !9
  br i1 %t.108, label %count.body.105, label %count.end.106, !dbg !9
count.body.105:
  %t.109 = load i64, i64* %krn.count.103.slot, !dbg !9
  %t.110 = mul i64 %t.109, 128, !dbg !9
  %t.111 = add i64 %t.102, %t.110, !dbg !9
  %t.112 = icmp ult i64 %t.111, 2048, !dbg !9
  %t.113 = select i1 %t.112, i64 %t.111, i64 2047, !dbg !9
  %t.114 = urem i64 %t.113, 16, !dbg !9
  %t.115 = udiv i64 %t.113, 16, !dbg !9
  %t.116 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.117 = zext i32 %t.116 to i64, !dbg !9
  %t.118 = mul i64 %t.117, 128, !dbg !9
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
  %t.147 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.146, !dbg !9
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
  %t.162 = mul i64 %t.161, 128, !dbg !9
  %t.163 = icmp slt i64 %t.162, 0, !dbg !9
  %t.164 = sub i64 0, %t.162, !dbg !9
  %t.165 = select i1 %t.163, i64 %t.164, i64 0, !dbg !9
  %t.166 = sub i64 %b_n1, %t.162, !dbg !9
  %t.167 = icmp slt i64 128, %t.166, !dbg !9
  %t.168 = select i1 %t.167, i64 128, i64 %t.166, !dbg !9
  %t.169 = icmp eq i64 %t.156, 0, !dbg !9
  %t.170 = icmp eq i64 %t.159, 16, !dbg !9
  %t.171 = icmp eq i64 %t.165, 0, !dbg !9
  %t.172 = icmp eq i64 %t.168, 128, !dbg !9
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
  %t.196 = icmp slt i64 %t.195, 2, !dbg !9
  br i1 %t.196, label %count.body.193, label %count.end.194, !dbg !9
count.body.193:
  %t.197 = load i64, i64* %krn.count.191.slot, !dbg !9
  %t.198 = mul i64 %t.197, 128, !dbg !9
  %t.199 = add i64 %t.190, %t.198, !dbg !9
  %t.200 = icmp ult i64 %t.199, 256, !dbg !9
  %t.201 = select i1 %t.200, i64 %t.199, i64 255, !dbg !9
  %t.202 = urem i64 %t.201, 16, !dbg !9
  %t.203 = udiv i64 %t.201, 16, !dbg !9
  %t.204 = mul i64 %t.202, 8, !dbg !9
  %t.205 = load i64, i64* %ks_start.slot, !dbg !9
  %t.206 = add i64 %t.205, %t.203, !dbg !9
  %t.207 = icmp ult i64 %t.206, %b_n0, !dbg !9
  %t.208 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.209 = zext i32 %t.208 to i64, !dbg !9
  %t.210 = mul i64 %t.209, 128, !dbg !9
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
  %t.221 = mul i64 %t.203, 512, !dbg !9
  %t.222 = mul i64 %t.204, 4, !dbg !9
  %t.223 = add i64 %t.221, %t.222, !dbg !9
  %t.224 = lshr i64 %t.223, 2, !dbg !9
  %t.225 = and i64 %t.223, 3, !dbg !9
  %t.226 = shl i64 %t.224, 2, !dbg !9
  %t.227 = add i64 %t.226, %t.225, !dbg !9
  %t.228 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.227, !dbg !9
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
  %t.251 = icmp slt i64 %t.250, 16, !dbg !9
  br i1 %t.251, label %count.body.248, label %count.end.249, !dbg !9
count.body.248:
  %t.252 = load i64, i64* %krn.count.246.slot, !dbg !9
  %t.253 = mul i64 %t.252, 128, !dbg !9
  %t.254 = add i64 %t.245, %t.253, !dbg !9
  %t.255 = icmp ult i64 %t.254, 2048, !dbg !9
  %t.256 = select i1 %t.255, i64 %t.254, i64 2047, !dbg !9
  %t.257 = urem i64 %t.256, 128, !dbg !9
  %t.258 = udiv i64 %t.256, 128, !dbg !9
  %t.259 = load i64, i64* %ks_start.slot, !dbg !9
  %t.260 = add i64 %t.259, %t.258, !dbg !9
  %t.261 = icmp ult i64 %t.260, %b_n0, !dbg !9
  %t.262 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.263 = zext i32 %t.262 to i64, !dbg !9
  %t.264 = mul i64 %t.263, 128, !dbg !9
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
  %t.283 = mul i64 %t.258, 512, !dbg !9
  %t.284 = mul i64 %t.257, 4, !dbg !9
  %t.285 = add i64 %t.283, %t.284, !dbg !9
  %t.286 = lshr i64 %t.285, 2, !dbg !9
  %t.287 = and i64 %t.285, 3, !dbg !9
  %t.288 = shl i64 %t.286, 2, !dbg !9
  %t.289 = add i64 %t.288, %t.287, !dbg !9
  %t.290 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.289, !dbg !9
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
  %t.309 = add i64 %t.307, 64, !dbg !9
  %t.310 = add i64 %t.307, 96, !dbg !9
  store i64 0, i64* %krn.tile.axis.311.slot, !dbg !9
  br label %tile.head.312, !dbg !9
tile.head.312:
  %t.315 = load i64, i64* %krn.tile.axis.311.slot, !dbg !9
  %t.316 = icmp slt i64 %t.315, 2, !dbg !9
  br i1 %t.316, label %tile.body.313, label %tile.end.314, !dbg !9
tile.body.313:
  %t.317 = load i64, i64* %krn.tile.axis.311.slot, !dbg !9
  %t.318 = mul i64 %t.317, 8, !dbg !9
  %t.319 = mul i64 0, 64, !dbg !9
  %t.320 = mul i64 %t.318, 4, !dbg !9
  %t.321 = add i64 %t.319, %t.320, !dbg !9
  %t.322 = lshr i64 %t.321, 2, !dbg !9
  %t.323 = and i64 %t.321, 3, !dbg !9
  %t.324 = shl i64 %t.322, 2, !dbg !9
  %t.325 = add i64 %t.324, %t.323, !dbg !9
  %t.326 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.325, !dbg !9
  %t.327 = bitcast i8 addrspace(3)* %t.326 to float addrspace(3)*, !dbg !9
  %t.328 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.327, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.329 = mul i64 %t.318, 512, !dbg !9
  %t.330 = mul i64 %t.307, 4, !dbg !9
  %t.331 = add i64 %t.329, %t.330, !dbg !9
  %t.332 = lshr i64 %t.331, 2, !dbg !9
  %t.333 = and i64 %t.331, 3, !dbg !9
  %t.334 = shl i64 %t.332, 2, !dbg !9
  %t.335 = add i64 %t.334, %t.333, !dbg !9
  %t.336 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.335, !dbg !9
  %t.337 = bitcast i8 addrspace(3)* %t.336 to float addrspace(3)*, !dbg !9
  %t.338 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.337, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer), !dbg !9
  %t.339 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !9
  %t.340 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.338, <64 x float> %t.339), !dbg !9
  store <64 x float> %t.340, <64 x float>* %acc.simd.0.slot, !dbg !9
  %t.341 = mul i64 8, 64, !dbg !9
  %t.342 = mul i64 %t.318, 4, !dbg !9
  %t.343 = add i64 %t.341, %t.342, !dbg !9
  %t.344 = lshr i64 %t.343, 2, !dbg !9
  %t.345 = and i64 %t.343, 3, !dbg !9
  %t.346 = shl i64 %t.344, 2, !dbg !9
  %t.347 = add i64 %t.346, %t.345, !dbg !9
  %t.348 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.347, !dbg !9
  %t.349 = bitcast i8 addrspace(3)* %t.348 to float addrspace(3)*, !dbg !9
  %t.350 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.349, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.351 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !9
  %t.352 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.338, <64 x float> %t.351), !dbg !9
  store <64 x float> %t.352, <64 x float>* %acc.simd.1.slot, !dbg !9
  %t.353 = mul i64 %t.318, 512, !dbg !9
  %t.354 = mul i64 %t.308, 4, !dbg !9
  %t.355 = add i64 %t.353, %t.354, !dbg !9
  %t.356 = lshr i64 %t.355, 2, !dbg !9
  %t.357 = and i64 %t.355, 3, !dbg !9
  %t.358 = shl i64 %t.356, 2, !dbg !9
  %t.359 = add i64 %t.358, %t.357, !dbg !9
  %t.360 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.359, !dbg !9
  %t.361 = bitcast i8 addrspace(3)* %t.360 to float addrspace(3)*, !dbg !9
  %t.362 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.361, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer), !dbg !9
  %t.363 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !9
  %t.364 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.362, <64 x float> %t.363), !dbg !9
  store <64 x float> %t.364, <64 x float>* %acc.simd.2.slot, !dbg !9
  %t.365 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !9
  %t.366 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.362, <64 x float> %t.365), !dbg !9
  store <64 x float> %t.366, <64 x float>* %acc.simd.3.slot, !dbg !9
  %t.367 = mul i64 %t.318, 512, !dbg !9
  %t.368 = mul i64 %t.309, 4, !dbg !9
  %t.369 = add i64 %t.367, %t.368, !dbg !9
  %t.370 = lshr i64 %t.369, 2, !dbg !9
  %t.371 = and i64 %t.369, 3, !dbg !9
  %t.372 = shl i64 %t.370, 2, !dbg !9
  %t.373 = add i64 %t.372, %t.371, !dbg !9
  %t.374 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.373, !dbg !9
  %t.375 = bitcast i8 addrspace(3)* %t.374 to float addrspace(3)*, !dbg !9
  %t.376 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.375, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer), !dbg !9
  %t.377 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !9
  %t.378 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.376, <64 x float> %t.377), !dbg !9
  store <64 x float> %t.378, <64 x float>* %acc.simd.4.slot, !dbg !9
  %t.379 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !9
  %t.380 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.376, <64 x float> %t.379), !dbg !9
  store <64 x float> %t.380, <64 x float>* %acc.simd.5.slot, !dbg !9
  %t.381 = mul i64 %t.318, 512, !dbg !9
  %t.382 = mul i64 %t.310, 4, !dbg !9
  %t.383 = add i64 %t.381, %t.382, !dbg !9
  %t.384 = lshr i64 %t.383, 2, !dbg !9
  %t.385 = and i64 %t.383, 3, !dbg !9
  %t.386 = shl i64 %t.384, 2, !dbg !9
  %t.387 = add i64 %t.386, %t.385, !dbg !9
  %t.388 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.151 to i8 addrspace(3)*), i64 %t.387, !dbg !9
  %t.389 = bitcast i8 addrspace(3)* %t.388 to float addrspace(3)*, !dbg !9
  %t.390 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.389, <2 x i64> <i64 128, i64 8>, <2 x i64> <i64 1, i64 128>, <2 x i64> zeroinitializer), !dbg !9
  %t.391 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !9
  %t.392 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.328, <64 x float> %t.390, <64 x float> %t.391), !dbg !9
  store <64 x float> %t.392, <64 x float>* %acc.simd.6.slot, !dbg !9
  %t.393 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !9
  %t.394 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.350, <64 x float> %t.390, <64 x float> %t.393), !dbg !9
  store <64 x float> %t.394, <64 x float>* %acc.simd.7.slot, !dbg !9
  %t.395 = mul i64 16, 64, !dbg !9
  %t.396 = mul i64 %t.318, 4, !dbg !9
  %t.397 = add i64 %t.395, %t.396, !dbg !9
  %t.398 = lshr i64 %t.397, 2, !dbg !9
  %t.399 = and i64 %t.397, 3, !dbg !9
  %t.400 = shl i64 %t.398, 2, !dbg !9
  %t.401 = add i64 %t.400, %t.399, !dbg !9
  %t.402 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.401, !dbg !9
  %t.403 = bitcast i8 addrspace(3)* %t.402 to float addrspace(3)*, !dbg !9
  %t.404 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.403, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.405 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !9
  %t.406 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.338, <64 x float> %t.405), !dbg !9
  store <64 x float> %t.406, <64 x float>* %acc.simd.8.slot, !dbg !9
  %t.407 = mul i64 24, 64, !dbg !9
  %t.408 = mul i64 %t.318, 4, !dbg !9
  %t.409 = add i64 %t.407, %t.408, !dbg !9
  %t.410 = lshr i64 %t.409, 2, !dbg !9
  %t.411 = and i64 %t.409, 3, !dbg !9
  %t.412 = shl i64 %t.410, 2, !dbg !9
  %t.413 = add i64 %t.412, %t.411, !dbg !9
  %t.414 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.413, !dbg !9
  %t.415 = bitcast i8 addrspace(3)* %t.414 to float addrspace(3)*, !dbg !9
  %t.416 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.415, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.417 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !9
  %t.418 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.338, <64 x float> %t.417), !dbg !9
  store <64 x float> %t.418, <64 x float>* %acc.simd.9.slot, !dbg !9
  %t.419 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !9
  %t.420 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.362, <64 x float> %t.419), !dbg !9
  store <64 x float> %t.420, <64 x float>* %acc.simd.10.slot, !dbg !9
  %t.421 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !9
  %t.422 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.362, <64 x float> %t.421), !dbg !9
  store <64 x float> %t.422, <64 x float>* %acc.simd.11.slot, !dbg !9
  %t.423 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !9
  %t.424 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.376, <64 x float> %t.423), !dbg !9
  store <64 x float> %t.424, <64 x float>* %acc.simd.12.slot, !dbg !9
  %t.425 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !9
  %t.426 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.376, <64 x float> %t.425), !dbg !9
  store <64 x float> %t.426, <64 x float>* %acc.simd.13.slot, !dbg !9
  %t.427 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !9
  %t.428 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.404, <64 x float> %t.390, <64 x float> %t.427), !dbg !9
  store <64 x float> %t.428, <64 x float>* %acc.simd.14.slot, !dbg !9
  %t.429 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !9
  %t.430 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.416, <64 x float> %t.390, <64 x float> %t.429), !dbg !9
  store <64 x float> %t.430, <64 x float>* %acc.simd.15.slot, !dbg !9
  %t.431 = mul i64 32, 64, !dbg !9
  %t.432 = mul i64 %t.318, 4, !dbg !9
  %t.433 = add i64 %t.431, %t.432, !dbg !9
  %t.434 = lshr i64 %t.433, 2, !dbg !9
  %t.435 = and i64 %t.433, 3, !dbg !9
  %t.436 = shl i64 %t.434, 2, !dbg !9
  %t.437 = add i64 %t.436, %t.435, !dbg !9
  %t.438 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.437, !dbg !9
  %t.439 = bitcast i8 addrspace(3)* %t.438 to float addrspace(3)*, !dbg !9
  %t.440 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.439, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.441 = load <64 x float>, <64 x float>* %acc.simd.16.slot, !dbg !9
  %t.442 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.338, <64 x float> %t.441), !dbg !9
  store <64 x float> %t.442, <64 x float>* %acc.simd.16.slot, !dbg !9
  %t.443 = mul i64 40, 64, !dbg !9
  %t.444 = mul i64 %t.318, 4, !dbg !9
  %t.445 = add i64 %t.443, %t.444, !dbg !9
  %t.446 = lshr i64 %t.445, 2, !dbg !9
  %t.447 = and i64 %t.445, 3, !dbg !9
  %t.448 = shl i64 %t.446, 2, !dbg !9
  %t.449 = add i64 %t.448, %t.447, !dbg !9
  %t.450 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.449, !dbg !9
  %t.451 = bitcast i8 addrspace(3)* %t.450 to float addrspace(3)*, !dbg !9
  %t.452 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.451, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.453 = load <64 x float>, <64 x float>* %acc.simd.17.slot, !dbg !9
  %t.454 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.338, <64 x float> %t.453), !dbg !9
  store <64 x float> %t.454, <64 x float>* %acc.simd.17.slot, !dbg !9
  %t.455 = load <64 x float>, <64 x float>* %acc.simd.18.slot, !dbg !9
  %t.456 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.362, <64 x float> %t.455), !dbg !9
  store <64 x float> %t.456, <64 x float>* %acc.simd.18.slot, !dbg !9
  %t.457 = load <64 x float>, <64 x float>* %acc.simd.19.slot, !dbg !9
  %t.458 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.362, <64 x float> %t.457), !dbg !9
  store <64 x float> %t.458, <64 x float>* %acc.simd.19.slot, !dbg !9
  %t.459 = load <64 x float>, <64 x float>* %acc.simd.20.slot, !dbg !9
  %t.460 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.376, <64 x float> %t.459), !dbg !9
  store <64 x float> %t.460, <64 x float>* %acc.simd.20.slot, !dbg !9
  %t.461 = load <64 x float>, <64 x float>* %acc.simd.21.slot, !dbg !9
  %t.462 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.376, <64 x float> %t.461), !dbg !9
  store <64 x float> %t.462, <64 x float>* %acc.simd.21.slot, !dbg !9
  %t.463 = load <64 x float>, <64 x float>* %acc.simd.22.slot, !dbg !9
  %t.464 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.440, <64 x float> %t.390, <64 x float> %t.463), !dbg !9
  store <64 x float> %t.464, <64 x float>* %acc.simd.22.slot, !dbg !9
  %t.465 = load <64 x float>, <64 x float>* %acc.simd.23.slot, !dbg !9
  %t.466 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.452, <64 x float> %t.390, <64 x float> %t.465), !dbg !9
  store <64 x float> %t.466, <64 x float>* %acc.simd.23.slot, !dbg !9
  %t.467 = mul i64 48, 64, !dbg !9
  %t.468 = mul i64 %t.318, 4, !dbg !9
  %t.469 = add i64 %t.467, %t.468, !dbg !9
  %t.470 = lshr i64 %t.469, 2, !dbg !9
  %t.471 = and i64 %t.469, 3, !dbg !9
  %t.472 = shl i64 %t.470, 2, !dbg !9
  %t.473 = add i64 %t.472, %t.471, !dbg !9
  %t.474 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.473, !dbg !9
  %t.475 = bitcast i8 addrspace(3)* %t.474 to float addrspace(3)*, !dbg !9
  %t.476 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.475, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.477 = load <64 x float>, <64 x float>* %acc.simd.24.slot, !dbg !9
  %t.478 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.338, <64 x float> %t.477), !dbg !9
  store <64 x float> %t.478, <64 x float>* %acc.simd.24.slot, !dbg !9
  %t.479 = mul i64 56, 64, !dbg !9
  %t.480 = mul i64 %t.318, 4, !dbg !9
  %t.481 = add i64 %t.479, %t.480, !dbg !9
  %t.482 = lshr i64 %t.481, 2, !dbg !9
  %t.483 = and i64 %t.481, 3, !dbg !9
  %t.484 = shl i64 %t.482, 2, !dbg !9
  %t.485 = add i64 %t.484, %t.483, !dbg !9
  %t.486 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.485, !dbg !9
  %t.487 = bitcast i8 addrspace(3)* %t.486 to float addrspace(3)*, !dbg !9
  %t.488 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.487, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.489 = load <64 x float>, <64 x float>* %acc.simd.25.slot, !dbg !9
  %t.490 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.338, <64 x float> %t.489), !dbg !9
  store <64 x float> %t.490, <64 x float>* %acc.simd.25.slot, !dbg !9
  %t.491 = load <64 x float>, <64 x float>* %acc.simd.26.slot, !dbg !9
  %t.492 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.362, <64 x float> %t.491), !dbg !9
  store <64 x float> %t.492, <64 x float>* %acc.simd.26.slot, !dbg !9
  %t.493 = load <64 x float>, <64 x float>* %acc.simd.27.slot, !dbg !9
  %t.494 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.362, <64 x float> %t.493), !dbg !9
  store <64 x float> %t.494, <64 x float>* %acc.simd.27.slot, !dbg !9
  %t.495 = load <64 x float>, <64 x float>* %acc.simd.28.slot, !dbg !9
  %t.496 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.376, <64 x float> %t.495), !dbg !9
  store <64 x float> %t.496, <64 x float>* %acc.simd.28.slot, !dbg !9
  %t.497 = load <64 x float>, <64 x float>* %acc.simd.29.slot, !dbg !9
  %t.498 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.376, <64 x float> %t.497), !dbg !9
  store <64 x float> %t.498, <64 x float>* %acc.simd.29.slot, !dbg !9
  %t.499 = load <64 x float>, <64 x float>* %acc.simd.30.slot, !dbg !9
  %t.500 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.476, <64 x float> %t.390, <64 x float> %t.499), !dbg !9
  store <64 x float> %t.500, <64 x float>* %acc.simd.30.slot, !dbg !9
  %t.501 = load <64 x float>, <64 x float>* %acc.simd.31.slot, !dbg !9
  %t.502 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.488, <64 x float> %t.390, <64 x float> %t.501), !dbg !9
  store <64 x float> %t.502, <64 x float>* %acc.simd.31.slot, !dbg !9
  %t.503 = mul i64 64, 64, !dbg !9
  %t.504 = mul i64 %t.318, 4, !dbg !9
  %t.505 = add i64 %t.503, %t.504, !dbg !9
  %t.506 = lshr i64 %t.505, 2, !dbg !9
  %t.507 = and i64 %t.505, 3, !dbg !9
  %t.508 = shl i64 %t.506, 2, !dbg !9
  %t.509 = add i64 %t.508, %t.507, !dbg !9
  %t.510 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.509, !dbg !9
  %t.511 = bitcast i8 addrspace(3)* %t.510 to float addrspace(3)*, !dbg !9
  %t.512 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.511, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.513 = load <64 x float>, <64 x float>* %acc.simd.32.slot, !dbg !9
  %t.514 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.338, <64 x float> %t.513), !dbg !9
  store <64 x float> %t.514, <64 x float>* %acc.simd.32.slot, !dbg !9
  %t.515 = mul i64 72, 64, !dbg !9
  %t.516 = mul i64 %t.318, 4, !dbg !9
  %t.517 = add i64 %t.515, %t.516, !dbg !9
  %t.518 = lshr i64 %t.517, 2, !dbg !9
  %t.519 = and i64 %t.517, 3, !dbg !9
  %t.520 = shl i64 %t.518, 2, !dbg !9
  %t.521 = add i64 %t.520, %t.519, !dbg !9
  %t.522 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.521, !dbg !9
  %t.523 = bitcast i8 addrspace(3)* %t.522 to float addrspace(3)*, !dbg !9
  %t.524 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.523, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.525 = load <64 x float>, <64 x float>* %acc.simd.33.slot, !dbg !9
  %t.526 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.338, <64 x float> %t.525), !dbg !9
  store <64 x float> %t.526, <64 x float>* %acc.simd.33.slot, !dbg !9
  %t.527 = load <64 x float>, <64 x float>* %acc.simd.34.slot, !dbg !9
  %t.528 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.362, <64 x float> %t.527), !dbg !9
  store <64 x float> %t.528, <64 x float>* %acc.simd.34.slot, !dbg !9
  %t.529 = load <64 x float>, <64 x float>* %acc.simd.35.slot, !dbg !9
  %t.530 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.362, <64 x float> %t.529), !dbg !9
  store <64 x float> %t.530, <64 x float>* %acc.simd.35.slot, !dbg !9
  %t.531 = load <64 x float>, <64 x float>* %acc.simd.36.slot, !dbg !9
  %t.532 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.376, <64 x float> %t.531), !dbg !9
  store <64 x float> %t.532, <64 x float>* %acc.simd.36.slot, !dbg !9
  %t.533 = load <64 x float>, <64 x float>* %acc.simd.37.slot, !dbg !9
  %t.534 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.376, <64 x float> %t.533), !dbg !9
  store <64 x float> %t.534, <64 x float>* %acc.simd.37.slot, !dbg !9
  %t.535 = load <64 x float>, <64 x float>* %acc.simd.38.slot, !dbg !9
  %t.536 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.512, <64 x float> %t.390, <64 x float> %t.535), !dbg !9
  store <64 x float> %t.536, <64 x float>* %acc.simd.38.slot, !dbg !9
  %t.537 = load <64 x float>, <64 x float>* %acc.simd.39.slot, !dbg !9
  %t.538 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.524, <64 x float> %t.390, <64 x float> %t.537), !dbg !9
  store <64 x float> %t.538, <64 x float>* %acc.simd.39.slot, !dbg !9
  %t.539 = mul i64 80, 64, !dbg !9
  %t.540 = mul i64 %t.318, 4, !dbg !9
  %t.541 = add i64 %t.539, %t.540, !dbg !9
  %t.542 = lshr i64 %t.541, 2, !dbg !9
  %t.543 = and i64 %t.541, 3, !dbg !9
  %t.544 = shl i64 %t.542, 2, !dbg !9
  %t.545 = add i64 %t.544, %t.543, !dbg !9
  %t.546 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.545, !dbg !9
  %t.547 = bitcast i8 addrspace(3)* %t.546 to float addrspace(3)*, !dbg !9
  %t.548 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.547, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.549 = load <64 x float>, <64 x float>* %acc.simd.40.slot, !dbg !9
  %t.550 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.338, <64 x float> %t.549), !dbg !9
  store <64 x float> %t.550, <64 x float>* %acc.simd.40.slot, !dbg !9
  %t.551 = mul i64 88, 64, !dbg !9
  %t.552 = mul i64 %t.318, 4, !dbg !9
  %t.553 = add i64 %t.551, %t.552, !dbg !9
  %t.554 = lshr i64 %t.553, 2, !dbg !9
  %t.555 = and i64 %t.553, 3, !dbg !9
  %t.556 = shl i64 %t.554, 2, !dbg !9
  %t.557 = add i64 %t.556, %t.555, !dbg !9
  %t.558 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.557, !dbg !9
  %t.559 = bitcast i8 addrspace(3)* %t.558 to float addrspace(3)*, !dbg !9
  %t.560 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.559, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.561 = load <64 x float>, <64 x float>* %acc.simd.41.slot, !dbg !9
  %t.562 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.338, <64 x float> %t.561), !dbg !9
  store <64 x float> %t.562, <64 x float>* %acc.simd.41.slot, !dbg !9
  %t.563 = load <64 x float>, <64 x float>* %acc.simd.42.slot, !dbg !9
  %t.564 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.362, <64 x float> %t.563), !dbg !9
  store <64 x float> %t.564, <64 x float>* %acc.simd.42.slot, !dbg !9
  %t.565 = load <64 x float>, <64 x float>* %acc.simd.43.slot, !dbg !9
  %t.566 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.362, <64 x float> %t.565), !dbg !9
  store <64 x float> %t.566, <64 x float>* %acc.simd.43.slot, !dbg !9
  %t.567 = load <64 x float>, <64 x float>* %acc.simd.44.slot, !dbg !9
  %t.568 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.376, <64 x float> %t.567), !dbg !9
  store <64 x float> %t.568, <64 x float>* %acc.simd.44.slot, !dbg !9
  %t.569 = load <64 x float>, <64 x float>* %acc.simd.45.slot, !dbg !9
  %t.570 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.376, <64 x float> %t.569), !dbg !9
  store <64 x float> %t.570, <64 x float>* %acc.simd.45.slot, !dbg !9
  %t.571 = load <64 x float>, <64 x float>* %acc.simd.46.slot, !dbg !9
  %t.572 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.548, <64 x float> %t.390, <64 x float> %t.571), !dbg !9
  store <64 x float> %t.572, <64 x float>* %acc.simd.46.slot, !dbg !9
  %t.573 = load <64 x float>, <64 x float>* %acc.simd.47.slot, !dbg !9
  %t.574 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.560, <64 x float> %t.390, <64 x float> %t.573), !dbg !9
  store <64 x float> %t.574, <64 x float>* %acc.simd.47.slot, !dbg !9
  %t.575 = mul i64 96, 64, !dbg !9
  %t.576 = mul i64 %t.318, 4, !dbg !9
  %t.577 = add i64 %t.575, %t.576, !dbg !9
  %t.578 = lshr i64 %t.577, 2, !dbg !9
  %t.579 = and i64 %t.577, 3, !dbg !9
  %t.580 = shl i64 %t.578, 2, !dbg !9
  %t.581 = add i64 %t.580, %t.579, !dbg !9
  %t.582 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.581, !dbg !9
  %t.583 = bitcast i8 addrspace(3)* %t.582 to float addrspace(3)*, !dbg !9
  %t.584 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.583, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.585 = load <64 x float>, <64 x float>* %acc.simd.48.slot, !dbg !9
  %t.586 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.338, <64 x float> %t.585), !dbg !9
  store <64 x float> %t.586, <64 x float>* %acc.simd.48.slot, !dbg !9
  %t.587 = mul i64 104, 64, !dbg !9
  %t.588 = mul i64 %t.318, 4, !dbg !9
  %t.589 = add i64 %t.587, %t.588, !dbg !9
  %t.590 = lshr i64 %t.589, 2, !dbg !9
  %t.591 = and i64 %t.589, 3, !dbg !9
  %t.592 = shl i64 %t.590, 2, !dbg !9
  %t.593 = add i64 %t.592, %t.591, !dbg !9
  %t.594 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.593, !dbg !9
  %t.595 = bitcast i8 addrspace(3)* %t.594 to float addrspace(3)*, !dbg !9
  %t.596 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.595, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.597 = load <64 x float>, <64 x float>* %acc.simd.49.slot, !dbg !9
  %t.598 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.338, <64 x float> %t.597), !dbg !9
  store <64 x float> %t.598, <64 x float>* %acc.simd.49.slot, !dbg !9
  %t.599 = load <64 x float>, <64 x float>* %acc.simd.50.slot, !dbg !9
  %t.600 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.362, <64 x float> %t.599), !dbg !9
  store <64 x float> %t.600, <64 x float>* %acc.simd.50.slot, !dbg !9
  %t.601 = load <64 x float>, <64 x float>* %acc.simd.51.slot, !dbg !9
  %t.602 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.362, <64 x float> %t.601), !dbg !9
  store <64 x float> %t.602, <64 x float>* %acc.simd.51.slot, !dbg !9
  %t.603 = load <64 x float>, <64 x float>* %acc.simd.52.slot, !dbg !9
  %t.604 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.376, <64 x float> %t.603), !dbg !9
  store <64 x float> %t.604, <64 x float>* %acc.simd.52.slot, !dbg !9
  %t.605 = load <64 x float>, <64 x float>* %acc.simd.53.slot, !dbg !9
  %t.606 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.376, <64 x float> %t.605), !dbg !9
  store <64 x float> %t.606, <64 x float>* %acc.simd.53.slot, !dbg !9
  %t.607 = load <64 x float>, <64 x float>* %acc.simd.54.slot, !dbg !9
  %t.608 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.584, <64 x float> %t.390, <64 x float> %t.607), !dbg !9
  store <64 x float> %t.608, <64 x float>* %acc.simd.54.slot, !dbg !9
  %t.609 = load <64 x float>, <64 x float>* %acc.simd.55.slot, !dbg !9
  %t.610 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.596, <64 x float> %t.390, <64 x float> %t.609), !dbg !9
  store <64 x float> %t.610, <64 x float>* %acc.simd.55.slot, !dbg !9
  %t.611 = mul i64 112, 64, !dbg !9
  %t.612 = mul i64 %t.318, 4, !dbg !9
  %t.613 = add i64 %t.611, %t.612, !dbg !9
  %t.614 = lshr i64 %t.613, 2, !dbg !9
  %t.615 = and i64 %t.613, 3, !dbg !9
  %t.616 = shl i64 %t.614, 2, !dbg !9
  %t.617 = add i64 %t.616, %t.615, !dbg !9
  %t.618 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.617, !dbg !9
  %t.619 = bitcast i8 addrspace(3)* %t.618 to float addrspace(3)*, !dbg !9
  %t.620 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.619, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.621 = load <64 x float>, <64 x float>* %acc.simd.56.slot, !dbg !9
  %t.622 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.338, <64 x float> %t.621), !dbg !9
  store <64 x float> %t.622, <64 x float>* %acc.simd.56.slot, !dbg !9
  %t.623 = mul i64 120, 64, !dbg !9
  %t.624 = mul i64 %t.318, 4, !dbg !9
  %t.625 = add i64 %t.623, %t.624, !dbg !9
  %t.626 = lshr i64 %t.625, 2, !dbg !9
  %t.627 = and i64 %t.625, 3, !dbg !9
  %t.628 = shl i64 %t.626, 2, !dbg !9
  %t.629 = add i64 %t.628, %t.627, !dbg !9
  %t.630 = getelementptr i8, i8 addrspace(3)* bitcast ([8192 x i8] addrspace(3)* @krn.stage.8 to i8 addrspace(3)*), i64 %t.629, !dbg !9
  %t.631 = bitcast i8 addrspace(3)* %t.630 to float addrspace(3)*, !dbg !9
  %t.632 = call <64 x float> @air.simdgroup_matrix_8x8_load.v64f32.p3f32(float addrspace(3)* %t.631, <2 x i64> <i64 16, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer), !dbg !9
  %t.633 = load <64 x float>, <64 x float>* %acc.simd.57.slot, !dbg !9
  %t.634 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.338, <64 x float> %t.633), !dbg !9
  store <64 x float> %t.634, <64 x float>* %acc.simd.57.slot, !dbg !9
  %t.635 = load <64 x float>, <64 x float>* %acc.simd.58.slot, !dbg !9
  %t.636 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.362, <64 x float> %t.635), !dbg !9
  store <64 x float> %t.636, <64 x float>* %acc.simd.58.slot, !dbg !9
  %t.637 = load <64 x float>, <64 x float>* %acc.simd.59.slot, !dbg !9
  %t.638 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.362, <64 x float> %t.637), !dbg !9
  store <64 x float> %t.638, <64 x float>* %acc.simd.59.slot, !dbg !9
  %t.639 = load <64 x float>, <64 x float>* %acc.simd.60.slot, !dbg !9
  %t.640 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.376, <64 x float> %t.639), !dbg !9
  store <64 x float> %t.640, <64 x float>* %acc.simd.60.slot, !dbg !9
  %t.641 = load <64 x float>, <64 x float>* %acc.simd.61.slot, !dbg !9
  %t.642 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.376, <64 x float> %t.641), !dbg !9
  store <64 x float> %t.642, <64 x float>* %acc.simd.61.slot, !dbg !9
  %t.643 = load <64 x float>, <64 x float>* %acc.simd.62.slot, !dbg !9
  %t.644 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.620, <64 x float> %t.390, <64 x float> %t.643), !dbg !9
  store <64 x float> %t.644, <64 x float>* %acc.simd.62.slot, !dbg !9
  %t.645 = load <64 x float>, <64 x float>* %acc.simd.63.slot, !dbg !9
  %t.646 = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %t.632, <64 x float> %t.390, <64 x float> %t.645), !dbg !9
  store <64 x float> %t.646, <64 x float>* %acc.simd.63.slot, !dbg !9
  %t.647 = load i64, i64* %krn.tile.axis.311.slot, !dbg !9
  %t.648 = add i64 %t.647, 1, !dbg !9
  store i64 %t.648, i64* %krn.tile.axis.311.slot, !dbg !9
  br label %tile.head.312, !dbg !10
tile.end.314:
  %t.649 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !9
  %t.650 = zext i32 %t.649 to i64, !dbg !9
  %t.651 = mul i64 %t.650, 128, !dbg !9
  %t.652 = icmp slt i64 %t.651, 0, !dbg !9
  %t.653 = sub i64 0, %t.651, !dbg !9
  %t.654 = select i1 %t.652, i64 %t.653, i64 0, !dbg !9
  %t.655 = sub i64 %a_n0, %t.651, !dbg !9
  %t.656 = icmp slt i64 128, %t.655, !dbg !9
  %t.657 = select i1 %t.656, i64 128, i64 %t.655, !dbg !9
  %t.658 = load i64, i64* %ks_start.slot, !dbg !9
  %t.659 = icmp slt i64 %t.658, 0, !dbg !9
  %t.660 = sub i64 0, %t.658, !dbg !9
  %t.661 = select i1 %t.659, i64 %t.660, i64 0, !dbg !9
  %t.662 = sub i64 %a_n1, %t.658, !dbg !9
  %t.663 = icmp slt i64 16, %t.662, !dbg !9
  %t.664 = select i1 %t.663, i64 16, i64 %t.662, !dbg !9
  %t.665 = load i64, i64* %ks_start.slot, !dbg !9
  %t.666 = icmp slt i64 %t.665, 0, !dbg !9
  %t.667 = sub i64 0, %t.665, !dbg !9
  %t.668 = select i1 %t.666, i64 %t.667, i64 0, !dbg !9
  %t.669 = sub i64 %b_n0, %t.665, !dbg !9
  %t.670 = icmp slt i64 16, %t.669, !dbg !9
  %t.671 = select i1 %t.670, i64 16, i64 %t.669, !dbg !9
  %t.672 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.673 = zext i32 %t.672 to i64, !dbg !9
  %t.674 = mul i64 %t.673, 128, !dbg !9
  %t.675 = icmp slt i64 %t.674, 0, !dbg !9
  %t.676 = sub i64 0, %t.674, !dbg !9
  %t.677 = select i1 %t.675, i64 %t.676, i64 0, !dbg !9
  %t.678 = sub i64 %b_n1, %t.674, !dbg !9
  %t.679 = icmp slt i64 128, %t.678, !dbg !9
  %t.680 = select i1 %t.679, i64 128, i64 %t.678, !dbg !9
  %t.681 = icmp slt i64 %t.661, %t.664, !dbg !9
  %t.682 = select i1 %t.681, i64 %t.657, i64 0, !dbg !9
  %t.683 = icmp slt i64 %t.668, %t.671, !dbg !9
  %t.684 = select i1 %t.683, i64 %t.680, i64 0, !dbg !9
  %t.685 = load i64, i64* %acc.box0.low.slot, !dbg !9
  %t.686 = load i64, i64* %acc.box0.high.slot, !dbg !9
  %t.687 = load i64, i64* %acc.box1.low.slot, !dbg !9
  %t.688 = load i64, i64* %acc.box1.high.slot, !dbg !9
  %t.689 = icmp sgt i64 %t.685, %t.654, !dbg !9
  %t.690 = select i1 %t.689, i64 %t.685, i64 %t.654, !dbg !9
  %t.691 = icmp slt i64 %t.682, %t.686, !dbg !9
  %t.692 = select i1 %t.691, i64 %t.682, i64 %t.686, !dbg !9
  %t.693 = icmp sgt i64 %t.687, %t.677, !dbg !9
  %t.694 = select i1 %t.693, i64 %t.687, i64 %t.677, !dbg !9
  %t.695 = icmp slt i64 %t.684, %t.688, !dbg !9
  %t.696 = select i1 %t.695, i64 %t.684, i64 %t.688, !dbg !9
  store i64 %t.690, i64* %acc.box0.low.slot, !dbg !9
  store i64 %t.692, i64* %acc.box0.high.slot, !dbg !9
  store i64 %t.694, i64* %acc.box1.low.slot, !dbg !9
  store i64 %t.696, i64* %acc.box1.high.slot, !dbg !9
  %t.697 = load i64, i64* %krn.count.1.slot, !dbg !9
  %t.698 = add i64 %t.697, 16, !dbg !9
  store i64 %t.698, i64* %krn.count.1.slot, !dbg !9
  br label %for.head.2, !dbg !9
for.end.4:
  %t.700 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.701 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.702 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.703 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.704 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.705 = mul i32 %t.701, %t.703, !dbg !11
  %t.706 = mul i32 %t.702, %t.703, !dbg !11
  %t.707 = mul i32 %t.706, %t.704, !dbg !11
  %t.708 = add i32 %t.700, %t.705, !dbg !11
  %t.709 = add i32 %t.708, %t.707, !dbg !11
  %t.710 = zext i32 %t.709 to i64, !dbg !11
  %t.711 = and i64 %t.710, 31, !dbg !11
  %t.712 = lshr i64 %t.710, 5, !dbg !11
  %t.713 = mul i64 %t.712, 8, !dbg !11
  %t.714 = load i64, i64* %acc.box0.low.slot, !dbg !11
  %t.715 = load i64, i64* %acc.box0.high.slot, !dbg !11
  %t.716 = load i64, i64* %acc.box1.low.slot, !dbg !11
  %t.717 = load i64, i64* %acc.box1.high.slot, !dbg !11
  %t.718 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.719 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.720 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.721 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.722 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.723 = mul i32 %t.719, %t.721, !dbg !11
  %t.724 = mul i32 %t.720, %t.721, !dbg !11
  %t.725 = mul i32 %t.724, %t.722, !dbg !11
  %t.726 = add i32 %t.718, %t.723, !dbg !11
  %t.727 = add i32 %t.726, %t.725, !dbg !11
  %t.728 = zext i32 %t.727 to i64, !dbg !11
  %t.729 = and i64 %t.728, 31, !dbg !11
  %t.730 = lshr i64 %t.728, 5, !dbg !11
  %t.731 = mul i64 %t.730, 8, !dbg !11
  %t.732 = add i64 %t.731, 32, !dbg !11
  %t.733 = add i64 %t.731, 64, !dbg !11
  %t.734 = add i64 %t.731, 96, !dbg !11
  %t.735 = add i64 0, 7, !dbg !11
  %t.736 = add i64 %t.731, 7, !dbg !11
  %t.737 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.738 = zext i32 %t.737 to i64, !dbg !11
  %t.739 = mul i64 %t.738, 128, !dbg !11
  %t.740 = add i64 %t.739, 0, !dbg !11
  %t.741 = icmp ult i64 %t.740, %out_n0, !dbg !11
  %t.742 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.743 = zext i32 %t.742 to i64, !dbg !11
  %t.744 = mul i64 %t.743, 128, !dbg !11
  %t.745 = add i64 %t.744, %t.731, !dbg !11
  %t.746 = icmp ult i64 %t.745, %out_n1, !dbg !11
  %t.747 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.748 = zext i32 %t.747 to i64, !dbg !11
  %t.749 = mul i64 %t.748, 128, !dbg !11
  %t.750 = add i64 %t.749, %t.735, !dbg !11
  %t.751 = icmp ult i64 %t.750, %out_n0, !dbg !11
  %t.752 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.753 = zext i32 %t.752 to i64, !dbg !11
  %t.754 = mul i64 %t.753, 128, !dbg !11
  %t.755 = add i64 %t.754, %t.736, !dbg !11
  %t.756 = icmp ult i64 %t.755, %out_n1, !dbg !11
  %t.757 = icmp sle i64 %t.714, 0, !dbg !11
  %t.758 = icmp slt i64 0, %t.715, !dbg !11
  %t.759 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.760 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.761 = and i1 %t.757, %t.758, !dbg !11
  %t.762 = and i1 %t.761, %t.759, !dbg !11
  %t.763 = and i1 %t.762, %t.760, !dbg !11
  %t.764 = icmp sle i64 %t.714, %t.735, !dbg !11
  %t.765 = icmp slt i64 %t.735, %t.715, !dbg !11
  %t.766 = icmp sle i64 %t.716, %t.736, !dbg !11
  %t.767 = icmp slt i64 %t.736, %t.717, !dbg !11
  %t.768 = and i1 %t.764, %t.765, !dbg !11
  %t.769 = and i1 %t.768, %t.766, !dbg !11
  %t.770 = and i1 %t.769, %t.767, !dbg !11
  %t.771 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.772 = and i1 %t.741, %t.746, !dbg !11
  %t.773 = and i1 %t.772, %t.751, !dbg !11
  %t.774 = and i1 %t.773, %t.756, !dbg !11
  %t.775 = and i1 %t.774, %t.763, !dbg !11
  %t.776 = and i1 %t.775, %t.770, !dbg !11
  %t.777 = and i1 %t.776, %t.771, !dbg !11
  br i1 %t.777, label %choose.taken.778, label %choose.missed.779, !dbg !11
choose.taken.778:
  %t.781 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.782 = zext i32 %t.781 to i64, !dbg !11
  %t.783 = mul i64 %t.782, 128, !dbg !11
  %t.784 = add i64 %t.783, 0, !dbg !11
  %t.785 = icmp ult i64 %t.784, %out_n0, !dbg !11
  %t.786 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.787 = zext i32 %t.786 to i64, !dbg !11
  %t.788 = mul i64 %t.787, 128, !dbg !11
  %t.789 = add i64 %t.788, %t.731, !dbg !11
  %t.790 = icmp ult i64 %t.789, %out_n1, !dbg !11
  %t.791 = mul i64 %t.784, %out_s0, !dbg !11
  %t.792 = add i64 %out_off, %t.791, !dbg !11
  %t.793 = mul i64 %t.789, %out_s1, !dbg !11
  %t.794 = add i64 %t.792, %t.793, !dbg !11
  %t.795 = mul i64 %t.794, 4, !dbg !11
  %t.796 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.795, !dbg !11
  %t.797 = bitcast i8 addrspace(1)* %t.796 to float addrspace(1)*, !dbg !11
  %t.798 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !11
  %t.799 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.800 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.798, float addrspace(1)* %t.797, <2 x i64> %t.799, <2 x i64> %t.800, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.780, !dbg !11
choose.missed.779:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.801 = load <64 x float>, <64 x float>* %acc.simd.0.slot, !dbg !11
  %t.802 = mul i64 %t.713, 32, !dbg !11
  %t.803 = mul i64 0, 4, !dbg !11
  %t.804 = add i64 %t.802, %t.803, !dbg !11
  %t.805 = lshr i64 %t.804, 2, !dbg !11
  %t.806 = and i64 %t.804, 3, !dbg !11
  %t.807 = shl i64 %t.805, 2, !dbg !11
  %t.808 = add i64 %t.807, %t.806, !dbg !11
  %t.809 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.808, !dbg !11
  %t.810 = bitcast i8 addrspace(3)* %t.809 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.801, float addrspace(3)* %t.810, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.811 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.812 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.813 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.814 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.815 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.816 = mul i32 %t.812, %t.814, !dbg !11
  %t.817 = mul i32 %t.813, %t.814, !dbg !11
  %t.818 = mul i32 %t.817, %t.815, !dbg !11
  %t.819 = add i32 %t.811, %t.816, !dbg !11
  %t.820 = add i32 %t.819, %t.818, !dbg !11
  %t.821 = zext i32 %t.820 to i64, !dbg !11
  %t.822 = and i64 %t.821, 31, !dbg !11
  %t.823 = lshr i64 %t.821, 5, !dbg !11
  %t.824 = add i64 %t.822, 0, !dbg !11
  %t.825 = lshr i64 %t.824, 3, !dbg !11
  %t.826 = and i64 %t.824, 7, !dbg !11
  %t.827 = add i64 %t.713, %t.825, !dbg !11
  %t.828 = mul i64 %t.827, 32, !dbg !11
  %t.829 = mul i64 %t.826, 4, !dbg !11
  %t.830 = add i64 %t.828, %t.829, !dbg !11
  %t.831 = lshr i64 %t.830, 2, !dbg !11
  %t.832 = and i64 %t.830, 3, !dbg !11
  %t.833 = shl i64 %t.831, 2, !dbg !11
  %t.834 = add i64 %t.833, %t.832, !dbg !11
  %t.835 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.834, !dbg !11
  %t.836 = bitcast i8 addrspace(3)* %t.835 to float addrspace(3)*, !dbg !11
  %t.837 = add i64 0, %t.825, !dbg !11
  %t.838 = add i64 %t.731, %t.826, !dbg !11
  %t.839 = load float, float addrspace(3)* %t.836, align 4, !dbg !11
  %t.840 = icmp sle i64 %t.714, %t.837, !dbg !11
  %t.841 = icmp slt i64 %t.837, %t.715, !dbg !11
  %t.842 = icmp sle i64 %t.716, %t.838, !dbg !11
  %t.843 = icmp slt i64 %t.838, %t.717, !dbg !11
  %t.844 = and i1 %t.840, %t.841, !dbg !11
  %t.845 = and i1 %t.844, %t.842, !dbg !11
  %t.846 = and i1 %t.845, %t.843, !dbg !11
  %t.847 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.848 = zext i32 %t.847 to i64, !dbg !11
  %t.849 = mul i64 %t.848, 128, !dbg !11
  %t.850 = add i64 %t.849, %t.837, !dbg !11
  %t.851 = icmp ult i64 %t.850, %out_n0, !dbg !11
  %t.852 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.853 = zext i32 %t.852 to i64, !dbg !11
  %t.854 = mul i64 %t.853, 128, !dbg !11
  %t.855 = add i64 %t.854, %t.838, !dbg !11
  %t.856 = icmp ult i64 %t.855, %out_n1, !dbg !11
  %t.857 = and i1 %t.846, %t.851, !dbg !11
  %t.858 = and i1 %t.857, %t.856, !dbg !11
  br i1 %t.858, label %guard.taken.859, label %guard.skip.860, !dbg !11
guard.taken.859:
  %t.861 = mul i64 %t.850, %out_s0, !dbg !11
  %t.862 = add i64 %out_off, %t.861, !dbg !11
  %t.863 = mul i64 %t.855, %out_s1, !dbg !11
  %t.864 = add i64 %t.862, %t.863, !dbg !11
  %t.865 = mul i64 %t.864, 4, !dbg !11
  %t.866 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.865, !dbg !11
  %t.867 = bitcast i8 addrspace(1)* %t.866 to float addrspace(1)*, !dbg !11
  store float %t.839, float addrspace(1)* %t.867, align 4, !dbg !11
  br label %guard.skip.860, !dbg !11
guard.skip.860:
  %t.868 = add i64 %t.822, 32, !dbg !11
  %t.869 = lshr i64 %t.868, 3, !dbg !11
  %t.870 = and i64 %t.868, 7, !dbg !11
  %t.871 = add i64 %t.713, %t.869, !dbg !11
  %t.872 = mul i64 %t.871, 32, !dbg !11
  %t.873 = mul i64 %t.870, 4, !dbg !11
  %t.874 = add i64 %t.872, %t.873, !dbg !11
  %t.875 = lshr i64 %t.874, 2, !dbg !11
  %t.876 = and i64 %t.874, 3, !dbg !11
  %t.877 = shl i64 %t.875, 2, !dbg !11
  %t.878 = add i64 %t.877, %t.876, !dbg !11
  %t.879 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.878, !dbg !11
  %t.880 = bitcast i8 addrspace(3)* %t.879 to float addrspace(3)*, !dbg !11
  %t.881 = add i64 0, %t.869, !dbg !11
  %t.882 = add i64 %t.731, %t.870, !dbg !11
  %t.883 = load float, float addrspace(3)* %t.880, align 4, !dbg !11
  %t.884 = icmp sle i64 %t.714, %t.881, !dbg !11
  %t.885 = icmp slt i64 %t.881, %t.715, !dbg !11
  %t.886 = icmp sle i64 %t.716, %t.882, !dbg !11
  %t.887 = icmp slt i64 %t.882, %t.717, !dbg !11
  %t.888 = and i1 %t.884, %t.885, !dbg !11
  %t.889 = and i1 %t.888, %t.886, !dbg !11
  %t.890 = and i1 %t.889, %t.887, !dbg !11
  %t.891 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.892 = zext i32 %t.891 to i64, !dbg !11
  %t.893 = mul i64 %t.892, 128, !dbg !11
  %t.894 = add i64 %t.893, %t.881, !dbg !11
  %t.895 = icmp ult i64 %t.894, %out_n0, !dbg !11
  %t.896 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.897 = zext i32 %t.896 to i64, !dbg !11
  %t.898 = mul i64 %t.897, 128, !dbg !11
  %t.899 = add i64 %t.898, %t.882, !dbg !11
  %t.900 = icmp ult i64 %t.899, %out_n1, !dbg !11
  %t.901 = and i1 %t.890, %t.895, !dbg !11
  %t.902 = and i1 %t.901, %t.900, !dbg !11
  br i1 %t.902, label %guard.taken.903, label %guard.skip.904, !dbg !11
guard.taken.903:
  %t.905 = mul i64 %t.894, %out_s0, !dbg !11
  %t.906 = add i64 %out_off, %t.905, !dbg !11
  %t.907 = mul i64 %t.899, %out_s1, !dbg !11
  %t.908 = add i64 %t.906, %t.907, !dbg !11
  %t.909 = mul i64 %t.908, 4, !dbg !11
  %t.910 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.909, !dbg !11
  %t.911 = bitcast i8 addrspace(1)* %t.910 to float addrspace(1)*, !dbg !11
  store float %t.883, float addrspace(1)* %t.911, align 4, !dbg !11
  br label %guard.skip.904, !dbg !11
guard.skip.904:
  br label %choose.end.780, !dbg !11
choose.end.780:
  %t.912 = add i64 8, 7, !dbg !11
  %t.913 = add i64 %t.731, 7, !dbg !11
  %t.914 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.915 = zext i32 %t.914 to i64, !dbg !11
  %t.916 = mul i64 %t.915, 128, !dbg !11
  %t.917 = add i64 %t.916, 8, !dbg !11
  %t.918 = icmp ult i64 %t.917, %out_n0, !dbg !11
  %t.919 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.920 = zext i32 %t.919 to i64, !dbg !11
  %t.921 = mul i64 %t.920, 128, !dbg !11
  %t.922 = add i64 %t.921, %t.731, !dbg !11
  %t.923 = icmp ult i64 %t.922, %out_n1, !dbg !11
  %t.924 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.925 = zext i32 %t.924 to i64, !dbg !11
  %t.926 = mul i64 %t.925, 128, !dbg !11
  %t.927 = add i64 %t.926, %t.912, !dbg !11
  %t.928 = icmp ult i64 %t.927, %out_n0, !dbg !11
  %t.929 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.930 = zext i32 %t.929 to i64, !dbg !11
  %t.931 = mul i64 %t.930, 128, !dbg !11
  %t.932 = add i64 %t.931, %t.913, !dbg !11
  %t.933 = icmp ult i64 %t.932, %out_n1, !dbg !11
  %t.934 = icmp sle i64 %t.714, 8, !dbg !11
  %t.935 = icmp slt i64 8, %t.715, !dbg !11
  %t.936 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.937 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.938 = and i1 %t.934, %t.935, !dbg !11
  %t.939 = and i1 %t.938, %t.936, !dbg !11
  %t.940 = and i1 %t.939, %t.937, !dbg !11
  %t.941 = icmp sle i64 %t.714, %t.912, !dbg !11
  %t.942 = icmp slt i64 %t.912, %t.715, !dbg !11
  %t.943 = icmp sle i64 %t.716, %t.913, !dbg !11
  %t.944 = icmp slt i64 %t.913, %t.717, !dbg !11
  %t.945 = and i1 %t.941, %t.942, !dbg !11
  %t.946 = and i1 %t.945, %t.943, !dbg !11
  %t.947 = and i1 %t.946, %t.944, !dbg !11
  %t.948 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.949 = and i1 %t.918, %t.923, !dbg !11
  %t.950 = and i1 %t.949, %t.928, !dbg !11
  %t.951 = and i1 %t.950, %t.933, !dbg !11
  %t.952 = and i1 %t.951, %t.940, !dbg !11
  %t.953 = and i1 %t.952, %t.947, !dbg !11
  %t.954 = and i1 %t.953, %t.948, !dbg !11
  br i1 %t.954, label %choose.taken.955, label %choose.missed.956, !dbg !11
choose.taken.955:
  %t.958 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.959 = zext i32 %t.958 to i64, !dbg !11
  %t.960 = mul i64 %t.959, 128, !dbg !11
  %t.961 = add i64 %t.960, 8, !dbg !11
  %t.962 = icmp ult i64 %t.961, %out_n0, !dbg !11
  %t.963 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.964 = zext i32 %t.963 to i64, !dbg !11
  %t.965 = mul i64 %t.964, 128, !dbg !11
  %t.966 = add i64 %t.965, %t.731, !dbg !11
  %t.967 = icmp ult i64 %t.966, %out_n1, !dbg !11
  %t.968 = mul i64 %t.961, %out_s0, !dbg !11
  %t.969 = add i64 %out_off, %t.968, !dbg !11
  %t.970 = mul i64 %t.966, %out_s1, !dbg !11
  %t.971 = add i64 %t.969, %t.970, !dbg !11
  %t.972 = mul i64 %t.971, 4, !dbg !11
  %t.973 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.972, !dbg !11
  %t.974 = bitcast i8 addrspace(1)* %t.973 to float addrspace(1)*, !dbg !11
  %t.975 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !11
  %t.976 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.977 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.975, float addrspace(1)* %t.974, <2 x i64> %t.976, <2 x i64> %t.977, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.957, !dbg !11
choose.missed.956:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.978 = load <64 x float>, <64 x float>* %acc.simd.1.slot, !dbg !11
  %t.979 = mul i64 %t.713, 32, !dbg !11
  %t.980 = mul i64 0, 4, !dbg !11
  %t.981 = add i64 %t.979, %t.980, !dbg !11
  %t.982 = lshr i64 %t.981, 2, !dbg !11
  %t.983 = and i64 %t.981, 3, !dbg !11
  %t.984 = shl i64 %t.982, 2, !dbg !11
  %t.985 = add i64 %t.984, %t.983, !dbg !11
  %t.986 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.985, !dbg !11
  %t.987 = bitcast i8 addrspace(3)* %t.986 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.978, float addrspace(3)* %t.987, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.988 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.989 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.990 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.991 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.992 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.993 = mul i32 %t.989, %t.991, !dbg !11
  %t.994 = mul i32 %t.990, %t.991, !dbg !11
  %t.995 = mul i32 %t.994, %t.992, !dbg !11
  %t.996 = add i32 %t.988, %t.993, !dbg !11
  %t.997 = add i32 %t.996, %t.995, !dbg !11
  %t.998 = zext i32 %t.997 to i64, !dbg !11
  %t.999 = and i64 %t.998, 31, !dbg !11
  %t.1000 = lshr i64 %t.998, 5, !dbg !11
  %t.1001 = add i64 %t.999, 0, !dbg !11
  %t.1002 = lshr i64 %t.1001, 3, !dbg !11
  %t.1003 = and i64 %t.1001, 7, !dbg !11
  %t.1004 = add i64 %t.713, %t.1002, !dbg !11
  %t.1005 = mul i64 %t.1004, 32, !dbg !11
  %t.1006 = mul i64 %t.1003, 4, !dbg !11
  %t.1007 = add i64 %t.1005, %t.1006, !dbg !11
  %t.1008 = lshr i64 %t.1007, 2, !dbg !11
  %t.1009 = and i64 %t.1007, 3, !dbg !11
  %t.1010 = shl i64 %t.1008, 2, !dbg !11
  %t.1011 = add i64 %t.1010, %t.1009, !dbg !11
  %t.1012 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1011, !dbg !11
  %t.1013 = bitcast i8 addrspace(3)* %t.1012 to float addrspace(3)*, !dbg !11
  %t.1014 = add i64 8, %t.1002, !dbg !11
  %t.1015 = add i64 %t.731, %t.1003, !dbg !11
  %t.1016 = load float, float addrspace(3)* %t.1013, align 4, !dbg !11
  %t.1017 = icmp sle i64 %t.714, %t.1014, !dbg !11
  %t.1018 = icmp slt i64 %t.1014, %t.715, !dbg !11
  %t.1019 = icmp sle i64 %t.716, %t.1015, !dbg !11
  %t.1020 = icmp slt i64 %t.1015, %t.717, !dbg !11
  %t.1021 = and i1 %t.1017, %t.1018, !dbg !11
  %t.1022 = and i1 %t.1021, %t.1019, !dbg !11
  %t.1023 = and i1 %t.1022, %t.1020, !dbg !11
  %t.1024 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1025 = zext i32 %t.1024 to i64, !dbg !11
  %t.1026 = mul i64 %t.1025, 128, !dbg !11
  %t.1027 = add i64 %t.1026, %t.1014, !dbg !11
  %t.1028 = icmp ult i64 %t.1027, %out_n0, !dbg !11
  %t.1029 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1030 = zext i32 %t.1029 to i64, !dbg !11
  %t.1031 = mul i64 %t.1030, 128, !dbg !11
  %t.1032 = add i64 %t.1031, %t.1015, !dbg !11
  %t.1033 = icmp ult i64 %t.1032, %out_n1, !dbg !11
  %t.1034 = and i1 %t.1023, %t.1028, !dbg !11
  %t.1035 = and i1 %t.1034, %t.1033, !dbg !11
  br i1 %t.1035, label %guard.taken.1036, label %guard.skip.1037, !dbg !11
guard.taken.1036:
  %t.1038 = mul i64 %t.1027, %out_s0, !dbg !11
  %t.1039 = add i64 %out_off, %t.1038, !dbg !11
  %t.1040 = mul i64 %t.1032, %out_s1, !dbg !11
  %t.1041 = add i64 %t.1039, %t.1040, !dbg !11
  %t.1042 = mul i64 %t.1041, 4, !dbg !11
  %t.1043 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1042, !dbg !11
  %t.1044 = bitcast i8 addrspace(1)* %t.1043 to float addrspace(1)*, !dbg !11
  store float %t.1016, float addrspace(1)* %t.1044, align 4, !dbg !11
  br label %guard.skip.1037, !dbg !11
guard.skip.1037:
  %t.1045 = add i64 %t.999, 32, !dbg !11
  %t.1046 = lshr i64 %t.1045, 3, !dbg !11
  %t.1047 = and i64 %t.1045, 7, !dbg !11
  %t.1048 = add i64 %t.713, %t.1046, !dbg !11
  %t.1049 = mul i64 %t.1048, 32, !dbg !11
  %t.1050 = mul i64 %t.1047, 4, !dbg !11
  %t.1051 = add i64 %t.1049, %t.1050, !dbg !11
  %t.1052 = lshr i64 %t.1051, 2, !dbg !11
  %t.1053 = and i64 %t.1051, 3, !dbg !11
  %t.1054 = shl i64 %t.1052, 2, !dbg !11
  %t.1055 = add i64 %t.1054, %t.1053, !dbg !11
  %t.1056 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1055, !dbg !11
  %t.1057 = bitcast i8 addrspace(3)* %t.1056 to float addrspace(3)*, !dbg !11
  %t.1058 = add i64 8, %t.1046, !dbg !11
  %t.1059 = add i64 %t.731, %t.1047, !dbg !11
  %t.1060 = load float, float addrspace(3)* %t.1057, align 4, !dbg !11
  %t.1061 = icmp sle i64 %t.714, %t.1058, !dbg !11
  %t.1062 = icmp slt i64 %t.1058, %t.715, !dbg !11
  %t.1063 = icmp sle i64 %t.716, %t.1059, !dbg !11
  %t.1064 = icmp slt i64 %t.1059, %t.717, !dbg !11
  %t.1065 = and i1 %t.1061, %t.1062, !dbg !11
  %t.1066 = and i1 %t.1065, %t.1063, !dbg !11
  %t.1067 = and i1 %t.1066, %t.1064, !dbg !11
  %t.1068 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1069 = zext i32 %t.1068 to i64, !dbg !11
  %t.1070 = mul i64 %t.1069, 128, !dbg !11
  %t.1071 = add i64 %t.1070, %t.1058, !dbg !11
  %t.1072 = icmp ult i64 %t.1071, %out_n0, !dbg !11
  %t.1073 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1074 = zext i32 %t.1073 to i64, !dbg !11
  %t.1075 = mul i64 %t.1074, 128, !dbg !11
  %t.1076 = add i64 %t.1075, %t.1059, !dbg !11
  %t.1077 = icmp ult i64 %t.1076, %out_n1, !dbg !11
  %t.1078 = and i1 %t.1067, %t.1072, !dbg !11
  %t.1079 = and i1 %t.1078, %t.1077, !dbg !11
  br i1 %t.1079, label %guard.taken.1080, label %guard.skip.1081, !dbg !11
guard.taken.1080:
  %t.1082 = mul i64 %t.1071, %out_s0, !dbg !11
  %t.1083 = add i64 %out_off, %t.1082, !dbg !11
  %t.1084 = mul i64 %t.1076, %out_s1, !dbg !11
  %t.1085 = add i64 %t.1083, %t.1084, !dbg !11
  %t.1086 = mul i64 %t.1085, 4, !dbg !11
  %t.1087 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1086, !dbg !11
  %t.1088 = bitcast i8 addrspace(1)* %t.1087 to float addrspace(1)*, !dbg !11
  store float %t.1060, float addrspace(1)* %t.1088, align 4, !dbg !11
  br label %guard.skip.1081, !dbg !11
guard.skip.1081:
  br label %choose.end.957, !dbg !11
choose.end.957:
  %t.1089 = add i64 0, 7, !dbg !11
  %t.1090 = add i64 %t.732, 7, !dbg !11
  %t.1091 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1092 = zext i32 %t.1091 to i64, !dbg !11
  %t.1093 = mul i64 %t.1092, 128, !dbg !11
  %t.1094 = add i64 %t.1093, 0, !dbg !11
  %t.1095 = icmp ult i64 %t.1094, %out_n0, !dbg !11
  %t.1096 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1097 = zext i32 %t.1096 to i64, !dbg !11
  %t.1098 = mul i64 %t.1097, 128, !dbg !11
  %t.1099 = add i64 %t.1098, %t.732, !dbg !11
  %t.1100 = icmp ult i64 %t.1099, %out_n1, !dbg !11
  %t.1101 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1102 = zext i32 %t.1101 to i64, !dbg !11
  %t.1103 = mul i64 %t.1102, 128, !dbg !11
  %t.1104 = add i64 %t.1103, %t.1089, !dbg !11
  %t.1105 = icmp ult i64 %t.1104, %out_n0, !dbg !11
  %t.1106 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1107 = zext i32 %t.1106 to i64, !dbg !11
  %t.1108 = mul i64 %t.1107, 128, !dbg !11
  %t.1109 = add i64 %t.1108, %t.1090, !dbg !11
  %t.1110 = icmp ult i64 %t.1109, %out_n1, !dbg !11
  %t.1111 = icmp sle i64 %t.714, 0, !dbg !11
  %t.1112 = icmp slt i64 0, %t.715, !dbg !11
  %t.1113 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.1114 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.1115 = and i1 %t.1111, %t.1112, !dbg !11
  %t.1116 = and i1 %t.1115, %t.1113, !dbg !11
  %t.1117 = and i1 %t.1116, %t.1114, !dbg !11
  %t.1118 = icmp sle i64 %t.714, %t.1089, !dbg !11
  %t.1119 = icmp slt i64 %t.1089, %t.715, !dbg !11
  %t.1120 = icmp sle i64 %t.716, %t.1090, !dbg !11
  %t.1121 = icmp slt i64 %t.1090, %t.717, !dbg !11
  %t.1122 = and i1 %t.1118, %t.1119, !dbg !11
  %t.1123 = and i1 %t.1122, %t.1120, !dbg !11
  %t.1124 = and i1 %t.1123, %t.1121, !dbg !11
  %t.1125 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1126 = and i1 %t.1095, %t.1100, !dbg !11
  %t.1127 = and i1 %t.1126, %t.1105, !dbg !11
  %t.1128 = and i1 %t.1127, %t.1110, !dbg !11
  %t.1129 = and i1 %t.1128, %t.1117, !dbg !11
  %t.1130 = and i1 %t.1129, %t.1124, !dbg !11
  %t.1131 = and i1 %t.1130, %t.1125, !dbg !11
  br i1 %t.1131, label %choose.taken.1132, label %choose.missed.1133, !dbg !11
choose.taken.1132:
  %t.1135 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1136 = zext i32 %t.1135 to i64, !dbg !11
  %t.1137 = mul i64 %t.1136, 128, !dbg !11
  %t.1138 = add i64 %t.1137, 0, !dbg !11
  %t.1139 = icmp ult i64 %t.1138, %out_n0, !dbg !11
  %t.1140 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1141 = zext i32 %t.1140 to i64, !dbg !11
  %t.1142 = mul i64 %t.1141, 128, !dbg !11
  %t.1143 = add i64 %t.1142, %t.732, !dbg !11
  %t.1144 = icmp ult i64 %t.1143, %out_n1, !dbg !11
  %t.1145 = mul i64 %t.1138, %out_s0, !dbg !11
  %t.1146 = add i64 %out_off, %t.1145, !dbg !11
  %t.1147 = mul i64 %t.1143, %out_s1, !dbg !11
  %t.1148 = add i64 %t.1146, %t.1147, !dbg !11
  %t.1149 = mul i64 %t.1148, 4, !dbg !11
  %t.1150 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1149, !dbg !11
  %t.1151 = bitcast i8 addrspace(1)* %t.1150 to float addrspace(1)*, !dbg !11
  %t.1152 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !11
  %t.1153 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1154 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1152, float addrspace(1)* %t.1151, <2 x i64> %t.1153, <2 x i64> %t.1154, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1134, !dbg !11
choose.missed.1133:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1155 = load <64 x float>, <64 x float>* %acc.simd.2.slot, !dbg !11
  %t.1156 = mul i64 %t.713, 32, !dbg !11
  %t.1157 = mul i64 0, 4, !dbg !11
  %t.1158 = add i64 %t.1156, %t.1157, !dbg !11
  %t.1159 = lshr i64 %t.1158, 2, !dbg !11
  %t.1160 = and i64 %t.1158, 3, !dbg !11
  %t.1161 = shl i64 %t.1159, 2, !dbg !11
  %t.1162 = add i64 %t.1161, %t.1160, !dbg !11
  %t.1163 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1162, !dbg !11
  %t.1164 = bitcast i8 addrspace(3)* %t.1163 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1155, float addrspace(3)* %t.1164, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1165 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1166 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1167 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1168 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1169 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1170 = mul i32 %t.1166, %t.1168, !dbg !11
  %t.1171 = mul i32 %t.1167, %t.1168, !dbg !11
  %t.1172 = mul i32 %t.1171, %t.1169, !dbg !11
  %t.1173 = add i32 %t.1165, %t.1170, !dbg !11
  %t.1174 = add i32 %t.1173, %t.1172, !dbg !11
  %t.1175 = zext i32 %t.1174 to i64, !dbg !11
  %t.1176 = and i64 %t.1175, 31, !dbg !11
  %t.1177 = lshr i64 %t.1175, 5, !dbg !11
  %t.1178 = add i64 %t.1176, 0, !dbg !11
  %t.1179 = lshr i64 %t.1178, 3, !dbg !11
  %t.1180 = and i64 %t.1178, 7, !dbg !11
  %t.1181 = add i64 %t.713, %t.1179, !dbg !11
  %t.1182 = mul i64 %t.1181, 32, !dbg !11
  %t.1183 = mul i64 %t.1180, 4, !dbg !11
  %t.1184 = add i64 %t.1182, %t.1183, !dbg !11
  %t.1185 = lshr i64 %t.1184, 2, !dbg !11
  %t.1186 = and i64 %t.1184, 3, !dbg !11
  %t.1187 = shl i64 %t.1185, 2, !dbg !11
  %t.1188 = add i64 %t.1187, %t.1186, !dbg !11
  %t.1189 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1188, !dbg !11
  %t.1190 = bitcast i8 addrspace(3)* %t.1189 to float addrspace(3)*, !dbg !11
  %t.1191 = add i64 0, %t.1179, !dbg !11
  %t.1192 = add i64 %t.732, %t.1180, !dbg !11
  %t.1193 = load float, float addrspace(3)* %t.1190, align 4, !dbg !11
  %t.1194 = icmp sle i64 %t.714, %t.1191, !dbg !11
  %t.1195 = icmp slt i64 %t.1191, %t.715, !dbg !11
  %t.1196 = icmp sle i64 %t.716, %t.1192, !dbg !11
  %t.1197 = icmp slt i64 %t.1192, %t.717, !dbg !11
  %t.1198 = and i1 %t.1194, %t.1195, !dbg !11
  %t.1199 = and i1 %t.1198, %t.1196, !dbg !11
  %t.1200 = and i1 %t.1199, %t.1197, !dbg !11
  %t.1201 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1202 = zext i32 %t.1201 to i64, !dbg !11
  %t.1203 = mul i64 %t.1202, 128, !dbg !11
  %t.1204 = add i64 %t.1203, %t.1191, !dbg !11
  %t.1205 = icmp ult i64 %t.1204, %out_n0, !dbg !11
  %t.1206 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1207 = zext i32 %t.1206 to i64, !dbg !11
  %t.1208 = mul i64 %t.1207, 128, !dbg !11
  %t.1209 = add i64 %t.1208, %t.1192, !dbg !11
  %t.1210 = icmp ult i64 %t.1209, %out_n1, !dbg !11
  %t.1211 = and i1 %t.1200, %t.1205, !dbg !11
  %t.1212 = and i1 %t.1211, %t.1210, !dbg !11
  br i1 %t.1212, label %guard.taken.1213, label %guard.skip.1214, !dbg !11
guard.taken.1213:
  %t.1215 = mul i64 %t.1204, %out_s0, !dbg !11
  %t.1216 = add i64 %out_off, %t.1215, !dbg !11
  %t.1217 = mul i64 %t.1209, %out_s1, !dbg !11
  %t.1218 = add i64 %t.1216, %t.1217, !dbg !11
  %t.1219 = mul i64 %t.1218, 4, !dbg !11
  %t.1220 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1219, !dbg !11
  %t.1221 = bitcast i8 addrspace(1)* %t.1220 to float addrspace(1)*, !dbg !11
  store float %t.1193, float addrspace(1)* %t.1221, align 4, !dbg !11
  br label %guard.skip.1214, !dbg !11
guard.skip.1214:
  %t.1222 = add i64 %t.1176, 32, !dbg !11
  %t.1223 = lshr i64 %t.1222, 3, !dbg !11
  %t.1224 = and i64 %t.1222, 7, !dbg !11
  %t.1225 = add i64 %t.713, %t.1223, !dbg !11
  %t.1226 = mul i64 %t.1225, 32, !dbg !11
  %t.1227 = mul i64 %t.1224, 4, !dbg !11
  %t.1228 = add i64 %t.1226, %t.1227, !dbg !11
  %t.1229 = lshr i64 %t.1228, 2, !dbg !11
  %t.1230 = and i64 %t.1228, 3, !dbg !11
  %t.1231 = shl i64 %t.1229, 2, !dbg !11
  %t.1232 = add i64 %t.1231, %t.1230, !dbg !11
  %t.1233 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1232, !dbg !11
  %t.1234 = bitcast i8 addrspace(3)* %t.1233 to float addrspace(3)*, !dbg !11
  %t.1235 = add i64 0, %t.1223, !dbg !11
  %t.1236 = add i64 %t.732, %t.1224, !dbg !11
  %t.1237 = load float, float addrspace(3)* %t.1234, align 4, !dbg !11
  %t.1238 = icmp sle i64 %t.714, %t.1235, !dbg !11
  %t.1239 = icmp slt i64 %t.1235, %t.715, !dbg !11
  %t.1240 = icmp sle i64 %t.716, %t.1236, !dbg !11
  %t.1241 = icmp slt i64 %t.1236, %t.717, !dbg !11
  %t.1242 = and i1 %t.1238, %t.1239, !dbg !11
  %t.1243 = and i1 %t.1242, %t.1240, !dbg !11
  %t.1244 = and i1 %t.1243, %t.1241, !dbg !11
  %t.1245 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1246 = zext i32 %t.1245 to i64, !dbg !11
  %t.1247 = mul i64 %t.1246, 128, !dbg !11
  %t.1248 = add i64 %t.1247, %t.1235, !dbg !11
  %t.1249 = icmp ult i64 %t.1248, %out_n0, !dbg !11
  %t.1250 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1251 = zext i32 %t.1250 to i64, !dbg !11
  %t.1252 = mul i64 %t.1251, 128, !dbg !11
  %t.1253 = add i64 %t.1252, %t.1236, !dbg !11
  %t.1254 = icmp ult i64 %t.1253, %out_n1, !dbg !11
  %t.1255 = and i1 %t.1244, %t.1249, !dbg !11
  %t.1256 = and i1 %t.1255, %t.1254, !dbg !11
  br i1 %t.1256, label %guard.taken.1257, label %guard.skip.1258, !dbg !11
guard.taken.1257:
  %t.1259 = mul i64 %t.1248, %out_s0, !dbg !11
  %t.1260 = add i64 %out_off, %t.1259, !dbg !11
  %t.1261 = mul i64 %t.1253, %out_s1, !dbg !11
  %t.1262 = add i64 %t.1260, %t.1261, !dbg !11
  %t.1263 = mul i64 %t.1262, 4, !dbg !11
  %t.1264 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1263, !dbg !11
  %t.1265 = bitcast i8 addrspace(1)* %t.1264 to float addrspace(1)*, !dbg !11
  store float %t.1237, float addrspace(1)* %t.1265, align 4, !dbg !11
  br label %guard.skip.1258, !dbg !11
guard.skip.1258:
  br label %choose.end.1134, !dbg !11
choose.end.1134:
  %t.1266 = add i64 8, 7, !dbg !11
  %t.1267 = add i64 %t.732, 7, !dbg !11
  %t.1268 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1269 = zext i32 %t.1268 to i64, !dbg !11
  %t.1270 = mul i64 %t.1269, 128, !dbg !11
  %t.1271 = add i64 %t.1270, 8, !dbg !11
  %t.1272 = icmp ult i64 %t.1271, %out_n0, !dbg !11
  %t.1273 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1274 = zext i32 %t.1273 to i64, !dbg !11
  %t.1275 = mul i64 %t.1274, 128, !dbg !11
  %t.1276 = add i64 %t.1275, %t.732, !dbg !11
  %t.1277 = icmp ult i64 %t.1276, %out_n1, !dbg !11
  %t.1278 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1279 = zext i32 %t.1278 to i64, !dbg !11
  %t.1280 = mul i64 %t.1279, 128, !dbg !11
  %t.1281 = add i64 %t.1280, %t.1266, !dbg !11
  %t.1282 = icmp ult i64 %t.1281, %out_n0, !dbg !11
  %t.1283 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1284 = zext i32 %t.1283 to i64, !dbg !11
  %t.1285 = mul i64 %t.1284, 128, !dbg !11
  %t.1286 = add i64 %t.1285, %t.1267, !dbg !11
  %t.1287 = icmp ult i64 %t.1286, %out_n1, !dbg !11
  %t.1288 = icmp sle i64 %t.714, 8, !dbg !11
  %t.1289 = icmp slt i64 8, %t.715, !dbg !11
  %t.1290 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.1291 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.1292 = and i1 %t.1288, %t.1289, !dbg !11
  %t.1293 = and i1 %t.1292, %t.1290, !dbg !11
  %t.1294 = and i1 %t.1293, %t.1291, !dbg !11
  %t.1295 = icmp sle i64 %t.714, %t.1266, !dbg !11
  %t.1296 = icmp slt i64 %t.1266, %t.715, !dbg !11
  %t.1297 = icmp sle i64 %t.716, %t.1267, !dbg !11
  %t.1298 = icmp slt i64 %t.1267, %t.717, !dbg !11
  %t.1299 = and i1 %t.1295, %t.1296, !dbg !11
  %t.1300 = and i1 %t.1299, %t.1297, !dbg !11
  %t.1301 = and i1 %t.1300, %t.1298, !dbg !11
  %t.1302 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1303 = and i1 %t.1272, %t.1277, !dbg !11
  %t.1304 = and i1 %t.1303, %t.1282, !dbg !11
  %t.1305 = and i1 %t.1304, %t.1287, !dbg !11
  %t.1306 = and i1 %t.1305, %t.1294, !dbg !11
  %t.1307 = and i1 %t.1306, %t.1301, !dbg !11
  %t.1308 = and i1 %t.1307, %t.1302, !dbg !11
  br i1 %t.1308, label %choose.taken.1309, label %choose.missed.1310, !dbg !11
choose.taken.1309:
  %t.1312 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1313 = zext i32 %t.1312 to i64, !dbg !11
  %t.1314 = mul i64 %t.1313, 128, !dbg !11
  %t.1315 = add i64 %t.1314, 8, !dbg !11
  %t.1316 = icmp ult i64 %t.1315, %out_n0, !dbg !11
  %t.1317 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1318 = zext i32 %t.1317 to i64, !dbg !11
  %t.1319 = mul i64 %t.1318, 128, !dbg !11
  %t.1320 = add i64 %t.1319, %t.732, !dbg !11
  %t.1321 = icmp ult i64 %t.1320, %out_n1, !dbg !11
  %t.1322 = mul i64 %t.1315, %out_s0, !dbg !11
  %t.1323 = add i64 %out_off, %t.1322, !dbg !11
  %t.1324 = mul i64 %t.1320, %out_s1, !dbg !11
  %t.1325 = add i64 %t.1323, %t.1324, !dbg !11
  %t.1326 = mul i64 %t.1325, 4, !dbg !11
  %t.1327 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1326, !dbg !11
  %t.1328 = bitcast i8 addrspace(1)* %t.1327 to float addrspace(1)*, !dbg !11
  %t.1329 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !11
  %t.1330 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1331 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1329, float addrspace(1)* %t.1328, <2 x i64> %t.1330, <2 x i64> %t.1331, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1311, !dbg !11
choose.missed.1310:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1332 = load <64 x float>, <64 x float>* %acc.simd.3.slot, !dbg !11
  %t.1333 = mul i64 %t.713, 32, !dbg !11
  %t.1334 = mul i64 0, 4, !dbg !11
  %t.1335 = add i64 %t.1333, %t.1334, !dbg !11
  %t.1336 = lshr i64 %t.1335, 2, !dbg !11
  %t.1337 = and i64 %t.1335, 3, !dbg !11
  %t.1338 = shl i64 %t.1336, 2, !dbg !11
  %t.1339 = add i64 %t.1338, %t.1337, !dbg !11
  %t.1340 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1339, !dbg !11
  %t.1341 = bitcast i8 addrspace(3)* %t.1340 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1332, float addrspace(3)* %t.1341, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1342 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1343 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1344 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1345 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1346 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1347 = mul i32 %t.1343, %t.1345, !dbg !11
  %t.1348 = mul i32 %t.1344, %t.1345, !dbg !11
  %t.1349 = mul i32 %t.1348, %t.1346, !dbg !11
  %t.1350 = add i32 %t.1342, %t.1347, !dbg !11
  %t.1351 = add i32 %t.1350, %t.1349, !dbg !11
  %t.1352 = zext i32 %t.1351 to i64, !dbg !11
  %t.1353 = and i64 %t.1352, 31, !dbg !11
  %t.1354 = lshr i64 %t.1352, 5, !dbg !11
  %t.1355 = add i64 %t.1353, 0, !dbg !11
  %t.1356 = lshr i64 %t.1355, 3, !dbg !11
  %t.1357 = and i64 %t.1355, 7, !dbg !11
  %t.1358 = add i64 %t.713, %t.1356, !dbg !11
  %t.1359 = mul i64 %t.1358, 32, !dbg !11
  %t.1360 = mul i64 %t.1357, 4, !dbg !11
  %t.1361 = add i64 %t.1359, %t.1360, !dbg !11
  %t.1362 = lshr i64 %t.1361, 2, !dbg !11
  %t.1363 = and i64 %t.1361, 3, !dbg !11
  %t.1364 = shl i64 %t.1362, 2, !dbg !11
  %t.1365 = add i64 %t.1364, %t.1363, !dbg !11
  %t.1366 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1365, !dbg !11
  %t.1367 = bitcast i8 addrspace(3)* %t.1366 to float addrspace(3)*, !dbg !11
  %t.1368 = add i64 8, %t.1356, !dbg !11
  %t.1369 = add i64 %t.732, %t.1357, !dbg !11
  %t.1370 = load float, float addrspace(3)* %t.1367, align 4, !dbg !11
  %t.1371 = icmp sle i64 %t.714, %t.1368, !dbg !11
  %t.1372 = icmp slt i64 %t.1368, %t.715, !dbg !11
  %t.1373 = icmp sle i64 %t.716, %t.1369, !dbg !11
  %t.1374 = icmp slt i64 %t.1369, %t.717, !dbg !11
  %t.1375 = and i1 %t.1371, %t.1372, !dbg !11
  %t.1376 = and i1 %t.1375, %t.1373, !dbg !11
  %t.1377 = and i1 %t.1376, %t.1374, !dbg !11
  %t.1378 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1379 = zext i32 %t.1378 to i64, !dbg !11
  %t.1380 = mul i64 %t.1379, 128, !dbg !11
  %t.1381 = add i64 %t.1380, %t.1368, !dbg !11
  %t.1382 = icmp ult i64 %t.1381, %out_n0, !dbg !11
  %t.1383 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1384 = zext i32 %t.1383 to i64, !dbg !11
  %t.1385 = mul i64 %t.1384, 128, !dbg !11
  %t.1386 = add i64 %t.1385, %t.1369, !dbg !11
  %t.1387 = icmp ult i64 %t.1386, %out_n1, !dbg !11
  %t.1388 = and i1 %t.1377, %t.1382, !dbg !11
  %t.1389 = and i1 %t.1388, %t.1387, !dbg !11
  br i1 %t.1389, label %guard.taken.1390, label %guard.skip.1391, !dbg !11
guard.taken.1390:
  %t.1392 = mul i64 %t.1381, %out_s0, !dbg !11
  %t.1393 = add i64 %out_off, %t.1392, !dbg !11
  %t.1394 = mul i64 %t.1386, %out_s1, !dbg !11
  %t.1395 = add i64 %t.1393, %t.1394, !dbg !11
  %t.1396 = mul i64 %t.1395, 4, !dbg !11
  %t.1397 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1396, !dbg !11
  %t.1398 = bitcast i8 addrspace(1)* %t.1397 to float addrspace(1)*, !dbg !11
  store float %t.1370, float addrspace(1)* %t.1398, align 4, !dbg !11
  br label %guard.skip.1391, !dbg !11
guard.skip.1391:
  %t.1399 = add i64 %t.1353, 32, !dbg !11
  %t.1400 = lshr i64 %t.1399, 3, !dbg !11
  %t.1401 = and i64 %t.1399, 7, !dbg !11
  %t.1402 = add i64 %t.713, %t.1400, !dbg !11
  %t.1403 = mul i64 %t.1402, 32, !dbg !11
  %t.1404 = mul i64 %t.1401, 4, !dbg !11
  %t.1405 = add i64 %t.1403, %t.1404, !dbg !11
  %t.1406 = lshr i64 %t.1405, 2, !dbg !11
  %t.1407 = and i64 %t.1405, 3, !dbg !11
  %t.1408 = shl i64 %t.1406, 2, !dbg !11
  %t.1409 = add i64 %t.1408, %t.1407, !dbg !11
  %t.1410 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1409, !dbg !11
  %t.1411 = bitcast i8 addrspace(3)* %t.1410 to float addrspace(3)*, !dbg !11
  %t.1412 = add i64 8, %t.1400, !dbg !11
  %t.1413 = add i64 %t.732, %t.1401, !dbg !11
  %t.1414 = load float, float addrspace(3)* %t.1411, align 4, !dbg !11
  %t.1415 = icmp sle i64 %t.714, %t.1412, !dbg !11
  %t.1416 = icmp slt i64 %t.1412, %t.715, !dbg !11
  %t.1417 = icmp sle i64 %t.716, %t.1413, !dbg !11
  %t.1418 = icmp slt i64 %t.1413, %t.717, !dbg !11
  %t.1419 = and i1 %t.1415, %t.1416, !dbg !11
  %t.1420 = and i1 %t.1419, %t.1417, !dbg !11
  %t.1421 = and i1 %t.1420, %t.1418, !dbg !11
  %t.1422 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1423 = zext i32 %t.1422 to i64, !dbg !11
  %t.1424 = mul i64 %t.1423, 128, !dbg !11
  %t.1425 = add i64 %t.1424, %t.1412, !dbg !11
  %t.1426 = icmp ult i64 %t.1425, %out_n0, !dbg !11
  %t.1427 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1428 = zext i32 %t.1427 to i64, !dbg !11
  %t.1429 = mul i64 %t.1428, 128, !dbg !11
  %t.1430 = add i64 %t.1429, %t.1413, !dbg !11
  %t.1431 = icmp ult i64 %t.1430, %out_n1, !dbg !11
  %t.1432 = and i1 %t.1421, %t.1426, !dbg !11
  %t.1433 = and i1 %t.1432, %t.1431, !dbg !11
  br i1 %t.1433, label %guard.taken.1434, label %guard.skip.1435, !dbg !11
guard.taken.1434:
  %t.1436 = mul i64 %t.1425, %out_s0, !dbg !11
  %t.1437 = add i64 %out_off, %t.1436, !dbg !11
  %t.1438 = mul i64 %t.1430, %out_s1, !dbg !11
  %t.1439 = add i64 %t.1437, %t.1438, !dbg !11
  %t.1440 = mul i64 %t.1439, 4, !dbg !11
  %t.1441 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1440, !dbg !11
  %t.1442 = bitcast i8 addrspace(1)* %t.1441 to float addrspace(1)*, !dbg !11
  store float %t.1414, float addrspace(1)* %t.1442, align 4, !dbg !11
  br label %guard.skip.1435, !dbg !11
guard.skip.1435:
  br label %choose.end.1311, !dbg !11
choose.end.1311:
  %t.1443 = add i64 0, 7, !dbg !11
  %t.1444 = add i64 %t.733, 7, !dbg !11
  %t.1445 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1446 = zext i32 %t.1445 to i64, !dbg !11
  %t.1447 = mul i64 %t.1446, 128, !dbg !11
  %t.1448 = add i64 %t.1447, 0, !dbg !11
  %t.1449 = icmp ult i64 %t.1448, %out_n0, !dbg !11
  %t.1450 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1451 = zext i32 %t.1450 to i64, !dbg !11
  %t.1452 = mul i64 %t.1451, 128, !dbg !11
  %t.1453 = add i64 %t.1452, %t.733, !dbg !11
  %t.1454 = icmp ult i64 %t.1453, %out_n1, !dbg !11
  %t.1455 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1456 = zext i32 %t.1455 to i64, !dbg !11
  %t.1457 = mul i64 %t.1456, 128, !dbg !11
  %t.1458 = add i64 %t.1457, %t.1443, !dbg !11
  %t.1459 = icmp ult i64 %t.1458, %out_n0, !dbg !11
  %t.1460 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1461 = zext i32 %t.1460 to i64, !dbg !11
  %t.1462 = mul i64 %t.1461, 128, !dbg !11
  %t.1463 = add i64 %t.1462, %t.1444, !dbg !11
  %t.1464 = icmp ult i64 %t.1463, %out_n1, !dbg !11
  %t.1465 = icmp sle i64 %t.714, 0, !dbg !11
  %t.1466 = icmp slt i64 0, %t.715, !dbg !11
  %t.1467 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.1468 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.1469 = and i1 %t.1465, %t.1466, !dbg !11
  %t.1470 = and i1 %t.1469, %t.1467, !dbg !11
  %t.1471 = and i1 %t.1470, %t.1468, !dbg !11
  %t.1472 = icmp sle i64 %t.714, %t.1443, !dbg !11
  %t.1473 = icmp slt i64 %t.1443, %t.715, !dbg !11
  %t.1474 = icmp sle i64 %t.716, %t.1444, !dbg !11
  %t.1475 = icmp slt i64 %t.1444, %t.717, !dbg !11
  %t.1476 = and i1 %t.1472, %t.1473, !dbg !11
  %t.1477 = and i1 %t.1476, %t.1474, !dbg !11
  %t.1478 = and i1 %t.1477, %t.1475, !dbg !11
  %t.1479 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1480 = and i1 %t.1449, %t.1454, !dbg !11
  %t.1481 = and i1 %t.1480, %t.1459, !dbg !11
  %t.1482 = and i1 %t.1481, %t.1464, !dbg !11
  %t.1483 = and i1 %t.1482, %t.1471, !dbg !11
  %t.1484 = and i1 %t.1483, %t.1478, !dbg !11
  %t.1485 = and i1 %t.1484, %t.1479, !dbg !11
  br i1 %t.1485, label %choose.taken.1486, label %choose.missed.1487, !dbg !11
choose.taken.1486:
  %t.1489 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1490 = zext i32 %t.1489 to i64, !dbg !11
  %t.1491 = mul i64 %t.1490, 128, !dbg !11
  %t.1492 = add i64 %t.1491, 0, !dbg !11
  %t.1493 = icmp ult i64 %t.1492, %out_n0, !dbg !11
  %t.1494 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1495 = zext i32 %t.1494 to i64, !dbg !11
  %t.1496 = mul i64 %t.1495, 128, !dbg !11
  %t.1497 = add i64 %t.1496, %t.733, !dbg !11
  %t.1498 = icmp ult i64 %t.1497, %out_n1, !dbg !11
  %t.1499 = mul i64 %t.1492, %out_s0, !dbg !11
  %t.1500 = add i64 %out_off, %t.1499, !dbg !11
  %t.1501 = mul i64 %t.1497, %out_s1, !dbg !11
  %t.1502 = add i64 %t.1500, %t.1501, !dbg !11
  %t.1503 = mul i64 %t.1502, 4, !dbg !11
  %t.1504 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1503, !dbg !11
  %t.1505 = bitcast i8 addrspace(1)* %t.1504 to float addrspace(1)*, !dbg !11
  %t.1506 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !11
  %t.1507 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1508 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1506, float addrspace(1)* %t.1505, <2 x i64> %t.1507, <2 x i64> %t.1508, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1488, !dbg !11
choose.missed.1487:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1509 = load <64 x float>, <64 x float>* %acc.simd.4.slot, !dbg !11
  %t.1510 = mul i64 %t.713, 32, !dbg !11
  %t.1511 = mul i64 0, 4, !dbg !11
  %t.1512 = add i64 %t.1510, %t.1511, !dbg !11
  %t.1513 = lshr i64 %t.1512, 2, !dbg !11
  %t.1514 = and i64 %t.1512, 3, !dbg !11
  %t.1515 = shl i64 %t.1513, 2, !dbg !11
  %t.1516 = add i64 %t.1515, %t.1514, !dbg !11
  %t.1517 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1516, !dbg !11
  %t.1518 = bitcast i8 addrspace(3)* %t.1517 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1509, float addrspace(3)* %t.1518, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1519 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1520 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1521 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1522 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1523 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1524 = mul i32 %t.1520, %t.1522, !dbg !11
  %t.1525 = mul i32 %t.1521, %t.1522, !dbg !11
  %t.1526 = mul i32 %t.1525, %t.1523, !dbg !11
  %t.1527 = add i32 %t.1519, %t.1524, !dbg !11
  %t.1528 = add i32 %t.1527, %t.1526, !dbg !11
  %t.1529 = zext i32 %t.1528 to i64, !dbg !11
  %t.1530 = and i64 %t.1529, 31, !dbg !11
  %t.1531 = lshr i64 %t.1529, 5, !dbg !11
  %t.1532 = add i64 %t.1530, 0, !dbg !11
  %t.1533 = lshr i64 %t.1532, 3, !dbg !11
  %t.1534 = and i64 %t.1532, 7, !dbg !11
  %t.1535 = add i64 %t.713, %t.1533, !dbg !11
  %t.1536 = mul i64 %t.1535, 32, !dbg !11
  %t.1537 = mul i64 %t.1534, 4, !dbg !11
  %t.1538 = add i64 %t.1536, %t.1537, !dbg !11
  %t.1539 = lshr i64 %t.1538, 2, !dbg !11
  %t.1540 = and i64 %t.1538, 3, !dbg !11
  %t.1541 = shl i64 %t.1539, 2, !dbg !11
  %t.1542 = add i64 %t.1541, %t.1540, !dbg !11
  %t.1543 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1542, !dbg !11
  %t.1544 = bitcast i8 addrspace(3)* %t.1543 to float addrspace(3)*, !dbg !11
  %t.1545 = add i64 0, %t.1533, !dbg !11
  %t.1546 = add i64 %t.733, %t.1534, !dbg !11
  %t.1547 = load float, float addrspace(3)* %t.1544, align 4, !dbg !11
  %t.1548 = icmp sle i64 %t.714, %t.1545, !dbg !11
  %t.1549 = icmp slt i64 %t.1545, %t.715, !dbg !11
  %t.1550 = icmp sle i64 %t.716, %t.1546, !dbg !11
  %t.1551 = icmp slt i64 %t.1546, %t.717, !dbg !11
  %t.1552 = and i1 %t.1548, %t.1549, !dbg !11
  %t.1553 = and i1 %t.1552, %t.1550, !dbg !11
  %t.1554 = and i1 %t.1553, %t.1551, !dbg !11
  %t.1555 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1556 = zext i32 %t.1555 to i64, !dbg !11
  %t.1557 = mul i64 %t.1556, 128, !dbg !11
  %t.1558 = add i64 %t.1557, %t.1545, !dbg !11
  %t.1559 = icmp ult i64 %t.1558, %out_n0, !dbg !11
  %t.1560 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1561 = zext i32 %t.1560 to i64, !dbg !11
  %t.1562 = mul i64 %t.1561, 128, !dbg !11
  %t.1563 = add i64 %t.1562, %t.1546, !dbg !11
  %t.1564 = icmp ult i64 %t.1563, %out_n1, !dbg !11
  %t.1565 = and i1 %t.1554, %t.1559, !dbg !11
  %t.1566 = and i1 %t.1565, %t.1564, !dbg !11
  br i1 %t.1566, label %guard.taken.1567, label %guard.skip.1568, !dbg !11
guard.taken.1567:
  %t.1569 = mul i64 %t.1558, %out_s0, !dbg !11
  %t.1570 = add i64 %out_off, %t.1569, !dbg !11
  %t.1571 = mul i64 %t.1563, %out_s1, !dbg !11
  %t.1572 = add i64 %t.1570, %t.1571, !dbg !11
  %t.1573 = mul i64 %t.1572, 4, !dbg !11
  %t.1574 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1573, !dbg !11
  %t.1575 = bitcast i8 addrspace(1)* %t.1574 to float addrspace(1)*, !dbg !11
  store float %t.1547, float addrspace(1)* %t.1575, align 4, !dbg !11
  br label %guard.skip.1568, !dbg !11
guard.skip.1568:
  %t.1576 = add i64 %t.1530, 32, !dbg !11
  %t.1577 = lshr i64 %t.1576, 3, !dbg !11
  %t.1578 = and i64 %t.1576, 7, !dbg !11
  %t.1579 = add i64 %t.713, %t.1577, !dbg !11
  %t.1580 = mul i64 %t.1579, 32, !dbg !11
  %t.1581 = mul i64 %t.1578, 4, !dbg !11
  %t.1582 = add i64 %t.1580, %t.1581, !dbg !11
  %t.1583 = lshr i64 %t.1582, 2, !dbg !11
  %t.1584 = and i64 %t.1582, 3, !dbg !11
  %t.1585 = shl i64 %t.1583, 2, !dbg !11
  %t.1586 = add i64 %t.1585, %t.1584, !dbg !11
  %t.1587 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1586, !dbg !11
  %t.1588 = bitcast i8 addrspace(3)* %t.1587 to float addrspace(3)*, !dbg !11
  %t.1589 = add i64 0, %t.1577, !dbg !11
  %t.1590 = add i64 %t.733, %t.1578, !dbg !11
  %t.1591 = load float, float addrspace(3)* %t.1588, align 4, !dbg !11
  %t.1592 = icmp sle i64 %t.714, %t.1589, !dbg !11
  %t.1593 = icmp slt i64 %t.1589, %t.715, !dbg !11
  %t.1594 = icmp sle i64 %t.716, %t.1590, !dbg !11
  %t.1595 = icmp slt i64 %t.1590, %t.717, !dbg !11
  %t.1596 = and i1 %t.1592, %t.1593, !dbg !11
  %t.1597 = and i1 %t.1596, %t.1594, !dbg !11
  %t.1598 = and i1 %t.1597, %t.1595, !dbg !11
  %t.1599 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1600 = zext i32 %t.1599 to i64, !dbg !11
  %t.1601 = mul i64 %t.1600, 128, !dbg !11
  %t.1602 = add i64 %t.1601, %t.1589, !dbg !11
  %t.1603 = icmp ult i64 %t.1602, %out_n0, !dbg !11
  %t.1604 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1605 = zext i32 %t.1604 to i64, !dbg !11
  %t.1606 = mul i64 %t.1605, 128, !dbg !11
  %t.1607 = add i64 %t.1606, %t.1590, !dbg !11
  %t.1608 = icmp ult i64 %t.1607, %out_n1, !dbg !11
  %t.1609 = and i1 %t.1598, %t.1603, !dbg !11
  %t.1610 = and i1 %t.1609, %t.1608, !dbg !11
  br i1 %t.1610, label %guard.taken.1611, label %guard.skip.1612, !dbg !11
guard.taken.1611:
  %t.1613 = mul i64 %t.1602, %out_s0, !dbg !11
  %t.1614 = add i64 %out_off, %t.1613, !dbg !11
  %t.1615 = mul i64 %t.1607, %out_s1, !dbg !11
  %t.1616 = add i64 %t.1614, %t.1615, !dbg !11
  %t.1617 = mul i64 %t.1616, 4, !dbg !11
  %t.1618 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1617, !dbg !11
  %t.1619 = bitcast i8 addrspace(1)* %t.1618 to float addrspace(1)*, !dbg !11
  store float %t.1591, float addrspace(1)* %t.1619, align 4, !dbg !11
  br label %guard.skip.1612, !dbg !11
guard.skip.1612:
  br label %choose.end.1488, !dbg !11
choose.end.1488:
  %t.1620 = add i64 8, 7, !dbg !11
  %t.1621 = add i64 %t.733, 7, !dbg !11
  %t.1622 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1623 = zext i32 %t.1622 to i64, !dbg !11
  %t.1624 = mul i64 %t.1623, 128, !dbg !11
  %t.1625 = add i64 %t.1624, 8, !dbg !11
  %t.1626 = icmp ult i64 %t.1625, %out_n0, !dbg !11
  %t.1627 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1628 = zext i32 %t.1627 to i64, !dbg !11
  %t.1629 = mul i64 %t.1628, 128, !dbg !11
  %t.1630 = add i64 %t.1629, %t.733, !dbg !11
  %t.1631 = icmp ult i64 %t.1630, %out_n1, !dbg !11
  %t.1632 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1633 = zext i32 %t.1632 to i64, !dbg !11
  %t.1634 = mul i64 %t.1633, 128, !dbg !11
  %t.1635 = add i64 %t.1634, %t.1620, !dbg !11
  %t.1636 = icmp ult i64 %t.1635, %out_n0, !dbg !11
  %t.1637 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1638 = zext i32 %t.1637 to i64, !dbg !11
  %t.1639 = mul i64 %t.1638, 128, !dbg !11
  %t.1640 = add i64 %t.1639, %t.1621, !dbg !11
  %t.1641 = icmp ult i64 %t.1640, %out_n1, !dbg !11
  %t.1642 = icmp sle i64 %t.714, 8, !dbg !11
  %t.1643 = icmp slt i64 8, %t.715, !dbg !11
  %t.1644 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.1645 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.1646 = and i1 %t.1642, %t.1643, !dbg !11
  %t.1647 = and i1 %t.1646, %t.1644, !dbg !11
  %t.1648 = and i1 %t.1647, %t.1645, !dbg !11
  %t.1649 = icmp sle i64 %t.714, %t.1620, !dbg !11
  %t.1650 = icmp slt i64 %t.1620, %t.715, !dbg !11
  %t.1651 = icmp sle i64 %t.716, %t.1621, !dbg !11
  %t.1652 = icmp slt i64 %t.1621, %t.717, !dbg !11
  %t.1653 = and i1 %t.1649, %t.1650, !dbg !11
  %t.1654 = and i1 %t.1653, %t.1651, !dbg !11
  %t.1655 = and i1 %t.1654, %t.1652, !dbg !11
  %t.1656 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1657 = and i1 %t.1626, %t.1631, !dbg !11
  %t.1658 = and i1 %t.1657, %t.1636, !dbg !11
  %t.1659 = and i1 %t.1658, %t.1641, !dbg !11
  %t.1660 = and i1 %t.1659, %t.1648, !dbg !11
  %t.1661 = and i1 %t.1660, %t.1655, !dbg !11
  %t.1662 = and i1 %t.1661, %t.1656, !dbg !11
  br i1 %t.1662, label %choose.taken.1663, label %choose.missed.1664, !dbg !11
choose.taken.1663:
  %t.1666 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1667 = zext i32 %t.1666 to i64, !dbg !11
  %t.1668 = mul i64 %t.1667, 128, !dbg !11
  %t.1669 = add i64 %t.1668, 8, !dbg !11
  %t.1670 = icmp ult i64 %t.1669, %out_n0, !dbg !11
  %t.1671 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1672 = zext i32 %t.1671 to i64, !dbg !11
  %t.1673 = mul i64 %t.1672, 128, !dbg !11
  %t.1674 = add i64 %t.1673, %t.733, !dbg !11
  %t.1675 = icmp ult i64 %t.1674, %out_n1, !dbg !11
  %t.1676 = mul i64 %t.1669, %out_s0, !dbg !11
  %t.1677 = add i64 %out_off, %t.1676, !dbg !11
  %t.1678 = mul i64 %t.1674, %out_s1, !dbg !11
  %t.1679 = add i64 %t.1677, %t.1678, !dbg !11
  %t.1680 = mul i64 %t.1679, 4, !dbg !11
  %t.1681 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1680, !dbg !11
  %t.1682 = bitcast i8 addrspace(1)* %t.1681 to float addrspace(1)*, !dbg !11
  %t.1683 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !11
  %t.1684 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1685 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1683, float addrspace(1)* %t.1682, <2 x i64> %t.1684, <2 x i64> %t.1685, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1665, !dbg !11
choose.missed.1664:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1686 = load <64 x float>, <64 x float>* %acc.simd.5.slot, !dbg !11
  %t.1687 = mul i64 %t.713, 32, !dbg !11
  %t.1688 = mul i64 0, 4, !dbg !11
  %t.1689 = add i64 %t.1687, %t.1688, !dbg !11
  %t.1690 = lshr i64 %t.1689, 2, !dbg !11
  %t.1691 = and i64 %t.1689, 3, !dbg !11
  %t.1692 = shl i64 %t.1690, 2, !dbg !11
  %t.1693 = add i64 %t.1692, %t.1691, !dbg !11
  %t.1694 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1693, !dbg !11
  %t.1695 = bitcast i8 addrspace(3)* %t.1694 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1686, float addrspace(3)* %t.1695, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1696 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1697 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1698 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1699 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1700 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1701 = mul i32 %t.1697, %t.1699, !dbg !11
  %t.1702 = mul i32 %t.1698, %t.1699, !dbg !11
  %t.1703 = mul i32 %t.1702, %t.1700, !dbg !11
  %t.1704 = add i32 %t.1696, %t.1701, !dbg !11
  %t.1705 = add i32 %t.1704, %t.1703, !dbg !11
  %t.1706 = zext i32 %t.1705 to i64, !dbg !11
  %t.1707 = and i64 %t.1706, 31, !dbg !11
  %t.1708 = lshr i64 %t.1706, 5, !dbg !11
  %t.1709 = add i64 %t.1707, 0, !dbg !11
  %t.1710 = lshr i64 %t.1709, 3, !dbg !11
  %t.1711 = and i64 %t.1709, 7, !dbg !11
  %t.1712 = add i64 %t.713, %t.1710, !dbg !11
  %t.1713 = mul i64 %t.1712, 32, !dbg !11
  %t.1714 = mul i64 %t.1711, 4, !dbg !11
  %t.1715 = add i64 %t.1713, %t.1714, !dbg !11
  %t.1716 = lshr i64 %t.1715, 2, !dbg !11
  %t.1717 = and i64 %t.1715, 3, !dbg !11
  %t.1718 = shl i64 %t.1716, 2, !dbg !11
  %t.1719 = add i64 %t.1718, %t.1717, !dbg !11
  %t.1720 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1719, !dbg !11
  %t.1721 = bitcast i8 addrspace(3)* %t.1720 to float addrspace(3)*, !dbg !11
  %t.1722 = add i64 8, %t.1710, !dbg !11
  %t.1723 = add i64 %t.733, %t.1711, !dbg !11
  %t.1724 = load float, float addrspace(3)* %t.1721, align 4, !dbg !11
  %t.1725 = icmp sle i64 %t.714, %t.1722, !dbg !11
  %t.1726 = icmp slt i64 %t.1722, %t.715, !dbg !11
  %t.1727 = icmp sle i64 %t.716, %t.1723, !dbg !11
  %t.1728 = icmp slt i64 %t.1723, %t.717, !dbg !11
  %t.1729 = and i1 %t.1725, %t.1726, !dbg !11
  %t.1730 = and i1 %t.1729, %t.1727, !dbg !11
  %t.1731 = and i1 %t.1730, %t.1728, !dbg !11
  %t.1732 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1733 = zext i32 %t.1732 to i64, !dbg !11
  %t.1734 = mul i64 %t.1733, 128, !dbg !11
  %t.1735 = add i64 %t.1734, %t.1722, !dbg !11
  %t.1736 = icmp ult i64 %t.1735, %out_n0, !dbg !11
  %t.1737 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1738 = zext i32 %t.1737 to i64, !dbg !11
  %t.1739 = mul i64 %t.1738, 128, !dbg !11
  %t.1740 = add i64 %t.1739, %t.1723, !dbg !11
  %t.1741 = icmp ult i64 %t.1740, %out_n1, !dbg !11
  %t.1742 = and i1 %t.1731, %t.1736, !dbg !11
  %t.1743 = and i1 %t.1742, %t.1741, !dbg !11
  br i1 %t.1743, label %guard.taken.1744, label %guard.skip.1745, !dbg !11
guard.taken.1744:
  %t.1746 = mul i64 %t.1735, %out_s0, !dbg !11
  %t.1747 = add i64 %out_off, %t.1746, !dbg !11
  %t.1748 = mul i64 %t.1740, %out_s1, !dbg !11
  %t.1749 = add i64 %t.1747, %t.1748, !dbg !11
  %t.1750 = mul i64 %t.1749, 4, !dbg !11
  %t.1751 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1750, !dbg !11
  %t.1752 = bitcast i8 addrspace(1)* %t.1751 to float addrspace(1)*, !dbg !11
  store float %t.1724, float addrspace(1)* %t.1752, align 4, !dbg !11
  br label %guard.skip.1745, !dbg !11
guard.skip.1745:
  %t.1753 = add i64 %t.1707, 32, !dbg !11
  %t.1754 = lshr i64 %t.1753, 3, !dbg !11
  %t.1755 = and i64 %t.1753, 7, !dbg !11
  %t.1756 = add i64 %t.713, %t.1754, !dbg !11
  %t.1757 = mul i64 %t.1756, 32, !dbg !11
  %t.1758 = mul i64 %t.1755, 4, !dbg !11
  %t.1759 = add i64 %t.1757, %t.1758, !dbg !11
  %t.1760 = lshr i64 %t.1759, 2, !dbg !11
  %t.1761 = and i64 %t.1759, 3, !dbg !11
  %t.1762 = shl i64 %t.1760, 2, !dbg !11
  %t.1763 = add i64 %t.1762, %t.1761, !dbg !11
  %t.1764 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1763, !dbg !11
  %t.1765 = bitcast i8 addrspace(3)* %t.1764 to float addrspace(3)*, !dbg !11
  %t.1766 = add i64 8, %t.1754, !dbg !11
  %t.1767 = add i64 %t.733, %t.1755, !dbg !11
  %t.1768 = load float, float addrspace(3)* %t.1765, align 4, !dbg !11
  %t.1769 = icmp sle i64 %t.714, %t.1766, !dbg !11
  %t.1770 = icmp slt i64 %t.1766, %t.715, !dbg !11
  %t.1771 = icmp sle i64 %t.716, %t.1767, !dbg !11
  %t.1772 = icmp slt i64 %t.1767, %t.717, !dbg !11
  %t.1773 = and i1 %t.1769, %t.1770, !dbg !11
  %t.1774 = and i1 %t.1773, %t.1771, !dbg !11
  %t.1775 = and i1 %t.1774, %t.1772, !dbg !11
  %t.1776 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1777 = zext i32 %t.1776 to i64, !dbg !11
  %t.1778 = mul i64 %t.1777, 128, !dbg !11
  %t.1779 = add i64 %t.1778, %t.1766, !dbg !11
  %t.1780 = icmp ult i64 %t.1779, %out_n0, !dbg !11
  %t.1781 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1782 = zext i32 %t.1781 to i64, !dbg !11
  %t.1783 = mul i64 %t.1782, 128, !dbg !11
  %t.1784 = add i64 %t.1783, %t.1767, !dbg !11
  %t.1785 = icmp ult i64 %t.1784, %out_n1, !dbg !11
  %t.1786 = and i1 %t.1775, %t.1780, !dbg !11
  %t.1787 = and i1 %t.1786, %t.1785, !dbg !11
  br i1 %t.1787, label %guard.taken.1788, label %guard.skip.1789, !dbg !11
guard.taken.1788:
  %t.1790 = mul i64 %t.1779, %out_s0, !dbg !11
  %t.1791 = add i64 %out_off, %t.1790, !dbg !11
  %t.1792 = mul i64 %t.1784, %out_s1, !dbg !11
  %t.1793 = add i64 %t.1791, %t.1792, !dbg !11
  %t.1794 = mul i64 %t.1793, 4, !dbg !11
  %t.1795 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1794, !dbg !11
  %t.1796 = bitcast i8 addrspace(1)* %t.1795 to float addrspace(1)*, !dbg !11
  store float %t.1768, float addrspace(1)* %t.1796, align 4, !dbg !11
  br label %guard.skip.1789, !dbg !11
guard.skip.1789:
  br label %choose.end.1665, !dbg !11
choose.end.1665:
  %t.1797 = add i64 0, 7, !dbg !11
  %t.1798 = add i64 %t.734, 7, !dbg !11
  %t.1799 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1800 = zext i32 %t.1799 to i64, !dbg !11
  %t.1801 = mul i64 %t.1800, 128, !dbg !11
  %t.1802 = add i64 %t.1801, 0, !dbg !11
  %t.1803 = icmp ult i64 %t.1802, %out_n0, !dbg !11
  %t.1804 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1805 = zext i32 %t.1804 to i64, !dbg !11
  %t.1806 = mul i64 %t.1805, 128, !dbg !11
  %t.1807 = add i64 %t.1806, %t.734, !dbg !11
  %t.1808 = icmp ult i64 %t.1807, %out_n1, !dbg !11
  %t.1809 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1810 = zext i32 %t.1809 to i64, !dbg !11
  %t.1811 = mul i64 %t.1810, 128, !dbg !11
  %t.1812 = add i64 %t.1811, %t.1797, !dbg !11
  %t.1813 = icmp ult i64 %t.1812, %out_n0, !dbg !11
  %t.1814 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1815 = zext i32 %t.1814 to i64, !dbg !11
  %t.1816 = mul i64 %t.1815, 128, !dbg !11
  %t.1817 = add i64 %t.1816, %t.1798, !dbg !11
  %t.1818 = icmp ult i64 %t.1817, %out_n1, !dbg !11
  %t.1819 = icmp sle i64 %t.714, 0, !dbg !11
  %t.1820 = icmp slt i64 0, %t.715, !dbg !11
  %t.1821 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.1822 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.1823 = and i1 %t.1819, %t.1820, !dbg !11
  %t.1824 = and i1 %t.1823, %t.1821, !dbg !11
  %t.1825 = and i1 %t.1824, %t.1822, !dbg !11
  %t.1826 = icmp sle i64 %t.714, %t.1797, !dbg !11
  %t.1827 = icmp slt i64 %t.1797, %t.715, !dbg !11
  %t.1828 = icmp sle i64 %t.716, %t.1798, !dbg !11
  %t.1829 = icmp slt i64 %t.1798, %t.717, !dbg !11
  %t.1830 = and i1 %t.1826, %t.1827, !dbg !11
  %t.1831 = and i1 %t.1830, %t.1828, !dbg !11
  %t.1832 = and i1 %t.1831, %t.1829, !dbg !11
  %t.1833 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.1834 = and i1 %t.1803, %t.1808, !dbg !11
  %t.1835 = and i1 %t.1834, %t.1813, !dbg !11
  %t.1836 = and i1 %t.1835, %t.1818, !dbg !11
  %t.1837 = and i1 %t.1836, %t.1825, !dbg !11
  %t.1838 = and i1 %t.1837, %t.1832, !dbg !11
  %t.1839 = and i1 %t.1838, %t.1833, !dbg !11
  br i1 %t.1839, label %choose.taken.1840, label %choose.missed.1841, !dbg !11
choose.taken.1840:
  %t.1843 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1844 = zext i32 %t.1843 to i64, !dbg !11
  %t.1845 = mul i64 %t.1844, 128, !dbg !11
  %t.1846 = add i64 %t.1845, 0, !dbg !11
  %t.1847 = icmp ult i64 %t.1846, %out_n0, !dbg !11
  %t.1848 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1849 = zext i32 %t.1848 to i64, !dbg !11
  %t.1850 = mul i64 %t.1849, 128, !dbg !11
  %t.1851 = add i64 %t.1850, %t.734, !dbg !11
  %t.1852 = icmp ult i64 %t.1851, %out_n1, !dbg !11
  %t.1853 = mul i64 %t.1846, %out_s0, !dbg !11
  %t.1854 = add i64 %out_off, %t.1853, !dbg !11
  %t.1855 = mul i64 %t.1851, %out_s1, !dbg !11
  %t.1856 = add i64 %t.1854, %t.1855, !dbg !11
  %t.1857 = mul i64 %t.1856, 4, !dbg !11
  %t.1858 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1857, !dbg !11
  %t.1859 = bitcast i8 addrspace(1)* %t.1858 to float addrspace(1)*, !dbg !11
  %t.1860 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !11
  %t.1861 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.1862 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.1860, float addrspace(1)* %t.1859, <2 x i64> %t.1861, <2 x i64> %t.1862, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.1842, !dbg !11
choose.missed.1841:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1863 = load <64 x float>, <64 x float>* %acc.simd.6.slot, !dbg !11
  %t.1864 = mul i64 %t.713, 32, !dbg !11
  %t.1865 = mul i64 0, 4, !dbg !11
  %t.1866 = add i64 %t.1864, %t.1865, !dbg !11
  %t.1867 = lshr i64 %t.1866, 2, !dbg !11
  %t.1868 = and i64 %t.1866, 3, !dbg !11
  %t.1869 = shl i64 %t.1867, 2, !dbg !11
  %t.1870 = add i64 %t.1869, %t.1868, !dbg !11
  %t.1871 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1870, !dbg !11
  %t.1872 = bitcast i8 addrspace(3)* %t.1871 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.1863, float addrspace(3)* %t.1872, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.1873 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.1874 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.1875 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.1876 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.1877 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.1878 = mul i32 %t.1874, %t.1876, !dbg !11
  %t.1879 = mul i32 %t.1875, %t.1876, !dbg !11
  %t.1880 = mul i32 %t.1879, %t.1877, !dbg !11
  %t.1881 = add i32 %t.1873, %t.1878, !dbg !11
  %t.1882 = add i32 %t.1881, %t.1880, !dbg !11
  %t.1883 = zext i32 %t.1882 to i64, !dbg !11
  %t.1884 = and i64 %t.1883, 31, !dbg !11
  %t.1885 = lshr i64 %t.1883, 5, !dbg !11
  %t.1886 = add i64 %t.1884, 0, !dbg !11
  %t.1887 = lshr i64 %t.1886, 3, !dbg !11
  %t.1888 = and i64 %t.1886, 7, !dbg !11
  %t.1889 = add i64 %t.713, %t.1887, !dbg !11
  %t.1890 = mul i64 %t.1889, 32, !dbg !11
  %t.1891 = mul i64 %t.1888, 4, !dbg !11
  %t.1892 = add i64 %t.1890, %t.1891, !dbg !11
  %t.1893 = lshr i64 %t.1892, 2, !dbg !11
  %t.1894 = and i64 %t.1892, 3, !dbg !11
  %t.1895 = shl i64 %t.1893, 2, !dbg !11
  %t.1896 = add i64 %t.1895, %t.1894, !dbg !11
  %t.1897 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1896, !dbg !11
  %t.1898 = bitcast i8 addrspace(3)* %t.1897 to float addrspace(3)*, !dbg !11
  %t.1899 = add i64 0, %t.1887, !dbg !11
  %t.1900 = add i64 %t.734, %t.1888, !dbg !11
  %t.1901 = load float, float addrspace(3)* %t.1898, align 4, !dbg !11
  %t.1902 = icmp sle i64 %t.714, %t.1899, !dbg !11
  %t.1903 = icmp slt i64 %t.1899, %t.715, !dbg !11
  %t.1904 = icmp sle i64 %t.716, %t.1900, !dbg !11
  %t.1905 = icmp slt i64 %t.1900, %t.717, !dbg !11
  %t.1906 = and i1 %t.1902, %t.1903, !dbg !11
  %t.1907 = and i1 %t.1906, %t.1904, !dbg !11
  %t.1908 = and i1 %t.1907, %t.1905, !dbg !11
  %t.1909 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1910 = zext i32 %t.1909 to i64, !dbg !11
  %t.1911 = mul i64 %t.1910, 128, !dbg !11
  %t.1912 = add i64 %t.1911, %t.1899, !dbg !11
  %t.1913 = icmp ult i64 %t.1912, %out_n0, !dbg !11
  %t.1914 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1915 = zext i32 %t.1914 to i64, !dbg !11
  %t.1916 = mul i64 %t.1915, 128, !dbg !11
  %t.1917 = add i64 %t.1916, %t.1900, !dbg !11
  %t.1918 = icmp ult i64 %t.1917, %out_n1, !dbg !11
  %t.1919 = and i1 %t.1908, %t.1913, !dbg !11
  %t.1920 = and i1 %t.1919, %t.1918, !dbg !11
  br i1 %t.1920, label %guard.taken.1921, label %guard.skip.1922, !dbg !11
guard.taken.1921:
  %t.1923 = mul i64 %t.1912, %out_s0, !dbg !11
  %t.1924 = add i64 %out_off, %t.1923, !dbg !11
  %t.1925 = mul i64 %t.1917, %out_s1, !dbg !11
  %t.1926 = add i64 %t.1924, %t.1925, !dbg !11
  %t.1927 = mul i64 %t.1926, 4, !dbg !11
  %t.1928 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1927, !dbg !11
  %t.1929 = bitcast i8 addrspace(1)* %t.1928 to float addrspace(1)*, !dbg !11
  store float %t.1901, float addrspace(1)* %t.1929, align 4, !dbg !11
  br label %guard.skip.1922, !dbg !11
guard.skip.1922:
  %t.1930 = add i64 %t.1884, 32, !dbg !11
  %t.1931 = lshr i64 %t.1930, 3, !dbg !11
  %t.1932 = and i64 %t.1930, 7, !dbg !11
  %t.1933 = add i64 %t.713, %t.1931, !dbg !11
  %t.1934 = mul i64 %t.1933, 32, !dbg !11
  %t.1935 = mul i64 %t.1932, 4, !dbg !11
  %t.1936 = add i64 %t.1934, %t.1935, !dbg !11
  %t.1937 = lshr i64 %t.1936, 2, !dbg !11
  %t.1938 = and i64 %t.1936, 3, !dbg !11
  %t.1939 = shl i64 %t.1937, 2, !dbg !11
  %t.1940 = add i64 %t.1939, %t.1938, !dbg !11
  %t.1941 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.1940, !dbg !11
  %t.1942 = bitcast i8 addrspace(3)* %t.1941 to float addrspace(3)*, !dbg !11
  %t.1943 = add i64 0, %t.1931, !dbg !11
  %t.1944 = add i64 %t.734, %t.1932, !dbg !11
  %t.1945 = load float, float addrspace(3)* %t.1942, align 4, !dbg !11
  %t.1946 = icmp sle i64 %t.714, %t.1943, !dbg !11
  %t.1947 = icmp slt i64 %t.1943, %t.715, !dbg !11
  %t.1948 = icmp sle i64 %t.716, %t.1944, !dbg !11
  %t.1949 = icmp slt i64 %t.1944, %t.717, !dbg !11
  %t.1950 = and i1 %t.1946, %t.1947, !dbg !11
  %t.1951 = and i1 %t.1950, %t.1948, !dbg !11
  %t.1952 = and i1 %t.1951, %t.1949, !dbg !11
  %t.1953 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1954 = zext i32 %t.1953 to i64, !dbg !11
  %t.1955 = mul i64 %t.1954, 128, !dbg !11
  %t.1956 = add i64 %t.1955, %t.1943, !dbg !11
  %t.1957 = icmp ult i64 %t.1956, %out_n0, !dbg !11
  %t.1958 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1959 = zext i32 %t.1958 to i64, !dbg !11
  %t.1960 = mul i64 %t.1959, 128, !dbg !11
  %t.1961 = add i64 %t.1960, %t.1944, !dbg !11
  %t.1962 = icmp ult i64 %t.1961, %out_n1, !dbg !11
  %t.1963 = and i1 %t.1952, %t.1957, !dbg !11
  %t.1964 = and i1 %t.1963, %t.1962, !dbg !11
  br i1 %t.1964, label %guard.taken.1965, label %guard.skip.1966, !dbg !11
guard.taken.1965:
  %t.1967 = mul i64 %t.1956, %out_s0, !dbg !11
  %t.1968 = add i64 %out_off, %t.1967, !dbg !11
  %t.1969 = mul i64 %t.1961, %out_s1, !dbg !11
  %t.1970 = add i64 %t.1968, %t.1969, !dbg !11
  %t.1971 = mul i64 %t.1970, 4, !dbg !11
  %t.1972 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.1971, !dbg !11
  %t.1973 = bitcast i8 addrspace(1)* %t.1972 to float addrspace(1)*, !dbg !11
  store float %t.1945, float addrspace(1)* %t.1973, align 4, !dbg !11
  br label %guard.skip.1966, !dbg !11
guard.skip.1966:
  br label %choose.end.1842, !dbg !11
choose.end.1842:
  %t.1974 = add i64 8, 7, !dbg !11
  %t.1975 = add i64 %t.734, 7, !dbg !11
  %t.1976 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1977 = zext i32 %t.1976 to i64, !dbg !11
  %t.1978 = mul i64 %t.1977, 128, !dbg !11
  %t.1979 = add i64 %t.1978, 8, !dbg !11
  %t.1980 = icmp ult i64 %t.1979, %out_n0, !dbg !11
  %t.1981 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1982 = zext i32 %t.1981 to i64, !dbg !11
  %t.1983 = mul i64 %t.1982, 128, !dbg !11
  %t.1984 = add i64 %t.1983, %t.734, !dbg !11
  %t.1985 = icmp ult i64 %t.1984, %out_n1, !dbg !11
  %t.1986 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.1987 = zext i32 %t.1986 to i64, !dbg !11
  %t.1988 = mul i64 %t.1987, 128, !dbg !11
  %t.1989 = add i64 %t.1988, %t.1974, !dbg !11
  %t.1990 = icmp ult i64 %t.1989, %out_n0, !dbg !11
  %t.1991 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.1992 = zext i32 %t.1991 to i64, !dbg !11
  %t.1993 = mul i64 %t.1992, 128, !dbg !11
  %t.1994 = add i64 %t.1993, %t.1975, !dbg !11
  %t.1995 = icmp ult i64 %t.1994, %out_n1, !dbg !11
  %t.1996 = icmp sle i64 %t.714, 8, !dbg !11
  %t.1997 = icmp slt i64 8, %t.715, !dbg !11
  %t.1998 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.1999 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.2000 = and i1 %t.1996, %t.1997, !dbg !11
  %t.2001 = and i1 %t.2000, %t.1998, !dbg !11
  %t.2002 = and i1 %t.2001, %t.1999, !dbg !11
  %t.2003 = icmp sle i64 %t.714, %t.1974, !dbg !11
  %t.2004 = icmp slt i64 %t.1974, %t.715, !dbg !11
  %t.2005 = icmp sle i64 %t.716, %t.1975, !dbg !11
  %t.2006 = icmp slt i64 %t.1975, %t.717, !dbg !11
  %t.2007 = and i1 %t.2003, %t.2004, !dbg !11
  %t.2008 = and i1 %t.2007, %t.2005, !dbg !11
  %t.2009 = and i1 %t.2008, %t.2006, !dbg !11
  %t.2010 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2011 = and i1 %t.1980, %t.1985, !dbg !11
  %t.2012 = and i1 %t.2011, %t.1990, !dbg !11
  %t.2013 = and i1 %t.2012, %t.1995, !dbg !11
  %t.2014 = and i1 %t.2013, %t.2002, !dbg !11
  %t.2015 = and i1 %t.2014, %t.2009, !dbg !11
  %t.2016 = and i1 %t.2015, %t.2010, !dbg !11
  br i1 %t.2016, label %choose.taken.2017, label %choose.missed.2018, !dbg !11
choose.taken.2017:
  %t.2020 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2021 = zext i32 %t.2020 to i64, !dbg !11
  %t.2022 = mul i64 %t.2021, 128, !dbg !11
  %t.2023 = add i64 %t.2022, 8, !dbg !11
  %t.2024 = icmp ult i64 %t.2023, %out_n0, !dbg !11
  %t.2025 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2026 = zext i32 %t.2025 to i64, !dbg !11
  %t.2027 = mul i64 %t.2026, 128, !dbg !11
  %t.2028 = add i64 %t.2027, %t.734, !dbg !11
  %t.2029 = icmp ult i64 %t.2028, %out_n1, !dbg !11
  %t.2030 = mul i64 %t.2023, %out_s0, !dbg !11
  %t.2031 = add i64 %out_off, %t.2030, !dbg !11
  %t.2032 = mul i64 %t.2028, %out_s1, !dbg !11
  %t.2033 = add i64 %t.2031, %t.2032, !dbg !11
  %t.2034 = mul i64 %t.2033, 4, !dbg !11
  %t.2035 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2034, !dbg !11
  %t.2036 = bitcast i8 addrspace(1)* %t.2035 to float addrspace(1)*, !dbg !11
  %t.2037 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !11
  %t.2038 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2039 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2037, float addrspace(1)* %t.2036, <2 x i64> %t.2038, <2 x i64> %t.2039, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2019, !dbg !11
choose.missed.2018:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2040 = load <64 x float>, <64 x float>* %acc.simd.7.slot, !dbg !11
  %t.2041 = mul i64 %t.713, 32, !dbg !11
  %t.2042 = mul i64 0, 4, !dbg !11
  %t.2043 = add i64 %t.2041, %t.2042, !dbg !11
  %t.2044 = lshr i64 %t.2043, 2, !dbg !11
  %t.2045 = and i64 %t.2043, 3, !dbg !11
  %t.2046 = shl i64 %t.2044, 2, !dbg !11
  %t.2047 = add i64 %t.2046, %t.2045, !dbg !11
  %t.2048 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2047, !dbg !11
  %t.2049 = bitcast i8 addrspace(3)* %t.2048 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2040, float addrspace(3)* %t.2049, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2050 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2051 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2052 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2053 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2054 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2055 = mul i32 %t.2051, %t.2053, !dbg !11
  %t.2056 = mul i32 %t.2052, %t.2053, !dbg !11
  %t.2057 = mul i32 %t.2056, %t.2054, !dbg !11
  %t.2058 = add i32 %t.2050, %t.2055, !dbg !11
  %t.2059 = add i32 %t.2058, %t.2057, !dbg !11
  %t.2060 = zext i32 %t.2059 to i64, !dbg !11
  %t.2061 = and i64 %t.2060, 31, !dbg !11
  %t.2062 = lshr i64 %t.2060, 5, !dbg !11
  %t.2063 = add i64 %t.2061, 0, !dbg !11
  %t.2064 = lshr i64 %t.2063, 3, !dbg !11
  %t.2065 = and i64 %t.2063, 7, !dbg !11
  %t.2066 = add i64 %t.713, %t.2064, !dbg !11
  %t.2067 = mul i64 %t.2066, 32, !dbg !11
  %t.2068 = mul i64 %t.2065, 4, !dbg !11
  %t.2069 = add i64 %t.2067, %t.2068, !dbg !11
  %t.2070 = lshr i64 %t.2069, 2, !dbg !11
  %t.2071 = and i64 %t.2069, 3, !dbg !11
  %t.2072 = shl i64 %t.2070, 2, !dbg !11
  %t.2073 = add i64 %t.2072, %t.2071, !dbg !11
  %t.2074 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2073, !dbg !11
  %t.2075 = bitcast i8 addrspace(3)* %t.2074 to float addrspace(3)*, !dbg !11
  %t.2076 = add i64 8, %t.2064, !dbg !11
  %t.2077 = add i64 %t.734, %t.2065, !dbg !11
  %t.2078 = load float, float addrspace(3)* %t.2075, align 4, !dbg !11
  %t.2079 = icmp sle i64 %t.714, %t.2076, !dbg !11
  %t.2080 = icmp slt i64 %t.2076, %t.715, !dbg !11
  %t.2081 = icmp sle i64 %t.716, %t.2077, !dbg !11
  %t.2082 = icmp slt i64 %t.2077, %t.717, !dbg !11
  %t.2083 = and i1 %t.2079, %t.2080, !dbg !11
  %t.2084 = and i1 %t.2083, %t.2081, !dbg !11
  %t.2085 = and i1 %t.2084, %t.2082, !dbg !11
  %t.2086 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2087 = zext i32 %t.2086 to i64, !dbg !11
  %t.2088 = mul i64 %t.2087, 128, !dbg !11
  %t.2089 = add i64 %t.2088, %t.2076, !dbg !11
  %t.2090 = icmp ult i64 %t.2089, %out_n0, !dbg !11
  %t.2091 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2092 = zext i32 %t.2091 to i64, !dbg !11
  %t.2093 = mul i64 %t.2092, 128, !dbg !11
  %t.2094 = add i64 %t.2093, %t.2077, !dbg !11
  %t.2095 = icmp ult i64 %t.2094, %out_n1, !dbg !11
  %t.2096 = and i1 %t.2085, %t.2090, !dbg !11
  %t.2097 = and i1 %t.2096, %t.2095, !dbg !11
  br i1 %t.2097, label %guard.taken.2098, label %guard.skip.2099, !dbg !11
guard.taken.2098:
  %t.2100 = mul i64 %t.2089, %out_s0, !dbg !11
  %t.2101 = add i64 %out_off, %t.2100, !dbg !11
  %t.2102 = mul i64 %t.2094, %out_s1, !dbg !11
  %t.2103 = add i64 %t.2101, %t.2102, !dbg !11
  %t.2104 = mul i64 %t.2103, 4, !dbg !11
  %t.2105 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2104, !dbg !11
  %t.2106 = bitcast i8 addrspace(1)* %t.2105 to float addrspace(1)*, !dbg !11
  store float %t.2078, float addrspace(1)* %t.2106, align 4, !dbg !11
  br label %guard.skip.2099, !dbg !11
guard.skip.2099:
  %t.2107 = add i64 %t.2061, 32, !dbg !11
  %t.2108 = lshr i64 %t.2107, 3, !dbg !11
  %t.2109 = and i64 %t.2107, 7, !dbg !11
  %t.2110 = add i64 %t.713, %t.2108, !dbg !11
  %t.2111 = mul i64 %t.2110, 32, !dbg !11
  %t.2112 = mul i64 %t.2109, 4, !dbg !11
  %t.2113 = add i64 %t.2111, %t.2112, !dbg !11
  %t.2114 = lshr i64 %t.2113, 2, !dbg !11
  %t.2115 = and i64 %t.2113, 3, !dbg !11
  %t.2116 = shl i64 %t.2114, 2, !dbg !11
  %t.2117 = add i64 %t.2116, %t.2115, !dbg !11
  %t.2118 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2117, !dbg !11
  %t.2119 = bitcast i8 addrspace(3)* %t.2118 to float addrspace(3)*, !dbg !11
  %t.2120 = add i64 8, %t.2108, !dbg !11
  %t.2121 = add i64 %t.734, %t.2109, !dbg !11
  %t.2122 = load float, float addrspace(3)* %t.2119, align 4, !dbg !11
  %t.2123 = icmp sle i64 %t.714, %t.2120, !dbg !11
  %t.2124 = icmp slt i64 %t.2120, %t.715, !dbg !11
  %t.2125 = icmp sle i64 %t.716, %t.2121, !dbg !11
  %t.2126 = icmp slt i64 %t.2121, %t.717, !dbg !11
  %t.2127 = and i1 %t.2123, %t.2124, !dbg !11
  %t.2128 = and i1 %t.2127, %t.2125, !dbg !11
  %t.2129 = and i1 %t.2128, %t.2126, !dbg !11
  %t.2130 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2131 = zext i32 %t.2130 to i64, !dbg !11
  %t.2132 = mul i64 %t.2131, 128, !dbg !11
  %t.2133 = add i64 %t.2132, %t.2120, !dbg !11
  %t.2134 = icmp ult i64 %t.2133, %out_n0, !dbg !11
  %t.2135 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2136 = zext i32 %t.2135 to i64, !dbg !11
  %t.2137 = mul i64 %t.2136, 128, !dbg !11
  %t.2138 = add i64 %t.2137, %t.2121, !dbg !11
  %t.2139 = icmp ult i64 %t.2138, %out_n1, !dbg !11
  %t.2140 = and i1 %t.2129, %t.2134, !dbg !11
  %t.2141 = and i1 %t.2140, %t.2139, !dbg !11
  br i1 %t.2141, label %guard.taken.2142, label %guard.skip.2143, !dbg !11
guard.taken.2142:
  %t.2144 = mul i64 %t.2133, %out_s0, !dbg !11
  %t.2145 = add i64 %out_off, %t.2144, !dbg !11
  %t.2146 = mul i64 %t.2138, %out_s1, !dbg !11
  %t.2147 = add i64 %t.2145, %t.2146, !dbg !11
  %t.2148 = mul i64 %t.2147, 4, !dbg !11
  %t.2149 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2148, !dbg !11
  %t.2150 = bitcast i8 addrspace(1)* %t.2149 to float addrspace(1)*, !dbg !11
  store float %t.2122, float addrspace(1)* %t.2150, align 4, !dbg !11
  br label %guard.skip.2143, !dbg !11
guard.skip.2143:
  br label %choose.end.2019, !dbg !11
choose.end.2019:
  %t.2151 = add i64 16, 7, !dbg !11
  %t.2152 = add i64 %t.731, 7, !dbg !11
  %t.2153 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2154 = zext i32 %t.2153 to i64, !dbg !11
  %t.2155 = mul i64 %t.2154, 128, !dbg !11
  %t.2156 = add i64 %t.2155, 16, !dbg !11
  %t.2157 = icmp ult i64 %t.2156, %out_n0, !dbg !11
  %t.2158 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2159 = zext i32 %t.2158 to i64, !dbg !11
  %t.2160 = mul i64 %t.2159, 128, !dbg !11
  %t.2161 = add i64 %t.2160, %t.731, !dbg !11
  %t.2162 = icmp ult i64 %t.2161, %out_n1, !dbg !11
  %t.2163 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2164 = zext i32 %t.2163 to i64, !dbg !11
  %t.2165 = mul i64 %t.2164, 128, !dbg !11
  %t.2166 = add i64 %t.2165, %t.2151, !dbg !11
  %t.2167 = icmp ult i64 %t.2166, %out_n0, !dbg !11
  %t.2168 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2169 = zext i32 %t.2168 to i64, !dbg !11
  %t.2170 = mul i64 %t.2169, 128, !dbg !11
  %t.2171 = add i64 %t.2170, %t.2152, !dbg !11
  %t.2172 = icmp ult i64 %t.2171, %out_n1, !dbg !11
  %t.2173 = icmp sle i64 %t.714, 16, !dbg !11
  %t.2174 = icmp slt i64 16, %t.715, !dbg !11
  %t.2175 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.2176 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.2177 = and i1 %t.2173, %t.2174, !dbg !11
  %t.2178 = and i1 %t.2177, %t.2175, !dbg !11
  %t.2179 = and i1 %t.2178, %t.2176, !dbg !11
  %t.2180 = icmp sle i64 %t.714, %t.2151, !dbg !11
  %t.2181 = icmp slt i64 %t.2151, %t.715, !dbg !11
  %t.2182 = icmp sle i64 %t.716, %t.2152, !dbg !11
  %t.2183 = icmp slt i64 %t.2152, %t.717, !dbg !11
  %t.2184 = and i1 %t.2180, %t.2181, !dbg !11
  %t.2185 = and i1 %t.2184, %t.2182, !dbg !11
  %t.2186 = and i1 %t.2185, %t.2183, !dbg !11
  %t.2187 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2188 = and i1 %t.2157, %t.2162, !dbg !11
  %t.2189 = and i1 %t.2188, %t.2167, !dbg !11
  %t.2190 = and i1 %t.2189, %t.2172, !dbg !11
  %t.2191 = and i1 %t.2190, %t.2179, !dbg !11
  %t.2192 = and i1 %t.2191, %t.2186, !dbg !11
  %t.2193 = and i1 %t.2192, %t.2187, !dbg !11
  br i1 %t.2193, label %choose.taken.2194, label %choose.missed.2195, !dbg !11
choose.taken.2194:
  %t.2197 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2198 = zext i32 %t.2197 to i64, !dbg !11
  %t.2199 = mul i64 %t.2198, 128, !dbg !11
  %t.2200 = add i64 %t.2199, 16, !dbg !11
  %t.2201 = icmp ult i64 %t.2200, %out_n0, !dbg !11
  %t.2202 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2203 = zext i32 %t.2202 to i64, !dbg !11
  %t.2204 = mul i64 %t.2203, 128, !dbg !11
  %t.2205 = add i64 %t.2204, %t.731, !dbg !11
  %t.2206 = icmp ult i64 %t.2205, %out_n1, !dbg !11
  %t.2207 = mul i64 %t.2200, %out_s0, !dbg !11
  %t.2208 = add i64 %out_off, %t.2207, !dbg !11
  %t.2209 = mul i64 %t.2205, %out_s1, !dbg !11
  %t.2210 = add i64 %t.2208, %t.2209, !dbg !11
  %t.2211 = mul i64 %t.2210, 4, !dbg !11
  %t.2212 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2211, !dbg !11
  %t.2213 = bitcast i8 addrspace(1)* %t.2212 to float addrspace(1)*, !dbg !11
  %t.2214 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !11
  %t.2215 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2216 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2214, float addrspace(1)* %t.2213, <2 x i64> %t.2215, <2 x i64> %t.2216, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2196, !dbg !11
choose.missed.2195:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2217 = load <64 x float>, <64 x float>* %acc.simd.8.slot, !dbg !11
  %t.2218 = mul i64 %t.713, 32, !dbg !11
  %t.2219 = mul i64 0, 4, !dbg !11
  %t.2220 = add i64 %t.2218, %t.2219, !dbg !11
  %t.2221 = lshr i64 %t.2220, 2, !dbg !11
  %t.2222 = and i64 %t.2220, 3, !dbg !11
  %t.2223 = shl i64 %t.2221, 2, !dbg !11
  %t.2224 = add i64 %t.2223, %t.2222, !dbg !11
  %t.2225 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2224, !dbg !11
  %t.2226 = bitcast i8 addrspace(3)* %t.2225 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2217, float addrspace(3)* %t.2226, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2227 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2228 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2229 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2230 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2231 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2232 = mul i32 %t.2228, %t.2230, !dbg !11
  %t.2233 = mul i32 %t.2229, %t.2230, !dbg !11
  %t.2234 = mul i32 %t.2233, %t.2231, !dbg !11
  %t.2235 = add i32 %t.2227, %t.2232, !dbg !11
  %t.2236 = add i32 %t.2235, %t.2234, !dbg !11
  %t.2237 = zext i32 %t.2236 to i64, !dbg !11
  %t.2238 = and i64 %t.2237, 31, !dbg !11
  %t.2239 = lshr i64 %t.2237, 5, !dbg !11
  %t.2240 = add i64 %t.2238, 0, !dbg !11
  %t.2241 = lshr i64 %t.2240, 3, !dbg !11
  %t.2242 = and i64 %t.2240, 7, !dbg !11
  %t.2243 = add i64 %t.713, %t.2241, !dbg !11
  %t.2244 = mul i64 %t.2243, 32, !dbg !11
  %t.2245 = mul i64 %t.2242, 4, !dbg !11
  %t.2246 = add i64 %t.2244, %t.2245, !dbg !11
  %t.2247 = lshr i64 %t.2246, 2, !dbg !11
  %t.2248 = and i64 %t.2246, 3, !dbg !11
  %t.2249 = shl i64 %t.2247, 2, !dbg !11
  %t.2250 = add i64 %t.2249, %t.2248, !dbg !11
  %t.2251 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2250, !dbg !11
  %t.2252 = bitcast i8 addrspace(3)* %t.2251 to float addrspace(3)*, !dbg !11
  %t.2253 = add i64 16, %t.2241, !dbg !11
  %t.2254 = add i64 %t.731, %t.2242, !dbg !11
  %t.2255 = load float, float addrspace(3)* %t.2252, align 4, !dbg !11
  %t.2256 = icmp sle i64 %t.714, %t.2253, !dbg !11
  %t.2257 = icmp slt i64 %t.2253, %t.715, !dbg !11
  %t.2258 = icmp sle i64 %t.716, %t.2254, !dbg !11
  %t.2259 = icmp slt i64 %t.2254, %t.717, !dbg !11
  %t.2260 = and i1 %t.2256, %t.2257, !dbg !11
  %t.2261 = and i1 %t.2260, %t.2258, !dbg !11
  %t.2262 = and i1 %t.2261, %t.2259, !dbg !11
  %t.2263 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2264 = zext i32 %t.2263 to i64, !dbg !11
  %t.2265 = mul i64 %t.2264, 128, !dbg !11
  %t.2266 = add i64 %t.2265, %t.2253, !dbg !11
  %t.2267 = icmp ult i64 %t.2266, %out_n0, !dbg !11
  %t.2268 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2269 = zext i32 %t.2268 to i64, !dbg !11
  %t.2270 = mul i64 %t.2269, 128, !dbg !11
  %t.2271 = add i64 %t.2270, %t.2254, !dbg !11
  %t.2272 = icmp ult i64 %t.2271, %out_n1, !dbg !11
  %t.2273 = and i1 %t.2262, %t.2267, !dbg !11
  %t.2274 = and i1 %t.2273, %t.2272, !dbg !11
  br i1 %t.2274, label %guard.taken.2275, label %guard.skip.2276, !dbg !11
guard.taken.2275:
  %t.2277 = mul i64 %t.2266, %out_s0, !dbg !11
  %t.2278 = add i64 %out_off, %t.2277, !dbg !11
  %t.2279 = mul i64 %t.2271, %out_s1, !dbg !11
  %t.2280 = add i64 %t.2278, %t.2279, !dbg !11
  %t.2281 = mul i64 %t.2280, 4, !dbg !11
  %t.2282 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2281, !dbg !11
  %t.2283 = bitcast i8 addrspace(1)* %t.2282 to float addrspace(1)*, !dbg !11
  store float %t.2255, float addrspace(1)* %t.2283, align 4, !dbg !11
  br label %guard.skip.2276, !dbg !11
guard.skip.2276:
  %t.2284 = add i64 %t.2238, 32, !dbg !11
  %t.2285 = lshr i64 %t.2284, 3, !dbg !11
  %t.2286 = and i64 %t.2284, 7, !dbg !11
  %t.2287 = add i64 %t.713, %t.2285, !dbg !11
  %t.2288 = mul i64 %t.2287, 32, !dbg !11
  %t.2289 = mul i64 %t.2286, 4, !dbg !11
  %t.2290 = add i64 %t.2288, %t.2289, !dbg !11
  %t.2291 = lshr i64 %t.2290, 2, !dbg !11
  %t.2292 = and i64 %t.2290, 3, !dbg !11
  %t.2293 = shl i64 %t.2291, 2, !dbg !11
  %t.2294 = add i64 %t.2293, %t.2292, !dbg !11
  %t.2295 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2294, !dbg !11
  %t.2296 = bitcast i8 addrspace(3)* %t.2295 to float addrspace(3)*, !dbg !11
  %t.2297 = add i64 16, %t.2285, !dbg !11
  %t.2298 = add i64 %t.731, %t.2286, !dbg !11
  %t.2299 = load float, float addrspace(3)* %t.2296, align 4, !dbg !11
  %t.2300 = icmp sle i64 %t.714, %t.2297, !dbg !11
  %t.2301 = icmp slt i64 %t.2297, %t.715, !dbg !11
  %t.2302 = icmp sle i64 %t.716, %t.2298, !dbg !11
  %t.2303 = icmp slt i64 %t.2298, %t.717, !dbg !11
  %t.2304 = and i1 %t.2300, %t.2301, !dbg !11
  %t.2305 = and i1 %t.2304, %t.2302, !dbg !11
  %t.2306 = and i1 %t.2305, %t.2303, !dbg !11
  %t.2307 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2308 = zext i32 %t.2307 to i64, !dbg !11
  %t.2309 = mul i64 %t.2308, 128, !dbg !11
  %t.2310 = add i64 %t.2309, %t.2297, !dbg !11
  %t.2311 = icmp ult i64 %t.2310, %out_n0, !dbg !11
  %t.2312 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2313 = zext i32 %t.2312 to i64, !dbg !11
  %t.2314 = mul i64 %t.2313, 128, !dbg !11
  %t.2315 = add i64 %t.2314, %t.2298, !dbg !11
  %t.2316 = icmp ult i64 %t.2315, %out_n1, !dbg !11
  %t.2317 = and i1 %t.2306, %t.2311, !dbg !11
  %t.2318 = and i1 %t.2317, %t.2316, !dbg !11
  br i1 %t.2318, label %guard.taken.2319, label %guard.skip.2320, !dbg !11
guard.taken.2319:
  %t.2321 = mul i64 %t.2310, %out_s0, !dbg !11
  %t.2322 = add i64 %out_off, %t.2321, !dbg !11
  %t.2323 = mul i64 %t.2315, %out_s1, !dbg !11
  %t.2324 = add i64 %t.2322, %t.2323, !dbg !11
  %t.2325 = mul i64 %t.2324, 4, !dbg !11
  %t.2326 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2325, !dbg !11
  %t.2327 = bitcast i8 addrspace(1)* %t.2326 to float addrspace(1)*, !dbg !11
  store float %t.2299, float addrspace(1)* %t.2327, align 4, !dbg !11
  br label %guard.skip.2320, !dbg !11
guard.skip.2320:
  br label %choose.end.2196, !dbg !11
choose.end.2196:
  %t.2328 = add i64 24, 7, !dbg !11
  %t.2329 = add i64 %t.731, 7, !dbg !11
  %t.2330 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2331 = zext i32 %t.2330 to i64, !dbg !11
  %t.2332 = mul i64 %t.2331, 128, !dbg !11
  %t.2333 = add i64 %t.2332, 24, !dbg !11
  %t.2334 = icmp ult i64 %t.2333, %out_n0, !dbg !11
  %t.2335 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2336 = zext i32 %t.2335 to i64, !dbg !11
  %t.2337 = mul i64 %t.2336, 128, !dbg !11
  %t.2338 = add i64 %t.2337, %t.731, !dbg !11
  %t.2339 = icmp ult i64 %t.2338, %out_n1, !dbg !11
  %t.2340 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2341 = zext i32 %t.2340 to i64, !dbg !11
  %t.2342 = mul i64 %t.2341, 128, !dbg !11
  %t.2343 = add i64 %t.2342, %t.2328, !dbg !11
  %t.2344 = icmp ult i64 %t.2343, %out_n0, !dbg !11
  %t.2345 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2346 = zext i32 %t.2345 to i64, !dbg !11
  %t.2347 = mul i64 %t.2346, 128, !dbg !11
  %t.2348 = add i64 %t.2347, %t.2329, !dbg !11
  %t.2349 = icmp ult i64 %t.2348, %out_n1, !dbg !11
  %t.2350 = icmp sle i64 %t.714, 24, !dbg !11
  %t.2351 = icmp slt i64 24, %t.715, !dbg !11
  %t.2352 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.2353 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.2354 = and i1 %t.2350, %t.2351, !dbg !11
  %t.2355 = and i1 %t.2354, %t.2352, !dbg !11
  %t.2356 = and i1 %t.2355, %t.2353, !dbg !11
  %t.2357 = icmp sle i64 %t.714, %t.2328, !dbg !11
  %t.2358 = icmp slt i64 %t.2328, %t.715, !dbg !11
  %t.2359 = icmp sle i64 %t.716, %t.2329, !dbg !11
  %t.2360 = icmp slt i64 %t.2329, %t.717, !dbg !11
  %t.2361 = and i1 %t.2357, %t.2358, !dbg !11
  %t.2362 = and i1 %t.2361, %t.2359, !dbg !11
  %t.2363 = and i1 %t.2362, %t.2360, !dbg !11
  %t.2364 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2365 = and i1 %t.2334, %t.2339, !dbg !11
  %t.2366 = and i1 %t.2365, %t.2344, !dbg !11
  %t.2367 = and i1 %t.2366, %t.2349, !dbg !11
  %t.2368 = and i1 %t.2367, %t.2356, !dbg !11
  %t.2369 = and i1 %t.2368, %t.2363, !dbg !11
  %t.2370 = and i1 %t.2369, %t.2364, !dbg !11
  br i1 %t.2370, label %choose.taken.2371, label %choose.missed.2372, !dbg !11
choose.taken.2371:
  %t.2374 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2375 = zext i32 %t.2374 to i64, !dbg !11
  %t.2376 = mul i64 %t.2375, 128, !dbg !11
  %t.2377 = add i64 %t.2376, 24, !dbg !11
  %t.2378 = icmp ult i64 %t.2377, %out_n0, !dbg !11
  %t.2379 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2380 = zext i32 %t.2379 to i64, !dbg !11
  %t.2381 = mul i64 %t.2380, 128, !dbg !11
  %t.2382 = add i64 %t.2381, %t.731, !dbg !11
  %t.2383 = icmp ult i64 %t.2382, %out_n1, !dbg !11
  %t.2384 = mul i64 %t.2377, %out_s0, !dbg !11
  %t.2385 = add i64 %out_off, %t.2384, !dbg !11
  %t.2386 = mul i64 %t.2382, %out_s1, !dbg !11
  %t.2387 = add i64 %t.2385, %t.2386, !dbg !11
  %t.2388 = mul i64 %t.2387, 4, !dbg !11
  %t.2389 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2388, !dbg !11
  %t.2390 = bitcast i8 addrspace(1)* %t.2389 to float addrspace(1)*, !dbg !11
  %t.2391 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !11
  %t.2392 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2393 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2391, float addrspace(1)* %t.2390, <2 x i64> %t.2392, <2 x i64> %t.2393, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2373, !dbg !11
choose.missed.2372:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2394 = load <64 x float>, <64 x float>* %acc.simd.9.slot, !dbg !11
  %t.2395 = mul i64 %t.713, 32, !dbg !11
  %t.2396 = mul i64 0, 4, !dbg !11
  %t.2397 = add i64 %t.2395, %t.2396, !dbg !11
  %t.2398 = lshr i64 %t.2397, 2, !dbg !11
  %t.2399 = and i64 %t.2397, 3, !dbg !11
  %t.2400 = shl i64 %t.2398, 2, !dbg !11
  %t.2401 = add i64 %t.2400, %t.2399, !dbg !11
  %t.2402 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2401, !dbg !11
  %t.2403 = bitcast i8 addrspace(3)* %t.2402 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2394, float addrspace(3)* %t.2403, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2404 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2405 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2406 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2407 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2408 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2409 = mul i32 %t.2405, %t.2407, !dbg !11
  %t.2410 = mul i32 %t.2406, %t.2407, !dbg !11
  %t.2411 = mul i32 %t.2410, %t.2408, !dbg !11
  %t.2412 = add i32 %t.2404, %t.2409, !dbg !11
  %t.2413 = add i32 %t.2412, %t.2411, !dbg !11
  %t.2414 = zext i32 %t.2413 to i64, !dbg !11
  %t.2415 = and i64 %t.2414, 31, !dbg !11
  %t.2416 = lshr i64 %t.2414, 5, !dbg !11
  %t.2417 = add i64 %t.2415, 0, !dbg !11
  %t.2418 = lshr i64 %t.2417, 3, !dbg !11
  %t.2419 = and i64 %t.2417, 7, !dbg !11
  %t.2420 = add i64 %t.713, %t.2418, !dbg !11
  %t.2421 = mul i64 %t.2420, 32, !dbg !11
  %t.2422 = mul i64 %t.2419, 4, !dbg !11
  %t.2423 = add i64 %t.2421, %t.2422, !dbg !11
  %t.2424 = lshr i64 %t.2423, 2, !dbg !11
  %t.2425 = and i64 %t.2423, 3, !dbg !11
  %t.2426 = shl i64 %t.2424, 2, !dbg !11
  %t.2427 = add i64 %t.2426, %t.2425, !dbg !11
  %t.2428 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2427, !dbg !11
  %t.2429 = bitcast i8 addrspace(3)* %t.2428 to float addrspace(3)*, !dbg !11
  %t.2430 = add i64 24, %t.2418, !dbg !11
  %t.2431 = add i64 %t.731, %t.2419, !dbg !11
  %t.2432 = load float, float addrspace(3)* %t.2429, align 4, !dbg !11
  %t.2433 = icmp sle i64 %t.714, %t.2430, !dbg !11
  %t.2434 = icmp slt i64 %t.2430, %t.715, !dbg !11
  %t.2435 = icmp sle i64 %t.716, %t.2431, !dbg !11
  %t.2436 = icmp slt i64 %t.2431, %t.717, !dbg !11
  %t.2437 = and i1 %t.2433, %t.2434, !dbg !11
  %t.2438 = and i1 %t.2437, %t.2435, !dbg !11
  %t.2439 = and i1 %t.2438, %t.2436, !dbg !11
  %t.2440 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2441 = zext i32 %t.2440 to i64, !dbg !11
  %t.2442 = mul i64 %t.2441, 128, !dbg !11
  %t.2443 = add i64 %t.2442, %t.2430, !dbg !11
  %t.2444 = icmp ult i64 %t.2443, %out_n0, !dbg !11
  %t.2445 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2446 = zext i32 %t.2445 to i64, !dbg !11
  %t.2447 = mul i64 %t.2446, 128, !dbg !11
  %t.2448 = add i64 %t.2447, %t.2431, !dbg !11
  %t.2449 = icmp ult i64 %t.2448, %out_n1, !dbg !11
  %t.2450 = and i1 %t.2439, %t.2444, !dbg !11
  %t.2451 = and i1 %t.2450, %t.2449, !dbg !11
  br i1 %t.2451, label %guard.taken.2452, label %guard.skip.2453, !dbg !11
guard.taken.2452:
  %t.2454 = mul i64 %t.2443, %out_s0, !dbg !11
  %t.2455 = add i64 %out_off, %t.2454, !dbg !11
  %t.2456 = mul i64 %t.2448, %out_s1, !dbg !11
  %t.2457 = add i64 %t.2455, %t.2456, !dbg !11
  %t.2458 = mul i64 %t.2457, 4, !dbg !11
  %t.2459 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2458, !dbg !11
  %t.2460 = bitcast i8 addrspace(1)* %t.2459 to float addrspace(1)*, !dbg !11
  store float %t.2432, float addrspace(1)* %t.2460, align 4, !dbg !11
  br label %guard.skip.2453, !dbg !11
guard.skip.2453:
  %t.2461 = add i64 %t.2415, 32, !dbg !11
  %t.2462 = lshr i64 %t.2461, 3, !dbg !11
  %t.2463 = and i64 %t.2461, 7, !dbg !11
  %t.2464 = add i64 %t.713, %t.2462, !dbg !11
  %t.2465 = mul i64 %t.2464, 32, !dbg !11
  %t.2466 = mul i64 %t.2463, 4, !dbg !11
  %t.2467 = add i64 %t.2465, %t.2466, !dbg !11
  %t.2468 = lshr i64 %t.2467, 2, !dbg !11
  %t.2469 = and i64 %t.2467, 3, !dbg !11
  %t.2470 = shl i64 %t.2468, 2, !dbg !11
  %t.2471 = add i64 %t.2470, %t.2469, !dbg !11
  %t.2472 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2471, !dbg !11
  %t.2473 = bitcast i8 addrspace(3)* %t.2472 to float addrspace(3)*, !dbg !11
  %t.2474 = add i64 24, %t.2462, !dbg !11
  %t.2475 = add i64 %t.731, %t.2463, !dbg !11
  %t.2476 = load float, float addrspace(3)* %t.2473, align 4, !dbg !11
  %t.2477 = icmp sle i64 %t.714, %t.2474, !dbg !11
  %t.2478 = icmp slt i64 %t.2474, %t.715, !dbg !11
  %t.2479 = icmp sle i64 %t.716, %t.2475, !dbg !11
  %t.2480 = icmp slt i64 %t.2475, %t.717, !dbg !11
  %t.2481 = and i1 %t.2477, %t.2478, !dbg !11
  %t.2482 = and i1 %t.2481, %t.2479, !dbg !11
  %t.2483 = and i1 %t.2482, %t.2480, !dbg !11
  %t.2484 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2485 = zext i32 %t.2484 to i64, !dbg !11
  %t.2486 = mul i64 %t.2485, 128, !dbg !11
  %t.2487 = add i64 %t.2486, %t.2474, !dbg !11
  %t.2488 = icmp ult i64 %t.2487, %out_n0, !dbg !11
  %t.2489 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2490 = zext i32 %t.2489 to i64, !dbg !11
  %t.2491 = mul i64 %t.2490, 128, !dbg !11
  %t.2492 = add i64 %t.2491, %t.2475, !dbg !11
  %t.2493 = icmp ult i64 %t.2492, %out_n1, !dbg !11
  %t.2494 = and i1 %t.2483, %t.2488, !dbg !11
  %t.2495 = and i1 %t.2494, %t.2493, !dbg !11
  br i1 %t.2495, label %guard.taken.2496, label %guard.skip.2497, !dbg !11
guard.taken.2496:
  %t.2498 = mul i64 %t.2487, %out_s0, !dbg !11
  %t.2499 = add i64 %out_off, %t.2498, !dbg !11
  %t.2500 = mul i64 %t.2492, %out_s1, !dbg !11
  %t.2501 = add i64 %t.2499, %t.2500, !dbg !11
  %t.2502 = mul i64 %t.2501, 4, !dbg !11
  %t.2503 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2502, !dbg !11
  %t.2504 = bitcast i8 addrspace(1)* %t.2503 to float addrspace(1)*, !dbg !11
  store float %t.2476, float addrspace(1)* %t.2504, align 4, !dbg !11
  br label %guard.skip.2497, !dbg !11
guard.skip.2497:
  br label %choose.end.2373, !dbg !11
choose.end.2373:
  %t.2505 = add i64 16, 7, !dbg !11
  %t.2506 = add i64 %t.732, 7, !dbg !11
  %t.2507 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2508 = zext i32 %t.2507 to i64, !dbg !11
  %t.2509 = mul i64 %t.2508, 128, !dbg !11
  %t.2510 = add i64 %t.2509, 16, !dbg !11
  %t.2511 = icmp ult i64 %t.2510, %out_n0, !dbg !11
  %t.2512 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2513 = zext i32 %t.2512 to i64, !dbg !11
  %t.2514 = mul i64 %t.2513, 128, !dbg !11
  %t.2515 = add i64 %t.2514, %t.732, !dbg !11
  %t.2516 = icmp ult i64 %t.2515, %out_n1, !dbg !11
  %t.2517 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2518 = zext i32 %t.2517 to i64, !dbg !11
  %t.2519 = mul i64 %t.2518, 128, !dbg !11
  %t.2520 = add i64 %t.2519, %t.2505, !dbg !11
  %t.2521 = icmp ult i64 %t.2520, %out_n0, !dbg !11
  %t.2522 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2523 = zext i32 %t.2522 to i64, !dbg !11
  %t.2524 = mul i64 %t.2523, 128, !dbg !11
  %t.2525 = add i64 %t.2524, %t.2506, !dbg !11
  %t.2526 = icmp ult i64 %t.2525, %out_n1, !dbg !11
  %t.2527 = icmp sle i64 %t.714, 16, !dbg !11
  %t.2528 = icmp slt i64 16, %t.715, !dbg !11
  %t.2529 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.2530 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.2531 = and i1 %t.2527, %t.2528, !dbg !11
  %t.2532 = and i1 %t.2531, %t.2529, !dbg !11
  %t.2533 = and i1 %t.2532, %t.2530, !dbg !11
  %t.2534 = icmp sle i64 %t.714, %t.2505, !dbg !11
  %t.2535 = icmp slt i64 %t.2505, %t.715, !dbg !11
  %t.2536 = icmp sle i64 %t.716, %t.2506, !dbg !11
  %t.2537 = icmp slt i64 %t.2506, %t.717, !dbg !11
  %t.2538 = and i1 %t.2534, %t.2535, !dbg !11
  %t.2539 = and i1 %t.2538, %t.2536, !dbg !11
  %t.2540 = and i1 %t.2539, %t.2537, !dbg !11
  %t.2541 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2542 = and i1 %t.2511, %t.2516, !dbg !11
  %t.2543 = and i1 %t.2542, %t.2521, !dbg !11
  %t.2544 = and i1 %t.2543, %t.2526, !dbg !11
  %t.2545 = and i1 %t.2544, %t.2533, !dbg !11
  %t.2546 = and i1 %t.2545, %t.2540, !dbg !11
  %t.2547 = and i1 %t.2546, %t.2541, !dbg !11
  br i1 %t.2547, label %choose.taken.2548, label %choose.missed.2549, !dbg !11
choose.taken.2548:
  %t.2551 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2552 = zext i32 %t.2551 to i64, !dbg !11
  %t.2553 = mul i64 %t.2552, 128, !dbg !11
  %t.2554 = add i64 %t.2553, 16, !dbg !11
  %t.2555 = icmp ult i64 %t.2554, %out_n0, !dbg !11
  %t.2556 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2557 = zext i32 %t.2556 to i64, !dbg !11
  %t.2558 = mul i64 %t.2557, 128, !dbg !11
  %t.2559 = add i64 %t.2558, %t.732, !dbg !11
  %t.2560 = icmp ult i64 %t.2559, %out_n1, !dbg !11
  %t.2561 = mul i64 %t.2554, %out_s0, !dbg !11
  %t.2562 = add i64 %out_off, %t.2561, !dbg !11
  %t.2563 = mul i64 %t.2559, %out_s1, !dbg !11
  %t.2564 = add i64 %t.2562, %t.2563, !dbg !11
  %t.2565 = mul i64 %t.2564, 4, !dbg !11
  %t.2566 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2565, !dbg !11
  %t.2567 = bitcast i8 addrspace(1)* %t.2566 to float addrspace(1)*, !dbg !11
  %t.2568 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !11
  %t.2569 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2570 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2568, float addrspace(1)* %t.2567, <2 x i64> %t.2569, <2 x i64> %t.2570, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2550, !dbg !11
choose.missed.2549:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2571 = load <64 x float>, <64 x float>* %acc.simd.10.slot, !dbg !11
  %t.2572 = mul i64 %t.713, 32, !dbg !11
  %t.2573 = mul i64 0, 4, !dbg !11
  %t.2574 = add i64 %t.2572, %t.2573, !dbg !11
  %t.2575 = lshr i64 %t.2574, 2, !dbg !11
  %t.2576 = and i64 %t.2574, 3, !dbg !11
  %t.2577 = shl i64 %t.2575, 2, !dbg !11
  %t.2578 = add i64 %t.2577, %t.2576, !dbg !11
  %t.2579 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2578, !dbg !11
  %t.2580 = bitcast i8 addrspace(3)* %t.2579 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2571, float addrspace(3)* %t.2580, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2581 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2582 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2583 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2584 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2585 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2586 = mul i32 %t.2582, %t.2584, !dbg !11
  %t.2587 = mul i32 %t.2583, %t.2584, !dbg !11
  %t.2588 = mul i32 %t.2587, %t.2585, !dbg !11
  %t.2589 = add i32 %t.2581, %t.2586, !dbg !11
  %t.2590 = add i32 %t.2589, %t.2588, !dbg !11
  %t.2591 = zext i32 %t.2590 to i64, !dbg !11
  %t.2592 = and i64 %t.2591, 31, !dbg !11
  %t.2593 = lshr i64 %t.2591, 5, !dbg !11
  %t.2594 = add i64 %t.2592, 0, !dbg !11
  %t.2595 = lshr i64 %t.2594, 3, !dbg !11
  %t.2596 = and i64 %t.2594, 7, !dbg !11
  %t.2597 = add i64 %t.713, %t.2595, !dbg !11
  %t.2598 = mul i64 %t.2597, 32, !dbg !11
  %t.2599 = mul i64 %t.2596, 4, !dbg !11
  %t.2600 = add i64 %t.2598, %t.2599, !dbg !11
  %t.2601 = lshr i64 %t.2600, 2, !dbg !11
  %t.2602 = and i64 %t.2600, 3, !dbg !11
  %t.2603 = shl i64 %t.2601, 2, !dbg !11
  %t.2604 = add i64 %t.2603, %t.2602, !dbg !11
  %t.2605 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2604, !dbg !11
  %t.2606 = bitcast i8 addrspace(3)* %t.2605 to float addrspace(3)*, !dbg !11
  %t.2607 = add i64 16, %t.2595, !dbg !11
  %t.2608 = add i64 %t.732, %t.2596, !dbg !11
  %t.2609 = load float, float addrspace(3)* %t.2606, align 4, !dbg !11
  %t.2610 = icmp sle i64 %t.714, %t.2607, !dbg !11
  %t.2611 = icmp slt i64 %t.2607, %t.715, !dbg !11
  %t.2612 = icmp sle i64 %t.716, %t.2608, !dbg !11
  %t.2613 = icmp slt i64 %t.2608, %t.717, !dbg !11
  %t.2614 = and i1 %t.2610, %t.2611, !dbg !11
  %t.2615 = and i1 %t.2614, %t.2612, !dbg !11
  %t.2616 = and i1 %t.2615, %t.2613, !dbg !11
  %t.2617 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2618 = zext i32 %t.2617 to i64, !dbg !11
  %t.2619 = mul i64 %t.2618, 128, !dbg !11
  %t.2620 = add i64 %t.2619, %t.2607, !dbg !11
  %t.2621 = icmp ult i64 %t.2620, %out_n0, !dbg !11
  %t.2622 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2623 = zext i32 %t.2622 to i64, !dbg !11
  %t.2624 = mul i64 %t.2623, 128, !dbg !11
  %t.2625 = add i64 %t.2624, %t.2608, !dbg !11
  %t.2626 = icmp ult i64 %t.2625, %out_n1, !dbg !11
  %t.2627 = and i1 %t.2616, %t.2621, !dbg !11
  %t.2628 = and i1 %t.2627, %t.2626, !dbg !11
  br i1 %t.2628, label %guard.taken.2629, label %guard.skip.2630, !dbg !11
guard.taken.2629:
  %t.2631 = mul i64 %t.2620, %out_s0, !dbg !11
  %t.2632 = add i64 %out_off, %t.2631, !dbg !11
  %t.2633 = mul i64 %t.2625, %out_s1, !dbg !11
  %t.2634 = add i64 %t.2632, %t.2633, !dbg !11
  %t.2635 = mul i64 %t.2634, 4, !dbg !11
  %t.2636 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2635, !dbg !11
  %t.2637 = bitcast i8 addrspace(1)* %t.2636 to float addrspace(1)*, !dbg !11
  store float %t.2609, float addrspace(1)* %t.2637, align 4, !dbg !11
  br label %guard.skip.2630, !dbg !11
guard.skip.2630:
  %t.2638 = add i64 %t.2592, 32, !dbg !11
  %t.2639 = lshr i64 %t.2638, 3, !dbg !11
  %t.2640 = and i64 %t.2638, 7, !dbg !11
  %t.2641 = add i64 %t.713, %t.2639, !dbg !11
  %t.2642 = mul i64 %t.2641, 32, !dbg !11
  %t.2643 = mul i64 %t.2640, 4, !dbg !11
  %t.2644 = add i64 %t.2642, %t.2643, !dbg !11
  %t.2645 = lshr i64 %t.2644, 2, !dbg !11
  %t.2646 = and i64 %t.2644, 3, !dbg !11
  %t.2647 = shl i64 %t.2645, 2, !dbg !11
  %t.2648 = add i64 %t.2647, %t.2646, !dbg !11
  %t.2649 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2648, !dbg !11
  %t.2650 = bitcast i8 addrspace(3)* %t.2649 to float addrspace(3)*, !dbg !11
  %t.2651 = add i64 16, %t.2639, !dbg !11
  %t.2652 = add i64 %t.732, %t.2640, !dbg !11
  %t.2653 = load float, float addrspace(3)* %t.2650, align 4, !dbg !11
  %t.2654 = icmp sle i64 %t.714, %t.2651, !dbg !11
  %t.2655 = icmp slt i64 %t.2651, %t.715, !dbg !11
  %t.2656 = icmp sle i64 %t.716, %t.2652, !dbg !11
  %t.2657 = icmp slt i64 %t.2652, %t.717, !dbg !11
  %t.2658 = and i1 %t.2654, %t.2655, !dbg !11
  %t.2659 = and i1 %t.2658, %t.2656, !dbg !11
  %t.2660 = and i1 %t.2659, %t.2657, !dbg !11
  %t.2661 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2662 = zext i32 %t.2661 to i64, !dbg !11
  %t.2663 = mul i64 %t.2662, 128, !dbg !11
  %t.2664 = add i64 %t.2663, %t.2651, !dbg !11
  %t.2665 = icmp ult i64 %t.2664, %out_n0, !dbg !11
  %t.2666 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2667 = zext i32 %t.2666 to i64, !dbg !11
  %t.2668 = mul i64 %t.2667, 128, !dbg !11
  %t.2669 = add i64 %t.2668, %t.2652, !dbg !11
  %t.2670 = icmp ult i64 %t.2669, %out_n1, !dbg !11
  %t.2671 = and i1 %t.2660, %t.2665, !dbg !11
  %t.2672 = and i1 %t.2671, %t.2670, !dbg !11
  br i1 %t.2672, label %guard.taken.2673, label %guard.skip.2674, !dbg !11
guard.taken.2673:
  %t.2675 = mul i64 %t.2664, %out_s0, !dbg !11
  %t.2676 = add i64 %out_off, %t.2675, !dbg !11
  %t.2677 = mul i64 %t.2669, %out_s1, !dbg !11
  %t.2678 = add i64 %t.2676, %t.2677, !dbg !11
  %t.2679 = mul i64 %t.2678, 4, !dbg !11
  %t.2680 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2679, !dbg !11
  %t.2681 = bitcast i8 addrspace(1)* %t.2680 to float addrspace(1)*, !dbg !11
  store float %t.2653, float addrspace(1)* %t.2681, align 4, !dbg !11
  br label %guard.skip.2674, !dbg !11
guard.skip.2674:
  br label %choose.end.2550, !dbg !11
choose.end.2550:
  %t.2682 = add i64 24, 7, !dbg !11
  %t.2683 = add i64 %t.732, 7, !dbg !11
  %t.2684 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2685 = zext i32 %t.2684 to i64, !dbg !11
  %t.2686 = mul i64 %t.2685, 128, !dbg !11
  %t.2687 = add i64 %t.2686, 24, !dbg !11
  %t.2688 = icmp ult i64 %t.2687, %out_n0, !dbg !11
  %t.2689 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2690 = zext i32 %t.2689 to i64, !dbg !11
  %t.2691 = mul i64 %t.2690, 128, !dbg !11
  %t.2692 = add i64 %t.2691, %t.732, !dbg !11
  %t.2693 = icmp ult i64 %t.2692, %out_n1, !dbg !11
  %t.2694 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2695 = zext i32 %t.2694 to i64, !dbg !11
  %t.2696 = mul i64 %t.2695, 128, !dbg !11
  %t.2697 = add i64 %t.2696, %t.2682, !dbg !11
  %t.2698 = icmp ult i64 %t.2697, %out_n0, !dbg !11
  %t.2699 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2700 = zext i32 %t.2699 to i64, !dbg !11
  %t.2701 = mul i64 %t.2700, 128, !dbg !11
  %t.2702 = add i64 %t.2701, %t.2683, !dbg !11
  %t.2703 = icmp ult i64 %t.2702, %out_n1, !dbg !11
  %t.2704 = icmp sle i64 %t.714, 24, !dbg !11
  %t.2705 = icmp slt i64 24, %t.715, !dbg !11
  %t.2706 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.2707 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.2708 = and i1 %t.2704, %t.2705, !dbg !11
  %t.2709 = and i1 %t.2708, %t.2706, !dbg !11
  %t.2710 = and i1 %t.2709, %t.2707, !dbg !11
  %t.2711 = icmp sle i64 %t.714, %t.2682, !dbg !11
  %t.2712 = icmp slt i64 %t.2682, %t.715, !dbg !11
  %t.2713 = icmp sle i64 %t.716, %t.2683, !dbg !11
  %t.2714 = icmp slt i64 %t.2683, %t.717, !dbg !11
  %t.2715 = and i1 %t.2711, %t.2712, !dbg !11
  %t.2716 = and i1 %t.2715, %t.2713, !dbg !11
  %t.2717 = and i1 %t.2716, %t.2714, !dbg !11
  %t.2718 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2719 = and i1 %t.2688, %t.2693, !dbg !11
  %t.2720 = and i1 %t.2719, %t.2698, !dbg !11
  %t.2721 = and i1 %t.2720, %t.2703, !dbg !11
  %t.2722 = and i1 %t.2721, %t.2710, !dbg !11
  %t.2723 = and i1 %t.2722, %t.2717, !dbg !11
  %t.2724 = and i1 %t.2723, %t.2718, !dbg !11
  br i1 %t.2724, label %choose.taken.2725, label %choose.missed.2726, !dbg !11
choose.taken.2725:
  %t.2728 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2729 = zext i32 %t.2728 to i64, !dbg !11
  %t.2730 = mul i64 %t.2729, 128, !dbg !11
  %t.2731 = add i64 %t.2730, 24, !dbg !11
  %t.2732 = icmp ult i64 %t.2731, %out_n0, !dbg !11
  %t.2733 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2734 = zext i32 %t.2733 to i64, !dbg !11
  %t.2735 = mul i64 %t.2734, 128, !dbg !11
  %t.2736 = add i64 %t.2735, %t.732, !dbg !11
  %t.2737 = icmp ult i64 %t.2736, %out_n1, !dbg !11
  %t.2738 = mul i64 %t.2731, %out_s0, !dbg !11
  %t.2739 = add i64 %out_off, %t.2738, !dbg !11
  %t.2740 = mul i64 %t.2736, %out_s1, !dbg !11
  %t.2741 = add i64 %t.2739, %t.2740, !dbg !11
  %t.2742 = mul i64 %t.2741, 4, !dbg !11
  %t.2743 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2742, !dbg !11
  %t.2744 = bitcast i8 addrspace(1)* %t.2743 to float addrspace(1)*, !dbg !11
  %t.2745 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !11
  %t.2746 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2747 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2745, float addrspace(1)* %t.2744, <2 x i64> %t.2746, <2 x i64> %t.2747, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2727, !dbg !11
choose.missed.2726:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2748 = load <64 x float>, <64 x float>* %acc.simd.11.slot, !dbg !11
  %t.2749 = mul i64 %t.713, 32, !dbg !11
  %t.2750 = mul i64 0, 4, !dbg !11
  %t.2751 = add i64 %t.2749, %t.2750, !dbg !11
  %t.2752 = lshr i64 %t.2751, 2, !dbg !11
  %t.2753 = and i64 %t.2751, 3, !dbg !11
  %t.2754 = shl i64 %t.2752, 2, !dbg !11
  %t.2755 = add i64 %t.2754, %t.2753, !dbg !11
  %t.2756 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2755, !dbg !11
  %t.2757 = bitcast i8 addrspace(3)* %t.2756 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2748, float addrspace(3)* %t.2757, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2758 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2759 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2760 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2761 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2762 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2763 = mul i32 %t.2759, %t.2761, !dbg !11
  %t.2764 = mul i32 %t.2760, %t.2761, !dbg !11
  %t.2765 = mul i32 %t.2764, %t.2762, !dbg !11
  %t.2766 = add i32 %t.2758, %t.2763, !dbg !11
  %t.2767 = add i32 %t.2766, %t.2765, !dbg !11
  %t.2768 = zext i32 %t.2767 to i64, !dbg !11
  %t.2769 = and i64 %t.2768, 31, !dbg !11
  %t.2770 = lshr i64 %t.2768, 5, !dbg !11
  %t.2771 = add i64 %t.2769, 0, !dbg !11
  %t.2772 = lshr i64 %t.2771, 3, !dbg !11
  %t.2773 = and i64 %t.2771, 7, !dbg !11
  %t.2774 = add i64 %t.713, %t.2772, !dbg !11
  %t.2775 = mul i64 %t.2774, 32, !dbg !11
  %t.2776 = mul i64 %t.2773, 4, !dbg !11
  %t.2777 = add i64 %t.2775, %t.2776, !dbg !11
  %t.2778 = lshr i64 %t.2777, 2, !dbg !11
  %t.2779 = and i64 %t.2777, 3, !dbg !11
  %t.2780 = shl i64 %t.2778, 2, !dbg !11
  %t.2781 = add i64 %t.2780, %t.2779, !dbg !11
  %t.2782 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2781, !dbg !11
  %t.2783 = bitcast i8 addrspace(3)* %t.2782 to float addrspace(3)*, !dbg !11
  %t.2784 = add i64 24, %t.2772, !dbg !11
  %t.2785 = add i64 %t.732, %t.2773, !dbg !11
  %t.2786 = load float, float addrspace(3)* %t.2783, align 4, !dbg !11
  %t.2787 = icmp sle i64 %t.714, %t.2784, !dbg !11
  %t.2788 = icmp slt i64 %t.2784, %t.715, !dbg !11
  %t.2789 = icmp sle i64 %t.716, %t.2785, !dbg !11
  %t.2790 = icmp slt i64 %t.2785, %t.717, !dbg !11
  %t.2791 = and i1 %t.2787, %t.2788, !dbg !11
  %t.2792 = and i1 %t.2791, %t.2789, !dbg !11
  %t.2793 = and i1 %t.2792, %t.2790, !dbg !11
  %t.2794 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2795 = zext i32 %t.2794 to i64, !dbg !11
  %t.2796 = mul i64 %t.2795, 128, !dbg !11
  %t.2797 = add i64 %t.2796, %t.2784, !dbg !11
  %t.2798 = icmp ult i64 %t.2797, %out_n0, !dbg !11
  %t.2799 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2800 = zext i32 %t.2799 to i64, !dbg !11
  %t.2801 = mul i64 %t.2800, 128, !dbg !11
  %t.2802 = add i64 %t.2801, %t.2785, !dbg !11
  %t.2803 = icmp ult i64 %t.2802, %out_n1, !dbg !11
  %t.2804 = and i1 %t.2793, %t.2798, !dbg !11
  %t.2805 = and i1 %t.2804, %t.2803, !dbg !11
  br i1 %t.2805, label %guard.taken.2806, label %guard.skip.2807, !dbg !11
guard.taken.2806:
  %t.2808 = mul i64 %t.2797, %out_s0, !dbg !11
  %t.2809 = add i64 %out_off, %t.2808, !dbg !11
  %t.2810 = mul i64 %t.2802, %out_s1, !dbg !11
  %t.2811 = add i64 %t.2809, %t.2810, !dbg !11
  %t.2812 = mul i64 %t.2811, 4, !dbg !11
  %t.2813 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2812, !dbg !11
  %t.2814 = bitcast i8 addrspace(1)* %t.2813 to float addrspace(1)*, !dbg !11
  store float %t.2786, float addrspace(1)* %t.2814, align 4, !dbg !11
  br label %guard.skip.2807, !dbg !11
guard.skip.2807:
  %t.2815 = add i64 %t.2769, 32, !dbg !11
  %t.2816 = lshr i64 %t.2815, 3, !dbg !11
  %t.2817 = and i64 %t.2815, 7, !dbg !11
  %t.2818 = add i64 %t.713, %t.2816, !dbg !11
  %t.2819 = mul i64 %t.2818, 32, !dbg !11
  %t.2820 = mul i64 %t.2817, 4, !dbg !11
  %t.2821 = add i64 %t.2819, %t.2820, !dbg !11
  %t.2822 = lshr i64 %t.2821, 2, !dbg !11
  %t.2823 = and i64 %t.2821, 3, !dbg !11
  %t.2824 = shl i64 %t.2822, 2, !dbg !11
  %t.2825 = add i64 %t.2824, %t.2823, !dbg !11
  %t.2826 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2825, !dbg !11
  %t.2827 = bitcast i8 addrspace(3)* %t.2826 to float addrspace(3)*, !dbg !11
  %t.2828 = add i64 24, %t.2816, !dbg !11
  %t.2829 = add i64 %t.732, %t.2817, !dbg !11
  %t.2830 = load float, float addrspace(3)* %t.2827, align 4, !dbg !11
  %t.2831 = icmp sle i64 %t.714, %t.2828, !dbg !11
  %t.2832 = icmp slt i64 %t.2828, %t.715, !dbg !11
  %t.2833 = icmp sle i64 %t.716, %t.2829, !dbg !11
  %t.2834 = icmp slt i64 %t.2829, %t.717, !dbg !11
  %t.2835 = and i1 %t.2831, %t.2832, !dbg !11
  %t.2836 = and i1 %t.2835, %t.2833, !dbg !11
  %t.2837 = and i1 %t.2836, %t.2834, !dbg !11
  %t.2838 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2839 = zext i32 %t.2838 to i64, !dbg !11
  %t.2840 = mul i64 %t.2839, 128, !dbg !11
  %t.2841 = add i64 %t.2840, %t.2828, !dbg !11
  %t.2842 = icmp ult i64 %t.2841, %out_n0, !dbg !11
  %t.2843 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2844 = zext i32 %t.2843 to i64, !dbg !11
  %t.2845 = mul i64 %t.2844, 128, !dbg !11
  %t.2846 = add i64 %t.2845, %t.2829, !dbg !11
  %t.2847 = icmp ult i64 %t.2846, %out_n1, !dbg !11
  %t.2848 = and i1 %t.2837, %t.2842, !dbg !11
  %t.2849 = and i1 %t.2848, %t.2847, !dbg !11
  br i1 %t.2849, label %guard.taken.2850, label %guard.skip.2851, !dbg !11
guard.taken.2850:
  %t.2852 = mul i64 %t.2841, %out_s0, !dbg !11
  %t.2853 = add i64 %out_off, %t.2852, !dbg !11
  %t.2854 = mul i64 %t.2846, %out_s1, !dbg !11
  %t.2855 = add i64 %t.2853, %t.2854, !dbg !11
  %t.2856 = mul i64 %t.2855, 4, !dbg !11
  %t.2857 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2856, !dbg !11
  %t.2858 = bitcast i8 addrspace(1)* %t.2857 to float addrspace(1)*, !dbg !11
  store float %t.2830, float addrspace(1)* %t.2858, align 4, !dbg !11
  br label %guard.skip.2851, !dbg !11
guard.skip.2851:
  br label %choose.end.2727, !dbg !11
choose.end.2727:
  %t.2859 = add i64 16, 7, !dbg !11
  %t.2860 = add i64 %t.733, 7, !dbg !11
  %t.2861 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2862 = zext i32 %t.2861 to i64, !dbg !11
  %t.2863 = mul i64 %t.2862, 128, !dbg !11
  %t.2864 = add i64 %t.2863, 16, !dbg !11
  %t.2865 = icmp ult i64 %t.2864, %out_n0, !dbg !11
  %t.2866 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2867 = zext i32 %t.2866 to i64, !dbg !11
  %t.2868 = mul i64 %t.2867, 128, !dbg !11
  %t.2869 = add i64 %t.2868, %t.733, !dbg !11
  %t.2870 = icmp ult i64 %t.2869, %out_n1, !dbg !11
  %t.2871 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2872 = zext i32 %t.2871 to i64, !dbg !11
  %t.2873 = mul i64 %t.2872, 128, !dbg !11
  %t.2874 = add i64 %t.2873, %t.2859, !dbg !11
  %t.2875 = icmp ult i64 %t.2874, %out_n0, !dbg !11
  %t.2876 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2877 = zext i32 %t.2876 to i64, !dbg !11
  %t.2878 = mul i64 %t.2877, 128, !dbg !11
  %t.2879 = add i64 %t.2878, %t.2860, !dbg !11
  %t.2880 = icmp ult i64 %t.2879, %out_n1, !dbg !11
  %t.2881 = icmp sle i64 %t.714, 16, !dbg !11
  %t.2882 = icmp slt i64 16, %t.715, !dbg !11
  %t.2883 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.2884 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.2885 = and i1 %t.2881, %t.2882, !dbg !11
  %t.2886 = and i1 %t.2885, %t.2883, !dbg !11
  %t.2887 = and i1 %t.2886, %t.2884, !dbg !11
  %t.2888 = icmp sle i64 %t.714, %t.2859, !dbg !11
  %t.2889 = icmp slt i64 %t.2859, %t.715, !dbg !11
  %t.2890 = icmp sle i64 %t.716, %t.2860, !dbg !11
  %t.2891 = icmp slt i64 %t.2860, %t.717, !dbg !11
  %t.2892 = and i1 %t.2888, %t.2889, !dbg !11
  %t.2893 = and i1 %t.2892, %t.2890, !dbg !11
  %t.2894 = and i1 %t.2893, %t.2891, !dbg !11
  %t.2895 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.2896 = and i1 %t.2865, %t.2870, !dbg !11
  %t.2897 = and i1 %t.2896, %t.2875, !dbg !11
  %t.2898 = and i1 %t.2897, %t.2880, !dbg !11
  %t.2899 = and i1 %t.2898, %t.2887, !dbg !11
  %t.2900 = and i1 %t.2899, %t.2894, !dbg !11
  %t.2901 = and i1 %t.2900, %t.2895, !dbg !11
  br i1 %t.2901, label %choose.taken.2902, label %choose.missed.2903, !dbg !11
choose.taken.2902:
  %t.2905 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2906 = zext i32 %t.2905 to i64, !dbg !11
  %t.2907 = mul i64 %t.2906, 128, !dbg !11
  %t.2908 = add i64 %t.2907, 16, !dbg !11
  %t.2909 = icmp ult i64 %t.2908, %out_n0, !dbg !11
  %t.2910 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2911 = zext i32 %t.2910 to i64, !dbg !11
  %t.2912 = mul i64 %t.2911, 128, !dbg !11
  %t.2913 = add i64 %t.2912, %t.733, !dbg !11
  %t.2914 = icmp ult i64 %t.2913, %out_n1, !dbg !11
  %t.2915 = mul i64 %t.2908, %out_s0, !dbg !11
  %t.2916 = add i64 %out_off, %t.2915, !dbg !11
  %t.2917 = mul i64 %t.2913, %out_s1, !dbg !11
  %t.2918 = add i64 %t.2916, %t.2917, !dbg !11
  %t.2919 = mul i64 %t.2918, 4, !dbg !11
  %t.2920 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2919, !dbg !11
  %t.2921 = bitcast i8 addrspace(1)* %t.2920 to float addrspace(1)*, !dbg !11
  %t.2922 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !11
  %t.2923 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.2924 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.2922, float addrspace(1)* %t.2921, <2 x i64> %t.2923, <2 x i64> %t.2924, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.2904, !dbg !11
choose.missed.2903:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2925 = load <64 x float>, <64 x float>* %acc.simd.12.slot, !dbg !11
  %t.2926 = mul i64 %t.713, 32, !dbg !11
  %t.2927 = mul i64 0, 4, !dbg !11
  %t.2928 = add i64 %t.2926, %t.2927, !dbg !11
  %t.2929 = lshr i64 %t.2928, 2, !dbg !11
  %t.2930 = and i64 %t.2928, 3, !dbg !11
  %t.2931 = shl i64 %t.2929, 2, !dbg !11
  %t.2932 = add i64 %t.2931, %t.2930, !dbg !11
  %t.2933 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2932, !dbg !11
  %t.2934 = bitcast i8 addrspace(3)* %t.2933 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.2925, float addrspace(3)* %t.2934, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.2935 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.2936 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.2937 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.2938 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.2939 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.2940 = mul i32 %t.2936, %t.2938, !dbg !11
  %t.2941 = mul i32 %t.2937, %t.2938, !dbg !11
  %t.2942 = mul i32 %t.2941, %t.2939, !dbg !11
  %t.2943 = add i32 %t.2935, %t.2940, !dbg !11
  %t.2944 = add i32 %t.2943, %t.2942, !dbg !11
  %t.2945 = zext i32 %t.2944 to i64, !dbg !11
  %t.2946 = and i64 %t.2945, 31, !dbg !11
  %t.2947 = lshr i64 %t.2945, 5, !dbg !11
  %t.2948 = add i64 %t.2946, 0, !dbg !11
  %t.2949 = lshr i64 %t.2948, 3, !dbg !11
  %t.2950 = and i64 %t.2948, 7, !dbg !11
  %t.2951 = add i64 %t.713, %t.2949, !dbg !11
  %t.2952 = mul i64 %t.2951, 32, !dbg !11
  %t.2953 = mul i64 %t.2950, 4, !dbg !11
  %t.2954 = add i64 %t.2952, %t.2953, !dbg !11
  %t.2955 = lshr i64 %t.2954, 2, !dbg !11
  %t.2956 = and i64 %t.2954, 3, !dbg !11
  %t.2957 = shl i64 %t.2955, 2, !dbg !11
  %t.2958 = add i64 %t.2957, %t.2956, !dbg !11
  %t.2959 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.2958, !dbg !11
  %t.2960 = bitcast i8 addrspace(3)* %t.2959 to float addrspace(3)*, !dbg !11
  %t.2961 = add i64 16, %t.2949, !dbg !11
  %t.2962 = add i64 %t.733, %t.2950, !dbg !11
  %t.2963 = load float, float addrspace(3)* %t.2960, align 4, !dbg !11
  %t.2964 = icmp sle i64 %t.714, %t.2961, !dbg !11
  %t.2965 = icmp slt i64 %t.2961, %t.715, !dbg !11
  %t.2966 = icmp sle i64 %t.716, %t.2962, !dbg !11
  %t.2967 = icmp slt i64 %t.2962, %t.717, !dbg !11
  %t.2968 = and i1 %t.2964, %t.2965, !dbg !11
  %t.2969 = and i1 %t.2968, %t.2966, !dbg !11
  %t.2970 = and i1 %t.2969, %t.2967, !dbg !11
  %t.2971 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.2972 = zext i32 %t.2971 to i64, !dbg !11
  %t.2973 = mul i64 %t.2972, 128, !dbg !11
  %t.2974 = add i64 %t.2973, %t.2961, !dbg !11
  %t.2975 = icmp ult i64 %t.2974, %out_n0, !dbg !11
  %t.2976 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.2977 = zext i32 %t.2976 to i64, !dbg !11
  %t.2978 = mul i64 %t.2977, 128, !dbg !11
  %t.2979 = add i64 %t.2978, %t.2962, !dbg !11
  %t.2980 = icmp ult i64 %t.2979, %out_n1, !dbg !11
  %t.2981 = and i1 %t.2970, %t.2975, !dbg !11
  %t.2982 = and i1 %t.2981, %t.2980, !dbg !11
  br i1 %t.2982, label %guard.taken.2983, label %guard.skip.2984, !dbg !11
guard.taken.2983:
  %t.2985 = mul i64 %t.2974, %out_s0, !dbg !11
  %t.2986 = add i64 %out_off, %t.2985, !dbg !11
  %t.2987 = mul i64 %t.2979, %out_s1, !dbg !11
  %t.2988 = add i64 %t.2986, %t.2987, !dbg !11
  %t.2989 = mul i64 %t.2988, 4, !dbg !11
  %t.2990 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.2989, !dbg !11
  %t.2991 = bitcast i8 addrspace(1)* %t.2990 to float addrspace(1)*, !dbg !11
  store float %t.2963, float addrspace(1)* %t.2991, align 4, !dbg !11
  br label %guard.skip.2984, !dbg !11
guard.skip.2984:
  %t.2992 = add i64 %t.2946, 32, !dbg !11
  %t.2993 = lshr i64 %t.2992, 3, !dbg !11
  %t.2994 = and i64 %t.2992, 7, !dbg !11
  %t.2995 = add i64 %t.713, %t.2993, !dbg !11
  %t.2996 = mul i64 %t.2995, 32, !dbg !11
  %t.2997 = mul i64 %t.2994, 4, !dbg !11
  %t.2998 = add i64 %t.2996, %t.2997, !dbg !11
  %t.2999 = lshr i64 %t.2998, 2, !dbg !11
  %t.3000 = and i64 %t.2998, 3, !dbg !11
  %t.3001 = shl i64 %t.2999, 2, !dbg !11
  %t.3002 = add i64 %t.3001, %t.3000, !dbg !11
  %t.3003 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3002, !dbg !11
  %t.3004 = bitcast i8 addrspace(3)* %t.3003 to float addrspace(3)*, !dbg !11
  %t.3005 = add i64 16, %t.2993, !dbg !11
  %t.3006 = add i64 %t.733, %t.2994, !dbg !11
  %t.3007 = load float, float addrspace(3)* %t.3004, align 4, !dbg !11
  %t.3008 = icmp sle i64 %t.714, %t.3005, !dbg !11
  %t.3009 = icmp slt i64 %t.3005, %t.715, !dbg !11
  %t.3010 = icmp sle i64 %t.716, %t.3006, !dbg !11
  %t.3011 = icmp slt i64 %t.3006, %t.717, !dbg !11
  %t.3012 = and i1 %t.3008, %t.3009, !dbg !11
  %t.3013 = and i1 %t.3012, %t.3010, !dbg !11
  %t.3014 = and i1 %t.3013, %t.3011, !dbg !11
  %t.3015 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3016 = zext i32 %t.3015 to i64, !dbg !11
  %t.3017 = mul i64 %t.3016, 128, !dbg !11
  %t.3018 = add i64 %t.3017, %t.3005, !dbg !11
  %t.3019 = icmp ult i64 %t.3018, %out_n0, !dbg !11
  %t.3020 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3021 = zext i32 %t.3020 to i64, !dbg !11
  %t.3022 = mul i64 %t.3021, 128, !dbg !11
  %t.3023 = add i64 %t.3022, %t.3006, !dbg !11
  %t.3024 = icmp ult i64 %t.3023, %out_n1, !dbg !11
  %t.3025 = and i1 %t.3014, %t.3019, !dbg !11
  %t.3026 = and i1 %t.3025, %t.3024, !dbg !11
  br i1 %t.3026, label %guard.taken.3027, label %guard.skip.3028, !dbg !11
guard.taken.3027:
  %t.3029 = mul i64 %t.3018, %out_s0, !dbg !11
  %t.3030 = add i64 %out_off, %t.3029, !dbg !11
  %t.3031 = mul i64 %t.3023, %out_s1, !dbg !11
  %t.3032 = add i64 %t.3030, %t.3031, !dbg !11
  %t.3033 = mul i64 %t.3032, 4, !dbg !11
  %t.3034 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3033, !dbg !11
  %t.3035 = bitcast i8 addrspace(1)* %t.3034 to float addrspace(1)*, !dbg !11
  store float %t.3007, float addrspace(1)* %t.3035, align 4, !dbg !11
  br label %guard.skip.3028, !dbg !11
guard.skip.3028:
  br label %choose.end.2904, !dbg !11
choose.end.2904:
  %t.3036 = add i64 24, 7, !dbg !11
  %t.3037 = add i64 %t.733, 7, !dbg !11
  %t.3038 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3039 = zext i32 %t.3038 to i64, !dbg !11
  %t.3040 = mul i64 %t.3039, 128, !dbg !11
  %t.3041 = add i64 %t.3040, 24, !dbg !11
  %t.3042 = icmp ult i64 %t.3041, %out_n0, !dbg !11
  %t.3043 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3044 = zext i32 %t.3043 to i64, !dbg !11
  %t.3045 = mul i64 %t.3044, 128, !dbg !11
  %t.3046 = add i64 %t.3045, %t.733, !dbg !11
  %t.3047 = icmp ult i64 %t.3046, %out_n1, !dbg !11
  %t.3048 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3049 = zext i32 %t.3048 to i64, !dbg !11
  %t.3050 = mul i64 %t.3049, 128, !dbg !11
  %t.3051 = add i64 %t.3050, %t.3036, !dbg !11
  %t.3052 = icmp ult i64 %t.3051, %out_n0, !dbg !11
  %t.3053 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3054 = zext i32 %t.3053 to i64, !dbg !11
  %t.3055 = mul i64 %t.3054, 128, !dbg !11
  %t.3056 = add i64 %t.3055, %t.3037, !dbg !11
  %t.3057 = icmp ult i64 %t.3056, %out_n1, !dbg !11
  %t.3058 = icmp sle i64 %t.714, 24, !dbg !11
  %t.3059 = icmp slt i64 24, %t.715, !dbg !11
  %t.3060 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.3061 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.3062 = and i1 %t.3058, %t.3059, !dbg !11
  %t.3063 = and i1 %t.3062, %t.3060, !dbg !11
  %t.3064 = and i1 %t.3063, %t.3061, !dbg !11
  %t.3065 = icmp sle i64 %t.714, %t.3036, !dbg !11
  %t.3066 = icmp slt i64 %t.3036, %t.715, !dbg !11
  %t.3067 = icmp sle i64 %t.716, %t.3037, !dbg !11
  %t.3068 = icmp slt i64 %t.3037, %t.717, !dbg !11
  %t.3069 = and i1 %t.3065, %t.3066, !dbg !11
  %t.3070 = and i1 %t.3069, %t.3067, !dbg !11
  %t.3071 = and i1 %t.3070, %t.3068, !dbg !11
  %t.3072 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3073 = and i1 %t.3042, %t.3047, !dbg !11
  %t.3074 = and i1 %t.3073, %t.3052, !dbg !11
  %t.3075 = and i1 %t.3074, %t.3057, !dbg !11
  %t.3076 = and i1 %t.3075, %t.3064, !dbg !11
  %t.3077 = and i1 %t.3076, %t.3071, !dbg !11
  %t.3078 = and i1 %t.3077, %t.3072, !dbg !11
  br i1 %t.3078, label %choose.taken.3079, label %choose.missed.3080, !dbg !11
choose.taken.3079:
  %t.3082 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3083 = zext i32 %t.3082 to i64, !dbg !11
  %t.3084 = mul i64 %t.3083, 128, !dbg !11
  %t.3085 = add i64 %t.3084, 24, !dbg !11
  %t.3086 = icmp ult i64 %t.3085, %out_n0, !dbg !11
  %t.3087 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3088 = zext i32 %t.3087 to i64, !dbg !11
  %t.3089 = mul i64 %t.3088, 128, !dbg !11
  %t.3090 = add i64 %t.3089, %t.733, !dbg !11
  %t.3091 = icmp ult i64 %t.3090, %out_n1, !dbg !11
  %t.3092 = mul i64 %t.3085, %out_s0, !dbg !11
  %t.3093 = add i64 %out_off, %t.3092, !dbg !11
  %t.3094 = mul i64 %t.3090, %out_s1, !dbg !11
  %t.3095 = add i64 %t.3093, %t.3094, !dbg !11
  %t.3096 = mul i64 %t.3095, 4, !dbg !11
  %t.3097 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3096, !dbg !11
  %t.3098 = bitcast i8 addrspace(1)* %t.3097 to float addrspace(1)*, !dbg !11
  %t.3099 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !11
  %t.3100 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3101 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3099, float addrspace(1)* %t.3098, <2 x i64> %t.3100, <2 x i64> %t.3101, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3081, !dbg !11
choose.missed.3080:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3102 = load <64 x float>, <64 x float>* %acc.simd.13.slot, !dbg !11
  %t.3103 = mul i64 %t.713, 32, !dbg !11
  %t.3104 = mul i64 0, 4, !dbg !11
  %t.3105 = add i64 %t.3103, %t.3104, !dbg !11
  %t.3106 = lshr i64 %t.3105, 2, !dbg !11
  %t.3107 = and i64 %t.3105, 3, !dbg !11
  %t.3108 = shl i64 %t.3106, 2, !dbg !11
  %t.3109 = add i64 %t.3108, %t.3107, !dbg !11
  %t.3110 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3109, !dbg !11
  %t.3111 = bitcast i8 addrspace(3)* %t.3110 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3102, float addrspace(3)* %t.3111, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3112 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3113 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3114 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3115 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3116 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3117 = mul i32 %t.3113, %t.3115, !dbg !11
  %t.3118 = mul i32 %t.3114, %t.3115, !dbg !11
  %t.3119 = mul i32 %t.3118, %t.3116, !dbg !11
  %t.3120 = add i32 %t.3112, %t.3117, !dbg !11
  %t.3121 = add i32 %t.3120, %t.3119, !dbg !11
  %t.3122 = zext i32 %t.3121 to i64, !dbg !11
  %t.3123 = and i64 %t.3122, 31, !dbg !11
  %t.3124 = lshr i64 %t.3122, 5, !dbg !11
  %t.3125 = add i64 %t.3123, 0, !dbg !11
  %t.3126 = lshr i64 %t.3125, 3, !dbg !11
  %t.3127 = and i64 %t.3125, 7, !dbg !11
  %t.3128 = add i64 %t.713, %t.3126, !dbg !11
  %t.3129 = mul i64 %t.3128, 32, !dbg !11
  %t.3130 = mul i64 %t.3127, 4, !dbg !11
  %t.3131 = add i64 %t.3129, %t.3130, !dbg !11
  %t.3132 = lshr i64 %t.3131, 2, !dbg !11
  %t.3133 = and i64 %t.3131, 3, !dbg !11
  %t.3134 = shl i64 %t.3132, 2, !dbg !11
  %t.3135 = add i64 %t.3134, %t.3133, !dbg !11
  %t.3136 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3135, !dbg !11
  %t.3137 = bitcast i8 addrspace(3)* %t.3136 to float addrspace(3)*, !dbg !11
  %t.3138 = add i64 24, %t.3126, !dbg !11
  %t.3139 = add i64 %t.733, %t.3127, !dbg !11
  %t.3140 = load float, float addrspace(3)* %t.3137, align 4, !dbg !11
  %t.3141 = icmp sle i64 %t.714, %t.3138, !dbg !11
  %t.3142 = icmp slt i64 %t.3138, %t.715, !dbg !11
  %t.3143 = icmp sle i64 %t.716, %t.3139, !dbg !11
  %t.3144 = icmp slt i64 %t.3139, %t.717, !dbg !11
  %t.3145 = and i1 %t.3141, %t.3142, !dbg !11
  %t.3146 = and i1 %t.3145, %t.3143, !dbg !11
  %t.3147 = and i1 %t.3146, %t.3144, !dbg !11
  %t.3148 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3149 = zext i32 %t.3148 to i64, !dbg !11
  %t.3150 = mul i64 %t.3149, 128, !dbg !11
  %t.3151 = add i64 %t.3150, %t.3138, !dbg !11
  %t.3152 = icmp ult i64 %t.3151, %out_n0, !dbg !11
  %t.3153 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3154 = zext i32 %t.3153 to i64, !dbg !11
  %t.3155 = mul i64 %t.3154, 128, !dbg !11
  %t.3156 = add i64 %t.3155, %t.3139, !dbg !11
  %t.3157 = icmp ult i64 %t.3156, %out_n1, !dbg !11
  %t.3158 = and i1 %t.3147, %t.3152, !dbg !11
  %t.3159 = and i1 %t.3158, %t.3157, !dbg !11
  br i1 %t.3159, label %guard.taken.3160, label %guard.skip.3161, !dbg !11
guard.taken.3160:
  %t.3162 = mul i64 %t.3151, %out_s0, !dbg !11
  %t.3163 = add i64 %out_off, %t.3162, !dbg !11
  %t.3164 = mul i64 %t.3156, %out_s1, !dbg !11
  %t.3165 = add i64 %t.3163, %t.3164, !dbg !11
  %t.3166 = mul i64 %t.3165, 4, !dbg !11
  %t.3167 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3166, !dbg !11
  %t.3168 = bitcast i8 addrspace(1)* %t.3167 to float addrspace(1)*, !dbg !11
  store float %t.3140, float addrspace(1)* %t.3168, align 4, !dbg !11
  br label %guard.skip.3161, !dbg !11
guard.skip.3161:
  %t.3169 = add i64 %t.3123, 32, !dbg !11
  %t.3170 = lshr i64 %t.3169, 3, !dbg !11
  %t.3171 = and i64 %t.3169, 7, !dbg !11
  %t.3172 = add i64 %t.713, %t.3170, !dbg !11
  %t.3173 = mul i64 %t.3172, 32, !dbg !11
  %t.3174 = mul i64 %t.3171, 4, !dbg !11
  %t.3175 = add i64 %t.3173, %t.3174, !dbg !11
  %t.3176 = lshr i64 %t.3175, 2, !dbg !11
  %t.3177 = and i64 %t.3175, 3, !dbg !11
  %t.3178 = shl i64 %t.3176, 2, !dbg !11
  %t.3179 = add i64 %t.3178, %t.3177, !dbg !11
  %t.3180 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3179, !dbg !11
  %t.3181 = bitcast i8 addrspace(3)* %t.3180 to float addrspace(3)*, !dbg !11
  %t.3182 = add i64 24, %t.3170, !dbg !11
  %t.3183 = add i64 %t.733, %t.3171, !dbg !11
  %t.3184 = load float, float addrspace(3)* %t.3181, align 4, !dbg !11
  %t.3185 = icmp sle i64 %t.714, %t.3182, !dbg !11
  %t.3186 = icmp slt i64 %t.3182, %t.715, !dbg !11
  %t.3187 = icmp sle i64 %t.716, %t.3183, !dbg !11
  %t.3188 = icmp slt i64 %t.3183, %t.717, !dbg !11
  %t.3189 = and i1 %t.3185, %t.3186, !dbg !11
  %t.3190 = and i1 %t.3189, %t.3187, !dbg !11
  %t.3191 = and i1 %t.3190, %t.3188, !dbg !11
  %t.3192 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3193 = zext i32 %t.3192 to i64, !dbg !11
  %t.3194 = mul i64 %t.3193, 128, !dbg !11
  %t.3195 = add i64 %t.3194, %t.3182, !dbg !11
  %t.3196 = icmp ult i64 %t.3195, %out_n0, !dbg !11
  %t.3197 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3198 = zext i32 %t.3197 to i64, !dbg !11
  %t.3199 = mul i64 %t.3198, 128, !dbg !11
  %t.3200 = add i64 %t.3199, %t.3183, !dbg !11
  %t.3201 = icmp ult i64 %t.3200, %out_n1, !dbg !11
  %t.3202 = and i1 %t.3191, %t.3196, !dbg !11
  %t.3203 = and i1 %t.3202, %t.3201, !dbg !11
  br i1 %t.3203, label %guard.taken.3204, label %guard.skip.3205, !dbg !11
guard.taken.3204:
  %t.3206 = mul i64 %t.3195, %out_s0, !dbg !11
  %t.3207 = add i64 %out_off, %t.3206, !dbg !11
  %t.3208 = mul i64 %t.3200, %out_s1, !dbg !11
  %t.3209 = add i64 %t.3207, %t.3208, !dbg !11
  %t.3210 = mul i64 %t.3209, 4, !dbg !11
  %t.3211 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3210, !dbg !11
  %t.3212 = bitcast i8 addrspace(1)* %t.3211 to float addrspace(1)*, !dbg !11
  store float %t.3184, float addrspace(1)* %t.3212, align 4, !dbg !11
  br label %guard.skip.3205, !dbg !11
guard.skip.3205:
  br label %choose.end.3081, !dbg !11
choose.end.3081:
  %t.3213 = add i64 16, 7, !dbg !11
  %t.3214 = add i64 %t.734, 7, !dbg !11
  %t.3215 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3216 = zext i32 %t.3215 to i64, !dbg !11
  %t.3217 = mul i64 %t.3216, 128, !dbg !11
  %t.3218 = add i64 %t.3217, 16, !dbg !11
  %t.3219 = icmp ult i64 %t.3218, %out_n0, !dbg !11
  %t.3220 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3221 = zext i32 %t.3220 to i64, !dbg !11
  %t.3222 = mul i64 %t.3221, 128, !dbg !11
  %t.3223 = add i64 %t.3222, %t.734, !dbg !11
  %t.3224 = icmp ult i64 %t.3223, %out_n1, !dbg !11
  %t.3225 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3226 = zext i32 %t.3225 to i64, !dbg !11
  %t.3227 = mul i64 %t.3226, 128, !dbg !11
  %t.3228 = add i64 %t.3227, %t.3213, !dbg !11
  %t.3229 = icmp ult i64 %t.3228, %out_n0, !dbg !11
  %t.3230 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3231 = zext i32 %t.3230 to i64, !dbg !11
  %t.3232 = mul i64 %t.3231, 128, !dbg !11
  %t.3233 = add i64 %t.3232, %t.3214, !dbg !11
  %t.3234 = icmp ult i64 %t.3233, %out_n1, !dbg !11
  %t.3235 = icmp sle i64 %t.714, 16, !dbg !11
  %t.3236 = icmp slt i64 16, %t.715, !dbg !11
  %t.3237 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.3238 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.3239 = and i1 %t.3235, %t.3236, !dbg !11
  %t.3240 = and i1 %t.3239, %t.3237, !dbg !11
  %t.3241 = and i1 %t.3240, %t.3238, !dbg !11
  %t.3242 = icmp sle i64 %t.714, %t.3213, !dbg !11
  %t.3243 = icmp slt i64 %t.3213, %t.715, !dbg !11
  %t.3244 = icmp sle i64 %t.716, %t.3214, !dbg !11
  %t.3245 = icmp slt i64 %t.3214, %t.717, !dbg !11
  %t.3246 = and i1 %t.3242, %t.3243, !dbg !11
  %t.3247 = and i1 %t.3246, %t.3244, !dbg !11
  %t.3248 = and i1 %t.3247, %t.3245, !dbg !11
  %t.3249 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3250 = and i1 %t.3219, %t.3224, !dbg !11
  %t.3251 = and i1 %t.3250, %t.3229, !dbg !11
  %t.3252 = and i1 %t.3251, %t.3234, !dbg !11
  %t.3253 = and i1 %t.3252, %t.3241, !dbg !11
  %t.3254 = and i1 %t.3253, %t.3248, !dbg !11
  %t.3255 = and i1 %t.3254, %t.3249, !dbg !11
  br i1 %t.3255, label %choose.taken.3256, label %choose.missed.3257, !dbg !11
choose.taken.3256:
  %t.3259 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3260 = zext i32 %t.3259 to i64, !dbg !11
  %t.3261 = mul i64 %t.3260, 128, !dbg !11
  %t.3262 = add i64 %t.3261, 16, !dbg !11
  %t.3263 = icmp ult i64 %t.3262, %out_n0, !dbg !11
  %t.3264 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3265 = zext i32 %t.3264 to i64, !dbg !11
  %t.3266 = mul i64 %t.3265, 128, !dbg !11
  %t.3267 = add i64 %t.3266, %t.734, !dbg !11
  %t.3268 = icmp ult i64 %t.3267, %out_n1, !dbg !11
  %t.3269 = mul i64 %t.3262, %out_s0, !dbg !11
  %t.3270 = add i64 %out_off, %t.3269, !dbg !11
  %t.3271 = mul i64 %t.3267, %out_s1, !dbg !11
  %t.3272 = add i64 %t.3270, %t.3271, !dbg !11
  %t.3273 = mul i64 %t.3272, 4, !dbg !11
  %t.3274 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3273, !dbg !11
  %t.3275 = bitcast i8 addrspace(1)* %t.3274 to float addrspace(1)*, !dbg !11
  %t.3276 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !11
  %t.3277 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3278 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3276, float addrspace(1)* %t.3275, <2 x i64> %t.3277, <2 x i64> %t.3278, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3258, !dbg !11
choose.missed.3257:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3279 = load <64 x float>, <64 x float>* %acc.simd.14.slot, !dbg !11
  %t.3280 = mul i64 %t.713, 32, !dbg !11
  %t.3281 = mul i64 0, 4, !dbg !11
  %t.3282 = add i64 %t.3280, %t.3281, !dbg !11
  %t.3283 = lshr i64 %t.3282, 2, !dbg !11
  %t.3284 = and i64 %t.3282, 3, !dbg !11
  %t.3285 = shl i64 %t.3283, 2, !dbg !11
  %t.3286 = add i64 %t.3285, %t.3284, !dbg !11
  %t.3287 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3286, !dbg !11
  %t.3288 = bitcast i8 addrspace(3)* %t.3287 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3279, float addrspace(3)* %t.3288, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3289 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3290 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3291 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3292 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3293 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3294 = mul i32 %t.3290, %t.3292, !dbg !11
  %t.3295 = mul i32 %t.3291, %t.3292, !dbg !11
  %t.3296 = mul i32 %t.3295, %t.3293, !dbg !11
  %t.3297 = add i32 %t.3289, %t.3294, !dbg !11
  %t.3298 = add i32 %t.3297, %t.3296, !dbg !11
  %t.3299 = zext i32 %t.3298 to i64, !dbg !11
  %t.3300 = and i64 %t.3299, 31, !dbg !11
  %t.3301 = lshr i64 %t.3299, 5, !dbg !11
  %t.3302 = add i64 %t.3300, 0, !dbg !11
  %t.3303 = lshr i64 %t.3302, 3, !dbg !11
  %t.3304 = and i64 %t.3302, 7, !dbg !11
  %t.3305 = add i64 %t.713, %t.3303, !dbg !11
  %t.3306 = mul i64 %t.3305, 32, !dbg !11
  %t.3307 = mul i64 %t.3304, 4, !dbg !11
  %t.3308 = add i64 %t.3306, %t.3307, !dbg !11
  %t.3309 = lshr i64 %t.3308, 2, !dbg !11
  %t.3310 = and i64 %t.3308, 3, !dbg !11
  %t.3311 = shl i64 %t.3309, 2, !dbg !11
  %t.3312 = add i64 %t.3311, %t.3310, !dbg !11
  %t.3313 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3312, !dbg !11
  %t.3314 = bitcast i8 addrspace(3)* %t.3313 to float addrspace(3)*, !dbg !11
  %t.3315 = add i64 16, %t.3303, !dbg !11
  %t.3316 = add i64 %t.734, %t.3304, !dbg !11
  %t.3317 = load float, float addrspace(3)* %t.3314, align 4, !dbg !11
  %t.3318 = icmp sle i64 %t.714, %t.3315, !dbg !11
  %t.3319 = icmp slt i64 %t.3315, %t.715, !dbg !11
  %t.3320 = icmp sle i64 %t.716, %t.3316, !dbg !11
  %t.3321 = icmp slt i64 %t.3316, %t.717, !dbg !11
  %t.3322 = and i1 %t.3318, %t.3319, !dbg !11
  %t.3323 = and i1 %t.3322, %t.3320, !dbg !11
  %t.3324 = and i1 %t.3323, %t.3321, !dbg !11
  %t.3325 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3326 = zext i32 %t.3325 to i64, !dbg !11
  %t.3327 = mul i64 %t.3326, 128, !dbg !11
  %t.3328 = add i64 %t.3327, %t.3315, !dbg !11
  %t.3329 = icmp ult i64 %t.3328, %out_n0, !dbg !11
  %t.3330 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3331 = zext i32 %t.3330 to i64, !dbg !11
  %t.3332 = mul i64 %t.3331, 128, !dbg !11
  %t.3333 = add i64 %t.3332, %t.3316, !dbg !11
  %t.3334 = icmp ult i64 %t.3333, %out_n1, !dbg !11
  %t.3335 = and i1 %t.3324, %t.3329, !dbg !11
  %t.3336 = and i1 %t.3335, %t.3334, !dbg !11
  br i1 %t.3336, label %guard.taken.3337, label %guard.skip.3338, !dbg !11
guard.taken.3337:
  %t.3339 = mul i64 %t.3328, %out_s0, !dbg !11
  %t.3340 = add i64 %out_off, %t.3339, !dbg !11
  %t.3341 = mul i64 %t.3333, %out_s1, !dbg !11
  %t.3342 = add i64 %t.3340, %t.3341, !dbg !11
  %t.3343 = mul i64 %t.3342, 4, !dbg !11
  %t.3344 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3343, !dbg !11
  %t.3345 = bitcast i8 addrspace(1)* %t.3344 to float addrspace(1)*, !dbg !11
  store float %t.3317, float addrspace(1)* %t.3345, align 4, !dbg !11
  br label %guard.skip.3338, !dbg !11
guard.skip.3338:
  %t.3346 = add i64 %t.3300, 32, !dbg !11
  %t.3347 = lshr i64 %t.3346, 3, !dbg !11
  %t.3348 = and i64 %t.3346, 7, !dbg !11
  %t.3349 = add i64 %t.713, %t.3347, !dbg !11
  %t.3350 = mul i64 %t.3349, 32, !dbg !11
  %t.3351 = mul i64 %t.3348, 4, !dbg !11
  %t.3352 = add i64 %t.3350, %t.3351, !dbg !11
  %t.3353 = lshr i64 %t.3352, 2, !dbg !11
  %t.3354 = and i64 %t.3352, 3, !dbg !11
  %t.3355 = shl i64 %t.3353, 2, !dbg !11
  %t.3356 = add i64 %t.3355, %t.3354, !dbg !11
  %t.3357 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3356, !dbg !11
  %t.3358 = bitcast i8 addrspace(3)* %t.3357 to float addrspace(3)*, !dbg !11
  %t.3359 = add i64 16, %t.3347, !dbg !11
  %t.3360 = add i64 %t.734, %t.3348, !dbg !11
  %t.3361 = load float, float addrspace(3)* %t.3358, align 4, !dbg !11
  %t.3362 = icmp sle i64 %t.714, %t.3359, !dbg !11
  %t.3363 = icmp slt i64 %t.3359, %t.715, !dbg !11
  %t.3364 = icmp sle i64 %t.716, %t.3360, !dbg !11
  %t.3365 = icmp slt i64 %t.3360, %t.717, !dbg !11
  %t.3366 = and i1 %t.3362, %t.3363, !dbg !11
  %t.3367 = and i1 %t.3366, %t.3364, !dbg !11
  %t.3368 = and i1 %t.3367, %t.3365, !dbg !11
  %t.3369 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3370 = zext i32 %t.3369 to i64, !dbg !11
  %t.3371 = mul i64 %t.3370, 128, !dbg !11
  %t.3372 = add i64 %t.3371, %t.3359, !dbg !11
  %t.3373 = icmp ult i64 %t.3372, %out_n0, !dbg !11
  %t.3374 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3375 = zext i32 %t.3374 to i64, !dbg !11
  %t.3376 = mul i64 %t.3375, 128, !dbg !11
  %t.3377 = add i64 %t.3376, %t.3360, !dbg !11
  %t.3378 = icmp ult i64 %t.3377, %out_n1, !dbg !11
  %t.3379 = and i1 %t.3368, %t.3373, !dbg !11
  %t.3380 = and i1 %t.3379, %t.3378, !dbg !11
  br i1 %t.3380, label %guard.taken.3381, label %guard.skip.3382, !dbg !11
guard.taken.3381:
  %t.3383 = mul i64 %t.3372, %out_s0, !dbg !11
  %t.3384 = add i64 %out_off, %t.3383, !dbg !11
  %t.3385 = mul i64 %t.3377, %out_s1, !dbg !11
  %t.3386 = add i64 %t.3384, %t.3385, !dbg !11
  %t.3387 = mul i64 %t.3386, 4, !dbg !11
  %t.3388 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3387, !dbg !11
  %t.3389 = bitcast i8 addrspace(1)* %t.3388 to float addrspace(1)*, !dbg !11
  store float %t.3361, float addrspace(1)* %t.3389, align 4, !dbg !11
  br label %guard.skip.3382, !dbg !11
guard.skip.3382:
  br label %choose.end.3258, !dbg !11
choose.end.3258:
  %t.3390 = add i64 24, 7, !dbg !11
  %t.3391 = add i64 %t.734, 7, !dbg !11
  %t.3392 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3393 = zext i32 %t.3392 to i64, !dbg !11
  %t.3394 = mul i64 %t.3393, 128, !dbg !11
  %t.3395 = add i64 %t.3394, 24, !dbg !11
  %t.3396 = icmp ult i64 %t.3395, %out_n0, !dbg !11
  %t.3397 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3398 = zext i32 %t.3397 to i64, !dbg !11
  %t.3399 = mul i64 %t.3398, 128, !dbg !11
  %t.3400 = add i64 %t.3399, %t.734, !dbg !11
  %t.3401 = icmp ult i64 %t.3400, %out_n1, !dbg !11
  %t.3402 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3403 = zext i32 %t.3402 to i64, !dbg !11
  %t.3404 = mul i64 %t.3403, 128, !dbg !11
  %t.3405 = add i64 %t.3404, %t.3390, !dbg !11
  %t.3406 = icmp ult i64 %t.3405, %out_n0, !dbg !11
  %t.3407 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3408 = zext i32 %t.3407 to i64, !dbg !11
  %t.3409 = mul i64 %t.3408, 128, !dbg !11
  %t.3410 = add i64 %t.3409, %t.3391, !dbg !11
  %t.3411 = icmp ult i64 %t.3410, %out_n1, !dbg !11
  %t.3412 = icmp sle i64 %t.714, 24, !dbg !11
  %t.3413 = icmp slt i64 24, %t.715, !dbg !11
  %t.3414 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.3415 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.3416 = and i1 %t.3412, %t.3413, !dbg !11
  %t.3417 = and i1 %t.3416, %t.3414, !dbg !11
  %t.3418 = and i1 %t.3417, %t.3415, !dbg !11
  %t.3419 = icmp sle i64 %t.714, %t.3390, !dbg !11
  %t.3420 = icmp slt i64 %t.3390, %t.715, !dbg !11
  %t.3421 = icmp sle i64 %t.716, %t.3391, !dbg !11
  %t.3422 = icmp slt i64 %t.3391, %t.717, !dbg !11
  %t.3423 = and i1 %t.3419, %t.3420, !dbg !11
  %t.3424 = and i1 %t.3423, %t.3421, !dbg !11
  %t.3425 = and i1 %t.3424, %t.3422, !dbg !11
  %t.3426 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3427 = and i1 %t.3396, %t.3401, !dbg !11
  %t.3428 = and i1 %t.3427, %t.3406, !dbg !11
  %t.3429 = and i1 %t.3428, %t.3411, !dbg !11
  %t.3430 = and i1 %t.3429, %t.3418, !dbg !11
  %t.3431 = and i1 %t.3430, %t.3425, !dbg !11
  %t.3432 = and i1 %t.3431, %t.3426, !dbg !11
  br i1 %t.3432, label %choose.taken.3433, label %choose.missed.3434, !dbg !11
choose.taken.3433:
  %t.3436 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3437 = zext i32 %t.3436 to i64, !dbg !11
  %t.3438 = mul i64 %t.3437, 128, !dbg !11
  %t.3439 = add i64 %t.3438, 24, !dbg !11
  %t.3440 = icmp ult i64 %t.3439, %out_n0, !dbg !11
  %t.3441 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3442 = zext i32 %t.3441 to i64, !dbg !11
  %t.3443 = mul i64 %t.3442, 128, !dbg !11
  %t.3444 = add i64 %t.3443, %t.734, !dbg !11
  %t.3445 = icmp ult i64 %t.3444, %out_n1, !dbg !11
  %t.3446 = mul i64 %t.3439, %out_s0, !dbg !11
  %t.3447 = add i64 %out_off, %t.3446, !dbg !11
  %t.3448 = mul i64 %t.3444, %out_s1, !dbg !11
  %t.3449 = add i64 %t.3447, %t.3448, !dbg !11
  %t.3450 = mul i64 %t.3449, 4, !dbg !11
  %t.3451 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3450, !dbg !11
  %t.3452 = bitcast i8 addrspace(1)* %t.3451 to float addrspace(1)*, !dbg !11
  %t.3453 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !11
  %t.3454 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3455 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3453, float addrspace(1)* %t.3452, <2 x i64> %t.3454, <2 x i64> %t.3455, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3435, !dbg !11
choose.missed.3434:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3456 = load <64 x float>, <64 x float>* %acc.simd.15.slot, !dbg !11
  %t.3457 = mul i64 %t.713, 32, !dbg !11
  %t.3458 = mul i64 0, 4, !dbg !11
  %t.3459 = add i64 %t.3457, %t.3458, !dbg !11
  %t.3460 = lshr i64 %t.3459, 2, !dbg !11
  %t.3461 = and i64 %t.3459, 3, !dbg !11
  %t.3462 = shl i64 %t.3460, 2, !dbg !11
  %t.3463 = add i64 %t.3462, %t.3461, !dbg !11
  %t.3464 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3463, !dbg !11
  %t.3465 = bitcast i8 addrspace(3)* %t.3464 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3456, float addrspace(3)* %t.3465, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3466 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3467 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3468 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3469 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3470 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3471 = mul i32 %t.3467, %t.3469, !dbg !11
  %t.3472 = mul i32 %t.3468, %t.3469, !dbg !11
  %t.3473 = mul i32 %t.3472, %t.3470, !dbg !11
  %t.3474 = add i32 %t.3466, %t.3471, !dbg !11
  %t.3475 = add i32 %t.3474, %t.3473, !dbg !11
  %t.3476 = zext i32 %t.3475 to i64, !dbg !11
  %t.3477 = and i64 %t.3476, 31, !dbg !11
  %t.3478 = lshr i64 %t.3476, 5, !dbg !11
  %t.3479 = add i64 %t.3477, 0, !dbg !11
  %t.3480 = lshr i64 %t.3479, 3, !dbg !11
  %t.3481 = and i64 %t.3479, 7, !dbg !11
  %t.3482 = add i64 %t.713, %t.3480, !dbg !11
  %t.3483 = mul i64 %t.3482, 32, !dbg !11
  %t.3484 = mul i64 %t.3481, 4, !dbg !11
  %t.3485 = add i64 %t.3483, %t.3484, !dbg !11
  %t.3486 = lshr i64 %t.3485, 2, !dbg !11
  %t.3487 = and i64 %t.3485, 3, !dbg !11
  %t.3488 = shl i64 %t.3486, 2, !dbg !11
  %t.3489 = add i64 %t.3488, %t.3487, !dbg !11
  %t.3490 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3489, !dbg !11
  %t.3491 = bitcast i8 addrspace(3)* %t.3490 to float addrspace(3)*, !dbg !11
  %t.3492 = add i64 24, %t.3480, !dbg !11
  %t.3493 = add i64 %t.734, %t.3481, !dbg !11
  %t.3494 = load float, float addrspace(3)* %t.3491, align 4, !dbg !11
  %t.3495 = icmp sle i64 %t.714, %t.3492, !dbg !11
  %t.3496 = icmp slt i64 %t.3492, %t.715, !dbg !11
  %t.3497 = icmp sle i64 %t.716, %t.3493, !dbg !11
  %t.3498 = icmp slt i64 %t.3493, %t.717, !dbg !11
  %t.3499 = and i1 %t.3495, %t.3496, !dbg !11
  %t.3500 = and i1 %t.3499, %t.3497, !dbg !11
  %t.3501 = and i1 %t.3500, %t.3498, !dbg !11
  %t.3502 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3503 = zext i32 %t.3502 to i64, !dbg !11
  %t.3504 = mul i64 %t.3503, 128, !dbg !11
  %t.3505 = add i64 %t.3504, %t.3492, !dbg !11
  %t.3506 = icmp ult i64 %t.3505, %out_n0, !dbg !11
  %t.3507 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3508 = zext i32 %t.3507 to i64, !dbg !11
  %t.3509 = mul i64 %t.3508, 128, !dbg !11
  %t.3510 = add i64 %t.3509, %t.3493, !dbg !11
  %t.3511 = icmp ult i64 %t.3510, %out_n1, !dbg !11
  %t.3512 = and i1 %t.3501, %t.3506, !dbg !11
  %t.3513 = and i1 %t.3512, %t.3511, !dbg !11
  br i1 %t.3513, label %guard.taken.3514, label %guard.skip.3515, !dbg !11
guard.taken.3514:
  %t.3516 = mul i64 %t.3505, %out_s0, !dbg !11
  %t.3517 = add i64 %out_off, %t.3516, !dbg !11
  %t.3518 = mul i64 %t.3510, %out_s1, !dbg !11
  %t.3519 = add i64 %t.3517, %t.3518, !dbg !11
  %t.3520 = mul i64 %t.3519, 4, !dbg !11
  %t.3521 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3520, !dbg !11
  %t.3522 = bitcast i8 addrspace(1)* %t.3521 to float addrspace(1)*, !dbg !11
  store float %t.3494, float addrspace(1)* %t.3522, align 4, !dbg !11
  br label %guard.skip.3515, !dbg !11
guard.skip.3515:
  %t.3523 = add i64 %t.3477, 32, !dbg !11
  %t.3524 = lshr i64 %t.3523, 3, !dbg !11
  %t.3525 = and i64 %t.3523, 7, !dbg !11
  %t.3526 = add i64 %t.713, %t.3524, !dbg !11
  %t.3527 = mul i64 %t.3526, 32, !dbg !11
  %t.3528 = mul i64 %t.3525, 4, !dbg !11
  %t.3529 = add i64 %t.3527, %t.3528, !dbg !11
  %t.3530 = lshr i64 %t.3529, 2, !dbg !11
  %t.3531 = and i64 %t.3529, 3, !dbg !11
  %t.3532 = shl i64 %t.3530, 2, !dbg !11
  %t.3533 = add i64 %t.3532, %t.3531, !dbg !11
  %t.3534 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3533, !dbg !11
  %t.3535 = bitcast i8 addrspace(3)* %t.3534 to float addrspace(3)*, !dbg !11
  %t.3536 = add i64 24, %t.3524, !dbg !11
  %t.3537 = add i64 %t.734, %t.3525, !dbg !11
  %t.3538 = load float, float addrspace(3)* %t.3535, align 4, !dbg !11
  %t.3539 = icmp sle i64 %t.714, %t.3536, !dbg !11
  %t.3540 = icmp slt i64 %t.3536, %t.715, !dbg !11
  %t.3541 = icmp sle i64 %t.716, %t.3537, !dbg !11
  %t.3542 = icmp slt i64 %t.3537, %t.717, !dbg !11
  %t.3543 = and i1 %t.3539, %t.3540, !dbg !11
  %t.3544 = and i1 %t.3543, %t.3541, !dbg !11
  %t.3545 = and i1 %t.3544, %t.3542, !dbg !11
  %t.3546 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3547 = zext i32 %t.3546 to i64, !dbg !11
  %t.3548 = mul i64 %t.3547, 128, !dbg !11
  %t.3549 = add i64 %t.3548, %t.3536, !dbg !11
  %t.3550 = icmp ult i64 %t.3549, %out_n0, !dbg !11
  %t.3551 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3552 = zext i32 %t.3551 to i64, !dbg !11
  %t.3553 = mul i64 %t.3552, 128, !dbg !11
  %t.3554 = add i64 %t.3553, %t.3537, !dbg !11
  %t.3555 = icmp ult i64 %t.3554, %out_n1, !dbg !11
  %t.3556 = and i1 %t.3545, %t.3550, !dbg !11
  %t.3557 = and i1 %t.3556, %t.3555, !dbg !11
  br i1 %t.3557, label %guard.taken.3558, label %guard.skip.3559, !dbg !11
guard.taken.3558:
  %t.3560 = mul i64 %t.3549, %out_s0, !dbg !11
  %t.3561 = add i64 %out_off, %t.3560, !dbg !11
  %t.3562 = mul i64 %t.3554, %out_s1, !dbg !11
  %t.3563 = add i64 %t.3561, %t.3562, !dbg !11
  %t.3564 = mul i64 %t.3563, 4, !dbg !11
  %t.3565 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3564, !dbg !11
  %t.3566 = bitcast i8 addrspace(1)* %t.3565 to float addrspace(1)*, !dbg !11
  store float %t.3538, float addrspace(1)* %t.3566, align 4, !dbg !11
  br label %guard.skip.3559, !dbg !11
guard.skip.3559:
  br label %choose.end.3435, !dbg !11
choose.end.3435:
  %t.3567 = add i64 32, 7, !dbg !11
  %t.3568 = add i64 %t.731, 7, !dbg !11
  %t.3569 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3570 = zext i32 %t.3569 to i64, !dbg !11
  %t.3571 = mul i64 %t.3570, 128, !dbg !11
  %t.3572 = add i64 %t.3571, 32, !dbg !11
  %t.3573 = icmp ult i64 %t.3572, %out_n0, !dbg !11
  %t.3574 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3575 = zext i32 %t.3574 to i64, !dbg !11
  %t.3576 = mul i64 %t.3575, 128, !dbg !11
  %t.3577 = add i64 %t.3576, %t.731, !dbg !11
  %t.3578 = icmp ult i64 %t.3577, %out_n1, !dbg !11
  %t.3579 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3580 = zext i32 %t.3579 to i64, !dbg !11
  %t.3581 = mul i64 %t.3580, 128, !dbg !11
  %t.3582 = add i64 %t.3581, %t.3567, !dbg !11
  %t.3583 = icmp ult i64 %t.3582, %out_n0, !dbg !11
  %t.3584 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3585 = zext i32 %t.3584 to i64, !dbg !11
  %t.3586 = mul i64 %t.3585, 128, !dbg !11
  %t.3587 = add i64 %t.3586, %t.3568, !dbg !11
  %t.3588 = icmp ult i64 %t.3587, %out_n1, !dbg !11
  %t.3589 = icmp sle i64 %t.714, 32, !dbg !11
  %t.3590 = icmp slt i64 32, %t.715, !dbg !11
  %t.3591 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.3592 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.3593 = and i1 %t.3589, %t.3590, !dbg !11
  %t.3594 = and i1 %t.3593, %t.3591, !dbg !11
  %t.3595 = and i1 %t.3594, %t.3592, !dbg !11
  %t.3596 = icmp sle i64 %t.714, %t.3567, !dbg !11
  %t.3597 = icmp slt i64 %t.3567, %t.715, !dbg !11
  %t.3598 = icmp sle i64 %t.716, %t.3568, !dbg !11
  %t.3599 = icmp slt i64 %t.3568, %t.717, !dbg !11
  %t.3600 = and i1 %t.3596, %t.3597, !dbg !11
  %t.3601 = and i1 %t.3600, %t.3598, !dbg !11
  %t.3602 = and i1 %t.3601, %t.3599, !dbg !11
  %t.3603 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3604 = and i1 %t.3573, %t.3578, !dbg !11
  %t.3605 = and i1 %t.3604, %t.3583, !dbg !11
  %t.3606 = and i1 %t.3605, %t.3588, !dbg !11
  %t.3607 = and i1 %t.3606, %t.3595, !dbg !11
  %t.3608 = and i1 %t.3607, %t.3602, !dbg !11
  %t.3609 = and i1 %t.3608, %t.3603, !dbg !11
  br i1 %t.3609, label %choose.taken.3610, label %choose.missed.3611, !dbg !11
choose.taken.3610:
  %t.3613 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3614 = zext i32 %t.3613 to i64, !dbg !11
  %t.3615 = mul i64 %t.3614, 128, !dbg !11
  %t.3616 = add i64 %t.3615, 32, !dbg !11
  %t.3617 = icmp ult i64 %t.3616, %out_n0, !dbg !11
  %t.3618 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3619 = zext i32 %t.3618 to i64, !dbg !11
  %t.3620 = mul i64 %t.3619, 128, !dbg !11
  %t.3621 = add i64 %t.3620, %t.731, !dbg !11
  %t.3622 = icmp ult i64 %t.3621, %out_n1, !dbg !11
  %t.3623 = mul i64 %t.3616, %out_s0, !dbg !11
  %t.3624 = add i64 %out_off, %t.3623, !dbg !11
  %t.3625 = mul i64 %t.3621, %out_s1, !dbg !11
  %t.3626 = add i64 %t.3624, %t.3625, !dbg !11
  %t.3627 = mul i64 %t.3626, 4, !dbg !11
  %t.3628 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3627, !dbg !11
  %t.3629 = bitcast i8 addrspace(1)* %t.3628 to float addrspace(1)*, !dbg !11
  %t.3630 = load <64 x float>, <64 x float>* %acc.simd.16.slot, !dbg !11
  %t.3631 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3632 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3630, float addrspace(1)* %t.3629, <2 x i64> %t.3631, <2 x i64> %t.3632, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3612, !dbg !11
choose.missed.3611:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3633 = load <64 x float>, <64 x float>* %acc.simd.16.slot, !dbg !11
  %t.3634 = mul i64 %t.713, 32, !dbg !11
  %t.3635 = mul i64 0, 4, !dbg !11
  %t.3636 = add i64 %t.3634, %t.3635, !dbg !11
  %t.3637 = lshr i64 %t.3636, 2, !dbg !11
  %t.3638 = and i64 %t.3636, 3, !dbg !11
  %t.3639 = shl i64 %t.3637, 2, !dbg !11
  %t.3640 = add i64 %t.3639, %t.3638, !dbg !11
  %t.3641 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3640, !dbg !11
  %t.3642 = bitcast i8 addrspace(3)* %t.3641 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3633, float addrspace(3)* %t.3642, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3643 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3644 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3645 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3646 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3647 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3648 = mul i32 %t.3644, %t.3646, !dbg !11
  %t.3649 = mul i32 %t.3645, %t.3646, !dbg !11
  %t.3650 = mul i32 %t.3649, %t.3647, !dbg !11
  %t.3651 = add i32 %t.3643, %t.3648, !dbg !11
  %t.3652 = add i32 %t.3651, %t.3650, !dbg !11
  %t.3653 = zext i32 %t.3652 to i64, !dbg !11
  %t.3654 = and i64 %t.3653, 31, !dbg !11
  %t.3655 = lshr i64 %t.3653, 5, !dbg !11
  %t.3656 = add i64 %t.3654, 0, !dbg !11
  %t.3657 = lshr i64 %t.3656, 3, !dbg !11
  %t.3658 = and i64 %t.3656, 7, !dbg !11
  %t.3659 = add i64 %t.713, %t.3657, !dbg !11
  %t.3660 = mul i64 %t.3659, 32, !dbg !11
  %t.3661 = mul i64 %t.3658, 4, !dbg !11
  %t.3662 = add i64 %t.3660, %t.3661, !dbg !11
  %t.3663 = lshr i64 %t.3662, 2, !dbg !11
  %t.3664 = and i64 %t.3662, 3, !dbg !11
  %t.3665 = shl i64 %t.3663, 2, !dbg !11
  %t.3666 = add i64 %t.3665, %t.3664, !dbg !11
  %t.3667 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3666, !dbg !11
  %t.3668 = bitcast i8 addrspace(3)* %t.3667 to float addrspace(3)*, !dbg !11
  %t.3669 = add i64 32, %t.3657, !dbg !11
  %t.3670 = add i64 %t.731, %t.3658, !dbg !11
  %t.3671 = load float, float addrspace(3)* %t.3668, align 4, !dbg !11
  %t.3672 = icmp sle i64 %t.714, %t.3669, !dbg !11
  %t.3673 = icmp slt i64 %t.3669, %t.715, !dbg !11
  %t.3674 = icmp sle i64 %t.716, %t.3670, !dbg !11
  %t.3675 = icmp slt i64 %t.3670, %t.717, !dbg !11
  %t.3676 = and i1 %t.3672, %t.3673, !dbg !11
  %t.3677 = and i1 %t.3676, %t.3674, !dbg !11
  %t.3678 = and i1 %t.3677, %t.3675, !dbg !11
  %t.3679 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3680 = zext i32 %t.3679 to i64, !dbg !11
  %t.3681 = mul i64 %t.3680, 128, !dbg !11
  %t.3682 = add i64 %t.3681, %t.3669, !dbg !11
  %t.3683 = icmp ult i64 %t.3682, %out_n0, !dbg !11
  %t.3684 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3685 = zext i32 %t.3684 to i64, !dbg !11
  %t.3686 = mul i64 %t.3685, 128, !dbg !11
  %t.3687 = add i64 %t.3686, %t.3670, !dbg !11
  %t.3688 = icmp ult i64 %t.3687, %out_n1, !dbg !11
  %t.3689 = and i1 %t.3678, %t.3683, !dbg !11
  %t.3690 = and i1 %t.3689, %t.3688, !dbg !11
  br i1 %t.3690, label %guard.taken.3691, label %guard.skip.3692, !dbg !11
guard.taken.3691:
  %t.3693 = mul i64 %t.3682, %out_s0, !dbg !11
  %t.3694 = add i64 %out_off, %t.3693, !dbg !11
  %t.3695 = mul i64 %t.3687, %out_s1, !dbg !11
  %t.3696 = add i64 %t.3694, %t.3695, !dbg !11
  %t.3697 = mul i64 %t.3696, 4, !dbg !11
  %t.3698 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3697, !dbg !11
  %t.3699 = bitcast i8 addrspace(1)* %t.3698 to float addrspace(1)*, !dbg !11
  store float %t.3671, float addrspace(1)* %t.3699, align 4, !dbg !11
  br label %guard.skip.3692, !dbg !11
guard.skip.3692:
  %t.3700 = add i64 %t.3654, 32, !dbg !11
  %t.3701 = lshr i64 %t.3700, 3, !dbg !11
  %t.3702 = and i64 %t.3700, 7, !dbg !11
  %t.3703 = add i64 %t.713, %t.3701, !dbg !11
  %t.3704 = mul i64 %t.3703, 32, !dbg !11
  %t.3705 = mul i64 %t.3702, 4, !dbg !11
  %t.3706 = add i64 %t.3704, %t.3705, !dbg !11
  %t.3707 = lshr i64 %t.3706, 2, !dbg !11
  %t.3708 = and i64 %t.3706, 3, !dbg !11
  %t.3709 = shl i64 %t.3707, 2, !dbg !11
  %t.3710 = add i64 %t.3709, %t.3708, !dbg !11
  %t.3711 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3710, !dbg !11
  %t.3712 = bitcast i8 addrspace(3)* %t.3711 to float addrspace(3)*, !dbg !11
  %t.3713 = add i64 32, %t.3701, !dbg !11
  %t.3714 = add i64 %t.731, %t.3702, !dbg !11
  %t.3715 = load float, float addrspace(3)* %t.3712, align 4, !dbg !11
  %t.3716 = icmp sle i64 %t.714, %t.3713, !dbg !11
  %t.3717 = icmp slt i64 %t.3713, %t.715, !dbg !11
  %t.3718 = icmp sle i64 %t.716, %t.3714, !dbg !11
  %t.3719 = icmp slt i64 %t.3714, %t.717, !dbg !11
  %t.3720 = and i1 %t.3716, %t.3717, !dbg !11
  %t.3721 = and i1 %t.3720, %t.3718, !dbg !11
  %t.3722 = and i1 %t.3721, %t.3719, !dbg !11
  %t.3723 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3724 = zext i32 %t.3723 to i64, !dbg !11
  %t.3725 = mul i64 %t.3724, 128, !dbg !11
  %t.3726 = add i64 %t.3725, %t.3713, !dbg !11
  %t.3727 = icmp ult i64 %t.3726, %out_n0, !dbg !11
  %t.3728 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3729 = zext i32 %t.3728 to i64, !dbg !11
  %t.3730 = mul i64 %t.3729, 128, !dbg !11
  %t.3731 = add i64 %t.3730, %t.3714, !dbg !11
  %t.3732 = icmp ult i64 %t.3731, %out_n1, !dbg !11
  %t.3733 = and i1 %t.3722, %t.3727, !dbg !11
  %t.3734 = and i1 %t.3733, %t.3732, !dbg !11
  br i1 %t.3734, label %guard.taken.3735, label %guard.skip.3736, !dbg !11
guard.taken.3735:
  %t.3737 = mul i64 %t.3726, %out_s0, !dbg !11
  %t.3738 = add i64 %out_off, %t.3737, !dbg !11
  %t.3739 = mul i64 %t.3731, %out_s1, !dbg !11
  %t.3740 = add i64 %t.3738, %t.3739, !dbg !11
  %t.3741 = mul i64 %t.3740, 4, !dbg !11
  %t.3742 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3741, !dbg !11
  %t.3743 = bitcast i8 addrspace(1)* %t.3742 to float addrspace(1)*, !dbg !11
  store float %t.3715, float addrspace(1)* %t.3743, align 4, !dbg !11
  br label %guard.skip.3736, !dbg !11
guard.skip.3736:
  br label %choose.end.3612, !dbg !11
choose.end.3612:
  %t.3744 = add i64 40, 7, !dbg !11
  %t.3745 = add i64 %t.731, 7, !dbg !11
  %t.3746 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3747 = zext i32 %t.3746 to i64, !dbg !11
  %t.3748 = mul i64 %t.3747, 128, !dbg !11
  %t.3749 = add i64 %t.3748, 40, !dbg !11
  %t.3750 = icmp ult i64 %t.3749, %out_n0, !dbg !11
  %t.3751 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3752 = zext i32 %t.3751 to i64, !dbg !11
  %t.3753 = mul i64 %t.3752, 128, !dbg !11
  %t.3754 = add i64 %t.3753, %t.731, !dbg !11
  %t.3755 = icmp ult i64 %t.3754, %out_n1, !dbg !11
  %t.3756 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3757 = zext i32 %t.3756 to i64, !dbg !11
  %t.3758 = mul i64 %t.3757, 128, !dbg !11
  %t.3759 = add i64 %t.3758, %t.3744, !dbg !11
  %t.3760 = icmp ult i64 %t.3759, %out_n0, !dbg !11
  %t.3761 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3762 = zext i32 %t.3761 to i64, !dbg !11
  %t.3763 = mul i64 %t.3762, 128, !dbg !11
  %t.3764 = add i64 %t.3763, %t.3745, !dbg !11
  %t.3765 = icmp ult i64 %t.3764, %out_n1, !dbg !11
  %t.3766 = icmp sle i64 %t.714, 40, !dbg !11
  %t.3767 = icmp slt i64 40, %t.715, !dbg !11
  %t.3768 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.3769 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.3770 = and i1 %t.3766, %t.3767, !dbg !11
  %t.3771 = and i1 %t.3770, %t.3768, !dbg !11
  %t.3772 = and i1 %t.3771, %t.3769, !dbg !11
  %t.3773 = icmp sle i64 %t.714, %t.3744, !dbg !11
  %t.3774 = icmp slt i64 %t.3744, %t.715, !dbg !11
  %t.3775 = icmp sle i64 %t.716, %t.3745, !dbg !11
  %t.3776 = icmp slt i64 %t.3745, %t.717, !dbg !11
  %t.3777 = and i1 %t.3773, %t.3774, !dbg !11
  %t.3778 = and i1 %t.3777, %t.3775, !dbg !11
  %t.3779 = and i1 %t.3778, %t.3776, !dbg !11
  %t.3780 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3781 = and i1 %t.3750, %t.3755, !dbg !11
  %t.3782 = and i1 %t.3781, %t.3760, !dbg !11
  %t.3783 = and i1 %t.3782, %t.3765, !dbg !11
  %t.3784 = and i1 %t.3783, %t.3772, !dbg !11
  %t.3785 = and i1 %t.3784, %t.3779, !dbg !11
  %t.3786 = and i1 %t.3785, %t.3780, !dbg !11
  br i1 %t.3786, label %choose.taken.3787, label %choose.missed.3788, !dbg !11
choose.taken.3787:
  %t.3790 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3791 = zext i32 %t.3790 to i64, !dbg !11
  %t.3792 = mul i64 %t.3791, 128, !dbg !11
  %t.3793 = add i64 %t.3792, 40, !dbg !11
  %t.3794 = icmp ult i64 %t.3793, %out_n0, !dbg !11
  %t.3795 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3796 = zext i32 %t.3795 to i64, !dbg !11
  %t.3797 = mul i64 %t.3796, 128, !dbg !11
  %t.3798 = add i64 %t.3797, %t.731, !dbg !11
  %t.3799 = icmp ult i64 %t.3798, %out_n1, !dbg !11
  %t.3800 = mul i64 %t.3793, %out_s0, !dbg !11
  %t.3801 = add i64 %out_off, %t.3800, !dbg !11
  %t.3802 = mul i64 %t.3798, %out_s1, !dbg !11
  %t.3803 = add i64 %t.3801, %t.3802, !dbg !11
  %t.3804 = mul i64 %t.3803, 4, !dbg !11
  %t.3805 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3804, !dbg !11
  %t.3806 = bitcast i8 addrspace(1)* %t.3805 to float addrspace(1)*, !dbg !11
  %t.3807 = load <64 x float>, <64 x float>* %acc.simd.17.slot, !dbg !11
  %t.3808 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3809 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3807, float addrspace(1)* %t.3806, <2 x i64> %t.3808, <2 x i64> %t.3809, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3789, !dbg !11
choose.missed.3788:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3810 = load <64 x float>, <64 x float>* %acc.simd.17.slot, !dbg !11
  %t.3811 = mul i64 %t.713, 32, !dbg !11
  %t.3812 = mul i64 0, 4, !dbg !11
  %t.3813 = add i64 %t.3811, %t.3812, !dbg !11
  %t.3814 = lshr i64 %t.3813, 2, !dbg !11
  %t.3815 = and i64 %t.3813, 3, !dbg !11
  %t.3816 = shl i64 %t.3814, 2, !dbg !11
  %t.3817 = add i64 %t.3816, %t.3815, !dbg !11
  %t.3818 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3817, !dbg !11
  %t.3819 = bitcast i8 addrspace(3)* %t.3818 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3810, float addrspace(3)* %t.3819, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3820 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3821 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3822 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.3823 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.3824 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.3825 = mul i32 %t.3821, %t.3823, !dbg !11
  %t.3826 = mul i32 %t.3822, %t.3823, !dbg !11
  %t.3827 = mul i32 %t.3826, %t.3824, !dbg !11
  %t.3828 = add i32 %t.3820, %t.3825, !dbg !11
  %t.3829 = add i32 %t.3828, %t.3827, !dbg !11
  %t.3830 = zext i32 %t.3829 to i64, !dbg !11
  %t.3831 = and i64 %t.3830, 31, !dbg !11
  %t.3832 = lshr i64 %t.3830, 5, !dbg !11
  %t.3833 = add i64 %t.3831, 0, !dbg !11
  %t.3834 = lshr i64 %t.3833, 3, !dbg !11
  %t.3835 = and i64 %t.3833, 7, !dbg !11
  %t.3836 = add i64 %t.713, %t.3834, !dbg !11
  %t.3837 = mul i64 %t.3836, 32, !dbg !11
  %t.3838 = mul i64 %t.3835, 4, !dbg !11
  %t.3839 = add i64 %t.3837, %t.3838, !dbg !11
  %t.3840 = lshr i64 %t.3839, 2, !dbg !11
  %t.3841 = and i64 %t.3839, 3, !dbg !11
  %t.3842 = shl i64 %t.3840, 2, !dbg !11
  %t.3843 = add i64 %t.3842, %t.3841, !dbg !11
  %t.3844 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3843, !dbg !11
  %t.3845 = bitcast i8 addrspace(3)* %t.3844 to float addrspace(3)*, !dbg !11
  %t.3846 = add i64 40, %t.3834, !dbg !11
  %t.3847 = add i64 %t.731, %t.3835, !dbg !11
  %t.3848 = load float, float addrspace(3)* %t.3845, align 4, !dbg !11
  %t.3849 = icmp sle i64 %t.714, %t.3846, !dbg !11
  %t.3850 = icmp slt i64 %t.3846, %t.715, !dbg !11
  %t.3851 = icmp sle i64 %t.716, %t.3847, !dbg !11
  %t.3852 = icmp slt i64 %t.3847, %t.717, !dbg !11
  %t.3853 = and i1 %t.3849, %t.3850, !dbg !11
  %t.3854 = and i1 %t.3853, %t.3851, !dbg !11
  %t.3855 = and i1 %t.3854, %t.3852, !dbg !11
  %t.3856 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3857 = zext i32 %t.3856 to i64, !dbg !11
  %t.3858 = mul i64 %t.3857, 128, !dbg !11
  %t.3859 = add i64 %t.3858, %t.3846, !dbg !11
  %t.3860 = icmp ult i64 %t.3859, %out_n0, !dbg !11
  %t.3861 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3862 = zext i32 %t.3861 to i64, !dbg !11
  %t.3863 = mul i64 %t.3862, 128, !dbg !11
  %t.3864 = add i64 %t.3863, %t.3847, !dbg !11
  %t.3865 = icmp ult i64 %t.3864, %out_n1, !dbg !11
  %t.3866 = and i1 %t.3855, %t.3860, !dbg !11
  %t.3867 = and i1 %t.3866, %t.3865, !dbg !11
  br i1 %t.3867, label %guard.taken.3868, label %guard.skip.3869, !dbg !11
guard.taken.3868:
  %t.3870 = mul i64 %t.3859, %out_s0, !dbg !11
  %t.3871 = add i64 %out_off, %t.3870, !dbg !11
  %t.3872 = mul i64 %t.3864, %out_s1, !dbg !11
  %t.3873 = add i64 %t.3871, %t.3872, !dbg !11
  %t.3874 = mul i64 %t.3873, 4, !dbg !11
  %t.3875 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3874, !dbg !11
  %t.3876 = bitcast i8 addrspace(1)* %t.3875 to float addrspace(1)*, !dbg !11
  store float %t.3848, float addrspace(1)* %t.3876, align 4, !dbg !11
  br label %guard.skip.3869, !dbg !11
guard.skip.3869:
  %t.3877 = add i64 %t.3831, 32, !dbg !11
  %t.3878 = lshr i64 %t.3877, 3, !dbg !11
  %t.3879 = and i64 %t.3877, 7, !dbg !11
  %t.3880 = add i64 %t.713, %t.3878, !dbg !11
  %t.3881 = mul i64 %t.3880, 32, !dbg !11
  %t.3882 = mul i64 %t.3879, 4, !dbg !11
  %t.3883 = add i64 %t.3881, %t.3882, !dbg !11
  %t.3884 = lshr i64 %t.3883, 2, !dbg !11
  %t.3885 = and i64 %t.3883, 3, !dbg !11
  %t.3886 = shl i64 %t.3884, 2, !dbg !11
  %t.3887 = add i64 %t.3886, %t.3885, !dbg !11
  %t.3888 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3887, !dbg !11
  %t.3889 = bitcast i8 addrspace(3)* %t.3888 to float addrspace(3)*, !dbg !11
  %t.3890 = add i64 40, %t.3878, !dbg !11
  %t.3891 = add i64 %t.731, %t.3879, !dbg !11
  %t.3892 = load float, float addrspace(3)* %t.3889, align 4, !dbg !11
  %t.3893 = icmp sle i64 %t.714, %t.3890, !dbg !11
  %t.3894 = icmp slt i64 %t.3890, %t.715, !dbg !11
  %t.3895 = icmp sle i64 %t.716, %t.3891, !dbg !11
  %t.3896 = icmp slt i64 %t.3891, %t.717, !dbg !11
  %t.3897 = and i1 %t.3893, %t.3894, !dbg !11
  %t.3898 = and i1 %t.3897, %t.3895, !dbg !11
  %t.3899 = and i1 %t.3898, %t.3896, !dbg !11
  %t.3900 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3901 = zext i32 %t.3900 to i64, !dbg !11
  %t.3902 = mul i64 %t.3901, 128, !dbg !11
  %t.3903 = add i64 %t.3902, %t.3890, !dbg !11
  %t.3904 = icmp ult i64 %t.3903, %out_n0, !dbg !11
  %t.3905 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3906 = zext i32 %t.3905 to i64, !dbg !11
  %t.3907 = mul i64 %t.3906, 128, !dbg !11
  %t.3908 = add i64 %t.3907, %t.3891, !dbg !11
  %t.3909 = icmp ult i64 %t.3908, %out_n1, !dbg !11
  %t.3910 = and i1 %t.3899, %t.3904, !dbg !11
  %t.3911 = and i1 %t.3910, %t.3909, !dbg !11
  br i1 %t.3911, label %guard.taken.3912, label %guard.skip.3913, !dbg !11
guard.taken.3912:
  %t.3914 = mul i64 %t.3903, %out_s0, !dbg !11
  %t.3915 = add i64 %out_off, %t.3914, !dbg !11
  %t.3916 = mul i64 %t.3908, %out_s1, !dbg !11
  %t.3917 = add i64 %t.3915, %t.3916, !dbg !11
  %t.3918 = mul i64 %t.3917, 4, !dbg !11
  %t.3919 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3918, !dbg !11
  %t.3920 = bitcast i8 addrspace(1)* %t.3919 to float addrspace(1)*, !dbg !11
  store float %t.3892, float addrspace(1)* %t.3920, align 4, !dbg !11
  br label %guard.skip.3913, !dbg !11
guard.skip.3913:
  br label %choose.end.3789, !dbg !11
choose.end.3789:
  %t.3921 = add i64 32, 7, !dbg !11
  %t.3922 = add i64 %t.732, 7, !dbg !11
  %t.3923 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3924 = zext i32 %t.3923 to i64, !dbg !11
  %t.3925 = mul i64 %t.3924, 128, !dbg !11
  %t.3926 = add i64 %t.3925, 32, !dbg !11
  %t.3927 = icmp ult i64 %t.3926, %out_n0, !dbg !11
  %t.3928 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3929 = zext i32 %t.3928 to i64, !dbg !11
  %t.3930 = mul i64 %t.3929, 128, !dbg !11
  %t.3931 = add i64 %t.3930, %t.732, !dbg !11
  %t.3932 = icmp ult i64 %t.3931, %out_n1, !dbg !11
  %t.3933 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3934 = zext i32 %t.3933 to i64, !dbg !11
  %t.3935 = mul i64 %t.3934, 128, !dbg !11
  %t.3936 = add i64 %t.3935, %t.3921, !dbg !11
  %t.3937 = icmp ult i64 %t.3936, %out_n0, !dbg !11
  %t.3938 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3939 = zext i32 %t.3938 to i64, !dbg !11
  %t.3940 = mul i64 %t.3939, 128, !dbg !11
  %t.3941 = add i64 %t.3940, %t.3922, !dbg !11
  %t.3942 = icmp ult i64 %t.3941, %out_n1, !dbg !11
  %t.3943 = icmp sle i64 %t.714, 32, !dbg !11
  %t.3944 = icmp slt i64 32, %t.715, !dbg !11
  %t.3945 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.3946 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.3947 = and i1 %t.3943, %t.3944, !dbg !11
  %t.3948 = and i1 %t.3947, %t.3945, !dbg !11
  %t.3949 = and i1 %t.3948, %t.3946, !dbg !11
  %t.3950 = icmp sle i64 %t.714, %t.3921, !dbg !11
  %t.3951 = icmp slt i64 %t.3921, %t.715, !dbg !11
  %t.3952 = icmp sle i64 %t.716, %t.3922, !dbg !11
  %t.3953 = icmp slt i64 %t.3922, %t.717, !dbg !11
  %t.3954 = and i1 %t.3950, %t.3951, !dbg !11
  %t.3955 = and i1 %t.3954, %t.3952, !dbg !11
  %t.3956 = and i1 %t.3955, %t.3953, !dbg !11
  %t.3957 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.3958 = and i1 %t.3927, %t.3932, !dbg !11
  %t.3959 = and i1 %t.3958, %t.3937, !dbg !11
  %t.3960 = and i1 %t.3959, %t.3942, !dbg !11
  %t.3961 = and i1 %t.3960, %t.3949, !dbg !11
  %t.3962 = and i1 %t.3961, %t.3956, !dbg !11
  %t.3963 = and i1 %t.3962, %t.3957, !dbg !11
  br i1 %t.3963, label %choose.taken.3964, label %choose.missed.3965, !dbg !11
choose.taken.3964:
  %t.3967 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.3968 = zext i32 %t.3967 to i64, !dbg !11
  %t.3969 = mul i64 %t.3968, 128, !dbg !11
  %t.3970 = add i64 %t.3969, 32, !dbg !11
  %t.3971 = icmp ult i64 %t.3970, %out_n0, !dbg !11
  %t.3972 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.3973 = zext i32 %t.3972 to i64, !dbg !11
  %t.3974 = mul i64 %t.3973, 128, !dbg !11
  %t.3975 = add i64 %t.3974, %t.732, !dbg !11
  %t.3976 = icmp ult i64 %t.3975, %out_n1, !dbg !11
  %t.3977 = mul i64 %t.3970, %out_s0, !dbg !11
  %t.3978 = add i64 %out_off, %t.3977, !dbg !11
  %t.3979 = mul i64 %t.3975, %out_s1, !dbg !11
  %t.3980 = add i64 %t.3978, %t.3979, !dbg !11
  %t.3981 = mul i64 %t.3980, 4, !dbg !11
  %t.3982 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.3981, !dbg !11
  %t.3983 = bitcast i8 addrspace(1)* %t.3982 to float addrspace(1)*, !dbg !11
  %t.3984 = load <64 x float>, <64 x float>* %acc.simd.18.slot, !dbg !11
  %t.3985 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.3986 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.3984, float addrspace(1)* %t.3983, <2 x i64> %t.3985, <2 x i64> %t.3986, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.3966, !dbg !11
choose.missed.3965:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3987 = load <64 x float>, <64 x float>* %acc.simd.18.slot, !dbg !11
  %t.3988 = mul i64 %t.713, 32, !dbg !11
  %t.3989 = mul i64 0, 4, !dbg !11
  %t.3990 = add i64 %t.3988, %t.3989, !dbg !11
  %t.3991 = lshr i64 %t.3990, 2, !dbg !11
  %t.3992 = and i64 %t.3990, 3, !dbg !11
  %t.3993 = shl i64 %t.3991, 2, !dbg !11
  %t.3994 = add i64 %t.3993, %t.3992, !dbg !11
  %t.3995 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.3994, !dbg !11
  %t.3996 = bitcast i8 addrspace(3)* %t.3995 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.3987, float addrspace(3)* %t.3996, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.3997 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.3998 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.3999 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4000 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4001 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4002 = mul i32 %t.3998, %t.4000, !dbg !11
  %t.4003 = mul i32 %t.3999, %t.4000, !dbg !11
  %t.4004 = mul i32 %t.4003, %t.4001, !dbg !11
  %t.4005 = add i32 %t.3997, %t.4002, !dbg !11
  %t.4006 = add i32 %t.4005, %t.4004, !dbg !11
  %t.4007 = zext i32 %t.4006 to i64, !dbg !11
  %t.4008 = and i64 %t.4007, 31, !dbg !11
  %t.4009 = lshr i64 %t.4007, 5, !dbg !11
  %t.4010 = add i64 %t.4008, 0, !dbg !11
  %t.4011 = lshr i64 %t.4010, 3, !dbg !11
  %t.4012 = and i64 %t.4010, 7, !dbg !11
  %t.4013 = add i64 %t.713, %t.4011, !dbg !11
  %t.4014 = mul i64 %t.4013, 32, !dbg !11
  %t.4015 = mul i64 %t.4012, 4, !dbg !11
  %t.4016 = add i64 %t.4014, %t.4015, !dbg !11
  %t.4017 = lshr i64 %t.4016, 2, !dbg !11
  %t.4018 = and i64 %t.4016, 3, !dbg !11
  %t.4019 = shl i64 %t.4017, 2, !dbg !11
  %t.4020 = add i64 %t.4019, %t.4018, !dbg !11
  %t.4021 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4020, !dbg !11
  %t.4022 = bitcast i8 addrspace(3)* %t.4021 to float addrspace(3)*, !dbg !11
  %t.4023 = add i64 32, %t.4011, !dbg !11
  %t.4024 = add i64 %t.732, %t.4012, !dbg !11
  %t.4025 = load float, float addrspace(3)* %t.4022, align 4, !dbg !11
  %t.4026 = icmp sle i64 %t.714, %t.4023, !dbg !11
  %t.4027 = icmp slt i64 %t.4023, %t.715, !dbg !11
  %t.4028 = icmp sle i64 %t.716, %t.4024, !dbg !11
  %t.4029 = icmp slt i64 %t.4024, %t.717, !dbg !11
  %t.4030 = and i1 %t.4026, %t.4027, !dbg !11
  %t.4031 = and i1 %t.4030, %t.4028, !dbg !11
  %t.4032 = and i1 %t.4031, %t.4029, !dbg !11
  %t.4033 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4034 = zext i32 %t.4033 to i64, !dbg !11
  %t.4035 = mul i64 %t.4034, 128, !dbg !11
  %t.4036 = add i64 %t.4035, %t.4023, !dbg !11
  %t.4037 = icmp ult i64 %t.4036, %out_n0, !dbg !11
  %t.4038 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4039 = zext i32 %t.4038 to i64, !dbg !11
  %t.4040 = mul i64 %t.4039, 128, !dbg !11
  %t.4041 = add i64 %t.4040, %t.4024, !dbg !11
  %t.4042 = icmp ult i64 %t.4041, %out_n1, !dbg !11
  %t.4043 = and i1 %t.4032, %t.4037, !dbg !11
  %t.4044 = and i1 %t.4043, %t.4042, !dbg !11
  br i1 %t.4044, label %guard.taken.4045, label %guard.skip.4046, !dbg !11
guard.taken.4045:
  %t.4047 = mul i64 %t.4036, %out_s0, !dbg !11
  %t.4048 = add i64 %out_off, %t.4047, !dbg !11
  %t.4049 = mul i64 %t.4041, %out_s1, !dbg !11
  %t.4050 = add i64 %t.4048, %t.4049, !dbg !11
  %t.4051 = mul i64 %t.4050, 4, !dbg !11
  %t.4052 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4051, !dbg !11
  %t.4053 = bitcast i8 addrspace(1)* %t.4052 to float addrspace(1)*, !dbg !11
  store float %t.4025, float addrspace(1)* %t.4053, align 4, !dbg !11
  br label %guard.skip.4046, !dbg !11
guard.skip.4046:
  %t.4054 = add i64 %t.4008, 32, !dbg !11
  %t.4055 = lshr i64 %t.4054, 3, !dbg !11
  %t.4056 = and i64 %t.4054, 7, !dbg !11
  %t.4057 = add i64 %t.713, %t.4055, !dbg !11
  %t.4058 = mul i64 %t.4057, 32, !dbg !11
  %t.4059 = mul i64 %t.4056, 4, !dbg !11
  %t.4060 = add i64 %t.4058, %t.4059, !dbg !11
  %t.4061 = lshr i64 %t.4060, 2, !dbg !11
  %t.4062 = and i64 %t.4060, 3, !dbg !11
  %t.4063 = shl i64 %t.4061, 2, !dbg !11
  %t.4064 = add i64 %t.4063, %t.4062, !dbg !11
  %t.4065 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4064, !dbg !11
  %t.4066 = bitcast i8 addrspace(3)* %t.4065 to float addrspace(3)*, !dbg !11
  %t.4067 = add i64 32, %t.4055, !dbg !11
  %t.4068 = add i64 %t.732, %t.4056, !dbg !11
  %t.4069 = load float, float addrspace(3)* %t.4066, align 4, !dbg !11
  %t.4070 = icmp sle i64 %t.714, %t.4067, !dbg !11
  %t.4071 = icmp slt i64 %t.4067, %t.715, !dbg !11
  %t.4072 = icmp sle i64 %t.716, %t.4068, !dbg !11
  %t.4073 = icmp slt i64 %t.4068, %t.717, !dbg !11
  %t.4074 = and i1 %t.4070, %t.4071, !dbg !11
  %t.4075 = and i1 %t.4074, %t.4072, !dbg !11
  %t.4076 = and i1 %t.4075, %t.4073, !dbg !11
  %t.4077 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4078 = zext i32 %t.4077 to i64, !dbg !11
  %t.4079 = mul i64 %t.4078, 128, !dbg !11
  %t.4080 = add i64 %t.4079, %t.4067, !dbg !11
  %t.4081 = icmp ult i64 %t.4080, %out_n0, !dbg !11
  %t.4082 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4083 = zext i32 %t.4082 to i64, !dbg !11
  %t.4084 = mul i64 %t.4083, 128, !dbg !11
  %t.4085 = add i64 %t.4084, %t.4068, !dbg !11
  %t.4086 = icmp ult i64 %t.4085, %out_n1, !dbg !11
  %t.4087 = and i1 %t.4076, %t.4081, !dbg !11
  %t.4088 = and i1 %t.4087, %t.4086, !dbg !11
  br i1 %t.4088, label %guard.taken.4089, label %guard.skip.4090, !dbg !11
guard.taken.4089:
  %t.4091 = mul i64 %t.4080, %out_s0, !dbg !11
  %t.4092 = add i64 %out_off, %t.4091, !dbg !11
  %t.4093 = mul i64 %t.4085, %out_s1, !dbg !11
  %t.4094 = add i64 %t.4092, %t.4093, !dbg !11
  %t.4095 = mul i64 %t.4094, 4, !dbg !11
  %t.4096 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4095, !dbg !11
  %t.4097 = bitcast i8 addrspace(1)* %t.4096 to float addrspace(1)*, !dbg !11
  store float %t.4069, float addrspace(1)* %t.4097, align 4, !dbg !11
  br label %guard.skip.4090, !dbg !11
guard.skip.4090:
  br label %choose.end.3966, !dbg !11
choose.end.3966:
  %t.4098 = add i64 40, 7, !dbg !11
  %t.4099 = add i64 %t.732, 7, !dbg !11
  %t.4100 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4101 = zext i32 %t.4100 to i64, !dbg !11
  %t.4102 = mul i64 %t.4101, 128, !dbg !11
  %t.4103 = add i64 %t.4102, 40, !dbg !11
  %t.4104 = icmp ult i64 %t.4103, %out_n0, !dbg !11
  %t.4105 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4106 = zext i32 %t.4105 to i64, !dbg !11
  %t.4107 = mul i64 %t.4106, 128, !dbg !11
  %t.4108 = add i64 %t.4107, %t.732, !dbg !11
  %t.4109 = icmp ult i64 %t.4108, %out_n1, !dbg !11
  %t.4110 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4111 = zext i32 %t.4110 to i64, !dbg !11
  %t.4112 = mul i64 %t.4111, 128, !dbg !11
  %t.4113 = add i64 %t.4112, %t.4098, !dbg !11
  %t.4114 = icmp ult i64 %t.4113, %out_n0, !dbg !11
  %t.4115 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4116 = zext i32 %t.4115 to i64, !dbg !11
  %t.4117 = mul i64 %t.4116, 128, !dbg !11
  %t.4118 = add i64 %t.4117, %t.4099, !dbg !11
  %t.4119 = icmp ult i64 %t.4118, %out_n1, !dbg !11
  %t.4120 = icmp sle i64 %t.714, 40, !dbg !11
  %t.4121 = icmp slt i64 40, %t.715, !dbg !11
  %t.4122 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.4123 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.4124 = and i1 %t.4120, %t.4121, !dbg !11
  %t.4125 = and i1 %t.4124, %t.4122, !dbg !11
  %t.4126 = and i1 %t.4125, %t.4123, !dbg !11
  %t.4127 = icmp sle i64 %t.714, %t.4098, !dbg !11
  %t.4128 = icmp slt i64 %t.4098, %t.715, !dbg !11
  %t.4129 = icmp sle i64 %t.716, %t.4099, !dbg !11
  %t.4130 = icmp slt i64 %t.4099, %t.717, !dbg !11
  %t.4131 = and i1 %t.4127, %t.4128, !dbg !11
  %t.4132 = and i1 %t.4131, %t.4129, !dbg !11
  %t.4133 = and i1 %t.4132, %t.4130, !dbg !11
  %t.4134 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.4135 = and i1 %t.4104, %t.4109, !dbg !11
  %t.4136 = and i1 %t.4135, %t.4114, !dbg !11
  %t.4137 = and i1 %t.4136, %t.4119, !dbg !11
  %t.4138 = and i1 %t.4137, %t.4126, !dbg !11
  %t.4139 = and i1 %t.4138, %t.4133, !dbg !11
  %t.4140 = and i1 %t.4139, %t.4134, !dbg !11
  br i1 %t.4140, label %choose.taken.4141, label %choose.missed.4142, !dbg !11
choose.taken.4141:
  %t.4144 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4145 = zext i32 %t.4144 to i64, !dbg !11
  %t.4146 = mul i64 %t.4145, 128, !dbg !11
  %t.4147 = add i64 %t.4146, 40, !dbg !11
  %t.4148 = icmp ult i64 %t.4147, %out_n0, !dbg !11
  %t.4149 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4150 = zext i32 %t.4149 to i64, !dbg !11
  %t.4151 = mul i64 %t.4150, 128, !dbg !11
  %t.4152 = add i64 %t.4151, %t.732, !dbg !11
  %t.4153 = icmp ult i64 %t.4152, %out_n1, !dbg !11
  %t.4154 = mul i64 %t.4147, %out_s0, !dbg !11
  %t.4155 = add i64 %out_off, %t.4154, !dbg !11
  %t.4156 = mul i64 %t.4152, %out_s1, !dbg !11
  %t.4157 = add i64 %t.4155, %t.4156, !dbg !11
  %t.4158 = mul i64 %t.4157, 4, !dbg !11
  %t.4159 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4158, !dbg !11
  %t.4160 = bitcast i8 addrspace(1)* %t.4159 to float addrspace(1)*, !dbg !11
  %t.4161 = load <64 x float>, <64 x float>* %acc.simd.19.slot, !dbg !11
  %t.4162 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.4163 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.4161, float addrspace(1)* %t.4160, <2 x i64> %t.4162, <2 x i64> %t.4163, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.4143, !dbg !11
choose.missed.4142:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4164 = load <64 x float>, <64 x float>* %acc.simd.19.slot, !dbg !11
  %t.4165 = mul i64 %t.713, 32, !dbg !11
  %t.4166 = mul i64 0, 4, !dbg !11
  %t.4167 = add i64 %t.4165, %t.4166, !dbg !11
  %t.4168 = lshr i64 %t.4167, 2, !dbg !11
  %t.4169 = and i64 %t.4167, 3, !dbg !11
  %t.4170 = shl i64 %t.4168, 2, !dbg !11
  %t.4171 = add i64 %t.4170, %t.4169, !dbg !11
  %t.4172 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4171, !dbg !11
  %t.4173 = bitcast i8 addrspace(3)* %t.4172 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.4164, float addrspace(3)* %t.4173, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4174 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.4175 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.4176 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4177 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4178 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4179 = mul i32 %t.4175, %t.4177, !dbg !11
  %t.4180 = mul i32 %t.4176, %t.4177, !dbg !11
  %t.4181 = mul i32 %t.4180, %t.4178, !dbg !11
  %t.4182 = add i32 %t.4174, %t.4179, !dbg !11
  %t.4183 = add i32 %t.4182, %t.4181, !dbg !11
  %t.4184 = zext i32 %t.4183 to i64, !dbg !11
  %t.4185 = and i64 %t.4184, 31, !dbg !11
  %t.4186 = lshr i64 %t.4184, 5, !dbg !11
  %t.4187 = add i64 %t.4185, 0, !dbg !11
  %t.4188 = lshr i64 %t.4187, 3, !dbg !11
  %t.4189 = and i64 %t.4187, 7, !dbg !11
  %t.4190 = add i64 %t.713, %t.4188, !dbg !11
  %t.4191 = mul i64 %t.4190, 32, !dbg !11
  %t.4192 = mul i64 %t.4189, 4, !dbg !11
  %t.4193 = add i64 %t.4191, %t.4192, !dbg !11
  %t.4194 = lshr i64 %t.4193, 2, !dbg !11
  %t.4195 = and i64 %t.4193, 3, !dbg !11
  %t.4196 = shl i64 %t.4194, 2, !dbg !11
  %t.4197 = add i64 %t.4196, %t.4195, !dbg !11
  %t.4198 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4197, !dbg !11
  %t.4199 = bitcast i8 addrspace(3)* %t.4198 to float addrspace(3)*, !dbg !11
  %t.4200 = add i64 40, %t.4188, !dbg !11
  %t.4201 = add i64 %t.732, %t.4189, !dbg !11
  %t.4202 = load float, float addrspace(3)* %t.4199, align 4, !dbg !11
  %t.4203 = icmp sle i64 %t.714, %t.4200, !dbg !11
  %t.4204 = icmp slt i64 %t.4200, %t.715, !dbg !11
  %t.4205 = icmp sle i64 %t.716, %t.4201, !dbg !11
  %t.4206 = icmp slt i64 %t.4201, %t.717, !dbg !11
  %t.4207 = and i1 %t.4203, %t.4204, !dbg !11
  %t.4208 = and i1 %t.4207, %t.4205, !dbg !11
  %t.4209 = and i1 %t.4208, %t.4206, !dbg !11
  %t.4210 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4211 = zext i32 %t.4210 to i64, !dbg !11
  %t.4212 = mul i64 %t.4211, 128, !dbg !11
  %t.4213 = add i64 %t.4212, %t.4200, !dbg !11
  %t.4214 = icmp ult i64 %t.4213, %out_n0, !dbg !11
  %t.4215 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4216 = zext i32 %t.4215 to i64, !dbg !11
  %t.4217 = mul i64 %t.4216, 128, !dbg !11
  %t.4218 = add i64 %t.4217, %t.4201, !dbg !11
  %t.4219 = icmp ult i64 %t.4218, %out_n1, !dbg !11
  %t.4220 = and i1 %t.4209, %t.4214, !dbg !11
  %t.4221 = and i1 %t.4220, %t.4219, !dbg !11
  br i1 %t.4221, label %guard.taken.4222, label %guard.skip.4223, !dbg !11
guard.taken.4222:
  %t.4224 = mul i64 %t.4213, %out_s0, !dbg !11
  %t.4225 = add i64 %out_off, %t.4224, !dbg !11
  %t.4226 = mul i64 %t.4218, %out_s1, !dbg !11
  %t.4227 = add i64 %t.4225, %t.4226, !dbg !11
  %t.4228 = mul i64 %t.4227, 4, !dbg !11
  %t.4229 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4228, !dbg !11
  %t.4230 = bitcast i8 addrspace(1)* %t.4229 to float addrspace(1)*, !dbg !11
  store float %t.4202, float addrspace(1)* %t.4230, align 4, !dbg !11
  br label %guard.skip.4223, !dbg !11
guard.skip.4223:
  %t.4231 = add i64 %t.4185, 32, !dbg !11
  %t.4232 = lshr i64 %t.4231, 3, !dbg !11
  %t.4233 = and i64 %t.4231, 7, !dbg !11
  %t.4234 = add i64 %t.713, %t.4232, !dbg !11
  %t.4235 = mul i64 %t.4234, 32, !dbg !11
  %t.4236 = mul i64 %t.4233, 4, !dbg !11
  %t.4237 = add i64 %t.4235, %t.4236, !dbg !11
  %t.4238 = lshr i64 %t.4237, 2, !dbg !11
  %t.4239 = and i64 %t.4237, 3, !dbg !11
  %t.4240 = shl i64 %t.4238, 2, !dbg !11
  %t.4241 = add i64 %t.4240, %t.4239, !dbg !11
  %t.4242 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4241, !dbg !11
  %t.4243 = bitcast i8 addrspace(3)* %t.4242 to float addrspace(3)*, !dbg !11
  %t.4244 = add i64 40, %t.4232, !dbg !11
  %t.4245 = add i64 %t.732, %t.4233, !dbg !11
  %t.4246 = load float, float addrspace(3)* %t.4243, align 4, !dbg !11
  %t.4247 = icmp sle i64 %t.714, %t.4244, !dbg !11
  %t.4248 = icmp slt i64 %t.4244, %t.715, !dbg !11
  %t.4249 = icmp sle i64 %t.716, %t.4245, !dbg !11
  %t.4250 = icmp slt i64 %t.4245, %t.717, !dbg !11
  %t.4251 = and i1 %t.4247, %t.4248, !dbg !11
  %t.4252 = and i1 %t.4251, %t.4249, !dbg !11
  %t.4253 = and i1 %t.4252, %t.4250, !dbg !11
  %t.4254 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4255 = zext i32 %t.4254 to i64, !dbg !11
  %t.4256 = mul i64 %t.4255, 128, !dbg !11
  %t.4257 = add i64 %t.4256, %t.4244, !dbg !11
  %t.4258 = icmp ult i64 %t.4257, %out_n0, !dbg !11
  %t.4259 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4260 = zext i32 %t.4259 to i64, !dbg !11
  %t.4261 = mul i64 %t.4260, 128, !dbg !11
  %t.4262 = add i64 %t.4261, %t.4245, !dbg !11
  %t.4263 = icmp ult i64 %t.4262, %out_n1, !dbg !11
  %t.4264 = and i1 %t.4253, %t.4258, !dbg !11
  %t.4265 = and i1 %t.4264, %t.4263, !dbg !11
  br i1 %t.4265, label %guard.taken.4266, label %guard.skip.4267, !dbg !11
guard.taken.4266:
  %t.4268 = mul i64 %t.4257, %out_s0, !dbg !11
  %t.4269 = add i64 %out_off, %t.4268, !dbg !11
  %t.4270 = mul i64 %t.4262, %out_s1, !dbg !11
  %t.4271 = add i64 %t.4269, %t.4270, !dbg !11
  %t.4272 = mul i64 %t.4271, 4, !dbg !11
  %t.4273 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4272, !dbg !11
  %t.4274 = bitcast i8 addrspace(1)* %t.4273 to float addrspace(1)*, !dbg !11
  store float %t.4246, float addrspace(1)* %t.4274, align 4, !dbg !11
  br label %guard.skip.4267, !dbg !11
guard.skip.4267:
  br label %choose.end.4143, !dbg !11
choose.end.4143:
  %t.4275 = add i64 32, 7, !dbg !11
  %t.4276 = add i64 %t.733, 7, !dbg !11
  %t.4277 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4278 = zext i32 %t.4277 to i64, !dbg !11
  %t.4279 = mul i64 %t.4278, 128, !dbg !11
  %t.4280 = add i64 %t.4279, 32, !dbg !11
  %t.4281 = icmp ult i64 %t.4280, %out_n0, !dbg !11
  %t.4282 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4283 = zext i32 %t.4282 to i64, !dbg !11
  %t.4284 = mul i64 %t.4283, 128, !dbg !11
  %t.4285 = add i64 %t.4284, %t.733, !dbg !11
  %t.4286 = icmp ult i64 %t.4285, %out_n1, !dbg !11
  %t.4287 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4288 = zext i32 %t.4287 to i64, !dbg !11
  %t.4289 = mul i64 %t.4288, 128, !dbg !11
  %t.4290 = add i64 %t.4289, %t.4275, !dbg !11
  %t.4291 = icmp ult i64 %t.4290, %out_n0, !dbg !11
  %t.4292 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4293 = zext i32 %t.4292 to i64, !dbg !11
  %t.4294 = mul i64 %t.4293, 128, !dbg !11
  %t.4295 = add i64 %t.4294, %t.4276, !dbg !11
  %t.4296 = icmp ult i64 %t.4295, %out_n1, !dbg !11
  %t.4297 = icmp sle i64 %t.714, 32, !dbg !11
  %t.4298 = icmp slt i64 32, %t.715, !dbg !11
  %t.4299 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.4300 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.4301 = and i1 %t.4297, %t.4298, !dbg !11
  %t.4302 = and i1 %t.4301, %t.4299, !dbg !11
  %t.4303 = and i1 %t.4302, %t.4300, !dbg !11
  %t.4304 = icmp sle i64 %t.714, %t.4275, !dbg !11
  %t.4305 = icmp slt i64 %t.4275, %t.715, !dbg !11
  %t.4306 = icmp sle i64 %t.716, %t.4276, !dbg !11
  %t.4307 = icmp slt i64 %t.4276, %t.717, !dbg !11
  %t.4308 = and i1 %t.4304, %t.4305, !dbg !11
  %t.4309 = and i1 %t.4308, %t.4306, !dbg !11
  %t.4310 = and i1 %t.4309, %t.4307, !dbg !11
  %t.4311 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.4312 = and i1 %t.4281, %t.4286, !dbg !11
  %t.4313 = and i1 %t.4312, %t.4291, !dbg !11
  %t.4314 = and i1 %t.4313, %t.4296, !dbg !11
  %t.4315 = and i1 %t.4314, %t.4303, !dbg !11
  %t.4316 = and i1 %t.4315, %t.4310, !dbg !11
  %t.4317 = and i1 %t.4316, %t.4311, !dbg !11
  br i1 %t.4317, label %choose.taken.4318, label %choose.missed.4319, !dbg !11
choose.taken.4318:
  %t.4321 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4322 = zext i32 %t.4321 to i64, !dbg !11
  %t.4323 = mul i64 %t.4322, 128, !dbg !11
  %t.4324 = add i64 %t.4323, 32, !dbg !11
  %t.4325 = icmp ult i64 %t.4324, %out_n0, !dbg !11
  %t.4326 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4327 = zext i32 %t.4326 to i64, !dbg !11
  %t.4328 = mul i64 %t.4327, 128, !dbg !11
  %t.4329 = add i64 %t.4328, %t.733, !dbg !11
  %t.4330 = icmp ult i64 %t.4329, %out_n1, !dbg !11
  %t.4331 = mul i64 %t.4324, %out_s0, !dbg !11
  %t.4332 = add i64 %out_off, %t.4331, !dbg !11
  %t.4333 = mul i64 %t.4329, %out_s1, !dbg !11
  %t.4334 = add i64 %t.4332, %t.4333, !dbg !11
  %t.4335 = mul i64 %t.4334, 4, !dbg !11
  %t.4336 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4335, !dbg !11
  %t.4337 = bitcast i8 addrspace(1)* %t.4336 to float addrspace(1)*, !dbg !11
  %t.4338 = load <64 x float>, <64 x float>* %acc.simd.20.slot, !dbg !11
  %t.4339 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.4340 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.4338, float addrspace(1)* %t.4337, <2 x i64> %t.4339, <2 x i64> %t.4340, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.4320, !dbg !11
choose.missed.4319:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4341 = load <64 x float>, <64 x float>* %acc.simd.20.slot, !dbg !11
  %t.4342 = mul i64 %t.713, 32, !dbg !11
  %t.4343 = mul i64 0, 4, !dbg !11
  %t.4344 = add i64 %t.4342, %t.4343, !dbg !11
  %t.4345 = lshr i64 %t.4344, 2, !dbg !11
  %t.4346 = and i64 %t.4344, 3, !dbg !11
  %t.4347 = shl i64 %t.4345, 2, !dbg !11
  %t.4348 = add i64 %t.4347, %t.4346, !dbg !11
  %t.4349 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4348, !dbg !11
  %t.4350 = bitcast i8 addrspace(3)* %t.4349 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.4341, float addrspace(3)* %t.4350, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4351 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.4352 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.4353 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4354 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4355 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4356 = mul i32 %t.4352, %t.4354, !dbg !11
  %t.4357 = mul i32 %t.4353, %t.4354, !dbg !11
  %t.4358 = mul i32 %t.4357, %t.4355, !dbg !11
  %t.4359 = add i32 %t.4351, %t.4356, !dbg !11
  %t.4360 = add i32 %t.4359, %t.4358, !dbg !11
  %t.4361 = zext i32 %t.4360 to i64, !dbg !11
  %t.4362 = and i64 %t.4361, 31, !dbg !11
  %t.4363 = lshr i64 %t.4361, 5, !dbg !11
  %t.4364 = add i64 %t.4362, 0, !dbg !11
  %t.4365 = lshr i64 %t.4364, 3, !dbg !11
  %t.4366 = and i64 %t.4364, 7, !dbg !11
  %t.4367 = add i64 %t.713, %t.4365, !dbg !11
  %t.4368 = mul i64 %t.4367, 32, !dbg !11
  %t.4369 = mul i64 %t.4366, 4, !dbg !11
  %t.4370 = add i64 %t.4368, %t.4369, !dbg !11
  %t.4371 = lshr i64 %t.4370, 2, !dbg !11
  %t.4372 = and i64 %t.4370, 3, !dbg !11
  %t.4373 = shl i64 %t.4371, 2, !dbg !11
  %t.4374 = add i64 %t.4373, %t.4372, !dbg !11
  %t.4375 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4374, !dbg !11
  %t.4376 = bitcast i8 addrspace(3)* %t.4375 to float addrspace(3)*, !dbg !11
  %t.4377 = add i64 32, %t.4365, !dbg !11
  %t.4378 = add i64 %t.733, %t.4366, !dbg !11
  %t.4379 = load float, float addrspace(3)* %t.4376, align 4, !dbg !11
  %t.4380 = icmp sle i64 %t.714, %t.4377, !dbg !11
  %t.4381 = icmp slt i64 %t.4377, %t.715, !dbg !11
  %t.4382 = icmp sle i64 %t.716, %t.4378, !dbg !11
  %t.4383 = icmp slt i64 %t.4378, %t.717, !dbg !11
  %t.4384 = and i1 %t.4380, %t.4381, !dbg !11
  %t.4385 = and i1 %t.4384, %t.4382, !dbg !11
  %t.4386 = and i1 %t.4385, %t.4383, !dbg !11
  %t.4387 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4388 = zext i32 %t.4387 to i64, !dbg !11
  %t.4389 = mul i64 %t.4388, 128, !dbg !11
  %t.4390 = add i64 %t.4389, %t.4377, !dbg !11
  %t.4391 = icmp ult i64 %t.4390, %out_n0, !dbg !11
  %t.4392 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4393 = zext i32 %t.4392 to i64, !dbg !11
  %t.4394 = mul i64 %t.4393, 128, !dbg !11
  %t.4395 = add i64 %t.4394, %t.4378, !dbg !11
  %t.4396 = icmp ult i64 %t.4395, %out_n1, !dbg !11
  %t.4397 = and i1 %t.4386, %t.4391, !dbg !11
  %t.4398 = and i1 %t.4397, %t.4396, !dbg !11
  br i1 %t.4398, label %guard.taken.4399, label %guard.skip.4400, !dbg !11
guard.taken.4399:
  %t.4401 = mul i64 %t.4390, %out_s0, !dbg !11
  %t.4402 = add i64 %out_off, %t.4401, !dbg !11
  %t.4403 = mul i64 %t.4395, %out_s1, !dbg !11
  %t.4404 = add i64 %t.4402, %t.4403, !dbg !11
  %t.4405 = mul i64 %t.4404, 4, !dbg !11
  %t.4406 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4405, !dbg !11
  %t.4407 = bitcast i8 addrspace(1)* %t.4406 to float addrspace(1)*, !dbg !11
  store float %t.4379, float addrspace(1)* %t.4407, align 4, !dbg !11
  br label %guard.skip.4400, !dbg !11
guard.skip.4400:
  %t.4408 = add i64 %t.4362, 32, !dbg !11
  %t.4409 = lshr i64 %t.4408, 3, !dbg !11
  %t.4410 = and i64 %t.4408, 7, !dbg !11
  %t.4411 = add i64 %t.713, %t.4409, !dbg !11
  %t.4412 = mul i64 %t.4411, 32, !dbg !11
  %t.4413 = mul i64 %t.4410, 4, !dbg !11
  %t.4414 = add i64 %t.4412, %t.4413, !dbg !11
  %t.4415 = lshr i64 %t.4414, 2, !dbg !11
  %t.4416 = and i64 %t.4414, 3, !dbg !11
  %t.4417 = shl i64 %t.4415, 2, !dbg !11
  %t.4418 = add i64 %t.4417, %t.4416, !dbg !11
  %t.4419 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4418, !dbg !11
  %t.4420 = bitcast i8 addrspace(3)* %t.4419 to float addrspace(3)*, !dbg !11
  %t.4421 = add i64 32, %t.4409, !dbg !11
  %t.4422 = add i64 %t.733, %t.4410, !dbg !11
  %t.4423 = load float, float addrspace(3)* %t.4420, align 4, !dbg !11
  %t.4424 = icmp sle i64 %t.714, %t.4421, !dbg !11
  %t.4425 = icmp slt i64 %t.4421, %t.715, !dbg !11
  %t.4426 = icmp sle i64 %t.716, %t.4422, !dbg !11
  %t.4427 = icmp slt i64 %t.4422, %t.717, !dbg !11
  %t.4428 = and i1 %t.4424, %t.4425, !dbg !11
  %t.4429 = and i1 %t.4428, %t.4426, !dbg !11
  %t.4430 = and i1 %t.4429, %t.4427, !dbg !11
  %t.4431 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4432 = zext i32 %t.4431 to i64, !dbg !11
  %t.4433 = mul i64 %t.4432, 128, !dbg !11
  %t.4434 = add i64 %t.4433, %t.4421, !dbg !11
  %t.4435 = icmp ult i64 %t.4434, %out_n0, !dbg !11
  %t.4436 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4437 = zext i32 %t.4436 to i64, !dbg !11
  %t.4438 = mul i64 %t.4437, 128, !dbg !11
  %t.4439 = add i64 %t.4438, %t.4422, !dbg !11
  %t.4440 = icmp ult i64 %t.4439, %out_n1, !dbg !11
  %t.4441 = and i1 %t.4430, %t.4435, !dbg !11
  %t.4442 = and i1 %t.4441, %t.4440, !dbg !11
  br i1 %t.4442, label %guard.taken.4443, label %guard.skip.4444, !dbg !11
guard.taken.4443:
  %t.4445 = mul i64 %t.4434, %out_s0, !dbg !11
  %t.4446 = add i64 %out_off, %t.4445, !dbg !11
  %t.4447 = mul i64 %t.4439, %out_s1, !dbg !11
  %t.4448 = add i64 %t.4446, %t.4447, !dbg !11
  %t.4449 = mul i64 %t.4448, 4, !dbg !11
  %t.4450 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4449, !dbg !11
  %t.4451 = bitcast i8 addrspace(1)* %t.4450 to float addrspace(1)*, !dbg !11
  store float %t.4423, float addrspace(1)* %t.4451, align 4, !dbg !11
  br label %guard.skip.4444, !dbg !11
guard.skip.4444:
  br label %choose.end.4320, !dbg !11
choose.end.4320:
  %t.4452 = add i64 40, 7, !dbg !11
  %t.4453 = add i64 %t.733, 7, !dbg !11
  %t.4454 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4455 = zext i32 %t.4454 to i64, !dbg !11
  %t.4456 = mul i64 %t.4455, 128, !dbg !11
  %t.4457 = add i64 %t.4456, 40, !dbg !11
  %t.4458 = icmp ult i64 %t.4457, %out_n0, !dbg !11
  %t.4459 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4460 = zext i32 %t.4459 to i64, !dbg !11
  %t.4461 = mul i64 %t.4460, 128, !dbg !11
  %t.4462 = add i64 %t.4461, %t.733, !dbg !11
  %t.4463 = icmp ult i64 %t.4462, %out_n1, !dbg !11
  %t.4464 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4465 = zext i32 %t.4464 to i64, !dbg !11
  %t.4466 = mul i64 %t.4465, 128, !dbg !11
  %t.4467 = add i64 %t.4466, %t.4452, !dbg !11
  %t.4468 = icmp ult i64 %t.4467, %out_n0, !dbg !11
  %t.4469 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4470 = zext i32 %t.4469 to i64, !dbg !11
  %t.4471 = mul i64 %t.4470, 128, !dbg !11
  %t.4472 = add i64 %t.4471, %t.4453, !dbg !11
  %t.4473 = icmp ult i64 %t.4472, %out_n1, !dbg !11
  %t.4474 = icmp sle i64 %t.714, 40, !dbg !11
  %t.4475 = icmp slt i64 40, %t.715, !dbg !11
  %t.4476 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.4477 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.4478 = and i1 %t.4474, %t.4475, !dbg !11
  %t.4479 = and i1 %t.4478, %t.4476, !dbg !11
  %t.4480 = and i1 %t.4479, %t.4477, !dbg !11
  %t.4481 = icmp sle i64 %t.714, %t.4452, !dbg !11
  %t.4482 = icmp slt i64 %t.4452, %t.715, !dbg !11
  %t.4483 = icmp sle i64 %t.716, %t.4453, !dbg !11
  %t.4484 = icmp slt i64 %t.4453, %t.717, !dbg !11
  %t.4485 = and i1 %t.4481, %t.4482, !dbg !11
  %t.4486 = and i1 %t.4485, %t.4483, !dbg !11
  %t.4487 = and i1 %t.4486, %t.4484, !dbg !11
  %t.4488 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.4489 = and i1 %t.4458, %t.4463, !dbg !11
  %t.4490 = and i1 %t.4489, %t.4468, !dbg !11
  %t.4491 = and i1 %t.4490, %t.4473, !dbg !11
  %t.4492 = and i1 %t.4491, %t.4480, !dbg !11
  %t.4493 = and i1 %t.4492, %t.4487, !dbg !11
  %t.4494 = and i1 %t.4493, %t.4488, !dbg !11
  br i1 %t.4494, label %choose.taken.4495, label %choose.missed.4496, !dbg !11
choose.taken.4495:
  %t.4498 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4499 = zext i32 %t.4498 to i64, !dbg !11
  %t.4500 = mul i64 %t.4499, 128, !dbg !11
  %t.4501 = add i64 %t.4500, 40, !dbg !11
  %t.4502 = icmp ult i64 %t.4501, %out_n0, !dbg !11
  %t.4503 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4504 = zext i32 %t.4503 to i64, !dbg !11
  %t.4505 = mul i64 %t.4504, 128, !dbg !11
  %t.4506 = add i64 %t.4505, %t.733, !dbg !11
  %t.4507 = icmp ult i64 %t.4506, %out_n1, !dbg !11
  %t.4508 = mul i64 %t.4501, %out_s0, !dbg !11
  %t.4509 = add i64 %out_off, %t.4508, !dbg !11
  %t.4510 = mul i64 %t.4506, %out_s1, !dbg !11
  %t.4511 = add i64 %t.4509, %t.4510, !dbg !11
  %t.4512 = mul i64 %t.4511, 4, !dbg !11
  %t.4513 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4512, !dbg !11
  %t.4514 = bitcast i8 addrspace(1)* %t.4513 to float addrspace(1)*, !dbg !11
  %t.4515 = load <64 x float>, <64 x float>* %acc.simd.21.slot, !dbg !11
  %t.4516 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.4517 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.4515, float addrspace(1)* %t.4514, <2 x i64> %t.4516, <2 x i64> %t.4517, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.4497, !dbg !11
choose.missed.4496:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4518 = load <64 x float>, <64 x float>* %acc.simd.21.slot, !dbg !11
  %t.4519 = mul i64 %t.713, 32, !dbg !11
  %t.4520 = mul i64 0, 4, !dbg !11
  %t.4521 = add i64 %t.4519, %t.4520, !dbg !11
  %t.4522 = lshr i64 %t.4521, 2, !dbg !11
  %t.4523 = and i64 %t.4521, 3, !dbg !11
  %t.4524 = shl i64 %t.4522, 2, !dbg !11
  %t.4525 = add i64 %t.4524, %t.4523, !dbg !11
  %t.4526 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4525, !dbg !11
  %t.4527 = bitcast i8 addrspace(3)* %t.4526 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.4518, float addrspace(3)* %t.4527, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4528 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.4529 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.4530 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4531 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4532 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4533 = mul i32 %t.4529, %t.4531, !dbg !11
  %t.4534 = mul i32 %t.4530, %t.4531, !dbg !11
  %t.4535 = mul i32 %t.4534, %t.4532, !dbg !11
  %t.4536 = add i32 %t.4528, %t.4533, !dbg !11
  %t.4537 = add i32 %t.4536, %t.4535, !dbg !11
  %t.4538 = zext i32 %t.4537 to i64, !dbg !11
  %t.4539 = and i64 %t.4538, 31, !dbg !11
  %t.4540 = lshr i64 %t.4538, 5, !dbg !11
  %t.4541 = add i64 %t.4539, 0, !dbg !11
  %t.4542 = lshr i64 %t.4541, 3, !dbg !11
  %t.4543 = and i64 %t.4541, 7, !dbg !11
  %t.4544 = add i64 %t.713, %t.4542, !dbg !11
  %t.4545 = mul i64 %t.4544, 32, !dbg !11
  %t.4546 = mul i64 %t.4543, 4, !dbg !11
  %t.4547 = add i64 %t.4545, %t.4546, !dbg !11
  %t.4548 = lshr i64 %t.4547, 2, !dbg !11
  %t.4549 = and i64 %t.4547, 3, !dbg !11
  %t.4550 = shl i64 %t.4548, 2, !dbg !11
  %t.4551 = add i64 %t.4550, %t.4549, !dbg !11
  %t.4552 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4551, !dbg !11
  %t.4553 = bitcast i8 addrspace(3)* %t.4552 to float addrspace(3)*, !dbg !11
  %t.4554 = add i64 40, %t.4542, !dbg !11
  %t.4555 = add i64 %t.733, %t.4543, !dbg !11
  %t.4556 = load float, float addrspace(3)* %t.4553, align 4, !dbg !11
  %t.4557 = icmp sle i64 %t.714, %t.4554, !dbg !11
  %t.4558 = icmp slt i64 %t.4554, %t.715, !dbg !11
  %t.4559 = icmp sle i64 %t.716, %t.4555, !dbg !11
  %t.4560 = icmp slt i64 %t.4555, %t.717, !dbg !11
  %t.4561 = and i1 %t.4557, %t.4558, !dbg !11
  %t.4562 = and i1 %t.4561, %t.4559, !dbg !11
  %t.4563 = and i1 %t.4562, %t.4560, !dbg !11
  %t.4564 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4565 = zext i32 %t.4564 to i64, !dbg !11
  %t.4566 = mul i64 %t.4565, 128, !dbg !11
  %t.4567 = add i64 %t.4566, %t.4554, !dbg !11
  %t.4568 = icmp ult i64 %t.4567, %out_n0, !dbg !11
  %t.4569 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4570 = zext i32 %t.4569 to i64, !dbg !11
  %t.4571 = mul i64 %t.4570, 128, !dbg !11
  %t.4572 = add i64 %t.4571, %t.4555, !dbg !11
  %t.4573 = icmp ult i64 %t.4572, %out_n1, !dbg !11
  %t.4574 = and i1 %t.4563, %t.4568, !dbg !11
  %t.4575 = and i1 %t.4574, %t.4573, !dbg !11
  br i1 %t.4575, label %guard.taken.4576, label %guard.skip.4577, !dbg !11
guard.taken.4576:
  %t.4578 = mul i64 %t.4567, %out_s0, !dbg !11
  %t.4579 = add i64 %out_off, %t.4578, !dbg !11
  %t.4580 = mul i64 %t.4572, %out_s1, !dbg !11
  %t.4581 = add i64 %t.4579, %t.4580, !dbg !11
  %t.4582 = mul i64 %t.4581, 4, !dbg !11
  %t.4583 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4582, !dbg !11
  %t.4584 = bitcast i8 addrspace(1)* %t.4583 to float addrspace(1)*, !dbg !11
  store float %t.4556, float addrspace(1)* %t.4584, align 4, !dbg !11
  br label %guard.skip.4577, !dbg !11
guard.skip.4577:
  %t.4585 = add i64 %t.4539, 32, !dbg !11
  %t.4586 = lshr i64 %t.4585, 3, !dbg !11
  %t.4587 = and i64 %t.4585, 7, !dbg !11
  %t.4588 = add i64 %t.713, %t.4586, !dbg !11
  %t.4589 = mul i64 %t.4588, 32, !dbg !11
  %t.4590 = mul i64 %t.4587, 4, !dbg !11
  %t.4591 = add i64 %t.4589, %t.4590, !dbg !11
  %t.4592 = lshr i64 %t.4591, 2, !dbg !11
  %t.4593 = and i64 %t.4591, 3, !dbg !11
  %t.4594 = shl i64 %t.4592, 2, !dbg !11
  %t.4595 = add i64 %t.4594, %t.4593, !dbg !11
  %t.4596 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4595, !dbg !11
  %t.4597 = bitcast i8 addrspace(3)* %t.4596 to float addrspace(3)*, !dbg !11
  %t.4598 = add i64 40, %t.4586, !dbg !11
  %t.4599 = add i64 %t.733, %t.4587, !dbg !11
  %t.4600 = load float, float addrspace(3)* %t.4597, align 4, !dbg !11
  %t.4601 = icmp sle i64 %t.714, %t.4598, !dbg !11
  %t.4602 = icmp slt i64 %t.4598, %t.715, !dbg !11
  %t.4603 = icmp sle i64 %t.716, %t.4599, !dbg !11
  %t.4604 = icmp slt i64 %t.4599, %t.717, !dbg !11
  %t.4605 = and i1 %t.4601, %t.4602, !dbg !11
  %t.4606 = and i1 %t.4605, %t.4603, !dbg !11
  %t.4607 = and i1 %t.4606, %t.4604, !dbg !11
  %t.4608 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4609 = zext i32 %t.4608 to i64, !dbg !11
  %t.4610 = mul i64 %t.4609, 128, !dbg !11
  %t.4611 = add i64 %t.4610, %t.4598, !dbg !11
  %t.4612 = icmp ult i64 %t.4611, %out_n0, !dbg !11
  %t.4613 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4614 = zext i32 %t.4613 to i64, !dbg !11
  %t.4615 = mul i64 %t.4614, 128, !dbg !11
  %t.4616 = add i64 %t.4615, %t.4599, !dbg !11
  %t.4617 = icmp ult i64 %t.4616, %out_n1, !dbg !11
  %t.4618 = and i1 %t.4607, %t.4612, !dbg !11
  %t.4619 = and i1 %t.4618, %t.4617, !dbg !11
  br i1 %t.4619, label %guard.taken.4620, label %guard.skip.4621, !dbg !11
guard.taken.4620:
  %t.4622 = mul i64 %t.4611, %out_s0, !dbg !11
  %t.4623 = add i64 %out_off, %t.4622, !dbg !11
  %t.4624 = mul i64 %t.4616, %out_s1, !dbg !11
  %t.4625 = add i64 %t.4623, %t.4624, !dbg !11
  %t.4626 = mul i64 %t.4625, 4, !dbg !11
  %t.4627 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4626, !dbg !11
  %t.4628 = bitcast i8 addrspace(1)* %t.4627 to float addrspace(1)*, !dbg !11
  store float %t.4600, float addrspace(1)* %t.4628, align 4, !dbg !11
  br label %guard.skip.4621, !dbg !11
guard.skip.4621:
  br label %choose.end.4497, !dbg !11
choose.end.4497:
  %t.4629 = add i64 32, 7, !dbg !11
  %t.4630 = add i64 %t.734, 7, !dbg !11
  %t.4631 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4632 = zext i32 %t.4631 to i64, !dbg !11
  %t.4633 = mul i64 %t.4632, 128, !dbg !11
  %t.4634 = add i64 %t.4633, 32, !dbg !11
  %t.4635 = icmp ult i64 %t.4634, %out_n0, !dbg !11
  %t.4636 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4637 = zext i32 %t.4636 to i64, !dbg !11
  %t.4638 = mul i64 %t.4637, 128, !dbg !11
  %t.4639 = add i64 %t.4638, %t.734, !dbg !11
  %t.4640 = icmp ult i64 %t.4639, %out_n1, !dbg !11
  %t.4641 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4642 = zext i32 %t.4641 to i64, !dbg !11
  %t.4643 = mul i64 %t.4642, 128, !dbg !11
  %t.4644 = add i64 %t.4643, %t.4629, !dbg !11
  %t.4645 = icmp ult i64 %t.4644, %out_n0, !dbg !11
  %t.4646 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4647 = zext i32 %t.4646 to i64, !dbg !11
  %t.4648 = mul i64 %t.4647, 128, !dbg !11
  %t.4649 = add i64 %t.4648, %t.4630, !dbg !11
  %t.4650 = icmp ult i64 %t.4649, %out_n1, !dbg !11
  %t.4651 = icmp sle i64 %t.714, 32, !dbg !11
  %t.4652 = icmp slt i64 32, %t.715, !dbg !11
  %t.4653 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.4654 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.4655 = and i1 %t.4651, %t.4652, !dbg !11
  %t.4656 = and i1 %t.4655, %t.4653, !dbg !11
  %t.4657 = and i1 %t.4656, %t.4654, !dbg !11
  %t.4658 = icmp sle i64 %t.714, %t.4629, !dbg !11
  %t.4659 = icmp slt i64 %t.4629, %t.715, !dbg !11
  %t.4660 = icmp sle i64 %t.716, %t.4630, !dbg !11
  %t.4661 = icmp slt i64 %t.4630, %t.717, !dbg !11
  %t.4662 = and i1 %t.4658, %t.4659, !dbg !11
  %t.4663 = and i1 %t.4662, %t.4660, !dbg !11
  %t.4664 = and i1 %t.4663, %t.4661, !dbg !11
  %t.4665 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.4666 = and i1 %t.4635, %t.4640, !dbg !11
  %t.4667 = and i1 %t.4666, %t.4645, !dbg !11
  %t.4668 = and i1 %t.4667, %t.4650, !dbg !11
  %t.4669 = and i1 %t.4668, %t.4657, !dbg !11
  %t.4670 = and i1 %t.4669, %t.4664, !dbg !11
  %t.4671 = and i1 %t.4670, %t.4665, !dbg !11
  br i1 %t.4671, label %choose.taken.4672, label %choose.missed.4673, !dbg !11
choose.taken.4672:
  %t.4675 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4676 = zext i32 %t.4675 to i64, !dbg !11
  %t.4677 = mul i64 %t.4676, 128, !dbg !11
  %t.4678 = add i64 %t.4677, 32, !dbg !11
  %t.4679 = icmp ult i64 %t.4678, %out_n0, !dbg !11
  %t.4680 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4681 = zext i32 %t.4680 to i64, !dbg !11
  %t.4682 = mul i64 %t.4681, 128, !dbg !11
  %t.4683 = add i64 %t.4682, %t.734, !dbg !11
  %t.4684 = icmp ult i64 %t.4683, %out_n1, !dbg !11
  %t.4685 = mul i64 %t.4678, %out_s0, !dbg !11
  %t.4686 = add i64 %out_off, %t.4685, !dbg !11
  %t.4687 = mul i64 %t.4683, %out_s1, !dbg !11
  %t.4688 = add i64 %t.4686, %t.4687, !dbg !11
  %t.4689 = mul i64 %t.4688, 4, !dbg !11
  %t.4690 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4689, !dbg !11
  %t.4691 = bitcast i8 addrspace(1)* %t.4690 to float addrspace(1)*, !dbg !11
  %t.4692 = load <64 x float>, <64 x float>* %acc.simd.22.slot, !dbg !11
  %t.4693 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.4694 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.4692, float addrspace(1)* %t.4691, <2 x i64> %t.4693, <2 x i64> %t.4694, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.4674, !dbg !11
choose.missed.4673:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4695 = load <64 x float>, <64 x float>* %acc.simd.22.slot, !dbg !11
  %t.4696 = mul i64 %t.713, 32, !dbg !11
  %t.4697 = mul i64 0, 4, !dbg !11
  %t.4698 = add i64 %t.4696, %t.4697, !dbg !11
  %t.4699 = lshr i64 %t.4698, 2, !dbg !11
  %t.4700 = and i64 %t.4698, 3, !dbg !11
  %t.4701 = shl i64 %t.4699, 2, !dbg !11
  %t.4702 = add i64 %t.4701, %t.4700, !dbg !11
  %t.4703 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4702, !dbg !11
  %t.4704 = bitcast i8 addrspace(3)* %t.4703 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.4695, float addrspace(3)* %t.4704, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4705 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.4706 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.4707 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4708 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4709 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4710 = mul i32 %t.4706, %t.4708, !dbg !11
  %t.4711 = mul i32 %t.4707, %t.4708, !dbg !11
  %t.4712 = mul i32 %t.4711, %t.4709, !dbg !11
  %t.4713 = add i32 %t.4705, %t.4710, !dbg !11
  %t.4714 = add i32 %t.4713, %t.4712, !dbg !11
  %t.4715 = zext i32 %t.4714 to i64, !dbg !11
  %t.4716 = and i64 %t.4715, 31, !dbg !11
  %t.4717 = lshr i64 %t.4715, 5, !dbg !11
  %t.4718 = add i64 %t.4716, 0, !dbg !11
  %t.4719 = lshr i64 %t.4718, 3, !dbg !11
  %t.4720 = and i64 %t.4718, 7, !dbg !11
  %t.4721 = add i64 %t.713, %t.4719, !dbg !11
  %t.4722 = mul i64 %t.4721, 32, !dbg !11
  %t.4723 = mul i64 %t.4720, 4, !dbg !11
  %t.4724 = add i64 %t.4722, %t.4723, !dbg !11
  %t.4725 = lshr i64 %t.4724, 2, !dbg !11
  %t.4726 = and i64 %t.4724, 3, !dbg !11
  %t.4727 = shl i64 %t.4725, 2, !dbg !11
  %t.4728 = add i64 %t.4727, %t.4726, !dbg !11
  %t.4729 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4728, !dbg !11
  %t.4730 = bitcast i8 addrspace(3)* %t.4729 to float addrspace(3)*, !dbg !11
  %t.4731 = add i64 32, %t.4719, !dbg !11
  %t.4732 = add i64 %t.734, %t.4720, !dbg !11
  %t.4733 = load float, float addrspace(3)* %t.4730, align 4, !dbg !11
  %t.4734 = icmp sle i64 %t.714, %t.4731, !dbg !11
  %t.4735 = icmp slt i64 %t.4731, %t.715, !dbg !11
  %t.4736 = icmp sle i64 %t.716, %t.4732, !dbg !11
  %t.4737 = icmp slt i64 %t.4732, %t.717, !dbg !11
  %t.4738 = and i1 %t.4734, %t.4735, !dbg !11
  %t.4739 = and i1 %t.4738, %t.4736, !dbg !11
  %t.4740 = and i1 %t.4739, %t.4737, !dbg !11
  %t.4741 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4742 = zext i32 %t.4741 to i64, !dbg !11
  %t.4743 = mul i64 %t.4742, 128, !dbg !11
  %t.4744 = add i64 %t.4743, %t.4731, !dbg !11
  %t.4745 = icmp ult i64 %t.4744, %out_n0, !dbg !11
  %t.4746 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4747 = zext i32 %t.4746 to i64, !dbg !11
  %t.4748 = mul i64 %t.4747, 128, !dbg !11
  %t.4749 = add i64 %t.4748, %t.4732, !dbg !11
  %t.4750 = icmp ult i64 %t.4749, %out_n1, !dbg !11
  %t.4751 = and i1 %t.4740, %t.4745, !dbg !11
  %t.4752 = and i1 %t.4751, %t.4750, !dbg !11
  br i1 %t.4752, label %guard.taken.4753, label %guard.skip.4754, !dbg !11
guard.taken.4753:
  %t.4755 = mul i64 %t.4744, %out_s0, !dbg !11
  %t.4756 = add i64 %out_off, %t.4755, !dbg !11
  %t.4757 = mul i64 %t.4749, %out_s1, !dbg !11
  %t.4758 = add i64 %t.4756, %t.4757, !dbg !11
  %t.4759 = mul i64 %t.4758, 4, !dbg !11
  %t.4760 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4759, !dbg !11
  %t.4761 = bitcast i8 addrspace(1)* %t.4760 to float addrspace(1)*, !dbg !11
  store float %t.4733, float addrspace(1)* %t.4761, align 4, !dbg !11
  br label %guard.skip.4754, !dbg !11
guard.skip.4754:
  %t.4762 = add i64 %t.4716, 32, !dbg !11
  %t.4763 = lshr i64 %t.4762, 3, !dbg !11
  %t.4764 = and i64 %t.4762, 7, !dbg !11
  %t.4765 = add i64 %t.713, %t.4763, !dbg !11
  %t.4766 = mul i64 %t.4765, 32, !dbg !11
  %t.4767 = mul i64 %t.4764, 4, !dbg !11
  %t.4768 = add i64 %t.4766, %t.4767, !dbg !11
  %t.4769 = lshr i64 %t.4768, 2, !dbg !11
  %t.4770 = and i64 %t.4768, 3, !dbg !11
  %t.4771 = shl i64 %t.4769, 2, !dbg !11
  %t.4772 = add i64 %t.4771, %t.4770, !dbg !11
  %t.4773 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4772, !dbg !11
  %t.4774 = bitcast i8 addrspace(3)* %t.4773 to float addrspace(3)*, !dbg !11
  %t.4775 = add i64 32, %t.4763, !dbg !11
  %t.4776 = add i64 %t.734, %t.4764, !dbg !11
  %t.4777 = load float, float addrspace(3)* %t.4774, align 4, !dbg !11
  %t.4778 = icmp sle i64 %t.714, %t.4775, !dbg !11
  %t.4779 = icmp slt i64 %t.4775, %t.715, !dbg !11
  %t.4780 = icmp sle i64 %t.716, %t.4776, !dbg !11
  %t.4781 = icmp slt i64 %t.4776, %t.717, !dbg !11
  %t.4782 = and i1 %t.4778, %t.4779, !dbg !11
  %t.4783 = and i1 %t.4782, %t.4780, !dbg !11
  %t.4784 = and i1 %t.4783, %t.4781, !dbg !11
  %t.4785 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4786 = zext i32 %t.4785 to i64, !dbg !11
  %t.4787 = mul i64 %t.4786, 128, !dbg !11
  %t.4788 = add i64 %t.4787, %t.4775, !dbg !11
  %t.4789 = icmp ult i64 %t.4788, %out_n0, !dbg !11
  %t.4790 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4791 = zext i32 %t.4790 to i64, !dbg !11
  %t.4792 = mul i64 %t.4791, 128, !dbg !11
  %t.4793 = add i64 %t.4792, %t.4776, !dbg !11
  %t.4794 = icmp ult i64 %t.4793, %out_n1, !dbg !11
  %t.4795 = and i1 %t.4784, %t.4789, !dbg !11
  %t.4796 = and i1 %t.4795, %t.4794, !dbg !11
  br i1 %t.4796, label %guard.taken.4797, label %guard.skip.4798, !dbg !11
guard.taken.4797:
  %t.4799 = mul i64 %t.4788, %out_s0, !dbg !11
  %t.4800 = add i64 %out_off, %t.4799, !dbg !11
  %t.4801 = mul i64 %t.4793, %out_s1, !dbg !11
  %t.4802 = add i64 %t.4800, %t.4801, !dbg !11
  %t.4803 = mul i64 %t.4802, 4, !dbg !11
  %t.4804 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4803, !dbg !11
  %t.4805 = bitcast i8 addrspace(1)* %t.4804 to float addrspace(1)*, !dbg !11
  store float %t.4777, float addrspace(1)* %t.4805, align 4, !dbg !11
  br label %guard.skip.4798, !dbg !11
guard.skip.4798:
  br label %choose.end.4674, !dbg !11
choose.end.4674:
  %t.4806 = add i64 40, 7, !dbg !11
  %t.4807 = add i64 %t.734, 7, !dbg !11
  %t.4808 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4809 = zext i32 %t.4808 to i64, !dbg !11
  %t.4810 = mul i64 %t.4809, 128, !dbg !11
  %t.4811 = add i64 %t.4810, 40, !dbg !11
  %t.4812 = icmp ult i64 %t.4811, %out_n0, !dbg !11
  %t.4813 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4814 = zext i32 %t.4813 to i64, !dbg !11
  %t.4815 = mul i64 %t.4814, 128, !dbg !11
  %t.4816 = add i64 %t.4815, %t.734, !dbg !11
  %t.4817 = icmp ult i64 %t.4816, %out_n1, !dbg !11
  %t.4818 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4819 = zext i32 %t.4818 to i64, !dbg !11
  %t.4820 = mul i64 %t.4819, 128, !dbg !11
  %t.4821 = add i64 %t.4820, %t.4806, !dbg !11
  %t.4822 = icmp ult i64 %t.4821, %out_n0, !dbg !11
  %t.4823 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4824 = zext i32 %t.4823 to i64, !dbg !11
  %t.4825 = mul i64 %t.4824, 128, !dbg !11
  %t.4826 = add i64 %t.4825, %t.4807, !dbg !11
  %t.4827 = icmp ult i64 %t.4826, %out_n1, !dbg !11
  %t.4828 = icmp sle i64 %t.714, 40, !dbg !11
  %t.4829 = icmp slt i64 40, %t.715, !dbg !11
  %t.4830 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.4831 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.4832 = and i1 %t.4828, %t.4829, !dbg !11
  %t.4833 = and i1 %t.4832, %t.4830, !dbg !11
  %t.4834 = and i1 %t.4833, %t.4831, !dbg !11
  %t.4835 = icmp sle i64 %t.714, %t.4806, !dbg !11
  %t.4836 = icmp slt i64 %t.4806, %t.715, !dbg !11
  %t.4837 = icmp sle i64 %t.716, %t.4807, !dbg !11
  %t.4838 = icmp slt i64 %t.4807, %t.717, !dbg !11
  %t.4839 = and i1 %t.4835, %t.4836, !dbg !11
  %t.4840 = and i1 %t.4839, %t.4837, !dbg !11
  %t.4841 = and i1 %t.4840, %t.4838, !dbg !11
  %t.4842 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.4843 = and i1 %t.4812, %t.4817, !dbg !11
  %t.4844 = and i1 %t.4843, %t.4822, !dbg !11
  %t.4845 = and i1 %t.4844, %t.4827, !dbg !11
  %t.4846 = and i1 %t.4845, %t.4834, !dbg !11
  %t.4847 = and i1 %t.4846, %t.4841, !dbg !11
  %t.4848 = and i1 %t.4847, %t.4842, !dbg !11
  br i1 %t.4848, label %choose.taken.4849, label %choose.missed.4850, !dbg !11
choose.taken.4849:
  %t.4852 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4853 = zext i32 %t.4852 to i64, !dbg !11
  %t.4854 = mul i64 %t.4853, 128, !dbg !11
  %t.4855 = add i64 %t.4854, 40, !dbg !11
  %t.4856 = icmp ult i64 %t.4855, %out_n0, !dbg !11
  %t.4857 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4858 = zext i32 %t.4857 to i64, !dbg !11
  %t.4859 = mul i64 %t.4858, 128, !dbg !11
  %t.4860 = add i64 %t.4859, %t.734, !dbg !11
  %t.4861 = icmp ult i64 %t.4860, %out_n1, !dbg !11
  %t.4862 = mul i64 %t.4855, %out_s0, !dbg !11
  %t.4863 = add i64 %out_off, %t.4862, !dbg !11
  %t.4864 = mul i64 %t.4860, %out_s1, !dbg !11
  %t.4865 = add i64 %t.4863, %t.4864, !dbg !11
  %t.4866 = mul i64 %t.4865, 4, !dbg !11
  %t.4867 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4866, !dbg !11
  %t.4868 = bitcast i8 addrspace(1)* %t.4867 to float addrspace(1)*, !dbg !11
  %t.4869 = load <64 x float>, <64 x float>* %acc.simd.23.slot, !dbg !11
  %t.4870 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.4871 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.4869, float addrspace(1)* %t.4868, <2 x i64> %t.4870, <2 x i64> %t.4871, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.4851, !dbg !11
choose.missed.4850:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4872 = load <64 x float>, <64 x float>* %acc.simd.23.slot, !dbg !11
  %t.4873 = mul i64 %t.713, 32, !dbg !11
  %t.4874 = mul i64 0, 4, !dbg !11
  %t.4875 = add i64 %t.4873, %t.4874, !dbg !11
  %t.4876 = lshr i64 %t.4875, 2, !dbg !11
  %t.4877 = and i64 %t.4875, 3, !dbg !11
  %t.4878 = shl i64 %t.4876, 2, !dbg !11
  %t.4879 = add i64 %t.4878, %t.4877, !dbg !11
  %t.4880 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4879, !dbg !11
  %t.4881 = bitcast i8 addrspace(3)* %t.4880 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.4872, float addrspace(3)* %t.4881, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.4882 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.4883 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.4884 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.4885 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.4886 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.4887 = mul i32 %t.4883, %t.4885, !dbg !11
  %t.4888 = mul i32 %t.4884, %t.4885, !dbg !11
  %t.4889 = mul i32 %t.4888, %t.4886, !dbg !11
  %t.4890 = add i32 %t.4882, %t.4887, !dbg !11
  %t.4891 = add i32 %t.4890, %t.4889, !dbg !11
  %t.4892 = zext i32 %t.4891 to i64, !dbg !11
  %t.4893 = and i64 %t.4892, 31, !dbg !11
  %t.4894 = lshr i64 %t.4892, 5, !dbg !11
  %t.4895 = add i64 %t.4893, 0, !dbg !11
  %t.4896 = lshr i64 %t.4895, 3, !dbg !11
  %t.4897 = and i64 %t.4895, 7, !dbg !11
  %t.4898 = add i64 %t.713, %t.4896, !dbg !11
  %t.4899 = mul i64 %t.4898, 32, !dbg !11
  %t.4900 = mul i64 %t.4897, 4, !dbg !11
  %t.4901 = add i64 %t.4899, %t.4900, !dbg !11
  %t.4902 = lshr i64 %t.4901, 2, !dbg !11
  %t.4903 = and i64 %t.4901, 3, !dbg !11
  %t.4904 = shl i64 %t.4902, 2, !dbg !11
  %t.4905 = add i64 %t.4904, %t.4903, !dbg !11
  %t.4906 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4905, !dbg !11
  %t.4907 = bitcast i8 addrspace(3)* %t.4906 to float addrspace(3)*, !dbg !11
  %t.4908 = add i64 40, %t.4896, !dbg !11
  %t.4909 = add i64 %t.734, %t.4897, !dbg !11
  %t.4910 = load float, float addrspace(3)* %t.4907, align 4, !dbg !11
  %t.4911 = icmp sle i64 %t.714, %t.4908, !dbg !11
  %t.4912 = icmp slt i64 %t.4908, %t.715, !dbg !11
  %t.4913 = icmp sle i64 %t.716, %t.4909, !dbg !11
  %t.4914 = icmp slt i64 %t.4909, %t.717, !dbg !11
  %t.4915 = and i1 %t.4911, %t.4912, !dbg !11
  %t.4916 = and i1 %t.4915, %t.4913, !dbg !11
  %t.4917 = and i1 %t.4916, %t.4914, !dbg !11
  %t.4918 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4919 = zext i32 %t.4918 to i64, !dbg !11
  %t.4920 = mul i64 %t.4919, 128, !dbg !11
  %t.4921 = add i64 %t.4920, %t.4908, !dbg !11
  %t.4922 = icmp ult i64 %t.4921, %out_n0, !dbg !11
  %t.4923 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4924 = zext i32 %t.4923 to i64, !dbg !11
  %t.4925 = mul i64 %t.4924, 128, !dbg !11
  %t.4926 = add i64 %t.4925, %t.4909, !dbg !11
  %t.4927 = icmp ult i64 %t.4926, %out_n1, !dbg !11
  %t.4928 = and i1 %t.4917, %t.4922, !dbg !11
  %t.4929 = and i1 %t.4928, %t.4927, !dbg !11
  br i1 %t.4929, label %guard.taken.4930, label %guard.skip.4931, !dbg !11
guard.taken.4930:
  %t.4932 = mul i64 %t.4921, %out_s0, !dbg !11
  %t.4933 = add i64 %out_off, %t.4932, !dbg !11
  %t.4934 = mul i64 %t.4926, %out_s1, !dbg !11
  %t.4935 = add i64 %t.4933, %t.4934, !dbg !11
  %t.4936 = mul i64 %t.4935, 4, !dbg !11
  %t.4937 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4936, !dbg !11
  %t.4938 = bitcast i8 addrspace(1)* %t.4937 to float addrspace(1)*, !dbg !11
  store float %t.4910, float addrspace(1)* %t.4938, align 4, !dbg !11
  br label %guard.skip.4931, !dbg !11
guard.skip.4931:
  %t.4939 = add i64 %t.4893, 32, !dbg !11
  %t.4940 = lshr i64 %t.4939, 3, !dbg !11
  %t.4941 = and i64 %t.4939, 7, !dbg !11
  %t.4942 = add i64 %t.713, %t.4940, !dbg !11
  %t.4943 = mul i64 %t.4942, 32, !dbg !11
  %t.4944 = mul i64 %t.4941, 4, !dbg !11
  %t.4945 = add i64 %t.4943, %t.4944, !dbg !11
  %t.4946 = lshr i64 %t.4945, 2, !dbg !11
  %t.4947 = and i64 %t.4945, 3, !dbg !11
  %t.4948 = shl i64 %t.4946, 2, !dbg !11
  %t.4949 = add i64 %t.4948, %t.4947, !dbg !11
  %t.4950 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.4949, !dbg !11
  %t.4951 = bitcast i8 addrspace(3)* %t.4950 to float addrspace(3)*, !dbg !11
  %t.4952 = add i64 40, %t.4940, !dbg !11
  %t.4953 = add i64 %t.734, %t.4941, !dbg !11
  %t.4954 = load float, float addrspace(3)* %t.4951, align 4, !dbg !11
  %t.4955 = icmp sle i64 %t.714, %t.4952, !dbg !11
  %t.4956 = icmp slt i64 %t.4952, %t.715, !dbg !11
  %t.4957 = icmp sle i64 %t.716, %t.4953, !dbg !11
  %t.4958 = icmp slt i64 %t.4953, %t.717, !dbg !11
  %t.4959 = and i1 %t.4955, %t.4956, !dbg !11
  %t.4960 = and i1 %t.4959, %t.4957, !dbg !11
  %t.4961 = and i1 %t.4960, %t.4958, !dbg !11
  %t.4962 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4963 = zext i32 %t.4962 to i64, !dbg !11
  %t.4964 = mul i64 %t.4963, 128, !dbg !11
  %t.4965 = add i64 %t.4964, %t.4952, !dbg !11
  %t.4966 = icmp ult i64 %t.4965, %out_n0, !dbg !11
  %t.4967 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4968 = zext i32 %t.4967 to i64, !dbg !11
  %t.4969 = mul i64 %t.4968, 128, !dbg !11
  %t.4970 = add i64 %t.4969, %t.4953, !dbg !11
  %t.4971 = icmp ult i64 %t.4970, %out_n1, !dbg !11
  %t.4972 = and i1 %t.4961, %t.4966, !dbg !11
  %t.4973 = and i1 %t.4972, %t.4971, !dbg !11
  br i1 %t.4973, label %guard.taken.4974, label %guard.skip.4975, !dbg !11
guard.taken.4974:
  %t.4976 = mul i64 %t.4965, %out_s0, !dbg !11
  %t.4977 = add i64 %out_off, %t.4976, !dbg !11
  %t.4978 = mul i64 %t.4970, %out_s1, !dbg !11
  %t.4979 = add i64 %t.4977, %t.4978, !dbg !11
  %t.4980 = mul i64 %t.4979, 4, !dbg !11
  %t.4981 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.4980, !dbg !11
  %t.4982 = bitcast i8 addrspace(1)* %t.4981 to float addrspace(1)*, !dbg !11
  store float %t.4954, float addrspace(1)* %t.4982, align 4, !dbg !11
  br label %guard.skip.4975, !dbg !11
guard.skip.4975:
  br label %choose.end.4851, !dbg !11
choose.end.4851:
  %t.4983 = add i64 48, 7, !dbg !11
  %t.4984 = add i64 %t.731, 7, !dbg !11
  %t.4985 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4986 = zext i32 %t.4985 to i64, !dbg !11
  %t.4987 = mul i64 %t.4986, 128, !dbg !11
  %t.4988 = add i64 %t.4987, 48, !dbg !11
  %t.4989 = icmp ult i64 %t.4988, %out_n0, !dbg !11
  %t.4990 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.4991 = zext i32 %t.4990 to i64, !dbg !11
  %t.4992 = mul i64 %t.4991, 128, !dbg !11
  %t.4993 = add i64 %t.4992, %t.731, !dbg !11
  %t.4994 = icmp ult i64 %t.4993, %out_n1, !dbg !11
  %t.4995 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.4996 = zext i32 %t.4995 to i64, !dbg !11
  %t.4997 = mul i64 %t.4996, 128, !dbg !11
  %t.4998 = add i64 %t.4997, %t.4983, !dbg !11
  %t.4999 = icmp ult i64 %t.4998, %out_n0, !dbg !11
  %t.5000 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5001 = zext i32 %t.5000 to i64, !dbg !11
  %t.5002 = mul i64 %t.5001, 128, !dbg !11
  %t.5003 = add i64 %t.5002, %t.4984, !dbg !11
  %t.5004 = icmp ult i64 %t.5003, %out_n1, !dbg !11
  %t.5005 = icmp sle i64 %t.714, 48, !dbg !11
  %t.5006 = icmp slt i64 48, %t.715, !dbg !11
  %t.5007 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.5008 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.5009 = and i1 %t.5005, %t.5006, !dbg !11
  %t.5010 = and i1 %t.5009, %t.5007, !dbg !11
  %t.5011 = and i1 %t.5010, %t.5008, !dbg !11
  %t.5012 = icmp sle i64 %t.714, %t.4983, !dbg !11
  %t.5013 = icmp slt i64 %t.4983, %t.715, !dbg !11
  %t.5014 = icmp sle i64 %t.716, %t.4984, !dbg !11
  %t.5015 = icmp slt i64 %t.4984, %t.717, !dbg !11
  %t.5016 = and i1 %t.5012, %t.5013, !dbg !11
  %t.5017 = and i1 %t.5016, %t.5014, !dbg !11
  %t.5018 = and i1 %t.5017, %t.5015, !dbg !11
  %t.5019 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5020 = and i1 %t.4989, %t.4994, !dbg !11
  %t.5021 = and i1 %t.5020, %t.4999, !dbg !11
  %t.5022 = and i1 %t.5021, %t.5004, !dbg !11
  %t.5023 = and i1 %t.5022, %t.5011, !dbg !11
  %t.5024 = and i1 %t.5023, %t.5018, !dbg !11
  %t.5025 = and i1 %t.5024, %t.5019, !dbg !11
  br i1 %t.5025, label %choose.taken.5026, label %choose.missed.5027, !dbg !11
choose.taken.5026:
  %t.5029 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5030 = zext i32 %t.5029 to i64, !dbg !11
  %t.5031 = mul i64 %t.5030, 128, !dbg !11
  %t.5032 = add i64 %t.5031, 48, !dbg !11
  %t.5033 = icmp ult i64 %t.5032, %out_n0, !dbg !11
  %t.5034 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5035 = zext i32 %t.5034 to i64, !dbg !11
  %t.5036 = mul i64 %t.5035, 128, !dbg !11
  %t.5037 = add i64 %t.5036, %t.731, !dbg !11
  %t.5038 = icmp ult i64 %t.5037, %out_n1, !dbg !11
  %t.5039 = mul i64 %t.5032, %out_s0, !dbg !11
  %t.5040 = add i64 %out_off, %t.5039, !dbg !11
  %t.5041 = mul i64 %t.5037, %out_s1, !dbg !11
  %t.5042 = add i64 %t.5040, %t.5041, !dbg !11
  %t.5043 = mul i64 %t.5042, 4, !dbg !11
  %t.5044 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5043, !dbg !11
  %t.5045 = bitcast i8 addrspace(1)* %t.5044 to float addrspace(1)*, !dbg !11
  %t.5046 = load <64 x float>, <64 x float>* %acc.simd.24.slot, !dbg !11
  %t.5047 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5048 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5046, float addrspace(1)* %t.5045, <2 x i64> %t.5047, <2 x i64> %t.5048, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5028, !dbg !11
choose.missed.5027:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5049 = load <64 x float>, <64 x float>* %acc.simd.24.slot, !dbg !11
  %t.5050 = mul i64 %t.713, 32, !dbg !11
  %t.5051 = mul i64 0, 4, !dbg !11
  %t.5052 = add i64 %t.5050, %t.5051, !dbg !11
  %t.5053 = lshr i64 %t.5052, 2, !dbg !11
  %t.5054 = and i64 %t.5052, 3, !dbg !11
  %t.5055 = shl i64 %t.5053, 2, !dbg !11
  %t.5056 = add i64 %t.5055, %t.5054, !dbg !11
  %t.5057 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5056, !dbg !11
  %t.5058 = bitcast i8 addrspace(3)* %t.5057 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5049, float addrspace(3)* %t.5058, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5059 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5060 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5061 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5062 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5063 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5064 = mul i32 %t.5060, %t.5062, !dbg !11
  %t.5065 = mul i32 %t.5061, %t.5062, !dbg !11
  %t.5066 = mul i32 %t.5065, %t.5063, !dbg !11
  %t.5067 = add i32 %t.5059, %t.5064, !dbg !11
  %t.5068 = add i32 %t.5067, %t.5066, !dbg !11
  %t.5069 = zext i32 %t.5068 to i64, !dbg !11
  %t.5070 = and i64 %t.5069, 31, !dbg !11
  %t.5071 = lshr i64 %t.5069, 5, !dbg !11
  %t.5072 = add i64 %t.5070, 0, !dbg !11
  %t.5073 = lshr i64 %t.5072, 3, !dbg !11
  %t.5074 = and i64 %t.5072, 7, !dbg !11
  %t.5075 = add i64 %t.713, %t.5073, !dbg !11
  %t.5076 = mul i64 %t.5075, 32, !dbg !11
  %t.5077 = mul i64 %t.5074, 4, !dbg !11
  %t.5078 = add i64 %t.5076, %t.5077, !dbg !11
  %t.5079 = lshr i64 %t.5078, 2, !dbg !11
  %t.5080 = and i64 %t.5078, 3, !dbg !11
  %t.5081 = shl i64 %t.5079, 2, !dbg !11
  %t.5082 = add i64 %t.5081, %t.5080, !dbg !11
  %t.5083 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5082, !dbg !11
  %t.5084 = bitcast i8 addrspace(3)* %t.5083 to float addrspace(3)*, !dbg !11
  %t.5085 = add i64 48, %t.5073, !dbg !11
  %t.5086 = add i64 %t.731, %t.5074, !dbg !11
  %t.5087 = load float, float addrspace(3)* %t.5084, align 4, !dbg !11
  %t.5088 = icmp sle i64 %t.714, %t.5085, !dbg !11
  %t.5089 = icmp slt i64 %t.5085, %t.715, !dbg !11
  %t.5090 = icmp sle i64 %t.716, %t.5086, !dbg !11
  %t.5091 = icmp slt i64 %t.5086, %t.717, !dbg !11
  %t.5092 = and i1 %t.5088, %t.5089, !dbg !11
  %t.5093 = and i1 %t.5092, %t.5090, !dbg !11
  %t.5094 = and i1 %t.5093, %t.5091, !dbg !11
  %t.5095 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5096 = zext i32 %t.5095 to i64, !dbg !11
  %t.5097 = mul i64 %t.5096, 128, !dbg !11
  %t.5098 = add i64 %t.5097, %t.5085, !dbg !11
  %t.5099 = icmp ult i64 %t.5098, %out_n0, !dbg !11
  %t.5100 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5101 = zext i32 %t.5100 to i64, !dbg !11
  %t.5102 = mul i64 %t.5101, 128, !dbg !11
  %t.5103 = add i64 %t.5102, %t.5086, !dbg !11
  %t.5104 = icmp ult i64 %t.5103, %out_n1, !dbg !11
  %t.5105 = and i1 %t.5094, %t.5099, !dbg !11
  %t.5106 = and i1 %t.5105, %t.5104, !dbg !11
  br i1 %t.5106, label %guard.taken.5107, label %guard.skip.5108, !dbg !11
guard.taken.5107:
  %t.5109 = mul i64 %t.5098, %out_s0, !dbg !11
  %t.5110 = add i64 %out_off, %t.5109, !dbg !11
  %t.5111 = mul i64 %t.5103, %out_s1, !dbg !11
  %t.5112 = add i64 %t.5110, %t.5111, !dbg !11
  %t.5113 = mul i64 %t.5112, 4, !dbg !11
  %t.5114 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5113, !dbg !11
  %t.5115 = bitcast i8 addrspace(1)* %t.5114 to float addrspace(1)*, !dbg !11
  store float %t.5087, float addrspace(1)* %t.5115, align 4, !dbg !11
  br label %guard.skip.5108, !dbg !11
guard.skip.5108:
  %t.5116 = add i64 %t.5070, 32, !dbg !11
  %t.5117 = lshr i64 %t.5116, 3, !dbg !11
  %t.5118 = and i64 %t.5116, 7, !dbg !11
  %t.5119 = add i64 %t.713, %t.5117, !dbg !11
  %t.5120 = mul i64 %t.5119, 32, !dbg !11
  %t.5121 = mul i64 %t.5118, 4, !dbg !11
  %t.5122 = add i64 %t.5120, %t.5121, !dbg !11
  %t.5123 = lshr i64 %t.5122, 2, !dbg !11
  %t.5124 = and i64 %t.5122, 3, !dbg !11
  %t.5125 = shl i64 %t.5123, 2, !dbg !11
  %t.5126 = add i64 %t.5125, %t.5124, !dbg !11
  %t.5127 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5126, !dbg !11
  %t.5128 = bitcast i8 addrspace(3)* %t.5127 to float addrspace(3)*, !dbg !11
  %t.5129 = add i64 48, %t.5117, !dbg !11
  %t.5130 = add i64 %t.731, %t.5118, !dbg !11
  %t.5131 = load float, float addrspace(3)* %t.5128, align 4, !dbg !11
  %t.5132 = icmp sle i64 %t.714, %t.5129, !dbg !11
  %t.5133 = icmp slt i64 %t.5129, %t.715, !dbg !11
  %t.5134 = icmp sle i64 %t.716, %t.5130, !dbg !11
  %t.5135 = icmp slt i64 %t.5130, %t.717, !dbg !11
  %t.5136 = and i1 %t.5132, %t.5133, !dbg !11
  %t.5137 = and i1 %t.5136, %t.5134, !dbg !11
  %t.5138 = and i1 %t.5137, %t.5135, !dbg !11
  %t.5139 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5140 = zext i32 %t.5139 to i64, !dbg !11
  %t.5141 = mul i64 %t.5140, 128, !dbg !11
  %t.5142 = add i64 %t.5141, %t.5129, !dbg !11
  %t.5143 = icmp ult i64 %t.5142, %out_n0, !dbg !11
  %t.5144 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5145 = zext i32 %t.5144 to i64, !dbg !11
  %t.5146 = mul i64 %t.5145, 128, !dbg !11
  %t.5147 = add i64 %t.5146, %t.5130, !dbg !11
  %t.5148 = icmp ult i64 %t.5147, %out_n1, !dbg !11
  %t.5149 = and i1 %t.5138, %t.5143, !dbg !11
  %t.5150 = and i1 %t.5149, %t.5148, !dbg !11
  br i1 %t.5150, label %guard.taken.5151, label %guard.skip.5152, !dbg !11
guard.taken.5151:
  %t.5153 = mul i64 %t.5142, %out_s0, !dbg !11
  %t.5154 = add i64 %out_off, %t.5153, !dbg !11
  %t.5155 = mul i64 %t.5147, %out_s1, !dbg !11
  %t.5156 = add i64 %t.5154, %t.5155, !dbg !11
  %t.5157 = mul i64 %t.5156, 4, !dbg !11
  %t.5158 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5157, !dbg !11
  %t.5159 = bitcast i8 addrspace(1)* %t.5158 to float addrspace(1)*, !dbg !11
  store float %t.5131, float addrspace(1)* %t.5159, align 4, !dbg !11
  br label %guard.skip.5152, !dbg !11
guard.skip.5152:
  br label %choose.end.5028, !dbg !11
choose.end.5028:
  %t.5160 = add i64 56, 7, !dbg !11
  %t.5161 = add i64 %t.731, 7, !dbg !11
  %t.5162 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5163 = zext i32 %t.5162 to i64, !dbg !11
  %t.5164 = mul i64 %t.5163, 128, !dbg !11
  %t.5165 = add i64 %t.5164, 56, !dbg !11
  %t.5166 = icmp ult i64 %t.5165, %out_n0, !dbg !11
  %t.5167 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5168 = zext i32 %t.5167 to i64, !dbg !11
  %t.5169 = mul i64 %t.5168, 128, !dbg !11
  %t.5170 = add i64 %t.5169, %t.731, !dbg !11
  %t.5171 = icmp ult i64 %t.5170, %out_n1, !dbg !11
  %t.5172 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5173 = zext i32 %t.5172 to i64, !dbg !11
  %t.5174 = mul i64 %t.5173, 128, !dbg !11
  %t.5175 = add i64 %t.5174, %t.5160, !dbg !11
  %t.5176 = icmp ult i64 %t.5175, %out_n0, !dbg !11
  %t.5177 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5178 = zext i32 %t.5177 to i64, !dbg !11
  %t.5179 = mul i64 %t.5178, 128, !dbg !11
  %t.5180 = add i64 %t.5179, %t.5161, !dbg !11
  %t.5181 = icmp ult i64 %t.5180, %out_n1, !dbg !11
  %t.5182 = icmp sle i64 %t.714, 56, !dbg !11
  %t.5183 = icmp slt i64 56, %t.715, !dbg !11
  %t.5184 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.5185 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.5186 = and i1 %t.5182, %t.5183, !dbg !11
  %t.5187 = and i1 %t.5186, %t.5184, !dbg !11
  %t.5188 = and i1 %t.5187, %t.5185, !dbg !11
  %t.5189 = icmp sle i64 %t.714, %t.5160, !dbg !11
  %t.5190 = icmp slt i64 %t.5160, %t.715, !dbg !11
  %t.5191 = icmp sle i64 %t.716, %t.5161, !dbg !11
  %t.5192 = icmp slt i64 %t.5161, %t.717, !dbg !11
  %t.5193 = and i1 %t.5189, %t.5190, !dbg !11
  %t.5194 = and i1 %t.5193, %t.5191, !dbg !11
  %t.5195 = and i1 %t.5194, %t.5192, !dbg !11
  %t.5196 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5197 = and i1 %t.5166, %t.5171, !dbg !11
  %t.5198 = and i1 %t.5197, %t.5176, !dbg !11
  %t.5199 = and i1 %t.5198, %t.5181, !dbg !11
  %t.5200 = and i1 %t.5199, %t.5188, !dbg !11
  %t.5201 = and i1 %t.5200, %t.5195, !dbg !11
  %t.5202 = and i1 %t.5201, %t.5196, !dbg !11
  br i1 %t.5202, label %choose.taken.5203, label %choose.missed.5204, !dbg !11
choose.taken.5203:
  %t.5206 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5207 = zext i32 %t.5206 to i64, !dbg !11
  %t.5208 = mul i64 %t.5207, 128, !dbg !11
  %t.5209 = add i64 %t.5208, 56, !dbg !11
  %t.5210 = icmp ult i64 %t.5209, %out_n0, !dbg !11
  %t.5211 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5212 = zext i32 %t.5211 to i64, !dbg !11
  %t.5213 = mul i64 %t.5212, 128, !dbg !11
  %t.5214 = add i64 %t.5213, %t.731, !dbg !11
  %t.5215 = icmp ult i64 %t.5214, %out_n1, !dbg !11
  %t.5216 = mul i64 %t.5209, %out_s0, !dbg !11
  %t.5217 = add i64 %out_off, %t.5216, !dbg !11
  %t.5218 = mul i64 %t.5214, %out_s1, !dbg !11
  %t.5219 = add i64 %t.5217, %t.5218, !dbg !11
  %t.5220 = mul i64 %t.5219, 4, !dbg !11
  %t.5221 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5220, !dbg !11
  %t.5222 = bitcast i8 addrspace(1)* %t.5221 to float addrspace(1)*, !dbg !11
  %t.5223 = load <64 x float>, <64 x float>* %acc.simd.25.slot, !dbg !11
  %t.5224 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5225 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5223, float addrspace(1)* %t.5222, <2 x i64> %t.5224, <2 x i64> %t.5225, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5205, !dbg !11
choose.missed.5204:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5226 = load <64 x float>, <64 x float>* %acc.simd.25.slot, !dbg !11
  %t.5227 = mul i64 %t.713, 32, !dbg !11
  %t.5228 = mul i64 0, 4, !dbg !11
  %t.5229 = add i64 %t.5227, %t.5228, !dbg !11
  %t.5230 = lshr i64 %t.5229, 2, !dbg !11
  %t.5231 = and i64 %t.5229, 3, !dbg !11
  %t.5232 = shl i64 %t.5230, 2, !dbg !11
  %t.5233 = add i64 %t.5232, %t.5231, !dbg !11
  %t.5234 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5233, !dbg !11
  %t.5235 = bitcast i8 addrspace(3)* %t.5234 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5226, float addrspace(3)* %t.5235, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5236 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5237 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5238 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5239 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5240 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5241 = mul i32 %t.5237, %t.5239, !dbg !11
  %t.5242 = mul i32 %t.5238, %t.5239, !dbg !11
  %t.5243 = mul i32 %t.5242, %t.5240, !dbg !11
  %t.5244 = add i32 %t.5236, %t.5241, !dbg !11
  %t.5245 = add i32 %t.5244, %t.5243, !dbg !11
  %t.5246 = zext i32 %t.5245 to i64, !dbg !11
  %t.5247 = and i64 %t.5246, 31, !dbg !11
  %t.5248 = lshr i64 %t.5246, 5, !dbg !11
  %t.5249 = add i64 %t.5247, 0, !dbg !11
  %t.5250 = lshr i64 %t.5249, 3, !dbg !11
  %t.5251 = and i64 %t.5249, 7, !dbg !11
  %t.5252 = add i64 %t.713, %t.5250, !dbg !11
  %t.5253 = mul i64 %t.5252, 32, !dbg !11
  %t.5254 = mul i64 %t.5251, 4, !dbg !11
  %t.5255 = add i64 %t.5253, %t.5254, !dbg !11
  %t.5256 = lshr i64 %t.5255, 2, !dbg !11
  %t.5257 = and i64 %t.5255, 3, !dbg !11
  %t.5258 = shl i64 %t.5256, 2, !dbg !11
  %t.5259 = add i64 %t.5258, %t.5257, !dbg !11
  %t.5260 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5259, !dbg !11
  %t.5261 = bitcast i8 addrspace(3)* %t.5260 to float addrspace(3)*, !dbg !11
  %t.5262 = add i64 56, %t.5250, !dbg !11
  %t.5263 = add i64 %t.731, %t.5251, !dbg !11
  %t.5264 = load float, float addrspace(3)* %t.5261, align 4, !dbg !11
  %t.5265 = icmp sle i64 %t.714, %t.5262, !dbg !11
  %t.5266 = icmp slt i64 %t.5262, %t.715, !dbg !11
  %t.5267 = icmp sle i64 %t.716, %t.5263, !dbg !11
  %t.5268 = icmp slt i64 %t.5263, %t.717, !dbg !11
  %t.5269 = and i1 %t.5265, %t.5266, !dbg !11
  %t.5270 = and i1 %t.5269, %t.5267, !dbg !11
  %t.5271 = and i1 %t.5270, %t.5268, !dbg !11
  %t.5272 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5273 = zext i32 %t.5272 to i64, !dbg !11
  %t.5274 = mul i64 %t.5273, 128, !dbg !11
  %t.5275 = add i64 %t.5274, %t.5262, !dbg !11
  %t.5276 = icmp ult i64 %t.5275, %out_n0, !dbg !11
  %t.5277 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5278 = zext i32 %t.5277 to i64, !dbg !11
  %t.5279 = mul i64 %t.5278, 128, !dbg !11
  %t.5280 = add i64 %t.5279, %t.5263, !dbg !11
  %t.5281 = icmp ult i64 %t.5280, %out_n1, !dbg !11
  %t.5282 = and i1 %t.5271, %t.5276, !dbg !11
  %t.5283 = and i1 %t.5282, %t.5281, !dbg !11
  br i1 %t.5283, label %guard.taken.5284, label %guard.skip.5285, !dbg !11
guard.taken.5284:
  %t.5286 = mul i64 %t.5275, %out_s0, !dbg !11
  %t.5287 = add i64 %out_off, %t.5286, !dbg !11
  %t.5288 = mul i64 %t.5280, %out_s1, !dbg !11
  %t.5289 = add i64 %t.5287, %t.5288, !dbg !11
  %t.5290 = mul i64 %t.5289, 4, !dbg !11
  %t.5291 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5290, !dbg !11
  %t.5292 = bitcast i8 addrspace(1)* %t.5291 to float addrspace(1)*, !dbg !11
  store float %t.5264, float addrspace(1)* %t.5292, align 4, !dbg !11
  br label %guard.skip.5285, !dbg !11
guard.skip.5285:
  %t.5293 = add i64 %t.5247, 32, !dbg !11
  %t.5294 = lshr i64 %t.5293, 3, !dbg !11
  %t.5295 = and i64 %t.5293, 7, !dbg !11
  %t.5296 = add i64 %t.713, %t.5294, !dbg !11
  %t.5297 = mul i64 %t.5296, 32, !dbg !11
  %t.5298 = mul i64 %t.5295, 4, !dbg !11
  %t.5299 = add i64 %t.5297, %t.5298, !dbg !11
  %t.5300 = lshr i64 %t.5299, 2, !dbg !11
  %t.5301 = and i64 %t.5299, 3, !dbg !11
  %t.5302 = shl i64 %t.5300, 2, !dbg !11
  %t.5303 = add i64 %t.5302, %t.5301, !dbg !11
  %t.5304 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5303, !dbg !11
  %t.5305 = bitcast i8 addrspace(3)* %t.5304 to float addrspace(3)*, !dbg !11
  %t.5306 = add i64 56, %t.5294, !dbg !11
  %t.5307 = add i64 %t.731, %t.5295, !dbg !11
  %t.5308 = load float, float addrspace(3)* %t.5305, align 4, !dbg !11
  %t.5309 = icmp sle i64 %t.714, %t.5306, !dbg !11
  %t.5310 = icmp slt i64 %t.5306, %t.715, !dbg !11
  %t.5311 = icmp sle i64 %t.716, %t.5307, !dbg !11
  %t.5312 = icmp slt i64 %t.5307, %t.717, !dbg !11
  %t.5313 = and i1 %t.5309, %t.5310, !dbg !11
  %t.5314 = and i1 %t.5313, %t.5311, !dbg !11
  %t.5315 = and i1 %t.5314, %t.5312, !dbg !11
  %t.5316 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5317 = zext i32 %t.5316 to i64, !dbg !11
  %t.5318 = mul i64 %t.5317, 128, !dbg !11
  %t.5319 = add i64 %t.5318, %t.5306, !dbg !11
  %t.5320 = icmp ult i64 %t.5319, %out_n0, !dbg !11
  %t.5321 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5322 = zext i32 %t.5321 to i64, !dbg !11
  %t.5323 = mul i64 %t.5322, 128, !dbg !11
  %t.5324 = add i64 %t.5323, %t.5307, !dbg !11
  %t.5325 = icmp ult i64 %t.5324, %out_n1, !dbg !11
  %t.5326 = and i1 %t.5315, %t.5320, !dbg !11
  %t.5327 = and i1 %t.5326, %t.5325, !dbg !11
  br i1 %t.5327, label %guard.taken.5328, label %guard.skip.5329, !dbg !11
guard.taken.5328:
  %t.5330 = mul i64 %t.5319, %out_s0, !dbg !11
  %t.5331 = add i64 %out_off, %t.5330, !dbg !11
  %t.5332 = mul i64 %t.5324, %out_s1, !dbg !11
  %t.5333 = add i64 %t.5331, %t.5332, !dbg !11
  %t.5334 = mul i64 %t.5333, 4, !dbg !11
  %t.5335 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5334, !dbg !11
  %t.5336 = bitcast i8 addrspace(1)* %t.5335 to float addrspace(1)*, !dbg !11
  store float %t.5308, float addrspace(1)* %t.5336, align 4, !dbg !11
  br label %guard.skip.5329, !dbg !11
guard.skip.5329:
  br label %choose.end.5205, !dbg !11
choose.end.5205:
  %t.5337 = add i64 48, 7, !dbg !11
  %t.5338 = add i64 %t.732, 7, !dbg !11
  %t.5339 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5340 = zext i32 %t.5339 to i64, !dbg !11
  %t.5341 = mul i64 %t.5340, 128, !dbg !11
  %t.5342 = add i64 %t.5341, 48, !dbg !11
  %t.5343 = icmp ult i64 %t.5342, %out_n0, !dbg !11
  %t.5344 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5345 = zext i32 %t.5344 to i64, !dbg !11
  %t.5346 = mul i64 %t.5345, 128, !dbg !11
  %t.5347 = add i64 %t.5346, %t.732, !dbg !11
  %t.5348 = icmp ult i64 %t.5347, %out_n1, !dbg !11
  %t.5349 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5350 = zext i32 %t.5349 to i64, !dbg !11
  %t.5351 = mul i64 %t.5350, 128, !dbg !11
  %t.5352 = add i64 %t.5351, %t.5337, !dbg !11
  %t.5353 = icmp ult i64 %t.5352, %out_n0, !dbg !11
  %t.5354 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5355 = zext i32 %t.5354 to i64, !dbg !11
  %t.5356 = mul i64 %t.5355, 128, !dbg !11
  %t.5357 = add i64 %t.5356, %t.5338, !dbg !11
  %t.5358 = icmp ult i64 %t.5357, %out_n1, !dbg !11
  %t.5359 = icmp sle i64 %t.714, 48, !dbg !11
  %t.5360 = icmp slt i64 48, %t.715, !dbg !11
  %t.5361 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.5362 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.5363 = and i1 %t.5359, %t.5360, !dbg !11
  %t.5364 = and i1 %t.5363, %t.5361, !dbg !11
  %t.5365 = and i1 %t.5364, %t.5362, !dbg !11
  %t.5366 = icmp sle i64 %t.714, %t.5337, !dbg !11
  %t.5367 = icmp slt i64 %t.5337, %t.715, !dbg !11
  %t.5368 = icmp sle i64 %t.716, %t.5338, !dbg !11
  %t.5369 = icmp slt i64 %t.5338, %t.717, !dbg !11
  %t.5370 = and i1 %t.5366, %t.5367, !dbg !11
  %t.5371 = and i1 %t.5370, %t.5368, !dbg !11
  %t.5372 = and i1 %t.5371, %t.5369, !dbg !11
  %t.5373 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5374 = and i1 %t.5343, %t.5348, !dbg !11
  %t.5375 = and i1 %t.5374, %t.5353, !dbg !11
  %t.5376 = and i1 %t.5375, %t.5358, !dbg !11
  %t.5377 = and i1 %t.5376, %t.5365, !dbg !11
  %t.5378 = and i1 %t.5377, %t.5372, !dbg !11
  %t.5379 = and i1 %t.5378, %t.5373, !dbg !11
  br i1 %t.5379, label %choose.taken.5380, label %choose.missed.5381, !dbg !11
choose.taken.5380:
  %t.5383 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5384 = zext i32 %t.5383 to i64, !dbg !11
  %t.5385 = mul i64 %t.5384, 128, !dbg !11
  %t.5386 = add i64 %t.5385, 48, !dbg !11
  %t.5387 = icmp ult i64 %t.5386, %out_n0, !dbg !11
  %t.5388 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5389 = zext i32 %t.5388 to i64, !dbg !11
  %t.5390 = mul i64 %t.5389, 128, !dbg !11
  %t.5391 = add i64 %t.5390, %t.732, !dbg !11
  %t.5392 = icmp ult i64 %t.5391, %out_n1, !dbg !11
  %t.5393 = mul i64 %t.5386, %out_s0, !dbg !11
  %t.5394 = add i64 %out_off, %t.5393, !dbg !11
  %t.5395 = mul i64 %t.5391, %out_s1, !dbg !11
  %t.5396 = add i64 %t.5394, %t.5395, !dbg !11
  %t.5397 = mul i64 %t.5396, 4, !dbg !11
  %t.5398 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5397, !dbg !11
  %t.5399 = bitcast i8 addrspace(1)* %t.5398 to float addrspace(1)*, !dbg !11
  %t.5400 = load <64 x float>, <64 x float>* %acc.simd.26.slot, !dbg !11
  %t.5401 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5402 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5400, float addrspace(1)* %t.5399, <2 x i64> %t.5401, <2 x i64> %t.5402, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5382, !dbg !11
choose.missed.5381:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5403 = load <64 x float>, <64 x float>* %acc.simd.26.slot, !dbg !11
  %t.5404 = mul i64 %t.713, 32, !dbg !11
  %t.5405 = mul i64 0, 4, !dbg !11
  %t.5406 = add i64 %t.5404, %t.5405, !dbg !11
  %t.5407 = lshr i64 %t.5406, 2, !dbg !11
  %t.5408 = and i64 %t.5406, 3, !dbg !11
  %t.5409 = shl i64 %t.5407, 2, !dbg !11
  %t.5410 = add i64 %t.5409, %t.5408, !dbg !11
  %t.5411 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5410, !dbg !11
  %t.5412 = bitcast i8 addrspace(3)* %t.5411 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5403, float addrspace(3)* %t.5412, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5413 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5414 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5415 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5416 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5417 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5418 = mul i32 %t.5414, %t.5416, !dbg !11
  %t.5419 = mul i32 %t.5415, %t.5416, !dbg !11
  %t.5420 = mul i32 %t.5419, %t.5417, !dbg !11
  %t.5421 = add i32 %t.5413, %t.5418, !dbg !11
  %t.5422 = add i32 %t.5421, %t.5420, !dbg !11
  %t.5423 = zext i32 %t.5422 to i64, !dbg !11
  %t.5424 = and i64 %t.5423, 31, !dbg !11
  %t.5425 = lshr i64 %t.5423, 5, !dbg !11
  %t.5426 = add i64 %t.5424, 0, !dbg !11
  %t.5427 = lshr i64 %t.5426, 3, !dbg !11
  %t.5428 = and i64 %t.5426, 7, !dbg !11
  %t.5429 = add i64 %t.713, %t.5427, !dbg !11
  %t.5430 = mul i64 %t.5429, 32, !dbg !11
  %t.5431 = mul i64 %t.5428, 4, !dbg !11
  %t.5432 = add i64 %t.5430, %t.5431, !dbg !11
  %t.5433 = lshr i64 %t.5432, 2, !dbg !11
  %t.5434 = and i64 %t.5432, 3, !dbg !11
  %t.5435 = shl i64 %t.5433, 2, !dbg !11
  %t.5436 = add i64 %t.5435, %t.5434, !dbg !11
  %t.5437 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5436, !dbg !11
  %t.5438 = bitcast i8 addrspace(3)* %t.5437 to float addrspace(3)*, !dbg !11
  %t.5439 = add i64 48, %t.5427, !dbg !11
  %t.5440 = add i64 %t.732, %t.5428, !dbg !11
  %t.5441 = load float, float addrspace(3)* %t.5438, align 4, !dbg !11
  %t.5442 = icmp sle i64 %t.714, %t.5439, !dbg !11
  %t.5443 = icmp slt i64 %t.5439, %t.715, !dbg !11
  %t.5444 = icmp sle i64 %t.716, %t.5440, !dbg !11
  %t.5445 = icmp slt i64 %t.5440, %t.717, !dbg !11
  %t.5446 = and i1 %t.5442, %t.5443, !dbg !11
  %t.5447 = and i1 %t.5446, %t.5444, !dbg !11
  %t.5448 = and i1 %t.5447, %t.5445, !dbg !11
  %t.5449 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5450 = zext i32 %t.5449 to i64, !dbg !11
  %t.5451 = mul i64 %t.5450, 128, !dbg !11
  %t.5452 = add i64 %t.5451, %t.5439, !dbg !11
  %t.5453 = icmp ult i64 %t.5452, %out_n0, !dbg !11
  %t.5454 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5455 = zext i32 %t.5454 to i64, !dbg !11
  %t.5456 = mul i64 %t.5455, 128, !dbg !11
  %t.5457 = add i64 %t.5456, %t.5440, !dbg !11
  %t.5458 = icmp ult i64 %t.5457, %out_n1, !dbg !11
  %t.5459 = and i1 %t.5448, %t.5453, !dbg !11
  %t.5460 = and i1 %t.5459, %t.5458, !dbg !11
  br i1 %t.5460, label %guard.taken.5461, label %guard.skip.5462, !dbg !11
guard.taken.5461:
  %t.5463 = mul i64 %t.5452, %out_s0, !dbg !11
  %t.5464 = add i64 %out_off, %t.5463, !dbg !11
  %t.5465 = mul i64 %t.5457, %out_s1, !dbg !11
  %t.5466 = add i64 %t.5464, %t.5465, !dbg !11
  %t.5467 = mul i64 %t.5466, 4, !dbg !11
  %t.5468 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5467, !dbg !11
  %t.5469 = bitcast i8 addrspace(1)* %t.5468 to float addrspace(1)*, !dbg !11
  store float %t.5441, float addrspace(1)* %t.5469, align 4, !dbg !11
  br label %guard.skip.5462, !dbg !11
guard.skip.5462:
  %t.5470 = add i64 %t.5424, 32, !dbg !11
  %t.5471 = lshr i64 %t.5470, 3, !dbg !11
  %t.5472 = and i64 %t.5470, 7, !dbg !11
  %t.5473 = add i64 %t.713, %t.5471, !dbg !11
  %t.5474 = mul i64 %t.5473, 32, !dbg !11
  %t.5475 = mul i64 %t.5472, 4, !dbg !11
  %t.5476 = add i64 %t.5474, %t.5475, !dbg !11
  %t.5477 = lshr i64 %t.5476, 2, !dbg !11
  %t.5478 = and i64 %t.5476, 3, !dbg !11
  %t.5479 = shl i64 %t.5477, 2, !dbg !11
  %t.5480 = add i64 %t.5479, %t.5478, !dbg !11
  %t.5481 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5480, !dbg !11
  %t.5482 = bitcast i8 addrspace(3)* %t.5481 to float addrspace(3)*, !dbg !11
  %t.5483 = add i64 48, %t.5471, !dbg !11
  %t.5484 = add i64 %t.732, %t.5472, !dbg !11
  %t.5485 = load float, float addrspace(3)* %t.5482, align 4, !dbg !11
  %t.5486 = icmp sle i64 %t.714, %t.5483, !dbg !11
  %t.5487 = icmp slt i64 %t.5483, %t.715, !dbg !11
  %t.5488 = icmp sle i64 %t.716, %t.5484, !dbg !11
  %t.5489 = icmp slt i64 %t.5484, %t.717, !dbg !11
  %t.5490 = and i1 %t.5486, %t.5487, !dbg !11
  %t.5491 = and i1 %t.5490, %t.5488, !dbg !11
  %t.5492 = and i1 %t.5491, %t.5489, !dbg !11
  %t.5493 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5494 = zext i32 %t.5493 to i64, !dbg !11
  %t.5495 = mul i64 %t.5494, 128, !dbg !11
  %t.5496 = add i64 %t.5495, %t.5483, !dbg !11
  %t.5497 = icmp ult i64 %t.5496, %out_n0, !dbg !11
  %t.5498 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5499 = zext i32 %t.5498 to i64, !dbg !11
  %t.5500 = mul i64 %t.5499, 128, !dbg !11
  %t.5501 = add i64 %t.5500, %t.5484, !dbg !11
  %t.5502 = icmp ult i64 %t.5501, %out_n1, !dbg !11
  %t.5503 = and i1 %t.5492, %t.5497, !dbg !11
  %t.5504 = and i1 %t.5503, %t.5502, !dbg !11
  br i1 %t.5504, label %guard.taken.5505, label %guard.skip.5506, !dbg !11
guard.taken.5505:
  %t.5507 = mul i64 %t.5496, %out_s0, !dbg !11
  %t.5508 = add i64 %out_off, %t.5507, !dbg !11
  %t.5509 = mul i64 %t.5501, %out_s1, !dbg !11
  %t.5510 = add i64 %t.5508, %t.5509, !dbg !11
  %t.5511 = mul i64 %t.5510, 4, !dbg !11
  %t.5512 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5511, !dbg !11
  %t.5513 = bitcast i8 addrspace(1)* %t.5512 to float addrspace(1)*, !dbg !11
  store float %t.5485, float addrspace(1)* %t.5513, align 4, !dbg !11
  br label %guard.skip.5506, !dbg !11
guard.skip.5506:
  br label %choose.end.5382, !dbg !11
choose.end.5382:
  %t.5514 = add i64 56, 7, !dbg !11
  %t.5515 = add i64 %t.732, 7, !dbg !11
  %t.5516 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5517 = zext i32 %t.5516 to i64, !dbg !11
  %t.5518 = mul i64 %t.5517, 128, !dbg !11
  %t.5519 = add i64 %t.5518, 56, !dbg !11
  %t.5520 = icmp ult i64 %t.5519, %out_n0, !dbg !11
  %t.5521 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5522 = zext i32 %t.5521 to i64, !dbg !11
  %t.5523 = mul i64 %t.5522, 128, !dbg !11
  %t.5524 = add i64 %t.5523, %t.732, !dbg !11
  %t.5525 = icmp ult i64 %t.5524, %out_n1, !dbg !11
  %t.5526 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5527 = zext i32 %t.5526 to i64, !dbg !11
  %t.5528 = mul i64 %t.5527, 128, !dbg !11
  %t.5529 = add i64 %t.5528, %t.5514, !dbg !11
  %t.5530 = icmp ult i64 %t.5529, %out_n0, !dbg !11
  %t.5531 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5532 = zext i32 %t.5531 to i64, !dbg !11
  %t.5533 = mul i64 %t.5532, 128, !dbg !11
  %t.5534 = add i64 %t.5533, %t.5515, !dbg !11
  %t.5535 = icmp ult i64 %t.5534, %out_n1, !dbg !11
  %t.5536 = icmp sle i64 %t.714, 56, !dbg !11
  %t.5537 = icmp slt i64 56, %t.715, !dbg !11
  %t.5538 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.5539 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.5540 = and i1 %t.5536, %t.5537, !dbg !11
  %t.5541 = and i1 %t.5540, %t.5538, !dbg !11
  %t.5542 = and i1 %t.5541, %t.5539, !dbg !11
  %t.5543 = icmp sle i64 %t.714, %t.5514, !dbg !11
  %t.5544 = icmp slt i64 %t.5514, %t.715, !dbg !11
  %t.5545 = icmp sle i64 %t.716, %t.5515, !dbg !11
  %t.5546 = icmp slt i64 %t.5515, %t.717, !dbg !11
  %t.5547 = and i1 %t.5543, %t.5544, !dbg !11
  %t.5548 = and i1 %t.5547, %t.5545, !dbg !11
  %t.5549 = and i1 %t.5548, %t.5546, !dbg !11
  %t.5550 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5551 = and i1 %t.5520, %t.5525, !dbg !11
  %t.5552 = and i1 %t.5551, %t.5530, !dbg !11
  %t.5553 = and i1 %t.5552, %t.5535, !dbg !11
  %t.5554 = and i1 %t.5553, %t.5542, !dbg !11
  %t.5555 = and i1 %t.5554, %t.5549, !dbg !11
  %t.5556 = and i1 %t.5555, %t.5550, !dbg !11
  br i1 %t.5556, label %choose.taken.5557, label %choose.missed.5558, !dbg !11
choose.taken.5557:
  %t.5560 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5561 = zext i32 %t.5560 to i64, !dbg !11
  %t.5562 = mul i64 %t.5561, 128, !dbg !11
  %t.5563 = add i64 %t.5562, 56, !dbg !11
  %t.5564 = icmp ult i64 %t.5563, %out_n0, !dbg !11
  %t.5565 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5566 = zext i32 %t.5565 to i64, !dbg !11
  %t.5567 = mul i64 %t.5566, 128, !dbg !11
  %t.5568 = add i64 %t.5567, %t.732, !dbg !11
  %t.5569 = icmp ult i64 %t.5568, %out_n1, !dbg !11
  %t.5570 = mul i64 %t.5563, %out_s0, !dbg !11
  %t.5571 = add i64 %out_off, %t.5570, !dbg !11
  %t.5572 = mul i64 %t.5568, %out_s1, !dbg !11
  %t.5573 = add i64 %t.5571, %t.5572, !dbg !11
  %t.5574 = mul i64 %t.5573, 4, !dbg !11
  %t.5575 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5574, !dbg !11
  %t.5576 = bitcast i8 addrspace(1)* %t.5575 to float addrspace(1)*, !dbg !11
  %t.5577 = load <64 x float>, <64 x float>* %acc.simd.27.slot, !dbg !11
  %t.5578 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5579 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5577, float addrspace(1)* %t.5576, <2 x i64> %t.5578, <2 x i64> %t.5579, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5559, !dbg !11
choose.missed.5558:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5580 = load <64 x float>, <64 x float>* %acc.simd.27.slot, !dbg !11
  %t.5581 = mul i64 %t.713, 32, !dbg !11
  %t.5582 = mul i64 0, 4, !dbg !11
  %t.5583 = add i64 %t.5581, %t.5582, !dbg !11
  %t.5584 = lshr i64 %t.5583, 2, !dbg !11
  %t.5585 = and i64 %t.5583, 3, !dbg !11
  %t.5586 = shl i64 %t.5584, 2, !dbg !11
  %t.5587 = add i64 %t.5586, %t.5585, !dbg !11
  %t.5588 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5587, !dbg !11
  %t.5589 = bitcast i8 addrspace(3)* %t.5588 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5580, float addrspace(3)* %t.5589, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5590 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5591 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5592 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5593 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5594 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5595 = mul i32 %t.5591, %t.5593, !dbg !11
  %t.5596 = mul i32 %t.5592, %t.5593, !dbg !11
  %t.5597 = mul i32 %t.5596, %t.5594, !dbg !11
  %t.5598 = add i32 %t.5590, %t.5595, !dbg !11
  %t.5599 = add i32 %t.5598, %t.5597, !dbg !11
  %t.5600 = zext i32 %t.5599 to i64, !dbg !11
  %t.5601 = and i64 %t.5600, 31, !dbg !11
  %t.5602 = lshr i64 %t.5600, 5, !dbg !11
  %t.5603 = add i64 %t.5601, 0, !dbg !11
  %t.5604 = lshr i64 %t.5603, 3, !dbg !11
  %t.5605 = and i64 %t.5603, 7, !dbg !11
  %t.5606 = add i64 %t.713, %t.5604, !dbg !11
  %t.5607 = mul i64 %t.5606, 32, !dbg !11
  %t.5608 = mul i64 %t.5605, 4, !dbg !11
  %t.5609 = add i64 %t.5607, %t.5608, !dbg !11
  %t.5610 = lshr i64 %t.5609, 2, !dbg !11
  %t.5611 = and i64 %t.5609, 3, !dbg !11
  %t.5612 = shl i64 %t.5610, 2, !dbg !11
  %t.5613 = add i64 %t.5612, %t.5611, !dbg !11
  %t.5614 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5613, !dbg !11
  %t.5615 = bitcast i8 addrspace(3)* %t.5614 to float addrspace(3)*, !dbg !11
  %t.5616 = add i64 56, %t.5604, !dbg !11
  %t.5617 = add i64 %t.732, %t.5605, !dbg !11
  %t.5618 = load float, float addrspace(3)* %t.5615, align 4, !dbg !11
  %t.5619 = icmp sle i64 %t.714, %t.5616, !dbg !11
  %t.5620 = icmp slt i64 %t.5616, %t.715, !dbg !11
  %t.5621 = icmp sle i64 %t.716, %t.5617, !dbg !11
  %t.5622 = icmp slt i64 %t.5617, %t.717, !dbg !11
  %t.5623 = and i1 %t.5619, %t.5620, !dbg !11
  %t.5624 = and i1 %t.5623, %t.5621, !dbg !11
  %t.5625 = and i1 %t.5624, %t.5622, !dbg !11
  %t.5626 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5627 = zext i32 %t.5626 to i64, !dbg !11
  %t.5628 = mul i64 %t.5627, 128, !dbg !11
  %t.5629 = add i64 %t.5628, %t.5616, !dbg !11
  %t.5630 = icmp ult i64 %t.5629, %out_n0, !dbg !11
  %t.5631 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5632 = zext i32 %t.5631 to i64, !dbg !11
  %t.5633 = mul i64 %t.5632, 128, !dbg !11
  %t.5634 = add i64 %t.5633, %t.5617, !dbg !11
  %t.5635 = icmp ult i64 %t.5634, %out_n1, !dbg !11
  %t.5636 = and i1 %t.5625, %t.5630, !dbg !11
  %t.5637 = and i1 %t.5636, %t.5635, !dbg !11
  br i1 %t.5637, label %guard.taken.5638, label %guard.skip.5639, !dbg !11
guard.taken.5638:
  %t.5640 = mul i64 %t.5629, %out_s0, !dbg !11
  %t.5641 = add i64 %out_off, %t.5640, !dbg !11
  %t.5642 = mul i64 %t.5634, %out_s1, !dbg !11
  %t.5643 = add i64 %t.5641, %t.5642, !dbg !11
  %t.5644 = mul i64 %t.5643, 4, !dbg !11
  %t.5645 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5644, !dbg !11
  %t.5646 = bitcast i8 addrspace(1)* %t.5645 to float addrspace(1)*, !dbg !11
  store float %t.5618, float addrspace(1)* %t.5646, align 4, !dbg !11
  br label %guard.skip.5639, !dbg !11
guard.skip.5639:
  %t.5647 = add i64 %t.5601, 32, !dbg !11
  %t.5648 = lshr i64 %t.5647, 3, !dbg !11
  %t.5649 = and i64 %t.5647, 7, !dbg !11
  %t.5650 = add i64 %t.713, %t.5648, !dbg !11
  %t.5651 = mul i64 %t.5650, 32, !dbg !11
  %t.5652 = mul i64 %t.5649, 4, !dbg !11
  %t.5653 = add i64 %t.5651, %t.5652, !dbg !11
  %t.5654 = lshr i64 %t.5653, 2, !dbg !11
  %t.5655 = and i64 %t.5653, 3, !dbg !11
  %t.5656 = shl i64 %t.5654, 2, !dbg !11
  %t.5657 = add i64 %t.5656, %t.5655, !dbg !11
  %t.5658 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5657, !dbg !11
  %t.5659 = bitcast i8 addrspace(3)* %t.5658 to float addrspace(3)*, !dbg !11
  %t.5660 = add i64 56, %t.5648, !dbg !11
  %t.5661 = add i64 %t.732, %t.5649, !dbg !11
  %t.5662 = load float, float addrspace(3)* %t.5659, align 4, !dbg !11
  %t.5663 = icmp sle i64 %t.714, %t.5660, !dbg !11
  %t.5664 = icmp slt i64 %t.5660, %t.715, !dbg !11
  %t.5665 = icmp sle i64 %t.716, %t.5661, !dbg !11
  %t.5666 = icmp slt i64 %t.5661, %t.717, !dbg !11
  %t.5667 = and i1 %t.5663, %t.5664, !dbg !11
  %t.5668 = and i1 %t.5667, %t.5665, !dbg !11
  %t.5669 = and i1 %t.5668, %t.5666, !dbg !11
  %t.5670 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5671 = zext i32 %t.5670 to i64, !dbg !11
  %t.5672 = mul i64 %t.5671, 128, !dbg !11
  %t.5673 = add i64 %t.5672, %t.5660, !dbg !11
  %t.5674 = icmp ult i64 %t.5673, %out_n0, !dbg !11
  %t.5675 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5676 = zext i32 %t.5675 to i64, !dbg !11
  %t.5677 = mul i64 %t.5676, 128, !dbg !11
  %t.5678 = add i64 %t.5677, %t.5661, !dbg !11
  %t.5679 = icmp ult i64 %t.5678, %out_n1, !dbg !11
  %t.5680 = and i1 %t.5669, %t.5674, !dbg !11
  %t.5681 = and i1 %t.5680, %t.5679, !dbg !11
  br i1 %t.5681, label %guard.taken.5682, label %guard.skip.5683, !dbg !11
guard.taken.5682:
  %t.5684 = mul i64 %t.5673, %out_s0, !dbg !11
  %t.5685 = add i64 %out_off, %t.5684, !dbg !11
  %t.5686 = mul i64 %t.5678, %out_s1, !dbg !11
  %t.5687 = add i64 %t.5685, %t.5686, !dbg !11
  %t.5688 = mul i64 %t.5687, 4, !dbg !11
  %t.5689 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5688, !dbg !11
  %t.5690 = bitcast i8 addrspace(1)* %t.5689 to float addrspace(1)*, !dbg !11
  store float %t.5662, float addrspace(1)* %t.5690, align 4, !dbg !11
  br label %guard.skip.5683, !dbg !11
guard.skip.5683:
  br label %choose.end.5559, !dbg !11
choose.end.5559:
  %t.5691 = add i64 48, 7, !dbg !11
  %t.5692 = add i64 %t.733, 7, !dbg !11
  %t.5693 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5694 = zext i32 %t.5693 to i64, !dbg !11
  %t.5695 = mul i64 %t.5694, 128, !dbg !11
  %t.5696 = add i64 %t.5695, 48, !dbg !11
  %t.5697 = icmp ult i64 %t.5696, %out_n0, !dbg !11
  %t.5698 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5699 = zext i32 %t.5698 to i64, !dbg !11
  %t.5700 = mul i64 %t.5699, 128, !dbg !11
  %t.5701 = add i64 %t.5700, %t.733, !dbg !11
  %t.5702 = icmp ult i64 %t.5701, %out_n1, !dbg !11
  %t.5703 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5704 = zext i32 %t.5703 to i64, !dbg !11
  %t.5705 = mul i64 %t.5704, 128, !dbg !11
  %t.5706 = add i64 %t.5705, %t.5691, !dbg !11
  %t.5707 = icmp ult i64 %t.5706, %out_n0, !dbg !11
  %t.5708 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5709 = zext i32 %t.5708 to i64, !dbg !11
  %t.5710 = mul i64 %t.5709, 128, !dbg !11
  %t.5711 = add i64 %t.5710, %t.5692, !dbg !11
  %t.5712 = icmp ult i64 %t.5711, %out_n1, !dbg !11
  %t.5713 = icmp sle i64 %t.714, 48, !dbg !11
  %t.5714 = icmp slt i64 48, %t.715, !dbg !11
  %t.5715 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.5716 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.5717 = and i1 %t.5713, %t.5714, !dbg !11
  %t.5718 = and i1 %t.5717, %t.5715, !dbg !11
  %t.5719 = and i1 %t.5718, %t.5716, !dbg !11
  %t.5720 = icmp sle i64 %t.714, %t.5691, !dbg !11
  %t.5721 = icmp slt i64 %t.5691, %t.715, !dbg !11
  %t.5722 = icmp sle i64 %t.716, %t.5692, !dbg !11
  %t.5723 = icmp slt i64 %t.5692, %t.717, !dbg !11
  %t.5724 = and i1 %t.5720, %t.5721, !dbg !11
  %t.5725 = and i1 %t.5724, %t.5722, !dbg !11
  %t.5726 = and i1 %t.5725, %t.5723, !dbg !11
  %t.5727 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5728 = and i1 %t.5697, %t.5702, !dbg !11
  %t.5729 = and i1 %t.5728, %t.5707, !dbg !11
  %t.5730 = and i1 %t.5729, %t.5712, !dbg !11
  %t.5731 = and i1 %t.5730, %t.5719, !dbg !11
  %t.5732 = and i1 %t.5731, %t.5726, !dbg !11
  %t.5733 = and i1 %t.5732, %t.5727, !dbg !11
  br i1 %t.5733, label %choose.taken.5734, label %choose.missed.5735, !dbg !11
choose.taken.5734:
  %t.5737 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5738 = zext i32 %t.5737 to i64, !dbg !11
  %t.5739 = mul i64 %t.5738, 128, !dbg !11
  %t.5740 = add i64 %t.5739, 48, !dbg !11
  %t.5741 = icmp ult i64 %t.5740, %out_n0, !dbg !11
  %t.5742 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5743 = zext i32 %t.5742 to i64, !dbg !11
  %t.5744 = mul i64 %t.5743, 128, !dbg !11
  %t.5745 = add i64 %t.5744, %t.733, !dbg !11
  %t.5746 = icmp ult i64 %t.5745, %out_n1, !dbg !11
  %t.5747 = mul i64 %t.5740, %out_s0, !dbg !11
  %t.5748 = add i64 %out_off, %t.5747, !dbg !11
  %t.5749 = mul i64 %t.5745, %out_s1, !dbg !11
  %t.5750 = add i64 %t.5748, %t.5749, !dbg !11
  %t.5751 = mul i64 %t.5750, 4, !dbg !11
  %t.5752 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5751, !dbg !11
  %t.5753 = bitcast i8 addrspace(1)* %t.5752 to float addrspace(1)*, !dbg !11
  %t.5754 = load <64 x float>, <64 x float>* %acc.simd.28.slot, !dbg !11
  %t.5755 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5756 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5754, float addrspace(1)* %t.5753, <2 x i64> %t.5755, <2 x i64> %t.5756, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5736, !dbg !11
choose.missed.5735:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5757 = load <64 x float>, <64 x float>* %acc.simd.28.slot, !dbg !11
  %t.5758 = mul i64 %t.713, 32, !dbg !11
  %t.5759 = mul i64 0, 4, !dbg !11
  %t.5760 = add i64 %t.5758, %t.5759, !dbg !11
  %t.5761 = lshr i64 %t.5760, 2, !dbg !11
  %t.5762 = and i64 %t.5760, 3, !dbg !11
  %t.5763 = shl i64 %t.5761, 2, !dbg !11
  %t.5764 = add i64 %t.5763, %t.5762, !dbg !11
  %t.5765 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5764, !dbg !11
  %t.5766 = bitcast i8 addrspace(3)* %t.5765 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5757, float addrspace(3)* %t.5766, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5767 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5768 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5769 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5770 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5771 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5772 = mul i32 %t.5768, %t.5770, !dbg !11
  %t.5773 = mul i32 %t.5769, %t.5770, !dbg !11
  %t.5774 = mul i32 %t.5773, %t.5771, !dbg !11
  %t.5775 = add i32 %t.5767, %t.5772, !dbg !11
  %t.5776 = add i32 %t.5775, %t.5774, !dbg !11
  %t.5777 = zext i32 %t.5776 to i64, !dbg !11
  %t.5778 = and i64 %t.5777, 31, !dbg !11
  %t.5779 = lshr i64 %t.5777, 5, !dbg !11
  %t.5780 = add i64 %t.5778, 0, !dbg !11
  %t.5781 = lshr i64 %t.5780, 3, !dbg !11
  %t.5782 = and i64 %t.5780, 7, !dbg !11
  %t.5783 = add i64 %t.713, %t.5781, !dbg !11
  %t.5784 = mul i64 %t.5783, 32, !dbg !11
  %t.5785 = mul i64 %t.5782, 4, !dbg !11
  %t.5786 = add i64 %t.5784, %t.5785, !dbg !11
  %t.5787 = lshr i64 %t.5786, 2, !dbg !11
  %t.5788 = and i64 %t.5786, 3, !dbg !11
  %t.5789 = shl i64 %t.5787, 2, !dbg !11
  %t.5790 = add i64 %t.5789, %t.5788, !dbg !11
  %t.5791 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5790, !dbg !11
  %t.5792 = bitcast i8 addrspace(3)* %t.5791 to float addrspace(3)*, !dbg !11
  %t.5793 = add i64 48, %t.5781, !dbg !11
  %t.5794 = add i64 %t.733, %t.5782, !dbg !11
  %t.5795 = load float, float addrspace(3)* %t.5792, align 4, !dbg !11
  %t.5796 = icmp sle i64 %t.714, %t.5793, !dbg !11
  %t.5797 = icmp slt i64 %t.5793, %t.715, !dbg !11
  %t.5798 = icmp sle i64 %t.716, %t.5794, !dbg !11
  %t.5799 = icmp slt i64 %t.5794, %t.717, !dbg !11
  %t.5800 = and i1 %t.5796, %t.5797, !dbg !11
  %t.5801 = and i1 %t.5800, %t.5798, !dbg !11
  %t.5802 = and i1 %t.5801, %t.5799, !dbg !11
  %t.5803 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5804 = zext i32 %t.5803 to i64, !dbg !11
  %t.5805 = mul i64 %t.5804, 128, !dbg !11
  %t.5806 = add i64 %t.5805, %t.5793, !dbg !11
  %t.5807 = icmp ult i64 %t.5806, %out_n0, !dbg !11
  %t.5808 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5809 = zext i32 %t.5808 to i64, !dbg !11
  %t.5810 = mul i64 %t.5809, 128, !dbg !11
  %t.5811 = add i64 %t.5810, %t.5794, !dbg !11
  %t.5812 = icmp ult i64 %t.5811, %out_n1, !dbg !11
  %t.5813 = and i1 %t.5802, %t.5807, !dbg !11
  %t.5814 = and i1 %t.5813, %t.5812, !dbg !11
  br i1 %t.5814, label %guard.taken.5815, label %guard.skip.5816, !dbg !11
guard.taken.5815:
  %t.5817 = mul i64 %t.5806, %out_s0, !dbg !11
  %t.5818 = add i64 %out_off, %t.5817, !dbg !11
  %t.5819 = mul i64 %t.5811, %out_s1, !dbg !11
  %t.5820 = add i64 %t.5818, %t.5819, !dbg !11
  %t.5821 = mul i64 %t.5820, 4, !dbg !11
  %t.5822 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5821, !dbg !11
  %t.5823 = bitcast i8 addrspace(1)* %t.5822 to float addrspace(1)*, !dbg !11
  store float %t.5795, float addrspace(1)* %t.5823, align 4, !dbg !11
  br label %guard.skip.5816, !dbg !11
guard.skip.5816:
  %t.5824 = add i64 %t.5778, 32, !dbg !11
  %t.5825 = lshr i64 %t.5824, 3, !dbg !11
  %t.5826 = and i64 %t.5824, 7, !dbg !11
  %t.5827 = add i64 %t.713, %t.5825, !dbg !11
  %t.5828 = mul i64 %t.5827, 32, !dbg !11
  %t.5829 = mul i64 %t.5826, 4, !dbg !11
  %t.5830 = add i64 %t.5828, %t.5829, !dbg !11
  %t.5831 = lshr i64 %t.5830, 2, !dbg !11
  %t.5832 = and i64 %t.5830, 3, !dbg !11
  %t.5833 = shl i64 %t.5831, 2, !dbg !11
  %t.5834 = add i64 %t.5833, %t.5832, !dbg !11
  %t.5835 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5834, !dbg !11
  %t.5836 = bitcast i8 addrspace(3)* %t.5835 to float addrspace(3)*, !dbg !11
  %t.5837 = add i64 48, %t.5825, !dbg !11
  %t.5838 = add i64 %t.733, %t.5826, !dbg !11
  %t.5839 = load float, float addrspace(3)* %t.5836, align 4, !dbg !11
  %t.5840 = icmp sle i64 %t.714, %t.5837, !dbg !11
  %t.5841 = icmp slt i64 %t.5837, %t.715, !dbg !11
  %t.5842 = icmp sle i64 %t.716, %t.5838, !dbg !11
  %t.5843 = icmp slt i64 %t.5838, %t.717, !dbg !11
  %t.5844 = and i1 %t.5840, %t.5841, !dbg !11
  %t.5845 = and i1 %t.5844, %t.5842, !dbg !11
  %t.5846 = and i1 %t.5845, %t.5843, !dbg !11
  %t.5847 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5848 = zext i32 %t.5847 to i64, !dbg !11
  %t.5849 = mul i64 %t.5848, 128, !dbg !11
  %t.5850 = add i64 %t.5849, %t.5837, !dbg !11
  %t.5851 = icmp ult i64 %t.5850, %out_n0, !dbg !11
  %t.5852 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5853 = zext i32 %t.5852 to i64, !dbg !11
  %t.5854 = mul i64 %t.5853, 128, !dbg !11
  %t.5855 = add i64 %t.5854, %t.5838, !dbg !11
  %t.5856 = icmp ult i64 %t.5855, %out_n1, !dbg !11
  %t.5857 = and i1 %t.5846, %t.5851, !dbg !11
  %t.5858 = and i1 %t.5857, %t.5856, !dbg !11
  br i1 %t.5858, label %guard.taken.5859, label %guard.skip.5860, !dbg !11
guard.taken.5859:
  %t.5861 = mul i64 %t.5850, %out_s0, !dbg !11
  %t.5862 = add i64 %out_off, %t.5861, !dbg !11
  %t.5863 = mul i64 %t.5855, %out_s1, !dbg !11
  %t.5864 = add i64 %t.5862, %t.5863, !dbg !11
  %t.5865 = mul i64 %t.5864, 4, !dbg !11
  %t.5866 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5865, !dbg !11
  %t.5867 = bitcast i8 addrspace(1)* %t.5866 to float addrspace(1)*, !dbg !11
  store float %t.5839, float addrspace(1)* %t.5867, align 4, !dbg !11
  br label %guard.skip.5860, !dbg !11
guard.skip.5860:
  br label %choose.end.5736, !dbg !11
choose.end.5736:
  %t.5868 = add i64 56, 7, !dbg !11
  %t.5869 = add i64 %t.733, 7, !dbg !11
  %t.5870 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5871 = zext i32 %t.5870 to i64, !dbg !11
  %t.5872 = mul i64 %t.5871, 128, !dbg !11
  %t.5873 = add i64 %t.5872, 56, !dbg !11
  %t.5874 = icmp ult i64 %t.5873, %out_n0, !dbg !11
  %t.5875 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5876 = zext i32 %t.5875 to i64, !dbg !11
  %t.5877 = mul i64 %t.5876, 128, !dbg !11
  %t.5878 = add i64 %t.5877, %t.733, !dbg !11
  %t.5879 = icmp ult i64 %t.5878, %out_n1, !dbg !11
  %t.5880 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5881 = zext i32 %t.5880 to i64, !dbg !11
  %t.5882 = mul i64 %t.5881, 128, !dbg !11
  %t.5883 = add i64 %t.5882, %t.5868, !dbg !11
  %t.5884 = icmp ult i64 %t.5883, %out_n0, !dbg !11
  %t.5885 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5886 = zext i32 %t.5885 to i64, !dbg !11
  %t.5887 = mul i64 %t.5886, 128, !dbg !11
  %t.5888 = add i64 %t.5887, %t.5869, !dbg !11
  %t.5889 = icmp ult i64 %t.5888, %out_n1, !dbg !11
  %t.5890 = icmp sle i64 %t.714, 56, !dbg !11
  %t.5891 = icmp slt i64 56, %t.715, !dbg !11
  %t.5892 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.5893 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.5894 = and i1 %t.5890, %t.5891, !dbg !11
  %t.5895 = and i1 %t.5894, %t.5892, !dbg !11
  %t.5896 = and i1 %t.5895, %t.5893, !dbg !11
  %t.5897 = icmp sle i64 %t.714, %t.5868, !dbg !11
  %t.5898 = icmp slt i64 %t.5868, %t.715, !dbg !11
  %t.5899 = icmp sle i64 %t.716, %t.5869, !dbg !11
  %t.5900 = icmp slt i64 %t.5869, %t.717, !dbg !11
  %t.5901 = and i1 %t.5897, %t.5898, !dbg !11
  %t.5902 = and i1 %t.5901, %t.5899, !dbg !11
  %t.5903 = and i1 %t.5902, %t.5900, !dbg !11
  %t.5904 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.5905 = and i1 %t.5874, %t.5879, !dbg !11
  %t.5906 = and i1 %t.5905, %t.5884, !dbg !11
  %t.5907 = and i1 %t.5906, %t.5889, !dbg !11
  %t.5908 = and i1 %t.5907, %t.5896, !dbg !11
  %t.5909 = and i1 %t.5908, %t.5903, !dbg !11
  %t.5910 = and i1 %t.5909, %t.5904, !dbg !11
  br i1 %t.5910, label %choose.taken.5911, label %choose.missed.5912, !dbg !11
choose.taken.5911:
  %t.5914 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5915 = zext i32 %t.5914 to i64, !dbg !11
  %t.5916 = mul i64 %t.5915, 128, !dbg !11
  %t.5917 = add i64 %t.5916, 56, !dbg !11
  %t.5918 = icmp ult i64 %t.5917, %out_n0, !dbg !11
  %t.5919 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5920 = zext i32 %t.5919 to i64, !dbg !11
  %t.5921 = mul i64 %t.5920, 128, !dbg !11
  %t.5922 = add i64 %t.5921, %t.733, !dbg !11
  %t.5923 = icmp ult i64 %t.5922, %out_n1, !dbg !11
  %t.5924 = mul i64 %t.5917, %out_s0, !dbg !11
  %t.5925 = add i64 %out_off, %t.5924, !dbg !11
  %t.5926 = mul i64 %t.5922, %out_s1, !dbg !11
  %t.5927 = add i64 %t.5925, %t.5926, !dbg !11
  %t.5928 = mul i64 %t.5927, 4, !dbg !11
  %t.5929 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5928, !dbg !11
  %t.5930 = bitcast i8 addrspace(1)* %t.5929 to float addrspace(1)*, !dbg !11
  %t.5931 = load <64 x float>, <64 x float>* %acc.simd.29.slot, !dbg !11
  %t.5932 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.5933 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.5931, float addrspace(1)* %t.5930, <2 x i64> %t.5932, <2 x i64> %t.5933, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.5913, !dbg !11
choose.missed.5912:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5934 = load <64 x float>, <64 x float>* %acc.simd.29.slot, !dbg !11
  %t.5935 = mul i64 %t.713, 32, !dbg !11
  %t.5936 = mul i64 0, 4, !dbg !11
  %t.5937 = add i64 %t.5935, %t.5936, !dbg !11
  %t.5938 = lshr i64 %t.5937, 2, !dbg !11
  %t.5939 = and i64 %t.5937, 3, !dbg !11
  %t.5940 = shl i64 %t.5938, 2, !dbg !11
  %t.5941 = add i64 %t.5940, %t.5939, !dbg !11
  %t.5942 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5941, !dbg !11
  %t.5943 = bitcast i8 addrspace(3)* %t.5942 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.5934, float addrspace(3)* %t.5943, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.5944 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.5945 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.5946 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.5947 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.5948 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.5949 = mul i32 %t.5945, %t.5947, !dbg !11
  %t.5950 = mul i32 %t.5946, %t.5947, !dbg !11
  %t.5951 = mul i32 %t.5950, %t.5948, !dbg !11
  %t.5952 = add i32 %t.5944, %t.5949, !dbg !11
  %t.5953 = add i32 %t.5952, %t.5951, !dbg !11
  %t.5954 = zext i32 %t.5953 to i64, !dbg !11
  %t.5955 = and i64 %t.5954, 31, !dbg !11
  %t.5956 = lshr i64 %t.5954, 5, !dbg !11
  %t.5957 = add i64 %t.5955, 0, !dbg !11
  %t.5958 = lshr i64 %t.5957, 3, !dbg !11
  %t.5959 = and i64 %t.5957, 7, !dbg !11
  %t.5960 = add i64 %t.713, %t.5958, !dbg !11
  %t.5961 = mul i64 %t.5960, 32, !dbg !11
  %t.5962 = mul i64 %t.5959, 4, !dbg !11
  %t.5963 = add i64 %t.5961, %t.5962, !dbg !11
  %t.5964 = lshr i64 %t.5963, 2, !dbg !11
  %t.5965 = and i64 %t.5963, 3, !dbg !11
  %t.5966 = shl i64 %t.5964, 2, !dbg !11
  %t.5967 = add i64 %t.5966, %t.5965, !dbg !11
  %t.5968 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.5967, !dbg !11
  %t.5969 = bitcast i8 addrspace(3)* %t.5968 to float addrspace(3)*, !dbg !11
  %t.5970 = add i64 56, %t.5958, !dbg !11
  %t.5971 = add i64 %t.733, %t.5959, !dbg !11
  %t.5972 = load float, float addrspace(3)* %t.5969, align 4, !dbg !11
  %t.5973 = icmp sle i64 %t.714, %t.5970, !dbg !11
  %t.5974 = icmp slt i64 %t.5970, %t.715, !dbg !11
  %t.5975 = icmp sle i64 %t.716, %t.5971, !dbg !11
  %t.5976 = icmp slt i64 %t.5971, %t.717, !dbg !11
  %t.5977 = and i1 %t.5973, %t.5974, !dbg !11
  %t.5978 = and i1 %t.5977, %t.5975, !dbg !11
  %t.5979 = and i1 %t.5978, %t.5976, !dbg !11
  %t.5980 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.5981 = zext i32 %t.5980 to i64, !dbg !11
  %t.5982 = mul i64 %t.5981, 128, !dbg !11
  %t.5983 = add i64 %t.5982, %t.5970, !dbg !11
  %t.5984 = icmp ult i64 %t.5983, %out_n0, !dbg !11
  %t.5985 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.5986 = zext i32 %t.5985 to i64, !dbg !11
  %t.5987 = mul i64 %t.5986, 128, !dbg !11
  %t.5988 = add i64 %t.5987, %t.5971, !dbg !11
  %t.5989 = icmp ult i64 %t.5988, %out_n1, !dbg !11
  %t.5990 = and i1 %t.5979, %t.5984, !dbg !11
  %t.5991 = and i1 %t.5990, %t.5989, !dbg !11
  br i1 %t.5991, label %guard.taken.5992, label %guard.skip.5993, !dbg !11
guard.taken.5992:
  %t.5994 = mul i64 %t.5983, %out_s0, !dbg !11
  %t.5995 = add i64 %out_off, %t.5994, !dbg !11
  %t.5996 = mul i64 %t.5988, %out_s1, !dbg !11
  %t.5997 = add i64 %t.5995, %t.5996, !dbg !11
  %t.5998 = mul i64 %t.5997, 4, !dbg !11
  %t.5999 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.5998, !dbg !11
  %t.6000 = bitcast i8 addrspace(1)* %t.5999 to float addrspace(1)*, !dbg !11
  store float %t.5972, float addrspace(1)* %t.6000, align 4, !dbg !11
  br label %guard.skip.5993, !dbg !11
guard.skip.5993:
  %t.6001 = add i64 %t.5955, 32, !dbg !11
  %t.6002 = lshr i64 %t.6001, 3, !dbg !11
  %t.6003 = and i64 %t.6001, 7, !dbg !11
  %t.6004 = add i64 %t.713, %t.6002, !dbg !11
  %t.6005 = mul i64 %t.6004, 32, !dbg !11
  %t.6006 = mul i64 %t.6003, 4, !dbg !11
  %t.6007 = add i64 %t.6005, %t.6006, !dbg !11
  %t.6008 = lshr i64 %t.6007, 2, !dbg !11
  %t.6009 = and i64 %t.6007, 3, !dbg !11
  %t.6010 = shl i64 %t.6008, 2, !dbg !11
  %t.6011 = add i64 %t.6010, %t.6009, !dbg !11
  %t.6012 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6011, !dbg !11
  %t.6013 = bitcast i8 addrspace(3)* %t.6012 to float addrspace(3)*, !dbg !11
  %t.6014 = add i64 56, %t.6002, !dbg !11
  %t.6015 = add i64 %t.733, %t.6003, !dbg !11
  %t.6016 = load float, float addrspace(3)* %t.6013, align 4, !dbg !11
  %t.6017 = icmp sle i64 %t.714, %t.6014, !dbg !11
  %t.6018 = icmp slt i64 %t.6014, %t.715, !dbg !11
  %t.6019 = icmp sle i64 %t.716, %t.6015, !dbg !11
  %t.6020 = icmp slt i64 %t.6015, %t.717, !dbg !11
  %t.6021 = and i1 %t.6017, %t.6018, !dbg !11
  %t.6022 = and i1 %t.6021, %t.6019, !dbg !11
  %t.6023 = and i1 %t.6022, %t.6020, !dbg !11
  %t.6024 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6025 = zext i32 %t.6024 to i64, !dbg !11
  %t.6026 = mul i64 %t.6025, 128, !dbg !11
  %t.6027 = add i64 %t.6026, %t.6014, !dbg !11
  %t.6028 = icmp ult i64 %t.6027, %out_n0, !dbg !11
  %t.6029 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6030 = zext i32 %t.6029 to i64, !dbg !11
  %t.6031 = mul i64 %t.6030, 128, !dbg !11
  %t.6032 = add i64 %t.6031, %t.6015, !dbg !11
  %t.6033 = icmp ult i64 %t.6032, %out_n1, !dbg !11
  %t.6034 = and i1 %t.6023, %t.6028, !dbg !11
  %t.6035 = and i1 %t.6034, %t.6033, !dbg !11
  br i1 %t.6035, label %guard.taken.6036, label %guard.skip.6037, !dbg !11
guard.taken.6036:
  %t.6038 = mul i64 %t.6027, %out_s0, !dbg !11
  %t.6039 = add i64 %out_off, %t.6038, !dbg !11
  %t.6040 = mul i64 %t.6032, %out_s1, !dbg !11
  %t.6041 = add i64 %t.6039, %t.6040, !dbg !11
  %t.6042 = mul i64 %t.6041, 4, !dbg !11
  %t.6043 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6042, !dbg !11
  %t.6044 = bitcast i8 addrspace(1)* %t.6043 to float addrspace(1)*, !dbg !11
  store float %t.6016, float addrspace(1)* %t.6044, align 4, !dbg !11
  br label %guard.skip.6037, !dbg !11
guard.skip.6037:
  br label %choose.end.5913, !dbg !11
choose.end.5913:
  %t.6045 = add i64 48, 7, !dbg !11
  %t.6046 = add i64 %t.734, 7, !dbg !11
  %t.6047 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6048 = zext i32 %t.6047 to i64, !dbg !11
  %t.6049 = mul i64 %t.6048, 128, !dbg !11
  %t.6050 = add i64 %t.6049, 48, !dbg !11
  %t.6051 = icmp ult i64 %t.6050, %out_n0, !dbg !11
  %t.6052 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6053 = zext i32 %t.6052 to i64, !dbg !11
  %t.6054 = mul i64 %t.6053, 128, !dbg !11
  %t.6055 = add i64 %t.6054, %t.734, !dbg !11
  %t.6056 = icmp ult i64 %t.6055, %out_n1, !dbg !11
  %t.6057 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6058 = zext i32 %t.6057 to i64, !dbg !11
  %t.6059 = mul i64 %t.6058, 128, !dbg !11
  %t.6060 = add i64 %t.6059, %t.6045, !dbg !11
  %t.6061 = icmp ult i64 %t.6060, %out_n0, !dbg !11
  %t.6062 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6063 = zext i32 %t.6062 to i64, !dbg !11
  %t.6064 = mul i64 %t.6063, 128, !dbg !11
  %t.6065 = add i64 %t.6064, %t.6046, !dbg !11
  %t.6066 = icmp ult i64 %t.6065, %out_n1, !dbg !11
  %t.6067 = icmp sle i64 %t.714, 48, !dbg !11
  %t.6068 = icmp slt i64 48, %t.715, !dbg !11
  %t.6069 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.6070 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.6071 = and i1 %t.6067, %t.6068, !dbg !11
  %t.6072 = and i1 %t.6071, %t.6069, !dbg !11
  %t.6073 = and i1 %t.6072, %t.6070, !dbg !11
  %t.6074 = icmp sle i64 %t.714, %t.6045, !dbg !11
  %t.6075 = icmp slt i64 %t.6045, %t.715, !dbg !11
  %t.6076 = icmp sle i64 %t.716, %t.6046, !dbg !11
  %t.6077 = icmp slt i64 %t.6046, %t.717, !dbg !11
  %t.6078 = and i1 %t.6074, %t.6075, !dbg !11
  %t.6079 = and i1 %t.6078, %t.6076, !dbg !11
  %t.6080 = and i1 %t.6079, %t.6077, !dbg !11
  %t.6081 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6082 = and i1 %t.6051, %t.6056, !dbg !11
  %t.6083 = and i1 %t.6082, %t.6061, !dbg !11
  %t.6084 = and i1 %t.6083, %t.6066, !dbg !11
  %t.6085 = and i1 %t.6084, %t.6073, !dbg !11
  %t.6086 = and i1 %t.6085, %t.6080, !dbg !11
  %t.6087 = and i1 %t.6086, %t.6081, !dbg !11
  br i1 %t.6087, label %choose.taken.6088, label %choose.missed.6089, !dbg !11
choose.taken.6088:
  %t.6091 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6092 = zext i32 %t.6091 to i64, !dbg !11
  %t.6093 = mul i64 %t.6092, 128, !dbg !11
  %t.6094 = add i64 %t.6093, 48, !dbg !11
  %t.6095 = icmp ult i64 %t.6094, %out_n0, !dbg !11
  %t.6096 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6097 = zext i32 %t.6096 to i64, !dbg !11
  %t.6098 = mul i64 %t.6097, 128, !dbg !11
  %t.6099 = add i64 %t.6098, %t.734, !dbg !11
  %t.6100 = icmp ult i64 %t.6099, %out_n1, !dbg !11
  %t.6101 = mul i64 %t.6094, %out_s0, !dbg !11
  %t.6102 = add i64 %out_off, %t.6101, !dbg !11
  %t.6103 = mul i64 %t.6099, %out_s1, !dbg !11
  %t.6104 = add i64 %t.6102, %t.6103, !dbg !11
  %t.6105 = mul i64 %t.6104, 4, !dbg !11
  %t.6106 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6105, !dbg !11
  %t.6107 = bitcast i8 addrspace(1)* %t.6106 to float addrspace(1)*, !dbg !11
  %t.6108 = load <64 x float>, <64 x float>* %acc.simd.30.slot, !dbg !11
  %t.6109 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6110 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6108, float addrspace(1)* %t.6107, <2 x i64> %t.6109, <2 x i64> %t.6110, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6090, !dbg !11
choose.missed.6089:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6111 = load <64 x float>, <64 x float>* %acc.simd.30.slot, !dbg !11
  %t.6112 = mul i64 %t.713, 32, !dbg !11
  %t.6113 = mul i64 0, 4, !dbg !11
  %t.6114 = add i64 %t.6112, %t.6113, !dbg !11
  %t.6115 = lshr i64 %t.6114, 2, !dbg !11
  %t.6116 = and i64 %t.6114, 3, !dbg !11
  %t.6117 = shl i64 %t.6115, 2, !dbg !11
  %t.6118 = add i64 %t.6117, %t.6116, !dbg !11
  %t.6119 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6118, !dbg !11
  %t.6120 = bitcast i8 addrspace(3)* %t.6119 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6111, float addrspace(3)* %t.6120, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6121 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.6122 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.6123 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.6124 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.6125 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.6126 = mul i32 %t.6122, %t.6124, !dbg !11
  %t.6127 = mul i32 %t.6123, %t.6124, !dbg !11
  %t.6128 = mul i32 %t.6127, %t.6125, !dbg !11
  %t.6129 = add i32 %t.6121, %t.6126, !dbg !11
  %t.6130 = add i32 %t.6129, %t.6128, !dbg !11
  %t.6131 = zext i32 %t.6130 to i64, !dbg !11
  %t.6132 = and i64 %t.6131, 31, !dbg !11
  %t.6133 = lshr i64 %t.6131, 5, !dbg !11
  %t.6134 = add i64 %t.6132, 0, !dbg !11
  %t.6135 = lshr i64 %t.6134, 3, !dbg !11
  %t.6136 = and i64 %t.6134, 7, !dbg !11
  %t.6137 = add i64 %t.713, %t.6135, !dbg !11
  %t.6138 = mul i64 %t.6137, 32, !dbg !11
  %t.6139 = mul i64 %t.6136, 4, !dbg !11
  %t.6140 = add i64 %t.6138, %t.6139, !dbg !11
  %t.6141 = lshr i64 %t.6140, 2, !dbg !11
  %t.6142 = and i64 %t.6140, 3, !dbg !11
  %t.6143 = shl i64 %t.6141, 2, !dbg !11
  %t.6144 = add i64 %t.6143, %t.6142, !dbg !11
  %t.6145 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6144, !dbg !11
  %t.6146 = bitcast i8 addrspace(3)* %t.6145 to float addrspace(3)*, !dbg !11
  %t.6147 = add i64 48, %t.6135, !dbg !11
  %t.6148 = add i64 %t.734, %t.6136, !dbg !11
  %t.6149 = load float, float addrspace(3)* %t.6146, align 4, !dbg !11
  %t.6150 = icmp sle i64 %t.714, %t.6147, !dbg !11
  %t.6151 = icmp slt i64 %t.6147, %t.715, !dbg !11
  %t.6152 = icmp sle i64 %t.716, %t.6148, !dbg !11
  %t.6153 = icmp slt i64 %t.6148, %t.717, !dbg !11
  %t.6154 = and i1 %t.6150, %t.6151, !dbg !11
  %t.6155 = and i1 %t.6154, %t.6152, !dbg !11
  %t.6156 = and i1 %t.6155, %t.6153, !dbg !11
  %t.6157 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6158 = zext i32 %t.6157 to i64, !dbg !11
  %t.6159 = mul i64 %t.6158, 128, !dbg !11
  %t.6160 = add i64 %t.6159, %t.6147, !dbg !11
  %t.6161 = icmp ult i64 %t.6160, %out_n0, !dbg !11
  %t.6162 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6163 = zext i32 %t.6162 to i64, !dbg !11
  %t.6164 = mul i64 %t.6163, 128, !dbg !11
  %t.6165 = add i64 %t.6164, %t.6148, !dbg !11
  %t.6166 = icmp ult i64 %t.6165, %out_n1, !dbg !11
  %t.6167 = and i1 %t.6156, %t.6161, !dbg !11
  %t.6168 = and i1 %t.6167, %t.6166, !dbg !11
  br i1 %t.6168, label %guard.taken.6169, label %guard.skip.6170, !dbg !11
guard.taken.6169:
  %t.6171 = mul i64 %t.6160, %out_s0, !dbg !11
  %t.6172 = add i64 %out_off, %t.6171, !dbg !11
  %t.6173 = mul i64 %t.6165, %out_s1, !dbg !11
  %t.6174 = add i64 %t.6172, %t.6173, !dbg !11
  %t.6175 = mul i64 %t.6174, 4, !dbg !11
  %t.6176 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6175, !dbg !11
  %t.6177 = bitcast i8 addrspace(1)* %t.6176 to float addrspace(1)*, !dbg !11
  store float %t.6149, float addrspace(1)* %t.6177, align 4, !dbg !11
  br label %guard.skip.6170, !dbg !11
guard.skip.6170:
  %t.6178 = add i64 %t.6132, 32, !dbg !11
  %t.6179 = lshr i64 %t.6178, 3, !dbg !11
  %t.6180 = and i64 %t.6178, 7, !dbg !11
  %t.6181 = add i64 %t.713, %t.6179, !dbg !11
  %t.6182 = mul i64 %t.6181, 32, !dbg !11
  %t.6183 = mul i64 %t.6180, 4, !dbg !11
  %t.6184 = add i64 %t.6182, %t.6183, !dbg !11
  %t.6185 = lshr i64 %t.6184, 2, !dbg !11
  %t.6186 = and i64 %t.6184, 3, !dbg !11
  %t.6187 = shl i64 %t.6185, 2, !dbg !11
  %t.6188 = add i64 %t.6187, %t.6186, !dbg !11
  %t.6189 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6188, !dbg !11
  %t.6190 = bitcast i8 addrspace(3)* %t.6189 to float addrspace(3)*, !dbg !11
  %t.6191 = add i64 48, %t.6179, !dbg !11
  %t.6192 = add i64 %t.734, %t.6180, !dbg !11
  %t.6193 = load float, float addrspace(3)* %t.6190, align 4, !dbg !11
  %t.6194 = icmp sle i64 %t.714, %t.6191, !dbg !11
  %t.6195 = icmp slt i64 %t.6191, %t.715, !dbg !11
  %t.6196 = icmp sle i64 %t.716, %t.6192, !dbg !11
  %t.6197 = icmp slt i64 %t.6192, %t.717, !dbg !11
  %t.6198 = and i1 %t.6194, %t.6195, !dbg !11
  %t.6199 = and i1 %t.6198, %t.6196, !dbg !11
  %t.6200 = and i1 %t.6199, %t.6197, !dbg !11
  %t.6201 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6202 = zext i32 %t.6201 to i64, !dbg !11
  %t.6203 = mul i64 %t.6202, 128, !dbg !11
  %t.6204 = add i64 %t.6203, %t.6191, !dbg !11
  %t.6205 = icmp ult i64 %t.6204, %out_n0, !dbg !11
  %t.6206 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6207 = zext i32 %t.6206 to i64, !dbg !11
  %t.6208 = mul i64 %t.6207, 128, !dbg !11
  %t.6209 = add i64 %t.6208, %t.6192, !dbg !11
  %t.6210 = icmp ult i64 %t.6209, %out_n1, !dbg !11
  %t.6211 = and i1 %t.6200, %t.6205, !dbg !11
  %t.6212 = and i1 %t.6211, %t.6210, !dbg !11
  br i1 %t.6212, label %guard.taken.6213, label %guard.skip.6214, !dbg !11
guard.taken.6213:
  %t.6215 = mul i64 %t.6204, %out_s0, !dbg !11
  %t.6216 = add i64 %out_off, %t.6215, !dbg !11
  %t.6217 = mul i64 %t.6209, %out_s1, !dbg !11
  %t.6218 = add i64 %t.6216, %t.6217, !dbg !11
  %t.6219 = mul i64 %t.6218, 4, !dbg !11
  %t.6220 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6219, !dbg !11
  %t.6221 = bitcast i8 addrspace(1)* %t.6220 to float addrspace(1)*, !dbg !11
  store float %t.6193, float addrspace(1)* %t.6221, align 4, !dbg !11
  br label %guard.skip.6214, !dbg !11
guard.skip.6214:
  br label %choose.end.6090, !dbg !11
choose.end.6090:
  %t.6222 = add i64 56, 7, !dbg !11
  %t.6223 = add i64 %t.734, 7, !dbg !11
  %t.6224 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6225 = zext i32 %t.6224 to i64, !dbg !11
  %t.6226 = mul i64 %t.6225, 128, !dbg !11
  %t.6227 = add i64 %t.6226, 56, !dbg !11
  %t.6228 = icmp ult i64 %t.6227, %out_n0, !dbg !11
  %t.6229 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6230 = zext i32 %t.6229 to i64, !dbg !11
  %t.6231 = mul i64 %t.6230, 128, !dbg !11
  %t.6232 = add i64 %t.6231, %t.734, !dbg !11
  %t.6233 = icmp ult i64 %t.6232, %out_n1, !dbg !11
  %t.6234 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6235 = zext i32 %t.6234 to i64, !dbg !11
  %t.6236 = mul i64 %t.6235, 128, !dbg !11
  %t.6237 = add i64 %t.6236, %t.6222, !dbg !11
  %t.6238 = icmp ult i64 %t.6237, %out_n0, !dbg !11
  %t.6239 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6240 = zext i32 %t.6239 to i64, !dbg !11
  %t.6241 = mul i64 %t.6240, 128, !dbg !11
  %t.6242 = add i64 %t.6241, %t.6223, !dbg !11
  %t.6243 = icmp ult i64 %t.6242, %out_n1, !dbg !11
  %t.6244 = icmp sle i64 %t.714, 56, !dbg !11
  %t.6245 = icmp slt i64 56, %t.715, !dbg !11
  %t.6246 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.6247 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.6248 = and i1 %t.6244, %t.6245, !dbg !11
  %t.6249 = and i1 %t.6248, %t.6246, !dbg !11
  %t.6250 = and i1 %t.6249, %t.6247, !dbg !11
  %t.6251 = icmp sle i64 %t.714, %t.6222, !dbg !11
  %t.6252 = icmp slt i64 %t.6222, %t.715, !dbg !11
  %t.6253 = icmp sle i64 %t.716, %t.6223, !dbg !11
  %t.6254 = icmp slt i64 %t.6223, %t.717, !dbg !11
  %t.6255 = and i1 %t.6251, %t.6252, !dbg !11
  %t.6256 = and i1 %t.6255, %t.6253, !dbg !11
  %t.6257 = and i1 %t.6256, %t.6254, !dbg !11
  %t.6258 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6259 = and i1 %t.6228, %t.6233, !dbg !11
  %t.6260 = and i1 %t.6259, %t.6238, !dbg !11
  %t.6261 = and i1 %t.6260, %t.6243, !dbg !11
  %t.6262 = and i1 %t.6261, %t.6250, !dbg !11
  %t.6263 = and i1 %t.6262, %t.6257, !dbg !11
  %t.6264 = and i1 %t.6263, %t.6258, !dbg !11
  br i1 %t.6264, label %choose.taken.6265, label %choose.missed.6266, !dbg !11
choose.taken.6265:
  %t.6268 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6269 = zext i32 %t.6268 to i64, !dbg !11
  %t.6270 = mul i64 %t.6269, 128, !dbg !11
  %t.6271 = add i64 %t.6270, 56, !dbg !11
  %t.6272 = icmp ult i64 %t.6271, %out_n0, !dbg !11
  %t.6273 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6274 = zext i32 %t.6273 to i64, !dbg !11
  %t.6275 = mul i64 %t.6274, 128, !dbg !11
  %t.6276 = add i64 %t.6275, %t.734, !dbg !11
  %t.6277 = icmp ult i64 %t.6276, %out_n1, !dbg !11
  %t.6278 = mul i64 %t.6271, %out_s0, !dbg !11
  %t.6279 = add i64 %out_off, %t.6278, !dbg !11
  %t.6280 = mul i64 %t.6276, %out_s1, !dbg !11
  %t.6281 = add i64 %t.6279, %t.6280, !dbg !11
  %t.6282 = mul i64 %t.6281, 4, !dbg !11
  %t.6283 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6282, !dbg !11
  %t.6284 = bitcast i8 addrspace(1)* %t.6283 to float addrspace(1)*, !dbg !11
  %t.6285 = load <64 x float>, <64 x float>* %acc.simd.31.slot, !dbg !11
  %t.6286 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6287 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6285, float addrspace(1)* %t.6284, <2 x i64> %t.6286, <2 x i64> %t.6287, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6267, !dbg !11
choose.missed.6266:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6288 = load <64 x float>, <64 x float>* %acc.simd.31.slot, !dbg !11
  %t.6289 = mul i64 %t.713, 32, !dbg !11
  %t.6290 = mul i64 0, 4, !dbg !11
  %t.6291 = add i64 %t.6289, %t.6290, !dbg !11
  %t.6292 = lshr i64 %t.6291, 2, !dbg !11
  %t.6293 = and i64 %t.6291, 3, !dbg !11
  %t.6294 = shl i64 %t.6292, 2, !dbg !11
  %t.6295 = add i64 %t.6294, %t.6293, !dbg !11
  %t.6296 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6295, !dbg !11
  %t.6297 = bitcast i8 addrspace(3)* %t.6296 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6288, float addrspace(3)* %t.6297, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6298 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.6299 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.6300 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.6301 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.6302 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.6303 = mul i32 %t.6299, %t.6301, !dbg !11
  %t.6304 = mul i32 %t.6300, %t.6301, !dbg !11
  %t.6305 = mul i32 %t.6304, %t.6302, !dbg !11
  %t.6306 = add i32 %t.6298, %t.6303, !dbg !11
  %t.6307 = add i32 %t.6306, %t.6305, !dbg !11
  %t.6308 = zext i32 %t.6307 to i64, !dbg !11
  %t.6309 = and i64 %t.6308, 31, !dbg !11
  %t.6310 = lshr i64 %t.6308, 5, !dbg !11
  %t.6311 = add i64 %t.6309, 0, !dbg !11
  %t.6312 = lshr i64 %t.6311, 3, !dbg !11
  %t.6313 = and i64 %t.6311, 7, !dbg !11
  %t.6314 = add i64 %t.713, %t.6312, !dbg !11
  %t.6315 = mul i64 %t.6314, 32, !dbg !11
  %t.6316 = mul i64 %t.6313, 4, !dbg !11
  %t.6317 = add i64 %t.6315, %t.6316, !dbg !11
  %t.6318 = lshr i64 %t.6317, 2, !dbg !11
  %t.6319 = and i64 %t.6317, 3, !dbg !11
  %t.6320 = shl i64 %t.6318, 2, !dbg !11
  %t.6321 = add i64 %t.6320, %t.6319, !dbg !11
  %t.6322 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6321, !dbg !11
  %t.6323 = bitcast i8 addrspace(3)* %t.6322 to float addrspace(3)*, !dbg !11
  %t.6324 = add i64 56, %t.6312, !dbg !11
  %t.6325 = add i64 %t.734, %t.6313, !dbg !11
  %t.6326 = load float, float addrspace(3)* %t.6323, align 4, !dbg !11
  %t.6327 = icmp sle i64 %t.714, %t.6324, !dbg !11
  %t.6328 = icmp slt i64 %t.6324, %t.715, !dbg !11
  %t.6329 = icmp sle i64 %t.716, %t.6325, !dbg !11
  %t.6330 = icmp slt i64 %t.6325, %t.717, !dbg !11
  %t.6331 = and i1 %t.6327, %t.6328, !dbg !11
  %t.6332 = and i1 %t.6331, %t.6329, !dbg !11
  %t.6333 = and i1 %t.6332, %t.6330, !dbg !11
  %t.6334 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6335 = zext i32 %t.6334 to i64, !dbg !11
  %t.6336 = mul i64 %t.6335, 128, !dbg !11
  %t.6337 = add i64 %t.6336, %t.6324, !dbg !11
  %t.6338 = icmp ult i64 %t.6337, %out_n0, !dbg !11
  %t.6339 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6340 = zext i32 %t.6339 to i64, !dbg !11
  %t.6341 = mul i64 %t.6340, 128, !dbg !11
  %t.6342 = add i64 %t.6341, %t.6325, !dbg !11
  %t.6343 = icmp ult i64 %t.6342, %out_n1, !dbg !11
  %t.6344 = and i1 %t.6333, %t.6338, !dbg !11
  %t.6345 = and i1 %t.6344, %t.6343, !dbg !11
  br i1 %t.6345, label %guard.taken.6346, label %guard.skip.6347, !dbg !11
guard.taken.6346:
  %t.6348 = mul i64 %t.6337, %out_s0, !dbg !11
  %t.6349 = add i64 %out_off, %t.6348, !dbg !11
  %t.6350 = mul i64 %t.6342, %out_s1, !dbg !11
  %t.6351 = add i64 %t.6349, %t.6350, !dbg !11
  %t.6352 = mul i64 %t.6351, 4, !dbg !11
  %t.6353 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6352, !dbg !11
  %t.6354 = bitcast i8 addrspace(1)* %t.6353 to float addrspace(1)*, !dbg !11
  store float %t.6326, float addrspace(1)* %t.6354, align 4, !dbg !11
  br label %guard.skip.6347, !dbg !11
guard.skip.6347:
  %t.6355 = add i64 %t.6309, 32, !dbg !11
  %t.6356 = lshr i64 %t.6355, 3, !dbg !11
  %t.6357 = and i64 %t.6355, 7, !dbg !11
  %t.6358 = add i64 %t.713, %t.6356, !dbg !11
  %t.6359 = mul i64 %t.6358, 32, !dbg !11
  %t.6360 = mul i64 %t.6357, 4, !dbg !11
  %t.6361 = add i64 %t.6359, %t.6360, !dbg !11
  %t.6362 = lshr i64 %t.6361, 2, !dbg !11
  %t.6363 = and i64 %t.6361, 3, !dbg !11
  %t.6364 = shl i64 %t.6362, 2, !dbg !11
  %t.6365 = add i64 %t.6364, %t.6363, !dbg !11
  %t.6366 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6365, !dbg !11
  %t.6367 = bitcast i8 addrspace(3)* %t.6366 to float addrspace(3)*, !dbg !11
  %t.6368 = add i64 56, %t.6356, !dbg !11
  %t.6369 = add i64 %t.734, %t.6357, !dbg !11
  %t.6370 = load float, float addrspace(3)* %t.6367, align 4, !dbg !11
  %t.6371 = icmp sle i64 %t.714, %t.6368, !dbg !11
  %t.6372 = icmp slt i64 %t.6368, %t.715, !dbg !11
  %t.6373 = icmp sle i64 %t.716, %t.6369, !dbg !11
  %t.6374 = icmp slt i64 %t.6369, %t.717, !dbg !11
  %t.6375 = and i1 %t.6371, %t.6372, !dbg !11
  %t.6376 = and i1 %t.6375, %t.6373, !dbg !11
  %t.6377 = and i1 %t.6376, %t.6374, !dbg !11
  %t.6378 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6379 = zext i32 %t.6378 to i64, !dbg !11
  %t.6380 = mul i64 %t.6379, 128, !dbg !11
  %t.6381 = add i64 %t.6380, %t.6368, !dbg !11
  %t.6382 = icmp ult i64 %t.6381, %out_n0, !dbg !11
  %t.6383 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6384 = zext i32 %t.6383 to i64, !dbg !11
  %t.6385 = mul i64 %t.6384, 128, !dbg !11
  %t.6386 = add i64 %t.6385, %t.6369, !dbg !11
  %t.6387 = icmp ult i64 %t.6386, %out_n1, !dbg !11
  %t.6388 = and i1 %t.6377, %t.6382, !dbg !11
  %t.6389 = and i1 %t.6388, %t.6387, !dbg !11
  br i1 %t.6389, label %guard.taken.6390, label %guard.skip.6391, !dbg !11
guard.taken.6390:
  %t.6392 = mul i64 %t.6381, %out_s0, !dbg !11
  %t.6393 = add i64 %out_off, %t.6392, !dbg !11
  %t.6394 = mul i64 %t.6386, %out_s1, !dbg !11
  %t.6395 = add i64 %t.6393, %t.6394, !dbg !11
  %t.6396 = mul i64 %t.6395, 4, !dbg !11
  %t.6397 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6396, !dbg !11
  %t.6398 = bitcast i8 addrspace(1)* %t.6397 to float addrspace(1)*, !dbg !11
  store float %t.6370, float addrspace(1)* %t.6398, align 4, !dbg !11
  br label %guard.skip.6391, !dbg !11
guard.skip.6391:
  br label %choose.end.6267, !dbg !11
choose.end.6267:
  %t.6399 = add i64 64, 7, !dbg !11
  %t.6400 = add i64 %t.731, 7, !dbg !11
  %t.6401 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6402 = zext i32 %t.6401 to i64, !dbg !11
  %t.6403 = mul i64 %t.6402, 128, !dbg !11
  %t.6404 = add i64 %t.6403, 64, !dbg !11
  %t.6405 = icmp ult i64 %t.6404, %out_n0, !dbg !11
  %t.6406 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6407 = zext i32 %t.6406 to i64, !dbg !11
  %t.6408 = mul i64 %t.6407, 128, !dbg !11
  %t.6409 = add i64 %t.6408, %t.731, !dbg !11
  %t.6410 = icmp ult i64 %t.6409, %out_n1, !dbg !11
  %t.6411 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6412 = zext i32 %t.6411 to i64, !dbg !11
  %t.6413 = mul i64 %t.6412, 128, !dbg !11
  %t.6414 = add i64 %t.6413, %t.6399, !dbg !11
  %t.6415 = icmp ult i64 %t.6414, %out_n0, !dbg !11
  %t.6416 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6417 = zext i32 %t.6416 to i64, !dbg !11
  %t.6418 = mul i64 %t.6417, 128, !dbg !11
  %t.6419 = add i64 %t.6418, %t.6400, !dbg !11
  %t.6420 = icmp ult i64 %t.6419, %out_n1, !dbg !11
  %t.6421 = icmp sle i64 %t.714, 64, !dbg !11
  %t.6422 = icmp slt i64 64, %t.715, !dbg !11
  %t.6423 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.6424 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.6425 = and i1 %t.6421, %t.6422, !dbg !11
  %t.6426 = and i1 %t.6425, %t.6423, !dbg !11
  %t.6427 = and i1 %t.6426, %t.6424, !dbg !11
  %t.6428 = icmp sle i64 %t.714, %t.6399, !dbg !11
  %t.6429 = icmp slt i64 %t.6399, %t.715, !dbg !11
  %t.6430 = icmp sle i64 %t.716, %t.6400, !dbg !11
  %t.6431 = icmp slt i64 %t.6400, %t.717, !dbg !11
  %t.6432 = and i1 %t.6428, %t.6429, !dbg !11
  %t.6433 = and i1 %t.6432, %t.6430, !dbg !11
  %t.6434 = and i1 %t.6433, %t.6431, !dbg !11
  %t.6435 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6436 = and i1 %t.6405, %t.6410, !dbg !11
  %t.6437 = and i1 %t.6436, %t.6415, !dbg !11
  %t.6438 = and i1 %t.6437, %t.6420, !dbg !11
  %t.6439 = and i1 %t.6438, %t.6427, !dbg !11
  %t.6440 = and i1 %t.6439, %t.6434, !dbg !11
  %t.6441 = and i1 %t.6440, %t.6435, !dbg !11
  br i1 %t.6441, label %choose.taken.6442, label %choose.missed.6443, !dbg !11
choose.taken.6442:
  %t.6445 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6446 = zext i32 %t.6445 to i64, !dbg !11
  %t.6447 = mul i64 %t.6446, 128, !dbg !11
  %t.6448 = add i64 %t.6447, 64, !dbg !11
  %t.6449 = icmp ult i64 %t.6448, %out_n0, !dbg !11
  %t.6450 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6451 = zext i32 %t.6450 to i64, !dbg !11
  %t.6452 = mul i64 %t.6451, 128, !dbg !11
  %t.6453 = add i64 %t.6452, %t.731, !dbg !11
  %t.6454 = icmp ult i64 %t.6453, %out_n1, !dbg !11
  %t.6455 = mul i64 %t.6448, %out_s0, !dbg !11
  %t.6456 = add i64 %out_off, %t.6455, !dbg !11
  %t.6457 = mul i64 %t.6453, %out_s1, !dbg !11
  %t.6458 = add i64 %t.6456, %t.6457, !dbg !11
  %t.6459 = mul i64 %t.6458, 4, !dbg !11
  %t.6460 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6459, !dbg !11
  %t.6461 = bitcast i8 addrspace(1)* %t.6460 to float addrspace(1)*, !dbg !11
  %t.6462 = load <64 x float>, <64 x float>* %acc.simd.32.slot, !dbg !11
  %t.6463 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6464 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6462, float addrspace(1)* %t.6461, <2 x i64> %t.6463, <2 x i64> %t.6464, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6444, !dbg !11
choose.missed.6443:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6465 = load <64 x float>, <64 x float>* %acc.simd.32.slot, !dbg !11
  %t.6466 = mul i64 %t.713, 32, !dbg !11
  %t.6467 = mul i64 0, 4, !dbg !11
  %t.6468 = add i64 %t.6466, %t.6467, !dbg !11
  %t.6469 = lshr i64 %t.6468, 2, !dbg !11
  %t.6470 = and i64 %t.6468, 3, !dbg !11
  %t.6471 = shl i64 %t.6469, 2, !dbg !11
  %t.6472 = add i64 %t.6471, %t.6470, !dbg !11
  %t.6473 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6472, !dbg !11
  %t.6474 = bitcast i8 addrspace(3)* %t.6473 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6465, float addrspace(3)* %t.6474, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6475 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.6476 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.6477 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.6478 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.6479 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.6480 = mul i32 %t.6476, %t.6478, !dbg !11
  %t.6481 = mul i32 %t.6477, %t.6478, !dbg !11
  %t.6482 = mul i32 %t.6481, %t.6479, !dbg !11
  %t.6483 = add i32 %t.6475, %t.6480, !dbg !11
  %t.6484 = add i32 %t.6483, %t.6482, !dbg !11
  %t.6485 = zext i32 %t.6484 to i64, !dbg !11
  %t.6486 = and i64 %t.6485, 31, !dbg !11
  %t.6487 = lshr i64 %t.6485, 5, !dbg !11
  %t.6488 = add i64 %t.6486, 0, !dbg !11
  %t.6489 = lshr i64 %t.6488, 3, !dbg !11
  %t.6490 = and i64 %t.6488, 7, !dbg !11
  %t.6491 = add i64 %t.713, %t.6489, !dbg !11
  %t.6492 = mul i64 %t.6491, 32, !dbg !11
  %t.6493 = mul i64 %t.6490, 4, !dbg !11
  %t.6494 = add i64 %t.6492, %t.6493, !dbg !11
  %t.6495 = lshr i64 %t.6494, 2, !dbg !11
  %t.6496 = and i64 %t.6494, 3, !dbg !11
  %t.6497 = shl i64 %t.6495, 2, !dbg !11
  %t.6498 = add i64 %t.6497, %t.6496, !dbg !11
  %t.6499 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6498, !dbg !11
  %t.6500 = bitcast i8 addrspace(3)* %t.6499 to float addrspace(3)*, !dbg !11
  %t.6501 = add i64 64, %t.6489, !dbg !11
  %t.6502 = add i64 %t.731, %t.6490, !dbg !11
  %t.6503 = load float, float addrspace(3)* %t.6500, align 4, !dbg !11
  %t.6504 = icmp sle i64 %t.714, %t.6501, !dbg !11
  %t.6505 = icmp slt i64 %t.6501, %t.715, !dbg !11
  %t.6506 = icmp sle i64 %t.716, %t.6502, !dbg !11
  %t.6507 = icmp slt i64 %t.6502, %t.717, !dbg !11
  %t.6508 = and i1 %t.6504, %t.6505, !dbg !11
  %t.6509 = and i1 %t.6508, %t.6506, !dbg !11
  %t.6510 = and i1 %t.6509, %t.6507, !dbg !11
  %t.6511 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6512 = zext i32 %t.6511 to i64, !dbg !11
  %t.6513 = mul i64 %t.6512, 128, !dbg !11
  %t.6514 = add i64 %t.6513, %t.6501, !dbg !11
  %t.6515 = icmp ult i64 %t.6514, %out_n0, !dbg !11
  %t.6516 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6517 = zext i32 %t.6516 to i64, !dbg !11
  %t.6518 = mul i64 %t.6517, 128, !dbg !11
  %t.6519 = add i64 %t.6518, %t.6502, !dbg !11
  %t.6520 = icmp ult i64 %t.6519, %out_n1, !dbg !11
  %t.6521 = and i1 %t.6510, %t.6515, !dbg !11
  %t.6522 = and i1 %t.6521, %t.6520, !dbg !11
  br i1 %t.6522, label %guard.taken.6523, label %guard.skip.6524, !dbg !11
guard.taken.6523:
  %t.6525 = mul i64 %t.6514, %out_s0, !dbg !11
  %t.6526 = add i64 %out_off, %t.6525, !dbg !11
  %t.6527 = mul i64 %t.6519, %out_s1, !dbg !11
  %t.6528 = add i64 %t.6526, %t.6527, !dbg !11
  %t.6529 = mul i64 %t.6528, 4, !dbg !11
  %t.6530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6529, !dbg !11
  %t.6531 = bitcast i8 addrspace(1)* %t.6530 to float addrspace(1)*, !dbg !11
  store float %t.6503, float addrspace(1)* %t.6531, align 4, !dbg !11
  br label %guard.skip.6524, !dbg !11
guard.skip.6524:
  %t.6532 = add i64 %t.6486, 32, !dbg !11
  %t.6533 = lshr i64 %t.6532, 3, !dbg !11
  %t.6534 = and i64 %t.6532, 7, !dbg !11
  %t.6535 = add i64 %t.713, %t.6533, !dbg !11
  %t.6536 = mul i64 %t.6535, 32, !dbg !11
  %t.6537 = mul i64 %t.6534, 4, !dbg !11
  %t.6538 = add i64 %t.6536, %t.6537, !dbg !11
  %t.6539 = lshr i64 %t.6538, 2, !dbg !11
  %t.6540 = and i64 %t.6538, 3, !dbg !11
  %t.6541 = shl i64 %t.6539, 2, !dbg !11
  %t.6542 = add i64 %t.6541, %t.6540, !dbg !11
  %t.6543 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6542, !dbg !11
  %t.6544 = bitcast i8 addrspace(3)* %t.6543 to float addrspace(3)*, !dbg !11
  %t.6545 = add i64 64, %t.6533, !dbg !11
  %t.6546 = add i64 %t.731, %t.6534, !dbg !11
  %t.6547 = load float, float addrspace(3)* %t.6544, align 4, !dbg !11
  %t.6548 = icmp sle i64 %t.714, %t.6545, !dbg !11
  %t.6549 = icmp slt i64 %t.6545, %t.715, !dbg !11
  %t.6550 = icmp sle i64 %t.716, %t.6546, !dbg !11
  %t.6551 = icmp slt i64 %t.6546, %t.717, !dbg !11
  %t.6552 = and i1 %t.6548, %t.6549, !dbg !11
  %t.6553 = and i1 %t.6552, %t.6550, !dbg !11
  %t.6554 = and i1 %t.6553, %t.6551, !dbg !11
  %t.6555 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6556 = zext i32 %t.6555 to i64, !dbg !11
  %t.6557 = mul i64 %t.6556, 128, !dbg !11
  %t.6558 = add i64 %t.6557, %t.6545, !dbg !11
  %t.6559 = icmp ult i64 %t.6558, %out_n0, !dbg !11
  %t.6560 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6561 = zext i32 %t.6560 to i64, !dbg !11
  %t.6562 = mul i64 %t.6561, 128, !dbg !11
  %t.6563 = add i64 %t.6562, %t.6546, !dbg !11
  %t.6564 = icmp ult i64 %t.6563, %out_n1, !dbg !11
  %t.6565 = and i1 %t.6554, %t.6559, !dbg !11
  %t.6566 = and i1 %t.6565, %t.6564, !dbg !11
  br i1 %t.6566, label %guard.taken.6567, label %guard.skip.6568, !dbg !11
guard.taken.6567:
  %t.6569 = mul i64 %t.6558, %out_s0, !dbg !11
  %t.6570 = add i64 %out_off, %t.6569, !dbg !11
  %t.6571 = mul i64 %t.6563, %out_s1, !dbg !11
  %t.6572 = add i64 %t.6570, %t.6571, !dbg !11
  %t.6573 = mul i64 %t.6572, 4, !dbg !11
  %t.6574 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6573, !dbg !11
  %t.6575 = bitcast i8 addrspace(1)* %t.6574 to float addrspace(1)*, !dbg !11
  store float %t.6547, float addrspace(1)* %t.6575, align 4, !dbg !11
  br label %guard.skip.6568, !dbg !11
guard.skip.6568:
  br label %choose.end.6444, !dbg !11
choose.end.6444:
  %t.6576 = add i64 72, 7, !dbg !11
  %t.6577 = add i64 %t.731, 7, !dbg !11
  %t.6578 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6579 = zext i32 %t.6578 to i64, !dbg !11
  %t.6580 = mul i64 %t.6579, 128, !dbg !11
  %t.6581 = add i64 %t.6580, 72, !dbg !11
  %t.6582 = icmp ult i64 %t.6581, %out_n0, !dbg !11
  %t.6583 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6584 = zext i32 %t.6583 to i64, !dbg !11
  %t.6585 = mul i64 %t.6584, 128, !dbg !11
  %t.6586 = add i64 %t.6585, %t.731, !dbg !11
  %t.6587 = icmp ult i64 %t.6586, %out_n1, !dbg !11
  %t.6588 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6589 = zext i32 %t.6588 to i64, !dbg !11
  %t.6590 = mul i64 %t.6589, 128, !dbg !11
  %t.6591 = add i64 %t.6590, %t.6576, !dbg !11
  %t.6592 = icmp ult i64 %t.6591, %out_n0, !dbg !11
  %t.6593 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6594 = zext i32 %t.6593 to i64, !dbg !11
  %t.6595 = mul i64 %t.6594, 128, !dbg !11
  %t.6596 = add i64 %t.6595, %t.6577, !dbg !11
  %t.6597 = icmp ult i64 %t.6596, %out_n1, !dbg !11
  %t.6598 = icmp sle i64 %t.714, 72, !dbg !11
  %t.6599 = icmp slt i64 72, %t.715, !dbg !11
  %t.6600 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.6601 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.6602 = and i1 %t.6598, %t.6599, !dbg !11
  %t.6603 = and i1 %t.6602, %t.6600, !dbg !11
  %t.6604 = and i1 %t.6603, %t.6601, !dbg !11
  %t.6605 = icmp sle i64 %t.714, %t.6576, !dbg !11
  %t.6606 = icmp slt i64 %t.6576, %t.715, !dbg !11
  %t.6607 = icmp sle i64 %t.716, %t.6577, !dbg !11
  %t.6608 = icmp slt i64 %t.6577, %t.717, !dbg !11
  %t.6609 = and i1 %t.6605, %t.6606, !dbg !11
  %t.6610 = and i1 %t.6609, %t.6607, !dbg !11
  %t.6611 = and i1 %t.6610, %t.6608, !dbg !11
  %t.6612 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6613 = and i1 %t.6582, %t.6587, !dbg !11
  %t.6614 = and i1 %t.6613, %t.6592, !dbg !11
  %t.6615 = and i1 %t.6614, %t.6597, !dbg !11
  %t.6616 = and i1 %t.6615, %t.6604, !dbg !11
  %t.6617 = and i1 %t.6616, %t.6611, !dbg !11
  %t.6618 = and i1 %t.6617, %t.6612, !dbg !11
  br i1 %t.6618, label %choose.taken.6619, label %choose.missed.6620, !dbg !11
choose.taken.6619:
  %t.6622 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6623 = zext i32 %t.6622 to i64, !dbg !11
  %t.6624 = mul i64 %t.6623, 128, !dbg !11
  %t.6625 = add i64 %t.6624, 72, !dbg !11
  %t.6626 = icmp ult i64 %t.6625, %out_n0, !dbg !11
  %t.6627 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6628 = zext i32 %t.6627 to i64, !dbg !11
  %t.6629 = mul i64 %t.6628, 128, !dbg !11
  %t.6630 = add i64 %t.6629, %t.731, !dbg !11
  %t.6631 = icmp ult i64 %t.6630, %out_n1, !dbg !11
  %t.6632 = mul i64 %t.6625, %out_s0, !dbg !11
  %t.6633 = add i64 %out_off, %t.6632, !dbg !11
  %t.6634 = mul i64 %t.6630, %out_s1, !dbg !11
  %t.6635 = add i64 %t.6633, %t.6634, !dbg !11
  %t.6636 = mul i64 %t.6635, 4, !dbg !11
  %t.6637 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6636, !dbg !11
  %t.6638 = bitcast i8 addrspace(1)* %t.6637 to float addrspace(1)*, !dbg !11
  %t.6639 = load <64 x float>, <64 x float>* %acc.simd.33.slot, !dbg !11
  %t.6640 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6641 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6639, float addrspace(1)* %t.6638, <2 x i64> %t.6640, <2 x i64> %t.6641, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6621, !dbg !11
choose.missed.6620:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6642 = load <64 x float>, <64 x float>* %acc.simd.33.slot, !dbg !11
  %t.6643 = mul i64 %t.713, 32, !dbg !11
  %t.6644 = mul i64 0, 4, !dbg !11
  %t.6645 = add i64 %t.6643, %t.6644, !dbg !11
  %t.6646 = lshr i64 %t.6645, 2, !dbg !11
  %t.6647 = and i64 %t.6645, 3, !dbg !11
  %t.6648 = shl i64 %t.6646, 2, !dbg !11
  %t.6649 = add i64 %t.6648, %t.6647, !dbg !11
  %t.6650 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6649, !dbg !11
  %t.6651 = bitcast i8 addrspace(3)* %t.6650 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6642, float addrspace(3)* %t.6651, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6652 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.6653 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.6654 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.6655 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.6656 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.6657 = mul i32 %t.6653, %t.6655, !dbg !11
  %t.6658 = mul i32 %t.6654, %t.6655, !dbg !11
  %t.6659 = mul i32 %t.6658, %t.6656, !dbg !11
  %t.6660 = add i32 %t.6652, %t.6657, !dbg !11
  %t.6661 = add i32 %t.6660, %t.6659, !dbg !11
  %t.6662 = zext i32 %t.6661 to i64, !dbg !11
  %t.6663 = and i64 %t.6662, 31, !dbg !11
  %t.6664 = lshr i64 %t.6662, 5, !dbg !11
  %t.6665 = add i64 %t.6663, 0, !dbg !11
  %t.6666 = lshr i64 %t.6665, 3, !dbg !11
  %t.6667 = and i64 %t.6665, 7, !dbg !11
  %t.6668 = add i64 %t.713, %t.6666, !dbg !11
  %t.6669 = mul i64 %t.6668, 32, !dbg !11
  %t.6670 = mul i64 %t.6667, 4, !dbg !11
  %t.6671 = add i64 %t.6669, %t.6670, !dbg !11
  %t.6672 = lshr i64 %t.6671, 2, !dbg !11
  %t.6673 = and i64 %t.6671, 3, !dbg !11
  %t.6674 = shl i64 %t.6672, 2, !dbg !11
  %t.6675 = add i64 %t.6674, %t.6673, !dbg !11
  %t.6676 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6675, !dbg !11
  %t.6677 = bitcast i8 addrspace(3)* %t.6676 to float addrspace(3)*, !dbg !11
  %t.6678 = add i64 72, %t.6666, !dbg !11
  %t.6679 = add i64 %t.731, %t.6667, !dbg !11
  %t.6680 = load float, float addrspace(3)* %t.6677, align 4, !dbg !11
  %t.6681 = icmp sle i64 %t.714, %t.6678, !dbg !11
  %t.6682 = icmp slt i64 %t.6678, %t.715, !dbg !11
  %t.6683 = icmp sle i64 %t.716, %t.6679, !dbg !11
  %t.6684 = icmp slt i64 %t.6679, %t.717, !dbg !11
  %t.6685 = and i1 %t.6681, %t.6682, !dbg !11
  %t.6686 = and i1 %t.6685, %t.6683, !dbg !11
  %t.6687 = and i1 %t.6686, %t.6684, !dbg !11
  %t.6688 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6689 = zext i32 %t.6688 to i64, !dbg !11
  %t.6690 = mul i64 %t.6689, 128, !dbg !11
  %t.6691 = add i64 %t.6690, %t.6678, !dbg !11
  %t.6692 = icmp ult i64 %t.6691, %out_n0, !dbg !11
  %t.6693 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6694 = zext i32 %t.6693 to i64, !dbg !11
  %t.6695 = mul i64 %t.6694, 128, !dbg !11
  %t.6696 = add i64 %t.6695, %t.6679, !dbg !11
  %t.6697 = icmp ult i64 %t.6696, %out_n1, !dbg !11
  %t.6698 = and i1 %t.6687, %t.6692, !dbg !11
  %t.6699 = and i1 %t.6698, %t.6697, !dbg !11
  br i1 %t.6699, label %guard.taken.6700, label %guard.skip.6701, !dbg !11
guard.taken.6700:
  %t.6702 = mul i64 %t.6691, %out_s0, !dbg !11
  %t.6703 = add i64 %out_off, %t.6702, !dbg !11
  %t.6704 = mul i64 %t.6696, %out_s1, !dbg !11
  %t.6705 = add i64 %t.6703, %t.6704, !dbg !11
  %t.6706 = mul i64 %t.6705, 4, !dbg !11
  %t.6707 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6706, !dbg !11
  %t.6708 = bitcast i8 addrspace(1)* %t.6707 to float addrspace(1)*, !dbg !11
  store float %t.6680, float addrspace(1)* %t.6708, align 4, !dbg !11
  br label %guard.skip.6701, !dbg !11
guard.skip.6701:
  %t.6709 = add i64 %t.6663, 32, !dbg !11
  %t.6710 = lshr i64 %t.6709, 3, !dbg !11
  %t.6711 = and i64 %t.6709, 7, !dbg !11
  %t.6712 = add i64 %t.713, %t.6710, !dbg !11
  %t.6713 = mul i64 %t.6712, 32, !dbg !11
  %t.6714 = mul i64 %t.6711, 4, !dbg !11
  %t.6715 = add i64 %t.6713, %t.6714, !dbg !11
  %t.6716 = lshr i64 %t.6715, 2, !dbg !11
  %t.6717 = and i64 %t.6715, 3, !dbg !11
  %t.6718 = shl i64 %t.6716, 2, !dbg !11
  %t.6719 = add i64 %t.6718, %t.6717, !dbg !11
  %t.6720 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6719, !dbg !11
  %t.6721 = bitcast i8 addrspace(3)* %t.6720 to float addrspace(3)*, !dbg !11
  %t.6722 = add i64 72, %t.6710, !dbg !11
  %t.6723 = add i64 %t.731, %t.6711, !dbg !11
  %t.6724 = load float, float addrspace(3)* %t.6721, align 4, !dbg !11
  %t.6725 = icmp sle i64 %t.714, %t.6722, !dbg !11
  %t.6726 = icmp slt i64 %t.6722, %t.715, !dbg !11
  %t.6727 = icmp sle i64 %t.716, %t.6723, !dbg !11
  %t.6728 = icmp slt i64 %t.6723, %t.717, !dbg !11
  %t.6729 = and i1 %t.6725, %t.6726, !dbg !11
  %t.6730 = and i1 %t.6729, %t.6727, !dbg !11
  %t.6731 = and i1 %t.6730, %t.6728, !dbg !11
  %t.6732 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6733 = zext i32 %t.6732 to i64, !dbg !11
  %t.6734 = mul i64 %t.6733, 128, !dbg !11
  %t.6735 = add i64 %t.6734, %t.6722, !dbg !11
  %t.6736 = icmp ult i64 %t.6735, %out_n0, !dbg !11
  %t.6737 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6738 = zext i32 %t.6737 to i64, !dbg !11
  %t.6739 = mul i64 %t.6738, 128, !dbg !11
  %t.6740 = add i64 %t.6739, %t.6723, !dbg !11
  %t.6741 = icmp ult i64 %t.6740, %out_n1, !dbg !11
  %t.6742 = and i1 %t.6731, %t.6736, !dbg !11
  %t.6743 = and i1 %t.6742, %t.6741, !dbg !11
  br i1 %t.6743, label %guard.taken.6744, label %guard.skip.6745, !dbg !11
guard.taken.6744:
  %t.6746 = mul i64 %t.6735, %out_s0, !dbg !11
  %t.6747 = add i64 %out_off, %t.6746, !dbg !11
  %t.6748 = mul i64 %t.6740, %out_s1, !dbg !11
  %t.6749 = add i64 %t.6747, %t.6748, !dbg !11
  %t.6750 = mul i64 %t.6749, 4, !dbg !11
  %t.6751 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6750, !dbg !11
  %t.6752 = bitcast i8 addrspace(1)* %t.6751 to float addrspace(1)*, !dbg !11
  store float %t.6724, float addrspace(1)* %t.6752, align 4, !dbg !11
  br label %guard.skip.6745, !dbg !11
guard.skip.6745:
  br label %choose.end.6621, !dbg !11
choose.end.6621:
  %t.6753 = add i64 64, 7, !dbg !11
  %t.6754 = add i64 %t.732, 7, !dbg !11
  %t.6755 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6756 = zext i32 %t.6755 to i64, !dbg !11
  %t.6757 = mul i64 %t.6756, 128, !dbg !11
  %t.6758 = add i64 %t.6757, 64, !dbg !11
  %t.6759 = icmp ult i64 %t.6758, %out_n0, !dbg !11
  %t.6760 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6761 = zext i32 %t.6760 to i64, !dbg !11
  %t.6762 = mul i64 %t.6761, 128, !dbg !11
  %t.6763 = add i64 %t.6762, %t.732, !dbg !11
  %t.6764 = icmp ult i64 %t.6763, %out_n1, !dbg !11
  %t.6765 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6766 = zext i32 %t.6765 to i64, !dbg !11
  %t.6767 = mul i64 %t.6766, 128, !dbg !11
  %t.6768 = add i64 %t.6767, %t.6753, !dbg !11
  %t.6769 = icmp ult i64 %t.6768, %out_n0, !dbg !11
  %t.6770 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6771 = zext i32 %t.6770 to i64, !dbg !11
  %t.6772 = mul i64 %t.6771, 128, !dbg !11
  %t.6773 = add i64 %t.6772, %t.6754, !dbg !11
  %t.6774 = icmp ult i64 %t.6773, %out_n1, !dbg !11
  %t.6775 = icmp sle i64 %t.714, 64, !dbg !11
  %t.6776 = icmp slt i64 64, %t.715, !dbg !11
  %t.6777 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.6778 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.6779 = and i1 %t.6775, %t.6776, !dbg !11
  %t.6780 = and i1 %t.6779, %t.6777, !dbg !11
  %t.6781 = and i1 %t.6780, %t.6778, !dbg !11
  %t.6782 = icmp sle i64 %t.714, %t.6753, !dbg !11
  %t.6783 = icmp slt i64 %t.6753, %t.715, !dbg !11
  %t.6784 = icmp sle i64 %t.716, %t.6754, !dbg !11
  %t.6785 = icmp slt i64 %t.6754, %t.717, !dbg !11
  %t.6786 = and i1 %t.6782, %t.6783, !dbg !11
  %t.6787 = and i1 %t.6786, %t.6784, !dbg !11
  %t.6788 = and i1 %t.6787, %t.6785, !dbg !11
  %t.6789 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6790 = and i1 %t.6759, %t.6764, !dbg !11
  %t.6791 = and i1 %t.6790, %t.6769, !dbg !11
  %t.6792 = and i1 %t.6791, %t.6774, !dbg !11
  %t.6793 = and i1 %t.6792, %t.6781, !dbg !11
  %t.6794 = and i1 %t.6793, %t.6788, !dbg !11
  %t.6795 = and i1 %t.6794, %t.6789, !dbg !11
  br i1 %t.6795, label %choose.taken.6796, label %choose.missed.6797, !dbg !11
choose.taken.6796:
  %t.6799 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6800 = zext i32 %t.6799 to i64, !dbg !11
  %t.6801 = mul i64 %t.6800, 128, !dbg !11
  %t.6802 = add i64 %t.6801, 64, !dbg !11
  %t.6803 = icmp ult i64 %t.6802, %out_n0, !dbg !11
  %t.6804 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6805 = zext i32 %t.6804 to i64, !dbg !11
  %t.6806 = mul i64 %t.6805, 128, !dbg !11
  %t.6807 = add i64 %t.6806, %t.732, !dbg !11
  %t.6808 = icmp ult i64 %t.6807, %out_n1, !dbg !11
  %t.6809 = mul i64 %t.6802, %out_s0, !dbg !11
  %t.6810 = add i64 %out_off, %t.6809, !dbg !11
  %t.6811 = mul i64 %t.6807, %out_s1, !dbg !11
  %t.6812 = add i64 %t.6810, %t.6811, !dbg !11
  %t.6813 = mul i64 %t.6812, 4, !dbg !11
  %t.6814 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6813, !dbg !11
  %t.6815 = bitcast i8 addrspace(1)* %t.6814 to float addrspace(1)*, !dbg !11
  %t.6816 = load <64 x float>, <64 x float>* %acc.simd.34.slot, !dbg !11
  %t.6817 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6818 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6816, float addrspace(1)* %t.6815, <2 x i64> %t.6817, <2 x i64> %t.6818, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6798, !dbg !11
choose.missed.6797:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6819 = load <64 x float>, <64 x float>* %acc.simd.34.slot, !dbg !11
  %t.6820 = mul i64 %t.713, 32, !dbg !11
  %t.6821 = mul i64 0, 4, !dbg !11
  %t.6822 = add i64 %t.6820, %t.6821, !dbg !11
  %t.6823 = lshr i64 %t.6822, 2, !dbg !11
  %t.6824 = and i64 %t.6822, 3, !dbg !11
  %t.6825 = shl i64 %t.6823, 2, !dbg !11
  %t.6826 = add i64 %t.6825, %t.6824, !dbg !11
  %t.6827 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6826, !dbg !11
  %t.6828 = bitcast i8 addrspace(3)* %t.6827 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6819, float addrspace(3)* %t.6828, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6829 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.6830 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.6831 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.6832 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.6833 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.6834 = mul i32 %t.6830, %t.6832, !dbg !11
  %t.6835 = mul i32 %t.6831, %t.6832, !dbg !11
  %t.6836 = mul i32 %t.6835, %t.6833, !dbg !11
  %t.6837 = add i32 %t.6829, %t.6834, !dbg !11
  %t.6838 = add i32 %t.6837, %t.6836, !dbg !11
  %t.6839 = zext i32 %t.6838 to i64, !dbg !11
  %t.6840 = and i64 %t.6839, 31, !dbg !11
  %t.6841 = lshr i64 %t.6839, 5, !dbg !11
  %t.6842 = add i64 %t.6840, 0, !dbg !11
  %t.6843 = lshr i64 %t.6842, 3, !dbg !11
  %t.6844 = and i64 %t.6842, 7, !dbg !11
  %t.6845 = add i64 %t.713, %t.6843, !dbg !11
  %t.6846 = mul i64 %t.6845, 32, !dbg !11
  %t.6847 = mul i64 %t.6844, 4, !dbg !11
  %t.6848 = add i64 %t.6846, %t.6847, !dbg !11
  %t.6849 = lshr i64 %t.6848, 2, !dbg !11
  %t.6850 = and i64 %t.6848, 3, !dbg !11
  %t.6851 = shl i64 %t.6849, 2, !dbg !11
  %t.6852 = add i64 %t.6851, %t.6850, !dbg !11
  %t.6853 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6852, !dbg !11
  %t.6854 = bitcast i8 addrspace(3)* %t.6853 to float addrspace(3)*, !dbg !11
  %t.6855 = add i64 64, %t.6843, !dbg !11
  %t.6856 = add i64 %t.732, %t.6844, !dbg !11
  %t.6857 = load float, float addrspace(3)* %t.6854, align 4, !dbg !11
  %t.6858 = icmp sle i64 %t.714, %t.6855, !dbg !11
  %t.6859 = icmp slt i64 %t.6855, %t.715, !dbg !11
  %t.6860 = icmp sle i64 %t.716, %t.6856, !dbg !11
  %t.6861 = icmp slt i64 %t.6856, %t.717, !dbg !11
  %t.6862 = and i1 %t.6858, %t.6859, !dbg !11
  %t.6863 = and i1 %t.6862, %t.6860, !dbg !11
  %t.6864 = and i1 %t.6863, %t.6861, !dbg !11
  %t.6865 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6866 = zext i32 %t.6865 to i64, !dbg !11
  %t.6867 = mul i64 %t.6866, 128, !dbg !11
  %t.6868 = add i64 %t.6867, %t.6855, !dbg !11
  %t.6869 = icmp ult i64 %t.6868, %out_n0, !dbg !11
  %t.6870 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6871 = zext i32 %t.6870 to i64, !dbg !11
  %t.6872 = mul i64 %t.6871, 128, !dbg !11
  %t.6873 = add i64 %t.6872, %t.6856, !dbg !11
  %t.6874 = icmp ult i64 %t.6873, %out_n1, !dbg !11
  %t.6875 = and i1 %t.6864, %t.6869, !dbg !11
  %t.6876 = and i1 %t.6875, %t.6874, !dbg !11
  br i1 %t.6876, label %guard.taken.6877, label %guard.skip.6878, !dbg !11
guard.taken.6877:
  %t.6879 = mul i64 %t.6868, %out_s0, !dbg !11
  %t.6880 = add i64 %out_off, %t.6879, !dbg !11
  %t.6881 = mul i64 %t.6873, %out_s1, !dbg !11
  %t.6882 = add i64 %t.6880, %t.6881, !dbg !11
  %t.6883 = mul i64 %t.6882, 4, !dbg !11
  %t.6884 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6883, !dbg !11
  %t.6885 = bitcast i8 addrspace(1)* %t.6884 to float addrspace(1)*, !dbg !11
  store float %t.6857, float addrspace(1)* %t.6885, align 4, !dbg !11
  br label %guard.skip.6878, !dbg !11
guard.skip.6878:
  %t.6886 = add i64 %t.6840, 32, !dbg !11
  %t.6887 = lshr i64 %t.6886, 3, !dbg !11
  %t.6888 = and i64 %t.6886, 7, !dbg !11
  %t.6889 = add i64 %t.713, %t.6887, !dbg !11
  %t.6890 = mul i64 %t.6889, 32, !dbg !11
  %t.6891 = mul i64 %t.6888, 4, !dbg !11
  %t.6892 = add i64 %t.6890, %t.6891, !dbg !11
  %t.6893 = lshr i64 %t.6892, 2, !dbg !11
  %t.6894 = and i64 %t.6892, 3, !dbg !11
  %t.6895 = shl i64 %t.6893, 2, !dbg !11
  %t.6896 = add i64 %t.6895, %t.6894, !dbg !11
  %t.6897 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.6896, !dbg !11
  %t.6898 = bitcast i8 addrspace(3)* %t.6897 to float addrspace(3)*, !dbg !11
  %t.6899 = add i64 64, %t.6887, !dbg !11
  %t.6900 = add i64 %t.732, %t.6888, !dbg !11
  %t.6901 = load float, float addrspace(3)* %t.6898, align 4, !dbg !11
  %t.6902 = icmp sle i64 %t.714, %t.6899, !dbg !11
  %t.6903 = icmp slt i64 %t.6899, %t.715, !dbg !11
  %t.6904 = icmp sle i64 %t.716, %t.6900, !dbg !11
  %t.6905 = icmp slt i64 %t.6900, %t.717, !dbg !11
  %t.6906 = and i1 %t.6902, %t.6903, !dbg !11
  %t.6907 = and i1 %t.6906, %t.6904, !dbg !11
  %t.6908 = and i1 %t.6907, %t.6905, !dbg !11
  %t.6909 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6910 = zext i32 %t.6909 to i64, !dbg !11
  %t.6911 = mul i64 %t.6910, 128, !dbg !11
  %t.6912 = add i64 %t.6911, %t.6899, !dbg !11
  %t.6913 = icmp ult i64 %t.6912, %out_n0, !dbg !11
  %t.6914 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6915 = zext i32 %t.6914 to i64, !dbg !11
  %t.6916 = mul i64 %t.6915, 128, !dbg !11
  %t.6917 = add i64 %t.6916, %t.6900, !dbg !11
  %t.6918 = icmp ult i64 %t.6917, %out_n1, !dbg !11
  %t.6919 = and i1 %t.6908, %t.6913, !dbg !11
  %t.6920 = and i1 %t.6919, %t.6918, !dbg !11
  br i1 %t.6920, label %guard.taken.6921, label %guard.skip.6922, !dbg !11
guard.taken.6921:
  %t.6923 = mul i64 %t.6912, %out_s0, !dbg !11
  %t.6924 = add i64 %out_off, %t.6923, !dbg !11
  %t.6925 = mul i64 %t.6917, %out_s1, !dbg !11
  %t.6926 = add i64 %t.6924, %t.6925, !dbg !11
  %t.6927 = mul i64 %t.6926, 4, !dbg !11
  %t.6928 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6927, !dbg !11
  %t.6929 = bitcast i8 addrspace(1)* %t.6928 to float addrspace(1)*, !dbg !11
  store float %t.6901, float addrspace(1)* %t.6929, align 4, !dbg !11
  br label %guard.skip.6922, !dbg !11
guard.skip.6922:
  br label %choose.end.6798, !dbg !11
choose.end.6798:
  %t.6930 = add i64 72, 7, !dbg !11
  %t.6931 = add i64 %t.732, 7, !dbg !11
  %t.6932 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6933 = zext i32 %t.6932 to i64, !dbg !11
  %t.6934 = mul i64 %t.6933, 128, !dbg !11
  %t.6935 = add i64 %t.6934, 72, !dbg !11
  %t.6936 = icmp ult i64 %t.6935, %out_n0, !dbg !11
  %t.6937 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6938 = zext i32 %t.6937 to i64, !dbg !11
  %t.6939 = mul i64 %t.6938, 128, !dbg !11
  %t.6940 = add i64 %t.6939, %t.732, !dbg !11
  %t.6941 = icmp ult i64 %t.6940, %out_n1, !dbg !11
  %t.6942 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6943 = zext i32 %t.6942 to i64, !dbg !11
  %t.6944 = mul i64 %t.6943, 128, !dbg !11
  %t.6945 = add i64 %t.6944, %t.6930, !dbg !11
  %t.6946 = icmp ult i64 %t.6945, %out_n0, !dbg !11
  %t.6947 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6948 = zext i32 %t.6947 to i64, !dbg !11
  %t.6949 = mul i64 %t.6948, 128, !dbg !11
  %t.6950 = add i64 %t.6949, %t.6931, !dbg !11
  %t.6951 = icmp ult i64 %t.6950, %out_n1, !dbg !11
  %t.6952 = icmp sle i64 %t.714, 72, !dbg !11
  %t.6953 = icmp slt i64 72, %t.715, !dbg !11
  %t.6954 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.6955 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.6956 = and i1 %t.6952, %t.6953, !dbg !11
  %t.6957 = and i1 %t.6956, %t.6954, !dbg !11
  %t.6958 = and i1 %t.6957, %t.6955, !dbg !11
  %t.6959 = icmp sle i64 %t.714, %t.6930, !dbg !11
  %t.6960 = icmp slt i64 %t.6930, %t.715, !dbg !11
  %t.6961 = icmp sle i64 %t.716, %t.6931, !dbg !11
  %t.6962 = icmp slt i64 %t.6931, %t.717, !dbg !11
  %t.6963 = and i1 %t.6959, %t.6960, !dbg !11
  %t.6964 = and i1 %t.6963, %t.6961, !dbg !11
  %t.6965 = and i1 %t.6964, %t.6962, !dbg !11
  %t.6966 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.6967 = and i1 %t.6936, %t.6941, !dbg !11
  %t.6968 = and i1 %t.6967, %t.6946, !dbg !11
  %t.6969 = and i1 %t.6968, %t.6951, !dbg !11
  %t.6970 = and i1 %t.6969, %t.6958, !dbg !11
  %t.6971 = and i1 %t.6970, %t.6965, !dbg !11
  %t.6972 = and i1 %t.6971, %t.6966, !dbg !11
  br i1 %t.6972, label %choose.taken.6973, label %choose.missed.6974, !dbg !11
choose.taken.6973:
  %t.6976 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.6977 = zext i32 %t.6976 to i64, !dbg !11
  %t.6978 = mul i64 %t.6977, 128, !dbg !11
  %t.6979 = add i64 %t.6978, 72, !dbg !11
  %t.6980 = icmp ult i64 %t.6979, %out_n0, !dbg !11
  %t.6981 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.6982 = zext i32 %t.6981 to i64, !dbg !11
  %t.6983 = mul i64 %t.6982, 128, !dbg !11
  %t.6984 = add i64 %t.6983, %t.732, !dbg !11
  %t.6985 = icmp ult i64 %t.6984, %out_n1, !dbg !11
  %t.6986 = mul i64 %t.6979, %out_s0, !dbg !11
  %t.6987 = add i64 %out_off, %t.6986, !dbg !11
  %t.6988 = mul i64 %t.6984, %out_s1, !dbg !11
  %t.6989 = add i64 %t.6987, %t.6988, !dbg !11
  %t.6990 = mul i64 %t.6989, 4, !dbg !11
  %t.6991 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.6990, !dbg !11
  %t.6992 = bitcast i8 addrspace(1)* %t.6991 to float addrspace(1)*, !dbg !11
  %t.6993 = load <64 x float>, <64 x float>* %acc.simd.35.slot, !dbg !11
  %t.6994 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.6995 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.6993, float addrspace(1)* %t.6992, <2 x i64> %t.6994, <2 x i64> %t.6995, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.6975, !dbg !11
choose.missed.6974:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.6996 = load <64 x float>, <64 x float>* %acc.simd.35.slot, !dbg !11
  %t.6997 = mul i64 %t.713, 32, !dbg !11
  %t.6998 = mul i64 0, 4, !dbg !11
  %t.6999 = add i64 %t.6997, %t.6998, !dbg !11
  %t.7000 = lshr i64 %t.6999, 2, !dbg !11
  %t.7001 = and i64 %t.6999, 3, !dbg !11
  %t.7002 = shl i64 %t.7000, 2, !dbg !11
  %t.7003 = add i64 %t.7002, %t.7001, !dbg !11
  %t.7004 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7003, !dbg !11
  %t.7005 = bitcast i8 addrspace(3)* %t.7004 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.6996, float addrspace(3)* %t.7005, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7006 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7007 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7008 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7009 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7010 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7011 = mul i32 %t.7007, %t.7009, !dbg !11
  %t.7012 = mul i32 %t.7008, %t.7009, !dbg !11
  %t.7013 = mul i32 %t.7012, %t.7010, !dbg !11
  %t.7014 = add i32 %t.7006, %t.7011, !dbg !11
  %t.7015 = add i32 %t.7014, %t.7013, !dbg !11
  %t.7016 = zext i32 %t.7015 to i64, !dbg !11
  %t.7017 = and i64 %t.7016, 31, !dbg !11
  %t.7018 = lshr i64 %t.7016, 5, !dbg !11
  %t.7019 = add i64 %t.7017, 0, !dbg !11
  %t.7020 = lshr i64 %t.7019, 3, !dbg !11
  %t.7021 = and i64 %t.7019, 7, !dbg !11
  %t.7022 = add i64 %t.713, %t.7020, !dbg !11
  %t.7023 = mul i64 %t.7022, 32, !dbg !11
  %t.7024 = mul i64 %t.7021, 4, !dbg !11
  %t.7025 = add i64 %t.7023, %t.7024, !dbg !11
  %t.7026 = lshr i64 %t.7025, 2, !dbg !11
  %t.7027 = and i64 %t.7025, 3, !dbg !11
  %t.7028 = shl i64 %t.7026, 2, !dbg !11
  %t.7029 = add i64 %t.7028, %t.7027, !dbg !11
  %t.7030 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7029, !dbg !11
  %t.7031 = bitcast i8 addrspace(3)* %t.7030 to float addrspace(3)*, !dbg !11
  %t.7032 = add i64 72, %t.7020, !dbg !11
  %t.7033 = add i64 %t.732, %t.7021, !dbg !11
  %t.7034 = load float, float addrspace(3)* %t.7031, align 4, !dbg !11
  %t.7035 = icmp sle i64 %t.714, %t.7032, !dbg !11
  %t.7036 = icmp slt i64 %t.7032, %t.715, !dbg !11
  %t.7037 = icmp sle i64 %t.716, %t.7033, !dbg !11
  %t.7038 = icmp slt i64 %t.7033, %t.717, !dbg !11
  %t.7039 = and i1 %t.7035, %t.7036, !dbg !11
  %t.7040 = and i1 %t.7039, %t.7037, !dbg !11
  %t.7041 = and i1 %t.7040, %t.7038, !dbg !11
  %t.7042 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7043 = zext i32 %t.7042 to i64, !dbg !11
  %t.7044 = mul i64 %t.7043, 128, !dbg !11
  %t.7045 = add i64 %t.7044, %t.7032, !dbg !11
  %t.7046 = icmp ult i64 %t.7045, %out_n0, !dbg !11
  %t.7047 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7048 = zext i32 %t.7047 to i64, !dbg !11
  %t.7049 = mul i64 %t.7048, 128, !dbg !11
  %t.7050 = add i64 %t.7049, %t.7033, !dbg !11
  %t.7051 = icmp ult i64 %t.7050, %out_n1, !dbg !11
  %t.7052 = and i1 %t.7041, %t.7046, !dbg !11
  %t.7053 = and i1 %t.7052, %t.7051, !dbg !11
  br i1 %t.7053, label %guard.taken.7054, label %guard.skip.7055, !dbg !11
guard.taken.7054:
  %t.7056 = mul i64 %t.7045, %out_s0, !dbg !11
  %t.7057 = add i64 %out_off, %t.7056, !dbg !11
  %t.7058 = mul i64 %t.7050, %out_s1, !dbg !11
  %t.7059 = add i64 %t.7057, %t.7058, !dbg !11
  %t.7060 = mul i64 %t.7059, 4, !dbg !11
  %t.7061 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7060, !dbg !11
  %t.7062 = bitcast i8 addrspace(1)* %t.7061 to float addrspace(1)*, !dbg !11
  store float %t.7034, float addrspace(1)* %t.7062, align 4, !dbg !11
  br label %guard.skip.7055, !dbg !11
guard.skip.7055:
  %t.7063 = add i64 %t.7017, 32, !dbg !11
  %t.7064 = lshr i64 %t.7063, 3, !dbg !11
  %t.7065 = and i64 %t.7063, 7, !dbg !11
  %t.7066 = add i64 %t.713, %t.7064, !dbg !11
  %t.7067 = mul i64 %t.7066, 32, !dbg !11
  %t.7068 = mul i64 %t.7065, 4, !dbg !11
  %t.7069 = add i64 %t.7067, %t.7068, !dbg !11
  %t.7070 = lshr i64 %t.7069, 2, !dbg !11
  %t.7071 = and i64 %t.7069, 3, !dbg !11
  %t.7072 = shl i64 %t.7070, 2, !dbg !11
  %t.7073 = add i64 %t.7072, %t.7071, !dbg !11
  %t.7074 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7073, !dbg !11
  %t.7075 = bitcast i8 addrspace(3)* %t.7074 to float addrspace(3)*, !dbg !11
  %t.7076 = add i64 72, %t.7064, !dbg !11
  %t.7077 = add i64 %t.732, %t.7065, !dbg !11
  %t.7078 = load float, float addrspace(3)* %t.7075, align 4, !dbg !11
  %t.7079 = icmp sle i64 %t.714, %t.7076, !dbg !11
  %t.7080 = icmp slt i64 %t.7076, %t.715, !dbg !11
  %t.7081 = icmp sle i64 %t.716, %t.7077, !dbg !11
  %t.7082 = icmp slt i64 %t.7077, %t.717, !dbg !11
  %t.7083 = and i1 %t.7079, %t.7080, !dbg !11
  %t.7084 = and i1 %t.7083, %t.7081, !dbg !11
  %t.7085 = and i1 %t.7084, %t.7082, !dbg !11
  %t.7086 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7087 = zext i32 %t.7086 to i64, !dbg !11
  %t.7088 = mul i64 %t.7087, 128, !dbg !11
  %t.7089 = add i64 %t.7088, %t.7076, !dbg !11
  %t.7090 = icmp ult i64 %t.7089, %out_n0, !dbg !11
  %t.7091 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7092 = zext i32 %t.7091 to i64, !dbg !11
  %t.7093 = mul i64 %t.7092, 128, !dbg !11
  %t.7094 = add i64 %t.7093, %t.7077, !dbg !11
  %t.7095 = icmp ult i64 %t.7094, %out_n1, !dbg !11
  %t.7096 = and i1 %t.7085, %t.7090, !dbg !11
  %t.7097 = and i1 %t.7096, %t.7095, !dbg !11
  br i1 %t.7097, label %guard.taken.7098, label %guard.skip.7099, !dbg !11
guard.taken.7098:
  %t.7100 = mul i64 %t.7089, %out_s0, !dbg !11
  %t.7101 = add i64 %out_off, %t.7100, !dbg !11
  %t.7102 = mul i64 %t.7094, %out_s1, !dbg !11
  %t.7103 = add i64 %t.7101, %t.7102, !dbg !11
  %t.7104 = mul i64 %t.7103, 4, !dbg !11
  %t.7105 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7104, !dbg !11
  %t.7106 = bitcast i8 addrspace(1)* %t.7105 to float addrspace(1)*, !dbg !11
  store float %t.7078, float addrspace(1)* %t.7106, align 4, !dbg !11
  br label %guard.skip.7099, !dbg !11
guard.skip.7099:
  br label %choose.end.6975, !dbg !11
choose.end.6975:
  %t.7107 = add i64 64, 7, !dbg !11
  %t.7108 = add i64 %t.733, 7, !dbg !11
  %t.7109 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7110 = zext i32 %t.7109 to i64, !dbg !11
  %t.7111 = mul i64 %t.7110, 128, !dbg !11
  %t.7112 = add i64 %t.7111, 64, !dbg !11
  %t.7113 = icmp ult i64 %t.7112, %out_n0, !dbg !11
  %t.7114 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7115 = zext i32 %t.7114 to i64, !dbg !11
  %t.7116 = mul i64 %t.7115, 128, !dbg !11
  %t.7117 = add i64 %t.7116, %t.733, !dbg !11
  %t.7118 = icmp ult i64 %t.7117, %out_n1, !dbg !11
  %t.7119 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7120 = zext i32 %t.7119 to i64, !dbg !11
  %t.7121 = mul i64 %t.7120, 128, !dbg !11
  %t.7122 = add i64 %t.7121, %t.7107, !dbg !11
  %t.7123 = icmp ult i64 %t.7122, %out_n0, !dbg !11
  %t.7124 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7125 = zext i32 %t.7124 to i64, !dbg !11
  %t.7126 = mul i64 %t.7125, 128, !dbg !11
  %t.7127 = add i64 %t.7126, %t.7108, !dbg !11
  %t.7128 = icmp ult i64 %t.7127, %out_n1, !dbg !11
  %t.7129 = icmp sle i64 %t.714, 64, !dbg !11
  %t.7130 = icmp slt i64 64, %t.715, !dbg !11
  %t.7131 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.7132 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.7133 = and i1 %t.7129, %t.7130, !dbg !11
  %t.7134 = and i1 %t.7133, %t.7131, !dbg !11
  %t.7135 = and i1 %t.7134, %t.7132, !dbg !11
  %t.7136 = icmp sle i64 %t.714, %t.7107, !dbg !11
  %t.7137 = icmp slt i64 %t.7107, %t.715, !dbg !11
  %t.7138 = icmp sle i64 %t.716, %t.7108, !dbg !11
  %t.7139 = icmp slt i64 %t.7108, %t.717, !dbg !11
  %t.7140 = and i1 %t.7136, %t.7137, !dbg !11
  %t.7141 = and i1 %t.7140, %t.7138, !dbg !11
  %t.7142 = and i1 %t.7141, %t.7139, !dbg !11
  %t.7143 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.7144 = and i1 %t.7113, %t.7118, !dbg !11
  %t.7145 = and i1 %t.7144, %t.7123, !dbg !11
  %t.7146 = and i1 %t.7145, %t.7128, !dbg !11
  %t.7147 = and i1 %t.7146, %t.7135, !dbg !11
  %t.7148 = and i1 %t.7147, %t.7142, !dbg !11
  %t.7149 = and i1 %t.7148, %t.7143, !dbg !11
  br i1 %t.7149, label %choose.taken.7150, label %choose.missed.7151, !dbg !11
choose.taken.7150:
  %t.7153 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7154 = zext i32 %t.7153 to i64, !dbg !11
  %t.7155 = mul i64 %t.7154, 128, !dbg !11
  %t.7156 = add i64 %t.7155, 64, !dbg !11
  %t.7157 = icmp ult i64 %t.7156, %out_n0, !dbg !11
  %t.7158 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7159 = zext i32 %t.7158 to i64, !dbg !11
  %t.7160 = mul i64 %t.7159, 128, !dbg !11
  %t.7161 = add i64 %t.7160, %t.733, !dbg !11
  %t.7162 = icmp ult i64 %t.7161, %out_n1, !dbg !11
  %t.7163 = mul i64 %t.7156, %out_s0, !dbg !11
  %t.7164 = add i64 %out_off, %t.7163, !dbg !11
  %t.7165 = mul i64 %t.7161, %out_s1, !dbg !11
  %t.7166 = add i64 %t.7164, %t.7165, !dbg !11
  %t.7167 = mul i64 %t.7166, 4, !dbg !11
  %t.7168 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7167, !dbg !11
  %t.7169 = bitcast i8 addrspace(1)* %t.7168 to float addrspace(1)*, !dbg !11
  %t.7170 = load <64 x float>, <64 x float>* %acc.simd.36.slot, !dbg !11
  %t.7171 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.7172 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.7170, float addrspace(1)* %t.7169, <2 x i64> %t.7171, <2 x i64> %t.7172, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.7152, !dbg !11
choose.missed.7151:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7173 = load <64 x float>, <64 x float>* %acc.simd.36.slot, !dbg !11
  %t.7174 = mul i64 %t.713, 32, !dbg !11
  %t.7175 = mul i64 0, 4, !dbg !11
  %t.7176 = add i64 %t.7174, %t.7175, !dbg !11
  %t.7177 = lshr i64 %t.7176, 2, !dbg !11
  %t.7178 = and i64 %t.7176, 3, !dbg !11
  %t.7179 = shl i64 %t.7177, 2, !dbg !11
  %t.7180 = add i64 %t.7179, %t.7178, !dbg !11
  %t.7181 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7180, !dbg !11
  %t.7182 = bitcast i8 addrspace(3)* %t.7181 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.7173, float addrspace(3)* %t.7182, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7183 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7184 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7185 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7186 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7187 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7188 = mul i32 %t.7184, %t.7186, !dbg !11
  %t.7189 = mul i32 %t.7185, %t.7186, !dbg !11
  %t.7190 = mul i32 %t.7189, %t.7187, !dbg !11
  %t.7191 = add i32 %t.7183, %t.7188, !dbg !11
  %t.7192 = add i32 %t.7191, %t.7190, !dbg !11
  %t.7193 = zext i32 %t.7192 to i64, !dbg !11
  %t.7194 = and i64 %t.7193, 31, !dbg !11
  %t.7195 = lshr i64 %t.7193, 5, !dbg !11
  %t.7196 = add i64 %t.7194, 0, !dbg !11
  %t.7197 = lshr i64 %t.7196, 3, !dbg !11
  %t.7198 = and i64 %t.7196, 7, !dbg !11
  %t.7199 = add i64 %t.713, %t.7197, !dbg !11
  %t.7200 = mul i64 %t.7199, 32, !dbg !11
  %t.7201 = mul i64 %t.7198, 4, !dbg !11
  %t.7202 = add i64 %t.7200, %t.7201, !dbg !11
  %t.7203 = lshr i64 %t.7202, 2, !dbg !11
  %t.7204 = and i64 %t.7202, 3, !dbg !11
  %t.7205 = shl i64 %t.7203, 2, !dbg !11
  %t.7206 = add i64 %t.7205, %t.7204, !dbg !11
  %t.7207 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7206, !dbg !11
  %t.7208 = bitcast i8 addrspace(3)* %t.7207 to float addrspace(3)*, !dbg !11
  %t.7209 = add i64 64, %t.7197, !dbg !11
  %t.7210 = add i64 %t.733, %t.7198, !dbg !11
  %t.7211 = load float, float addrspace(3)* %t.7208, align 4, !dbg !11
  %t.7212 = icmp sle i64 %t.714, %t.7209, !dbg !11
  %t.7213 = icmp slt i64 %t.7209, %t.715, !dbg !11
  %t.7214 = icmp sle i64 %t.716, %t.7210, !dbg !11
  %t.7215 = icmp slt i64 %t.7210, %t.717, !dbg !11
  %t.7216 = and i1 %t.7212, %t.7213, !dbg !11
  %t.7217 = and i1 %t.7216, %t.7214, !dbg !11
  %t.7218 = and i1 %t.7217, %t.7215, !dbg !11
  %t.7219 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7220 = zext i32 %t.7219 to i64, !dbg !11
  %t.7221 = mul i64 %t.7220, 128, !dbg !11
  %t.7222 = add i64 %t.7221, %t.7209, !dbg !11
  %t.7223 = icmp ult i64 %t.7222, %out_n0, !dbg !11
  %t.7224 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7225 = zext i32 %t.7224 to i64, !dbg !11
  %t.7226 = mul i64 %t.7225, 128, !dbg !11
  %t.7227 = add i64 %t.7226, %t.7210, !dbg !11
  %t.7228 = icmp ult i64 %t.7227, %out_n1, !dbg !11
  %t.7229 = and i1 %t.7218, %t.7223, !dbg !11
  %t.7230 = and i1 %t.7229, %t.7228, !dbg !11
  br i1 %t.7230, label %guard.taken.7231, label %guard.skip.7232, !dbg !11
guard.taken.7231:
  %t.7233 = mul i64 %t.7222, %out_s0, !dbg !11
  %t.7234 = add i64 %out_off, %t.7233, !dbg !11
  %t.7235 = mul i64 %t.7227, %out_s1, !dbg !11
  %t.7236 = add i64 %t.7234, %t.7235, !dbg !11
  %t.7237 = mul i64 %t.7236, 4, !dbg !11
  %t.7238 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7237, !dbg !11
  %t.7239 = bitcast i8 addrspace(1)* %t.7238 to float addrspace(1)*, !dbg !11
  store float %t.7211, float addrspace(1)* %t.7239, align 4, !dbg !11
  br label %guard.skip.7232, !dbg !11
guard.skip.7232:
  %t.7240 = add i64 %t.7194, 32, !dbg !11
  %t.7241 = lshr i64 %t.7240, 3, !dbg !11
  %t.7242 = and i64 %t.7240, 7, !dbg !11
  %t.7243 = add i64 %t.713, %t.7241, !dbg !11
  %t.7244 = mul i64 %t.7243, 32, !dbg !11
  %t.7245 = mul i64 %t.7242, 4, !dbg !11
  %t.7246 = add i64 %t.7244, %t.7245, !dbg !11
  %t.7247 = lshr i64 %t.7246, 2, !dbg !11
  %t.7248 = and i64 %t.7246, 3, !dbg !11
  %t.7249 = shl i64 %t.7247, 2, !dbg !11
  %t.7250 = add i64 %t.7249, %t.7248, !dbg !11
  %t.7251 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7250, !dbg !11
  %t.7252 = bitcast i8 addrspace(3)* %t.7251 to float addrspace(3)*, !dbg !11
  %t.7253 = add i64 64, %t.7241, !dbg !11
  %t.7254 = add i64 %t.733, %t.7242, !dbg !11
  %t.7255 = load float, float addrspace(3)* %t.7252, align 4, !dbg !11
  %t.7256 = icmp sle i64 %t.714, %t.7253, !dbg !11
  %t.7257 = icmp slt i64 %t.7253, %t.715, !dbg !11
  %t.7258 = icmp sle i64 %t.716, %t.7254, !dbg !11
  %t.7259 = icmp slt i64 %t.7254, %t.717, !dbg !11
  %t.7260 = and i1 %t.7256, %t.7257, !dbg !11
  %t.7261 = and i1 %t.7260, %t.7258, !dbg !11
  %t.7262 = and i1 %t.7261, %t.7259, !dbg !11
  %t.7263 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7264 = zext i32 %t.7263 to i64, !dbg !11
  %t.7265 = mul i64 %t.7264, 128, !dbg !11
  %t.7266 = add i64 %t.7265, %t.7253, !dbg !11
  %t.7267 = icmp ult i64 %t.7266, %out_n0, !dbg !11
  %t.7268 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7269 = zext i32 %t.7268 to i64, !dbg !11
  %t.7270 = mul i64 %t.7269, 128, !dbg !11
  %t.7271 = add i64 %t.7270, %t.7254, !dbg !11
  %t.7272 = icmp ult i64 %t.7271, %out_n1, !dbg !11
  %t.7273 = and i1 %t.7262, %t.7267, !dbg !11
  %t.7274 = and i1 %t.7273, %t.7272, !dbg !11
  br i1 %t.7274, label %guard.taken.7275, label %guard.skip.7276, !dbg !11
guard.taken.7275:
  %t.7277 = mul i64 %t.7266, %out_s0, !dbg !11
  %t.7278 = add i64 %out_off, %t.7277, !dbg !11
  %t.7279 = mul i64 %t.7271, %out_s1, !dbg !11
  %t.7280 = add i64 %t.7278, %t.7279, !dbg !11
  %t.7281 = mul i64 %t.7280, 4, !dbg !11
  %t.7282 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7281, !dbg !11
  %t.7283 = bitcast i8 addrspace(1)* %t.7282 to float addrspace(1)*, !dbg !11
  store float %t.7255, float addrspace(1)* %t.7283, align 4, !dbg !11
  br label %guard.skip.7276, !dbg !11
guard.skip.7276:
  br label %choose.end.7152, !dbg !11
choose.end.7152:
  %t.7284 = add i64 72, 7, !dbg !11
  %t.7285 = add i64 %t.733, 7, !dbg !11
  %t.7286 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7287 = zext i32 %t.7286 to i64, !dbg !11
  %t.7288 = mul i64 %t.7287, 128, !dbg !11
  %t.7289 = add i64 %t.7288, 72, !dbg !11
  %t.7290 = icmp ult i64 %t.7289, %out_n0, !dbg !11
  %t.7291 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7292 = zext i32 %t.7291 to i64, !dbg !11
  %t.7293 = mul i64 %t.7292, 128, !dbg !11
  %t.7294 = add i64 %t.7293, %t.733, !dbg !11
  %t.7295 = icmp ult i64 %t.7294, %out_n1, !dbg !11
  %t.7296 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7297 = zext i32 %t.7296 to i64, !dbg !11
  %t.7298 = mul i64 %t.7297, 128, !dbg !11
  %t.7299 = add i64 %t.7298, %t.7284, !dbg !11
  %t.7300 = icmp ult i64 %t.7299, %out_n0, !dbg !11
  %t.7301 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7302 = zext i32 %t.7301 to i64, !dbg !11
  %t.7303 = mul i64 %t.7302, 128, !dbg !11
  %t.7304 = add i64 %t.7303, %t.7285, !dbg !11
  %t.7305 = icmp ult i64 %t.7304, %out_n1, !dbg !11
  %t.7306 = icmp sle i64 %t.714, 72, !dbg !11
  %t.7307 = icmp slt i64 72, %t.715, !dbg !11
  %t.7308 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.7309 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.7310 = and i1 %t.7306, %t.7307, !dbg !11
  %t.7311 = and i1 %t.7310, %t.7308, !dbg !11
  %t.7312 = and i1 %t.7311, %t.7309, !dbg !11
  %t.7313 = icmp sle i64 %t.714, %t.7284, !dbg !11
  %t.7314 = icmp slt i64 %t.7284, %t.715, !dbg !11
  %t.7315 = icmp sle i64 %t.716, %t.7285, !dbg !11
  %t.7316 = icmp slt i64 %t.7285, %t.717, !dbg !11
  %t.7317 = and i1 %t.7313, %t.7314, !dbg !11
  %t.7318 = and i1 %t.7317, %t.7315, !dbg !11
  %t.7319 = and i1 %t.7318, %t.7316, !dbg !11
  %t.7320 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.7321 = and i1 %t.7290, %t.7295, !dbg !11
  %t.7322 = and i1 %t.7321, %t.7300, !dbg !11
  %t.7323 = and i1 %t.7322, %t.7305, !dbg !11
  %t.7324 = and i1 %t.7323, %t.7312, !dbg !11
  %t.7325 = and i1 %t.7324, %t.7319, !dbg !11
  %t.7326 = and i1 %t.7325, %t.7320, !dbg !11
  br i1 %t.7326, label %choose.taken.7327, label %choose.missed.7328, !dbg !11
choose.taken.7327:
  %t.7330 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7331 = zext i32 %t.7330 to i64, !dbg !11
  %t.7332 = mul i64 %t.7331, 128, !dbg !11
  %t.7333 = add i64 %t.7332, 72, !dbg !11
  %t.7334 = icmp ult i64 %t.7333, %out_n0, !dbg !11
  %t.7335 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7336 = zext i32 %t.7335 to i64, !dbg !11
  %t.7337 = mul i64 %t.7336, 128, !dbg !11
  %t.7338 = add i64 %t.7337, %t.733, !dbg !11
  %t.7339 = icmp ult i64 %t.7338, %out_n1, !dbg !11
  %t.7340 = mul i64 %t.7333, %out_s0, !dbg !11
  %t.7341 = add i64 %out_off, %t.7340, !dbg !11
  %t.7342 = mul i64 %t.7338, %out_s1, !dbg !11
  %t.7343 = add i64 %t.7341, %t.7342, !dbg !11
  %t.7344 = mul i64 %t.7343, 4, !dbg !11
  %t.7345 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7344, !dbg !11
  %t.7346 = bitcast i8 addrspace(1)* %t.7345 to float addrspace(1)*, !dbg !11
  %t.7347 = load <64 x float>, <64 x float>* %acc.simd.37.slot, !dbg !11
  %t.7348 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.7349 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.7347, float addrspace(1)* %t.7346, <2 x i64> %t.7348, <2 x i64> %t.7349, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.7329, !dbg !11
choose.missed.7328:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7350 = load <64 x float>, <64 x float>* %acc.simd.37.slot, !dbg !11
  %t.7351 = mul i64 %t.713, 32, !dbg !11
  %t.7352 = mul i64 0, 4, !dbg !11
  %t.7353 = add i64 %t.7351, %t.7352, !dbg !11
  %t.7354 = lshr i64 %t.7353, 2, !dbg !11
  %t.7355 = and i64 %t.7353, 3, !dbg !11
  %t.7356 = shl i64 %t.7354, 2, !dbg !11
  %t.7357 = add i64 %t.7356, %t.7355, !dbg !11
  %t.7358 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7357, !dbg !11
  %t.7359 = bitcast i8 addrspace(3)* %t.7358 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.7350, float addrspace(3)* %t.7359, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7360 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7361 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7362 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7363 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7364 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7365 = mul i32 %t.7361, %t.7363, !dbg !11
  %t.7366 = mul i32 %t.7362, %t.7363, !dbg !11
  %t.7367 = mul i32 %t.7366, %t.7364, !dbg !11
  %t.7368 = add i32 %t.7360, %t.7365, !dbg !11
  %t.7369 = add i32 %t.7368, %t.7367, !dbg !11
  %t.7370 = zext i32 %t.7369 to i64, !dbg !11
  %t.7371 = and i64 %t.7370, 31, !dbg !11
  %t.7372 = lshr i64 %t.7370, 5, !dbg !11
  %t.7373 = add i64 %t.7371, 0, !dbg !11
  %t.7374 = lshr i64 %t.7373, 3, !dbg !11
  %t.7375 = and i64 %t.7373, 7, !dbg !11
  %t.7376 = add i64 %t.713, %t.7374, !dbg !11
  %t.7377 = mul i64 %t.7376, 32, !dbg !11
  %t.7378 = mul i64 %t.7375, 4, !dbg !11
  %t.7379 = add i64 %t.7377, %t.7378, !dbg !11
  %t.7380 = lshr i64 %t.7379, 2, !dbg !11
  %t.7381 = and i64 %t.7379, 3, !dbg !11
  %t.7382 = shl i64 %t.7380, 2, !dbg !11
  %t.7383 = add i64 %t.7382, %t.7381, !dbg !11
  %t.7384 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7383, !dbg !11
  %t.7385 = bitcast i8 addrspace(3)* %t.7384 to float addrspace(3)*, !dbg !11
  %t.7386 = add i64 72, %t.7374, !dbg !11
  %t.7387 = add i64 %t.733, %t.7375, !dbg !11
  %t.7388 = load float, float addrspace(3)* %t.7385, align 4, !dbg !11
  %t.7389 = icmp sle i64 %t.714, %t.7386, !dbg !11
  %t.7390 = icmp slt i64 %t.7386, %t.715, !dbg !11
  %t.7391 = icmp sle i64 %t.716, %t.7387, !dbg !11
  %t.7392 = icmp slt i64 %t.7387, %t.717, !dbg !11
  %t.7393 = and i1 %t.7389, %t.7390, !dbg !11
  %t.7394 = and i1 %t.7393, %t.7391, !dbg !11
  %t.7395 = and i1 %t.7394, %t.7392, !dbg !11
  %t.7396 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7397 = zext i32 %t.7396 to i64, !dbg !11
  %t.7398 = mul i64 %t.7397, 128, !dbg !11
  %t.7399 = add i64 %t.7398, %t.7386, !dbg !11
  %t.7400 = icmp ult i64 %t.7399, %out_n0, !dbg !11
  %t.7401 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7402 = zext i32 %t.7401 to i64, !dbg !11
  %t.7403 = mul i64 %t.7402, 128, !dbg !11
  %t.7404 = add i64 %t.7403, %t.7387, !dbg !11
  %t.7405 = icmp ult i64 %t.7404, %out_n1, !dbg !11
  %t.7406 = and i1 %t.7395, %t.7400, !dbg !11
  %t.7407 = and i1 %t.7406, %t.7405, !dbg !11
  br i1 %t.7407, label %guard.taken.7408, label %guard.skip.7409, !dbg !11
guard.taken.7408:
  %t.7410 = mul i64 %t.7399, %out_s0, !dbg !11
  %t.7411 = add i64 %out_off, %t.7410, !dbg !11
  %t.7412 = mul i64 %t.7404, %out_s1, !dbg !11
  %t.7413 = add i64 %t.7411, %t.7412, !dbg !11
  %t.7414 = mul i64 %t.7413, 4, !dbg !11
  %t.7415 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7414, !dbg !11
  %t.7416 = bitcast i8 addrspace(1)* %t.7415 to float addrspace(1)*, !dbg !11
  store float %t.7388, float addrspace(1)* %t.7416, align 4, !dbg !11
  br label %guard.skip.7409, !dbg !11
guard.skip.7409:
  %t.7417 = add i64 %t.7371, 32, !dbg !11
  %t.7418 = lshr i64 %t.7417, 3, !dbg !11
  %t.7419 = and i64 %t.7417, 7, !dbg !11
  %t.7420 = add i64 %t.713, %t.7418, !dbg !11
  %t.7421 = mul i64 %t.7420, 32, !dbg !11
  %t.7422 = mul i64 %t.7419, 4, !dbg !11
  %t.7423 = add i64 %t.7421, %t.7422, !dbg !11
  %t.7424 = lshr i64 %t.7423, 2, !dbg !11
  %t.7425 = and i64 %t.7423, 3, !dbg !11
  %t.7426 = shl i64 %t.7424, 2, !dbg !11
  %t.7427 = add i64 %t.7426, %t.7425, !dbg !11
  %t.7428 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7427, !dbg !11
  %t.7429 = bitcast i8 addrspace(3)* %t.7428 to float addrspace(3)*, !dbg !11
  %t.7430 = add i64 72, %t.7418, !dbg !11
  %t.7431 = add i64 %t.733, %t.7419, !dbg !11
  %t.7432 = load float, float addrspace(3)* %t.7429, align 4, !dbg !11
  %t.7433 = icmp sle i64 %t.714, %t.7430, !dbg !11
  %t.7434 = icmp slt i64 %t.7430, %t.715, !dbg !11
  %t.7435 = icmp sle i64 %t.716, %t.7431, !dbg !11
  %t.7436 = icmp slt i64 %t.7431, %t.717, !dbg !11
  %t.7437 = and i1 %t.7433, %t.7434, !dbg !11
  %t.7438 = and i1 %t.7437, %t.7435, !dbg !11
  %t.7439 = and i1 %t.7438, %t.7436, !dbg !11
  %t.7440 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7441 = zext i32 %t.7440 to i64, !dbg !11
  %t.7442 = mul i64 %t.7441, 128, !dbg !11
  %t.7443 = add i64 %t.7442, %t.7430, !dbg !11
  %t.7444 = icmp ult i64 %t.7443, %out_n0, !dbg !11
  %t.7445 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7446 = zext i32 %t.7445 to i64, !dbg !11
  %t.7447 = mul i64 %t.7446, 128, !dbg !11
  %t.7448 = add i64 %t.7447, %t.7431, !dbg !11
  %t.7449 = icmp ult i64 %t.7448, %out_n1, !dbg !11
  %t.7450 = and i1 %t.7439, %t.7444, !dbg !11
  %t.7451 = and i1 %t.7450, %t.7449, !dbg !11
  br i1 %t.7451, label %guard.taken.7452, label %guard.skip.7453, !dbg !11
guard.taken.7452:
  %t.7454 = mul i64 %t.7443, %out_s0, !dbg !11
  %t.7455 = add i64 %out_off, %t.7454, !dbg !11
  %t.7456 = mul i64 %t.7448, %out_s1, !dbg !11
  %t.7457 = add i64 %t.7455, %t.7456, !dbg !11
  %t.7458 = mul i64 %t.7457, 4, !dbg !11
  %t.7459 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7458, !dbg !11
  %t.7460 = bitcast i8 addrspace(1)* %t.7459 to float addrspace(1)*, !dbg !11
  store float %t.7432, float addrspace(1)* %t.7460, align 4, !dbg !11
  br label %guard.skip.7453, !dbg !11
guard.skip.7453:
  br label %choose.end.7329, !dbg !11
choose.end.7329:
  %t.7461 = add i64 64, 7, !dbg !11
  %t.7462 = add i64 %t.734, 7, !dbg !11
  %t.7463 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7464 = zext i32 %t.7463 to i64, !dbg !11
  %t.7465 = mul i64 %t.7464, 128, !dbg !11
  %t.7466 = add i64 %t.7465, 64, !dbg !11
  %t.7467 = icmp ult i64 %t.7466, %out_n0, !dbg !11
  %t.7468 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7469 = zext i32 %t.7468 to i64, !dbg !11
  %t.7470 = mul i64 %t.7469, 128, !dbg !11
  %t.7471 = add i64 %t.7470, %t.734, !dbg !11
  %t.7472 = icmp ult i64 %t.7471, %out_n1, !dbg !11
  %t.7473 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7474 = zext i32 %t.7473 to i64, !dbg !11
  %t.7475 = mul i64 %t.7474, 128, !dbg !11
  %t.7476 = add i64 %t.7475, %t.7461, !dbg !11
  %t.7477 = icmp ult i64 %t.7476, %out_n0, !dbg !11
  %t.7478 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7479 = zext i32 %t.7478 to i64, !dbg !11
  %t.7480 = mul i64 %t.7479, 128, !dbg !11
  %t.7481 = add i64 %t.7480, %t.7462, !dbg !11
  %t.7482 = icmp ult i64 %t.7481, %out_n1, !dbg !11
  %t.7483 = icmp sle i64 %t.714, 64, !dbg !11
  %t.7484 = icmp slt i64 64, %t.715, !dbg !11
  %t.7485 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.7486 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.7487 = and i1 %t.7483, %t.7484, !dbg !11
  %t.7488 = and i1 %t.7487, %t.7485, !dbg !11
  %t.7489 = and i1 %t.7488, %t.7486, !dbg !11
  %t.7490 = icmp sle i64 %t.714, %t.7461, !dbg !11
  %t.7491 = icmp slt i64 %t.7461, %t.715, !dbg !11
  %t.7492 = icmp sle i64 %t.716, %t.7462, !dbg !11
  %t.7493 = icmp slt i64 %t.7462, %t.717, !dbg !11
  %t.7494 = and i1 %t.7490, %t.7491, !dbg !11
  %t.7495 = and i1 %t.7494, %t.7492, !dbg !11
  %t.7496 = and i1 %t.7495, %t.7493, !dbg !11
  %t.7497 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.7498 = and i1 %t.7467, %t.7472, !dbg !11
  %t.7499 = and i1 %t.7498, %t.7477, !dbg !11
  %t.7500 = and i1 %t.7499, %t.7482, !dbg !11
  %t.7501 = and i1 %t.7500, %t.7489, !dbg !11
  %t.7502 = and i1 %t.7501, %t.7496, !dbg !11
  %t.7503 = and i1 %t.7502, %t.7497, !dbg !11
  br i1 %t.7503, label %choose.taken.7504, label %choose.missed.7505, !dbg !11
choose.taken.7504:
  %t.7507 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7508 = zext i32 %t.7507 to i64, !dbg !11
  %t.7509 = mul i64 %t.7508, 128, !dbg !11
  %t.7510 = add i64 %t.7509, 64, !dbg !11
  %t.7511 = icmp ult i64 %t.7510, %out_n0, !dbg !11
  %t.7512 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7513 = zext i32 %t.7512 to i64, !dbg !11
  %t.7514 = mul i64 %t.7513, 128, !dbg !11
  %t.7515 = add i64 %t.7514, %t.734, !dbg !11
  %t.7516 = icmp ult i64 %t.7515, %out_n1, !dbg !11
  %t.7517 = mul i64 %t.7510, %out_s0, !dbg !11
  %t.7518 = add i64 %out_off, %t.7517, !dbg !11
  %t.7519 = mul i64 %t.7515, %out_s1, !dbg !11
  %t.7520 = add i64 %t.7518, %t.7519, !dbg !11
  %t.7521 = mul i64 %t.7520, 4, !dbg !11
  %t.7522 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7521, !dbg !11
  %t.7523 = bitcast i8 addrspace(1)* %t.7522 to float addrspace(1)*, !dbg !11
  %t.7524 = load <64 x float>, <64 x float>* %acc.simd.38.slot, !dbg !11
  %t.7525 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.7526 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.7524, float addrspace(1)* %t.7523, <2 x i64> %t.7525, <2 x i64> %t.7526, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.7506, !dbg !11
choose.missed.7505:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7527 = load <64 x float>, <64 x float>* %acc.simd.38.slot, !dbg !11
  %t.7528 = mul i64 %t.713, 32, !dbg !11
  %t.7529 = mul i64 0, 4, !dbg !11
  %t.7530 = add i64 %t.7528, %t.7529, !dbg !11
  %t.7531 = lshr i64 %t.7530, 2, !dbg !11
  %t.7532 = and i64 %t.7530, 3, !dbg !11
  %t.7533 = shl i64 %t.7531, 2, !dbg !11
  %t.7534 = add i64 %t.7533, %t.7532, !dbg !11
  %t.7535 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7534, !dbg !11
  %t.7536 = bitcast i8 addrspace(3)* %t.7535 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.7527, float addrspace(3)* %t.7536, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7537 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7538 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7539 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7540 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7541 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7542 = mul i32 %t.7538, %t.7540, !dbg !11
  %t.7543 = mul i32 %t.7539, %t.7540, !dbg !11
  %t.7544 = mul i32 %t.7543, %t.7541, !dbg !11
  %t.7545 = add i32 %t.7537, %t.7542, !dbg !11
  %t.7546 = add i32 %t.7545, %t.7544, !dbg !11
  %t.7547 = zext i32 %t.7546 to i64, !dbg !11
  %t.7548 = and i64 %t.7547, 31, !dbg !11
  %t.7549 = lshr i64 %t.7547, 5, !dbg !11
  %t.7550 = add i64 %t.7548, 0, !dbg !11
  %t.7551 = lshr i64 %t.7550, 3, !dbg !11
  %t.7552 = and i64 %t.7550, 7, !dbg !11
  %t.7553 = add i64 %t.713, %t.7551, !dbg !11
  %t.7554 = mul i64 %t.7553, 32, !dbg !11
  %t.7555 = mul i64 %t.7552, 4, !dbg !11
  %t.7556 = add i64 %t.7554, %t.7555, !dbg !11
  %t.7557 = lshr i64 %t.7556, 2, !dbg !11
  %t.7558 = and i64 %t.7556, 3, !dbg !11
  %t.7559 = shl i64 %t.7557, 2, !dbg !11
  %t.7560 = add i64 %t.7559, %t.7558, !dbg !11
  %t.7561 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7560, !dbg !11
  %t.7562 = bitcast i8 addrspace(3)* %t.7561 to float addrspace(3)*, !dbg !11
  %t.7563 = add i64 64, %t.7551, !dbg !11
  %t.7564 = add i64 %t.734, %t.7552, !dbg !11
  %t.7565 = load float, float addrspace(3)* %t.7562, align 4, !dbg !11
  %t.7566 = icmp sle i64 %t.714, %t.7563, !dbg !11
  %t.7567 = icmp slt i64 %t.7563, %t.715, !dbg !11
  %t.7568 = icmp sle i64 %t.716, %t.7564, !dbg !11
  %t.7569 = icmp slt i64 %t.7564, %t.717, !dbg !11
  %t.7570 = and i1 %t.7566, %t.7567, !dbg !11
  %t.7571 = and i1 %t.7570, %t.7568, !dbg !11
  %t.7572 = and i1 %t.7571, %t.7569, !dbg !11
  %t.7573 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7574 = zext i32 %t.7573 to i64, !dbg !11
  %t.7575 = mul i64 %t.7574, 128, !dbg !11
  %t.7576 = add i64 %t.7575, %t.7563, !dbg !11
  %t.7577 = icmp ult i64 %t.7576, %out_n0, !dbg !11
  %t.7578 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7579 = zext i32 %t.7578 to i64, !dbg !11
  %t.7580 = mul i64 %t.7579, 128, !dbg !11
  %t.7581 = add i64 %t.7580, %t.7564, !dbg !11
  %t.7582 = icmp ult i64 %t.7581, %out_n1, !dbg !11
  %t.7583 = and i1 %t.7572, %t.7577, !dbg !11
  %t.7584 = and i1 %t.7583, %t.7582, !dbg !11
  br i1 %t.7584, label %guard.taken.7585, label %guard.skip.7586, !dbg !11
guard.taken.7585:
  %t.7587 = mul i64 %t.7576, %out_s0, !dbg !11
  %t.7588 = add i64 %out_off, %t.7587, !dbg !11
  %t.7589 = mul i64 %t.7581, %out_s1, !dbg !11
  %t.7590 = add i64 %t.7588, %t.7589, !dbg !11
  %t.7591 = mul i64 %t.7590, 4, !dbg !11
  %t.7592 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7591, !dbg !11
  %t.7593 = bitcast i8 addrspace(1)* %t.7592 to float addrspace(1)*, !dbg !11
  store float %t.7565, float addrspace(1)* %t.7593, align 4, !dbg !11
  br label %guard.skip.7586, !dbg !11
guard.skip.7586:
  %t.7594 = add i64 %t.7548, 32, !dbg !11
  %t.7595 = lshr i64 %t.7594, 3, !dbg !11
  %t.7596 = and i64 %t.7594, 7, !dbg !11
  %t.7597 = add i64 %t.713, %t.7595, !dbg !11
  %t.7598 = mul i64 %t.7597, 32, !dbg !11
  %t.7599 = mul i64 %t.7596, 4, !dbg !11
  %t.7600 = add i64 %t.7598, %t.7599, !dbg !11
  %t.7601 = lshr i64 %t.7600, 2, !dbg !11
  %t.7602 = and i64 %t.7600, 3, !dbg !11
  %t.7603 = shl i64 %t.7601, 2, !dbg !11
  %t.7604 = add i64 %t.7603, %t.7602, !dbg !11
  %t.7605 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7604, !dbg !11
  %t.7606 = bitcast i8 addrspace(3)* %t.7605 to float addrspace(3)*, !dbg !11
  %t.7607 = add i64 64, %t.7595, !dbg !11
  %t.7608 = add i64 %t.734, %t.7596, !dbg !11
  %t.7609 = load float, float addrspace(3)* %t.7606, align 4, !dbg !11
  %t.7610 = icmp sle i64 %t.714, %t.7607, !dbg !11
  %t.7611 = icmp slt i64 %t.7607, %t.715, !dbg !11
  %t.7612 = icmp sle i64 %t.716, %t.7608, !dbg !11
  %t.7613 = icmp slt i64 %t.7608, %t.717, !dbg !11
  %t.7614 = and i1 %t.7610, %t.7611, !dbg !11
  %t.7615 = and i1 %t.7614, %t.7612, !dbg !11
  %t.7616 = and i1 %t.7615, %t.7613, !dbg !11
  %t.7617 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7618 = zext i32 %t.7617 to i64, !dbg !11
  %t.7619 = mul i64 %t.7618, 128, !dbg !11
  %t.7620 = add i64 %t.7619, %t.7607, !dbg !11
  %t.7621 = icmp ult i64 %t.7620, %out_n0, !dbg !11
  %t.7622 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7623 = zext i32 %t.7622 to i64, !dbg !11
  %t.7624 = mul i64 %t.7623, 128, !dbg !11
  %t.7625 = add i64 %t.7624, %t.7608, !dbg !11
  %t.7626 = icmp ult i64 %t.7625, %out_n1, !dbg !11
  %t.7627 = and i1 %t.7616, %t.7621, !dbg !11
  %t.7628 = and i1 %t.7627, %t.7626, !dbg !11
  br i1 %t.7628, label %guard.taken.7629, label %guard.skip.7630, !dbg !11
guard.taken.7629:
  %t.7631 = mul i64 %t.7620, %out_s0, !dbg !11
  %t.7632 = add i64 %out_off, %t.7631, !dbg !11
  %t.7633 = mul i64 %t.7625, %out_s1, !dbg !11
  %t.7634 = add i64 %t.7632, %t.7633, !dbg !11
  %t.7635 = mul i64 %t.7634, 4, !dbg !11
  %t.7636 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7635, !dbg !11
  %t.7637 = bitcast i8 addrspace(1)* %t.7636 to float addrspace(1)*, !dbg !11
  store float %t.7609, float addrspace(1)* %t.7637, align 4, !dbg !11
  br label %guard.skip.7630, !dbg !11
guard.skip.7630:
  br label %choose.end.7506, !dbg !11
choose.end.7506:
  %t.7638 = add i64 72, 7, !dbg !11
  %t.7639 = add i64 %t.734, 7, !dbg !11
  %t.7640 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7641 = zext i32 %t.7640 to i64, !dbg !11
  %t.7642 = mul i64 %t.7641, 128, !dbg !11
  %t.7643 = add i64 %t.7642, 72, !dbg !11
  %t.7644 = icmp ult i64 %t.7643, %out_n0, !dbg !11
  %t.7645 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7646 = zext i32 %t.7645 to i64, !dbg !11
  %t.7647 = mul i64 %t.7646, 128, !dbg !11
  %t.7648 = add i64 %t.7647, %t.734, !dbg !11
  %t.7649 = icmp ult i64 %t.7648, %out_n1, !dbg !11
  %t.7650 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7651 = zext i32 %t.7650 to i64, !dbg !11
  %t.7652 = mul i64 %t.7651, 128, !dbg !11
  %t.7653 = add i64 %t.7652, %t.7638, !dbg !11
  %t.7654 = icmp ult i64 %t.7653, %out_n0, !dbg !11
  %t.7655 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7656 = zext i32 %t.7655 to i64, !dbg !11
  %t.7657 = mul i64 %t.7656, 128, !dbg !11
  %t.7658 = add i64 %t.7657, %t.7639, !dbg !11
  %t.7659 = icmp ult i64 %t.7658, %out_n1, !dbg !11
  %t.7660 = icmp sle i64 %t.714, 72, !dbg !11
  %t.7661 = icmp slt i64 72, %t.715, !dbg !11
  %t.7662 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.7663 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.7664 = and i1 %t.7660, %t.7661, !dbg !11
  %t.7665 = and i1 %t.7664, %t.7662, !dbg !11
  %t.7666 = and i1 %t.7665, %t.7663, !dbg !11
  %t.7667 = icmp sle i64 %t.714, %t.7638, !dbg !11
  %t.7668 = icmp slt i64 %t.7638, %t.715, !dbg !11
  %t.7669 = icmp sle i64 %t.716, %t.7639, !dbg !11
  %t.7670 = icmp slt i64 %t.7639, %t.717, !dbg !11
  %t.7671 = and i1 %t.7667, %t.7668, !dbg !11
  %t.7672 = and i1 %t.7671, %t.7669, !dbg !11
  %t.7673 = and i1 %t.7672, %t.7670, !dbg !11
  %t.7674 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.7675 = and i1 %t.7644, %t.7649, !dbg !11
  %t.7676 = and i1 %t.7675, %t.7654, !dbg !11
  %t.7677 = and i1 %t.7676, %t.7659, !dbg !11
  %t.7678 = and i1 %t.7677, %t.7666, !dbg !11
  %t.7679 = and i1 %t.7678, %t.7673, !dbg !11
  %t.7680 = and i1 %t.7679, %t.7674, !dbg !11
  br i1 %t.7680, label %choose.taken.7681, label %choose.missed.7682, !dbg !11
choose.taken.7681:
  %t.7684 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7685 = zext i32 %t.7684 to i64, !dbg !11
  %t.7686 = mul i64 %t.7685, 128, !dbg !11
  %t.7687 = add i64 %t.7686, 72, !dbg !11
  %t.7688 = icmp ult i64 %t.7687, %out_n0, !dbg !11
  %t.7689 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7690 = zext i32 %t.7689 to i64, !dbg !11
  %t.7691 = mul i64 %t.7690, 128, !dbg !11
  %t.7692 = add i64 %t.7691, %t.734, !dbg !11
  %t.7693 = icmp ult i64 %t.7692, %out_n1, !dbg !11
  %t.7694 = mul i64 %t.7687, %out_s0, !dbg !11
  %t.7695 = add i64 %out_off, %t.7694, !dbg !11
  %t.7696 = mul i64 %t.7692, %out_s1, !dbg !11
  %t.7697 = add i64 %t.7695, %t.7696, !dbg !11
  %t.7698 = mul i64 %t.7697, 4, !dbg !11
  %t.7699 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7698, !dbg !11
  %t.7700 = bitcast i8 addrspace(1)* %t.7699 to float addrspace(1)*, !dbg !11
  %t.7701 = load <64 x float>, <64 x float>* %acc.simd.39.slot, !dbg !11
  %t.7702 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.7703 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.7701, float addrspace(1)* %t.7700, <2 x i64> %t.7702, <2 x i64> %t.7703, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.7683, !dbg !11
choose.missed.7682:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7704 = load <64 x float>, <64 x float>* %acc.simd.39.slot, !dbg !11
  %t.7705 = mul i64 %t.713, 32, !dbg !11
  %t.7706 = mul i64 0, 4, !dbg !11
  %t.7707 = add i64 %t.7705, %t.7706, !dbg !11
  %t.7708 = lshr i64 %t.7707, 2, !dbg !11
  %t.7709 = and i64 %t.7707, 3, !dbg !11
  %t.7710 = shl i64 %t.7708, 2, !dbg !11
  %t.7711 = add i64 %t.7710, %t.7709, !dbg !11
  %t.7712 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7711, !dbg !11
  %t.7713 = bitcast i8 addrspace(3)* %t.7712 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.7704, float addrspace(3)* %t.7713, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7714 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7715 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7716 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7717 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7718 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7719 = mul i32 %t.7715, %t.7717, !dbg !11
  %t.7720 = mul i32 %t.7716, %t.7717, !dbg !11
  %t.7721 = mul i32 %t.7720, %t.7718, !dbg !11
  %t.7722 = add i32 %t.7714, %t.7719, !dbg !11
  %t.7723 = add i32 %t.7722, %t.7721, !dbg !11
  %t.7724 = zext i32 %t.7723 to i64, !dbg !11
  %t.7725 = and i64 %t.7724, 31, !dbg !11
  %t.7726 = lshr i64 %t.7724, 5, !dbg !11
  %t.7727 = add i64 %t.7725, 0, !dbg !11
  %t.7728 = lshr i64 %t.7727, 3, !dbg !11
  %t.7729 = and i64 %t.7727, 7, !dbg !11
  %t.7730 = add i64 %t.713, %t.7728, !dbg !11
  %t.7731 = mul i64 %t.7730, 32, !dbg !11
  %t.7732 = mul i64 %t.7729, 4, !dbg !11
  %t.7733 = add i64 %t.7731, %t.7732, !dbg !11
  %t.7734 = lshr i64 %t.7733, 2, !dbg !11
  %t.7735 = and i64 %t.7733, 3, !dbg !11
  %t.7736 = shl i64 %t.7734, 2, !dbg !11
  %t.7737 = add i64 %t.7736, %t.7735, !dbg !11
  %t.7738 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7737, !dbg !11
  %t.7739 = bitcast i8 addrspace(3)* %t.7738 to float addrspace(3)*, !dbg !11
  %t.7740 = add i64 72, %t.7728, !dbg !11
  %t.7741 = add i64 %t.734, %t.7729, !dbg !11
  %t.7742 = load float, float addrspace(3)* %t.7739, align 4, !dbg !11
  %t.7743 = icmp sle i64 %t.714, %t.7740, !dbg !11
  %t.7744 = icmp slt i64 %t.7740, %t.715, !dbg !11
  %t.7745 = icmp sle i64 %t.716, %t.7741, !dbg !11
  %t.7746 = icmp slt i64 %t.7741, %t.717, !dbg !11
  %t.7747 = and i1 %t.7743, %t.7744, !dbg !11
  %t.7748 = and i1 %t.7747, %t.7745, !dbg !11
  %t.7749 = and i1 %t.7748, %t.7746, !dbg !11
  %t.7750 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7751 = zext i32 %t.7750 to i64, !dbg !11
  %t.7752 = mul i64 %t.7751, 128, !dbg !11
  %t.7753 = add i64 %t.7752, %t.7740, !dbg !11
  %t.7754 = icmp ult i64 %t.7753, %out_n0, !dbg !11
  %t.7755 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7756 = zext i32 %t.7755 to i64, !dbg !11
  %t.7757 = mul i64 %t.7756, 128, !dbg !11
  %t.7758 = add i64 %t.7757, %t.7741, !dbg !11
  %t.7759 = icmp ult i64 %t.7758, %out_n1, !dbg !11
  %t.7760 = and i1 %t.7749, %t.7754, !dbg !11
  %t.7761 = and i1 %t.7760, %t.7759, !dbg !11
  br i1 %t.7761, label %guard.taken.7762, label %guard.skip.7763, !dbg !11
guard.taken.7762:
  %t.7764 = mul i64 %t.7753, %out_s0, !dbg !11
  %t.7765 = add i64 %out_off, %t.7764, !dbg !11
  %t.7766 = mul i64 %t.7758, %out_s1, !dbg !11
  %t.7767 = add i64 %t.7765, %t.7766, !dbg !11
  %t.7768 = mul i64 %t.7767, 4, !dbg !11
  %t.7769 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7768, !dbg !11
  %t.7770 = bitcast i8 addrspace(1)* %t.7769 to float addrspace(1)*, !dbg !11
  store float %t.7742, float addrspace(1)* %t.7770, align 4, !dbg !11
  br label %guard.skip.7763, !dbg !11
guard.skip.7763:
  %t.7771 = add i64 %t.7725, 32, !dbg !11
  %t.7772 = lshr i64 %t.7771, 3, !dbg !11
  %t.7773 = and i64 %t.7771, 7, !dbg !11
  %t.7774 = add i64 %t.713, %t.7772, !dbg !11
  %t.7775 = mul i64 %t.7774, 32, !dbg !11
  %t.7776 = mul i64 %t.7773, 4, !dbg !11
  %t.7777 = add i64 %t.7775, %t.7776, !dbg !11
  %t.7778 = lshr i64 %t.7777, 2, !dbg !11
  %t.7779 = and i64 %t.7777, 3, !dbg !11
  %t.7780 = shl i64 %t.7778, 2, !dbg !11
  %t.7781 = add i64 %t.7780, %t.7779, !dbg !11
  %t.7782 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7781, !dbg !11
  %t.7783 = bitcast i8 addrspace(3)* %t.7782 to float addrspace(3)*, !dbg !11
  %t.7784 = add i64 72, %t.7772, !dbg !11
  %t.7785 = add i64 %t.734, %t.7773, !dbg !11
  %t.7786 = load float, float addrspace(3)* %t.7783, align 4, !dbg !11
  %t.7787 = icmp sle i64 %t.714, %t.7784, !dbg !11
  %t.7788 = icmp slt i64 %t.7784, %t.715, !dbg !11
  %t.7789 = icmp sle i64 %t.716, %t.7785, !dbg !11
  %t.7790 = icmp slt i64 %t.7785, %t.717, !dbg !11
  %t.7791 = and i1 %t.7787, %t.7788, !dbg !11
  %t.7792 = and i1 %t.7791, %t.7789, !dbg !11
  %t.7793 = and i1 %t.7792, %t.7790, !dbg !11
  %t.7794 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7795 = zext i32 %t.7794 to i64, !dbg !11
  %t.7796 = mul i64 %t.7795, 128, !dbg !11
  %t.7797 = add i64 %t.7796, %t.7784, !dbg !11
  %t.7798 = icmp ult i64 %t.7797, %out_n0, !dbg !11
  %t.7799 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7800 = zext i32 %t.7799 to i64, !dbg !11
  %t.7801 = mul i64 %t.7800, 128, !dbg !11
  %t.7802 = add i64 %t.7801, %t.7785, !dbg !11
  %t.7803 = icmp ult i64 %t.7802, %out_n1, !dbg !11
  %t.7804 = and i1 %t.7793, %t.7798, !dbg !11
  %t.7805 = and i1 %t.7804, %t.7803, !dbg !11
  br i1 %t.7805, label %guard.taken.7806, label %guard.skip.7807, !dbg !11
guard.taken.7806:
  %t.7808 = mul i64 %t.7797, %out_s0, !dbg !11
  %t.7809 = add i64 %out_off, %t.7808, !dbg !11
  %t.7810 = mul i64 %t.7802, %out_s1, !dbg !11
  %t.7811 = add i64 %t.7809, %t.7810, !dbg !11
  %t.7812 = mul i64 %t.7811, 4, !dbg !11
  %t.7813 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7812, !dbg !11
  %t.7814 = bitcast i8 addrspace(1)* %t.7813 to float addrspace(1)*, !dbg !11
  store float %t.7786, float addrspace(1)* %t.7814, align 4, !dbg !11
  br label %guard.skip.7807, !dbg !11
guard.skip.7807:
  br label %choose.end.7683, !dbg !11
choose.end.7683:
  %t.7815 = add i64 80, 7, !dbg !11
  %t.7816 = add i64 %t.731, 7, !dbg !11
  %t.7817 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7818 = zext i32 %t.7817 to i64, !dbg !11
  %t.7819 = mul i64 %t.7818, 128, !dbg !11
  %t.7820 = add i64 %t.7819, 80, !dbg !11
  %t.7821 = icmp ult i64 %t.7820, %out_n0, !dbg !11
  %t.7822 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7823 = zext i32 %t.7822 to i64, !dbg !11
  %t.7824 = mul i64 %t.7823, 128, !dbg !11
  %t.7825 = add i64 %t.7824, %t.731, !dbg !11
  %t.7826 = icmp ult i64 %t.7825, %out_n1, !dbg !11
  %t.7827 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7828 = zext i32 %t.7827 to i64, !dbg !11
  %t.7829 = mul i64 %t.7828, 128, !dbg !11
  %t.7830 = add i64 %t.7829, %t.7815, !dbg !11
  %t.7831 = icmp ult i64 %t.7830, %out_n0, !dbg !11
  %t.7832 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7833 = zext i32 %t.7832 to i64, !dbg !11
  %t.7834 = mul i64 %t.7833, 128, !dbg !11
  %t.7835 = add i64 %t.7834, %t.7816, !dbg !11
  %t.7836 = icmp ult i64 %t.7835, %out_n1, !dbg !11
  %t.7837 = icmp sle i64 %t.714, 80, !dbg !11
  %t.7838 = icmp slt i64 80, %t.715, !dbg !11
  %t.7839 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.7840 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.7841 = and i1 %t.7837, %t.7838, !dbg !11
  %t.7842 = and i1 %t.7841, %t.7839, !dbg !11
  %t.7843 = and i1 %t.7842, %t.7840, !dbg !11
  %t.7844 = icmp sle i64 %t.714, %t.7815, !dbg !11
  %t.7845 = icmp slt i64 %t.7815, %t.715, !dbg !11
  %t.7846 = icmp sle i64 %t.716, %t.7816, !dbg !11
  %t.7847 = icmp slt i64 %t.7816, %t.717, !dbg !11
  %t.7848 = and i1 %t.7844, %t.7845, !dbg !11
  %t.7849 = and i1 %t.7848, %t.7846, !dbg !11
  %t.7850 = and i1 %t.7849, %t.7847, !dbg !11
  %t.7851 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.7852 = and i1 %t.7821, %t.7826, !dbg !11
  %t.7853 = and i1 %t.7852, %t.7831, !dbg !11
  %t.7854 = and i1 %t.7853, %t.7836, !dbg !11
  %t.7855 = and i1 %t.7854, %t.7843, !dbg !11
  %t.7856 = and i1 %t.7855, %t.7850, !dbg !11
  %t.7857 = and i1 %t.7856, %t.7851, !dbg !11
  br i1 %t.7857, label %choose.taken.7858, label %choose.missed.7859, !dbg !11
choose.taken.7858:
  %t.7861 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7862 = zext i32 %t.7861 to i64, !dbg !11
  %t.7863 = mul i64 %t.7862, 128, !dbg !11
  %t.7864 = add i64 %t.7863, 80, !dbg !11
  %t.7865 = icmp ult i64 %t.7864, %out_n0, !dbg !11
  %t.7866 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7867 = zext i32 %t.7866 to i64, !dbg !11
  %t.7868 = mul i64 %t.7867, 128, !dbg !11
  %t.7869 = add i64 %t.7868, %t.731, !dbg !11
  %t.7870 = icmp ult i64 %t.7869, %out_n1, !dbg !11
  %t.7871 = mul i64 %t.7864, %out_s0, !dbg !11
  %t.7872 = add i64 %out_off, %t.7871, !dbg !11
  %t.7873 = mul i64 %t.7869, %out_s1, !dbg !11
  %t.7874 = add i64 %t.7872, %t.7873, !dbg !11
  %t.7875 = mul i64 %t.7874, 4, !dbg !11
  %t.7876 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7875, !dbg !11
  %t.7877 = bitcast i8 addrspace(1)* %t.7876 to float addrspace(1)*, !dbg !11
  %t.7878 = load <64 x float>, <64 x float>* %acc.simd.40.slot, !dbg !11
  %t.7879 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.7880 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.7878, float addrspace(1)* %t.7877, <2 x i64> %t.7879, <2 x i64> %t.7880, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.7860, !dbg !11
choose.missed.7859:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7881 = load <64 x float>, <64 x float>* %acc.simd.40.slot, !dbg !11
  %t.7882 = mul i64 %t.713, 32, !dbg !11
  %t.7883 = mul i64 0, 4, !dbg !11
  %t.7884 = add i64 %t.7882, %t.7883, !dbg !11
  %t.7885 = lshr i64 %t.7884, 2, !dbg !11
  %t.7886 = and i64 %t.7884, 3, !dbg !11
  %t.7887 = shl i64 %t.7885, 2, !dbg !11
  %t.7888 = add i64 %t.7887, %t.7886, !dbg !11
  %t.7889 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7888, !dbg !11
  %t.7890 = bitcast i8 addrspace(3)* %t.7889 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.7881, float addrspace(3)* %t.7890, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.7891 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.7892 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.7893 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.7894 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.7895 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.7896 = mul i32 %t.7892, %t.7894, !dbg !11
  %t.7897 = mul i32 %t.7893, %t.7894, !dbg !11
  %t.7898 = mul i32 %t.7897, %t.7895, !dbg !11
  %t.7899 = add i32 %t.7891, %t.7896, !dbg !11
  %t.7900 = add i32 %t.7899, %t.7898, !dbg !11
  %t.7901 = zext i32 %t.7900 to i64, !dbg !11
  %t.7902 = and i64 %t.7901, 31, !dbg !11
  %t.7903 = lshr i64 %t.7901, 5, !dbg !11
  %t.7904 = add i64 %t.7902, 0, !dbg !11
  %t.7905 = lshr i64 %t.7904, 3, !dbg !11
  %t.7906 = and i64 %t.7904, 7, !dbg !11
  %t.7907 = add i64 %t.713, %t.7905, !dbg !11
  %t.7908 = mul i64 %t.7907, 32, !dbg !11
  %t.7909 = mul i64 %t.7906, 4, !dbg !11
  %t.7910 = add i64 %t.7908, %t.7909, !dbg !11
  %t.7911 = lshr i64 %t.7910, 2, !dbg !11
  %t.7912 = and i64 %t.7910, 3, !dbg !11
  %t.7913 = shl i64 %t.7911, 2, !dbg !11
  %t.7914 = add i64 %t.7913, %t.7912, !dbg !11
  %t.7915 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7914, !dbg !11
  %t.7916 = bitcast i8 addrspace(3)* %t.7915 to float addrspace(3)*, !dbg !11
  %t.7917 = add i64 80, %t.7905, !dbg !11
  %t.7918 = add i64 %t.731, %t.7906, !dbg !11
  %t.7919 = load float, float addrspace(3)* %t.7916, align 4, !dbg !11
  %t.7920 = icmp sle i64 %t.714, %t.7917, !dbg !11
  %t.7921 = icmp slt i64 %t.7917, %t.715, !dbg !11
  %t.7922 = icmp sle i64 %t.716, %t.7918, !dbg !11
  %t.7923 = icmp slt i64 %t.7918, %t.717, !dbg !11
  %t.7924 = and i1 %t.7920, %t.7921, !dbg !11
  %t.7925 = and i1 %t.7924, %t.7922, !dbg !11
  %t.7926 = and i1 %t.7925, %t.7923, !dbg !11
  %t.7927 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7928 = zext i32 %t.7927 to i64, !dbg !11
  %t.7929 = mul i64 %t.7928, 128, !dbg !11
  %t.7930 = add i64 %t.7929, %t.7917, !dbg !11
  %t.7931 = icmp ult i64 %t.7930, %out_n0, !dbg !11
  %t.7932 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7933 = zext i32 %t.7932 to i64, !dbg !11
  %t.7934 = mul i64 %t.7933, 128, !dbg !11
  %t.7935 = add i64 %t.7934, %t.7918, !dbg !11
  %t.7936 = icmp ult i64 %t.7935, %out_n1, !dbg !11
  %t.7937 = and i1 %t.7926, %t.7931, !dbg !11
  %t.7938 = and i1 %t.7937, %t.7936, !dbg !11
  br i1 %t.7938, label %guard.taken.7939, label %guard.skip.7940, !dbg !11
guard.taken.7939:
  %t.7941 = mul i64 %t.7930, %out_s0, !dbg !11
  %t.7942 = add i64 %out_off, %t.7941, !dbg !11
  %t.7943 = mul i64 %t.7935, %out_s1, !dbg !11
  %t.7944 = add i64 %t.7942, %t.7943, !dbg !11
  %t.7945 = mul i64 %t.7944, 4, !dbg !11
  %t.7946 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7945, !dbg !11
  %t.7947 = bitcast i8 addrspace(1)* %t.7946 to float addrspace(1)*, !dbg !11
  store float %t.7919, float addrspace(1)* %t.7947, align 4, !dbg !11
  br label %guard.skip.7940, !dbg !11
guard.skip.7940:
  %t.7948 = add i64 %t.7902, 32, !dbg !11
  %t.7949 = lshr i64 %t.7948, 3, !dbg !11
  %t.7950 = and i64 %t.7948, 7, !dbg !11
  %t.7951 = add i64 %t.713, %t.7949, !dbg !11
  %t.7952 = mul i64 %t.7951, 32, !dbg !11
  %t.7953 = mul i64 %t.7950, 4, !dbg !11
  %t.7954 = add i64 %t.7952, %t.7953, !dbg !11
  %t.7955 = lshr i64 %t.7954, 2, !dbg !11
  %t.7956 = and i64 %t.7954, 3, !dbg !11
  %t.7957 = shl i64 %t.7955, 2, !dbg !11
  %t.7958 = add i64 %t.7957, %t.7956, !dbg !11
  %t.7959 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.7958, !dbg !11
  %t.7960 = bitcast i8 addrspace(3)* %t.7959 to float addrspace(3)*, !dbg !11
  %t.7961 = add i64 80, %t.7949, !dbg !11
  %t.7962 = add i64 %t.731, %t.7950, !dbg !11
  %t.7963 = load float, float addrspace(3)* %t.7960, align 4, !dbg !11
  %t.7964 = icmp sle i64 %t.714, %t.7961, !dbg !11
  %t.7965 = icmp slt i64 %t.7961, %t.715, !dbg !11
  %t.7966 = icmp sle i64 %t.716, %t.7962, !dbg !11
  %t.7967 = icmp slt i64 %t.7962, %t.717, !dbg !11
  %t.7968 = and i1 %t.7964, %t.7965, !dbg !11
  %t.7969 = and i1 %t.7968, %t.7966, !dbg !11
  %t.7970 = and i1 %t.7969, %t.7967, !dbg !11
  %t.7971 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7972 = zext i32 %t.7971 to i64, !dbg !11
  %t.7973 = mul i64 %t.7972, 128, !dbg !11
  %t.7974 = add i64 %t.7973, %t.7961, !dbg !11
  %t.7975 = icmp ult i64 %t.7974, %out_n0, !dbg !11
  %t.7976 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.7977 = zext i32 %t.7976 to i64, !dbg !11
  %t.7978 = mul i64 %t.7977, 128, !dbg !11
  %t.7979 = add i64 %t.7978, %t.7962, !dbg !11
  %t.7980 = icmp ult i64 %t.7979, %out_n1, !dbg !11
  %t.7981 = and i1 %t.7970, %t.7975, !dbg !11
  %t.7982 = and i1 %t.7981, %t.7980, !dbg !11
  br i1 %t.7982, label %guard.taken.7983, label %guard.skip.7984, !dbg !11
guard.taken.7983:
  %t.7985 = mul i64 %t.7974, %out_s0, !dbg !11
  %t.7986 = add i64 %out_off, %t.7985, !dbg !11
  %t.7987 = mul i64 %t.7979, %out_s1, !dbg !11
  %t.7988 = add i64 %t.7986, %t.7987, !dbg !11
  %t.7989 = mul i64 %t.7988, 4, !dbg !11
  %t.7990 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.7989, !dbg !11
  %t.7991 = bitcast i8 addrspace(1)* %t.7990 to float addrspace(1)*, !dbg !11
  store float %t.7963, float addrspace(1)* %t.7991, align 4, !dbg !11
  br label %guard.skip.7984, !dbg !11
guard.skip.7984:
  br label %choose.end.7860, !dbg !11
choose.end.7860:
  %t.7992 = add i64 88, 7, !dbg !11
  %t.7993 = add i64 %t.731, 7, !dbg !11
  %t.7994 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.7995 = zext i32 %t.7994 to i64, !dbg !11
  %t.7996 = mul i64 %t.7995, 128, !dbg !11
  %t.7997 = add i64 %t.7996, 88, !dbg !11
  %t.7998 = icmp ult i64 %t.7997, %out_n0, !dbg !11
  %t.7999 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8000 = zext i32 %t.7999 to i64, !dbg !11
  %t.8001 = mul i64 %t.8000, 128, !dbg !11
  %t.8002 = add i64 %t.8001, %t.731, !dbg !11
  %t.8003 = icmp ult i64 %t.8002, %out_n1, !dbg !11
  %t.8004 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8005 = zext i32 %t.8004 to i64, !dbg !11
  %t.8006 = mul i64 %t.8005, 128, !dbg !11
  %t.8007 = add i64 %t.8006, %t.7992, !dbg !11
  %t.8008 = icmp ult i64 %t.8007, %out_n0, !dbg !11
  %t.8009 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8010 = zext i32 %t.8009 to i64, !dbg !11
  %t.8011 = mul i64 %t.8010, 128, !dbg !11
  %t.8012 = add i64 %t.8011, %t.7993, !dbg !11
  %t.8013 = icmp ult i64 %t.8012, %out_n1, !dbg !11
  %t.8014 = icmp sle i64 %t.714, 88, !dbg !11
  %t.8015 = icmp slt i64 88, %t.715, !dbg !11
  %t.8016 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.8017 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.8018 = and i1 %t.8014, %t.8015, !dbg !11
  %t.8019 = and i1 %t.8018, %t.8016, !dbg !11
  %t.8020 = and i1 %t.8019, %t.8017, !dbg !11
  %t.8021 = icmp sle i64 %t.714, %t.7992, !dbg !11
  %t.8022 = icmp slt i64 %t.7992, %t.715, !dbg !11
  %t.8023 = icmp sle i64 %t.716, %t.7993, !dbg !11
  %t.8024 = icmp slt i64 %t.7993, %t.717, !dbg !11
  %t.8025 = and i1 %t.8021, %t.8022, !dbg !11
  %t.8026 = and i1 %t.8025, %t.8023, !dbg !11
  %t.8027 = and i1 %t.8026, %t.8024, !dbg !11
  %t.8028 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8029 = and i1 %t.7998, %t.8003, !dbg !11
  %t.8030 = and i1 %t.8029, %t.8008, !dbg !11
  %t.8031 = and i1 %t.8030, %t.8013, !dbg !11
  %t.8032 = and i1 %t.8031, %t.8020, !dbg !11
  %t.8033 = and i1 %t.8032, %t.8027, !dbg !11
  %t.8034 = and i1 %t.8033, %t.8028, !dbg !11
  br i1 %t.8034, label %choose.taken.8035, label %choose.missed.8036, !dbg !11
choose.taken.8035:
  %t.8038 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8039 = zext i32 %t.8038 to i64, !dbg !11
  %t.8040 = mul i64 %t.8039, 128, !dbg !11
  %t.8041 = add i64 %t.8040, 88, !dbg !11
  %t.8042 = icmp ult i64 %t.8041, %out_n0, !dbg !11
  %t.8043 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8044 = zext i32 %t.8043 to i64, !dbg !11
  %t.8045 = mul i64 %t.8044, 128, !dbg !11
  %t.8046 = add i64 %t.8045, %t.731, !dbg !11
  %t.8047 = icmp ult i64 %t.8046, %out_n1, !dbg !11
  %t.8048 = mul i64 %t.8041, %out_s0, !dbg !11
  %t.8049 = add i64 %out_off, %t.8048, !dbg !11
  %t.8050 = mul i64 %t.8046, %out_s1, !dbg !11
  %t.8051 = add i64 %t.8049, %t.8050, !dbg !11
  %t.8052 = mul i64 %t.8051, 4, !dbg !11
  %t.8053 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8052, !dbg !11
  %t.8054 = bitcast i8 addrspace(1)* %t.8053 to float addrspace(1)*, !dbg !11
  %t.8055 = load <64 x float>, <64 x float>* %acc.simd.41.slot, !dbg !11
  %t.8056 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8057 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8055, float addrspace(1)* %t.8054, <2 x i64> %t.8056, <2 x i64> %t.8057, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8037, !dbg !11
choose.missed.8036:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8058 = load <64 x float>, <64 x float>* %acc.simd.41.slot, !dbg !11
  %t.8059 = mul i64 %t.713, 32, !dbg !11
  %t.8060 = mul i64 0, 4, !dbg !11
  %t.8061 = add i64 %t.8059, %t.8060, !dbg !11
  %t.8062 = lshr i64 %t.8061, 2, !dbg !11
  %t.8063 = and i64 %t.8061, 3, !dbg !11
  %t.8064 = shl i64 %t.8062, 2, !dbg !11
  %t.8065 = add i64 %t.8064, %t.8063, !dbg !11
  %t.8066 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8065, !dbg !11
  %t.8067 = bitcast i8 addrspace(3)* %t.8066 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8058, float addrspace(3)* %t.8067, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8068 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8069 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8070 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8071 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8072 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8073 = mul i32 %t.8069, %t.8071, !dbg !11
  %t.8074 = mul i32 %t.8070, %t.8071, !dbg !11
  %t.8075 = mul i32 %t.8074, %t.8072, !dbg !11
  %t.8076 = add i32 %t.8068, %t.8073, !dbg !11
  %t.8077 = add i32 %t.8076, %t.8075, !dbg !11
  %t.8078 = zext i32 %t.8077 to i64, !dbg !11
  %t.8079 = and i64 %t.8078, 31, !dbg !11
  %t.8080 = lshr i64 %t.8078, 5, !dbg !11
  %t.8081 = add i64 %t.8079, 0, !dbg !11
  %t.8082 = lshr i64 %t.8081, 3, !dbg !11
  %t.8083 = and i64 %t.8081, 7, !dbg !11
  %t.8084 = add i64 %t.713, %t.8082, !dbg !11
  %t.8085 = mul i64 %t.8084, 32, !dbg !11
  %t.8086 = mul i64 %t.8083, 4, !dbg !11
  %t.8087 = add i64 %t.8085, %t.8086, !dbg !11
  %t.8088 = lshr i64 %t.8087, 2, !dbg !11
  %t.8089 = and i64 %t.8087, 3, !dbg !11
  %t.8090 = shl i64 %t.8088, 2, !dbg !11
  %t.8091 = add i64 %t.8090, %t.8089, !dbg !11
  %t.8092 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8091, !dbg !11
  %t.8093 = bitcast i8 addrspace(3)* %t.8092 to float addrspace(3)*, !dbg !11
  %t.8094 = add i64 88, %t.8082, !dbg !11
  %t.8095 = add i64 %t.731, %t.8083, !dbg !11
  %t.8096 = load float, float addrspace(3)* %t.8093, align 4, !dbg !11
  %t.8097 = icmp sle i64 %t.714, %t.8094, !dbg !11
  %t.8098 = icmp slt i64 %t.8094, %t.715, !dbg !11
  %t.8099 = icmp sle i64 %t.716, %t.8095, !dbg !11
  %t.8100 = icmp slt i64 %t.8095, %t.717, !dbg !11
  %t.8101 = and i1 %t.8097, %t.8098, !dbg !11
  %t.8102 = and i1 %t.8101, %t.8099, !dbg !11
  %t.8103 = and i1 %t.8102, %t.8100, !dbg !11
  %t.8104 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8105 = zext i32 %t.8104 to i64, !dbg !11
  %t.8106 = mul i64 %t.8105, 128, !dbg !11
  %t.8107 = add i64 %t.8106, %t.8094, !dbg !11
  %t.8108 = icmp ult i64 %t.8107, %out_n0, !dbg !11
  %t.8109 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8110 = zext i32 %t.8109 to i64, !dbg !11
  %t.8111 = mul i64 %t.8110, 128, !dbg !11
  %t.8112 = add i64 %t.8111, %t.8095, !dbg !11
  %t.8113 = icmp ult i64 %t.8112, %out_n1, !dbg !11
  %t.8114 = and i1 %t.8103, %t.8108, !dbg !11
  %t.8115 = and i1 %t.8114, %t.8113, !dbg !11
  br i1 %t.8115, label %guard.taken.8116, label %guard.skip.8117, !dbg !11
guard.taken.8116:
  %t.8118 = mul i64 %t.8107, %out_s0, !dbg !11
  %t.8119 = add i64 %out_off, %t.8118, !dbg !11
  %t.8120 = mul i64 %t.8112, %out_s1, !dbg !11
  %t.8121 = add i64 %t.8119, %t.8120, !dbg !11
  %t.8122 = mul i64 %t.8121, 4, !dbg !11
  %t.8123 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8122, !dbg !11
  %t.8124 = bitcast i8 addrspace(1)* %t.8123 to float addrspace(1)*, !dbg !11
  store float %t.8096, float addrspace(1)* %t.8124, align 4, !dbg !11
  br label %guard.skip.8117, !dbg !11
guard.skip.8117:
  %t.8125 = add i64 %t.8079, 32, !dbg !11
  %t.8126 = lshr i64 %t.8125, 3, !dbg !11
  %t.8127 = and i64 %t.8125, 7, !dbg !11
  %t.8128 = add i64 %t.713, %t.8126, !dbg !11
  %t.8129 = mul i64 %t.8128, 32, !dbg !11
  %t.8130 = mul i64 %t.8127, 4, !dbg !11
  %t.8131 = add i64 %t.8129, %t.8130, !dbg !11
  %t.8132 = lshr i64 %t.8131, 2, !dbg !11
  %t.8133 = and i64 %t.8131, 3, !dbg !11
  %t.8134 = shl i64 %t.8132, 2, !dbg !11
  %t.8135 = add i64 %t.8134, %t.8133, !dbg !11
  %t.8136 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8135, !dbg !11
  %t.8137 = bitcast i8 addrspace(3)* %t.8136 to float addrspace(3)*, !dbg !11
  %t.8138 = add i64 88, %t.8126, !dbg !11
  %t.8139 = add i64 %t.731, %t.8127, !dbg !11
  %t.8140 = load float, float addrspace(3)* %t.8137, align 4, !dbg !11
  %t.8141 = icmp sle i64 %t.714, %t.8138, !dbg !11
  %t.8142 = icmp slt i64 %t.8138, %t.715, !dbg !11
  %t.8143 = icmp sle i64 %t.716, %t.8139, !dbg !11
  %t.8144 = icmp slt i64 %t.8139, %t.717, !dbg !11
  %t.8145 = and i1 %t.8141, %t.8142, !dbg !11
  %t.8146 = and i1 %t.8145, %t.8143, !dbg !11
  %t.8147 = and i1 %t.8146, %t.8144, !dbg !11
  %t.8148 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8149 = zext i32 %t.8148 to i64, !dbg !11
  %t.8150 = mul i64 %t.8149, 128, !dbg !11
  %t.8151 = add i64 %t.8150, %t.8138, !dbg !11
  %t.8152 = icmp ult i64 %t.8151, %out_n0, !dbg !11
  %t.8153 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8154 = zext i32 %t.8153 to i64, !dbg !11
  %t.8155 = mul i64 %t.8154, 128, !dbg !11
  %t.8156 = add i64 %t.8155, %t.8139, !dbg !11
  %t.8157 = icmp ult i64 %t.8156, %out_n1, !dbg !11
  %t.8158 = and i1 %t.8147, %t.8152, !dbg !11
  %t.8159 = and i1 %t.8158, %t.8157, !dbg !11
  br i1 %t.8159, label %guard.taken.8160, label %guard.skip.8161, !dbg !11
guard.taken.8160:
  %t.8162 = mul i64 %t.8151, %out_s0, !dbg !11
  %t.8163 = add i64 %out_off, %t.8162, !dbg !11
  %t.8164 = mul i64 %t.8156, %out_s1, !dbg !11
  %t.8165 = add i64 %t.8163, %t.8164, !dbg !11
  %t.8166 = mul i64 %t.8165, 4, !dbg !11
  %t.8167 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8166, !dbg !11
  %t.8168 = bitcast i8 addrspace(1)* %t.8167 to float addrspace(1)*, !dbg !11
  store float %t.8140, float addrspace(1)* %t.8168, align 4, !dbg !11
  br label %guard.skip.8161, !dbg !11
guard.skip.8161:
  br label %choose.end.8037, !dbg !11
choose.end.8037:
  %t.8169 = add i64 80, 7, !dbg !11
  %t.8170 = add i64 %t.732, 7, !dbg !11
  %t.8171 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8172 = zext i32 %t.8171 to i64, !dbg !11
  %t.8173 = mul i64 %t.8172, 128, !dbg !11
  %t.8174 = add i64 %t.8173, 80, !dbg !11
  %t.8175 = icmp ult i64 %t.8174, %out_n0, !dbg !11
  %t.8176 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8177 = zext i32 %t.8176 to i64, !dbg !11
  %t.8178 = mul i64 %t.8177, 128, !dbg !11
  %t.8179 = add i64 %t.8178, %t.732, !dbg !11
  %t.8180 = icmp ult i64 %t.8179, %out_n1, !dbg !11
  %t.8181 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8182 = zext i32 %t.8181 to i64, !dbg !11
  %t.8183 = mul i64 %t.8182, 128, !dbg !11
  %t.8184 = add i64 %t.8183, %t.8169, !dbg !11
  %t.8185 = icmp ult i64 %t.8184, %out_n0, !dbg !11
  %t.8186 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8187 = zext i32 %t.8186 to i64, !dbg !11
  %t.8188 = mul i64 %t.8187, 128, !dbg !11
  %t.8189 = add i64 %t.8188, %t.8170, !dbg !11
  %t.8190 = icmp ult i64 %t.8189, %out_n1, !dbg !11
  %t.8191 = icmp sle i64 %t.714, 80, !dbg !11
  %t.8192 = icmp slt i64 80, %t.715, !dbg !11
  %t.8193 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.8194 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.8195 = and i1 %t.8191, %t.8192, !dbg !11
  %t.8196 = and i1 %t.8195, %t.8193, !dbg !11
  %t.8197 = and i1 %t.8196, %t.8194, !dbg !11
  %t.8198 = icmp sle i64 %t.714, %t.8169, !dbg !11
  %t.8199 = icmp slt i64 %t.8169, %t.715, !dbg !11
  %t.8200 = icmp sle i64 %t.716, %t.8170, !dbg !11
  %t.8201 = icmp slt i64 %t.8170, %t.717, !dbg !11
  %t.8202 = and i1 %t.8198, %t.8199, !dbg !11
  %t.8203 = and i1 %t.8202, %t.8200, !dbg !11
  %t.8204 = and i1 %t.8203, %t.8201, !dbg !11
  %t.8205 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8206 = and i1 %t.8175, %t.8180, !dbg !11
  %t.8207 = and i1 %t.8206, %t.8185, !dbg !11
  %t.8208 = and i1 %t.8207, %t.8190, !dbg !11
  %t.8209 = and i1 %t.8208, %t.8197, !dbg !11
  %t.8210 = and i1 %t.8209, %t.8204, !dbg !11
  %t.8211 = and i1 %t.8210, %t.8205, !dbg !11
  br i1 %t.8211, label %choose.taken.8212, label %choose.missed.8213, !dbg !11
choose.taken.8212:
  %t.8215 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8216 = zext i32 %t.8215 to i64, !dbg !11
  %t.8217 = mul i64 %t.8216, 128, !dbg !11
  %t.8218 = add i64 %t.8217, 80, !dbg !11
  %t.8219 = icmp ult i64 %t.8218, %out_n0, !dbg !11
  %t.8220 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8221 = zext i32 %t.8220 to i64, !dbg !11
  %t.8222 = mul i64 %t.8221, 128, !dbg !11
  %t.8223 = add i64 %t.8222, %t.732, !dbg !11
  %t.8224 = icmp ult i64 %t.8223, %out_n1, !dbg !11
  %t.8225 = mul i64 %t.8218, %out_s0, !dbg !11
  %t.8226 = add i64 %out_off, %t.8225, !dbg !11
  %t.8227 = mul i64 %t.8223, %out_s1, !dbg !11
  %t.8228 = add i64 %t.8226, %t.8227, !dbg !11
  %t.8229 = mul i64 %t.8228, 4, !dbg !11
  %t.8230 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8229, !dbg !11
  %t.8231 = bitcast i8 addrspace(1)* %t.8230 to float addrspace(1)*, !dbg !11
  %t.8232 = load <64 x float>, <64 x float>* %acc.simd.42.slot, !dbg !11
  %t.8233 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8234 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8232, float addrspace(1)* %t.8231, <2 x i64> %t.8233, <2 x i64> %t.8234, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8214, !dbg !11
choose.missed.8213:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8235 = load <64 x float>, <64 x float>* %acc.simd.42.slot, !dbg !11
  %t.8236 = mul i64 %t.713, 32, !dbg !11
  %t.8237 = mul i64 0, 4, !dbg !11
  %t.8238 = add i64 %t.8236, %t.8237, !dbg !11
  %t.8239 = lshr i64 %t.8238, 2, !dbg !11
  %t.8240 = and i64 %t.8238, 3, !dbg !11
  %t.8241 = shl i64 %t.8239, 2, !dbg !11
  %t.8242 = add i64 %t.8241, %t.8240, !dbg !11
  %t.8243 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8242, !dbg !11
  %t.8244 = bitcast i8 addrspace(3)* %t.8243 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8235, float addrspace(3)* %t.8244, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8245 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8246 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8247 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8248 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8249 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8250 = mul i32 %t.8246, %t.8248, !dbg !11
  %t.8251 = mul i32 %t.8247, %t.8248, !dbg !11
  %t.8252 = mul i32 %t.8251, %t.8249, !dbg !11
  %t.8253 = add i32 %t.8245, %t.8250, !dbg !11
  %t.8254 = add i32 %t.8253, %t.8252, !dbg !11
  %t.8255 = zext i32 %t.8254 to i64, !dbg !11
  %t.8256 = and i64 %t.8255, 31, !dbg !11
  %t.8257 = lshr i64 %t.8255, 5, !dbg !11
  %t.8258 = add i64 %t.8256, 0, !dbg !11
  %t.8259 = lshr i64 %t.8258, 3, !dbg !11
  %t.8260 = and i64 %t.8258, 7, !dbg !11
  %t.8261 = add i64 %t.713, %t.8259, !dbg !11
  %t.8262 = mul i64 %t.8261, 32, !dbg !11
  %t.8263 = mul i64 %t.8260, 4, !dbg !11
  %t.8264 = add i64 %t.8262, %t.8263, !dbg !11
  %t.8265 = lshr i64 %t.8264, 2, !dbg !11
  %t.8266 = and i64 %t.8264, 3, !dbg !11
  %t.8267 = shl i64 %t.8265, 2, !dbg !11
  %t.8268 = add i64 %t.8267, %t.8266, !dbg !11
  %t.8269 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8268, !dbg !11
  %t.8270 = bitcast i8 addrspace(3)* %t.8269 to float addrspace(3)*, !dbg !11
  %t.8271 = add i64 80, %t.8259, !dbg !11
  %t.8272 = add i64 %t.732, %t.8260, !dbg !11
  %t.8273 = load float, float addrspace(3)* %t.8270, align 4, !dbg !11
  %t.8274 = icmp sle i64 %t.714, %t.8271, !dbg !11
  %t.8275 = icmp slt i64 %t.8271, %t.715, !dbg !11
  %t.8276 = icmp sle i64 %t.716, %t.8272, !dbg !11
  %t.8277 = icmp slt i64 %t.8272, %t.717, !dbg !11
  %t.8278 = and i1 %t.8274, %t.8275, !dbg !11
  %t.8279 = and i1 %t.8278, %t.8276, !dbg !11
  %t.8280 = and i1 %t.8279, %t.8277, !dbg !11
  %t.8281 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8282 = zext i32 %t.8281 to i64, !dbg !11
  %t.8283 = mul i64 %t.8282, 128, !dbg !11
  %t.8284 = add i64 %t.8283, %t.8271, !dbg !11
  %t.8285 = icmp ult i64 %t.8284, %out_n0, !dbg !11
  %t.8286 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8287 = zext i32 %t.8286 to i64, !dbg !11
  %t.8288 = mul i64 %t.8287, 128, !dbg !11
  %t.8289 = add i64 %t.8288, %t.8272, !dbg !11
  %t.8290 = icmp ult i64 %t.8289, %out_n1, !dbg !11
  %t.8291 = and i1 %t.8280, %t.8285, !dbg !11
  %t.8292 = and i1 %t.8291, %t.8290, !dbg !11
  br i1 %t.8292, label %guard.taken.8293, label %guard.skip.8294, !dbg !11
guard.taken.8293:
  %t.8295 = mul i64 %t.8284, %out_s0, !dbg !11
  %t.8296 = add i64 %out_off, %t.8295, !dbg !11
  %t.8297 = mul i64 %t.8289, %out_s1, !dbg !11
  %t.8298 = add i64 %t.8296, %t.8297, !dbg !11
  %t.8299 = mul i64 %t.8298, 4, !dbg !11
  %t.8300 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8299, !dbg !11
  %t.8301 = bitcast i8 addrspace(1)* %t.8300 to float addrspace(1)*, !dbg !11
  store float %t.8273, float addrspace(1)* %t.8301, align 4, !dbg !11
  br label %guard.skip.8294, !dbg !11
guard.skip.8294:
  %t.8302 = add i64 %t.8256, 32, !dbg !11
  %t.8303 = lshr i64 %t.8302, 3, !dbg !11
  %t.8304 = and i64 %t.8302, 7, !dbg !11
  %t.8305 = add i64 %t.713, %t.8303, !dbg !11
  %t.8306 = mul i64 %t.8305, 32, !dbg !11
  %t.8307 = mul i64 %t.8304, 4, !dbg !11
  %t.8308 = add i64 %t.8306, %t.8307, !dbg !11
  %t.8309 = lshr i64 %t.8308, 2, !dbg !11
  %t.8310 = and i64 %t.8308, 3, !dbg !11
  %t.8311 = shl i64 %t.8309, 2, !dbg !11
  %t.8312 = add i64 %t.8311, %t.8310, !dbg !11
  %t.8313 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8312, !dbg !11
  %t.8314 = bitcast i8 addrspace(3)* %t.8313 to float addrspace(3)*, !dbg !11
  %t.8315 = add i64 80, %t.8303, !dbg !11
  %t.8316 = add i64 %t.732, %t.8304, !dbg !11
  %t.8317 = load float, float addrspace(3)* %t.8314, align 4, !dbg !11
  %t.8318 = icmp sle i64 %t.714, %t.8315, !dbg !11
  %t.8319 = icmp slt i64 %t.8315, %t.715, !dbg !11
  %t.8320 = icmp sle i64 %t.716, %t.8316, !dbg !11
  %t.8321 = icmp slt i64 %t.8316, %t.717, !dbg !11
  %t.8322 = and i1 %t.8318, %t.8319, !dbg !11
  %t.8323 = and i1 %t.8322, %t.8320, !dbg !11
  %t.8324 = and i1 %t.8323, %t.8321, !dbg !11
  %t.8325 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8326 = zext i32 %t.8325 to i64, !dbg !11
  %t.8327 = mul i64 %t.8326, 128, !dbg !11
  %t.8328 = add i64 %t.8327, %t.8315, !dbg !11
  %t.8329 = icmp ult i64 %t.8328, %out_n0, !dbg !11
  %t.8330 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8331 = zext i32 %t.8330 to i64, !dbg !11
  %t.8332 = mul i64 %t.8331, 128, !dbg !11
  %t.8333 = add i64 %t.8332, %t.8316, !dbg !11
  %t.8334 = icmp ult i64 %t.8333, %out_n1, !dbg !11
  %t.8335 = and i1 %t.8324, %t.8329, !dbg !11
  %t.8336 = and i1 %t.8335, %t.8334, !dbg !11
  br i1 %t.8336, label %guard.taken.8337, label %guard.skip.8338, !dbg !11
guard.taken.8337:
  %t.8339 = mul i64 %t.8328, %out_s0, !dbg !11
  %t.8340 = add i64 %out_off, %t.8339, !dbg !11
  %t.8341 = mul i64 %t.8333, %out_s1, !dbg !11
  %t.8342 = add i64 %t.8340, %t.8341, !dbg !11
  %t.8343 = mul i64 %t.8342, 4, !dbg !11
  %t.8344 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8343, !dbg !11
  %t.8345 = bitcast i8 addrspace(1)* %t.8344 to float addrspace(1)*, !dbg !11
  store float %t.8317, float addrspace(1)* %t.8345, align 4, !dbg !11
  br label %guard.skip.8338, !dbg !11
guard.skip.8338:
  br label %choose.end.8214, !dbg !11
choose.end.8214:
  %t.8346 = add i64 88, 7, !dbg !11
  %t.8347 = add i64 %t.732, 7, !dbg !11
  %t.8348 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8349 = zext i32 %t.8348 to i64, !dbg !11
  %t.8350 = mul i64 %t.8349, 128, !dbg !11
  %t.8351 = add i64 %t.8350, 88, !dbg !11
  %t.8352 = icmp ult i64 %t.8351, %out_n0, !dbg !11
  %t.8353 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8354 = zext i32 %t.8353 to i64, !dbg !11
  %t.8355 = mul i64 %t.8354, 128, !dbg !11
  %t.8356 = add i64 %t.8355, %t.732, !dbg !11
  %t.8357 = icmp ult i64 %t.8356, %out_n1, !dbg !11
  %t.8358 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8359 = zext i32 %t.8358 to i64, !dbg !11
  %t.8360 = mul i64 %t.8359, 128, !dbg !11
  %t.8361 = add i64 %t.8360, %t.8346, !dbg !11
  %t.8362 = icmp ult i64 %t.8361, %out_n0, !dbg !11
  %t.8363 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8364 = zext i32 %t.8363 to i64, !dbg !11
  %t.8365 = mul i64 %t.8364, 128, !dbg !11
  %t.8366 = add i64 %t.8365, %t.8347, !dbg !11
  %t.8367 = icmp ult i64 %t.8366, %out_n1, !dbg !11
  %t.8368 = icmp sle i64 %t.714, 88, !dbg !11
  %t.8369 = icmp slt i64 88, %t.715, !dbg !11
  %t.8370 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.8371 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.8372 = and i1 %t.8368, %t.8369, !dbg !11
  %t.8373 = and i1 %t.8372, %t.8370, !dbg !11
  %t.8374 = and i1 %t.8373, %t.8371, !dbg !11
  %t.8375 = icmp sle i64 %t.714, %t.8346, !dbg !11
  %t.8376 = icmp slt i64 %t.8346, %t.715, !dbg !11
  %t.8377 = icmp sle i64 %t.716, %t.8347, !dbg !11
  %t.8378 = icmp slt i64 %t.8347, %t.717, !dbg !11
  %t.8379 = and i1 %t.8375, %t.8376, !dbg !11
  %t.8380 = and i1 %t.8379, %t.8377, !dbg !11
  %t.8381 = and i1 %t.8380, %t.8378, !dbg !11
  %t.8382 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8383 = and i1 %t.8352, %t.8357, !dbg !11
  %t.8384 = and i1 %t.8383, %t.8362, !dbg !11
  %t.8385 = and i1 %t.8384, %t.8367, !dbg !11
  %t.8386 = and i1 %t.8385, %t.8374, !dbg !11
  %t.8387 = and i1 %t.8386, %t.8381, !dbg !11
  %t.8388 = and i1 %t.8387, %t.8382, !dbg !11
  br i1 %t.8388, label %choose.taken.8389, label %choose.missed.8390, !dbg !11
choose.taken.8389:
  %t.8392 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8393 = zext i32 %t.8392 to i64, !dbg !11
  %t.8394 = mul i64 %t.8393, 128, !dbg !11
  %t.8395 = add i64 %t.8394, 88, !dbg !11
  %t.8396 = icmp ult i64 %t.8395, %out_n0, !dbg !11
  %t.8397 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8398 = zext i32 %t.8397 to i64, !dbg !11
  %t.8399 = mul i64 %t.8398, 128, !dbg !11
  %t.8400 = add i64 %t.8399, %t.732, !dbg !11
  %t.8401 = icmp ult i64 %t.8400, %out_n1, !dbg !11
  %t.8402 = mul i64 %t.8395, %out_s0, !dbg !11
  %t.8403 = add i64 %out_off, %t.8402, !dbg !11
  %t.8404 = mul i64 %t.8400, %out_s1, !dbg !11
  %t.8405 = add i64 %t.8403, %t.8404, !dbg !11
  %t.8406 = mul i64 %t.8405, 4, !dbg !11
  %t.8407 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8406, !dbg !11
  %t.8408 = bitcast i8 addrspace(1)* %t.8407 to float addrspace(1)*, !dbg !11
  %t.8409 = load <64 x float>, <64 x float>* %acc.simd.43.slot, !dbg !11
  %t.8410 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8411 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8409, float addrspace(1)* %t.8408, <2 x i64> %t.8410, <2 x i64> %t.8411, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8391, !dbg !11
choose.missed.8390:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8412 = load <64 x float>, <64 x float>* %acc.simd.43.slot, !dbg !11
  %t.8413 = mul i64 %t.713, 32, !dbg !11
  %t.8414 = mul i64 0, 4, !dbg !11
  %t.8415 = add i64 %t.8413, %t.8414, !dbg !11
  %t.8416 = lshr i64 %t.8415, 2, !dbg !11
  %t.8417 = and i64 %t.8415, 3, !dbg !11
  %t.8418 = shl i64 %t.8416, 2, !dbg !11
  %t.8419 = add i64 %t.8418, %t.8417, !dbg !11
  %t.8420 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8419, !dbg !11
  %t.8421 = bitcast i8 addrspace(3)* %t.8420 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8412, float addrspace(3)* %t.8421, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8422 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8423 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8424 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8425 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8426 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8427 = mul i32 %t.8423, %t.8425, !dbg !11
  %t.8428 = mul i32 %t.8424, %t.8425, !dbg !11
  %t.8429 = mul i32 %t.8428, %t.8426, !dbg !11
  %t.8430 = add i32 %t.8422, %t.8427, !dbg !11
  %t.8431 = add i32 %t.8430, %t.8429, !dbg !11
  %t.8432 = zext i32 %t.8431 to i64, !dbg !11
  %t.8433 = and i64 %t.8432, 31, !dbg !11
  %t.8434 = lshr i64 %t.8432, 5, !dbg !11
  %t.8435 = add i64 %t.8433, 0, !dbg !11
  %t.8436 = lshr i64 %t.8435, 3, !dbg !11
  %t.8437 = and i64 %t.8435, 7, !dbg !11
  %t.8438 = add i64 %t.713, %t.8436, !dbg !11
  %t.8439 = mul i64 %t.8438, 32, !dbg !11
  %t.8440 = mul i64 %t.8437, 4, !dbg !11
  %t.8441 = add i64 %t.8439, %t.8440, !dbg !11
  %t.8442 = lshr i64 %t.8441, 2, !dbg !11
  %t.8443 = and i64 %t.8441, 3, !dbg !11
  %t.8444 = shl i64 %t.8442, 2, !dbg !11
  %t.8445 = add i64 %t.8444, %t.8443, !dbg !11
  %t.8446 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8445, !dbg !11
  %t.8447 = bitcast i8 addrspace(3)* %t.8446 to float addrspace(3)*, !dbg !11
  %t.8448 = add i64 88, %t.8436, !dbg !11
  %t.8449 = add i64 %t.732, %t.8437, !dbg !11
  %t.8450 = load float, float addrspace(3)* %t.8447, align 4, !dbg !11
  %t.8451 = icmp sle i64 %t.714, %t.8448, !dbg !11
  %t.8452 = icmp slt i64 %t.8448, %t.715, !dbg !11
  %t.8453 = icmp sle i64 %t.716, %t.8449, !dbg !11
  %t.8454 = icmp slt i64 %t.8449, %t.717, !dbg !11
  %t.8455 = and i1 %t.8451, %t.8452, !dbg !11
  %t.8456 = and i1 %t.8455, %t.8453, !dbg !11
  %t.8457 = and i1 %t.8456, %t.8454, !dbg !11
  %t.8458 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8459 = zext i32 %t.8458 to i64, !dbg !11
  %t.8460 = mul i64 %t.8459, 128, !dbg !11
  %t.8461 = add i64 %t.8460, %t.8448, !dbg !11
  %t.8462 = icmp ult i64 %t.8461, %out_n0, !dbg !11
  %t.8463 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8464 = zext i32 %t.8463 to i64, !dbg !11
  %t.8465 = mul i64 %t.8464, 128, !dbg !11
  %t.8466 = add i64 %t.8465, %t.8449, !dbg !11
  %t.8467 = icmp ult i64 %t.8466, %out_n1, !dbg !11
  %t.8468 = and i1 %t.8457, %t.8462, !dbg !11
  %t.8469 = and i1 %t.8468, %t.8467, !dbg !11
  br i1 %t.8469, label %guard.taken.8470, label %guard.skip.8471, !dbg !11
guard.taken.8470:
  %t.8472 = mul i64 %t.8461, %out_s0, !dbg !11
  %t.8473 = add i64 %out_off, %t.8472, !dbg !11
  %t.8474 = mul i64 %t.8466, %out_s1, !dbg !11
  %t.8475 = add i64 %t.8473, %t.8474, !dbg !11
  %t.8476 = mul i64 %t.8475, 4, !dbg !11
  %t.8477 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8476, !dbg !11
  %t.8478 = bitcast i8 addrspace(1)* %t.8477 to float addrspace(1)*, !dbg !11
  store float %t.8450, float addrspace(1)* %t.8478, align 4, !dbg !11
  br label %guard.skip.8471, !dbg !11
guard.skip.8471:
  %t.8479 = add i64 %t.8433, 32, !dbg !11
  %t.8480 = lshr i64 %t.8479, 3, !dbg !11
  %t.8481 = and i64 %t.8479, 7, !dbg !11
  %t.8482 = add i64 %t.713, %t.8480, !dbg !11
  %t.8483 = mul i64 %t.8482, 32, !dbg !11
  %t.8484 = mul i64 %t.8481, 4, !dbg !11
  %t.8485 = add i64 %t.8483, %t.8484, !dbg !11
  %t.8486 = lshr i64 %t.8485, 2, !dbg !11
  %t.8487 = and i64 %t.8485, 3, !dbg !11
  %t.8488 = shl i64 %t.8486, 2, !dbg !11
  %t.8489 = add i64 %t.8488, %t.8487, !dbg !11
  %t.8490 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8489, !dbg !11
  %t.8491 = bitcast i8 addrspace(3)* %t.8490 to float addrspace(3)*, !dbg !11
  %t.8492 = add i64 88, %t.8480, !dbg !11
  %t.8493 = add i64 %t.732, %t.8481, !dbg !11
  %t.8494 = load float, float addrspace(3)* %t.8491, align 4, !dbg !11
  %t.8495 = icmp sle i64 %t.714, %t.8492, !dbg !11
  %t.8496 = icmp slt i64 %t.8492, %t.715, !dbg !11
  %t.8497 = icmp sle i64 %t.716, %t.8493, !dbg !11
  %t.8498 = icmp slt i64 %t.8493, %t.717, !dbg !11
  %t.8499 = and i1 %t.8495, %t.8496, !dbg !11
  %t.8500 = and i1 %t.8499, %t.8497, !dbg !11
  %t.8501 = and i1 %t.8500, %t.8498, !dbg !11
  %t.8502 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8503 = zext i32 %t.8502 to i64, !dbg !11
  %t.8504 = mul i64 %t.8503, 128, !dbg !11
  %t.8505 = add i64 %t.8504, %t.8492, !dbg !11
  %t.8506 = icmp ult i64 %t.8505, %out_n0, !dbg !11
  %t.8507 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8508 = zext i32 %t.8507 to i64, !dbg !11
  %t.8509 = mul i64 %t.8508, 128, !dbg !11
  %t.8510 = add i64 %t.8509, %t.8493, !dbg !11
  %t.8511 = icmp ult i64 %t.8510, %out_n1, !dbg !11
  %t.8512 = and i1 %t.8501, %t.8506, !dbg !11
  %t.8513 = and i1 %t.8512, %t.8511, !dbg !11
  br i1 %t.8513, label %guard.taken.8514, label %guard.skip.8515, !dbg !11
guard.taken.8514:
  %t.8516 = mul i64 %t.8505, %out_s0, !dbg !11
  %t.8517 = add i64 %out_off, %t.8516, !dbg !11
  %t.8518 = mul i64 %t.8510, %out_s1, !dbg !11
  %t.8519 = add i64 %t.8517, %t.8518, !dbg !11
  %t.8520 = mul i64 %t.8519, 4, !dbg !11
  %t.8521 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8520, !dbg !11
  %t.8522 = bitcast i8 addrspace(1)* %t.8521 to float addrspace(1)*, !dbg !11
  store float %t.8494, float addrspace(1)* %t.8522, align 4, !dbg !11
  br label %guard.skip.8515, !dbg !11
guard.skip.8515:
  br label %choose.end.8391, !dbg !11
choose.end.8391:
  %t.8523 = add i64 80, 7, !dbg !11
  %t.8524 = add i64 %t.733, 7, !dbg !11
  %t.8525 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8526 = zext i32 %t.8525 to i64, !dbg !11
  %t.8527 = mul i64 %t.8526, 128, !dbg !11
  %t.8528 = add i64 %t.8527, 80, !dbg !11
  %t.8529 = icmp ult i64 %t.8528, %out_n0, !dbg !11
  %t.8530 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8531 = zext i32 %t.8530 to i64, !dbg !11
  %t.8532 = mul i64 %t.8531, 128, !dbg !11
  %t.8533 = add i64 %t.8532, %t.733, !dbg !11
  %t.8534 = icmp ult i64 %t.8533, %out_n1, !dbg !11
  %t.8535 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8536 = zext i32 %t.8535 to i64, !dbg !11
  %t.8537 = mul i64 %t.8536, 128, !dbg !11
  %t.8538 = add i64 %t.8537, %t.8523, !dbg !11
  %t.8539 = icmp ult i64 %t.8538, %out_n0, !dbg !11
  %t.8540 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8541 = zext i32 %t.8540 to i64, !dbg !11
  %t.8542 = mul i64 %t.8541, 128, !dbg !11
  %t.8543 = add i64 %t.8542, %t.8524, !dbg !11
  %t.8544 = icmp ult i64 %t.8543, %out_n1, !dbg !11
  %t.8545 = icmp sle i64 %t.714, 80, !dbg !11
  %t.8546 = icmp slt i64 80, %t.715, !dbg !11
  %t.8547 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.8548 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.8549 = and i1 %t.8545, %t.8546, !dbg !11
  %t.8550 = and i1 %t.8549, %t.8547, !dbg !11
  %t.8551 = and i1 %t.8550, %t.8548, !dbg !11
  %t.8552 = icmp sle i64 %t.714, %t.8523, !dbg !11
  %t.8553 = icmp slt i64 %t.8523, %t.715, !dbg !11
  %t.8554 = icmp sle i64 %t.716, %t.8524, !dbg !11
  %t.8555 = icmp slt i64 %t.8524, %t.717, !dbg !11
  %t.8556 = and i1 %t.8552, %t.8553, !dbg !11
  %t.8557 = and i1 %t.8556, %t.8554, !dbg !11
  %t.8558 = and i1 %t.8557, %t.8555, !dbg !11
  %t.8559 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8560 = and i1 %t.8529, %t.8534, !dbg !11
  %t.8561 = and i1 %t.8560, %t.8539, !dbg !11
  %t.8562 = and i1 %t.8561, %t.8544, !dbg !11
  %t.8563 = and i1 %t.8562, %t.8551, !dbg !11
  %t.8564 = and i1 %t.8563, %t.8558, !dbg !11
  %t.8565 = and i1 %t.8564, %t.8559, !dbg !11
  br i1 %t.8565, label %choose.taken.8566, label %choose.missed.8567, !dbg !11
choose.taken.8566:
  %t.8569 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8570 = zext i32 %t.8569 to i64, !dbg !11
  %t.8571 = mul i64 %t.8570, 128, !dbg !11
  %t.8572 = add i64 %t.8571, 80, !dbg !11
  %t.8573 = icmp ult i64 %t.8572, %out_n0, !dbg !11
  %t.8574 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8575 = zext i32 %t.8574 to i64, !dbg !11
  %t.8576 = mul i64 %t.8575, 128, !dbg !11
  %t.8577 = add i64 %t.8576, %t.733, !dbg !11
  %t.8578 = icmp ult i64 %t.8577, %out_n1, !dbg !11
  %t.8579 = mul i64 %t.8572, %out_s0, !dbg !11
  %t.8580 = add i64 %out_off, %t.8579, !dbg !11
  %t.8581 = mul i64 %t.8577, %out_s1, !dbg !11
  %t.8582 = add i64 %t.8580, %t.8581, !dbg !11
  %t.8583 = mul i64 %t.8582, 4, !dbg !11
  %t.8584 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8583, !dbg !11
  %t.8585 = bitcast i8 addrspace(1)* %t.8584 to float addrspace(1)*, !dbg !11
  %t.8586 = load <64 x float>, <64 x float>* %acc.simd.44.slot, !dbg !11
  %t.8587 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8588 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8586, float addrspace(1)* %t.8585, <2 x i64> %t.8587, <2 x i64> %t.8588, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8568, !dbg !11
choose.missed.8567:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8589 = load <64 x float>, <64 x float>* %acc.simd.44.slot, !dbg !11
  %t.8590 = mul i64 %t.713, 32, !dbg !11
  %t.8591 = mul i64 0, 4, !dbg !11
  %t.8592 = add i64 %t.8590, %t.8591, !dbg !11
  %t.8593 = lshr i64 %t.8592, 2, !dbg !11
  %t.8594 = and i64 %t.8592, 3, !dbg !11
  %t.8595 = shl i64 %t.8593, 2, !dbg !11
  %t.8596 = add i64 %t.8595, %t.8594, !dbg !11
  %t.8597 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8596, !dbg !11
  %t.8598 = bitcast i8 addrspace(3)* %t.8597 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8589, float addrspace(3)* %t.8598, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8599 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8600 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8601 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8602 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8603 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8604 = mul i32 %t.8600, %t.8602, !dbg !11
  %t.8605 = mul i32 %t.8601, %t.8602, !dbg !11
  %t.8606 = mul i32 %t.8605, %t.8603, !dbg !11
  %t.8607 = add i32 %t.8599, %t.8604, !dbg !11
  %t.8608 = add i32 %t.8607, %t.8606, !dbg !11
  %t.8609 = zext i32 %t.8608 to i64, !dbg !11
  %t.8610 = and i64 %t.8609, 31, !dbg !11
  %t.8611 = lshr i64 %t.8609, 5, !dbg !11
  %t.8612 = add i64 %t.8610, 0, !dbg !11
  %t.8613 = lshr i64 %t.8612, 3, !dbg !11
  %t.8614 = and i64 %t.8612, 7, !dbg !11
  %t.8615 = add i64 %t.713, %t.8613, !dbg !11
  %t.8616 = mul i64 %t.8615, 32, !dbg !11
  %t.8617 = mul i64 %t.8614, 4, !dbg !11
  %t.8618 = add i64 %t.8616, %t.8617, !dbg !11
  %t.8619 = lshr i64 %t.8618, 2, !dbg !11
  %t.8620 = and i64 %t.8618, 3, !dbg !11
  %t.8621 = shl i64 %t.8619, 2, !dbg !11
  %t.8622 = add i64 %t.8621, %t.8620, !dbg !11
  %t.8623 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8622, !dbg !11
  %t.8624 = bitcast i8 addrspace(3)* %t.8623 to float addrspace(3)*, !dbg !11
  %t.8625 = add i64 80, %t.8613, !dbg !11
  %t.8626 = add i64 %t.733, %t.8614, !dbg !11
  %t.8627 = load float, float addrspace(3)* %t.8624, align 4, !dbg !11
  %t.8628 = icmp sle i64 %t.714, %t.8625, !dbg !11
  %t.8629 = icmp slt i64 %t.8625, %t.715, !dbg !11
  %t.8630 = icmp sle i64 %t.716, %t.8626, !dbg !11
  %t.8631 = icmp slt i64 %t.8626, %t.717, !dbg !11
  %t.8632 = and i1 %t.8628, %t.8629, !dbg !11
  %t.8633 = and i1 %t.8632, %t.8630, !dbg !11
  %t.8634 = and i1 %t.8633, %t.8631, !dbg !11
  %t.8635 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8636 = zext i32 %t.8635 to i64, !dbg !11
  %t.8637 = mul i64 %t.8636, 128, !dbg !11
  %t.8638 = add i64 %t.8637, %t.8625, !dbg !11
  %t.8639 = icmp ult i64 %t.8638, %out_n0, !dbg !11
  %t.8640 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8641 = zext i32 %t.8640 to i64, !dbg !11
  %t.8642 = mul i64 %t.8641, 128, !dbg !11
  %t.8643 = add i64 %t.8642, %t.8626, !dbg !11
  %t.8644 = icmp ult i64 %t.8643, %out_n1, !dbg !11
  %t.8645 = and i1 %t.8634, %t.8639, !dbg !11
  %t.8646 = and i1 %t.8645, %t.8644, !dbg !11
  br i1 %t.8646, label %guard.taken.8647, label %guard.skip.8648, !dbg !11
guard.taken.8647:
  %t.8649 = mul i64 %t.8638, %out_s0, !dbg !11
  %t.8650 = add i64 %out_off, %t.8649, !dbg !11
  %t.8651 = mul i64 %t.8643, %out_s1, !dbg !11
  %t.8652 = add i64 %t.8650, %t.8651, !dbg !11
  %t.8653 = mul i64 %t.8652, 4, !dbg !11
  %t.8654 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8653, !dbg !11
  %t.8655 = bitcast i8 addrspace(1)* %t.8654 to float addrspace(1)*, !dbg !11
  store float %t.8627, float addrspace(1)* %t.8655, align 4, !dbg !11
  br label %guard.skip.8648, !dbg !11
guard.skip.8648:
  %t.8656 = add i64 %t.8610, 32, !dbg !11
  %t.8657 = lshr i64 %t.8656, 3, !dbg !11
  %t.8658 = and i64 %t.8656, 7, !dbg !11
  %t.8659 = add i64 %t.713, %t.8657, !dbg !11
  %t.8660 = mul i64 %t.8659, 32, !dbg !11
  %t.8661 = mul i64 %t.8658, 4, !dbg !11
  %t.8662 = add i64 %t.8660, %t.8661, !dbg !11
  %t.8663 = lshr i64 %t.8662, 2, !dbg !11
  %t.8664 = and i64 %t.8662, 3, !dbg !11
  %t.8665 = shl i64 %t.8663, 2, !dbg !11
  %t.8666 = add i64 %t.8665, %t.8664, !dbg !11
  %t.8667 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8666, !dbg !11
  %t.8668 = bitcast i8 addrspace(3)* %t.8667 to float addrspace(3)*, !dbg !11
  %t.8669 = add i64 80, %t.8657, !dbg !11
  %t.8670 = add i64 %t.733, %t.8658, !dbg !11
  %t.8671 = load float, float addrspace(3)* %t.8668, align 4, !dbg !11
  %t.8672 = icmp sle i64 %t.714, %t.8669, !dbg !11
  %t.8673 = icmp slt i64 %t.8669, %t.715, !dbg !11
  %t.8674 = icmp sle i64 %t.716, %t.8670, !dbg !11
  %t.8675 = icmp slt i64 %t.8670, %t.717, !dbg !11
  %t.8676 = and i1 %t.8672, %t.8673, !dbg !11
  %t.8677 = and i1 %t.8676, %t.8674, !dbg !11
  %t.8678 = and i1 %t.8677, %t.8675, !dbg !11
  %t.8679 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8680 = zext i32 %t.8679 to i64, !dbg !11
  %t.8681 = mul i64 %t.8680, 128, !dbg !11
  %t.8682 = add i64 %t.8681, %t.8669, !dbg !11
  %t.8683 = icmp ult i64 %t.8682, %out_n0, !dbg !11
  %t.8684 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8685 = zext i32 %t.8684 to i64, !dbg !11
  %t.8686 = mul i64 %t.8685, 128, !dbg !11
  %t.8687 = add i64 %t.8686, %t.8670, !dbg !11
  %t.8688 = icmp ult i64 %t.8687, %out_n1, !dbg !11
  %t.8689 = and i1 %t.8678, %t.8683, !dbg !11
  %t.8690 = and i1 %t.8689, %t.8688, !dbg !11
  br i1 %t.8690, label %guard.taken.8691, label %guard.skip.8692, !dbg !11
guard.taken.8691:
  %t.8693 = mul i64 %t.8682, %out_s0, !dbg !11
  %t.8694 = add i64 %out_off, %t.8693, !dbg !11
  %t.8695 = mul i64 %t.8687, %out_s1, !dbg !11
  %t.8696 = add i64 %t.8694, %t.8695, !dbg !11
  %t.8697 = mul i64 %t.8696, 4, !dbg !11
  %t.8698 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8697, !dbg !11
  %t.8699 = bitcast i8 addrspace(1)* %t.8698 to float addrspace(1)*, !dbg !11
  store float %t.8671, float addrspace(1)* %t.8699, align 4, !dbg !11
  br label %guard.skip.8692, !dbg !11
guard.skip.8692:
  br label %choose.end.8568, !dbg !11
choose.end.8568:
  %t.8700 = add i64 88, 7, !dbg !11
  %t.8701 = add i64 %t.733, 7, !dbg !11
  %t.8702 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8703 = zext i32 %t.8702 to i64, !dbg !11
  %t.8704 = mul i64 %t.8703, 128, !dbg !11
  %t.8705 = add i64 %t.8704, 88, !dbg !11
  %t.8706 = icmp ult i64 %t.8705, %out_n0, !dbg !11
  %t.8707 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8708 = zext i32 %t.8707 to i64, !dbg !11
  %t.8709 = mul i64 %t.8708, 128, !dbg !11
  %t.8710 = add i64 %t.8709, %t.733, !dbg !11
  %t.8711 = icmp ult i64 %t.8710, %out_n1, !dbg !11
  %t.8712 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8713 = zext i32 %t.8712 to i64, !dbg !11
  %t.8714 = mul i64 %t.8713, 128, !dbg !11
  %t.8715 = add i64 %t.8714, %t.8700, !dbg !11
  %t.8716 = icmp ult i64 %t.8715, %out_n0, !dbg !11
  %t.8717 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8718 = zext i32 %t.8717 to i64, !dbg !11
  %t.8719 = mul i64 %t.8718, 128, !dbg !11
  %t.8720 = add i64 %t.8719, %t.8701, !dbg !11
  %t.8721 = icmp ult i64 %t.8720, %out_n1, !dbg !11
  %t.8722 = icmp sle i64 %t.714, 88, !dbg !11
  %t.8723 = icmp slt i64 88, %t.715, !dbg !11
  %t.8724 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.8725 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.8726 = and i1 %t.8722, %t.8723, !dbg !11
  %t.8727 = and i1 %t.8726, %t.8724, !dbg !11
  %t.8728 = and i1 %t.8727, %t.8725, !dbg !11
  %t.8729 = icmp sle i64 %t.714, %t.8700, !dbg !11
  %t.8730 = icmp slt i64 %t.8700, %t.715, !dbg !11
  %t.8731 = icmp sle i64 %t.716, %t.8701, !dbg !11
  %t.8732 = icmp slt i64 %t.8701, %t.717, !dbg !11
  %t.8733 = and i1 %t.8729, %t.8730, !dbg !11
  %t.8734 = and i1 %t.8733, %t.8731, !dbg !11
  %t.8735 = and i1 %t.8734, %t.8732, !dbg !11
  %t.8736 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8737 = and i1 %t.8706, %t.8711, !dbg !11
  %t.8738 = and i1 %t.8737, %t.8716, !dbg !11
  %t.8739 = and i1 %t.8738, %t.8721, !dbg !11
  %t.8740 = and i1 %t.8739, %t.8728, !dbg !11
  %t.8741 = and i1 %t.8740, %t.8735, !dbg !11
  %t.8742 = and i1 %t.8741, %t.8736, !dbg !11
  br i1 %t.8742, label %choose.taken.8743, label %choose.missed.8744, !dbg !11
choose.taken.8743:
  %t.8746 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8747 = zext i32 %t.8746 to i64, !dbg !11
  %t.8748 = mul i64 %t.8747, 128, !dbg !11
  %t.8749 = add i64 %t.8748, 88, !dbg !11
  %t.8750 = icmp ult i64 %t.8749, %out_n0, !dbg !11
  %t.8751 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8752 = zext i32 %t.8751 to i64, !dbg !11
  %t.8753 = mul i64 %t.8752, 128, !dbg !11
  %t.8754 = add i64 %t.8753, %t.733, !dbg !11
  %t.8755 = icmp ult i64 %t.8754, %out_n1, !dbg !11
  %t.8756 = mul i64 %t.8749, %out_s0, !dbg !11
  %t.8757 = add i64 %out_off, %t.8756, !dbg !11
  %t.8758 = mul i64 %t.8754, %out_s1, !dbg !11
  %t.8759 = add i64 %t.8757, %t.8758, !dbg !11
  %t.8760 = mul i64 %t.8759, 4, !dbg !11
  %t.8761 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8760, !dbg !11
  %t.8762 = bitcast i8 addrspace(1)* %t.8761 to float addrspace(1)*, !dbg !11
  %t.8763 = load <64 x float>, <64 x float>* %acc.simd.45.slot, !dbg !11
  %t.8764 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8765 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8763, float addrspace(1)* %t.8762, <2 x i64> %t.8764, <2 x i64> %t.8765, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8745, !dbg !11
choose.missed.8744:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8766 = load <64 x float>, <64 x float>* %acc.simd.45.slot, !dbg !11
  %t.8767 = mul i64 %t.713, 32, !dbg !11
  %t.8768 = mul i64 0, 4, !dbg !11
  %t.8769 = add i64 %t.8767, %t.8768, !dbg !11
  %t.8770 = lshr i64 %t.8769, 2, !dbg !11
  %t.8771 = and i64 %t.8769, 3, !dbg !11
  %t.8772 = shl i64 %t.8770, 2, !dbg !11
  %t.8773 = add i64 %t.8772, %t.8771, !dbg !11
  %t.8774 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8773, !dbg !11
  %t.8775 = bitcast i8 addrspace(3)* %t.8774 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8766, float addrspace(3)* %t.8775, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8776 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8777 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8778 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8779 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8780 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8781 = mul i32 %t.8777, %t.8779, !dbg !11
  %t.8782 = mul i32 %t.8778, %t.8779, !dbg !11
  %t.8783 = mul i32 %t.8782, %t.8780, !dbg !11
  %t.8784 = add i32 %t.8776, %t.8781, !dbg !11
  %t.8785 = add i32 %t.8784, %t.8783, !dbg !11
  %t.8786 = zext i32 %t.8785 to i64, !dbg !11
  %t.8787 = and i64 %t.8786, 31, !dbg !11
  %t.8788 = lshr i64 %t.8786, 5, !dbg !11
  %t.8789 = add i64 %t.8787, 0, !dbg !11
  %t.8790 = lshr i64 %t.8789, 3, !dbg !11
  %t.8791 = and i64 %t.8789, 7, !dbg !11
  %t.8792 = add i64 %t.713, %t.8790, !dbg !11
  %t.8793 = mul i64 %t.8792, 32, !dbg !11
  %t.8794 = mul i64 %t.8791, 4, !dbg !11
  %t.8795 = add i64 %t.8793, %t.8794, !dbg !11
  %t.8796 = lshr i64 %t.8795, 2, !dbg !11
  %t.8797 = and i64 %t.8795, 3, !dbg !11
  %t.8798 = shl i64 %t.8796, 2, !dbg !11
  %t.8799 = add i64 %t.8798, %t.8797, !dbg !11
  %t.8800 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8799, !dbg !11
  %t.8801 = bitcast i8 addrspace(3)* %t.8800 to float addrspace(3)*, !dbg !11
  %t.8802 = add i64 88, %t.8790, !dbg !11
  %t.8803 = add i64 %t.733, %t.8791, !dbg !11
  %t.8804 = load float, float addrspace(3)* %t.8801, align 4, !dbg !11
  %t.8805 = icmp sle i64 %t.714, %t.8802, !dbg !11
  %t.8806 = icmp slt i64 %t.8802, %t.715, !dbg !11
  %t.8807 = icmp sle i64 %t.716, %t.8803, !dbg !11
  %t.8808 = icmp slt i64 %t.8803, %t.717, !dbg !11
  %t.8809 = and i1 %t.8805, %t.8806, !dbg !11
  %t.8810 = and i1 %t.8809, %t.8807, !dbg !11
  %t.8811 = and i1 %t.8810, %t.8808, !dbg !11
  %t.8812 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8813 = zext i32 %t.8812 to i64, !dbg !11
  %t.8814 = mul i64 %t.8813, 128, !dbg !11
  %t.8815 = add i64 %t.8814, %t.8802, !dbg !11
  %t.8816 = icmp ult i64 %t.8815, %out_n0, !dbg !11
  %t.8817 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8818 = zext i32 %t.8817 to i64, !dbg !11
  %t.8819 = mul i64 %t.8818, 128, !dbg !11
  %t.8820 = add i64 %t.8819, %t.8803, !dbg !11
  %t.8821 = icmp ult i64 %t.8820, %out_n1, !dbg !11
  %t.8822 = and i1 %t.8811, %t.8816, !dbg !11
  %t.8823 = and i1 %t.8822, %t.8821, !dbg !11
  br i1 %t.8823, label %guard.taken.8824, label %guard.skip.8825, !dbg !11
guard.taken.8824:
  %t.8826 = mul i64 %t.8815, %out_s0, !dbg !11
  %t.8827 = add i64 %out_off, %t.8826, !dbg !11
  %t.8828 = mul i64 %t.8820, %out_s1, !dbg !11
  %t.8829 = add i64 %t.8827, %t.8828, !dbg !11
  %t.8830 = mul i64 %t.8829, 4, !dbg !11
  %t.8831 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8830, !dbg !11
  %t.8832 = bitcast i8 addrspace(1)* %t.8831 to float addrspace(1)*, !dbg !11
  store float %t.8804, float addrspace(1)* %t.8832, align 4, !dbg !11
  br label %guard.skip.8825, !dbg !11
guard.skip.8825:
  %t.8833 = add i64 %t.8787, 32, !dbg !11
  %t.8834 = lshr i64 %t.8833, 3, !dbg !11
  %t.8835 = and i64 %t.8833, 7, !dbg !11
  %t.8836 = add i64 %t.713, %t.8834, !dbg !11
  %t.8837 = mul i64 %t.8836, 32, !dbg !11
  %t.8838 = mul i64 %t.8835, 4, !dbg !11
  %t.8839 = add i64 %t.8837, %t.8838, !dbg !11
  %t.8840 = lshr i64 %t.8839, 2, !dbg !11
  %t.8841 = and i64 %t.8839, 3, !dbg !11
  %t.8842 = shl i64 %t.8840, 2, !dbg !11
  %t.8843 = add i64 %t.8842, %t.8841, !dbg !11
  %t.8844 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8843, !dbg !11
  %t.8845 = bitcast i8 addrspace(3)* %t.8844 to float addrspace(3)*, !dbg !11
  %t.8846 = add i64 88, %t.8834, !dbg !11
  %t.8847 = add i64 %t.733, %t.8835, !dbg !11
  %t.8848 = load float, float addrspace(3)* %t.8845, align 4, !dbg !11
  %t.8849 = icmp sle i64 %t.714, %t.8846, !dbg !11
  %t.8850 = icmp slt i64 %t.8846, %t.715, !dbg !11
  %t.8851 = icmp sle i64 %t.716, %t.8847, !dbg !11
  %t.8852 = icmp slt i64 %t.8847, %t.717, !dbg !11
  %t.8853 = and i1 %t.8849, %t.8850, !dbg !11
  %t.8854 = and i1 %t.8853, %t.8851, !dbg !11
  %t.8855 = and i1 %t.8854, %t.8852, !dbg !11
  %t.8856 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8857 = zext i32 %t.8856 to i64, !dbg !11
  %t.8858 = mul i64 %t.8857, 128, !dbg !11
  %t.8859 = add i64 %t.8858, %t.8846, !dbg !11
  %t.8860 = icmp ult i64 %t.8859, %out_n0, !dbg !11
  %t.8861 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8862 = zext i32 %t.8861 to i64, !dbg !11
  %t.8863 = mul i64 %t.8862, 128, !dbg !11
  %t.8864 = add i64 %t.8863, %t.8847, !dbg !11
  %t.8865 = icmp ult i64 %t.8864, %out_n1, !dbg !11
  %t.8866 = and i1 %t.8855, %t.8860, !dbg !11
  %t.8867 = and i1 %t.8866, %t.8865, !dbg !11
  br i1 %t.8867, label %guard.taken.8868, label %guard.skip.8869, !dbg !11
guard.taken.8868:
  %t.8870 = mul i64 %t.8859, %out_s0, !dbg !11
  %t.8871 = add i64 %out_off, %t.8870, !dbg !11
  %t.8872 = mul i64 %t.8864, %out_s1, !dbg !11
  %t.8873 = add i64 %t.8871, %t.8872, !dbg !11
  %t.8874 = mul i64 %t.8873, 4, !dbg !11
  %t.8875 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8874, !dbg !11
  %t.8876 = bitcast i8 addrspace(1)* %t.8875 to float addrspace(1)*, !dbg !11
  store float %t.8848, float addrspace(1)* %t.8876, align 4, !dbg !11
  br label %guard.skip.8869, !dbg !11
guard.skip.8869:
  br label %choose.end.8745, !dbg !11
choose.end.8745:
  %t.8877 = add i64 80, 7, !dbg !11
  %t.8878 = add i64 %t.734, 7, !dbg !11
  %t.8879 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8880 = zext i32 %t.8879 to i64, !dbg !11
  %t.8881 = mul i64 %t.8880, 128, !dbg !11
  %t.8882 = add i64 %t.8881, 80, !dbg !11
  %t.8883 = icmp ult i64 %t.8882, %out_n0, !dbg !11
  %t.8884 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8885 = zext i32 %t.8884 to i64, !dbg !11
  %t.8886 = mul i64 %t.8885, 128, !dbg !11
  %t.8887 = add i64 %t.8886, %t.734, !dbg !11
  %t.8888 = icmp ult i64 %t.8887, %out_n1, !dbg !11
  %t.8889 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8890 = zext i32 %t.8889 to i64, !dbg !11
  %t.8891 = mul i64 %t.8890, 128, !dbg !11
  %t.8892 = add i64 %t.8891, %t.8877, !dbg !11
  %t.8893 = icmp ult i64 %t.8892, %out_n0, !dbg !11
  %t.8894 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8895 = zext i32 %t.8894 to i64, !dbg !11
  %t.8896 = mul i64 %t.8895, 128, !dbg !11
  %t.8897 = add i64 %t.8896, %t.8878, !dbg !11
  %t.8898 = icmp ult i64 %t.8897, %out_n1, !dbg !11
  %t.8899 = icmp sle i64 %t.714, 80, !dbg !11
  %t.8900 = icmp slt i64 80, %t.715, !dbg !11
  %t.8901 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.8902 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.8903 = and i1 %t.8899, %t.8900, !dbg !11
  %t.8904 = and i1 %t.8903, %t.8901, !dbg !11
  %t.8905 = and i1 %t.8904, %t.8902, !dbg !11
  %t.8906 = icmp sle i64 %t.714, %t.8877, !dbg !11
  %t.8907 = icmp slt i64 %t.8877, %t.715, !dbg !11
  %t.8908 = icmp sle i64 %t.716, %t.8878, !dbg !11
  %t.8909 = icmp slt i64 %t.8878, %t.717, !dbg !11
  %t.8910 = and i1 %t.8906, %t.8907, !dbg !11
  %t.8911 = and i1 %t.8910, %t.8908, !dbg !11
  %t.8912 = and i1 %t.8911, %t.8909, !dbg !11
  %t.8913 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.8914 = and i1 %t.8883, %t.8888, !dbg !11
  %t.8915 = and i1 %t.8914, %t.8893, !dbg !11
  %t.8916 = and i1 %t.8915, %t.8898, !dbg !11
  %t.8917 = and i1 %t.8916, %t.8905, !dbg !11
  %t.8918 = and i1 %t.8917, %t.8912, !dbg !11
  %t.8919 = and i1 %t.8918, %t.8913, !dbg !11
  br i1 %t.8919, label %choose.taken.8920, label %choose.missed.8921, !dbg !11
choose.taken.8920:
  %t.8923 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8924 = zext i32 %t.8923 to i64, !dbg !11
  %t.8925 = mul i64 %t.8924, 128, !dbg !11
  %t.8926 = add i64 %t.8925, 80, !dbg !11
  %t.8927 = icmp ult i64 %t.8926, %out_n0, !dbg !11
  %t.8928 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8929 = zext i32 %t.8928 to i64, !dbg !11
  %t.8930 = mul i64 %t.8929, 128, !dbg !11
  %t.8931 = add i64 %t.8930, %t.734, !dbg !11
  %t.8932 = icmp ult i64 %t.8931, %out_n1, !dbg !11
  %t.8933 = mul i64 %t.8926, %out_s0, !dbg !11
  %t.8934 = add i64 %out_off, %t.8933, !dbg !11
  %t.8935 = mul i64 %t.8931, %out_s1, !dbg !11
  %t.8936 = add i64 %t.8934, %t.8935, !dbg !11
  %t.8937 = mul i64 %t.8936, 4, !dbg !11
  %t.8938 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.8937, !dbg !11
  %t.8939 = bitcast i8 addrspace(1)* %t.8938 to float addrspace(1)*, !dbg !11
  %t.8940 = load <64 x float>, <64 x float>* %acc.simd.46.slot, !dbg !11
  %t.8941 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.8942 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.8940, float addrspace(1)* %t.8939, <2 x i64> %t.8941, <2 x i64> %t.8942, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.8922, !dbg !11
choose.missed.8921:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8943 = load <64 x float>, <64 x float>* %acc.simd.46.slot, !dbg !11
  %t.8944 = mul i64 %t.713, 32, !dbg !11
  %t.8945 = mul i64 0, 4, !dbg !11
  %t.8946 = add i64 %t.8944, %t.8945, !dbg !11
  %t.8947 = lshr i64 %t.8946, 2, !dbg !11
  %t.8948 = and i64 %t.8946, 3, !dbg !11
  %t.8949 = shl i64 %t.8947, 2, !dbg !11
  %t.8950 = add i64 %t.8949, %t.8948, !dbg !11
  %t.8951 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8950, !dbg !11
  %t.8952 = bitcast i8 addrspace(3)* %t.8951 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.8943, float addrspace(3)* %t.8952, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.8953 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.8954 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.8955 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.8956 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.8957 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.8958 = mul i32 %t.8954, %t.8956, !dbg !11
  %t.8959 = mul i32 %t.8955, %t.8956, !dbg !11
  %t.8960 = mul i32 %t.8959, %t.8957, !dbg !11
  %t.8961 = add i32 %t.8953, %t.8958, !dbg !11
  %t.8962 = add i32 %t.8961, %t.8960, !dbg !11
  %t.8963 = zext i32 %t.8962 to i64, !dbg !11
  %t.8964 = and i64 %t.8963, 31, !dbg !11
  %t.8965 = lshr i64 %t.8963, 5, !dbg !11
  %t.8966 = add i64 %t.8964, 0, !dbg !11
  %t.8967 = lshr i64 %t.8966, 3, !dbg !11
  %t.8968 = and i64 %t.8966, 7, !dbg !11
  %t.8969 = add i64 %t.713, %t.8967, !dbg !11
  %t.8970 = mul i64 %t.8969, 32, !dbg !11
  %t.8971 = mul i64 %t.8968, 4, !dbg !11
  %t.8972 = add i64 %t.8970, %t.8971, !dbg !11
  %t.8973 = lshr i64 %t.8972, 2, !dbg !11
  %t.8974 = and i64 %t.8972, 3, !dbg !11
  %t.8975 = shl i64 %t.8973, 2, !dbg !11
  %t.8976 = add i64 %t.8975, %t.8974, !dbg !11
  %t.8977 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.8976, !dbg !11
  %t.8978 = bitcast i8 addrspace(3)* %t.8977 to float addrspace(3)*, !dbg !11
  %t.8979 = add i64 80, %t.8967, !dbg !11
  %t.8980 = add i64 %t.734, %t.8968, !dbg !11
  %t.8981 = load float, float addrspace(3)* %t.8978, align 4, !dbg !11
  %t.8982 = icmp sle i64 %t.714, %t.8979, !dbg !11
  %t.8983 = icmp slt i64 %t.8979, %t.715, !dbg !11
  %t.8984 = icmp sle i64 %t.716, %t.8980, !dbg !11
  %t.8985 = icmp slt i64 %t.8980, %t.717, !dbg !11
  %t.8986 = and i1 %t.8982, %t.8983, !dbg !11
  %t.8987 = and i1 %t.8986, %t.8984, !dbg !11
  %t.8988 = and i1 %t.8987, %t.8985, !dbg !11
  %t.8989 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.8990 = zext i32 %t.8989 to i64, !dbg !11
  %t.8991 = mul i64 %t.8990, 128, !dbg !11
  %t.8992 = add i64 %t.8991, %t.8979, !dbg !11
  %t.8993 = icmp ult i64 %t.8992, %out_n0, !dbg !11
  %t.8994 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.8995 = zext i32 %t.8994 to i64, !dbg !11
  %t.8996 = mul i64 %t.8995, 128, !dbg !11
  %t.8997 = add i64 %t.8996, %t.8980, !dbg !11
  %t.8998 = icmp ult i64 %t.8997, %out_n1, !dbg !11
  %t.8999 = and i1 %t.8988, %t.8993, !dbg !11
  %t.9000 = and i1 %t.8999, %t.8998, !dbg !11
  br i1 %t.9000, label %guard.taken.9001, label %guard.skip.9002, !dbg !11
guard.taken.9001:
  %t.9003 = mul i64 %t.8992, %out_s0, !dbg !11
  %t.9004 = add i64 %out_off, %t.9003, !dbg !11
  %t.9005 = mul i64 %t.8997, %out_s1, !dbg !11
  %t.9006 = add i64 %t.9004, %t.9005, !dbg !11
  %t.9007 = mul i64 %t.9006, 4, !dbg !11
  %t.9008 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9007, !dbg !11
  %t.9009 = bitcast i8 addrspace(1)* %t.9008 to float addrspace(1)*, !dbg !11
  store float %t.8981, float addrspace(1)* %t.9009, align 4, !dbg !11
  br label %guard.skip.9002, !dbg !11
guard.skip.9002:
  %t.9010 = add i64 %t.8964, 32, !dbg !11
  %t.9011 = lshr i64 %t.9010, 3, !dbg !11
  %t.9012 = and i64 %t.9010, 7, !dbg !11
  %t.9013 = add i64 %t.713, %t.9011, !dbg !11
  %t.9014 = mul i64 %t.9013, 32, !dbg !11
  %t.9015 = mul i64 %t.9012, 4, !dbg !11
  %t.9016 = add i64 %t.9014, %t.9015, !dbg !11
  %t.9017 = lshr i64 %t.9016, 2, !dbg !11
  %t.9018 = and i64 %t.9016, 3, !dbg !11
  %t.9019 = shl i64 %t.9017, 2, !dbg !11
  %t.9020 = add i64 %t.9019, %t.9018, !dbg !11
  %t.9021 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9020, !dbg !11
  %t.9022 = bitcast i8 addrspace(3)* %t.9021 to float addrspace(3)*, !dbg !11
  %t.9023 = add i64 80, %t.9011, !dbg !11
  %t.9024 = add i64 %t.734, %t.9012, !dbg !11
  %t.9025 = load float, float addrspace(3)* %t.9022, align 4, !dbg !11
  %t.9026 = icmp sle i64 %t.714, %t.9023, !dbg !11
  %t.9027 = icmp slt i64 %t.9023, %t.715, !dbg !11
  %t.9028 = icmp sle i64 %t.716, %t.9024, !dbg !11
  %t.9029 = icmp slt i64 %t.9024, %t.717, !dbg !11
  %t.9030 = and i1 %t.9026, %t.9027, !dbg !11
  %t.9031 = and i1 %t.9030, %t.9028, !dbg !11
  %t.9032 = and i1 %t.9031, %t.9029, !dbg !11
  %t.9033 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9034 = zext i32 %t.9033 to i64, !dbg !11
  %t.9035 = mul i64 %t.9034, 128, !dbg !11
  %t.9036 = add i64 %t.9035, %t.9023, !dbg !11
  %t.9037 = icmp ult i64 %t.9036, %out_n0, !dbg !11
  %t.9038 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9039 = zext i32 %t.9038 to i64, !dbg !11
  %t.9040 = mul i64 %t.9039, 128, !dbg !11
  %t.9041 = add i64 %t.9040, %t.9024, !dbg !11
  %t.9042 = icmp ult i64 %t.9041, %out_n1, !dbg !11
  %t.9043 = and i1 %t.9032, %t.9037, !dbg !11
  %t.9044 = and i1 %t.9043, %t.9042, !dbg !11
  br i1 %t.9044, label %guard.taken.9045, label %guard.skip.9046, !dbg !11
guard.taken.9045:
  %t.9047 = mul i64 %t.9036, %out_s0, !dbg !11
  %t.9048 = add i64 %out_off, %t.9047, !dbg !11
  %t.9049 = mul i64 %t.9041, %out_s1, !dbg !11
  %t.9050 = add i64 %t.9048, %t.9049, !dbg !11
  %t.9051 = mul i64 %t.9050, 4, !dbg !11
  %t.9052 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9051, !dbg !11
  %t.9053 = bitcast i8 addrspace(1)* %t.9052 to float addrspace(1)*, !dbg !11
  store float %t.9025, float addrspace(1)* %t.9053, align 4, !dbg !11
  br label %guard.skip.9046, !dbg !11
guard.skip.9046:
  br label %choose.end.8922, !dbg !11
choose.end.8922:
  %t.9054 = add i64 88, 7, !dbg !11
  %t.9055 = add i64 %t.734, 7, !dbg !11
  %t.9056 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9057 = zext i32 %t.9056 to i64, !dbg !11
  %t.9058 = mul i64 %t.9057, 128, !dbg !11
  %t.9059 = add i64 %t.9058, 88, !dbg !11
  %t.9060 = icmp ult i64 %t.9059, %out_n0, !dbg !11
  %t.9061 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9062 = zext i32 %t.9061 to i64, !dbg !11
  %t.9063 = mul i64 %t.9062, 128, !dbg !11
  %t.9064 = add i64 %t.9063, %t.734, !dbg !11
  %t.9065 = icmp ult i64 %t.9064, %out_n1, !dbg !11
  %t.9066 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9067 = zext i32 %t.9066 to i64, !dbg !11
  %t.9068 = mul i64 %t.9067, 128, !dbg !11
  %t.9069 = add i64 %t.9068, %t.9054, !dbg !11
  %t.9070 = icmp ult i64 %t.9069, %out_n0, !dbg !11
  %t.9071 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9072 = zext i32 %t.9071 to i64, !dbg !11
  %t.9073 = mul i64 %t.9072, 128, !dbg !11
  %t.9074 = add i64 %t.9073, %t.9055, !dbg !11
  %t.9075 = icmp ult i64 %t.9074, %out_n1, !dbg !11
  %t.9076 = icmp sle i64 %t.714, 88, !dbg !11
  %t.9077 = icmp slt i64 88, %t.715, !dbg !11
  %t.9078 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.9079 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.9080 = and i1 %t.9076, %t.9077, !dbg !11
  %t.9081 = and i1 %t.9080, %t.9078, !dbg !11
  %t.9082 = and i1 %t.9081, %t.9079, !dbg !11
  %t.9083 = icmp sle i64 %t.714, %t.9054, !dbg !11
  %t.9084 = icmp slt i64 %t.9054, %t.715, !dbg !11
  %t.9085 = icmp sle i64 %t.716, %t.9055, !dbg !11
  %t.9086 = icmp slt i64 %t.9055, %t.717, !dbg !11
  %t.9087 = and i1 %t.9083, %t.9084, !dbg !11
  %t.9088 = and i1 %t.9087, %t.9085, !dbg !11
  %t.9089 = and i1 %t.9088, %t.9086, !dbg !11
  %t.9090 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9091 = and i1 %t.9060, %t.9065, !dbg !11
  %t.9092 = and i1 %t.9091, %t.9070, !dbg !11
  %t.9093 = and i1 %t.9092, %t.9075, !dbg !11
  %t.9094 = and i1 %t.9093, %t.9082, !dbg !11
  %t.9095 = and i1 %t.9094, %t.9089, !dbg !11
  %t.9096 = and i1 %t.9095, %t.9090, !dbg !11
  br i1 %t.9096, label %choose.taken.9097, label %choose.missed.9098, !dbg !11
choose.taken.9097:
  %t.9100 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9101 = zext i32 %t.9100 to i64, !dbg !11
  %t.9102 = mul i64 %t.9101, 128, !dbg !11
  %t.9103 = add i64 %t.9102, 88, !dbg !11
  %t.9104 = icmp ult i64 %t.9103, %out_n0, !dbg !11
  %t.9105 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9106 = zext i32 %t.9105 to i64, !dbg !11
  %t.9107 = mul i64 %t.9106, 128, !dbg !11
  %t.9108 = add i64 %t.9107, %t.734, !dbg !11
  %t.9109 = icmp ult i64 %t.9108, %out_n1, !dbg !11
  %t.9110 = mul i64 %t.9103, %out_s0, !dbg !11
  %t.9111 = add i64 %out_off, %t.9110, !dbg !11
  %t.9112 = mul i64 %t.9108, %out_s1, !dbg !11
  %t.9113 = add i64 %t.9111, %t.9112, !dbg !11
  %t.9114 = mul i64 %t.9113, 4, !dbg !11
  %t.9115 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9114, !dbg !11
  %t.9116 = bitcast i8 addrspace(1)* %t.9115 to float addrspace(1)*, !dbg !11
  %t.9117 = load <64 x float>, <64 x float>* %acc.simd.47.slot, !dbg !11
  %t.9118 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.9119 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.9117, float addrspace(1)* %t.9116, <2 x i64> %t.9118, <2 x i64> %t.9119, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9099, !dbg !11
choose.missed.9098:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9120 = load <64 x float>, <64 x float>* %acc.simd.47.slot, !dbg !11
  %t.9121 = mul i64 %t.713, 32, !dbg !11
  %t.9122 = mul i64 0, 4, !dbg !11
  %t.9123 = add i64 %t.9121, %t.9122, !dbg !11
  %t.9124 = lshr i64 %t.9123, 2, !dbg !11
  %t.9125 = and i64 %t.9123, 3, !dbg !11
  %t.9126 = shl i64 %t.9124, 2, !dbg !11
  %t.9127 = add i64 %t.9126, %t.9125, !dbg !11
  %t.9128 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9127, !dbg !11
  %t.9129 = bitcast i8 addrspace(3)* %t.9128 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.9120, float addrspace(3)* %t.9129, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9130 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.9131 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.9132 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.9133 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.9134 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.9135 = mul i32 %t.9131, %t.9133, !dbg !11
  %t.9136 = mul i32 %t.9132, %t.9133, !dbg !11
  %t.9137 = mul i32 %t.9136, %t.9134, !dbg !11
  %t.9138 = add i32 %t.9130, %t.9135, !dbg !11
  %t.9139 = add i32 %t.9138, %t.9137, !dbg !11
  %t.9140 = zext i32 %t.9139 to i64, !dbg !11
  %t.9141 = and i64 %t.9140, 31, !dbg !11
  %t.9142 = lshr i64 %t.9140, 5, !dbg !11
  %t.9143 = add i64 %t.9141, 0, !dbg !11
  %t.9144 = lshr i64 %t.9143, 3, !dbg !11
  %t.9145 = and i64 %t.9143, 7, !dbg !11
  %t.9146 = add i64 %t.713, %t.9144, !dbg !11
  %t.9147 = mul i64 %t.9146, 32, !dbg !11
  %t.9148 = mul i64 %t.9145, 4, !dbg !11
  %t.9149 = add i64 %t.9147, %t.9148, !dbg !11
  %t.9150 = lshr i64 %t.9149, 2, !dbg !11
  %t.9151 = and i64 %t.9149, 3, !dbg !11
  %t.9152 = shl i64 %t.9150, 2, !dbg !11
  %t.9153 = add i64 %t.9152, %t.9151, !dbg !11
  %t.9154 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9153, !dbg !11
  %t.9155 = bitcast i8 addrspace(3)* %t.9154 to float addrspace(3)*, !dbg !11
  %t.9156 = add i64 88, %t.9144, !dbg !11
  %t.9157 = add i64 %t.734, %t.9145, !dbg !11
  %t.9158 = load float, float addrspace(3)* %t.9155, align 4, !dbg !11
  %t.9159 = icmp sle i64 %t.714, %t.9156, !dbg !11
  %t.9160 = icmp slt i64 %t.9156, %t.715, !dbg !11
  %t.9161 = icmp sle i64 %t.716, %t.9157, !dbg !11
  %t.9162 = icmp slt i64 %t.9157, %t.717, !dbg !11
  %t.9163 = and i1 %t.9159, %t.9160, !dbg !11
  %t.9164 = and i1 %t.9163, %t.9161, !dbg !11
  %t.9165 = and i1 %t.9164, %t.9162, !dbg !11
  %t.9166 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9167 = zext i32 %t.9166 to i64, !dbg !11
  %t.9168 = mul i64 %t.9167, 128, !dbg !11
  %t.9169 = add i64 %t.9168, %t.9156, !dbg !11
  %t.9170 = icmp ult i64 %t.9169, %out_n0, !dbg !11
  %t.9171 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9172 = zext i32 %t.9171 to i64, !dbg !11
  %t.9173 = mul i64 %t.9172, 128, !dbg !11
  %t.9174 = add i64 %t.9173, %t.9157, !dbg !11
  %t.9175 = icmp ult i64 %t.9174, %out_n1, !dbg !11
  %t.9176 = and i1 %t.9165, %t.9170, !dbg !11
  %t.9177 = and i1 %t.9176, %t.9175, !dbg !11
  br i1 %t.9177, label %guard.taken.9178, label %guard.skip.9179, !dbg !11
guard.taken.9178:
  %t.9180 = mul i64 %t.9169, %out_s0, !dbg !11
  %t.9181 = add i64 %out_off, %t.9180, !dbg !11
  %t.9182 = mul i64 %t.9174, %out_s1, !dbg !11
  %t.9183 = add i64 %t.9181, %t.9182, !dbg !11
  %t.9184 = mul i64 %t.9183, 4, !dbg !11
  %t.9185 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9184, !dbg !11
  %t.9186 = bitcast i8 addrspace(1)* %t.9185 to float addrspace(1)*, !dbg !11
  store float %t.9158, float addrspace(1)* %t.9186, align 4, !dbg !11
  br label %guard.skip.9179, !dbg !11
guard.skip.9179:
  %t.9187 = add i64 %t.9141, 32, !dbg !11
  %t.9188 = lshr i64 %t.9187, 3, !dbg !11
  %t.9189 = and i64 %t.9187, 7, !dbg !11
  %t.9190 = add i64 %t.713, %t.9188, !dbg !11
  %t.9191 = mul i64 %t.9190, 32, !dbg !11
  %t.9192 = mul i64 %t.9189, 4, !dbg !11
  %t.9193 = add i64 %t.9191, %t.9192, !dbg !11
  %t.9194 = lshr i64 %t.9193, 2, !dbg !11
  %t.9195 = and i64 %t.9193, 3, !dbg !11
  %t.9196 = shl i64 %t.9194, 2, !dbg !11
  %t.9197 = add i64 %t.9196, %t.9195, !dbg !11
  %t.9198 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9197, !dbg !11
  %t.9199 = bitcast i8 addrspace(3)* %t.9198 to float addrspace(3)*, !dbg !11
  %t.9200 = add i64 88, %t.9188, !dbg !11
  %t.9201 = add i64 %t.734, %t.9189, !dbg !11
  %t.9202 = load float, float addrspace(3)* %t.9199, align 4, !dbg !11
  %t.9203 = icmp sle i64 %t.714, %t.9200, !dbg !11
  %t.9204 = icmp slt i64 %t.9200, %t.715, !dbg !11
  %t.9205 = icmp sle i64 %t.716, %t.9201, !dbg !11
  %t.9206 = icmp slt i64 %t.9201, %t.717, !dbg !11
  %t.9207 = and i1 %t.9203, %t.9204, !dbg !11
  %t.9208 = and i1 %t.9207, %t.9205, !dbg !11
  %t.9209 = and i1 %t.9208, %t.9206, !dbg !11
  %t.9210 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9211 = zext i32 %t.9210 to i64, !dbg !11
  %t.9212 = mul i64 %t.9211, 128, !dbg !11
  %t.9213 = add i64 %t.9212, %t.9200, !dbg !11
  %t.9214 = icmp ult i64 %t.9213, %out_n0, !dbg !11
  %t.9215 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9216 = zext i32 %t.9215 to i64, !dbg !11
  %t.9217 = mul i64 %t.9216, 128, !dbg !11
  %t.9218 = add i64 %t.9217, %t.9201, !dbg !11
  %t.9219 = icmp ult i64 %t.9218, %out_n1, !dbg !11
  %t.9220 = and i1 %t.9209, %t.9214, !dbg !11
  %t.9221 = and i1 %t.9220, %t.9219, !dbg !11
  br i1 %t.9221, label %guard.taken.9222, label %guard.skip.9223, !dbg !11
guard.taken.9222:
  %t.9224 = mul i64 %t.9213, %out_s0, !dbg !11
  %t.9225 = add i64 %out_off, %t.9224, !dbg !11
  %t.9226 = mul i64 %t.9218, %out_s1, !dbg !11
  %t.9227 = add i64 %t.9225, %t.9226, !dbg !11
  %t.9228 = mul i64 %t.9227, 4, !dbg !11
  %t.9229 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9228, !dbg !11
  %t.9230 = bitcast i8 addrspace(1)* %t.9229 to float addrspace(1)*, !dbg !11
  store float %t.9202, float addrspace(1)* %t.9230, align 4, !dbg !11
  br label %guard.skip.9223, !dbg !11
guard.skip.9223:
  br label %choose.end.9099, !dbg !11
choose.end.9099:
  %t.9231 = add i64 96, 7, !dbg !11
  %t.9232 = add i64 %t.731, 7, !dbg !11
  %t.9233 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9234 = zext i32 %t.9233 to i64, !dbg !11
  %t.9235 = mul i64 %t.9234, 128, !dbg !11
  %t.9236 = add i64 %t.9235, 96, !dbg !11
  %t.9237 = icmp ult i64 %t.9236, %out_n0, !dbg !11
  %t.9238 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9239 = zext i32 %t.9238 to i64, !dbg !11
  %t.9240 = mul i64 %t.9239, 128, !dbg !11
  %t.9241 = add i64 %t.9240, %t.731, !dbg !11
  %t.9242 = icmp ult i64 %t.9241, %out_n1, !dbg !11
  %t.9243 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9244 = zext i32 %t.9243 to i64, !dbg !11
  %t.9245 = mul i64 %t.9244, 128, !dbg !11
  %t.9246 = add i64 %t.9245, %t.9231, !dbg !11
  %t.9247 = icmp ult i64 %t.9246, %out_n0, !dbg !11
  %t.9248 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9249 = zext i32 %t.9248 to i64, !dbg !11
  %t.9250 = mul i64 %t.9249, 128, !dbg !11
  %t.9251 = add i64 %t.9250, %t.9232, !dbg !11
  %t.9252 = icmp ult i64 %t.9251, %out_n1, !dbg !11
  %t.9253 = icmp sle i64 %t.714, 96, !dbg !11
  %t.9254 = icmp slt i64 96, %t.715, !dbg !11
  %t.9255 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.9256 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.9257 = and i1 %t.9253, %t.9254, !dbg !11
  %t.9258 = and i1 %t.9257, %t.9255, !dbg !11
  %t.9259 = and i1 %t.9258, %t.9256, !dbg !11
  %t.9260 = icmp sle i64 %t.714, %t.9231, !dbg !11
  %t.9261 = icmp slt i64 %t.9231, %t.715, !dbg !11
  %t.9262 = icmp sle i64 %t.716, %t.9232, !dbg !11
  %t.9263 = icmp slt i64 %t.9232, %t.717, !dbg !11
  %t.9264 = and i1 %t.9260, %t.9261, !dbg !11
  %t.9265 = and i1 %t.9264, %t.9262, !dbg !11
  %t.9266 = and i1 %t.9265, %t.9263, !dbg !11
  %t.9267 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9268 = and i1 %t.9237, %t.9242, !dbg !11
  %t.9269 = and i1 %t.9268, %t.9247, !dbg !11
  %t.9270 = and i1 %t.9269, %t.9252, !dbg !11
  %t.9271 = and i1 %t.9270, %t.9259, !dbg !11
  %t.9272 = and i1 %t.9271, %t.9266, !dbg !11
  %t.9273 = and i1 %t.9272, %t.9267, !dbg !11
  br i1 %t.9273, label %choose.taken.9274, label %choose.missed.9275, !dbg !11
choose.taken.9274:
  %t.9277 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9278 = zext i32 %t.9277 to i64, !dbg !11
  %t.9279 = mul i64 %t.9278, 128, !dbg !11
  %t.9280 = add i64 %t.9279, 96, !dbg !11
  %t.9281 = icmp ult i64 %t.9280, %out_n0, !dbg !11
  %t.9282 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9283 = zext i32 %t.9282 to i64, !dbg !11
  %t.9284 = mul i64 %t.9283, 128, !dbg !11
  %t.9285 = add i64 %t.9284, %t.731, !dbg !11
  %t.9286 = icmp ult i64 %t.9285, %out_n1, !dbg !11
  %t.9287 = mul i64 %t.9280, %out_s0, !dbg !11
  %t.9288 = add i64 %out_off, %t.9287, !dbg !11
  %t.9289 = mul i64 %t.9285, %out_s1, !dbg !11
  %t.9290 = add i64 %t.9288, %t.9289, !dbg !11
  %t.9291 = mul i64 %t.9290, 4, !dbg !11
  %t.9292 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9291, !dbg !11
  %t.9293 = bitcast i8 addrspace(1)* %t.9292 to float addrspace(1)*, !dbg !11
  %t.9294 = load <64 x float>, <64 x float>* %acc.simd.48.slot, !dbg !11
  %t.9295 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.9296 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.9294, float addrspace(1)* %t.9293, <2 x i64> %t.9295, <2 x i64> %t.9296, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9276, !dbg !11
choose.missed.9275:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9297 = load <64 x float>, <64 x float>* %acc.simd.48.slot, !dbg !11
  %t.9298 = mul i64 %t.713, 32, !dbg !11
  %t.9299 = mul i64 0, 4, !dbg !11
  %t.9300 = add i64 %t.9298, %t.9299, !dbg !11
  %t.9301 = lshr i64 %t.9300, 2, !dbg !11
  %t.9302 = and i64 %t.9300, 3, !dbg !11
  %t.9303 = shl i64 %t.9301, 2, !dbg !11
  %t.9304 = add i64 %t.9303, %t.9302, !dbg !11
  %t.9305 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9304, !dbg !11
  %t.9306 = bitcast i8 addrspace(3)* %t.9305 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.9297, float addrspace(3)* %t.9306, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9307 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.9308 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.9309 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.9310 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.9311 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.9312 = mul i32 %t.9308, %t.9310, !dbg !11
  %t.9313 = mul i32 %t.9309, %t.9310, !dbg !11
  %t.9314 = mul i32 %t.9313, %t.9311, !dbg !11
  %t.9315 = add i32 %t.9307, %t.9312, !dbg !11
  %t.9316 = add i32 %t.9315, %t.9314, !dbg !11
  %t.9317 = zext i32 %t.9316 to i64, !dbg !11
  %t.9318 = and i64 %t.9317, 31, !dbg !11
  %t.9319 = lshr i64 %t.9317, 5, !dbg !11
  %t.9320 = add i64 %t.9318, 0, !dbg !11
  %t.9321 = lshr i64 %t.9320, 3, !dbg !11
  %t.9322 = and i64 %t.9320, 7, !dbg !11
  %t.9323 = add i64 %t.713, %t.9321, !dbg !11
  %t.9324 = mul i64 %t.9323, 32, !dbg !11
  %t.9325 = mul i64 %t.9322, 4, !dbg !11
  %t.9326 = add i64 %t.9324, %t.9325, !dbg !11
  %t.9327 = lshr i64 %t.9326, 2, !dbg !11
  %t.9328 = and i64 %t.9326, 3, !dbg !11
  %t.9329 = shl i64 %t.9327, 2, !dbg !11
  %t.9330 = add i64 %t.9329, %t.9328, !dbg !11
  %t.9331 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9330, !dbg !11
  %t.9332 = bitcast i8 addrspace(3)* %t.9331 to float addrspace(3)*, !dbg !11
  %t.9333 = add i64 96, %t.9321, !dbg !11
  %t.9334 = add i64 %t.731, %t.9322, !dbg !11
  %t.9335 = load float, float addrspace(3)* %t.9332, align 4, !dbg !11
  %t.9336 = icmp sle i64 %t.714, %t.9333, !dbg !11
  %t.9337 = icmp slt i64 %t.9333, %t.715, !dbg !11
  %t.9338 = icmp sle i64 %t.716, %t.9334, !dbg !11
  %t.9339 = icmp slt i64 %t.9334, %t.717, !dbg !11
  %t.9340 = and i1 %t.9336, %t.9337, !dbg !11
  %t.9341 = and i1 %t.9340, %t.9338, !dbg !11
  %t.9342 = and i1 %t.9341, %t.9339, !dbg !11
  %t.9343 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9344 = zext i32 %t.9343 to i64, !dbg !11
  %t.9345 = mul i64 %t.9344, 128, !dbg !11
  %t.9346 = add i64 %t.9345, %t.9333, !dbg !11
  %t.9347 = icmp ult i64 %t.9346, %out_n0, !dbg !11
  %t.9348 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9349 = zext i32 %t.9348 to i64, !dbg !11
  %t.9350 = mul i64 %t.9349, 128, !dbg !11
  %t.9351 = add i64 %t.9350, %t.9334, !dbg !11
  %t.9352 = icmp ult i64 %t.9351, %out_n1, !dbg !11
  %t.9353 = and i1 %t.9342, %t.9347, !dbg !11
  %t.9354 = and i1 %t.9353, %t.9352, !dbg !11
  br i1 %t.9354, label %guard.taken.9355, label %guard.skip.9356, !dbg !11
guard.taken.9355:
  %t.9357 = mul i64 %t.9346, %out_s0, !dbg !11
  %t.9358 = add i64 %out_off, %t.9357, !dbg !11
  %t.9359 = mul i64 %t.9351, %out_s1, !dbg !11
  %t.9360 = add i64 %t.9358, %t.9359, !dbg !11
  %t.9361 = mul i64 %t.9360, 4, !dbg !11
  %t.9362 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9361, !dbg !11
  %t.9363 = bitcast i8 addrspace(1)* %t.9362 to float addrspace(1)*, !dbg !11
  store float %t.9335, float addrspace(1)* %t.9363, align 4, !dbg !11
  br label %guard.skip.9356, !dbg !11
guard.skip.9356:
  %t.9364 = add i64 %t.9318, 32, !dbg !11
  %t.9365 = lshr i64 %t.9364, 3, !dbg !11
  %t.9366 = and i64 %t.9364, 7, !dbg !11
  %t.9367 = add i64 %t.713, %t.9365, !dbg !11
  %t.9368 = mul i64 %t.9367, 32, !dbg !11
  %t.9369 = mul i64 %t.9366, 4, !dbg !11
  %t.9370 = add i64 %t.9368, %t.9369, !dbg !11
  %t.9371 = lshr i64 %t.9370, 2, !dbg !11
  %t.9372 = and i64 %t.9370, 3, !dbg !11
  %t.9373 = shl i64 %t.9371, 2, !dbg !11
  %t.9374 = add i64 %t.9373, %t.9372, !dbg !11
  %t.9375 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9374, !dbg !11
  %t.9376 = bitcast i8 addrspace(3)* %t.9375 to float addrspace(3)*, !dbg !11
  %t.9377 = add i64 96, %t.9365, !dbg !11
  %t.9378 = add i64 %t.731, %t.9366, !dbg !11
  %t.9379 = load float, float addrspace(3)* %t.9376, align 4, !dbg !11
  %t.9380 = icmp sle i64 %t.714, %t.9377, !dbg !11
  %t.9381 = icmp slt i64 %t.9377, %t.715, !dbg !11
  %t.9382 = icmp sle i64 %t.716, %t.9378, !dbg !11
  %t.9383 = icmp slt i64 %t.9378, %t.717, !dbg !11
  %t.9384 = and i1 %t.9380, %t.9381, !dbg !11
  %t.9385 = and i1 %t.9384, %t.9382, !dbg !11
  %t.9386 = and i1 %t.9385, %t.9383, !dbg !11
  %t.9387 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9388 = zext i32 %t.9387 to i64, !dbg !11
  %t.9389 = mul i64 %t.9388, 128, !dbg !11
  %t.9390 = add i64 %t.9389, %t.9377, !dbg !11
  %t.9391 = icmp ult i64 %t.9390, %out_n0, !dbg !11
  %t.9392 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9393 = zext i32 %t.9392 to i64, !dbg !11
  %t.9394 = mul i64 %t.9393, 128, !dbg !11
  %t.9395 = add i64 %t.9394, %t.9378, !dbg !11
  %t.9396 = icmp ult i64 %t.9395, %out_n1, !dbg !11
  %t.9397 = and i1 %t.9386, %t.9391, !dbg !11
  %t.9398 = and i1 %t.9397, %t.9396, !dbg !11
  br i1 %t.9398, label %guard.taken.9399, label %guard.skip.9400, !dbg !11
guard.taken.9399:
  %t.9401 = mul i64 %t.9390, %out_s0, !dbg !11
  %t.9402 = add i64 %out_off, %t.9401, !dbg !11
  %t.9403 = mul i64 %t.9395, %out_s1, !dbg !11
  %t.9404 = add i64 %t.9402, %t.9403, !dbg !11
  %t.9405 = mul i64 %t.9404, 4, !dbg !11
  %t.9406 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9405, !dbg !11
  %t.9407 = bitcast i8 addrspace(1)* %t.9406 to float addrspace(1)*, !dbg !11
  store float %t.9379, float addrspace(1)* %t.9407, align 4, !dbg !11
  br label %guard.skip.9400, !dbg !11
guard.skip.9400:
  br label %choose.end.9276, !dbg !11
choose.end.9276:
  %t.9408 = add i64 104, 7, !dbg !11
  %t.9409 = add i64 %t.731, 7, !dbg !11
  %t.9410 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9411 = zext i32 %t.9410 to i64, !dbg !11
  %t.9412 = mul i64 %t.9411, 128, !dbg !11
  %t.9413 = add i64 %t.9412, 104, !dbg !11
  %t.9414 = icmp ult i64 %t.9413, %out_n0, !dbg !11
  %t.9415 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9416 = zext i32 %t.9415 to i64, !dbg !11
  %t.9417 = mul i64 %t.9416, 128, !dbg !11
  %t.9418 = add i64 %t.9417, %t.731, !dbg !11
  %t.9419 = icmp ult i64 %t.9418, %out_n1, !dbg !11
  %t.9420 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9421 = zext i32 %t.9420 to i64, !dbg !11
  %t.9422 = mul i64 %t.9421, 128, !dbg !11
  %t.9423 = add i64 %t.9422, %t.9408, !dbg !11
  %t.9424 = icmp ult i64 %t.9423, %out_n0, !dbg !11
  %t.9425 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9426 = zext i32 %t.9425 to i64, !dbg !11
  %t.9427 = mul i64 %t.9426, 128, !dbg !11
  %t.9428 = add i64 %t.9427, %t.9409, !dbg !11
  %t.9429 = icmp ult i64 %t.9428, %out_n1, !dbg !11
  %t.9430 = icmp sle i64 %t.714, 104, !dbg !11
  %t.9431 = icmp slt i64 104, %t.715, !dbg !11
  %t.9432 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.9433 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.9434 = and i1 %t.9430, %t.9431, !dbg !11
  %t.9435 = and i1 %t.9434, %t.9432, !dbg !11
  %t.9436 = and i1 %t.9435, %t.9433, !dbg !11
  %t.9437 = icmp sle i64 %t.714, %t.9408, !dbg !11
  %t.9438 = icmp slt i64 %t.9408, %t.715, !dbg !11
  %t.9439 = icmp sle i64 %t.716, %t.9409, !dbg !11
  %t.9440 = icmp slt i64 %t.9409, %t.717, !dbg !11
  %t.9441 = and i1 %t.9437, %t.9438, !dbg !11
  %t.9442 = and i1 %t.9441, %t.9439, !dbg !11
  %t.9443 = and i1 %t.9442, %t.9440, !dbg !11
  %t.9444 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9445 = and i1 %t.9414, %t.9419, !dbg !11
  %t.9446 = and i1 %t.9445, %t.9424, !dbg !11
  %t.9447 = and i1 %t.9446, %t.9429, !dbg !11
  %t.9448 = and i1 %t.9447, %t.9436, !dbg !11
  %t.9449 = and i1 %t.9448, %t.9443, !dbg !11
  %t.9450 = and i1 %t.9449, %t.9444, !dbg !11
  br i1 %t.9450, label %choose.taken.9451, label %choose.missed.9452, !dbg !11
choose.taken.9451:
  %t.9454 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9455 = zext i32 %t.9454 to i64, !dbg !11
  %t.9456 = mul i64 %t.9455, 128, !dbg !11
  %t.9457 = add i64 %t.9456, 104, !dbg !11
  %t.9458 = icmp ult i64 %t.9457, %out_n0, !dbg !11
  %t.9459 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9460 = zext i32 %t.9459 to i64, !dbg !11
  %t.9461 = mul i64 %t.9460, 128, !dbg !11
  %t.9462 = add i64 %t.9461, %t.731, !dbg !11
  %t.9463 = icmp ult i64 %t.9462, %out_n1, !dbg !11
  %t.9464 = mul i64 %t.9457, %out_s0, !dbg !11
  %t.9465 = add i64 %out_off, %t.9464, !dbg !11
  %t.9466 = mul i64 %t.9462, %out_s1, !dbg !11
  %t.9467 = add i64 %t.9465, %t.9466, !dbg !11
  %t.9468 = mul i64 %t.9467, 4, !dbg !11
  %t.9469 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9468, !dbg !11
  %t.9470 = bitcast i8 addrspace(1)* %t.9469 to float addrspace(1)*, !dbg !11
  %t.9471 = load <64 x float>, <64 x float>* %acc.simd.49.slot, !dbg !11
  %t.9472 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.9473 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.9471, float addrspace(1)* %t.9470, <2 x i64> %t.9472, <2 x i64> %t.9473, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9453, !dbg !11
choose.missed.9452:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9474 = load <64 x float>, <64 x float>* %acc.simd.49.slot, !dbg !11
  %t.9475 = mul i64 %t.713, 32, !dbg !11
  %t.9476 = mul i64 0, 4, !dbg !11
  %t.9477 = add i64 %t.9475, %t.9476, !dbg !11
  %t.9478 = lshr i64 %t.9477, 2, !dbg !11
  %t.9479 = and i64 %t.9477, 3, !dbg !11
  %t.9480 = shl i64 %t.9478, 2, !dbg !11
  %t.9481 = add i64 %t.9480, %t.9479, !dbg !11
  %t.9482 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9481, !dbg !11
  %t.9483 = bitcast i8 addrspace(3)* %t.9482 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.9474, float addrspace(3)* %t.9483, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9484 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.9485 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.9486 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.9487 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.9488 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.9489 = mul i32 %t.9485, %t.9487, !dbg !11
  %t.9490 = mul i32 %t.9486, %t.9487, !dbg !11
  %t.9491 = mul i32 %t.9490, %t.9488, !dbg !11
  %t.9492 = add i32 %t.9484, %t.9489, !dbg !11
  %t.9493 = add i32 %t.9492, %t.9491, !dbg !11
  %t.9494 = zext i32 %t.9493 to i64, !dbg !11
  %t.9495 = and i64 %t.9494, 31, !dbg !11
  %t.9496 = lshr i64 %t.9494, 5, !dbg !11
  %t.9497 = add i64 %t.9495, 0, !dbg !11
  %t.9498 = lshr i64 %t.9497, 3, !dbg !11
  %t.9499 = and i64 %t.9497, 7, !dbg !11
  %t.9500 = add i64 %t.713, %t.9498, !dbg !11
  %t.9501 = mul i64 %t.9500, 32, !dbg !11
  %t.9502 = mul i64 %t.9499, 4, !dbg !11
  %t.9503 = add i64 %t.9501, %t.9502, !dbg !11
  %t.9504 = lshr i64 %t.9503, 2, !dbg !11
  %t.9505 = and i64 %t.9503, 3, !dbg !11
  %t.9506 = shl i64 %t.9504, 2, !dbg !11
  %t.9507 = add i64 %t.9506, %t.9505, !dbg !11
  %t.9508 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9507, !dbg !11
  %t.9509 = bitcast i8 addrspace(3)* %t.9508 to float addrspace(3)*, !dbg !11
  %t.9510 = add i64 104, %t.9498, !dbg !11
  %t.9511 = add i64 %t.731, %t.9499, !dbg !11
  %t.9512 = load float, float addrspace(3)* %t.9509, align 4, !dbg !11
  %t.9513 = icmp sle i64 %t.714, %t.9510, !dbg !11
  %t.9514 = icmp slt i64 %t.9510, %t.715, !dbg !11
  %t.9515 = icmp sle i64 %t.716, %t.9511, !dbg !11
  %t.9516 = icmp slt i64 %t.9511, %t.717, !dbg !11
  %t.9517 = and i1 %t.9513, %t.9514, !dbg !11
  %t.9518 = and i1 %t.9517, %t.9515, !dbg !11
  %t.9519 = and i1 %t.9518, %t.9516, !dbg !11
  %t.9520 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9521 = zext i32 %t.9520 to i64, !dbg !11
  %t.9522 = mul i64 %t.9521, 128, !dbg !11
  %t.9523 = add i64 %t.9522, %t.9510, !dbg !11
  %t.9524 = icmp ult i64 %t.9523, %out_n0, !dbg !11
  %t.9525 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9526 = zext i32 %t.9525 to i64, !dbg !11
  %t.9527 = mul i64 %t.9526, 128, !dbg !11
  %t.9528 = add i64 %t.9527, %t.9511, !dbg !11
  %t.9529 = icmp ult i64 %t.9528, %out_n1, !dbg !11
  %t.9530 = and i1 %t.9519, %t.9524, !dbg !11
  %t.9531 = and i1 %t.9530, %t.9529, !dbg !11
  br i1 %t.9531, label %guard.taken.9532, label %guard.skip.9533, !dbg !11
guard.taken.9532:
  %t.9534 = mul i64 %t.9523, %out_s0, !dbg !11
  %t.9535 = add i64 %out_off, %t.9534, !dbg !11
  %t.9536 = mul i64 %t.9528, %out_s1, !dbg !11
  %t.9537 = add i64 %t.9535, %t.9536, !dbg !11
  %t.9538 = mul i64 %t.9537, 4, !dbg !11
  %t.9539 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9538, !dbg !11
  %t.9540 = bitcast i8 addrspace(1)* %t.9539 to float addrspace(1)*, !dbg !11
  store float %t.9512, float addrspace(1)* %t.9540, align 4, !dbg !11
  br label %guard.skip.9533, !dbg !11
guard.skip.9533:
  %t.9541 = add i64 %t.9495, 32, !dbg !11
  %t.9542 = lshr i64 %t.9541, 3, !dbg !11
  %t.9543 = and i64 %t.9541, 7, !dbg !11
  %t.9544 = add i64 %t.713, %t.9542, !dbg !11
  %t.9545 = mul i64 %t.9544, 32, !dbg !11
  %t.9546 = mul i64 %t.9543, 4, !dbg !11
  %t.9547 = add i64 %t.9545, %t.9546, !dbg !11
  %t.9548 = lshr i64 %t.9547, 2, !dbg !11
  %t.9549 = and i64 %t.9547, 3, !dbg !11
  %t.9550 = shl i64 %t.9548, 2, !dbg !11
  %t.9551 = add i64 %t.9550, %t.9549, !dbg !11
  %t.9552 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9551, !dbg !11
  %t.9553 = bitcast i8 addrspace(3)* %t.9552 to float addrspace(3)*, !dbg !11
  %t.9554 = add i64 104, %t.9542, !dbg !11
  %t.9555 = add i64 %t.731, %t.9543, !dbg !11
  %t.9556 = load float, float addrspace(3)* %t.9553, align 4, !dbg !11
  %t.9557 = icmp sle i64 %t.714, %t.9554, !dbg !11
  %t.9558 = icmp slt i64 %t.9554, %t.715, !dbg !11
  %t.9559 = icmp sle i64 %t.716, %t.9555, !dbg !11
  %t.9560 = icmp slt i64 %t.9555, %t.717, !dbg !11
  %t.9561 = and i1 %t.9557, %t.9558, !dbg !11
  %t.9562 = and i1 %t.9561, %t.9559, !dbg !11
  %t.9563 = and i1 %t.9562, %t.9560, !dbg !11
  %t.9564 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9565 = zext i32 %t.9564 to i64, !dbg !11
  %t.9566 = mul i64 %t.9565, 128, !dbg !11
  %t.9567 = add i64 %t.9566, %t.9554, !dbg !11
  %t.9568 = icmp ult i64 %t.9567, %out_n0, !dbg !11
  %t.9569 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9570 = zext i32 %t.9569 to i64, !dbg !11
  %t.9571 = mul i64 %t.9570, 128, !dbg !11
  %t.9572 = add i64 %t.9571, %t.9555, !dbg !11
  %t.9573 = icmp ult i64 %t.9572, %out_n1, !dbg !11
  %t.9574 = and i1 %t.9563, %t.9568, !dbg !11
  %t.9575 = and i1 %t.9574, %t.9573, !dbg !11
  br i1 %t.9575, label %guard.taken.9576, label %guard.skip.9577, !dbg !11
guard.taken.9576:
  %t.9578 = mul i64 %t.9567, %out_s0, !dbg !11
  %t.9579 = add i64 %out_off, %t.9578, !dbg !11
  %t.9580 = mul i64 %t.9572, %out_s1, !dbg !11
  %t.9581 = add i64 %t.9579, %t.9580, !dbg !11
  %t.9582 = mul i64 %t.9581, 4, !dbg !11
  %t.9583 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9582, !dbg !11
  %t.9584 = bitcast i8 addrspace(1)* %t.9583 to float addrspace(1)*, !dbg !11
  store float %t.9556, float addrspace(1)* %t.9584, align 4, !dbg !11
  br label %guard.skip.9577, !dbg !11
guard.skip.9577:
  br label %choose.end.9453, !dbg !11
choose.end.9453:
  %t.9585 = add i64 96, 7, !dbg !11
  %t.9586 = add i64 %t.732, 7, !dbg !11
  %t.9587 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9588 = zext i32 %t.9587 to i64, !dbg !11
  %t.9589 = mul i64 %t.9588, 128, !dbg !11
  %t.9590 = add i64 %t.9589, 96, !dbg !11
  %t.9591 = icmp ult i64 %t.9590, %out_n0, !dbg !11
  %t.9592 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9593 = zext i32 %t.9592 to i64, !dbg !11
  %t.9594 = mul i64 %t.9593, 128, !dbg !11
  %t.9595 = add i64 %t.9594, %t.732, !dbg !11
  %t.9596 = icmp ult i64 %t.9595, %out_n1, !dbg !11
  %t.9597 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9598 = zext i32 %t.9597 to i64, !dbg !11
  %t.9599 = mul i64 %t.9598, 128, !dbg !11
  %t.9600 = add i64 %t.9599, %t.9585, !dbg !11
  %t.9601 = icmp ult i64 %t.9600, %out_n0, !dbg !11
  %t.9602 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9603 = zext i32 %t.9602 to i64, !dbg !11
  %t.9604 = mul i64 %t.9603, 128, !dbg !11
  %t.9605 = add i64 %t.9604, %t.9586, !dbg !11
  %t.9606 = icmp ult i64 %t.9605, %out_n1, !dbg !11
  %t.9607 = icmp sle i64 %t.714, 96, !dbg !11
  %t.9608 = icmp slt i64 96, %t.715, !dbg !11
  %t.9609 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.9610 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.9611 = and i1 %t.9607, %t.9608, !dbg !11
  %t.9612 = and i1 %t.9611, %t.9609, !dbg !11
  %t.9613 = and i1 %t.9612, %t.9610, !dbg !11
  %t.9614 = icmp sle i64 %t.714, %t.9585, !dbg !11
  %t.9615 = icmp slt i64 %t.9585, %t.715, !dbg !11
  %t.9616 = icmp sle i64 %t.716, %t.9586, !dbg !11
  %t.9617 = icmp slt i64 %t.9586, %t.717, !dbg !11
  %t.9618 = and i1 %t.9614, %t.9615, !dbg !11
  %t.9619 = and i1 %t.9618, %t.9616, !dbg !11
  %t.9620 = and i1 %t.9619, %t.9617, !dbg !11
  %t.9621 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9622 = and i1 %t.9591, %t.9596, !dbg !11
  %t.9623 = and i1 %t.9622, %t.9601, !dbg !11
  %t.9624 = and i1 %t.9623, %t.9606, !dbg !11
  %t.9625 = and i1 %t.9624, %t.9613, !dbg !11
  %t.9626 = and i1 %t.9625, %t.9620, !dbg !11
  %t.9627 = and i1 %t.9626, %t.9621, !dbg !11
  br i1 %t.9627, label %choose.taken.9628, label %choose.missed.9629, !dbg !11
choose.taken.9628:
  %t.9631 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9632 = zext i32 %t.9631 to i64, !dbg !11
  %t.9633 = mul i64 %t.9632, 128, !dbg !11
  %t.9634 = add i64 %t.9633, 96, !dbg !11
  %t.9635 = icmp ult i64 %t.9634, %out_n0, !dbg !11
  %t.9636 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9637 = zext i32 %t.9636 to i64, !dbg !11
  %t.9638 = mul i64 %t.9637, 128, !dbg !11
  %t.9639 = add i64 %t.9638, %t.732, !dbg !11
  %t.9640 = icmp ult i64 %t.9639, %out_n1, !dbg !11
  %t.9641 = mul i64 %t.9634, %out_s0, !dbg !11
  %t.9642 = add i64 %out_off, %t.9641, !dbg !11
  %t.9643 = mul i64 %t.9639, %out_s1, !dbg !11
  %t.9644 = add i64 %t.9642, %t.9643, !dbg !11
  %t.9645 = mul i64 %t.9644, 4, !dbg !11
  %t.9646 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9645, !dbg !11
  %t.9647 = bitcast i8 addrspace(1)* %t.9646 to float addrspace(1)*, !dbg !11
  %t.9648 = load <64 x float>, <64 x float>* %acc.simd.50.slot, !dbg !11
  %t.9649 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.9650 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.9648, float addrspace(1)* %t.9647, <2 x i64> %t.9649, <2 x i64> %t.9650, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9630, !dbg !11
choose.missed.9629:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9651 = load <64 x float>, <64 x float>* %acc.simd.50.slot, !dbg !11
  %t.9652 = mul i64 %t.713, 32, !dbg !11
  %t.9653 = mul i64 0, 4, !dbg !11
  %t.9654 = add i64 %t.9652, %t.9653, !dbg !11
  %t.9655 = lshr i64 %t.9654, 2, !dbg !11
  %t.9656 = and i64 %t.9654, 3, !dbg !11
  %t.9657 = shl i64 %t.9655, 2, !dbg !11
  %t.9658 = add i64 %t.9657, %t.9656, !dbg !11
  %t.9659 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9658, !dbg !11
  %t.9660 = bitcast i8 addrspace(3)* %t.9659 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.9651, float addrspace(3)* %t.9660, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9661 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.9662 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.9663 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.9664 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.9665 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.9666 = mul i32 %t.9662, %t.9664, !dbg !11
  %t.9667 = mul i32 %t.9663, %t.9664, !dbg !11
  %t.9668 = mul i32 %t.9667, %t.9665, !dbg !11
  %t.9669 = add i32 %t.9661, %t.9666, !dbg !11
  %t.9670 = add i32 %t.9669, %t.9668, !dbg !11
  %t.9671 = zext i32 %t.9670 to i64, !dbg !11
  %t.9672 = and i64 %t.9671, 31, !dbg !11
  %t.9673 = lshr i64 %t.9671, 5, !dbg !11
  %t.9674 = add i64 %t.9672, 0, !dbg !11
  %t.9675 = lshr i64 %t.9674, 3, !dbg !11
  %t.9676 = and i64 %t.9674, 7, !dbg !11
  %t.9677 = add i64 %t.713, %t.9675, !dbg !11
  %t.9678 = mul i64 %t.9677, 32, !dbg !11
  %t.9679 = mul i64 %t.9676, 4, !dbg !11
  %t.9680 = add i64 %t.9678, %t.9679, !dbg !11
  %t.9681 = lshr i64 %t.9680, 2, !dbg !11
  %t.9682 = and i64 %t.9680, 3, !dbg !11
  %t.9683 = shl i64 %t.9681, 2, !dbg !11
  %t.9684 = add i64 %t.9683, %t.9682, !dbg !11
  %t.9685 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9684, !dbg !11
  %t.9686 = bitcast i8 addrspace(3)* %t.9685 to float addrspace(3)*, !dbg !11
  %t.9687 = add i64 96, %t.9675, !dbg !11
  %t.9688 = add i64 %t.732, %t.9676, !dbg !11
  %t.9689 = load float, float addrspace(3)* %t.9686, align 4, !dbg !11
  %t.9690 = icmp sle i64 %t.714, %t.9687, !dbg !11
  %t.9691 = icmp slt i64 %t.9687, %t.715, !dbg !11
  %t.9692 = icmp sle i64 %t.716, %t.9688, !dbg !11
  %t.9693 = icmp slt i64 %t.9688, %t.717, !dbg !11
  %t.9694 = and i1 %t.9690, %t.9691, !dbg !11
  %t.9695 = and i1 %t.9694, %t.9692, !dbg !11
  %t.9696 = and i1 %t.9695, %t.9693, !dbg !11
  %t.9697 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9698 = zext i32 %t.9697 to i64, !dbg !11
  %t.9699 = mul i64 %t.9698, 128, !dbg !11
  %t.9700 = add i64 %t.9699, %t.9687, !dbg !11
  %t.9701 = icmp ult i64 %t.9700, %out_n0, !dbg !11
  %t.9702 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9703 = zext i32 %t.9702 to i64, !dbg !11
  %t.9704 = mul i64 %t.9703, 128, !dbg !11
  %t.9705 = add i64 %t.9704, %t.9688, !dbg !11
  %t.9706 = icmp ult i64 %t.9705, %out_n1, !dbg !11
  %t.9707 = and i1 %t.9696, %t.9701, !dbg !11
  %t.9708 = and i1 %t.9707, %t.9706, !dbg !11
  br i1 %t.9708, label %guard.taken.9709, label %guard.skip.9710, !dbg !11
guard.taken.9709:
  %t.9711 = mul i64 %t.9700, %out_s0, !dbg !11
  %t.9712 = add i64 %out_off, %t.9711, !dbg !11
  %t.9713 = mul i64 %t.9705, %out_s1, !dbg !11
  %t.9714 = add i64 %t.9712, %t.9713, !dbg !11
  %t.9715 = mul i64 %t.9714, 4, !dbg !11
  %t.9716 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9715, !dbg !11
  %t.9717 = bitcast i8 addrspace(1)* %t.9716 to float addrspace(1)*, !dbg !11
  store float %t.9689, float addrspace(1)* %t.9717, align 4, !dbg !11
  br label %guard.skip.9710, !dbg !11
guard.skip.9710:
  %t.9718 = add i64 %t.9672, 32, !dbg !11
  %t.9719 = lshr i64 %t.9718, 3, !dbg !11
  %t.9720 = and i64 %t.9718, 7, !dbg !11
  %t.9721 = add i64 %t.713, %t.9719, !dbg !11
  %t.9722 = mul i64 %t.9721, 32, !dbg !11
  %t.9723 = mul i64 %t.9720, 4, !dbg !11
  %t.9724 = add i64 %t.9722, %t.9723, !dbg !11
  %t.9725 = lshr i64 %t.9724, 2, !dbg !11
  %t.9726 = and i64 %t.9724, 3, !dbg !11
  %t.9727 = shl i64 %t.9725, 2, !dbg !11
  %t.9728 = add i64 %t.9727, %t.9726, !dbg !11
  %t.9729 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9728, !dbg !11
  %t.9730 = bitcast i8 addrspace(3)* %t.9729 to float addrspace(3)*, !dbg !11
  %t.9731 = add i64 96, %t.9719, !dbg !11
  %t.9732 = add i64 %t.732, %t.9720, !dbg !11
  %t.9733 = load float, float addrspace(3)* %t.9730, align 4, !dbg !11
  %t.9734 = icmp sle i64 %t.714, %t.9731, !dbg !11
  %t.9735 = icmp slt i64 %t.9731, %t.715, !dbg !11
  %t.9736 = icmp sle i64 %t.716, %t.9732, !dbg !11
  %t.9737 = icmp slt i64 %t.9732, %t.717, !dbg !11
  %t.9738 = and i1 %t.9734, %t.9735, !dbg !11
  %t.9739 = and i1 %t.9738, %t.9736, !dbg !11
  %t.9740 = and i1 %t.9739, %t.9737, !dbg !11
  %t.9741 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9742 = zext i32 %t.9741 to i64, !dbg !11
  %t.9743 = mul i64 %t.9742, 128, !dbg !11
  %t.9744 = add i64 %t.9743, %t.9731, !dbg !11
  %t.9745 = icmp ult i64 %t.9744, %out_n0, !dbg !11
  %t.9746 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9747 = zext i32 %t.9746 to i64, !dbg !11
  %t.9748 = mul i64 %t.9747, 128, !dbg !11
  %t.9749 = add i64 %t.9748, %t.9732, !dbg !11
  %t.9750 = icmp ult i64 %t.9749, %out_n1, !dbg !11
  %t.9751 = and i1 %t.9740, %t.9745, !dbg !11
  %t.9752 = and i1 %t.9751, %t.9750, !dbg !11
  br i1 %t.9752, label %guard.taken.9753, label %guard.skip.9754, !dbg !11
guard.taken.9753:
  %t.9755 = mul i64 %t.9744, %out_s0, !dbg !11
  %t.9756 = add i64 %out_off, %t.9755, !dbg !11
  %t.9757 = mul i64 %t.9749, %out_s1, !dbg !11
  %t.9758 = add i64 %t.9756, %t.9757, !dbg !11
  %t.9759 = mul i64 %t.9758, 4, !dbg !11
  %t.9760 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9759, !dbg !11
  %t.9761 = bitcast i8 addrspace(1)* %t.9760 to float addrspace(1)*, !dbg !11
  store float %t.9733, float addrspace(1)* %t.9761, align 4, !dbg !11
  br label %guard.skip.9754, !dbg !11
guard.skip.9754:
  br label %choose.end.9630, !dbg !11
choose.end.9630:
  %t.9762 = add i64 104, 7, !dbg !11
  %t.9763 = add i64 %t.732, 7, !dbg !11
  %t.9764 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9765 = zext i32 %t.9764 to i64, !dbg !11
  %t.9766 = mul i64 %t.9765, 128, !dbg !11
  %t.9767 = add i64 %t.9766, 104, !dbg !11
  %t.9768 = icmp ult i64 %t.9767, %out_n0, !dbg !11
  %t.9769 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9770 = zext i32 %t.9769 to i64, !dbg !11
  %t.9771 = mul i64 %t.9770, 128, !dbg !11
  %t.9772 = add i64 %t.9771, %t.732, !dbg !11
  %t.9773 = icmp ult i64 %t.9772, %out_n1, !dbg !11
  %t.9774 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9775 = zext i32 %t.9774 to i64, !dbg !11
  %t.9776 = mul i64 %t.9775, 128, !dbg !11
  %t.9777 = add i64 %t.9776, %t.9762, !dbg !11
  %t.9778 = icmp ult i64 %t.9777, %out_n0, !dbg !11
  %t.9779 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9780 = zext i32 %t.9779 to i64, !dbg !11
  %t.9781 = mul i64 %t.9780, 128, !dbg !11
  %t.9782 = add i64 %t.9781, %t.9763, !dbg !11
  %t.9783 = icmp ult i64 %t.9782, %out_n1, !dbg !11
  %t.9784 = icmp sle i64 %t.714, 104, !dbg !11
  %t.9785 = icmp slt i64 104, %t.715, !dbg !11
  %t.9786 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.9787 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.9788 = and i1 %t.9784, %t.9785, !dbg !11
  %t.9789 = and i1 %t.9788, %t.9786, !dbg !11
  %t.9790 = and i1 %t.9789, %t.9787, !dbg !11
  %t.9791 = icmp sle i64 %t.714, %t.9762, !dbg !11
  %t.9792 = icmp slt i64 %t.9762, %t.715, !dbg !11
  %t.9793 = icmp sle i64 %t.716, %t.9763, !dbg !11
  %t.9794 = icmp slt i64 %t.9763, %t.717, !dbg !11
  %t.9795 = and i1 %t.9791, %t.9792, !dbg !11
  %t.9796 = and i1 %t.9795, %t.9793, !dbg !11
  %t.9797 = and i1 %t.9796, %t.9794, !dbg !11
  %t.9798 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9799 = and i1 %t.9768, %t.9773, !dbg !11
  %t.9800 = and i1 %t.9799, %t.9778, !dbg !11
  %t.9801 = and i1 %t.9800, %t.9783, !dbg !11
  %t.9802 = and i1 %t.9801, %t.9790, !dbg !11
  %t.9803 = and i1 %t.9802, %t.9797, !dbg !11
  %t.9804 = and i1 %t.9803, %t.9798, !dbg !11
  br i1 %t.9804, label %choose.taken.9805, label %choose.missed.9806, !dbg !11
choose.taken.9805:
  %t.9808 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9809 = zext i32 %t.9808 to i64, !dbg !11
  %t.9810 = mul i64 %t.9809, 128, !dbg !11
  %t.9811 = add i64 %t.9810, 104, !dbg !11
  %t.9812 = icmp ult i64 %t.9811, %out_n0, !dbg !11
  %t.9813 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9814 = zext i32 %t.9813 to i64, !dbg !11
  %t.9815 = mul i64 %t.9814, 128, !dbg !11
  %t.9816 = add i64 %t.9815, %t.732, !dbg !11
  %t.9817 = icmp ult i64 %t.9816, %out_n1, !dbg !11
  %t.9818 = mul i64 %t.9811, %out_s0, !dbg !11
  %t.9819 = add i64 %out_off, %t.9818, !dbg !11
  %t.9820 = mul i64 %t.9816, %out_s1, !dbg !11
  %t.9821 = add i64 %t.9819, %t.9820, !dbg !11
  %t.9822 = mul i64 %t.9821, 4, !dbg !11
  %t.9823 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9822, !dbg !11
  %t.9824 = bitcast i8 addrspace(1)* %t.9823 to float addrspace(1)*, !dbg !11
  %t.9825 = load <64 x float>, <64 x float>* %acc.simd.51.slot, !dbg !11
  %t.9826 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.9827 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.9825, float addrspace(1)* %t.9824, <2 x i64> %t.9826, <2 x i64> %t.9827, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9807, !dbg !11
choose.missed.9806:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9828 = load <64 x float>, <64 x float>* %acc.simd.51.slot, !dbg !11
  %t.9829 = mul i64 %t.713, 32, !dbg !11
  %t.9830 = mul i64 0, 4, !dbg !11
  %t.9831 = add i64 %t.9829, %t.9830, !dbg !11
  %t.9832 = lshr i64 %t.9831, 2, !dbg !11
  %t.9833 = and i64 %t.9831, 3, !dbg !11
  %t.9834 = shl i64 %t.9832, 2, !dbg !11
  %t.9835 = add i64 %t.9834, %t.9833, !dbg !11
  %t.9836 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9835, !dbg !11
  %t.9837 = bitcast i8 addrspace(3)* %t.9836 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.9828, float addrspace(3)* %t.9837, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.9838 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.9839 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.9840 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.9841 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.9842 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.9843 = mul i32 %t.9839, %t.9841, !dbg !11
  %t.9844 = mul i32 %t.9840, %t.9841, !dbg !11
  %t.9845 = mul i32 %t.9844, %t.9842, !dbg !11
  %t.9846 = add i32 %t.9838, %t.9843, !dbg !11
  %t.9847 = add i32 %t.9846, %t.9845, !dbg !11
  %t.9848 = zext i32 %t.9847 to i64, !dbg !11
  %t.9849 = and i64 %t.9848, 31, !dbg !11
  %t.9850 = lshr i64 %t.9848, 5, !dbg !11
  %t.9851 = add i64 %t.9849, 0, !dbg !11
  %t.9852 = lshr i64 %t.9851, 3, !dbg !11
  %t.9853 = and i64 %t.9851, 7, !dbg !11
  %t.9854 = add i64 %t.713, %t.9852, !dbg !11
  %t.9855 = mul i64 %t.9854, 32, !dbg !11
  %t.9856 = mul i64 %t.9853, 4, !dbg !11
  %t.9857 = add i64 %t.9855, %t.9856, !dbg !11
  %t.9858 = lshr i64 %t.9857, 2, !dbg !11
  %t.9859 = and i64 %t.9857, 3, !dbg !11
  %t.9860 = shl i64 %t.9858, 2, !dbg !11
  %t.9861 = add i64 %t.9860, %t.9859, !dbg !11
  %t.9862 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9861, !dbg !11
  %t.9863 = bitcast i8 addrspace(3)* %t.9862 to float addrspace(3)*, !dbg !11
  %t.9864 = add i64 104, %t.9852, !dbg !11
  %t.9865 = add i64 %t.732, %t.9853, !dbg !11
  %t.9866 = load float, float addrspace(3)* %t.9863, align 4, !dbg !11
  %t.9867 = icmp sle i64 %t.714, %t.9864, !dbg !11
  %t.9868 = icmp slt i64 %t.9864, %t.715, !dbg !11
  %t.9869 = icmp sle i64 %t.716, %t.9865, !dbg !11
  %t.9870 = icmp slt i64 %t.9865, %t.717, !dbg !11
  %t.9871 = and i1 %t.9867, %t.9868, !dbg !11
  %t.9872 = and i1 %t.9871, %t.9869, !dbg !11
  %t.9873 = and i1 %t.9872, %t.9870, !dbg !11
  %t.9874 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9875 = zext i32 %t.9874 to i64, !dbg !11
  %t.9876 = mul i64 %t.9875, 128, !dbg !11
  %t.9877 = add i64 %t.9876, %t.9864, !dbg !11
  %t.9878 = icmp ult i64 %t.9877, %out_n0, !dbg !11
  %t.9879 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9880 = zext i32 %t.9879 to i64, !dbg !11
  %t.9881 = mul i64 %t.9880, 128, !dbg !11
  %t.9882 = add i64 %t.9881, %t.9865, !dbg !11
  %t.9883 = icmp ult i64 %t.9882, %out_n1, !dbg !11
  %t.9884 = and i1 %t.9873, %t.9878, !dbg !11
  %t.9885 = and i1 %t.9884, %t.9883, !dbg !11
  br i1 %t.9885, label %guard.taken.9886, label %guard.skip.9887, !dbg !11
guard.taken.9886:
  %t.9888 = mul i64 %t.9877, %out_s0, !dbg !11
  %t.9889 = add i64 %out_off, %t.9888, !dbg !11
  %t.9890 = mul i64 %t.9882, %out_s1, !dbg !11
  %t.9891 = add i64 %t.9889, %t.9890, !dbg !11
  %t.9892 = mul i64 %t.9891, 4, !dbg !11
  %t.9893 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9892, !dbg !11
  %t.9894 = bitcast i8 addrspace(1)* %t.9893 to float addrspace(1)*, !dbg !11
  store float %t.9866, float addrspace(1)* %t.9894, align 4, !dbg !11
  br label %guard.skip.9887, !dbg !11
guard.skip.9887:
  %t.9895 = add i64 %t.9849, 32, !dbg !11
  %t.9896 = lshr i64 %t.9895, 3, !dbg !11
  %t.9897 = and i64 %t.9895, 7, !dbg !11
  %t.9898 = add i64 %t.713, %t.9896, !dbg !11
  %t.9899 = mul i64 %t.9898, 32, !dbg !11
  %t.9900 = mul i64 %t.9897, 4, !dbg !11
  %t.9901 = add i64 %t.9899, %t.9900, !dbg !11
  %t.9902 = lshr i64 %t.9901, 2, !dbg !11
  %t.9903 = and i64 %t.9901, 3, !dbg !11
  %t.9904 = shl i64 %t.9902, 2, !dbg !11
  %t.9905 = add i64 %t.9904, %t.9903, !dbg !11
  %t.9906 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.9905, !dbg !11
  %t.9907 = bitcast i8 addrspace(3)* %t.9906 to float addrspace(3)*, !dbg !11
  %t.9908 = add i64 104, %t.9896, !dbg !11
  %t.9909 = add i64 %t.732, %t.9897, !dbg !11
  %t.9910 = load float, float addrspace(3)* %t.9907, align 4, !dbg !11
  %t.9911 = icmp sle i64 %t.714, %t.9908, !dbg !11
  %t.9912 = icmp slt i64 %t.9908, %t.715, !dbg !11
  %t.9913 = icmp sle i64 %t.716, %t.9909, !dbg !11
  %t.9914 = icmp slt i64 %t.9909, %t.717, !dbg !11
  %t.9915 = and i1 %t.9911, %t.9912, !dbg !11
  %t.9916 = and i1 %t.9915, %t.9913, !dbg !11
  %t.9917 = and i1 %t.9916, %t.9914, !dbg !11
  %t.9918 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9919 = zext i32 %t.9918 to i64, !dbg !11
  %t.9920 = mul i64 %t.9919, 128, !dbg !11
  %t.9921 = add i64 %t.9920, %t.9908, !dbg !11
  %t.9922 = icmp ult i64 %t.9921, %out_n0, !dbg !11
  %t.9923 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9924 = zext i32 %t.9923 to i64, !dbg !11
  %t.9925 = mul i64 %t.9924, 128, !dbg !11
  %t.9926 = add i64 %t.9925, %t.9909, !dbg !11
  %t.9927 = icmp ult i64 %t.9926, %out_n1, !dbg !11
  %t.9928 = and i1 %t.9917, %t.9922, !dbg !11
  %t.9929 = and i1 %t.9928, %t.9927, !dbg !11
  br i1 %t.9929, label %guard.taken.9930, label %guard.skip.9931, !dbg !11
guard.taken.9930:
  %t.9932 = mul i64 %t.9921, %out_s0, !dbg !11
  %t.9933 = add i64 %out_off, %t.9932, !dbg !11
  %t.9934 = mul i64 %t.9926, %out_s1, !dbg !11
  %t.9935 = add i64 %t.9933, %t.9934, !dbg !11
  %t.9936 = mul i64 %t.9935, 4, !dbg !11
  %t.9937 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9936, !dbg !11
  %t.9938 = bitcast i8 addrspace(1)* %t.9937 to float addrspace(1)*, !dbg !11
  store float %t.9910, float addrspace(1)* %t.9938, align 4, !dbg !11
  br label %guard.skip.9931, !dbg !11
guard.skip.9931:
  br label %choose.end.9807, !dbg !11
choose.end.9807:
  %t.9939 = add i64 96, 7, !dbg !11
  %t.9940 = add i64 %t.733, 7, !dbg !11
  %t.9941 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9942 = zext i32 %t.9941 to i64, !dbg !11
  %t.9943 = mul i64 %t.9942, 128, !dbg !11
  %t.9944 = add i64 %t.9943, 96, !dbg !11
  %t.9945 = icmp ult i64 %t.9944, %out_n0, !dbg !11
  %t.9946 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9947 = zext i32 %t.9946 to i64, !dbg !11
  %t.9948 = mul i64 %t.9947, 128, !dbg !11
  %t.9949 = add i64 %t.9948, %t.733, !dbg !11
  %t.9950 = icmp ult i64 %t.9949, %out_n1, !dbg !11
  %t.9951 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9952 = zext i32 %t.9951 to i64, !dbg !11
  %t.9953 = mul i64 %t.9952, 128, !dbg !11
  %t.9954 = add i64 %t.9953, %t.9939, !dbg !11
  %t.9955 = icmp ult i64 %t.9954, %out_n0, !dbg !11
  %t.9956 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9957 = zext i32 %t.9956 to i64, !dbg !11
  %t.9958 = mul i64 %t.9957, 128, !dbg !11
  %t.9959 = add i64 %t.9958, %t.9940, !dbg !11
  %t.9960 = icmp ult i64 %t.9959, %out_n1, !dbg !11
  %t.9961 = icmp sle i64 %t.714, 96, !dbg !11
  %t.9962 = icmp slt i64 96, %t.715, !dbg !11
  %t.9963 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.9964 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.9965 = and i1 %t.9961, %t.9962, !dbg !11
  %t.9966 = and i1 %t.9965, %t.9963, !dbg !11
  %t.9967 = and i1 %t.9966, %t.9964, !dbg !11
  %t.9968 = icmp sle i64 %t.714, %t.9939, !dbg !11
  %t.9969 = icmp slt i64 %t.9939, %t.715, !dbg !11
  %t.9970 = icmp sle i64 %t.716, %t.9940, !dbg !11
  %t.9971 = icmp slt i64 %t.9940, %t.717, !dbg !11
  %t.9972 = and i1 %t.9968, %t.9969, !dbg !11
  %t.9973 = and i1 %t.9972, %t.9970, !dbg !11
  %t.9974 = and i1 %t.9973, %t.9971, !dbg !11
  %t.9975 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.9976 = and i1 %t.9945, %t.9950, !dbg !11
  %t.9977 = and i1 %t.9976, %t.9955, !dbg !11
  %t.9978 = and i1 %t.9977, %t.9960, !dbg !11
  %t.9979 = and i1 %t.9978, %t.9967, !dbg !11
  %t.9980 = and i1 %t.9979, %t.9974, !dbg !11
  %t.9981 = and i1 %t.9980, %t.9975, !dbg !11
  br i1 %t.9981, label %choose.taken.9982, label %choose.missed.9983, !dbg !11
choose.taken.9982:
  %t.9985 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.9986 = zext i32 %t.9985 to i64, !dbg !11
  %t.9987 = mul i64 %t.9986, 128, !dbg !11
  %t.9988 = add i64 %t.9987, 96, !dbg !11
  %t.9989 = icmp ult i64 %t.9988, %out_n0, !dbg !11
  %t.9990 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.9991 = zext i32 %t.9990 to i64, !dbg !11
  %t.9992 = mul i64 %t.9991, 128, !dbg !11
  %t.9993 = add i64 %t.9992, %t.733, !dbg !11
  %t.9994 = icmp ult i64 %t.9993, %out_n1, !dbg !11
  %t.9995 = mul i64 %t.9988, %out_s0, !dbg !11
  %t.9996 = add i64 %out_off, %t.9995, !dbg !11
  %t.9997 = mul i64 %t.9993, %out_s1, !dbg !11
  %t.9998 = add i64 %t.9996, %t.9997, !dbg !11
  %t.9999 = mul i64 %t.9998, 4, !dbg !11
  %t.10000 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.9999, !dbg !11
  %t.10001 = bitcast i8 addrspace(1)* %t.10000 to float addrspace(1)*, !dbg !11
  %t.10002 = load <64 x float>, <64 x float>* %acc.simd.52.slot, !dbg !11
  %t.10003 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10004 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10002, float addrspace(1)* %t.10001, <2 x i64> %t.10003, <2 x i64> %t.10004, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.9984, !dbg !11
choose.missed.9983:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10005 = load <64 x float>, <64 x float>* %acc.simd.52.slot, !dbg !11
  %t.10006 = mul i64 %t.713, 32, !dbg !11
  %t.10007 = mul i64 0, 4, !dbg !11
  %t.10008 = add i64 %t.10006, %t.10007, !dbg !11
  %t.10009 = lshr i64 %t.10008, 2, !dbg !11
  %t.10010 = and i64 %t.10008, 3, !dbg !11
  %t.10011 = shl i64 %t.10009, 2, !dbg !11
  %t.10012 = add i64 %t.10011, %t.10010, !dbg !11
  %t.10013 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10012, !dbg !11
  %t.10014 = bitcast i8 addrspace(3)* %t.10013 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10005, float addrspace(3)* %t.10014, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10015 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10016 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10017 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10018 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10019 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10020 = mul i32 %t.10016, %t.10018, !dbg !11
  %t.10021 = mul i32 %t.10017, %t.10018, !dbg !11
  %t.10022 = mul i32 %t.10021, %t.10019, !dbg !11
  %t.10023 = add i32 %t.10015, %t.10020, !dbg !11
  %t.10024 = add i32 %t.10023, %t.10022, !dbg !11
  %t.10025 = zext i32 %t.10024 to i64, !dbg !11
  %t.10026 = and i64 %t.10025, 31, !dbg !11
  %t.10027 = lshr i64 %t.10025, 5, !dbg !11
  %t.10028 = add i64 %t.10026, 0, !dbg !11
  %t.10029 = lshr i64 %t.10028, 3, !dbg !11
  %t.10030 = and i64 %t.10028, 7, !dbg !11
  %t.10031 = add i64 %t.713, %t.10029, !dbg !11
  %t.10032 = mul i64 %t.10031, 32, !dbg !11
  %t.10033 = mul i64 %t.10030, 4, !dbg !11
  %t.10034 = add i64 %t.10032, %t.10033, !dbg !11
  %t.10035 = lshr i64 %t.10034, 2, !dbg !11
  %t.10036 = and i64 %t.10034, 3, !dbg !11
  %t.10037 = shl i64 %t.10035, 2, !dbg !11
  %t.10038 = add i64 %t.10037, %t.10036, !dbg !11
  %t.10039 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10038, !dbg !11
  %t.10040 = bitcast i8 addrspace(3)* %t.10039 to float addrspace(3)*, !dbg !11
  %t.10041 = add i64 96, %t.10029, !dbg !11
  %t.10042 = add i64 %t.733, %t.10030, !dbg !11
  %t.10043 = load float, float addrspace(3)* %t.10040, align 4, !dbg !11
  %t.10044 = icmp sle i64 %t.714, %t.10041, !dbg !11
  %t.10045 = icmp slt i64 %t.10041, %t.715, !dbg !11
  %t.10046 = icmp sle i64 %t.716, %t.10042, !dbg !11
  %t.10047 = icmp slt i64 %t.10042, %t.717, !dbg !11
  %t.10048 = and i1 %t.10044, %t.10045, !dbg !11
  %t.10049 = and i1 %t.10048, %t.10046, !dbg !11
  %t.10050 = and i1 %t.10049, %t.10047, !dbg !11
  %t.10051 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10052 = zext i32 %t.10051 to i64, !dbg !11
  %t.10053 = mul i64 %t.10052, 128, !dbg !11
  %t.10054 = add i64 %t.10053, %t.10041, !dbg !11
  %t.10055 = icmp ult i64 %t.10054, %out_n0, !dbg !11
  %t.10056 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10057 = zext i32 %t.10056 to i64, !dbg !11
  %t.10058 = mul i64 %t.10057, 128, !dbg !11
  %t.10059 = add i64 %t.10058, %t.10042, !dbg !11
  %t.10060 = icmp ult i64 %t.10059, %out_n1, !dbg !11
  %t.10061 = and i1 %t.10050, %t.10055, !dbg !11
  %t.10062 = and i1 %t.10061, %t.10060, !dbg !11
  br i1 %t.10062, label %guard.taken.10063, label %guard.skip.10064, !dbg !11
guard.taken.10063:
  %t.10065 = mul i64 %t.10054, %out_s0, !dbg !11
  %t.10066 = add i64 %out_off, %t.10065, !dbg !11
  %t.10067 = mul i64 %t.10059, %out_s1, !dbg !11
  %t.10068 = add i64 %t.10066, %t.10067, !dbg !11
  %t.10069 = mul i64 %t.10068, 4, !dbg !11
  %t.10070 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10069, !dbg !11
  %t.10071 = bitcast i8 addrspace(1)* %t.10070 to float addrspace(1)*, !dbg !11
  store float %t.10043, float addrspace(1)* %t.10071, align 4, !dbg !11
  br label %guard.skip.10064, !dbg !11
guard.skip.10064:
  %t.10072 = add i64 %t.10026, 32, !dbg !11
  %t.10073 = lshr i64 %t.10072, 3, !dbg !11
  %t.10074 = and i64 %t.10072, 7, !dbg !11
  %t.10075 = add i64 %t.713, %t.10073, !dbg !11
  %t.10076 = mul i64 %t.10075, 32, !dbg !11
  %t.10077 = mul i64 %t.10074, 4, !dbg !11
  %t.10078 = add i64 %t.10076, %t.10077, !dbg !11
  %t.10079 = lshr i64 %t.10078, 2, !dbg !11
  %t.10080 = and i64 %t.10078, 3, !dbg !11
  %t.10081 = shl i64 %t.10079, 2, !dbg !11
  %t.10082 = add i64 %t.10081, %t.10080, !dbg !11
  %t.10083 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10082, !dbg !11
  %t.10084 = bitcast i8 addrspace(3)* %t.10083 to float addrspace(3)*, !dbg !11
  %t.10085 = add i64 96, %t.10073, !dbg !11
  %t.10086 = add i64 %t.733, %t.10074, !dbg !11
  %t.10087 = load float, float addrspace(3)* %t.10084, align 4, !dbg !11
  %t.10088 = icmp sle i64 %t.714, %t.10085, !dbg !11
  %t.10089 = icmp slt i64 %t.10085, %t.715, !dbg !11
  %t.10090 = icmp sle i64 %t.716, %t.10086, !dbg !11
  %t.10091 = icmp slt i64 %t.10086, %t.717, !dbg !11
  %t.10092 = and i1 %t.10088, %t.10089, !dbg !11
  %t.10093 = and i1 %t.10092, %t.10090, !dbg !11
  %t.10094 = and i1 %t.10093, %t.10091, !dbg !11
  %t.10095 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10096 = zext i32 %t.10095 to i64, !dbg !11
  %t.10097 = mul i64 %t.10096, 128, !dbg !11
  %t.10098 = add i64 %t.10097, %t.10085, !dbg !11
  %t.10099 = icmp ult i64 %t.10098, %out_n0, !dbg !11
  %t.10100 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10101 = zext i32 %t.10100 to i64, !dbg !11
  %t.10102 = mul i64 %t.10101, 128, !dbg !11
  %t.10103 = add i64 %t.10102, %t.10086, !dbg !11
  %t.10104 = icmp ult i64 %t.10103, %out_n1, !dbg !11
  %t.10105 = and i1 %t.10094, %t.10099, !dbg !11
  %t.10106 = and i1 %t.10105, %t.10104, !dbg !11
  br i1 %t.10106, label %guard.taken.10107, label %guard.skip.10108, !dbg !11
guard.taken.10107:
  %t.10109 = mul i64 %t.10098, %out_s0, !dbg !11
  %t.10110 = add i64 %out_off, %t.10109, !dbg !11
  %t.10111 = mul i64 %t.10103, %out_s1, !dbg !11
  %t.10112 = add i64 %t.10110, %t.10111, !dbg !11
  %t.10113 = mul i64 %t.10112, 4, !dbg !11
  %t.10114 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10113, !dbg !11
  %t.10115 = bitcast i8 addrspace(1)* %t.10114 to float addrspace(1)*, !dbg !11
  store float %t.10087, float addrspace(1)* %t.10115, align 4, !dbg !11
  br label %guard.skip.10108, !dbg !11
guard.skip.10108:
  br label %choose.end.9984, !dbg !11
choose.end.9984:
  %t.10116 = add i64 104, 7, !dbg !11
  %t.10117 = add i64 %t.733, 7, !dbg !11
  %t.10118 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10119 = zext i32 %t.10118 to i64, !dbg !11
  %t.10120 = mul i64 %t.10119, 128, !dbg !11
  %t.10121 = add i64 %t.10120, 104, !dbg !11
  %t.10122 = icmp ult i64 %t.10121, %out_n0, !dbg !11
  %t.10123 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10124 = zext i32 %t.10123 to i64, !dbg !11
  %t.10125 = mul i64 %t.10124, 128, !dbg !11
  %t.10126 = add i64 %t.10125, %t.733, !dbg !11
  %t.10127 = icmp ult i64 %t.10126, %out_n1, !dbg !11
  %t.10128 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10129 = zext i32 %t.10128 to i64, !dbg !11
  %t.10130 = mul i64 %t.10129, 128, !dbg !11
  %t.10131 = add i64 %t.10130, %t.10116, !dbg !11
  %t.10132 = icmp ult i64 %t.10131, %out_n0, !dbg !11
  %t.10133 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10134 = zext i32 %t.10133 to i64, !dbg !11
  %t.10135 = mul i64 %t.10134, 128, !dbg !11
  %t.10136 = add i64 %t.10135, %t.10117, !dbg !11
  %t.10137 = icmp ult i64 %t.10136, %out_n1, !dbg !11
  %t.10138 = icmp sle i64 %t.714, 104, !dbg !11
  %t.10139 = icmp slt i64 104, %t.715, !dbg !11
  %t.10140 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.10141 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.10142 = and i1 %t.10138, %t.10139, !dbg !11
  %t.10143 = and i1 %t.10142, %t.10140, !dbg !11
  %t.10144 = and i1 %t.10143, %t.10141, !dbg !11
  %t.10145 = icmp sle i64 %t.714, %t.10116, !dbg !11
  %t.10146 = icmp slt i64 %t.10116, %t.715, !dbg !11
  %t.10147 = icmp sle i64 %t.716, %t.10117, !dbg !11
  %t.10148 = icmp slt i64 %t.10117, %t.717, !dbg !11
  %t.10149 = and i1 %t.10145, %t.10146, !dbg !11
  %t.10150 = and i1 %t.10149, %t.10147, !dbg !11
  %t.10151 = and i1 %t.10150, %t.10148, !dbg !11
  %t.10152 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.10153 = and i1 %t.10122, %t.10127, !dbg !11
  %t.10154 = and i1 %t.10153, %t.10132, !dbg !11
  %t.10155 = and i1 %t.10154, %t.10137, !dbg !11
  %t.10156 = and i1 %t.10155, %t.10144, !dbg !11
  %t.10157 = and i1 %t.10156, %t.10151, !dbg !11
  %t.10158 = and i1 %t.10157, %t.10152, !dbg !11
  br i1 %t.10158, label %choose.taken.10159, label %choose.missed.10160, !dbg !11
choose.taken.10159:
  %t.10162 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10163 = zext i32 %t.10162 to i64, !dbg !11
  %t.10164 = mul i64 %t.10163, 128, !dbg !11
  %t.10165 = add i64 %t.10164, 104, !dbg !11
  %t.10166 = icmp ult i64 %t.10165, %out_n0, !dbg !11
  %t.10167 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10168 = zext i32 %t.10167 to i64, !dbg !11
  %t.10169 = mul i64 %t.10168, 128, !dbg !11
  %t.10170 = add i64 %t.10169, %t.733, !dbg !11
  %t.10171 = icmp ult i64 %t.10170, %out_n1, !dbg !11
  %t.10172 = mul i64 %t.10165, %out_s0, !dbg !11
  %t.10173 = add i64 %out_off, %t.10172, !dbg !11
  %t.10174 = mul i64 %t.10170, %out_s1, !dbg !11
  %t.10175 = add i64 %t.10173, %t.10174, !dbg !11
  %t.10176 = mul i64 %t.10175, 4, !dbg !11
  %t.10177 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10176, !dbg !11
  %t.10178 = bitcast i8 addrspace(1)* %t.10177 to float addrspace(1)*, !dbg !11
  %t.10179 = load <64 x float>, <64 x float>* %acc.simd.53.slot, !dbg !11
  %t.10180 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10181 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10179, float addrspace(1)* %t.10178, <2 x i64> %t.10180, <2 x i64> %t.10181, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.10161, !dbg !11
choose.missed.10160:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10182 = load <64 x float>, <64 x float>* %acc.simd.53.slot, !dbg !11
  %t.10183 = mul i64 %t.713, 32, !dbg !11
  %t.10184 = mul i64 0, 4, !dbg !11
  %t.10185 = add i64 %t.10183, %t.10184, !dbg !11
  %t.10186 = lshr i64 %t.10185, 2, !dbg !11
  %t.10187 = and i64 %t.10185, 3, !dbg !11
  %t.10188 = shl i64 %t.10186, 2, !dbg !11
  %t.10189 = add i64 %t.10188, %t.10187, !dbg !11
  %t.10190 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10189, !dbg !11
  %t.10191 = bitcast i8 addrspace(3)* %t.10190 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10182, float addrspace(3)* %t.10191, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10192 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10193 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10194 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10195 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10196 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10197 = mul i32 %t.10193, %t.10195, !dbg !11
  %t.10198 = mul i32 %t.10194, %t.10195, !dbg !11
  %t.10199 = mul i32 %t.10198, %t.10196, !dbg !11
  %t.10200 = add i32 %t.10192, %t.10197, !dbg !11
  %t.10201 = add i32 %t.10200, %t.10199, !dbg !11
  %t.10202 = zext i32 %t.10201 to i64, !dbg !11
  %t.10203 = and i64 %t.10202, 31, !dbg !11
  %t.10204 = lshr i64 %t.10202, 5, !dbg !11
  %t.10205 = add i64 %t.10203, 0, !dbg !11
  %t.10206 = lshr i64 %t.10205, 3, !dbg !11
  %t.10207 = and i64 %t.10205, 7, !dbg !11
  %t.10208 = add i64 %t.713, %t.10206, !dbg !11
  %t.10209 = mul i64 %t.10208, 32, !dbg !11
  %t.10210 = mul i64 %t.10207, 4, !dbg !11
  %t.10211 = add i64 %t.10209, %t.10210, !dbg !11
  %t.10212 = lshr i64 %t.10211, 2, !dbg !11
  %t.10213 = and i64 %t.10211, 3, !dbg !11
  %t.10214 = shl i64 %t.10212, 2, !dbg !11
  %t.10215 = add i64 %t.10214, %t.10213, !dbg !11
  %t.10216 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10215, !dbg !11
  %t.10217 = bitcast i8 addrspace(3)* %t.10216 to float addrspace(3)*, !dbg !11
  %t.10218 = add i64 104, %t.10206, !dbg !11
  %t.10219 = add i64 %t.733, %t.10207, !dbg !11
  %t.10220 = load float, float addrspace(3)* %t.10217, align 4, !dbg !11
  %t.10221 = icmp sle i64 %t.714, %t.10218, !dbg !11
  %t.10222 = icmp slt i64 %t.10218, %t.715, !dbg !11
  %t.10223 = icmp sle i64 %t.716, %t.10219, !dbg !11
  %t.10224 = icmp slt i64 %t.10219, %t.717, !dbg !11
  %t.10225 = and i1 %t.10221, %t.10222, !dbg !11
  %t.10226 = and i1 %t.10225, %t.10223, !dbg !11
  %t.10227 = and i1 %t.10226, %t.10224, !dbg !11
  %t.10228 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10229 = zext i32 %t.10228 to i64, !dbg !11
  %t.10230 = mul i64 %t.10229, 128, !dbg !11
  %t.10231 = add i64 %t.10230, %t.10218, !dbg !11
  %t.10232 = icmp ult i64 %t.10231, %out_n0, !dbg !11
  %t.10233 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10234 = zext i32 %t.10233 to i64, !dbg !11
  %t.10235 = mul i64 %t.10234, 128, !dbg !11
  %t.10236 = add i64 %t.10235, %t.10219, !dbg !11
  %t.10237 = icmp ult i64 %t.10236, %out_n1, !dbg !11
  %t.10238 = and i1 %t.10227, %t.10232, !dbg !11
  %t.10239 = and i1 %t.10238, %t.10237, !dbg !11
  br i1 %t.10239, label %guard.taken.10240, label %guard.skip.10241, !dbg !11
guard.taken.10240:
  %t.10242 = mul i64 %t.10231, %out_s0, !dbg !11
  %t.10243 = add i64 %out_off, %t.10242, !dbg !11
  %t.10244 = mul i64 %t.10236, %out_s1, !dbg !11
  %t.10245 = add i64 %t.10243, %t.10244, !dbg !11
  %t.10246 = mul i64 %t.10245, 4, !dbg !11
  %t.10247 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10246, !dbg !11
  %t.10248 = bitcast i8 addrspace(1)* %t.10247 to float addrspace(1)*, !dbg !11
  store float %t.10220, float addrspace(1)* %t.10248, align 4, !dbg !11
  br label %guard.skip.10241, !dbg !11
guard.skip.10241:
  %t.10249 = add i64 %t.10203, 32, !dbg !11
  %t.10250 = lshr i64 %t.10249, 3, !dbg !11
  %t.10251 = and i64 %t.10249, 7, !dbg !11
  %t.10252 = add i64 %t.713, %t.10250, !dbg !11
  %t.10253 = mul i64 %t.10252, 32, !dbg !11
  %t.10254 = mul i64 %t.10251, 4, !dbg !11
  %t.10255 = add i64 %t.10253, %t.10254, !dbg !11
  %t.10256 = lshr i64 %t.10255, 2, !dbg !11
  %t.10257 = and i64 %t.10255, 3, !dbg !11
  %t.10258 = shl i64 %t.10256, 2, !dbg !11
  %t.10259 = add i64 %t.10258, %t.10257, !dbg !11
  %t.10260 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10259, !dbg !11
  %t.10261 = bitcast i8 addrspace(3)* %t.10260 to float addrspace(3)*, !dbg !11
  %t.10262 = add i64 104, %t.10250, !dbg !11
  %t.10263 = add i64 %t.733, %t.10251, !dbg !11
  %t.10264 = load float, float addrspace(3)* %t.10261, align 4, !dbg !11
  %t.10265 = icmp sle i64 %t.714, %t.10262, !dbg !11
  %t.10266 = icmp slt i64 %t.10262, %t.715, !dbg !11
  %t.10267 = icmp sle i64 %t.716, %t.10263, !dbg !11
  %t.10268 = icmp slt i64 %t.10263, %t.717, !dbg !11
  %t.10269 = and i1 %t.10265, %t.10266, !dbg !11
  %t.10270 = and i1 %t.10269, %t.10267, !dbg !11
  %t.10271 = and i1 %t.10270, %t.10268, !dbg !11
  %t.10272 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10273 = zext i32 %t.10272 to i64, !dbg !11
  %t.10274 = mul i64 %t.10273, 128, !dbg !11
  %t.10275 = add i64 %t.10274, %t.10262, !dbg !11
  %t.10276 = icmp ult i64 %t.10275, %out_n0, !dbg !11
  %t.10277 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10278 = zext i32 %t.10277 to i64, !dbg !11
  %t.10279 = mul i64 %t.10278, 128, !dbg !11
  %t.10280 = add i64 %t.10279, %t.10263, !dbg !11
  %t.10281 = icmp ult i64 %t.10280, %out_n1, !dbg !11
  %t.10282 = and i1 %t.10271, %t.10276, !dbg !11
  %t.10283 = and i1 %t.10282, %t.10281, !dbg !11
  br i1 %t.10283, label %guard.taken.10284, label %guard.skip.10285, !dbg !11
guard.taken.10284:
  %t.10286 = mul i64 %t.10275, %out_s0, !dbg !11
  %t.10287 = add i64 %out_off, %t.10286, !dbg !11
  %t.10288 = mul i64 %t.10280, %out_s1, !dbg !11
  %t.10289 = add i64 %t.10287, %t.10288, !dbg !11
  %t.10290 = mul i64 %t.10289, 4, !dbg !11
  %t.10291 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10290, !dbg !11
  %t.10292 = bitcast i8 addrspace(1)* %t.10291 to float addrspace(1)*, !dbg !11
  store float %t.10264, float addrspace(1)* %t.10292, align 4, !dbg !11
  br label %guard.skip.10285, !dbg !11
guard.skip.10285:
  br label %choose.end.10161, !dbg !11
choose.end.10161:
  %t.10293 = add i64 96, 7, !dbg !11
  %t.10294 = add i64 %t.734, 7, !dbg !11
  %t.10295 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10296 = zext i32 %t.10295 to i64, !dbg !11
  %t.10297 = mul i64 %t.10296, 128, !dbg !11
  %t.10298 = add i64 %t.10297, 96, !dbg !11
  %t.10299 = icmp ult i64 %t.10298, %out_n0, !dbg !11
  %t.10300 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10301 = zext i32 %t.10300 to i64, !dbg !11
  %t.10302 = mul i64 %t.10301, 128, !dbg !11
  %t.10303 = add i64 %t.10302, %t.734, !dbg !11
  %t.10304 = icmp ult i64 %t.10303, %out_n1, !dbg !11
  %t.10305 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10306 = zext i32 %t.10305 to i64, !dbg !11
  %t.10307 = mul i64 %t.10306, 128, !dbg !11
  %t.10308 = add i64 %t.10307, %t.10293, !dbg !11
  %t.10309 = icmp ult i64 %t.10308, %out_n0, !dbg !11
  %t.10310 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10311 = zext i32 %t.10310 to i64, !dbg !11
  %t.10312 = mul i64 %t.10311, 128, !dbg !11
  %t.10313 = add i64 %t.10312, %t.10294, !dbg !11
  %t.10314 = icmp ult i64 %t.10313, %out_n1, !dbg !11
  %t.10315 = icmp sle i64 %t.714, 96, !dbg !11
  %t.10316 = icmp slt i64 96, %t.715, !dbg !11
  %t.10317 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.10318 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.10319 = and i1 %t.10315, %t.10316, !dbg !11
  %t.10320 = and i1 %t.10319, %t.10317, !dbg !11
  %t.10321 = and i1 %t.10320, %t.10318, !dbg !11
  %t.10322 = icmp sle i64 %t.714, %t.10293, !dbg !11
  %t.10323 = icmp slt i64 %t.10293, %t.715, !dbg !11
  %t.10324 = icmp sle i64 %t.716, %t.10294, !dbg !11
  %t.10325 = icmp slt i64 %t.10294, %t.717, !dbg !11
  %t.10326 = and i1 %t.10322, %t.10323, !dbg !11
  %t.10327 = and i1 %t.10326, %t.10324, !dbg !11
  %t.10328 = and i1 %t.10327, %t.10325, !dbg !11
  %t.10329 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.10330 = and i1 %t.10299, %t.10304, !dbg !11
  %t.10331 = and i1 %t.10330, %t.10309, !dbg !11
  %t.10332 = and i1 %t.10331, %t.10314, !dbg !11
  %t.10333 = and i1 %t.10332, %t.10321, !dbg !11
  %t.10334 = and i1 %t.10333, %t.10328, !dbg !11
  %t.10335 = and i1 %t.10334, %t.10329, !dbg !11
  br i1 %t.10335, label %choose.taken.10336, label %choose.missed.10337, !dbg !11
choose.taken.10336:
  %t.10339 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10340 = zext i32 %t.10339 to i64, !dbg !11
  %t.10341 = mul i64 %t.10340, 128, !dbg !11
  %t.10342 = add i64 %t.10341, 96, !dbg !11
  %t.10343 = icmp ult i64 %t.10342, %out_n0, !dbg !11
  %t.10344 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10345 = zext i32 %t.10344 to i64, !dbg !11
  %t.10346 = mul i64 %t.10345, 128, !dbg !11
  %t.10347 = add i64 %t.10346, %t.734, !dbg !11
  %t.10348 = icmp ult i64 %t.10347, %out_n1, !dbg !11
  %t.10349 = mul i64 %t.10342, %out_s0, !dbg !11
  %t.10350 = add i64 %out_off, %t.10349, !dbg !11
  %t.10351 = mul i64 %t.10347, %out_s1, !dbg !11
  %t.10352 = add i64 %t.10350, %t.10351, !dbg !11
  %t.10353 = mul i64 %t.10352, 4, !dbg !11
  %t.10354 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10353, !dbg !11
  %t.10355 = bitcast i8 addrspace(1)* %t.10354 to float addrspace(1)*, !dbg !11
  %t.10356 = load <64 x float>, <64 x float>* %acc.simd.54.slot, !dbg !11
  %t.10357 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10358 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10356, float addrspace(1)* %t.10355, <2 x i64> %t.10357, <2 x i64> %t.10358, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.10338, !dbg !11
choose.missed.10337:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10359 = load <64 x float>, <64 x float>* %acc.simd.54.slot, !dbg !11
  %t.10360 = mul i64 %t.713, 32, !dbg !11
  %t.10361 = mul i64 0, 4, !dbg !11
  %t.10362 = add i64 %t.10360, %t.10361, !dbg !11
  %t.10363 = lshr i64 %t.10362, 2, !dbg !11
  %t.10364 = and i64 %t.10362, 3, !dbg !11
  %t.10365 = shl i64 %t.10363, 2, !dbg !11
  %t.10366 = add i64 %t.10365, %t.10364, !dbg !11
  %t.10367 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10366, !dbg !11
  %t.10368 = bitcast i8 addrspace(3)* %t.10367 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10359, float addrspace(3)* %t.10368, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10369 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10370 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10371 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10372 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10373 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10374 = mul i32 %t.10370, %t.10372, !dbg !11
  %t.10375 = mul i32 %t.10371, %t.10372, !dbg !11
  %t.10376 = mul i32 %t.10375, %t.10373, !dbg !11
  %t.10377 = add i32 %t.10369, %t.10374, !dbg !11
  %t.10378 = add i32 %t.10377, %t.10376, !dbg !11
  %t.10379 = zext i32 %t.10378 to i64, !dbg !11
  %t.10380 = and i64 %t.10379, 31, !dbg !11
  %t.10381 = lshr i64 %t.10379, 5, !dbg !11
  %t.10382 = add i64 %t.10380, 0, !dbg !11
  %t.10383 = lshr i64 %t.10382, 3, !dbg !11
  %t.10384 = and i64 %t.10382, 7, !dbg !11
  %t.10385 = add i64 %t.713, %t.10383, !dbg !11
  %t.10386 = mul i64 %t.10385, 32, !dbg !11
  %t.10387 = mul i64 %t.10384, 4, !dbg !11
  %t.10388 = add i64 %t.10386, %t.10387, !dbg !11
  %t.10389 = lshr i64 %t.10388, 2, !dbg !11
  %t.10390 = and i64 %t.10388, 3, !dbg !11
  %t.10391 = shl i64 %t.10389, 2, !dbg !11
  %t.10392 = add i64 %t.10391, %t.10390, !dbg !11
  %t.10393 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10392, !dbg !11
  %t.10394 = bitcast i8 addrspace(3)* %t.10393 to float addrspace(3)*, !dbg !11
  %t.10395 = add i64 96, %t.10383, !dbg !11
  %t.10396 = add i64 %t.734, %t.10384, !dbg !11
  %t.10397 = load float, float addrspace(3)* %t.10394, align 4, !dbg !11
  %t.10398 = icmp sle i64 %t.714, %t.10395, !dbg !11
  %t.10399 = icmp slt i64 %t.10395, %t.715, !dbg !11
  %t.10400 = icmp sle i64 %t.716, %t.10396, !dbg !11
  %t.10401 = icmp slt i64 %t.10396, %t.717, !dbg !11
  %t.10402 = and i1 %t.10398, %t.10399, !dbg !11
  %t.10403 = and i1 %t.10402, %t.10400, !dbg !11
  %t.10404 = and i1 %t.10403, %t.10401, !dbg !11
  %t.10405 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10406 = zext i32 %t.10405 to i64, !dbg !11
  %t.10407 = mul i64 %t.10406, 128, !dbg !11
  %t.10408 = add i64 %t.10407, %t.10395, !dbg !11
  %t.10409 = icmp ult i64 %t.10408, %out_n0, !dbg !11
  %t.10410 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10411 = zext i32 %t.10410 to i64, !dbg !11
  %t.10412 = mul i64 %t.10411, 128, !dbg !11
  %t.10413 = add i64 %t.10412, %t.10396, !dbg !11
  %t.10414 = icmp ult i64 %t.10413, %out_n1, !dbg !11
  %t.10415 = and i1 %t.10404, %t.10409, !dbg !11
  %t.10416 = and i1 %t.10415, %t.10414, !dbg !11
  br i1 %t.10416, label %guard.taken.10417, label %guard.skip.10418, !dbg !11
guard.taken.10417:
  %t.10419 = mul i64 %t.10408, %out_s0, !dbg !11
  %t.10420 = add i64 %out_off, %t.10419, !dbg !11
  %t.10421 = mul i64 %t.10413, %out_s1, !dbg !11
  %t.10422 = add i64 %t.10420, %t.10421, !dbg !11
  %t.10423 = mul i64 %t.10422, 4, !dbg !11
  %t.10424 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10423, !dbg !11
  %t.10425 = bitcast i8 addrspace(1)* %t.10424 to float addrspace(1)*, !dbg !11
  store float %t.10397, float addrspace(1)* %t.10425, align 4, !dbg !11
  br label %guard.skip.10418, !dbg !11
guard.skip.10418:
  %t.10426 = add i64 %t.10380, 32, !dbg !11
  %t.10427 = lshr i64 %t.10426, 3, !dbg !11
  %t.10428 = and i64 %t.10426, 7, !dbg !11
  %t.10429 = add i64 %t.713, %t.10427, !dbg !11
  %t.10430 = mul i64 %t.10429, 32, !dbg !11
  %t.10431 = mul i64 %t.10428, 4, !dbg !11
  %t.10432 = add i64 %t.10430, %t.10431, !dbg !11
  %t.10433 = lshr i64 %t.10432, 2, !dbg !11
  %t.10434 = and i64 %t.10432, 3, !dbg !11
  %t.10435 = shl i64 %t.10433, 2, !dbg !11
  %t.10436 = add i64 %t.10435, %t.10434, !dbg !11
  %t.10437 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10436, !dbg !11
  %t.10438 = bitcast i8 addrspace(3)* %t.10437 to float addrspace(3)*, !dbg !11
  %t.10439 = add i64 96, %t.10427, !dbg !11
  %t.10440 = add i64 %t.734, %t.10428, !dbg !11
  %t.10441 = load float, float addrspace(3)* %t.10438, align 4, !dbg !11
  %t.10442 = icmp sle i64 %t.714, %t.10439, !dbg !11
  %t.10443 = icmp slt i64 %t.10439, %t.715, !dbg !11
  %t.10444 = icmp sle i64 %t.716, %t.10440, !dbg !11
  %t.10445 = icmp slt i64 %t.10440, %t.717, !dbg !11
  %t.10446 = and i1 %t.10442, %t.10443, !dbg !11
  %t.10447 = and i1 %t.10446, %t.10444, !dbg !11
  %t.10448 = and i1 %t.10447, %t.10445, !dbg !11
  %t.10449 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10450 = zext i32 %t.10449 to i64, !dbg !11
  %t.10451 = mul i64 %t.10450, 128, !dbg !11
  %t.10452 = add i64 %t.10451, %t.10439, !dbg !11
  %t.10453 = icmp ult i64 %t.10452, %out_n0, !dbg !11
  %t.10454 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10455 = zext i32 %t.10454 to i64, !dbg !11
  %t.10456 = mul i64 %t.10455, 128, !dbg !11
  %t.10457 = add i64 %t.10456, %t.10440, !dbg !11
  %t.10458 = icmp ult i64 %t.10457, %out_n1, !dbg !11
  %t.10459 = and i1 %t.10448, %t.10453, !dbg !11
  %t.10460 = and i1 %t.10459, %t.10458, !dbg !11
  br i1 %t.10460, label %guard.taken.10461, label %guard.skip.10462, !dbg !11
guard.taken.10461:
  %t.10463 = mul i64 %t.10452, %out_s0, !dbg !11
  %t.10464 = add i64 %out_off, %t.10463, !dbg !11
  %t.10465 = mul i64 %t.10457, %out_s1, !dbg !11
  %t.10466 = add i64 %t.10464, %t.10465, !dbg !11
  %t.10467 = mul i64 %t.10466, 4, !dbg !11
  %t.10468 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10467, !dbg !11
  %t.10469 = bitcast i8 addrspace(1)* %t.10468 to float addrspace(1)*, !dbg !11
  store float %t.10441, float addrspace(1)* %t.10469, align 4, !dbg !11
  br label %guard.skip.10462, !dbg !11
guard.skip.10462:
  br label %choose.end.10338, !dbg !11
choose.end.10338:
  %t.10470 = add i64 104, 7, !dbg !11
  %t.10471 = add i64 %t.734, 7, !dbg !11
  %t.10472 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10473 = zext i32 %t.10472 to i64, !dbg !11
  %t.10474 = mul i64 %t.10473, 128, !dbg !11
  %t.10475 = add i64 %t.10474, 104, !dbg !11
  %t.10476 = icmp ult i64 %t.10475, %out_n0, !dbg !11
  %t.10477 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10478 = zext i32 %t.10477 to i64, !dbg !11
  %t.10479 = mul i64 %t.10478, 128, !dbg !11
  %t.10480 = add i64 %t.10479, %t.734, !dbg !11
  %t.10481 = icmp ult i64 %t.10480, %out_n1, !dbg !11
  %t.10482 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10483 = zext i32 %t.10482 to i64, !dbg !11
  %t.10484 = mul i64 %t.10483, 128, !dbg !11
  %t.10485 = add i64 %t.10484, %t.10470, !dbg !11
  %t.10486 = icmp ult i64 %t.10485, %out_n0, !dbg !11
  %t.10487 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10488 = zext i32 %t.10487 to i64, !dbg !11
  %t.10489 = mul i64 %t.10488, 128, !dbg !11
  %t.10490 = add i64 %t.10489, %t.10471, !dbg !11
  %t.10491 = icmp ult i64 %t.10490, %out_n1, !dbg !11
  %t.10492 = icmp sle i64 %t.714, 104, !dbg !11
  %t.10493 = icmp slt i64 104, %t.715, !dbg !11
  %t.10494 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.10495 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.10496 = and i1 %t.10492, %t.10493, !dbg !11
  %t.10497 = and i1 %t.10496, %t.10494, !dbg !11
  %t.10498 = and i1 %t.10497, %t.10495, !dbg !11
  %t.10499 = icmp sle i64 %t.714, %t.10470, !dbg !11
  %t.10500 = icmp slt i64 %t.10470, %t.715, !dbg !11
  %t.10501 = icmp sle i64 %t.716, %t.10471, !dbg !11
  %t.10502 = icmp slt i64 %t.10471, %t.717, !dbg !11
  %t.10503 = and i1 %t.10499, %t.10500, !dbg !11
  %t.10504 = and i1 %t.10503, %t.10501, !dbg !11
  %t.10505 = and i1 %t.10504, %t.10502, !dbg !11
  %t.10506 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.10507 = and i1 %t.10476, %t.10481, !dbg !11
  %t.10508 = and i1 %t.10507, %t.10486, !dbg !11
  %t.10509 = and i1 %t.10508, %t.10491, !dbg !11
  %t.10510 = and i1 %t.10509, %t.10498, !dbg !11
  %t.10511 = and i1 %t.10510, %t.10505, !dbg !11
  %t.10512 = and i1 %t.10511, %t.10506, !dbg !11
  br i1 %t.10512, label %choose.taken.10513, label %choose.missed.10514, !dbg !11
choose.taken.10513:
  %t.10516 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10517 = zext i32 %t.10516 to i64, !dbg !11
  %t.10518 = mul i64 %t.10517, 128, !dbg !11
  %t.10519 = add i64 %t.10518, 104, !dbg !11
  %t.10520 = icmp ult i64 %t.10519, %out_n0, !dbg !11
  %t.10521 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10522 = zext i32 %t.10521 to i64, !dbg !11
  %t.10523 = mul i64 %t.10522, 128, !dbg !11
  %t.10524 = add i64 %t.10523, %t.734, !dbg !11
  %t.10525 = icmp ult i64 %t.10524, %out_n1, !dbg !11
  %t.10526 = mul i64 %t.10519, %out_s0, !dbg !11
  %t.10527 = add i64 %out_off, %t.10526, !dbg !11
  %t.10528 = mul i64 %t.10524, %out_s1, !dbg !11
  %t.10529 = add i64 %t.10527, %t.10528, !dbg !11
  %t.10530 = mul i64 %t.10529, 4, !dbg !11
  %t.10531 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10530, !dbg !11
  %t.10532 = bitcast i8 addrspace(1)* %t.10531 to float addrspace(1)*, !dbg !11
  %t.10533 = load <64 x float>, <64 x float>* %acc.simd.55.slot, !dbg !11
  %t.10534 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10535 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10533, float addrspace(1)* %t.10532, <2 x i64> %t.10534, <2 x i64> %t.10535, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.10515, !dbg !11
choose.missed.10514:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10536 = load <64 x float>, <64 x float>* %acc.simd.55.slot, !dbg !11
  %t.10537 = mul i64 %t.713, 32, !dbg !11
  %t.10538 = mul i64 0, 4, !dbg !11
  %t.10539 = add i64 %t.10537, %t.10538, !dbg !11
  %t.10540 = lshr i64 %t.10539, 2, !dbg !11
  %t.10541 = and i64 %t.10539, 3, !dbg !11
  %t.10542 = shl i64 %t.10540, 2, !dbg !11
  %t.10543 = add i64 %t.10542, %t.10541, !dbg !11
  %t.10544 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10543, !dbg !11
  %t.10545 = bitcast i8 addrspace(3)* %t.10544 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10536, float addrspace(3)* %t.10545, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10546 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10547 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10548 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10549 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10550 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10551 = mul i32 %t.10547, %t.10549, !dbg !11
  %t.10552 = mul i32 %t.10548, %t.10549, !dbg !11
  %t.10553 = mul i32 %t.10552, %t.10550, !dbg !11
  %t.10554 = add i32 %t.10546, %t.10551, !dbg !11
  %t.10555 = add i32 %t.10554, %t.10553, !dbg !11
  %t.10556 = zext i32 %t.10555 to i64, !dbg !11
  %t.10557 = and i64 %t.10556, 31, !dbg !11
  %t.10558 = lshr i64 %t.10556, 5, !dbg !11
  %t.10559 = add i64 %t.10557, 0, !dbg !11
  %t.10560 = lshr i64 %t.10559, 3, !dbg !11
  %t.10561 = and i64 %t.10559, 7, !dbg !11
  %t.10562 = add i64 %t.713, %t.10560, !dbg !11
  %t.10563 = mul i64 %t.10562, 32, !dbg !11
  %t.10564 = mul i64 %t.10561, 4, !dbg !11
  %t.10565 = add i64 %t.10563, %t.10564, !dbg !11
  %t.10566 = lshr i64 %t.10565, 2, !dbg !11
  %t.10567 = and i64 %t.10565, 3, !dbg !11
  %t.10568 = shl i64 %t.10566, 2, !dbg !11
  %t.10569 = add i64 %t.10568, %t.10567, !dbg !11
  %t.10570 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10569, !dbg !11
  %t.10571 = bitcast i8 addrspace(3)* %t.10570 to float addrspace(3)*, !dbg !11
  %t.10572 = add i64 104, %t.10560, !dbg !11
  %t.10573 = add i64 %t.734, %t.10561, !dbg !11
  %t.10574 = load float, float addrspace(3)* %t.10571, align 4, !dbg !11
  %t.10575 = icmp sle i64 %t.714, %t.10572, !dbg !11
  %t.10576 = icmp slt i64 %t.10572, %t.715, !dbg !11
  %t.10577 = icmp sle i64 %t.716, %t.10573, !dbg !11
  %t.10578 = icmp slt i64 %t.10573, %t.717, !dbg !11
  %t.10579 = and i1 %t.10575, %t.10576, !dbg !11
  %t.10580 = and i1 %t.10579, %t.10577, !dbg !11
  %t.10581 = and i1 %t.10580, %t.10578, !dbg !11
  %t.10582 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10583 = zext i32 %t.10582 to i64, !dbg !11
  %t.10584 = mul i64 %t.10583, 128, !dbg !11
  %t.10585 = add i64 %t.10584, %t.10572, !dbg !11
  %t.10586 = icmp ult i64 %t.10585, %out_n0, !dbg !11
  %t.10587 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10588 = zext i32 %t.10587 to i64, !dbg !11
  %t.10589 = mul i64 %t.10588, 128, !dbg !11
  %t.10590 = add i64 %t.10589, %t.10573, !dbg !11
  %t.10591 = icmp ult i64 %t.10590, %out_n1, !dbg !11
  %t.10592 = and i1 %t.10581, %t.10586, !dbg !11
  %t.10593 = and i1 %t.10592, %t.10591, !dbg !11
  br i1 %t.10593, label %guard.taken.10594, label %guard.skip.10595, !dbg !11
guard.taken.10594:
  %t.10596 = mul i64 %t.10585, %out_s0, !dbg !11
  %t.10597 = add i64 %out_off, %t.10596, !dbg !11
  %t.10598 = mul i64 %t.10590, %out_s1, !dbg !11
  %t.10599 = add i64 %t.10597, %t.10598, !dbg !11
  %t.10600 = mul i64 %t.10599, 4, !dbg !11
  %t.10601 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10600, !dbg !11
  %t.10602 = bitcast i8 addrspace(1)* %t.10601 to float addrspace(1)*, !dbg !11
  store float %t.10574, float addrspace(1)* %t.10602, align 4, !dbg !11
  br label %guard.skip.10595, !dbg !11
guard.skip.10595:
  %t.10603 = add i64 %t.10557, 32, !dbg !11
  %t.10604 = lshr i64 %t.10603, 3, !dbg !11
  %t.10605 = and i64 %t.10603, 7, !dbg !11
  %t.10606 = add i64 %t.713, %t.10604, !dbg !11
  %t.10607 = mul i64 %t.10606, 32, !dbg !11
  %t.10608 = mul i64 %t.10605, 4, !dbg !11
  %t.10609 = add i64 %t.10607, %t.10608, !dbg !11
  %t.10610 = lshr i64 %t.10609, 2, !dbg !11
  %t.10611 = and i64 %t.10609, 3, !dbg !11
  %t.10612 = shl i64 %t.10610, 2, !dbg !11
  %t.10613 = add i64 %t.10612, %t.10611, !dbg !11
  %t.10614 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10613, !dbg !11
  %t.10615 = bitcast i8 addrspace(3)* %t.10614 to float addrspace(3)*, !dbg !11
  %t.10616 = add i64 104, %t.10604, !dbg !11
  %t.10617 = add i64 %t.734, %t.10605, !dbg !11
  %t.10618 = load float, float addrspace(3)* %t.10615, align 4, !dbg !11
  %t.10619 = icmp sle i64 %t.714, %t.10616, !dbg !11
  %t.10620 = icmp slt i64 %t.10616, %t.715, !dbg !11
  %t.10621 = icmp sle i64 %t.716, %t.10617, !dbg !11
  %t.10622 = icmp slt i64 %t.10617, %t.717, !dbg !11
  %t.10623 = and i1 %t.10619, %t.10620, !dbg !11
  %t.10624 = and i1 %t.10623, %t.10621, !dbg !11
  %t.10625 = and i1 %t.10624, %t.10622, !dbg !11
  %t.10626 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10627 = zext i32 %t.10626 to i64, !dbg !11
  %t.10628 = mul i64 %t.10627, 128, !dbg !11
  %t.10629 = add i64 %t.10628, %t.10616, !dbg !11
  %t.10630 = icmp ult i64 %t.10629, %out_n0, !dbg !11
  %t.10631 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10632 = zext i32 %t.10631 to i64, !dbg !11
  %t.10633 = mul i64 %t.10632, 128, !dbg !11
  %t.10634 = add i64 %t.10633, %t.10617, !dbg !11
  %t.10635 = icmp ult i64 %t.10634, %out_n1, !dbg !11
  %t.10636 = and i1 %t.10625, %t.10630, !dbg !11
  %t.10637 = and i1 %t.10636, %t.10635, !dbg !11
  br i1 %t.10637, label %guard.taken.10638, label %guard.skip.10639, !dbg !11
guard.taken.10638:
  %t.10640 = mul i64 %t.10629, %out_s0, !dbg !11
  %t.10641 = add i64 %out_off, %t.10640, !dbg !11
  %t.10642 = mul i64 %t.10634, %out_s1, !dbg !11
  %t.10643 = add i64 %t.10641, %t.10642, !dbg !11
  %t.10644 = mul i64 %t.10643, 4, !dbg !11
  %t.10645 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10644, !dbg !11
  %t.10646 = bitcast i8 addrspace(1)* %t.10645 to float addrspace(1)*, !dbg !11
  store float %t.10618, float addrspace(1)* %t.10646, align 4, !dbg !11
  br label %guard.skip.10639, !dbg !11
guard.skip.10639:
  br label %choose.end.10515, !dbg !11
choose.end.10515:
  %t.10647 = add i64 112, 7, !dbg !11
  %t.10648 = add i64 %t.731, 7, !dbg !11
  %t.10649 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10650 = zext i32 %t.10649 to i64, !dbg !11
  %t.10651 = mul i64 %t.10650, 128, !dbg !11
  %t.10652 = add i64 %t.10651, 112, !dbg !11
  %t.10653 = icmp ult i64 %t.10652, %out_n0, !dbg !11
  %t.10654 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10655 = zext i32 %t.10654 to i64, !dbg !11
  %t.10656 = mul i64 %t.10655, 128, !dbg !11
  %t.10657 = add i64 %t.10656, %t.731, !dbg !11
  %t.10658 = icmp ult i64 %t.10657, %out_n1, !dbg !11
  %t.10659 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10660 = zext i32 %t.10659 to i64, !dbg !11
  %t.10661 = mul i64 %t.10660, 128, !dbg !11
  %t.10662 = add i64 %t.10661, %t.10647, !dbg !11
  %t.10663 = icmp ult i64 %t.10662, %out_n0, !dbg !11
  %t.10664 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10665 = zext i32 %t.10664 to i64, !dbg !11
  %t.10666 = mul i64 %t.10665, 128, !dbg !11
  %t.10667 = add i64 %t.10666, %t.10648, !dbg !11
  %t.10668 = icmp ult i64 %t.10667, %out_n1, !dbg !11
  %t.10669 = icmp sle i64 %t.714, 112, !dbg !11
  %t.10670 = icmp slt i64 112, %t.715, !dbg !11
  %t.10671 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.10672 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.10673 = and i1 %t.10669, %t.10670, !dbg !11
  %t.10674 = and i1 %t.10673, %t.10671, !dbg !11
  %t.10675 = and i1 %t.10674, %t.10672, !dbg !11
  %t.10676 = icmp sle i64 %t.714, %t.10647, !dbg !11
  %t.10677 = icmp slt i64 %t.10647, %t.715, !dbg !11
  %t.10678 = icmp sle i64 %t.716, %t.10648, !dbg !11
  %t.10679 = icmp slt i64 %t.10648, %t.717, !dbg !11
  %t.10680 = and i1 %t.10676, %t.10677, !dbg !11
  %t.10681 = and i1 %t.10680, %t.10678, !dbg !11
  %t.10682 = and i1 %t.10681, %t.10679, !dbg !11
  %t.10683 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.10684 = and i1 %t.10653, %t.10658, !dbg !11
  %t.10685 = and i1 %t.10684, %t.10663, !dbg !11
  %t.10686 = and i1 %t.10685, %t.10668, !dbg !11
  %t.10687 = and i1 %t.10686, %t.10675, !dbg !11
  %t.10688 = and i1 %t.10687, %t.10682, !dbg !11
  %t.10689 = and i1 %t.10688, %t.10683, !dbg !11
  br i1 %t.10689, label %choose.taken.10690, label %choose.missed.10691, !dbg !11
choose.taken.10690:
  %t.10693 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10694 = zext i32 %t.10693 to i64, !dbg !11
  %t.10695 = mul i64 %t.10694, 128, !dbg !11
  %t.10696 = add i64 %t.10695, 112, !dbg !11
  %t.10697 = icmp ult i64 %t.10696, %out_n0, !dbg !11
  %t.10698 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10699 = zext i32 %t.10698 to i64, !dbg !11
  %t.10700 = mul i64 %t.10699, 128, !dbg !11
  %t.10701 = add i64 %t.10700, %t.731, !dbg !11
  %t.10702 = icmp ult i64 %t.10701, %out_n1, !dbg !11
  %t.10703 = mul i64 %t.10696, %out_s0, !dbg !11
  %t.10704 = add i64 %out_off, %t.10703, !dbg !11
  %t.10705 = mul i64 %t.10701, %out_s1, !dbg !11
  %t.10706 = add i64 %t.10704, %t.10705, !dbg !11
  %t.10707 = mul i64 %t.10706, 4, !dbg !11
  %t.10708 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10707, !dbg !11
  %t.10709 = bitcast i8 addrspace(1)* %t.10708 to float addrspace(1)*, !dbg !11
  %t.10710 = load <64 x float>, <64 x float>* %acc.simd.56.slot, !dbg !11
  %t.10711 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10712 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10710, float addrspace(1)* %t.10709, <2 x i64> %t.10711, <2 x i64> %t.10712, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.10692, !dbg !11
choose.missed.10691:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10713 = load <64 x float>, <64 x float>* %acc.simd.56.slot, !dbg !11
  %t.10714 = mul i64 %t.713, 32, !dbg !11
  %t.10715 = mul i64 0, 4, !dbg !11
  %t.10716 = add i64 %t.10714, %t.10715, !dbg !11
  %t.10717 = lshr i64 %t.10716, 2, !dbg !11
  %t.10718 = and i64 %t.10716, 3, !dbg !11
  %t.10719 = shl i64 %t.10717, 2, !dbg !11
  %t.10720 = add i64 %t.10719, %t.10718, !dbg !11
  %t.10721 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10720, !dbg !11
  %t.10722 = bitcast i8 addrspace(3)* %t.10721 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10713, float addrspace(3)* %t.10722, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10723 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10724 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10725 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10726 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10727 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10728 = mul i32 %t.10724, %t.10726, !dbg !11
  %t.10729 = mul i32 %t.10725, %t.10726, !dbg !11
  %t.10730 = mul i32 %t.10729, %t.10727, !dbg !11
  %t.10731 = add i32 %t.10723, %t.10728, !dbg !11
  %t.10732 = add i32 %t.10731, %t.10730, !dbg !11
  %t.10733 = zext i32 %t.10732 to i64, !dbg !11
  %t.10734 = and i64 %t.10733, 31, !dbg !11
  %t.10735 = lshr i64 %t.10733, 5, !dbg !11
  %t.10736 = add i64 %t.10734, 0, !dbg !11
  %t.10737 = lshr i64 %t.10736, 3, !dbg !11
  %t.10738 = and i64 %t.10736, 7, !dbg !11
  %t.10739 = add i64 %t.713, %t.10737, !dbg !11
  %t.10740 = mul i64 %t.10739, 32, !dbg !11
  %t.10741 = mul i64 %t.10738, 4, !dbg !11
  %t.10742 = add i64 %t.10740, %t.10741, !dbg !11
  %t.10743 = lshr i64 %t.10742, 2, !dbg !11
  %t.10744 = and i64 %t.10742, 3, !dbg !11
  %t.10745 = shl i64 %t.10743, 2, !dbg !11
  %t.10746 = add i64 %t.10745, %t.10744, !dbg !11
  %t.10747 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10746, !dbg !11
  %t.10748 = bitcast i8 addrspace(3)* %t.10747 to float addrspace(3)*, !dbg !11
  %t.10749 = add i64 112, %t.10737, !dbg !11
  %t.10750 = add i64 %t.731, %t.10738, !dbg !11
  %t.10751 = load float, float addrspace(3)* %t.10748, align 4, !dbg !11
  %t.10752 = icmp sle i64 %t.714, %t.10749, !dbg !11
  %t.10753 = icmp slt i64 %t.10749, %t.715, !dbg !11
  %t.10754 = icmp sle i64 %t.716, %t.10750, !dbg !11
  %t.10755 = icmp slt i64 %t.10750, %t.717, !dbg !11
  %t.10756 = and i1 %t.10752, %t.10753, !dbg !11
  %t.10757 = and i1 %t.10756, %t.10754, !dbg !11
  %t.10758 = and i1 %t.10757, %t.10755, !dbg !11
  %t.10759 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10760 = zext i32 %t.10759 to i64, !dbg !11
  %t.10761 = mul i64 %t.10760, 128, !dbg !11
  %t.10762 = add i64 %t.10761, %t.10749, !dbg !11
  %t.10763 = icmp ult i64 %t.10762, %out_n0, !dbg !11
  %t.10764 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10765 = zext i32 %t.10764 to i64, !dbg !11
  %t.10766 = mul i64 %t.10765, 128, !dbg !11
  %t.10767 = add i64 %t.10766, %t.10750, !dbg !11
  %t.10768 = icmp ult i64 %t.10767, %out_n1, !dbg !11
  %t.10769 = and i1 %t.10758, %t.10763, !dbg !11
  %t.10770 = and i1 %t.10769, %t.10768, !dbg !11
  br i1 %t.10770, label %guard.taken.10771, label %guard.skip.10772, !dbg !11
guard.taken.10771:
  %t.10773 = mul i64 %t.10762, %out_s0, !dbg !11
  %t.10774 = add i64 %out_off, %t.10773, !dbg !11
  %t.10775 = mul i64 %t.10767, %out_s1, !dbg !11
  %t.10776 = add i64 %t.10774, %t.10775, !dbg !11
  %t.10777 = mul i64 %t.10776, 4, !dbg !11
  %t.10778 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10777, !dbg !11
  %t.10779 = bitcast i8 addrspace(1)* %t.10778 to float addrspace(1)*, !dbg !11
  store float %t.10751, float addrspace(1)* %t.10779, align 4, !dbg !11
  br label %guard.skip.10772, !dbg !11
guard.skip.10772:
  %t.10780 = add i64 %t.10734, 32, !dbg !11
  %t.10781 = lshr i64 %t.10780, 3, !dbg !11
  %t.10782 = and i64 %t.10780, 7, !dbg !11
  %t.10783 = add i64 %t.713, %t.10781, !dbg !11
  %t.10784 = mul i64 %t.10783, 32, !dbg !11
  %t.10785 = mul i64 %t.10782, 4, !dbg !11
  %t.10786 = add i64 %t.10784, %t.10785, !dbg !11
  %t.10787 = lshr i64 %t.10786, 2, !dbg !11
  %t.10788 = and i64 %t.10786, 3, !dbg !11
  %t.10789 = shl i64 %t.10787, 2, !dbg !11
  %t.10790 = add i64 %t.10789, %t.10788, !dbg !11
  %t.10791 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10790, !dbg !11
  %t.10792 = bitcast i8 addrspace(3)* %t.10791 to float addrspace(3)*, !dbg !11
  %t.10793 = add i64 112, %t.10781, !dbg !11
  %t.10794 = add i64 %t.731, %t.10782, !dbg !11
  %t.10795 = load float, float addrspace(3)* %t.10792, align 4, !dbg !11
  %t.10796 = icmp sle i64 %t.714, %t.10793, !dbg !11
  %t.10797 = icmp slt i64 %t.10793, %t.715, !dbg !11
  %t.10798 = icmp sle i64 %t.716, %t.10794, !dbg !11
  %t.10799 = icmp slt i64 %t.10794, %t.717, !dbg !11
  %t.10800 = and i1 %t.10796, %t.10797, !dbg !11
  %t.10801 = and i1 %t.10800, %t.10798, !dbg !11
  %t.10802 = and i1 %t.10801, %t.10799, !dbg !11
  %t.10803 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10804 = zext i32 %t.10803 to i64, !dbg !11
  %t.10805 = mul i64 %t.10804, 128, !dbg !11
  %t.10806 = add i64 %t.10805, %t.10793, !dbg !11
  %t.10807 = icmp ult i64 %t.10806, %out_n0, !dbg !11
  %t.10808 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10809 = zext i32 %t.10808 to i64, !dbg !11
  %t.10810 = mul i64 %t.10809, 128, !dbg !11
  %t.10811 = add i64 %t.10810, %t.10794, !dbg !11
  %t.10812 = icmp ult i64 %t.10811, %out_n1, !dbg !11
  %t.10813 = and i1 %t.10802, %t.10807, !dbg !11
  %t.10814 = and i1 %t.10813, %t.10812, !dbg !11
  br i1 %t.10814, label %guard.taken.10815, label %guard.skip.10816, !dbg !11
guard.taken.10815:
  %t.10817 = mul i64 %t.10806, %out_s0, !dbg !11
  %t.10818 = add i64 %out_off, %t.10817, !dbg !11
  %t.10819 = mul i64 %t.10811, %out_s1, !dbg !11
  %t.10820 = add i64 %t.10818, %t.10819, !dbg !11
  %t.10821 = mul i64 %t.10820, 4, !dbg !11
  %t.10822 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10821, !dbg !11
  %t.10823 = bitcast i8 addrspace(1)* %t.10822 to float addrspace(1)*, !dbg !11
  store float %t.10795, float addrspace(1)* %t.10823, align 4, !dbg !11
  br label %guard.skip.10816, !dbg !11
guard.skip.10816:
  br label %choose.end.10692, !dbg !11
choose.end.10692:
  %t.10824 = add i64 120, 7, !dbg !11
  %t.10825 = add i64 %t.731, 7, !dbg !11
  %t.10826 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10827 = zext i32 %t.10826 to i64, !dbg !11
  %t.10828 = mul i64 %t.10827, 128, !dbg !11
  %t.10829 = add i64 %t.10828, 120, !dbg !11
  %t.10830 = icmp ult i64 %t.10829, %out_n0, !dbg !11
  %t.10831 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10832 = zext i32 %t.10831 to i64, !dbg !11
  %t.10833 = mul i64 %t.10832, 128, !dbg !11
  %t.10834 = add i64 %t.10833, %t.731, !dbg !11
  %t.10835 = icmp ult i64 %t.10834, %out_n1, !dbg !11
  %t.10836 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10837 = zext i32 %t.10836 to i64, !dbg !11
  %t.10838 = mul i64 %t.10837, 128, !dbg !11
  %t.10839 = add i64 %t.10838, %t.10824, !dbg !11
  %t.10840 = icmp ult i64 %t.10839, %out_n0, !dbg !11
  %t.10841 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10842 = zext i32 %t.10841 to i64, !dbg !11
  %t.10843 = mul i64 %t.10842, 128, !dbg !11
  %t.10844 = add i64 %t.10843, %t.10825, !dbg !11
  %t.10845 = icmp ult i64 %t.10844, %out_n1, !dbg !11
  %t.10846 = icmp sle i64 %t.714, 120, !dbg !11
  %t.10847 = icmp slt i64 120, %t.715, !dbg !11
  %t.10848 = icmp sle i64 %t.716, %t.731, !dbg !11
  %t.10849 = icmp slt i64 %t.731, %t.717, !dbg !11
  %t.10850 = and i1 %t.10846, %t.10847, !dbg !11
  %t.10851 = and i1 %t.10850, %t.10848, !dbg !11
  %t.10852 = and i1 %t.10851, %t.10849, !dbg !11
  %t.10853 = icmp sle i64 %t.714, %t.10824, !dbg !11
  %t.10854 = icmp slt i64 %t.10824, %t.715, !dbg !11
  %t.10855 = icmp sle i64 %t.716, %t.10825, !dbg !11
  %t.10856 = icmp slt i64 %t.10825, %t.717, !dbg !11
  %t.10857 = and i1 %t.10853, %t.10854, !dbg !11
  %t.10858 = and i1 %t.10857, %t.10855, !dbg !11
  %t.10859 = and i1 %t.10858, %t.10856, !dbg !11
  %t.10860 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.10861 = and i1 %t.10830, %t.10835, !dbg !11
  %t.10862 = and i1 %t.10861, %t.10840, !dbg !11
  %t.10863 = and i1 %t.10862, %t.10845, !dbg !11
  %t.10864 = and i1 %t.10863, %t.10852, !dbg !11
  %t.10865 = and i1 %t.10864, %t.10859, !dbg !11
  %t.10866 = and i1 %t.10865, %t.10860, !dbg !11
  br i1 %t.10866, label %choose.taken.10867, label %choose.missed.10868, !dbg !11
choose.taken.10867:
  %t.10870 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10871 = zext i32 %t.10870 to i64, !dbg !11
  %t.10872 = mul i64 %t.10871, 128, !dbg !11
  %t.10873 = add i64 %t.10872, 120, !dbg !11
  %t.10874 = icmp ult i64 %t.10873, %out_n0, !dbg !11
  %t.10875 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10876 = zext i32 %t.10875 to i64, !dbg !11
  %t.10877 = mul i64 %t.10876, 128, !dbg !11
  %t.10878 = add i64 %t.10877, %t.731, !dbg !11
  %t.10879 = icmp ult i64 %t.10878, %out_n1, !dbg !11
  %t.10880 = mul i64 %t.10873, %out_s0, !dbg !11
  %t.10881 = add i64 %out_off, %t.10880, !dbg !11
  %t.10882 = mul i64 %t.10878, %out_s1, !dbg !11
  %t.10883 = add i64 %t.10881, %t.10882, !dbg !11
  %t.10884 = mul i64 %t.10883, 4, !dbg !11
  %t.10885 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10884, !dbg !11
  %t.10886 = bitcast i8 addrspace(1)* %t.10885 to float addrspace(1)*, !dbg !11
  %t.10887 = load <64 x float>, <64 x float>* %acc.simd.57.slot, !dbg !11
  %t.10888 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.10889 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.10887, float addrspace(1)* %t.10886, <2 x i64> %t.10888, <2 x i64> %t.10889, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.10869, !dbg !11
choose.missed.10868:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10890 = load <64 x float>, <64 x float>* %acc.simd.57.slot, !dbg !11
  %t.10891 = mul i64 %t.713, 32, !dbg !11
  %t.10892 = mul i64 0, 4, !dbg !11
  %t.10893 = add i64 %t.10891, %t.10892, !dbg !11
  %t.10894 = lshr i64 %t.10893, 2, !dbg !11
  %t.10895 = and i64 %t.10893, 3, !dbg !11
  %t.10896 = shl i64 %t.10894, 2, !dbg !11
  %t.10897 = add i64 %t.10896, %t.10895, !dbg !11
  %t.10898 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10897, !dbg !11
  %t.10899 = bitcast i8 addrspace(3)* %t.10898 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.10890, float addrspace(3)* %t.10899, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.10900 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.10901 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.10902 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.10903 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.10904 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.10905 = mul i32 %t.10901, %t.10903, !dbg !11
  %t.10906 = mul i32 %t.10902, %t.10903, !dbg !11
  %t.10907 = mul i32 %t.10906, %t.10904, !dbg !11
  %t.10908 = add i32 %t.10900, %t.10905, !dbg !11
  %t.10909 = add i32 %t.10908, %t.10907, !dbg !11
  %t.10910 = zext i32 %t.10909 to i64, !dbg !11
  %t.10911 = and i64 %t.10910, 31, !dbg !11
  %t.10912 = lshr i64 %t.10910, 5, !dbg !11
  %t.10913 = add i64 %t.10911, 0, !dbg !11
  %t.10914 = lshr i64 %t.10913, 3, !dbg !11
  %t.10915 = and i64 %t.10913, 7, !dbg !11
  %t.10916 = add i64 %t.713, %t.10914, !dbg !11
  %t.10917 = mul i64 %t.10916, 32, !dbg !11
  %t.10918 = mul i64 %t.10915, 4, !dbg !11
  %t.10919 = add i64 %t.10917, %t.10918, !dbg !11
  %t.10920 = lshr i64 %t.10919, 2, !dbg !11
  %t.10921 = and i64 %t.10919, 3, !dbg !11
  %t.10922 = shl i64 %t.10920, 2, !dbg !11
  %t.10923 = add i64 %t.10922, %t.10921, !dbg !11
  %t.10924 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10923, !dbg !11
  %t.10925 = bitcast i8 addrspace(3)* %t.10924 to float addrspace(3)*, !dbg !11
  %t.10926 = add i64 120, %t.10914, !dbg !11
  %t.10927 = add i64 %t.731, %t.10915, !dbg !11
  %t.10928 = load float, float addrspace(3)* %t.10925, align 4, !dbg !11
  %t.10929 = icmp sle i64 %t.714, %t.10926, !dbg !11
  %t.10930 = icmp slt i64 %t.10926, %t.715, !dbg !11
  %t.10931 = icmp sle i64 %t.716, %t.10927, !dbg !11
  %t.10932 = icmp slt i64 %t.10927, %t.717, !dbg !11
  %t.10933 = and i1 %t.10929, %t.10930, !dbg !11
  %t.10934 = and i1 %t.10933, %t.10931, !dbg !11
  %t.10935 = and i1 %t.10934, %t.10932, !dbg !11
  %t.10936 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10937 = zext i32 %t.10936 to i64, !dbg !11
  %t.10938 = mul i64 %t.10937, 128, !dbg !11
  %t.10939 = add i64 %t.10938, %t.10926, !dbg !11
  %t.10940 = icmp ult i64 %t.10939, %out_n0, !dbg !11
  %t.10941 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10942 = zext i32 %t.10941 to i64, !dbg !11
  %t.10943 = mul i64 %t.10942, 128, !dbg !11
  %t.10944 = add i64 %t.10943, %t.10927, !dbg !11
  %t.10945 = icmp ult i64 %t.10944, %out_n1, !dbg !11
  %t.10946 = and i1 %t.10935, %t.10940, !dbg !11
  %t.10947 = and i1 %t.10946, %t.10945, !dbg !11
  br i1 %t.10947, label %guard.taken.10948, label %guard.skip.10949, !dbg !11
guard.taken.10948:
  %t.10950 = mul i64 %t.10939, %out_s0, !dbg !11
  %t.10951 = add i64 %out_off, %t.10950, !dbg !11
  %t.10952 = mul i64 %t.10944, %out_s1, !dbg !11
  %t.10953 = add i64 %t.10951, %t.10952, !dbg !11
  %t.10954 = mul i64 %t.10953, 4, !dbg !11
  %t.10955 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10954, !dbg !11
  %t.10956 = bitcast i8 addrspace(1)* %t.10955 to float addrspace(1)*, !dbg !11
  store float %t.10928, float addrspace(1)* %t.10956, align 4, !dbg !11
  br label %guard.skip.10949, !dbg !11
guard.skip.10949:
  %t.10957 = add i64 %t.10911, 32, !dbg !11
  %t.10958 = lshr i64 %t.10957, 3, !dbg !11
  %t.10959 = and i64 %t.10957, 7, !dbg !11
  %t.10960 = add i64 %t.713, %t.10958, !dbg !11
  %t.10961 = mul i64 %t.10960, 32, !dbg !11
  %t.10962 = mul i64 %t.10959, 4, !dbg !11
  %t.10963 = add i64 %t.10961, %t.10962, !dbg !11
  %t.10964 = lshr i64 %t.10963, 2, !dbg !11
  %t.10965 = and i64 %t.10963, 3, !dbg !11
  %t.10966 = shl i64 %t.10964, 2, !dbg !11
  %t.10967 = add i64 %t.10966, %t.10965, !dbg !11
  %t.10968 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.10967, !dbg !11
  %t.10969 = bitcast i8 addrspace(3)* %t.10968 to float addrspace(3)*, !dbg !11
  %t.10970 = add i64 120, %t.10958, !dbg !11
  %t.10971 = add i64 %t.731, %t.10959, !dbg !11
  %t.10972 = load float, float addrspace(3)* %t.10969, align 4, !dbg !11
  %t.10973 = icmp sle i64 %t.714, %t.10970, !dbg !11
  %t.10974 = icmp slt i64 %t.10970, %t.715, !dbg !11
  %t.10975 = icmp sle i64 %t.716, %t.10971, !dbg !11
  %t.10976 = icmp slt i64 %t.10971, %t.717, !dbg !11
  %t.10977 = and i1 %t.10973, %t.10974, !dbg !11
  %t.10978 = and i1 %t.10977, %t.10975, !dbg !11
  %t.10979 = and i1 %t.10978, %t.10976, !dbg !11
  %t.10980 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.10981 = zext i32 %t.10980 to i64, !dbg !11
  %t.10982 = mul i64 %t.10981, 128, !dbg !11
  %t.10983 = add i64 %t.10982, %t.10970, !dbg !11
  %t.10984 = icmp ult i64 %t.10983, %out_n0, !dbg !11
  %t.10985 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.10986 = zext i32 %t.10985 to i64, !dbg !11
  %t.10987 = mul i64 %t.10986, 128, !dbg !11
  %t.10988 = add i64 %t.10987, %t.10971, !dbg !11
  %t.10989 = icmp ult i64 %t.10988, %out_n1, !dbg !11
  %t.10990 = and i1 %t.10979, %t.10984, !dbg !11
  %t.10991 = and i1 %t.10990, %t.10989, !dbg !11
  br i1 %t.10991, label %guard.taken.10992, label %guard.skip.10993, !dbg !11
guard.taken.10992:
  %t.10994 = mul i64 %t.10983, %out_s0, !dbg !11
  %t.10995 = add i64 %out_off, %t.10994, !dbg !11
  %t.10996 = mul i64 %t.10988, %out_s1, !dbg !11
  %t.10997 = add i64 %t.10995, %t.10996, !dbg !11
  %t.10998 = mul i64 %t.10997, 4, !dbg !11
  %t.10999 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.10998, !dbg !11
  %t.11000 = bitcast i8 addrspace(1)* %t.10999 to float addrspace(1)*, !dbg !11
  store float %t.10972, float addrspace(1)* %t.11000, align 4, !dbg !11
  br label %guard.skip.10993, !dbg !11
guard.skip.10993:
  br label %choose.end.10869, !dbg !11
choose.end.10869:
  %t.11001 = add i64 112, 7, !dbg !11
  %t.11002 = add i64 %t.732, 7, !dbg !11
  %t.11003 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11004 = zext i32 %t.11003 to i64, !dbg !11
  %t.11005 = mul i64 %t.11004, 128, !dbg !11
  %t.11006 = add i64 %t.11005, 112, !dbg !11
  %t.11007 = icmp ult i64 %t.11006, %out_n0, !dbg !11
  %t.11008 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11009 = zext i32 %t.11008 to i64, !dbg !11
  %t.11010 = mul i64 %t.11009, 128, !dbg !11
  %t.11011 = add i64 %t.11010, %t.732, !dbg !11
  %t.11012 = icmp ult i64 %t.11011, %out_n1, !dbg !11
  %t.11013 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11014 = zext i32 %t.11013 to i64, !dbg !11
  %t.11015 = mul i64 %t.11014, 128, !dbg !11
  %t.11016 = add i64 %t.11015, %t.11001, !dbg !11
  %t.11017 = icmp ult i64 %t.11016, %out_n0, !dbg !11
  %t.11018 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11019 = zext i32 %t.11018 to i64, !dbg !11
  %t.11020 = mul i64 %t.11019, 128, !dbg !11
  %t.11021 = add i64 %t.11020, %t.11002, !dbg !11
  %t.11022 = icmp ult i64 %t.11021, %out_n1, !dbg !11
  %t.11023 = icmp sle i64 %t.714, 112, !dbg !11
  %t.11024 = icmp slt i64 112, %t.715, !dbg !11
  %t.11025 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.11026 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.11027 = and i1 %t.11023, %t.11024, !dbg !11
  %t.11028 = and i1 %t.11027, %t.11025, !dbg !11
  %t.11029 = and i1 %t.11028, %t.11026, !dbg !11
  %t.11030 = icmp sle i64 %t.714, %t.11001, !dbg !11
  %t.11031 = icmp slt i64 %t.11001, %t.715, !dbg !11
  %t.11032 = icmp sle i64 %t.716, %t.11002, !dbg !11
  %t.11033 = icmp slt i64 %t.11002, %t.717, !dbg !11
  %t.11034 = and i1 %t.11030, %t.11031, !dbg !11
  %t.11035 = and i1 %t.11034, %t.11032, !dbg !11
  %t.11036 = and i1 %t.11035, %t.11033, !dbg !11
  %t.11037 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11038 = and i1 %t.11007, %t.11012, !dbg !11
  %t.11039 = and i1 %t.11038, %t.11017, !dbg !11
  %t.11040 = and i1 %t.11039, %t.11022, !dbg !11
  %t.11041 = and i1 %t.11040, %t.11029, !dbg !11
  %t.11042 = and i1 %t.11041, %t.11036, !dbg !11
  %t.11043 = and i1 %t.11042, %t.11037, !dbg !11
  br i1 %t.11043, label %choose.taken.11044, label %choose.missed.11045, !dbg !11
choose.taken.11044:
  %t.11047 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11048 = zext i32 %t.11047 to i64, !dbg !11
  %t.11049 = mul i64 %t.11048, 128, !dbg !11
  %t.11050 = add i64 %t.11049, 112, !dbg !11
  %t.11051 = icmp ult i64 %t.11050, %out_n0, !dbg !11
  %t.11052 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11053 = zext i32 %t.11052 to i64, !dbg !11
  %t.11054 = mul i64 %t.11053, 128, !dbg !11
  %t.11055 = add i64 %t.11054, %t.732, !dbg !11
  %t.11056 = icmp ult i64 %t.11055, %out_n1, !dbg !11
  %t.11057 = mul i64 %t.11050, %out_s0, !dbg !11
  %t.11058 = add i64 %out_off, %t.11057, !dbg !11
  %t.11059 = mul i64 %t.11055, %out_s1, !dbg !11
  %t.11060 = add i64 %t.11058, %t.11059, !dbg !11
  %t.11061 = mul i64 %t.11060, 4, !dbg !11
  %t.11062 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11061, !dbg !11
  %t.11063 = bitcast i8 addrspace(1)* %t.11062 to float addrspace(1)*, !dbg !11
  %t.11064 = load <64 x float>, <64 x float>* %acc.simd.58.slot, !dbg !11
  %t.11065 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11066 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11064, float addrspace(1)* %t.11063, <2 x i64> %t.11065, <2 x i64> %t.11066, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11046, !dbg !11
choose.missed.11045:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11067 = load <64 x float>, <64 x float>* %acc.simd.58.slot, !dbg !11
  %t.11068 = mul i64 %t.713, 32, !dbg !11
  %t.11069 = mul i64 0, 4, !dbg !11
  %t.11070 = add i64 %t.11068, %t.11069, !dbg !11
  %t.11071 = lshr i64 %t.11070, 2, !dbg !11
  %t.11072 = and i64 %t.11070, 3, !dbg !11
  %t.11073 = shl i64 %t.11071, 2, !dbg !11
  %t.11074 = add i64 %t.11073, %t.11072, !dbg !11
  %t.11075 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11074, !dbg !11
  %t.11076 = bitcast i8 addrspace(3)* %t.11075 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11067, float addrspace(3)* %t.11076, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11077 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11078 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11079 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11080 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11081 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11082 = mul i32 %t.11078, %t.11080, !dbg !11
  %t.11083 = mul i32 %t.11079, %t.11080, !dbg !11
  %t.11084 = mul i32 %t.11083, %t.11081, !dbg !11
  %t.11085 = add i32 %t.11077, %t.11082, !dbg !11
  %t.11086 = add i32 %t.11085, %t.11084, !dbg !11
  %t.11087 = zext i32 %t.11086 to i64, !dbg !11
  %t.11088 = and i64 %t.11087, 31, !dbg !11
  %t.11089 = lshr i64 %t.11087, 5, !dbg !11
  %t.11090 = add i64 %t.11088, 0, !dbg !11
  %t.11091 = lshr i64 %t.11090, 3, !dbg !11
  %t.11092 = and i64 %t.11090, 7, !dbg !11
  %t.11093 = add i64 %t.713, %t.11091, !dbg !11
  %t.11094 = mul i64 %t.11093, 32, !dbg !11
  %t.11095 = mul i64 %t.11092, 4, !dbg !11
  %t.11096 = add i64 %t.11094, %t.11095, !dbg !11
  %t.11097 = lshr i64 %t.11096, 2, !dbg !11
  %t.11098 = and i64 %t.11096, 3, !dbg !11
  %t.11099 = shl i64 %t.11097, 2, !dbg !11
  %t.11100 = add i64 %t.11099, %t.11098, !dbg !11
  %t.11101 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11100, !dbg !11
  %t.11102 = bitcast i8 addrspace(3)* %t.11101 to float addrspace(3)*, !dbg !11
  %t.11103 = add i64 112, %t.11091, !dbg !11
  %t.11104 = add i64 %t.732, %t.11092, !dbg !11
  %t.11105 = load float, float addrspace(3)* %t.11102, align 4, !dbg !11
  %t.11106 = icmp sle i64 %t.714, %t.11103, !dbg !11
  %t.11107 = icmp slt i64 %t.11103, %t.715, !dbg !11
  %t.11108 = icmp sle i64 %t.716, %t.11104, !dbg !11
  %t.11109 = icmp slt i64 %t.11104, %t.717, !dbg !11
  %t.11110 = and i1 %t.11106, %t.11107, !dbg !11
  %t.11111 = and i1 %t.11110, %t.11108, !dbg !11
  %t.11112 = and i1 %t.11111, %t.11109, !dbg !11
  %t.11113 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11114 = zext i32 %t.11113 to i64, !dbg !11
  %t.11115 = mul i64 %t.11114, 128, !dbg !11
  %t.11116 = add i64 %t.11115, %t.11103, !dbg !11
  %t.11117 = icmp ult i64 %t.11116, %out_n0, !dbg !11
  %t.11118 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11119 = zext i32 %t.11118 to i64, !dbg !11
  %t.11120 = mul i64 %t.11119, 128, !dbg !11
  %t.11121 = add i64 %t.11120, %t.11104, !dbg !11
  %t.11122 = icmp ult i64 %t.11121, %out_n1, !dbg !11
  %t.11123 = and i1 %t.11112, %t.11117, !dbg !11
  %t.11124 = and i1 %t.11123, %t.11122, !dbg !11
  br i1 %t.11124, label %guard.taken.11125, label %guard.skip.11126, !dbg !11
guard.taken.11125:
  %t.11127 = mul i64 %t.11116, %out_s0, !dbg !11
  %t.11128 = add i64 %out_off, %t.11127, !dbg !11
  %t.11129 = mul i64 %t.11121, %out_s1, !dbg !11
  %t.11130 = add i64 %t.11128, %t.11129, !dbg !11
  %t.11131 = mul i64 %t.11130, 4, !dbg !11
  %t.11132 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11131, !dbg !11
  %t.11133 = bitcast i8 addrspace(1)* %t.11132 to float addrspace(1)*, !dbg !11
  store float %t.11105, float addrspace(1)* %t.11133, align 4, !dbg !11
  br label %guard.skip.11126, !dbg !11
guard.skip.11126:
  %t.11134 = add i64 %t.11088, 32, !dbg !11
  %t.11135 = lshr i64 %t.11134, 3, !dbg !11
  %t.11136 = and i64 %t.11134, 7, !dbg !11
  %t.11137 = add i64 %t.713, %t.11135, !dbg !11
  %t.11138 = mul i64 %t.11137, 32, !dbg !11
  %t.11139 = mul i64 %t.11136, 4, !dbg !11
  %t.11140 = add i64 %t.11138, %t.11139, !dbg !11
  %t.11141 = lshr i64 %t.11140, 2, !dbg !11
  %t.11142 = and i64 %t.11140, 3, !dbg !11
  %t.11143 = shl i64 %t.11141, 2, !dbg !11
  %t.11144 = add i64 %t.11143, %t.11142, !dbg !11
  %t.11145 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11144, !dbg !11
  %t.11146 = bitcast i8 addrspace(3)* %t.11145 to float addrspace(3)*, !dbg !11
  %t.11147 = add i64 112, %t.11135, !dbg !11
  %t.11148 = add i64 %t.732, %t.11136, !dbg !11
  %t.11149 = load float, float addrspace(3)* %t.11146, align 4, !dbg !11
  %t.11150 = icmp sle i64 %t.714, %t.11147, !dbg !11
  %t.11151 = icmp slt i64 %t.11147, %t.715, !dbg !11
  %t.11152 = icmp sle i64 %t.716, %t.11148, !dbg !11
  %t.11153 = icmp slt i64 %t.11148, %t.717, !dbg !11
  %t.11154 = and i1 %t.11150, %t.11151, !dbg !11
  %t.11155 = and i1 %t.11154, %t.11152, !dbg !11
  %t.11156 = and i1 %t.11155, %t.11153, !dbg !11
  %t.11157 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11158 = zext i32 %t.11157 to i64, !dbg !11
  %t.11159 = mul i64 %t.11158, 128, !dbg !11
  %t.11160 = add i64 %t.11159, %t.11147, !dbg !11
  %t.11161 = icmp ult i64 %t.11160, %out_n0, !dbg !11
  %t.11162 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11163 = zext i32 %t.11162 to i64, !dbg !11
  %t.11164 = mul i64 %t.11163, 128, !dbg !11
  %t.11165 = add i64 %t.11164, %t.11148, !dbg !11
  %t.11166 = icmp ult i64 %t.11165, %out_n1, !dbg !11
  %t.11167 = and i1 %t.11156, %t.11161, !dbg !11
  %t.11168 = and i1 %t.11167, %t.11166, !dbg !11
  br i1 %t.11168, label %guard.taken.11169, label %guard.skip.11170, !dbg !11
guard.taken.11169:
  %t.11171 = mul i64 %t.11160, %out_s0, !dbg !11
  %t.11172 = add i64 %out_off, %t.11171, !dbg !11
  %t.11173 = mul i64 %t.11165, %out_s1, !dbg !11
  %t.11174 = add i64 %t.11172, %t.11173, !dbg !11
  %t.11175 = mul i64 %t.11174, 4, !dbg !11
  %t.11176 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11175, !dbg !11
  %t.11177 = bitcast i8 addrspace(1)* %t.11176 to float addrspace(1)*, !dbg !11
  store float %t.11149, float addrspace(1)* %t.11177, align 4, !dbg !11
  br label %guard.skip.11170, !dbg !11
guard.skip.11170:
  br label %choose.end.11046, !dbg !11
choose.end.11046:
  %t.11178 = add i64 120, 7, !dbg !11
  %t.11179 = add i64 %t.732, 7, !dbg !11
  %t.11180 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11181 = zext i32 %t.11180 to i64, !dbg !11
  %t.11182 = mul i64 %t.11181, 128, !dbg !11
  %t.11183 = add i64 %t.11182, 120, !dbg !11
  %t.11184 = icmp ult i64 %t.11183, %out_n0, !dbg !11
  %t.11185 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11186 = zext i32 %t.11185 to i64, !dbg !11
  %t.11187 = mul i64 %t.11186, 128, !dbg !11
  %t.11188 = add i64 %t.11187, %t.732, !dbg !11
  %t.11189 = icmp ult i64 %t.11188, %out_n1, !dbg !11
  %t.11190 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11191 = zext i32 %t.11190 to i64, !dbg !11
  %t.11192 = mul i64 %t.11191, 128, !dbg !11
  %t.11193 = add i64 %t.11192, %t.11178, !dbg !11
  %t.11194 = icmp ult i64 %t.11193, %out_n0, !dbg !11
  %t.11195 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11196 = zext i32 %t.11195 to i64, !dbg !11
  %t.11197 = mul i64 %t.11196, 128, !dbg !11
  %t.11198 = add i64 %t.11197, %t.11179, !dbg !11
  %t.11199 = icmp ult i64 %t.11198, %out_n1, !dbg !11
  %t.11200 = icmp sle i64 %t.714, 120, !dbg !11
  %t.11201 = icmp slt i64 120, %t.715, !dbg !11
  %t.11202 = icmp sle i64 %t.716, %t.732, !dbg !11
  %t.11203 = icmp slt i64 %t.732, %t.717, !dbg !11
  %t.11204 = and i1 %t.11200, %t.11201, !dbg !11
  %t.11205 = and i1 %t.11204, %t.11202, !dbg !11
  %t.11206 = and i1 %t.11205, %t.11203, !dbg !11
  %t.11207 = icmp sle i64 %t.714, %t.11178, !dbg !11
  %t.11208 = icmp slt i64 %t.11178, %t.715, !dbg !11
  %t.11209 = icmp sle i64 %t.716, %t.11179, !dbg !11
  %t.11210 = icmp slt i64 %t.11179, %t.717, !dbg !11
  %t.11211 = and i1 %t.11207, %t.11208, !dbg !11
  %t.11212 = and i1 %t.11211, %t.11209, !dbg !11
  %t.11213 = and i1 %t.11212, %t.11210, !dbg !11
  %t.11214 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11215 = and i1 %t.11184, %t.11189, !dbg !11
  %t.11216 = and i1 %t.11215, %t.11194, !dbg !11
  %t.11217 = and i1 %t.11216, %t.11199, !dbg !11
  %t.11218 = and i1 %t.11217, %t.11206, !dbg !11
  %t.11219 = and i1 %t.11218, %t.11213, !dbg !11
  %t.11220 = and i1 %t.11219, %t.11214, !dbg !11
  br i1 %t.11220, label %choose.taken.11221, label %choose.missed.11222, !dbg !11
choose.taken.11221:
  %t.11224 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11225 = zext i32 %t.11224 to i64, !dbg !11
  %t.11226 = mul i64 %t.11225, 128, !dbg !11
  %t.11227 = add i64 %t.11226, 120, !dbg !11
  %t.11228 = icmp ult i64 %t.11227, %out_n0, !dbg !11
  %t.11229 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11230 = zext i32 %t.11229 to i64, !dbg !11
  %t.11231 = mul i64 %t.11230, 128, !dbg !11
  %t.11232 = add i64 %t.11231, %t.732, !dbg !11
  %t.11233 = icmp ult i64 %t.11232, %out_n1, !dbg !11
  %t.11234 = mul i64 %t.11227, %out_s0, !dbg !11
  %t.11235 = add i64 %out_off, %t.11234, !dbg !11
  %t.11236 = mul i64 %t.11232, %out_s1, !dbg !11
  %t.11237 = add i64 %t.11235, %t.11236, !dbg !11
  %t.11238 = mul i64 %t.11237, 4, !dbg !11
  %t.11239 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11238, !dbg !11
  %t.11240 = bitcast i8 addrspace(1)* %t.11239 to float addrspace(1)*, !dbg !11
  %t.11241 = load <64 x float>, <64 x float>* %acc.simd.59.slot, !dbg !11
  %t.11242 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11243 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11241, float addrspace(1)* %t.11240, <2 x i64> %t.11242, <2 x i64> %t.11243, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11223, !dbg !11
choose.missed.11222:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11244 = load <64 x float>, <64 x float>* %acc.simd.59.slot, !dbg !11
  %t.11245 = mul i64 %t.713, 32, !dbg !11
  %t.11246 = mul i64 0, 4, !dbg !11
  %t.11247 = add i64 %t.11245, %t.11246, !dbg !11
  %t.11248 = lshr i64 %t.11247, 2, !dbg !11
  %t.11249 = and i64 %t.11247, 3, !dbg !11
  %t.11250 = shl i64 %t.11248, 2, !dbg !11
  %t.11251 = add i64 %t.11250, %t.11249, !dbg !11
  %t.11252 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11251, !dbg !11
  %t.11253 = bitcast i8 addrspace(3)* %t.11252 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11244, float addrspace(3)* %t.11253, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11254 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11255 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11256 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11257 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11258 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11259 = mul i32 %t.11255, %t.11257, !dbg !11
  %t.11260 = mul i32 %t.11256, %t.11257, !dbg !11
  %t.11261 = mul i32 %t.11260, %t.11258, !dbg !11
  %t.11262 = add i32 %t.11254, %t.11259, !dbg !11
  %t.11263 = add i32 %t.11262, %t.11261, !dbg !11
  %t.11264 = zext i32 %t.11263 to i64, !dbg !11
  %t.11265 = and i64 %t.11264, 31, !dbg !11
  %t.11266 = lshr i64 %t.11264, 5, !dbg !11
  %t.11267 = add i64 %t.11265, 0, !dbg !11
  %t.11268 = lshr i64 %t.11267, 3, !dbg !11
  %t.11269 = and i64 %t.11267, 7, !dbg !11
  %t.11270 = add i64 %t.713, %t.11268, !dbg !11
  %t.11271 = mul i64 %t.11270, 32, !dbg !11
  %t.11272 = mul i64 %t.11269, 4, !dbg !11
  %t.11273 = add i64 %t.11271, %t.11272, !dbg !11
  %t.11274 = lshr i64 %t.11273, 2, !dbg !11
  %t.11275 = and i64 %t.11273, 3, !dbg !11
  %t.11276 = shl i64 %t.11274, 2, !dbg !11
  %t.11277 = add i64 %t.11276, %t.11275, !dbg !11
  %t.11278 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11277, !dbg !11
  %t.11279 = bitcast i8 addrspace(3)* %t.11278 to float addrspace(3)*, !dbg !11
  %t.11280 = add i64 120, %t.11268, !dbg !11
  %t.11281 = add i64 %t.732, %t.11269, !dbg !11
  %t.11282 = load float, float addrspace(3)* %t.11279, align 4, !dbg !11
  %t.11283 = icmp sle i64 %t.714, %t.11280, !dbg !11
  %t.11284 = icmp slt i64 %t.11280, %t.715, !dbg !11
  %t.11285 = icmp sle i64 %t.716, %t.11281, !dbg !11
  %t.11286 = icmp slt i64 %t.11281, %t.717, !dbg !11
  %t.11287 = and i1 %t.11283, %t.11284, !dbg !11
  %t.11288 = and i1 %t.11287, %t.11285, !dbg !11
  %t.11289 = and i1 %t.11288, %t.11286, !dbg !11
  %t.11290 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11291 = zext i32 %t.11290 to i64, !dbg !11
  %t.11292 = mul i64 %t.11291, 128, !dbg !11
  %t.11293 = add i64 %t.11292, %t.11280, !dbg !11
  %t.11294 = icmp ult i64 %t.11293, %out_n0, !dbg !11
  %t.11295 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11296 = zext i32 %t.11295 to i64, !dbg !11
  %t.11297 = mul i64 %t.11296, 128, !dbg !11
  %t.11298 = add i64 %t.11297, %t.11281, !dbg !11
  %t.11299 = icmp ult i64 %t.11298, %out_n1, !dbg !11
  %t.11300 = and i1 %t.11289, %t.11294, !dbg !11
  %t.11301 = and i1 %t.11300, %t.11299, !dbg !11
  br i1 %t.11301, label %guard.taken.11302, label %guard.skip.11303, !dbg !11
guard.taken.11302:
  %t.11304 = mul i64 %t.11293, %out_s0, !dbg !11
  %t.11305 = add i64 %out_off, %t.11304, !dbg !11
  %t.11306 = mul i64 %t.11298, %out_s1, !dbg !11
  %t.11307 = add i64 %t.11305, %t.11306, !dbg !11
  %t.11308 = mul i64 %t.11307, 4, !dbg !11
  %t.11309 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11308, !dbg !11
  %t.11310 = bitcast i8 addrspace(1)* %t.11309 to float addrspace(1)*, !dbg !11
  store float %t.11282, float addrspace(1)* %t.11310, align 4, !dbg !11
  br label %guard.skip.11303, !dbg !11
guard.skip.11303:
  %t.11311 = add i64 %t.11265, 32, !dbg !11
  %t.11312 = lshr i64 %t.11311, 3, !dbg !11
  %t.11313 = and i64 %t.11311, 7, !dbg !11
  %t.11314 = add i64 %t.713, %t.11312, !dbg !11
  %t.11315 = mul i64 %t.11314, 32, !dbg !11
  %t.11316 = mul i64 %t.11313, 4, !dbg !11
  %t.11317 = add i64 %t.11315, %t.11316, !dbg !11
  %t.11318 = lshr i64 %t.11317, 2, !dbg !11
  %t.11319 = and i64 %t.11317, 3, !dbg !11
  %t.11320 = shl i64 %t.11318, 2, !dbg !11
  %t.11321 = add i64 %t.11320, %t.11319, !dbg !11
  %t.11322 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11321, !dbg !11
  %t.11323 = bitcast i8 addrspace(3)* %t.11322 to float addrspace(3)*, !dbg !11
  %t.11324 = add i64 120, %t.11312, !dbg !11
  %t.11325 = add i64 %t.732, %t.11313, !dbg !11
  %t.11326 = load float, float addrspace(3)* %t.11323, align 4, !dbg !11
  %t.11327 = icmp sle i64 %t.714, %t.11324, !dbg !11
  %t.11328 = icmp slt i64 %t.11324, %t.715, !dbg !11
  %t.11329 = icmp sle i64 %t.716, %t.11325, !dbg !11
  %t.11330 = icmp slt i64 %t.11325, %t.717, !dbg !11
  %t.11331 = and i1 %t.11327, %t.11328, !dbg !11
  %t.11332 = and i1 %t.11331, %t.11329, !dbg !11
  %t.11333 = and i1 %t.11332, %t.11330, !dbg !11
  %t.11334 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11335 = zext i32 %t.11334 to i64, !dbg !11
  %t.11336 = mul i64 %t.11335, 128, !dbg !11
  %t.11337 = add i64 %t.11336, %t.11324, !dbg !11
  %t.11338 = icmp ult i64 %t.11337, %out_n0, !dbg !11
  %t.11339 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11340 = zext i32 %t.11339 to i64, !dbg !11
  %t.11341 = mul i64 %t.11340, 128, !dbg !11
  %t.11342 = add i64 %t.11341, %t.11325, !dbg !11
  %t.11343 = icmp ult i64 %t.11342, %out_n1, !dbg !11
  %t.11344 = and i1 %t.11333, %t.11338, !dbg !11
  %t.11345 = and i1 %t.11344, %t.11343, !dbg !11
  br i1 %t.11345, label %guard.taken.11346, label %guard.skip.11347, !dbg !11
guard.taken.11346:
  %t.11348 = mul i64 %t.11337, %out_s0, !dbg !11
  %t.11349 = add i64 %out_off, %t.11348, !dbg !11
  %t.11350 = mul i64 %t.11342, %out_s1, !dbg !11
  %t.11351 = add i64 %t.11349, %t.11350, !dbg !11
  %t.11352 = mul i64 %t.11351, 4, !dbg !11
  %t.11353 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11352, !dbg !11
  %t.11354 = bitcast i8 addrspace(1)* %t.11353 to float addrspace(1)*, !dbg !11
  store float %t.11326, float addrspace(1)* %t.11354, align 4, !dbg !11
  br label %guard.skip.11347, !dbg !11
guard.skip.11347:
  br label %choose.end.11223, !dbg !11
choose.end.11223:
  %t.11355 = add i64 112, 7, !dbg !11
  %t.11356 = add i64 %t.733, 7, !dbg !11
  %t.11357 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11358 = zext i32 %t.11357 to i64, !dbg !11
  %t.11359 = mul i64 %t.11358, 128, !dbg !11
  %t.11360 = add i64 %t.11359, 112, !dbg !11
  %t.11361 = icmp ult i64 %t.11360, %out_n0, !dbg !11
  %t.11362 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11363 = zext i32 %t.11362 to i64, !dbg !11
  %t.11364 = mul i64 %t.11363, 128, !dbg !11
  %t.11365 = add i64 %t.11364, %t.733, !dbg !11
  %t.11366 = icmp ult i64 %t.11365, %out_n1, !dbg !11
  %t.11367 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11368 = zext i32 %t.11367 to i64, !dbg !11
  %t.11369 = mul i64 %t.11368, 128, !dbg !11
  %t.11370 = add i64 %t.11369, %t.11355, !dbg !11
  %t.11371 = icmp ult i64 %t.11370, %out_n0, !dbg !11
  %t.11372 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11373 = zext i32 %t.11372 to i64, !dbg !11
  %t.11374 = mul i64 %t.11373, 128, !dbg !11
  %t.11375 = add i64 %t.11374, %t.11356, !dbg !11
  %t.11376 = icmp ult i64 %t.11375, %out_n1, !dbg !11
  %t.11377 = icmp sle i64 %t.714, 112, !dbg !11
  %t.11378 = icmp slt i64 112, %t.715, !dbg !11
  %t.11379 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.11380 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.11381 = and i1 %t.11377, %t.11378, !dbg !11
  %t.11382 = and i1 %t.11381, %t.11379, !dbg !11
  %t.11383 = and i1 %t.11382, %t.11380, !dbg !11
  %t.11384 = icmp sle i64 %t.714, %t.11355, !dbg !11
  %t.11385 = icmp slt i64 %t.11355, %t.715, !dbg !11
  %t.11386 = icmp sle i64 %t.716, %t.11356, !dbg !11
  %t.11387 = icmp slt i64 %t.11356, %t.717, !dbg !11
  %t.11388 = and i1 %t.11384, %t.11385, !dbg !11
  %t.11389 = and i1 %t.11388, %t.11386, !dbg !11
  %t.11390 = and i1 %t.11389, %t.11387, !dbg !11
  %t.11391 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11392 = and i1 %t.11361, %t.11366, !dbg !11
  %t.11393 = and i1 %t.11392, %t.11371, !dbg !11
  %t.11394 = and i1 %t.11393, %t.11376, !dbg !11
  %t.11395 = and i1 %t.11394, %t.11383, !dbg !11
  %t.11396 = and i1 %t.11395, %t.11390, !dbg !11
  %t.11397 = and i1 %t.11396, %t.11391, !dbg !11
  br i1 %t.11397, label %choose.taken.11398, label %choose.missed.11399, !dbg !11
choose.taken.11398:
  %t.11401 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11402 = zext i32 %t.11401 to i64, !dbg !11
  %t.11403 = mul i64 %t.11402, 128, !dbg !11
  %t.11404 = add i64 %t.11403, 112, !dbg !11
  %t.11405 = icmp ult i64 %t.11404, %out_n0, !dbg !11
  %t.11406 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11407 = zext i32 %t.11406 to i64, !dbg !11
  %t.11408 = mul i64 %t.11407, 128, !dbg !11
  %t.11409 = add i64 %t.11408, %t.733, !dbg !11
  %t.11410 = icmp ult i64 %t.11409, %out_n1, !dbg !11
  %t.11411 = mul i64 %t.11404, %out_s0, !dbg !11
  %t.11412 = add i64 %out_off, %t.11411, !dbg !11
  %t.11413 = mul i64 %t.11409, %out_s1, !dbg !11
  %t.11414 = add i64 %t.11412, %t.11413, !dbg !11
  %t.11415 = mul i64 %t.11414, 4, !dbg !11
  %t.11416 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11415, !dbg !11
  %t.11417 = bitcast i8 addrspace(1)* %t.11416 to float addrspace(1)*, !dbg !11
  %t.11418 = load <64 x float>, <64 x float>* %acc.simd.60.slot, !dbg !11
  %t.11419 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11420 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11418, float addrspace(1)* %t.11417, <2 x i64> %t.11419, <2 x i64> %t.11420, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11400, !dbg !11
choose.missed.11399:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11421 = load <64 x float>, <64 x float>* %acc.simd.60.slot, !dbg !11
  %t.11422 = mul i64 %t.713, 32, !dbg !11
  %t.11423 = mul i64 0, 4, !dbg !11
  %t.11424 = add i64 %t.11422, %t.11423, !dbg !11
  %t.11425 = lshr i64 %t.11424, 2, !dbg !11
  %t.11426 = and i64 %t.11424, 3, !dbg !11
  %t.11427 = shl i64 %t.11425, 2, !dbg !11
  %t.11428 = add i64 %t.11427, %t.11426, !dbg !11
  %t.11429 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11428, !dbg !11
  %t.11430 = bitcast i8 addrspace(3)* %t.11429 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11421, float addrspace(3)* %t.11430, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11431 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11432 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11433 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11434 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11435 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11436 = mul i32 %t.11432, %t.11434, !dbg !11
  %t.11437 = mul i32 %t.11433, %t.11434, !dbg !11
  %t.11438 = mul i32 %t.11437, %t.11435, !dbg !11
  %t.11439 = add i32 %t.11431, %t.11436, !dbg !11
  %t.11440 = add i32 %t.11439, %t.11438, !dbg !11
  %t.11441 = zext i32 %t.11440 to i64, !dbg !11
  %t.11442 = and i64 %t.11441, 31, !dbg !11
  %t.11443 = lshr i64 %t.11441, 5, !dbg !11
  %t.11444 = add i64 %t.11442, 0, !dbg !11
  %t.11445 = lshr i64 %t.11444, 3, !dbg !11
  %t.11446 = and i64 %t.11444, 7, !dbg !11
  %t.11447 = add i64 %t.713, %t.11445, !dbg !11
  %t.11448 = mul i64 %t.11447, 32, !dbg !11
  %t.11449 = mul i64 %t.11446, 4, !dbg !11
  %t.11450 = add i64 %t.11448, %t.11449, !dbg !11
  %t.11451 = lshr i64 %t.11450, 2, !dbg !11
  %t.11452 = and i64 %t.11450, 3, !dbg !11
  %t.11453 = shl i64 %t.11451, 2, !dbg !11
  %t.11454 = add i64 %t.11453, %t.11452, !dbg !11
  %t.11455 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11454, !dbg !11
  %t.11456 = bitcast i8 addrspace(3)* %t.11455 to float addrspace(3)*, !dbg !11
  %t.11457 = add i64 112, %t.11445, !dbg !11
  %t.11458 = add i64 %t.733, %t.11446, !dbg !11
  %t.11459 = load float, float addrspace(3)* %t.11456, align 4, !dbg !11
  %t.11460 = icmp sle i64 %t.714, %t.11457, !dbg !11
  %t.11461 = icmp slt i64 %t.11457, %t.715, !dbg !11
  %t.11462 = icmp sle i64 %t.716, %t.11458, !dbg !11
  %t.11463 = icmp slt i64 %t.11458, %t.717, !dbg !11
  %t.11464 = and i1 %t.11460, %t.11461, !dbg !11
  %t.11465 = and i1 %t.11464, %t.11462, !dbg !11
  %t.11466 = and i1 %t.11465, %t.11463, !dbg !11
  %t.11467 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11468 = zext i32 %t.11467 to i64, !dbg !11
  %t.11469 = mul i64 %t.11468, 128, !dbg !11
  %t.11470 = add i64 %t.11469, %t.11457, !dbg !11
  %t.11471 = icmp ult i64 %t.11470, %out_n0, !dbg !11
  %t.11472 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11473 = zext i32 %t.11472 to i64, !dbg !11
  %t.11474 = mul i64 %t.11473, 128, !dbg !11
  %t.11475 = add i64 %t.11474, %t.11458, !dbg !11
  %t.11476 = icmp ult i64 %t.11475, %out_n1, !dbg !11
  %t.11477 = and i1 %t.11466, %t.11471, !dbg !11
  %t.11478 = and i1 %t.11477, %t.11476, !dbg !11
  br i1 %t.11478, label %guard.taken.11479, label %guard.skip.11480, !dbg !11
guard.taken.11479:
  %t.11481 = mul i64 %t.11470, %out_s0, !dbg !11
  %t.11482 = add i64 %out_off, %t.11481, !dbg !11
  %t.11483 = mul i64 %t.11475, %out_s1, !dbg !11
  %t.11484 = add i64 %t.11482, %t.11483, !dbg !11
  %t.11485 = mul i64 %t.11484, 4, !dbg !11
  %t.11486 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11485, !dbg !11
  %t.11487 = bitcast i8 addrspace(1)* %t.11486 to float addrspace(1)*, !dbg !11
  store float %t.11459, float addrspace(1)* %t.11487, align 4, !dbg !11
  br label %guard.skip.11480, !dbg !11
guard.skip.11480:
  %t.11488 = add i64 %t.11442, 32, !dbg !11
  %t.11489 = lshr i64 %t.11488, 3, !dbg !11
  %t.11490 = and i64 %t.11488, 7, !dbg !11
  %t.11491 = add i64 %t.713, %t.11489, !dbg !11
  %t.11492 = mul i64 %t.11491, 32, !dbg !11
  %t.11493 = mul i64 %t.11490, 4, !dbg !11
  %t.11494 = add i64 %t.11492, %t.11493, !dbg !11
  %t.11495 = lshr i64 %t.11494, 2, !dbg !11
  %t.11496 = and i64 %t.11494, 3, !dbg !11
  %t.11497 = shl i64 %t.11495, 2, !dbg !11
  %t.11498 = add i64 %t.11497, %t.11496, !dbg !11
  %t.11499 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11498, !dbg !11
  %t.11500 = bitcast i8 addrspace(3)* %t.11499 to float addrspace(3)*, !dbg !11
  %t.11501 = add i64 112, %t.11489, !dbg !11
  %t.11502 = add i64 %t.733, %t.11490, !dbg !11
  %t.11503 = load float, float addrspace(3)* %t.11500, align 4, !dbg !11
  %t.11504 = icmp sle i64 %t.714, %t.11501, !dbg !11
  %t.11505 = icmp slt i64 %t.11501, %t.715, !dbg !11
  %t.11506 = icmp sle i64 %t.716, %t.11502, !dbg !11
  %t.11507 = icmp slt i64 %t.11502, %t.717, !dbg !11
  %t.11508 = and i1 %t.11504, %t.11505, !dbg !11
  %t.11509 = and i1 %t.11508, %t.11506, !dbg !11
  %t.11510 = and i1 %t.11509, %t.11507, !dbg !11
  %t.11511 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11512 = zext i32 %t.11511 to i64, !dbg !11
  %t.11513 = mul i64 %t.11512, 128, !dbg !11
  %t.11514 = add i64 %t.11513, %t.11501, !dbg !11
  %t.11515 = icmp ult i64 %t.11514, %out_n0, !dbg !11
  %t.11516 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11517 = zext i32 %t.11516 to i64, !dbg !11
  %t.11518 = mul i64 %t.11517, 128, !dbg !11
  %t.11519 = add i64 %t.11518, %t.11502, !dbg !11
  %t.11520 = icmp ult i64 %t.11519, %out_n1, !dbg !11
  %t.11521 = and i1 %t.11510, %t.11515, !dbg !11
  %t.11522 = and i1 %t.11521, %t.11520, !dbg !11
  br i1 %t.11522, label %guard.taken.11523, label %guard.skip.11524, !dbg !11
guard.taken.11523:
  %t.11525 = mul i64 %t.11514, %out_s0, !dbg !11
  %t.11526 = add i64 %out_off, %t.11525, !dbg !11
  %t.11527 = mul i64 %t.11519, %out_s1, !dbg !11
  %t.11528 = add i64 %t.11526, %t.11527, !dbg !11
  %t.11529 = mul i64 %t.11528, 4, !dbg !11
  %t.11530 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11529, !dbg !11
  %t.11531 = bitcast i8 addrspace(1)* %t.11530 to float addrspace(1)*, !dbg !11
  store float %t.11503, float addrspace(1)* %t.11531, align 4, !dbg !11
  br label %guard.skip.11524, !dbg !11
guard.skip.11524:
  br label %choose.end.11400, !dbg !11
choose.end.11400:
  %t.11532 = add i64 120, 7, !dbg !11
  %t.11533 = add i64 %t.733, 7, !dbg !11
  %t.11534 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11535 = zext i32 %t.11534 to i64, !dbg !11
  %t.11536 = mul i64 %t.11535, 128, !dbg !11
  %t.11537 = add i64 %t.11536, 120, !dbg !11
  %t.11538 = icmp ult i64 %t.11537, %out_n0, !dbg !11
  %t.11539 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11540 = zext i32 %t.11539 to i64, !dbg !11
  %t.11541 = mul i64 %t.11540, 128, !dbg !11
  %t.11542 = add i64 %t.11541, %t.733, !dbg !11
  %t.11543 = icmp ult i64 %t.11542, %out_n1, !dbg !11
  %t.11544 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11545 = zext i32 %t.11544 to i64, !dbg !11
  %t.11546 = mul i64 %t.11545, 128, !dbg !11
  %t.11547 = add i64 %t.11546, %t.11532, !dbg !11
  %t.11548 = icmp ult i64 %t.11547, %out_n0, !dbg !11
  %t.11549 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11550 = zext i32 %t.11549 to i64, !dbg !11
  %t.11551 = mul i64 %t.11550, 128, !dbg !11
  %t.11552 = add i64 %t.11551, %t.11533, !dbg !11
  %t.11553 = icmp ult i64 %t.11552, %out_n1, !dbg !11
  %t.11554 = icmp sle i64 %t.714, 120, !dbg !11
  %t.11555 = icmp slt i64 120, %t.715, !dbg !11
  %t.11556 = icmp sle i64 %t.716, %t.733, !dbg !11
  %t.11557 = icmp slt i64 %t.733, %t.717, !dbg !11
  %t.11558 = and i1 %t.11554, %t.11555, !dbg !11
  %t.11559 = and i1 %t.11558, %t.11556, !dbg !11
  %t.11560 = and i1 %t.11559, %t.11557, !dbg !11
  %t.11561 = icmp sle i64 %t.714, %t.11532, !dbg !11
  %t.11562 = icmp slt i64 %t.11532, %t.715, !dbg !11
  %t.11563 = icmp sle i64 %t.716, %t.11533, !dbg !11
  %t.11564 = icmp slt i64 %t.11533, %t.717, !dbg !11
  %t.11565 = and i1 %t.11561, %t.11562, !dbg !11
  %t.11566 = and i1 %t.11565, %t.11563, !dbg !11
  %t.11567 = and i1 %t.11566, %t.11564, !dbg !11
  %t.11568 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11569 = and i1 %t.11538, %t.11543, !dbg !11
  %t.11570 = and i1 %t.11569, %t.11548, !dbg !11
  %t.11571 = and i1 %t.11570, %t.11553, !dbg !11
  %t.11572 = and i1 %t.11571, %t.11560, !dbg !11
  %t.11573 = and i1 %t.11572, %t.11567, !dbg !11
  %t.11574 = and i1 %t.11573, %t.11568, !dbg !11
  br i1 %t.11574, label %choose.taken.11575, label %choose.missed.11576, !dbg !11
choose.taken.11575:
  %t.11578 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11579 = zext i32 %t.11578 to i64, !dbg !11
  %t.11580 = mul i64 %t.11579, 128, !dbg !11
  %t.11581 = add i64 %t.11580, 120, !dbg !11
  %t.11582 = icmp ult i64 %t.11581, %out_n0, !dbg !11
  %t.11583 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11584 = zext i32 %t.11583 to i64, !dbg !11
  %t.11585 = mul i64 %t.11584, 128, !dbg !11
  %t.11586 = add i64 %t.11585, %t.733, !dbg !11
  %t.11587 = icmp ult i64 %t.11586, %out_n1, !dbg !11
  %t.11588 = mul i64 %t.11581, %out_s0, !dbg !11
  %t.11589 = add i64 %out_off, %t.11588, !dbg !11
  %t.11590 = mul i64 %t.11586, %out_s1, !dbg !11
  %t.11591 = add i64 %t.11589, %t.11590, !dbg !11
  %t.11592 = mul i64 %t.11591, 4, !dbg !11
  %t.11593 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11592, !dbg !11
  %t.11594 = bitcast i8 addrspace(1)* %t.11593 to float addrspace(1)*, !dbg !11
  %t.11595 = load <64 x float>, <64 x float>* %acc.simd.61.slot, !dbg !11
  %t.11596 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11597 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11595, float addrspace(1)* %t.11594, <2 x i64> %t.11596, <2 x i64> %t.11597, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11577, !dbg !11
choose.missed.11576:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11598 = load <64 x float>, <64 x float>* %acc.simd.61.slot, !dbg !11
  %t.11599 = mul i64 %t.713, 32, !dbg !11
  %t.11600 = mul i64 0, 4, !dbg !11
  %t.11601 = add i64 %t.11599, %t.11600, !dbg !11
  %t.11602 = lshr i64 %t.11601, 2, !dbg !11
  %t.11603 = and i64 %t.11601, 3, !dbg !11
  %t.11604 = shl i64 %t.11602, 2, !dbg !11
  %t.11605 = add i64 %t.11604, %t.11603, !dbg !11
  %t.11606 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11605, !dbg !11
  %t.11607 = bitcast i8 addrspace(3)* %t.11606 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11598, float addrspace(3)* %t.11607, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11608 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11609 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11610 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11611 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11612 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11613 = mul i32 %t.11609, %t.11611, !dbg !11
  %t.11614 = mul i32 %t.11610, %t.11611, !dbg !11
  %t.11615 = mul i32 %t.11614, %t.11612, !dbg !11
  %t.11616 = add i32 %t.11608, %t.11613, !dbg !11
  %t.11617 = add i32 %t.11616, %t.11615, !dbg !11
  %t.11618 = zext i32 %t.11617 to i64, !dbg !11
  %t.11619 = and i64 %t.11618, 31, !dbg !11
  %t.11620 = lshr i64 %t.11618, 5, !dbg !11
  %t.11621 = add i64 %t.11619, 0, !dbg !11
  %t.11622 = lshr i64 %t.11621, 3, !dbg !11
  %t.11623 = and i64 %t.11621, 7, !dbg !11
  %t.11624 = add i64 %t.713, %t.11622, !dbg !11
  %t.11625 = mul i64 %t.11624, 32, !dbg !11
  %t.11626 = mul i64 %t.11623, 4, !dbg !11
  %t.11627 = add i64 %t.11625, %t.11626, !dbg !11
  %t.11628 = lshr i64 %t.11627, 2, !dbg !11
  %t.11629 = and i64 %t.11627, 3, !dbg !11
  %t.11630 = shl i64 %t.11628, 2, !dbg !11
  %t.11631 = add i64 %t.11630, %t.11629, !dbg !11
  %t.11632 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11631, !dbg !11
  %t.11633 = bitcast i8 addrspace(3)* %t.11632 to float addrspace(3)*, !dbg !11
  %t.11634 = add i64 120, %t.11622, !dbg !11
  %t.11635 = add i64 %t.733, %t.11623, !dbg !11
  %t.11636 = load float, float addrspace(3)* %t.11633, align 4, !dbg !11
  %t.11637 = icmp sle i64 %t.714, %t.11634, !dbg !11
  %t.11638 = icmp slt i64 %t.11634, %t.715, !dbg !11
  %t.11639 = icmp sle i64 %t.716, %t.11635, !dbg !11
  %t.11640 = icmp slt i64 %t.11635, %t.717, !dbg !11
  %t.11641 = and i1 %t.11637, %t.11638, !dbg !11
  %t.11642 = and i1 %t.11641, %t.11639, !dbg !11
  %t.11643 = and i1 %t.11642, %t.11640, !dbg !11
  %t.11644 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11645 = zext i32 %t.11644 to i64, !dbg !11
  %t.11646 = mul i64 %t.11645, 128, !dbg !11
  %t.11647 = add i64 %t.11646, %t.11634, !dbg !11
  %t.11648 = icmp ult i64 %t.11647, %out_n0, !dbg !11
  %t.11649 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11650 = zext i32 %t.11649 to i64, !dbg !11
  %t.11651 = mul i64 %t.11650, 128, !dbg !11
  %t.11652 = add i64 %t.11651, %t.11635, !dbg !11
  %t.11653 = icmp ult i64 %t.11652, %out_n1, !dbg !11
  %t.11654 = and i1 %t.11643, %t.11648, !dbg !11
  %t.11655 = and i1 %t.11654, %t.11653, !dbg !11
  br i1 %t.11655, label %guard.taken.11656, label %guard.skip.11657, !dbg !11
guard.taken.11656:
  %t.11658 = mul i64 %t.11647, %out_s0, !dbg !11
  %t.11659 = add i64 %out_off, %t.11658, !dbg !11
  %t.11660 = mul i64 %t.11652, %out_s1, !dbg !11
  %t.11661 = add i64 %t.11659, %t.11660, !dbg !11
  %t.11662 = mul i64 %t.11661, 4, !dbg !11
  %t.11663 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11662, !dbg !11
  %t.11664 = bitcast i8 addrspace(1)* %t.11663 to float addrspace(1)*, !dbg !11
  store float %t.11636, float addrspace(1)* %t.11664, align 4, !dbg !11
  br label %guard.skip.11657, !dbg !11
guard.skip.11657:
  %t.11665 = add i64 %t.11619, 32, !dbg !11
  %t.11666 = lshr i64 %t.11665, 3, !dbg !11
  %t.11667 = and i64 %t.11665, 7, !dbg !11
  %t.11668 = add i64 %t.713, %t.11666, !dbg !11
  %t.11669 = mul i64 %t.11668, 32, !dbg !11
  %t.11670 = mul i64 %t.11667, 4, !dbg !11
  %t.11671 = add i64 %t.11669, %t.11670, !dbg !11
  %t.11672 = lshr i64 %t.11671, 2, !dbg !11
  %t.11673 = and i64 %t.11671, 3, !dbg !11
  %t.11674 = shl i64 %t.11672, 2, !dbg !11
  %t.11675 = add i64 %t.11674, %t.11673, !dbg !11
  %t.11676 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11675, !dbg !11
  %t.11677 = bitcast i8 addrspace(3)* %t.11676 to float addrspace(3)*, !dbg !11
  %t.11678 = add i64 120, %t.11666, !dbg !11
  %t.11679 = add i64 %t.733, %t.11667, !dbg !11
  %t.11680 = load float, float addrspace(3)* %t.11677, align 4, !dbg !11
  %t.11681 = icmp sle i64 %t.714, %t.11678, !dbg !11
  %t.11682 = icmp slt i64 %t.11678, %t.715, !dbg !11
  %t.11683 = icmp sle i64 %t.716, %t.11679, !dbg !11
  %t.11684 = icmp slt i64 %t.11679, %t.717, !dbg !11
  %t.11685 = and i1 %t.11681, %t.11682, !dbg !11
  %t.11686 = and i1 %t.11685, %t.11683, !dbg !11
  %t.11687 = and i1 %t.11686, %t.11684, !dbg !11
  %t.11688 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11689 = zext i32 %t.11688 to i64, !dbg !11
  %t.11690 = mul i64 %t.11689, 128, !dbg !11
  %t.11691 = add i64 %t.11690, %t.11678, !dbg !11
  %t.11692 = icmp ult i64 %t.11691, %out_n0, !dbg !11
  %t.11693 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11694 = zext i32 %t.11693 to i64, !dbg !11
  %t.11695 = mul i64 %t.11694, 128, !dbg !11
  %t.11696 = add i64 %t.11695, %t.11679, !dbg !11
  %t.11697 = icmp ult i64 %t.11696, %out_n1, !dbg !11
  %t.11698 = and i1 %t.11687, %t.11692, !dbg !11
  %t.11699 = and i1 %t.11698, %t.11697, !dbg !11
  br i1 %t.11699, label %guard.taken.11700, label %guard.skip.11701, !dbg !11
guard.taken.11700:
  %t.11702 = mul i64 %t.11691, %out_s0, !dbg !11
  %t.11703 = add i64 %out_off, %t.11702, !dbg !11
  %t.11704 = mul i64 %t.11696, %out_s1, !dbg !11
  %t.11705 = add i64 %t.11703, %t.11704, !dbg !11
  %t.11706 = mul i64 %t.11705, 4, !dbg !11
  %t.11707 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11706, !dbg !11
  %t.11708 = bitcast i8 addrspace(1)* %t.11707 to float addrspace(1)*, !dbg !11
  store float %t.11680, float addrspace(1)* %t.11708, align 4, !dbg !11
  br label %guard.skip.11701, !dbg !11
guard.skip.11701:
  br label %choose.end.11577, !dbg !11
choose.end.11577:
  %t.11709 = add i64 112, 7, !dbg !11
  %t.11710 = add i64 %t.734, 7, !dbg !11
  %t.11711 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11712 = zext i32 %t.11711 to i64, !dbg !11
  %t.11713 = mul i64 %t.11712, 128, !dbg !11
  %t.11714 = add i64 %t.11713, 112, !dbg !11
  %t.11715 = icmp ult i64 %t.11714, %out_n0, !dbg !11
  %t.11716 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11717 = zext i32 %t.11716 to i64, !dbg !11
  %t.11718 = mul i64 %t.11717, 128, !dbg !11
  %t.11719 = add i64 %t.11718, %t.734, !dbg !11
  %t.11720 = icmp ult i64 %t.11719, %out_n1, !dbg !11
  %t.11721 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11722 = zext i32 %t.11721 to i64, !dbg !11
  %t.11723 = mul i64 %t.11722, 128, !dbg !11
  %t.11724 = add i64 %t.11723, %t.11709, !dbg !11
  %t.11725 = icmp ult i64 %t.11724, %out_n0, !dbg !11
  %t.11726 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11727 = zext i32 %t.11726 to i64, !dbg !11
  %t.11728 = mul i64 %t.11727, 128, !dbg !11
  %t.11729 = add i64 %t.11728, %t.11710, !dbg !11
  %t.11730 = icmp ult i64 %t.11729, %out_n1, !dbg !11
  %t.11731 = icmp sle i64 %t.714, 112, !dbg !11
  %t.11732 = icmp slt i64 112, %t.715, !dbg !11
  %t.11733 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.11734 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.11735 = and i1 %t.11731, %t.11732, !dbg !11
  %t.11736 = and i1 %t.11735, %t.11733, !dbg !11
  %t.11737 = and i1 %t.11736, %t.11734, !dbg !11
  %t.11738 = icmp sle i64 %t.714, %t.11709, !dbg !11
  %t.11739 = icmp slt i64 %t.11709, %t.715, !dbg !11
  %t.11740 = icmp sle i64 %t.716, %t.11710, !dbg !11
  %t.11741 = icmp slt i64 %t.11710, %t.717, !dbg !11
  %t.11742 = and i1 %t.11738, %t.11739, !dbg !11
  %t.11743 = and i1 %t.11742, %t.11740, !dbg !11
  %t.11744 = and i1 %t.11743, %t.11741, !dbg !11
  %t.11745 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11746 = and i1 %t.11715, %t.11720, !dbg !11
  %t.11747 = and i1 %t.11746, %t.11725, !dbg !11
  %t.11748 = and i1 %t.11747, %t.11730, !dbg !11
  %t.11749 = and i1 %t.11748, %t.11737, !dbg !11
  %t.11750 = and i1 %t.11749, %t.11744, !dbg !11
  %t.11751 = and i1 %t.11750, %t.11745, !dbg !11
  br i1 %t.11751, label %choose.taken.11752, label %choose.missed.11753, !dbg !11
choose.taken.11752:
  %t.11755 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11756 = zext i32 %t.11755 to i64, !dbg !11
  %t.11757 = mul i64 %t.11756, 128, !dbg !11
  %t.11758 = add i64 %t.11757, 112, !dbg !11
  %t.11759 = icmp ult i64 %t.11758, %out_n0, !dbg !11
  %t.11760 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11761 = zext i32 %t.11760 to i64, !dbg !11
  %t.11762 = mul i64 %t.11761, 128, !dbg !11
  %t.11763 = add i64 %t.11762, %t.734, !dbg !11
  %t.11764 = icmp ult i64 %t.11763, %out_n1, !dbg !11
  %t.11765 = mul i64 %t.11758, %out_s0, !dbg !11
  %t.11766 = add i64 %out_off, %t.11765, !dbg !11
  %t.11767 = mul i64 %t.11763, %out_s1, !dbg !11
  %t.11768 = add i64 %t.11766, %t.11767, !dbg !11
  %t.11769 = mul i64 %t.11768, 4, !dbg !11
  %t.11770 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11769, !dbg !11
  %t.11771 = bitcast i8 addrspace(1)* %t.11770 to float addrspace(1)*, !dbg !11
  %t.11772 = load <64 x float>, <64 x float>* %acc.simd.62.slot, !dbg !11
  %t.11773 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11774 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11772, float addrspace(1)* %t.11771, <2 x i64> %t.11773, <2 x i64> %t.11774, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11754, !dbg !11
choose.missed.11753:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11775 = load <64 x float>, <64 x float>* %acc.simd.62.slot, !dbg !11
  %t.11776 = mul i64 %t.713, 32, !dbg !11
  %t.11777 = mul i64 0, 4, !dbg !11
  %t.11778 = add i64 %t.11776, %t.11777, !dbg !11
  %t.11779 = lshr i64 %t.11778, 2, !dbg !11
  %t.11780 = and i64 %t.11778, 3, !dbg !11
  %t.11781 = shl i64 %t.11779, 2, !dbg !11
  %t.11782 = add i64 %t.11781, %t.11780, !dbg !11
  %t.11783 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11782, !dbg !11
  %t.11784 = bitcast i8 addrspace(3)* %t.11783 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11775, float addrspace(3)* %t.11784, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11785 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11786 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11787 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11788 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11789 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11790 = mul i32 %t.11786, %t.11788, !dbg !11
  %t.11791 = mul i32 %t.11787, %t.11788, !dbg !11
  %t.11792 = mul i32 %t.11791, %t.11789, !dbg !11
  %t.11793 = add i32 %t.11785, %t.11790, !dbg !11
  %t.11794 = add i32 %t.11793, %t.11792, !dbg !11
  %t.11795 = zext i32 %t.11794 to i64, !dbg !11
  %t.11796 = and i64 %t.11795, 31, !dbg !11
  %t.11797 = lshr i64 %t.11795, 5, !dbg !11
  %t.11798 = add i64 %t.11796, 0, !dbg !11
  %t.11799 = lshr i64 %t.11798, 3, !dbg !11
  %t.11800 = and i64 %t.11798, 7, !dbg !11
  %t.11801 = add i64 %t.713, %t.11799, !dbg !11
  %t.11802 = mul i64 %t.11801, 32, !dbg !11
  %t.11803 = mul i64 %t.11800, 4, !dbg !11
  %t.11804 = add i64 %t.11802, %t.11803, !dbg !11
  %t.11805 = lshr i64 %t.11804, 2, !dbg !11
  %t.11806 = and i64 %t.11804, 3, !dbg !11
  %t.11807 = shl i64 %t.11805, 2, !dbg !11
  %t.11808 = add i64 %t.11807, %t.11806, !dbg !11
  %t.11809 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11808, !dbg !11
  %t.11810 = bitcast i8 addrspace(3)* %t.11809 to float addrspace(3)*, !dbg !11
  %t.11811 = add i64 112, %t.11799, !dbg !11
  %t.11812 = add i64 %t.734, %t.11800, !dbg !11
  %t.11813 = load float, float addrspace(3)* %t.11810, align 4, !dbg !11
  %t.11814 = icmp sle i64 %t.714, %t.11811, !dbg !11
  %t.11815 = icmp slt i64 %t.11811, %t.715, !dbg !11
  %t.11816 = icmp sle i64 %t.716, %t.11812, !dbg !11
  %t.11817 = icmp slt i64 %t.11812, %t.717, !dbg !11
  %t.11818 = and i1 %t.11814, %t.11815, !dbg !11
  %t.11819 = and i1 %t.11818, %t.11816, !dbg !11
  %t.11820 = and i1 %t.11819, %t.11817, !dbg !11
  %t.11821 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11822 = zext i32 %t.11821 to i64, !dbg !11
  %t.11823 = mul i64 %t.11822, 128, !dbg !11
  %t.11824 = add i64 %t.11823, %t.11811, !dbg !11
  %t.11825 = icmp ult i64 %t.11824, %out_n0, !dbg !11
  %t.11826 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11827 = zext i32 %t.11826 to i64, !dbg !11
  %t.11828 = mul i64 %t.11827, 128, !dbg !11
  %t.11829 = add i64 %t.11828, %t.11812, !dbg !11
  %t.11830 = icmp ult i64 %t.11829, %out_n1, !dbg !11
  %t.11831 = and i1 %t.11820, %t.11825, !dbg !11
  %t.11832 = and i1 %t.11831, %t.11830, !dbg !11
  br i1 %t.11832, label %guard.taken.11833, label %guard.skip.11834, !dbg !11
guard.taken.11833:
  %t.11835 = mul i64 %t.11824, %out_s0, !dbg !11
  %t.11836 = add i64 %out_off, %t.11835, !dbg !11
  %t.11837 = mul i64 %t.11829, %out_s1, !dbg !11
  %t.11838 = add i64 %t.11836, %t.11837, !dbg !11
  %t.11839 = mul i64 %t.11838, 4, !dbg !11
  %t.11840 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11839, !dbg !11
  %t.11841 = bitcast i8 addrspace(1)* %t.11840 to float addrspace(1)*, !dbg !11
  store float %t.11813, float addrspace(1)* %t.11841, align 4, !dbg !11
  br label %guard.skip.11834, !dbg !11
guard.skip.11834:
  %t.11842 = add i64 %t.11796, 32, !dbg !11
  %t.11843 = lshr i64 %t.11842, 3, !dbg !11
  %t.11844 = and i64 %t.11842, 7, !dbg !11
  %t.11845 = add i64 %t.713, %t.11843, !dbg !11
  %t.11846 = mul i64 %t.11845, 32, !dbg !11
  %t.11847 = mul i64 %t.11844, 4, !dbg !11
  %t.11848 = add i64 %t.11846, %t.11847, !dbg !11
  %t.11849 = lshr i64 %t.11848, 2, !dbg !11
  %t.11850 = and i64 %t.11848, 3, !dbg !11
  %t.11851 = shl i64 %t.11849, 2, !dbg !11
  %t.11852 = add i64 %t.11851, %t.11850, !dbg !11
  %t.11853 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11852, !dbg !11
  %t.11854 = bitcast i8 addrspace(3)* %t.11853 to float addrspace(3)*, !dbg !11
  %t.11855 = add i64 112, %t.11843, !dbg !11
  %t.11856 = add i64 %t.734, %t.11844, !dbg !11
  %t.11857 = load float, float addrspace(3)* %t.11854, align 4, !dbg !11
  %t.11858 = icmp sle i64 %t.714, %t.11855, !dbg !11
  %t.11859 = icmp slt i64 %t.11855, %t.715, !dbg !11
  %t.11860 = icmp sle i64 %t.716, %t.11856, !dbg !11
  %t.11861 = icmp slt i64 %t.11856, %t.717, !dbg !11
  %t.11862 = and i1 %t.11858, %t.11859, !dbg !11
  %t.11863 = and i1 %t.11862, %t.11860, !dbg !11
  %t.11864 = and i1 %t.11863, %t.11861, !dbg !11
  %t.11865 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11866 = zext i32 %t.11865 to i64, !dbg !11
  %t.11867 = mul i64 %t.11866, 128, !dbg !11
  %t.11868 = add i64 %t.11867, %t.11855, !dbg !11
  %t.11869 = icmp ult i64 %t.11868, %out_n0, !dbg !11
  %t.11870 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11871 = zext i32 %t.11870 to i64, !dbg !11
  %t.11872 = mul i64 %t.11871, 128, !dbg !11
  %t.11873 = add i64 %t.11872, %t.11856, !dbg !11
  %t.11874 = icmp ult i64 %t.11873, %out_n1, !dbg !11
  %t.11875 = and i1 %t.11864, %t.11869, !dbg !11
  %t.11876 = and i1 %t.11875, %t.11874, !dbg !11
  br i1 %t.11876, label %guard.taken.11877, label %guard.skip.11878, !dbg !11
guard.taken.11877:
  %t.11879 = mul i64 %t.11868, %out_s0, !dbg !11
  %t.11880 = add i64 %out_off, %t.11879, !dbg !11
  %t.11881 = mul i64 %t.11873, %out_s1, !dbg !11
  %t.11882 = add i64 %t.11880, %t.11881, !dbg !11
  %t.11883 = mul i64 %t.11882, 4, !dbg !11
  %t.11884 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11883, !dbg !11
  %t.11885 = bitcast i8 addrspace(1)* %t.11884 to float addrspace(1)*, !dbg !11
  store float %t.11857, float addrspace(1)* %t.11885, align 4, !dbg !11
  br label %guard.skip.11878, !dbg !11
guard.skip.11878:
  br label %choose.end.11754, !dbg !11
choose.end.11754:
  %t.11886 = add i64 120, 7, !dbg !11
  %t.11887 = add i64 %t.734, 7, !dbg !11
  %t.11888 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11889 = zext i32 %t.11888 to i64, !dbg !11
  %t.11890 = mul i64 %t.11889, 128, !dbg !11
  %t.11891 = add i64 %t.11890, 120, !dbg !11
  %t.11892 = icmp ult i64 %t.11891, %out_n0, !dbg !11
  %t.11893 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11894 = zext i32 %t.11893 to i64, !dbg !11
  %t.11895 = mul i64 %t.11894, 128, !dbg !11
  %t.11896 = add i64 %t.11895, %t.734, !dbg !11
  %t.11897 = icmp ult i64 %t.11896, %out_n1, !dbg !11
  %t.11898 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11899 = zext i32 %t.11898 to i64, !dbg !11
  %t.11900 = mul i64 %t.11899, 128, !dbg !11
  %t.11901 = add i64 %t.11900, %t.11886, !dbg !11
  %t.11902 = icmp ult i64 %t.11901, %out_n0, !dbg !11
  %t.11903 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11904 = zext i32 %t.11903 to i64, !dbg !11
  %t.11905 = mul i64 %t.11904, 128, !dbg !11
  %t.11906 = add i64 %t.11905, %t.11887, !dbg !11
  %t.11907 = icmp ult i64 %t.11906, %out_n1, !dbg !11
  %t.11908 = icmp sle i64 %t.714, 120, !dbg !11
  %t.11909 = icmp slt i64 120, %t.715, !dbg !11
  %t.11910 = icmp sle i64 %t.716, %t.734, !dbg !11
  %t.11911 = icmp slt i64 %t.734, %t.717, !dbg !11
  %t.11912 = and i1 %t.11908, %t.11909, !dbg !11
  %t.11913 = and i1 %t.11912, %t.11910, !dbg !11
  %t.11914 = and i1 %t.11913, %t.11911, !dbg !11
  %t.11915 = icmp sle i64 %t.714, %t.11886, !dbg !11
  %t.11916 = icmp slt i64 %t.11886, %t.715, !dbg !11
  %t.11917 = icmp sle i64 %t.716, %t.11887, !dbg !11
  %t.11918 = icmp slt i64 %t.11887, %t.717, !dbg !11
  %t.11919 = and i1 %t.11915, %t.11916, !dbg !11
  %t.11920 = and i1 %t.11919, %t.11917, !dbg !11
  %t.11921 = and i1 %t.11920, %t.11918, !dbg !11
  %t.11922 = icmp eq i64 %out_s1, 1, !dbg !11
  %t.11923 = and i1 %t.11892, %t.11897, !dbg !11
  %t.11924 = and i1 %t.11923, %t.11902, !dbg !11
  %t.11925 = and i1 %t.11924, %t.11907, !dbg !11
  %t.11926 = and i1 %t.11925, %t.11914, !dbg !11
  %t.11927 = and i1 %t.11926, %t.11921, !dbg !11
  %t.11928 = and i1 %t.11927, %t.11922, !dbg !11
  br i1 %t.11928, label %choose.taken.11929, label %choose.missed.11930, !dbg !11
choose.taken.11929:
  %t.11932 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11933 = zext i32 %t.11932 to i64, !dbg !11
  %t.11934 = mul i64 %t.11933, 128, !dbg !11
  %t.11935 = add i64 %t.11934, 120, !dbg !11
  %t.11936 = icmp ult i64 %t.11935, %out_n0, !dbg !11
  %t.11937 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.11938 = zext i32 %t.11937 to i64, !dbg !11
  %t.11939 = mul i64 %t.11938, 128, !dbg !11
  %t.11940 = add i64 %t.11939, %t.734, !dbg !11
  %t.11941 = icmp ult i64 %t.11940, %out_n1, !dbg !11
  %t.11942 = mul i64 %t.11935, %out_s0, !dbg !11
  %t.11943 = add i64 %out_off, %t.11942, !dbg !11
  %t.11944 = mul i64 %t.11940, %out_s1, !dbg !11
  %t.11945 = add i64 %t.11943, %t.11944, !dbg !11
  %t.11946 = mul i64 %t.11945, 4, !dbg !11
  %t.11947 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.11946, !dbg !11
  %t.11948 = bitcast i8 addrspace(1)* %t.11947 to float addrspace(1)*, !dbg !11
  %t.11949 = load <64 x float>, <64 x float>* %acc.simd.63.slot, !dbg !11
  %t.11950 = insertelement <2 x i64> <i64 undef, i64 8>, i64 %out_s0, i32 0, !dbg !11
  %t.11951 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %out_s0, i32 1, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %t.11949, float addrspace(1)* %t.11948, <2 x i64> %t.11950, <2 x i64> %t.11951, <2 x i64> zeroinitializer), !dbg !11
  br label %choose.end.11931, !dbg !11
choose.missed.11930:
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11952 = load <64 x float>, <64 x float>* %acc.simd.63.slot, !dbg !11
  %t.11953 = mul i64 %t.713, 32, !dbg !11
  %t.11954 = mul i64 0, 4, !dbg !11
  %t.11955 = add i64 %t.11953, %t.11954, !dbg !11
  %t.11956 = lshr i64 %t.11955, 2, !dbg !11
  %t.11957 = and i64 %t.11955, 3, !dbg !11
  %t.11958 = shl i64 %t.11956, 2, !dbg !11
  %t.11959 = add i64 %t.11958, %t.11957, !dbg !11
  %t.11960 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11959, !dbg !11
  %t.11961 = bitcast i8 addrspace(3)* %t.11960 to float addrspace(3)*, !dbg !11
  call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %t.11952, float addrspace(3)* %t.11961, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer), !dbg !11
  call void @air.simdgroup.barrier(i32 3, i32 5, i32 3), !dbg !11
  %t.11962 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.11963 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.11964 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.11965 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.11966 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.11967 = mul i32 %t.11963, %t.11965, !dbg !11
  %t.11968 = mul i32 %t.11964, %t.11965, !dbg !11
  %t.11969 = mul i32 %t.11968, %t.11966, !dbg !11
  %t.11970 = add i32 %t.11962, %t.11967, !dbg !11
  %t.11971 = add i32 %t.11970, %t.11969, !dbg !11
  %t.11972 = zext i32 %t.11971 to i64, !dbg !11
  %t.11973 = and i64 %t.11972, 31, !dbg !11
  %t.11974 = lshr i64 %t.11972, 5, !dbg !11
  %t.11975 = add i64 %t.11973, 0, !dbg !11
  %t.11976 = lshr i64 %t.11975, 3, !dbg !11
  %t.11977 = and i64 %t.11975, 7, !dbg !11
  %t.11978 = add i64 %t.713, %t.11976, !dbg !11
  %t.11979 = mul i64 %t.11978, 32, !dbg !11
  %t.11980 = mul i64 %t.11977, 4, !dbg !11
  %t.11981 = add i64 %t.11979, %t.11980, !dbg !11
  %t.11982 = lshr i64 %t.11981, 2, !dbg !11
  %t.11983 = and i64 %t.11981, 3, !dbg !11
  %t.11984 = shl i64 %t.11982, 2, !dbg !11
  %t.11985 = add i64 %t.11984, %t.11983, !dbg !11
  %t.11986 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.11985, !dbg !11
  %t.11987 = bitcast i8 addrspace(3)* %t.11986 to float addrspace(3)*, !dbg !11
  %t.11988 = add i64 120, %t.11976, !dbg !11
  %t.11989 = add i64 %t.734, %t.11977, !dbg !11
  %t.11990 = load float, float addrspace(3)* %t.11987, align 4, !dbg !11
  %t.11991 = icmp sle i64 %t.714, %t.11988, !dbg !11
  %t.11992 = icmp slt i64 %t.11988, %t.715, !dbg !11
  %t.11993 = icmp sle i64 %t.716, %t.11989, !dbg !11
  %t.11994 = icmp slt i64 %t.11989, %t.717, !dbg !11
  %t.11995 = and i1 %t.11991, %t.11992, !dbg !11
  %t.11996 = and i1 %t.11995, %t.11993, !dbg !11
  %t.11997 = and i1 %t.11996, %t.11994, !dbg !11
  %t.11998 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.11999 = zext i32 %t.11998 to i64, !dbg !11
  %t.12000 = mul i64 %t.11999, 128, !dbg !11
  %t.12001 = add i64 %t.12000, %t.11988, !dbg !11
  %t.12002 = icmp ult i64 %t.12001, %out_n0, !dbg !11
  %t.12003 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.12004 = zext i32 %t.12003 to i64, !dbg !11
  %t.12005 = mul i64 %t.12004, 128, !dbg !11
  %t.12006 = add i64 %t.12005, %t.11989, !dbg !11
  %t.12007 = icmp ult i64 %t.12006, %out_n1, !dbg !11
  %t.12008 = and i1 %t.11997, %t.12002, !dbg !11
  %t.12009 = and i1 %t.12008, %t.12007, !dbg !11
  br i1 %t.12009, label %guard.taken.12010, label %guard.skip.12011, !dbg !11
guard.taken.12010:
  %t.12012 = mul i64 %t.12001, %out_s0, !dbg !11
  %t.12013 = add i64 %out_off, %t.12012, !dbg !11
  %t.12014 = mul i64 %t.12006, %out_s1, !dbg !11
  %t.12015 = add i64 %t.12013, %t.12014, !dbg !11
  %t.12016 = mul i64 %t.12015, 4, !dbg !11
  %t.12017 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.12016, !dbg !11
  %t.12018 = bitcast i8 addrspace(1)* %t.12017 to float addrspace(1)*, !dbg !11
  store float %t.11990, float addrspace(1)* %t.12018, align 4, !dbg !11
  br label %guard.skip.12011, !dbg !11
guard.skip.12011:
  %t.12019 = add i64 %t.11973, 32, !dbg !11
  %t.12020 = lshr i64 %t.12019, 3, !dbg !11
  %t.12021 = and i64 %t.12019, 7, !dbg !11
  %t.12022 = add i64 %t.713, %t.12020, !dbg !11
  %t.12023 = mul i64 %t.12022, 32, !dbg !11
  %t.12024 = mul i64 %t.12021, 4, !dbg !11
  %t.12025 = add i64 %t.12023, %t.12024, !dbg !11
  %t.12026 = lshr i64 %t.12025, 2, !dbg !11
  %t.12027 = and i64 %t.12025, 3, !dbg !11
  %t.12028 = shl i64 %t.12026, 2, !dbg !11
  %t.12029 = add i64 %t.12028, %t.12027, !dbg !11
  %t.12030 = getelementptr i8, i8 addrspace(3)* bitcast ([1024 x i8] addrspace(3)* @krn.scratch.699 to i8 addrspace(3)*), i64 %t.12029, !dbg !11
  %t.12031 = bitcast i8 addrspace(3)* %t.12030 to float addrspace(3)*, !dbg !11
  %t.12032 = add i64 120, %t.12020, !dbg !11
  %t.12033 = add i64 %t.734, %t.12021, !dbg !11
  %t.12034 = load float, float addrspace(3)* %t.12031, align 4, !dbg !11
  %t.12035 = icmp sle i64 %t.714, %t.12032, !dbg !11
  %t.12036 = icmp slt i64 %t.12032, %t.715, !dbg !11
  %t.12037 = icmp sle i64 %t.716, %t.12033, !dbg !11
  %t.12038 = icmp slt i64 %t.12033, %t.717, !dbg !11
  %t.12039 = and i1 %t.12035, %t.12036, !dbg !11
  %t.12040 = and i1 %t.12039, %t.12037, !dbg !11
  %t.12041 = and i1 %t.12040, %t.12038, !dbg !11
  %t.12042 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !11
  %t.12043 = zext i32 %t.12042 to i64, !dbg !11
  %t.12044 = mul i64 %t.12043, 128, !dbg !11
  %t.12045 = add i64 %t.12044, %t.12032, !dbg !11
  %t.12046 = icmp ult i64 %t.12045, %out_n0, !dbg !11
  %t.12047 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.12048 = zext i32 %t.12047 to i64, !dbg !11
  %t.12049 = mul i64 %t.12048, 128, !dbg !11
  %t.12050 = add i64 %t.12049, %t.12033, !dbg !11
  %t.12051 = icmp ult i64 %t.12050, %out_n1, !dbg !11
  %t.12052 = and i1 %t.12041, %t.12046, !dbg !11
  %t.12053 = and i1 %t.12052, %t.12051, !dbg !11
  br i1 %t.12053, label %guard.taken.12054, label %guard.skip.12055, !dbg !11
guard.taken.12054:
  %t.12056 = mul i64 %t.12045, %out_s0, !dbg !11
  %t.12057 = add i64 %out_off, %t.12056, !dbg !11
  %t.12058 = mul i64 %t.12050, %out_s1, !dbg !11
  %t.12059 = add i64 %t.12057, %t.12058, !dbg !11
  %t.12060 = mul i64 %t.12059, 4, !dbg !11
  %t.12061 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.12060, !dbg !11
  %t.12062 = bitcast i8 addrspace(1)* %t.12061 to float addrspace(1)*, !dbg !11
  store float %t.12034, float addrspace(1)* %t.12062, align 4, !dbg !11
  br label %guard.skip.12055, !dbg !11
guard.skip.12055:
  br label %choose.end.11931, !dbg !11
choose.end.11931:
  ret void, !dbg !6
}
!air.kernel = !{!21}
!air.version = !{!22}
!air.language_version = !{!23}
!air.compile_options = !{!24, !25}
!llvm.module.flags = !{!26, !27, !28, !29, !30, !31, !32}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_016_matmul_with_transposed_a/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_016_matmul_with_transposed_a")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "matmul", scope: !1, file: !1, line: 12, type: !4, scopeLine: 12, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 12, column: 1, scope: !5)
!7 = !DILocation(line: 14, column: 5, scope: !5)
!8 = !DILocation(line: 15, column: 5, scope: !5)
!9 = !DILocation(line: 16, column: 9, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 17, column: 5, scope: !5)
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
