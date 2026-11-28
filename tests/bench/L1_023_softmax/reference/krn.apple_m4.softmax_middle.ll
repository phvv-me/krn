; krn 0.0.1, kernel softmax_middle, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.stage.148 = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.148.valid = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.199 = internal addrspace(3) global [256 x i8] undef, align 16
@krn.stage.199.valid = internal addrspace(3) global [256 x i8] undef, align 16
declare void @air.wg.barrier(i32, i32, i32)
declare float @air.exp.f32(float)

define void @softmax_middle(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* readonly nocapture %peak, i8 addrspace(1)* readonly nocapture %total, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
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
  %peak_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %peak_n0.slot = getelementptr i64, i64 addrspace(2)* %peak_n0.base, i64 7
  %peak_n0 = load i64, i64 addrspace(2)* %peak_n0.slot, align 8
  %peak_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %peak_n1.slot = getelementptr i64, i64 addrspace(2)* %peak_n1.base, i64 8
  %peak_n1 = load i64, i64 addrspace(2)* %peak_n1.slot, align 8
  %peak_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %peak_n2.slot = getelementptr i64, i64 addrspace(2)* %peak_n2.base, i64 9
  %peak_n2 = load i64, i64 addrspace(2)* %peak_n2.slot, align 8
  %peak_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %peak_off.slot = getelementptr i64, i64 addrspace(2)* %peak_off.base, i64 13
  %peak_off = load i64, i64 addrspace(2)* %peak_off.slot, align 8
  %total_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %total_n0.slot = getelementptr i64, i64 addrspace(2)* %total_n0.base, i64 14
  %total_n0 = load i64, i64 addrspace(2)* %total_n0.slot, align 8
  %total_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %total_n1.slot = getelementptr i64, i64 addrspace(2)* %total_n1.base, i64 15
  %total_n1 = load i64, i64 addrspace(2)* %total_n1.slot, align 8
  %total_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %total_n2.slot = getelementptr i64, i64 addrspace(2)* %total_n2.base, i64 16
  %total_n2 = load i64, i64 addrspace(2)* %total_n2.slot, align 8
  %total_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %total_off.slot = getelementptr i64, i64 addrspace(2)* %total_off.base, i64 20
  %total_off = load i64, i64 addrspace(2)* %total_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 21
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 22
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n2.slot = getelementptr i64, i64 addrspace(2)* %out_n2.base, i64 23
  %out_n2 = load i64, i64 addrspace(2)* %out_n2.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 27
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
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
  %krn.count.98.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.141.slot = alloca i64, !dbg !6
  %krn.count.160.slot = alloca i64, !dbg !6
  %krn.count.211.slot = alloca i64, !dbg !6
  %krn.count.261.slot = alloca i64, !dbg !6
  %top.slot = alloca [1 x float], !dbg !6
  %top.valid.slot = alloca [1 x i1], !dbg !6
  %norm.slot = alloca [1 x float], !dbg !6
  %norm.valid.slot = alloca [1 x i1], !dbg !6
  %top.local = bitcast [1 x float]* %top.slot to float*, !dbg !6
  %top.valid.local = bitcast [1 x i1]* %top.valid.slot to i1*, !dbg !6
  %norm.local = bitcast [1 x float]* %norm.slot to float*, !dbg !6
  %norm.valid.local = bitcast [1 x i1]* %norm.valid.slot to i1*, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  store i32 %t.1, i32* %_element_2.slot, !dbg !7
  %t.2 = load i32, i32* %_element_2.slot, !dbg !8
  store i32 %t.2, i32* %b.slot, !dbg !8
  %t.3 = icmp slt i64 0, 0, !dbg !9
  %t.4 = sub i64 0, 0, !dbg !9
  %t.5 = select i1 %t.3, i64 %t.4, i64 0, !dbg !9
  %t.6 = sub i64 %peak_n1, 0, !dbg !9
  %t.7 = icmp slt i64 1, %t.6, !dbg !9
  %t.8 = select i1 %t.7, i64 1, i64 %t.6, !dbg !9
  %t.9 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.10 = zext i32 %t.9 to i64, !dbg !9
  %t.11 = mul i64 %t.10, 64, !dbg !9
  %t.12 = icmp slt i64 %t.11, 0, !dbg !9
  %t.13 = sub i64 0, %t.11, !dbg !9
  %t.14 = select i1 %t.12, i64 %t.13, i64 0, !dbg !9
  %t.15 = sub i64 %peak_n2, %t.11, !dbg !9
  %t.16 = icmp slt i64 64, %t.15, !dbg !9
  %t.17 = select i1 %t.16, i64 64, i64 %t.15, !dbg !9
  store i64 %t.5, i64* %top.box0.low.slot, !dbg !9
  store i64 %t.8, i64* %top.box0.high.slot, !dbg !9
  store i64 %t.14, i64* %top.box1.low.slot, !dbg !9
  store i64 %t.17, i64* %top.box1.high.slot, !dbg !9
  %t.18 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.21 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.22 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.23 = mul i32 %t.19, %t.21, !dbg !9
  %t.24 = mul i32 %t.20, %t.21, !dbg !9
  %t.25 = mul i32 %t.24, %t.22, !dbg !9
  %t.26 = add i32 %t.18, %t.23, !dbg !9
  %t.27 = add i32 %t.26, %t.25, !dbg !9
  %t.28 = zext i32 %t.27 to i64, !dbg !9
  store i64 0, i64* %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !9
count.head.30:
  %t.33 = load i64, i64* %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, 1, !dbg !9
  br i1 %t.34, label %count.body.31, label %count.end.32, !dbg !9
count.body.31:
  %t.35 = load i64, i64* %krn.count.29.slot, !dbg !9
  %t.36 = mul i64 %t.35, 128, !dbg !9
  %t.37 = add i64 %t.28, %t.36, !dbg !9
  %t.38 = icmp ult i64 %t.37, 64, !dbg !9
  %t.39 = select i1 %t.38, i64 %t.37, i64 63, !dbg !9
  %t.40 = urem i64 %t.39, 64, !dbg !9
  %t.41 = udiv i64 %t.39, 64, !dbg !9
  %t.42 = load i32, i32* %b.slot, !dbg !9
  %t.43 = zext i32 %t.42 to i64, !dbg !9
  %t.44 = icmp ult i64 %t.43, %peak_n0, !dbg !9
  %t.45 = add i64 0, %t.41, !dbg !9
  %t.46 = icmp ult i64 %t.45, %peak_n1, !dbg !9
  %t.47 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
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
  %t.63 = mul i64 %t.62, 4, !dbg !9
  %t.64 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.63, !dbg !9
  %t.65 = bitcast i8 addrspace(1)* %t.64 to float addrspace(1)*, !dbg !9
  %t.66 = load float, float addrspace(1)* %t.65, align 4, !dbg !9
  br label %tile.end.56, !dbg !9
tile.miss.55:
  br label %tile.end.56, !dbg !9
tile.end.56:
  %t.67 = phi float [ %t.66, %tile.load.54 ], [ 0x0000000000000000, %tile.miss.55 ], !dbg !9
  %t.68 = getelementptr float, float* %top.local, i64 %t.35, !dbg !9
  store float %t.67, float* %t.68, align 4, !dbg !9
  %t.69 = getelementptr i1, i1* %top.valid.local, i64 %t.35, !dbg !9
  store i1 %t.53, i1* %t.69, align 1, !dbg !9
  %t.70 = load i64, i64* %krn.count.29.slot, !dbg !9
  %t.71 = add i64 %t.70, 1, !dbg !9
  store i64 %t.71, i64* %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !10
count.end.32:
  %t.72 = icmp slt i64 0, 0, !dbg !11
  %t.73 = sub i64 0, 0, !dbg !11
  %t.74 = select i1 %t.72, i64 %t.73, i64 0, !dbg !11
  %t.75 = sub i64 %total_n1, 0, !dbg !11
  %t.76 = icmp slt i64 1, %t.75, !dbg !11
  %t.77 = select i1 %t.76, i64 1, i64 %t.75, !dbg !11
  %t.78 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.79 = zext i32 %t.78 to i64, !dbg !11
  %t.80 = mul i64 %t.79, 64, !dbg !11
  %t.81 = icmp slt i64 %t.80, 0, !dbg !11
  %t.82 = sub i64 0, %t.80, !dbg !11
  %t.83 = select i1 %t.81, i64 %t.82, i64 0, !dbg !11
  %t.84 = sub i64 %total_n2, %t.80, !dbg !11
  %t.85 = icmp slt i64 64, %t.84, !dbg !11
  %t.86 = select i1 %t.85, i64 64, i64 %t.84, !dbg !11
  store i64 %t.74, i64* %norm.box0.low.slot, !dbg !11
  store i64 %t.77, i64* %norm.box0.high.slot, !dbg !11
  store i64 %t.83, i64* %norm.box1.low.slot, !dbg !11
  store i64 %t.86, i64* %norm.box1.high.slot, !dbg !11
  %t.87 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.88 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.89 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.90 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.91 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.92 = mul i32 %t.88, %t.90, !dbg !11
  %t.93 = mul i32 %t.89, %t.90, !dbg !11
  %t.94 = mul i32 %t.93, %t.91, !dbg !11
  %t.95 = add i32 %t.87, %t.92, !dbg !11
  %t.96 = add i32 %t.95, %t.94, !dbg !11
  %t.97 = zext i32 %t.96 to i64, !dbg !11
  store i64 0, i64* %krn.count.98.slot, !dbg !11
  br label %count.head.99, !dbg !11
count.head.99:
  %t.102 = load i64, i64* %krn.count.98.slot, !dbg !11
  %t.103 = icmp slt i64 %t.102, 1, !dbg !11
  br i1 %t.103, label %count.body.100, label %count.end.101, !dbg !11
count.body.100:
  %t.104 = load i64, i64* %krn.count.98.slot, !dbg !11
  %t.105 = mul i64 %t.104, 128, !dbg !11
  %t.106 = add i64 %t.97, %t.105, !dbg !11
  %t.107 = icmp ult i64 %t.106, 64, !dbg !11
  %t.108 = select i1 %t.107, i64 %t.106, i64 63, !dbg !11
  %t.109 = urem i64 %t.108, 64, !dbg !11
  %t.110 = udiv i64 %t.108, 64, !dbg !11
  %t.111 = load i32, i32* %b.slot, !dbg !11
  %t.112 = zext i32 %t.111 to i64, !dbg !11
  %t.113 = icmp ult i64 %t.112, %total_n0, !dbg !11
  %t.114 = add i64 0, %t.110, !dbg !11
  %t.115 = icmp ult i64 %t.114, %total_n1, !dbg !11
  %t.116 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.117 = zext i32 %t.116 to i64, !dbg !11
  %t.118 = mul i64 %t.117, 64, !dbg !11
  %t.119 = add i64 %t.118, %t.109, !dbg !11
  %t.120 = icmp ult i64 %t.119, %total_n2, !dbg !11
  %t.121 = and i1 %t.113, %t.115, !dbg !11
  %t.122 = and i1 %t.121, %t.120, !dbg !11
  br i1 %t.122, label %tile.load.123, label %tile.miss.124, !dbg !11
tile.load.123:
  %t.126 = mul i64 %t.112, %total_s0, !dbg !11
  %t.127 = add i64 %total_off, %t.126, !dbg !11
  %t.128 = mul i64 %t.114, %total_s1, !dbg !11
  %t.129 = add i64 %t.127, %t.128, !dbg !11
  %t.130 = mul i64 %t.119, %total_s2, !dbg !11
  %t.131 = add i64 %t.129, %t.130, !dbg !11
  %t.132 = mul i64 %t.131, 4, !dbg !11
  %t.133 = getelementptr i8, i8 addrspace(1)* %total, i64 %t.132, !dbg !11
  %t.134 = bitcast i8 addrspace(1)* %t.133 to float addrspace(1)*, !dbg !11
  %t.135 = load float, float addrspace(1)* %t.134, align 4, !dbg !11
  br label %tile.end.125, !dbg !11
tile.miss.124:
  br label %tile.end.125, !dbg !11
tile.end.125:
  %t.136 = phi float [ %t.135, %tile.load.123 ], [ 0x0000000000000000, %tile.miss.124 ], !dbg !11
  %t.137 = getelementptr float, float* %norm.local, i64 %t.104, !dbg !11
  store float %t.136, float* %t.137, align 4, !dbg !11
  %t.138 = getelementptr i1, i1* %norm.valid.local, i64 %t.104, !dbg !11
  store i1 %t.122, i1* %t.138, align 1, !dbg !11
  %t.139 = load i64, i64* %krn.count.98.slot, !dbg !11
  %t.140 = add i64 %t.139, 1, !dbg !11
  store i64 %t.140, i64* %krn.count.98.slot, !dbg !11
  br label %count.head.99, !dbg !10
count.end.101:
  store i64 0, i64* %krn.count.141.slot, !dbg !12
  br label %for.head.142, !dbg !12
for.head.142:
  %t.145 = load i64, i64* %krn.count.141.slot, !dbg !12
  %t.146 = icmp slt i64 %t.145, %x_n1, !dbg !12
  br i1 %t.146, label %for.body.143, label %for.end.144, !dbg !12
for.body.143:
  %t.147 = load i64, i64* %krn.count.141.slot, !dbg !12
  store i64 %t.147, i64* %r_start.slot, !dbg !12
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.149 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.150 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.151 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.152 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.153 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.154 = mul i32 %t.150, %t.152, !dbg !13
  %t.155 = mul i32 %t.151, %t.152, !dbg !13
  %t.156 = mul i32 %t.155, %t.153, !dbg !13
  %t.157 = add i32 %t.149, %t.154, !dbg !13
  %t.158 = add i32 %t.157, %t.156, !dbg !13
  %t.159 = zext i32 %t.158 to i64, !dbg !13
  store i64 0, i64* %krn.count.160.slot, !dbg !13
  br label %count.head.161, !dbg !13
count.head.161:
  %t.164 = load i64, i64* %krn.count.160.slot, !dbg !13
  %t.165 = icmp slt i64 %t.164, 1, !dbg !13
  br i1 %t.165, label %count.body.162, label %count.end.163, !dbg !13
count.body.162:
  %t.166 = load i64, i64* %krn.count.160.slot, !dbg !13
  %t.167 = mul i64 %t.166, 128, !dbg !13
  %t.168 = add i64 %t.159, %t.167, !dbg !13
  %t.169 = icmp ult i64 %t.168, 64, !dbg !13
  %t.170 = select i1 %t.169, i64 %t.168, i64 63, !dbg !13
  %t.171 = urem i64 %t.170, 64, !dbg !13
  %t.172 = udiv i64 %t.170, 64, !dbg !13
  %t.173 = getelementptr float, float* %top.local, i64 %t.166, !dbg !13
  %t.174 = getelementptr i1, i1* %top.valid.local, i64 %t.166, !dbg !13
  %t.175 = load float, float* %t.173, align 4, !dbg !13
  %t.176 = load i1, i1* %t.174, align 1, !dbg !13
  br i1 %t.169, label %stage.store.177, label %stage.skip.178, !dbg !13
stage.store.177:
  %t.179 = mul i64 %t.172, 256, !dbg !13
  %t.180 = mul i64 %t.171, 4, !dbg !13
  %t.181 = add i64 %t.179, %t.180, !dbg !13
  %t.182 = lshr i64 %t.181, 2, !dbg !13
  %t.183 = and i64 %t.181, 3, !dbg !13
  %t.184 = shl i64 %t.182, 2, !dbg !13
  %t.185 = add i64 %t.184, %t.183, !dbg !13
  %t.186 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.148 to i8 addrspace(3)*), i64 %t.185, !dbg !13
  %t.187 = bitcast i8 addrspace(3)* %t.186 to float addrspace(3)*, !dbg !13
  store float %t.175, float addrspace(3)* %t.187, align 4, !dbg !13
  %t.188 = mul i64 %t.172, 256, !dbg !13
  %t.189 = mul i64 %t.171, 4, !dbg !13
  %t.190 = add i64 %t.188, %t.189, !dbg !13
  %t.191 = lshr i64 %t.190, 2, !dbg !13
  %t.192 = and i64 %t.190, 3, !dbg !13
  %t.193 = shl i64 %t.191, 2, !dbg !13
  %t.194 = add i64 %t.193, %t.192, !dbg !13
  %t.195 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.148.valid to i8 addrspace(3)*), i64 %t.194, !dbg !13
  %t.196 = bitcast i8 addrspace(3)* %t.195 to i1 addrspace(3)*, !dbg !13
  store i1 %t.176, i1 addrspace(3)* %t.196, align 1, !dbg !13
  br label %stage.skip.178, !dbg !13
stage.skip.178:
  %t.197 = load i64, i64* %krn.count.160.slot, !dbg !13
  %t.198 = add i64 %t.197, 1, !dbg !13
  store i64 %t.198, i64* %krn.count.160.slot, !dbg !13
  br label %count.head.161, !dbg !10
count.end.163:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.200 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.201 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.202 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.203 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.204 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.205 = mul i32 %t.201, %t.203, !dbg !13
  %t.206 = mul i32 %t.202, %t.203, !dbg !13
  %t.207 = mul i32 %t.206, %t.204, !dbg !13
  %t.208 = add i32 %t.200, %t.205, !dbg !13
  %t.209 = add i32 %t.208, %t.207, !dbg !13
  %t.210 = zext i32 %t.209 to i64, !dbg !13
  store i64 0, i64* %krn.count.211.slot, !dbg !13
  br label %count.head.212, !dbg !13
count.head.212:
  %t.215 = load i64, i64* %krn.count.211.slot, !dbg !13
  %t.216 = icmp slt i64 %t.215, 1, !dbg !13
  br i1 %t.216, label %count.body.213, label %count.end.214, !dbg !13
count.body.213:
  %t.217 = load i64, i64* %krn.count.211.slot, !dbg !13
  %t.218 = mul i64 %t.217, 128, !dbg !13
  %t.219 = add i64 %t.210, %t.218, !dbg !13
  %t.220 = icmp ult i64 %t.219, 64, !dbg !13
  %t.221 = select i1 %t.220, i64 %t.219, i64 63, !dbg !13
  %t.222 = urem i64 %t.221, 64, !dbg !13
  %t.223 = udiv i64 %t.221, 64, !dbg !13
  %t.224 = getelementptr float, float* %norm.local, i64 %t.217, !dbg !13
  %t.225 = getelementptr i1, i1* %norm.valid.local, i64 %t.217, !dbg !13
  %t.226 = load float, float* %t.224, align 4, !dbg !13
  %t.227 = load i1, i1* %t.225, align 1, !dbg !13
  br i1 %t.220, label %stage.store.228, label %stage.skip.229, !dbg !13
stage.store.228:
  %t.230 = mul i64 %t.223, 256, !dbg !13
  %t.231 = mul i64 %t.222, 4, !dbg !13
  %t.232 = add i64 %t.230, %t.231, !dbg !13
  %t.233 = lshr i64 %t.232, 2, !dbg !13
  %t.234 = and i64 %t.232, 3, !dbg !13
  %t.235 = shl i64 %t.233, 2, !dbg !13
  %t.236 = add i64 %t.235, %t.234, !dbg !13
  %t.237 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.199 to i8 addrspace(3)*), i64 %t.236, !dbg !13
  %t.238 = bitcast i8 addrspace(3)* %t.237 to float addrspace(3)*, !dbg !13
  store float %t.226, float addrspace(3)* %t.238, align 4, !dbg !13
  %t.239 = mul i64 %t.223, 256, !dbg !13
  %t.240 = mul i64 %t.222, 4, !dbg !13
  %t.241 = add i64 %t.239, %t.240, !dbg !13
  %t.242 = lshr i64 %t.241, 2, !dbg !13
  %t.243 = and i64 %t.241, 3, !dbg !13
  %t.244 = shl i64 %t.242, 2, !dbg !13
  %t.245 = add i64 %t.244, %t.243, !dbg !13
  %t.246 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.199.valid to i8 addrspace(3)*), i64 %t.245, !dbg !13
  %t.247 = bitcast i8 addrspace(3)* %t.246 to i1 addrspace(3)*, !dbg !13
  store i1 %t.227, i1 addrspace(3)* %t.247, align 1, !dbg !13
  br label %stage.skip.229, !dbg !13
stage.skip.229:
  %t.248 = load i64, i64* %krn.count.211.slot, !dbg !13
  %t.249 = add i64 %t.248, 1, !dbg !13
  store i64 %t.249, i64* %krn.count.211.slot, !dbg !13
  br label %count.head.212, !dbg !10
count.end.214:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.250 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.251 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.252 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.253 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.254 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.255 = mul i32 %t.251, %t.253, !dbg !13
  %t.256 = mul i32 %t.252, %t.253, !dbg !13
  %t.257 = mul i32 %t.256, %t.254, !dbg !13
  %t.258 = add i32 %t.250, %t.255, !dbg !13
  %t.259 = add i32 %t.258, %t.257, !dbg !13
  %t.260 = zext i32 %t.259 to i64, !dbg !13
  store i64 0, i64* %krn.count.261.slot, !dbg !13
  br label %count.head.262, !dbg !13
count.head.262:
  %t.265 = load i64, i64* %krn.count.261.slot, !dbg !13
  %t.266 = icmp slt i64 %t.265, 32, !dbg !13
  br i1 %t.266, label %count.body.263, label %count.end.264, !dbg !13
count.body.263:
  %t.267 = load i64, i64* %krn.count.261.slot, !dbg !13
  %t.268 = mul i64 %t.267, 128, !dbg !13
  %t.269 = add i64 %t.260, %t.268, !dbg !13
  %t.270 = icmp ult i64 %t.269, 4096, !dbg !13
  %t.271 = select i1 %t.270, i64 %t.269, i64 4095, !dbg !13
  %t.272 = urem i64 %t.271, 64, !dbg !13
  %t.273 = udiv i64 %t.271, 64, !dbg !13
  %t.274 = load i32, i32* %b.slot, !dbg !13
  %t.275 = zext i32 %t.274 to i64, !dbg !13
  %t.276 = icmp ult i64 %t.275, %x_n0, !dbg !13
  %t.277 = load i64, i64* %r_start.slot, !dbg !13
  %t.278 = add i64 %t.277, %t.273, !dbg !13
  %t.279 = icmp ult i64 %t.278, %x_n1, !dbg !13
  %t.280 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.281 = zext i32 %t.280 to i64, !dbg !13
  %t.282 = mul i64 %t.281, 64, !dbg !13
  %t.283 = add i64 %t.282, %t.272, !dbg !13
  %t.284 = icmp ult i64 %t.283, %x_n2, !dbg !13
  %t.285 = and i1 %t.276, %t.279, !dbg !13
  %t.286 = and i1 %t.285, %t.284, !dbg !13
  br i1 %t.286, label %tile.load.287, label %tile.miss.288, !dbg !13
tile.load.287:
  %t.290 = mul i64 %t.275, %x_s0, !dbg !13
  %t.291 = add i64 %x_off, %t.290, !dbg !13
  %t.292 = mul i64 %t.278, %x_s1, !dbg !13
  %t.293 = add i64 %t.291, %t.292, !dbg !13
  %t.294 = mul i64 %t.283, %x_s2, !dbg !13
  %t.295 = add i64 %t.293, %t.294, !dbg !13
  %t.296 = mul i64 %t.295, 4, !dbg !13
  %t.297 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.296, !dbg !13
  %t.298 = bitcast i8 addrspace(1)* %t.297 to float addrspace(1)*, !dbg !13
  %t.299 = load float, float addrspace(1)* %t.298, align 4, !dbg !13
  br label %tile.end.289, !dbg !13
tile.miss.288:
  br label %tile.end.289, !dbg !13
tile.end.289:
  %t.300 = phi float [ %t.299, %tile.load.287 ], [ 0x0000000000000000, %tile.miss.288 ], !dbg !13
  %t.301 = mul i64 0, 256, !dbg !13
  %t.302 = mul i64 %t.272, 4, !dbg !13
  %t.303 = add i64 %t.301, %t.302, !dbg !13
  %t.304 = lshr i64 %t.303, 2, !dbg !13
  %t.305 = and i64 %t.303, 3, !dbg !13
  %t.306 = shl i64 %t.304, 2, !dbg !13
  %t.307 = add i64 %t.306, %t.305, !dbg !13
  %t.308 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.148 to i8 addrspace(3)*), i64 %t.307, !dbg !13
  %t.309 = bitcast i8 addrspace(3)* %t.308 to float addrspace(3)*, !dbg !13
  %t.310 = load float, float addrspace(3)* %t.309, align 4, !dbg !13
  %t.311 = mul i64 0, 256, !dbg !13
  %t.312 = mul i64 %t.272, 4, !dbg !13
  %t.313 = add i64 %t.311, %t.312, !dbg !13
  %t.314 = lshr i64 %t.313, 2, !dbg !13
  %t.315 = and i64 %t.313, 3, !dbg !13
  %t.316 = shl i64 %t.314, 2, !dbg !13
  %t.317 = add i64 %t.316, %t.315, !dbg !13
  %t.318 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.148.valid to i8 addrspace(3)*), i64 %t.317, !dbg !13
  %t.319 = bitcast i8 addrspace(3)* %t.318 to i1 addrspace(3)*, !dbg !13
  %t.320 = load i1, i1 addrspace(3)* %t.319, align 1, !dbg !13
  %t.321 = fsub float %t.300, %t.310, !dbg !13
  %t.322 = and i1 %t.286, %t.320, !dbg !13
  %t.323 = call float @air.exp.f32(float %t.321), !dbg !13
  %t.324 = mul i64 0, 256, !dbg !13
  %t.325 = mul i64 %t.272, 4, !dbg !13
  %t.326 = add i64 %t.324, %t.325, !dbg !13
  %t.327 = lshr i64 %t.326, 2, !dbg !13
  %t.328 = and i64 %t.326, 3, !dbg !13
  %t.329 = shl i64 %t.327, 2, !dbg !13
  %t.330 = add i64 %t.329, %t.328, !dbg !13
  %t.331 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.199 to i8 addrspace(3)*), i64 %t.330, !dbg !13
  %t.332 = bitcast i8 addrspace(3)* %t.331 to float addrspace(3)*, !dbg !13
  %t.333 = load float, float addrspace(3)* %t.332, align 4, !dbg !13
  %t.334 = mul i64 0, 256, !dbg !13
  %t.335 = mul i64 %t.272, 4, !dbg !13
  %t.336 = add i64 %t.334, %t.335, !dbg !13
  %t.337 = lshr i64 %t.336, 2, !dbg !13
  %t.338 = and i64 %t.336, 3, !dbg !13
  %t.339 = shl i64 %t.337, 2, !dbg !13
  %t.340 = add i64 %t.339, %t.338, !dbg !13
  %t.341 = getelementptr i8, i8 addrspace(3)* bitcast ([256 x i8] addrspace(3)* @krn.stage.199.valid to i8 addrspace(3)*), i64 %t.340, !dbg !13
  %t.342 = bitcast i8 addrspace(3)* %t.341 to i1 addrspace(3)*, !dbg !13
  %t.343 = load i1, i1 addrspace(3)* %t.342, align 1, !dbg !13
  %t.344 = fdiv float %t.323, %t.333, !dbg !13
  %t.345 = and i1 %t.322, %t.343, !dbg !13
  %t.346 = load i32, i32* %b.slot, !dbg !13
  %t.347 = zext i32 %t.346 to i64, !dbg !13
  %t.348 = icmp ult i64 %t.347, %out_n0, !dbg !13
  %t.349 = load i64, i64* %r_start.slot, !dbg !13
  %t.350 = add i64 %t.349, %t.273, !dbg !13
  %t.351 = icmp ult i64 %t.350, %out_n1, !dbg !13
  %t.352 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.353 = zext i32 %t.352 to i64, !dbg !13
  %t.354 = mul i64 %t.353, 64, !dbg !13
  %t.355 = add i64 %t.354, %t.272, !dbg !13
  %t.356 = icmp ult i64 %t.355, %out_n2, !dbg !13
  %t.357 = and i1 %t.345, %t.270, !dbg !13
  %t.358 = and i1 %t.357, %t.348, !dbg !13
  %t.359 = and i1 %t.358, %t.351, !dbg !13
  %t.360 = and i1 %t.359, %t.356, !dbg !13
  br i1 %t.360, label %guard.taken.361, label %guard.skip.362, !dbg !13
guard.taken.361:
  %t.363 = mul i64 %t.347, %out_s0, !dbg !13
  %t.364 = add i64 %out_off, %t.363, !dbg !13
  %t.365 = mul i64 %t.350, %out_s1, !dbg !13
  %t.366 = add i64 %t.364, %t.365, !dbg !13
  %t.367 = mul i64 %t.355, %out_s2, !dbg !13
  %t.368 = add i64 %t.366, %t.367, !dbg !13
  %t.369 = mul i64 %t.368, 4, !dbg !13
  %t.370 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.369, !dbg !13
  %t.371 = bitcast i8 addrspace(1)* %t.370 to float addrspace(1)*, !dbg !13
  store float %t.344, float addrspace(1)* %t.371, align 4, !dbg !13
  br label %guard.skip.362, !dbg !13
guard.skip.362:
  %t.372 = load i64, i64* %krn.count.261.slot, !dbg !13
  %t.373 = add i64 %t.372, 1, !dbg !13
  store i64 %t.373, i64* %krn.count.261.slot, !dbg !13
  br label %count.head.262, !dbg !10
count.end.264:
  %t.374 = load i64, i64* %krn.count.141.slot, !dbg !13
  %t.375 = add i64 %t.374, 64, !dbg !13
  store i64 %t.375, i64* %krn.count.141.slot, !dbg !13
  br label %for.head.142, !dbg !13
for.end.144:
  ret void, !dbg !6
}
!air.kernel = !{!24}
!air.version = !{!25}
!air.language_version = !{!26}
!air.compile_options = !{!27, !28}
!llvm.module.flags = !{!29, !30, !31, !32, !33, !34, !35}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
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
!14 = !{}
!15 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!16 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!18 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!19 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 224, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!20 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!21 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!22 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!23 = !{!15, !16, !17, !18, !19, !20, !21, !22}
!24 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @softmax_middle, !14, !23}
!25 = !{i32 2, i32 9, i32 0}
!26 = !{!"Metal", i32 4, i32 1, i32 0}
!27 = !{!"air.compile.denorms_disable"}
!28 = !{!"air.compile.fast_math_disable"}
!29 = !{i32 1, !"wchar_size", i32 4}
!30 = !{i32 7, !"air.max_device_buffers", i32 31}
!31 = !{i32 7, !"air.max_constant_buffers", i32 31}
!32 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!33 = !{i32 7, !"air.max_textures", i32 128}
!34 = !{i32 7, !"air.max_read_write_textures", i32 8}
!35 = !{i32 7, !"air.max_samplers", i32 16}
