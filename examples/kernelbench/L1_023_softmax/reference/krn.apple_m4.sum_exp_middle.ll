; krn 0.0.1, kernel sum_exp_middle, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare float @air.exp.f32(float)
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)

define void @sum_exp_middle(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* readonly nocapture %peak, i8 addrspace(1)* noalias nocapture %total, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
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
  %krn.count.77.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.94.slot = alloca i64, !dbg !6
  %krn.tile.axis.146.slot = alloca i64, !dbg !6
  %krn.tile.axis.153.slot = alloca i64, !dbg !6
  %krn.lane.acc.172.slot = alloca float, !dbg !6
  %krn.lane.acc.286.slot = alloca i32, !dbg !6
  %krn.count.399.slot = alloca i64, !dbg !6
  %krn.count.441.slot = alloca i64, !dbg !6
  %top.slot = alloca [64 x float], !dbg !6
  %top.valid.slot = alloca [64 x i1], !dbg !6
  %acc.slot = alloca [1 x float], !dbg !6
  %acc.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.145.slot = alloca [64 x float], !dbg !6
  %krn.table.145.valid.slot = alloca [64 x i1], !dbg !6
  %top.local = bitcast [64 x float]* %top.slot to float*, !dbg !6
  %top.valid.local = bitcast [64 x i1]* %top.valid.slot to i1*, !dbg !6
  %acc.local = bitcast [1 x float]* %acc.slot to float*, !dbg !6
  %acc.valid.local = bitcast [1 x i1]* %acc.valid.slot to i1*, !dbg !6
  %krn.table.145.local = bitcast [64 x float]* %krn.table.145.slot to float*, !dbg !6
  %krn.table.145.valid.local = bitcast [64 x i1]* %krn.table.145.valid.slot to i1*, !dbg !6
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
  store i64 0, i64* %krn.tile.axis.18.slot, !dbg !9
  br label %tile.head.19, !dbg !9
tile.head.19:
  %t.22 = load i64, i64* %krn.tile.axis.18.slot, !dbg !9
  %t.23 = icmp slt i64 %t.22, 1, !dbg !9
  br i1 %t.23, label %tile.body.20, label %tile.end.21, !dbg !9
tile.body.20:
  %t.24 = load i64, i64* %krn.tile.axis.18.slot, !dbg !9
  store i64 0, i64* %krn.tile.axis.25.slot, !dbg !9
  br label %tile.head.26, !dbg !9
tile.head.26:
  %t.29 = load i64, i64* %krn.tile.axis.25.slot, !dbg !9
  %t.30 = icmp slt i64 %t.29, 64, !dbg !9
  br i1 %t.30, label %tile.body.27, label %tile.end.28, !dbg !9
tile.body.27:
  %t.31 = load i64, i64* %krn.tile.axis.25.slot, !dbg !9
  %t.32 = mul i64 %t.24, 64, !dbg !9
  %t.33 = add i64 %t.32, %t.31, !dbg !9
  %t.34 = load i32, i32* %b.slot, !dbg !9
  %t.35 = zext i32 %t.34 to i64, !dbg !9
  %t.36 = icmp ult i64 %t.35, %peak_n0, !dbg !9
  %t.37 = add i64 0, %t.24, !dbg !9
  %t.38 = icmp ult i64 %t.37, %peak_n1, !dbg !9
  %t.39 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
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
  %t.55 = mul i64 %t.54, 4, !dbg !9
  %t.56 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.55, !dbg !9
  %t.57 = bitcast i8 addrspace(1)* %t.56 to float addrspace(1)*, !dbg !9
  %t.58 = load float, float addrspace(1)* %t.57, align 4, !dbg !9
  br label %tile.end.48, !dbg !9
tile.miss.47:
  br label %tile.end.48, !dbg !9
tile.end.48:
  %t.59 = phi float [ %t.58, %tile.load.46 ], [ 0x0000000000000000, %tile.miss.47 ], !dbg !9
  %t.60 = getelementptr float, float* %top.local, i64 %t.33, !dbg !9
  store float %t.59, float* %t.60, align 4, !dbg !9
  %t.61 = getelementptr i1, i1* %top.valid.local, i64 %t.33, !dbg !9
  store i1 %t.45, i1* %t.61, align 1, !dbg !9
  %t.62 = load i64, i64* %krn.tile.axis.25.slot, !dbg !9
  %t.63 = add i64 %t.62, 1, !dbg !9
  store i64 %t.63, i64* %krn.tile.axis.25.slot, !dbg !9
  br label %tile.head.26, !dbg !10
tile.end.28:
  %t.64 = load i64, i64* %krn.tile.axis.18.slot, !dbg !9
  %t.65 = add i64 %t.64, 1, !dbg !9
  store i64 %t.65, i64* %krn.tile.axis.18.slot, !dbg !9
  br label %tile.head.19, !dbg !10
tile.end.21:
  store i64 0, i64* %acc.box0.low.slot, !dbg !11
  store i64 1, i64* %acc.box0.high.slot, !dbg !11
  store i64 0, i64* %acc.box1.low.slot, !dbg !11
  store i64 64, i64* %acc.box1.high.slot, !dbg !11
  %t.66 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.67 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.68 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.69 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.70 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.71 = mul i32 %t.67, %t.69, !dbg !11
  %t.72 = mul i32 %t.68, %t.69, !dbg !11
  %t.73 = mul i32 %t.72, %t.70, !dbg !11
  %t.74 = add i32 %t.66, %t.71, !dbg !11
  %t.75 = add i32 %t.74, %t.73, !dbg !11
  %t.76 = zext i32 %t.75 to i64, !dbg !11
  store i64 0, i64* %krn.count.77.slot, !dbg !11
  br label %count.head.78, !dbg !11
count.head.78:
  %t.81 = load i64, i64* %krn.count.77.slot, !dbg !11
  %t.82 = icmp slt i64 %t.81, 1, !dbg !11
  br i1 %t.82, label %count.body.79, label %count.end.80, !dbg !11
count.body.79:
  %t.83 = load i64, i64* %krn.count.77.slot, !dbg !11
  %t.84 = mul i64 %t.83, 128, !dbg !11
  %t.85 = add i64 %t.76, %t.84, !dbg !11
  %t.86 = icmp ult i64 %t.85, 64, !dbg !11
  %t.87 = select i1 %t.86, i64 %t.85, i64 63, !dbg !11
  %t.88 = urem i64 %t.87, 64, !dbg !11
  %t.89 = udiv i64 %t.87, 64, !dbg !11
  %t.90 = getelementptr float, float* %acc.local, i64 %t.83, !dbg !11
  store float 0x0000000000000000, float* %t.90, align 4, !dbg !11
  %t.91 = getelementptr i1, i1* %acc.valid.local, i64 %t.83, !dbg !11
  store i1 true, i1* %t.91, align 1, !dbg !11
  %t.92 = load i64, i64* %krn.count.77.slot, !dbg !11
  %t.93 = add i64 %t.92, 1, !dbg !11
  store i64 %t.93, i64* %krn.count.77.slot, !dbg !11
  br label %count.head.78, !dbg !10
count.end.80:
  store i64 0, i64* %krn.count.94.slot, !dbg !12
  br label %for.head.95, !dbg !12
for.head.95:
  %t.98 = load i64, i64* %krn.count.94.slot, !dbg !12
  %t.99 = icmp slt i64 %t.98, %x_n1, !dbg !12
  br i1 %t.99, label %for.body.96, label %for.end.97, !dbg !12
for.body.96:
  %t.100 = load i64, i64* %krn.count.94.slot, !dbg !12
  store i64 %t.100, i64* %r_start.slot, !dbg !12
  %t.101 = load i64, i64* %acc.box0.low.slot, !dbg !13
  %t.102 = load i64, i64* %acc.box0.high.slot, !dbg !13
  %t.103 = load i64, i64* %acc.box1.low.slot, !dbg !13
  %t.104 = load i64, i64* %acc.box1.high.slot, !dbg !13
  %t.105 = load i64, i64* %r_start.slot, !dbg !13
  %t.106 = icmp slt i64 %t.105, 0, !dbg !13
  %t.107 = sub i64 0, %t.105, !dbg !13
  %t.108 = select i1 %t.106, i64 %t.107, i64 0, !dbg !13
  %t.109 = sub i64 %x_n1, %t.105, !dbg !13
  %t.110 = icmp slt i64 64, %t.109, !dbg !13
  %t.111 = select i1 %t.110, i64 64, i64 %t.109, !dbg !13
  %t.112 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.113 = zext i32 %t.112 to i64, !dbg !13
  %t.114 = mul i64 %t.113, 64, !dbg !13
  %t.115 = icmp slt i64 %t.114, 0, !dbg !13
  %t.116 = sub i64 0, %t.114, !dbg !13
  %t.117 = select i1 %t.115, i64 %t.116, i64 0, !dbg !13
  %t.118 = sub i64 %x_n2, %t.114, !dbg !13
  %t.119 = icmp slt i64 64, %t.118, !dbg !13
  %t.120 = select i1 %t.119, i64 64, i64 %t.118, !dbg !13
  %t.121 = load i64, i64* %top.box0.low.slot, !dbg !13
  %t.122 = load i64, i64* %top.box0.high.slot, !dbg !13
  %t.123 = load i64, i64* %top.box1.low.slot, !dbg !13
  %t.124 = load i64, i64* %top.box1.high.slot, !dbg !13
  %t.125 = icmp slt i64 %t.121, %t.122, !dbg !13
  %t.126 = select i1 %t.125, i64 64, i64 0, !dbg !13
  %t.127 = icmp sgt i64 %t.108, 0, !dbg !13
  %t.128 = select i1 %t.127, i64 %t.108, i64 0, !dbg !13
  %t.129 = icmp slt i64 %t.126, %t.111, !dbg !13
  %t.130 = select i1 %t.129, i64 %t.126, i64 %t.111, !dbg !13
  %t.131 = icmp sgt i64 %t.117, %t.123, !dbg !13
  %t.132 = select i1 %t.131, i64 %t.117, i64 %t.123, !dbg !13
  %t.133 = icmp slt i64 %t.124, %t.120, !dbg !13
  %t.134 = select i1 %t.133, i64 %t.124, i64 %t.120, !dbg !13
  %t.135 = icmp slt i64 %t.128, %t.130, !dbg !13
  %t.136 = select i1 %t.135, i64 1, i64 0, !dbg !13
  %t.137 = icmp sgt i64 %t.101, 0, !dbg !13
  %t.138 = select i1 %t.137, i64 %t.101, i64 0, !dbg !13
  %t.139 = icmp slt i64 %t.136, %t.102, !dbg !13
  %t.140 = select i1 %t.139, i64 %t.136, i64 %t.102, !dbg !13
  %t.141 = icmp sgt i64 %t.103, %t.132, !dbg !13
  %t.142 = select i1 %t.141, i64 %t.103, i64 %t.132, !dbg !13
  %t.143 = icmp slt i64 %t.134, %t.104, !dbg !13
  %t.144 = select i1 %t.143, i64 %t.134, i64 %t.104, !dbg !13
  store i64 %t.138, i64* %acc.box0.low.slot, !dbg !13
  store i64 %t.140, i64* %acc.box0.high.slot, !dbg !13
  store i64 %t.142, i64* %acc.box1.low.slot, !dbg !13
  store i64 %t.144, i64* %acc.box1.high.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.146.slot, !dbg !13
  br label %tile.head.147, !dbg !13
tile.head.147:
  %t.150 = load i64, i64* %krn.tile.axis.146.slot, !dbg !13
  %t.151 = icmp slt i64 %t.150, 1, !dbg !13
  br i1 %t.151, label %tile.body.148, label %tile.end.149, !dbg !13
tile.body.148:
  %t.152 = load i64, i64* %krn.tile.axis.146.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.153.slot, !dbg !13
  br label %tile.head.154, !dbg !13
tile.head.154:
  %t.157 = load i64, i64* %krn.tile.axis.153.slot, !dbg !13
  %t.158 = icmp slt i64 %t.157, 64, !dbg !13
  br i1 %t.158, label %tile.body.155, label %tile.end.156, !dbg !13
tile.body.155:
  %t.159 = load i64, i64* %krn.tile.axis.153.slot, !dbg !13
  %t.160 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.161 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.162 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.163 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.164 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.165 = mul i32 %t.161, %t.163, !dbg !13
  %t.166 = mul i32 %t.162, %t.163, !dbg !13
  %t.167 = mul i32 %t.166, %t.164, !dbg !13
  %t.168 = add i32 %t.160, %t.165, !dbg !13
  %t.169 = add i32 %t.168, %t.167, !dbg !13
  %t.170 = zext i32 %t.169 to i64, !dbg !13
  %t.171 = trunc i64 %t.170 to i32, !dbg !13
  store float 0x8000000000000000, float* %krn.lane.acc.172.slot, !dbg !13
  %t.173 = icmp ult i64 %t.170, 64, !dbg !13
  %t.174 = select i1 %t.173, i64 %t.170, i64 0, !dbg !13
  %t.175 = load i32, i32* %b.slot, !dbg !13
  %t.176 = zext i32 %t.175 to i64, !dbg !13
  %t.177 = icmp ult i64 %t.176, %x_n0, !dbg !13
  %t.178 = load i64, i64* %r_start.slot, !dbg !13
  %t.179 = add i64 %t.178, %t.174, !dbg !13
  %t.180 = icmp ult i64 %t.179, %x_n1, !dbg !13
  %t.181 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.182 = zext i32 %t.181 to i64, !dbg !13
  %t.183 = mul i64 %t.182, 64, !dbg !13
  %t.184 = add i64 %t.183, %t.159, !dbg !13
  %t.185 = icmp ult i64 %t.184, %x_n2, !dbg !13
  %t.186 = and i1 %t.177, %t.180, !dbg !13
  %t.187 = and i1 %t.186, %t.185, !dbg !13
  br i1 %t.187, label %tile.load.188, label %tile.miss.189, !dbg !13
tile.load.188:
  %t.191 = mul i64 %t.176, %x_s0, !dbg !13
  %t.192 = add i64 %x_off, %t.191, !dbg !13
  %t.193 = mul i64 %t.179, %x_s1, !dbg !13
  %t.194 = add i64 %t.192, %t.193, !dbg !13
  %t.195 = mul i64 %t.184, %x_s2, !dbg !13
  %t.196 = add i64 %t.194, %t.195, !dbg !13
  %t.197 = mul i64 %t.196, 4, !dbg !13
  %t.198 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.197, !dbg !13
  %t.199 = bitcast i8 addrspace(1)* %t.198 to float addrspace(1)*, !dbg !13
  %t.200 = load float, float addrspace(1)* %t.199, align 4, !dbg !13
  br label %tile.end.190, !dbg !13
tile.miss.189:
  br label %tile.end.190, !dbg !13
tile.end.190:
  %t.201 = phi float [ %t.200, %tile.load.188 ], [ 0x0000000000000000, %tile.miss.189 ], !dbg !13
  %t.202 = mul i64 0, 64, !dbg !13
  %t.203 = add i64 %t.202, %t.159, !dbg !13
  %t.204 = getelementptr float, float* %top.local, i64 %t.203, !dbg !13
  %t.205 = getelementptr i1, i1* %top.valid.local, i64 %t.203, !dbg !13
  %t.206 = load float, float* %t.204, align 4, !dbg !13
  %t.207 = load i1, i1* %t.205, align 1, !dbg !13
  %t.208 = fsub float %t.201, %t.206, !dbg !13
  %t.209 = and i1 %t.187, %t.207, !dbg !13
  %t.210 = call float @air.exp.f32(float %t.208), !dbg !13
  %t.211 = and i1 %t.209, %t.173, !dbg !13
  %t.212 = and i1 %t.211, %t.173, !dbg !13
  %t.213 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.214 = fadd float %t.213, %t.210, !dbg !13
  %t.215 = select i1 %t.212, float %t.214, float %t.213, !dbg !13
  store float %t.215, float* %krn.lane.acc.172.slot, !dbg !13
  %t.216 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.217 = bitcast float %t.216 to i32, !dbg !13
  %t.218 = trunc i32 16 to i16, !dbg !13
  %t.219 = call i32 @air.simd_shuffle_xor.i32(i32 %t.217, i16 %t.218), !dbg !13
  %t.220 = bitcast i32 %t.219 to float, !dbg !13
  %t.221 = fadd float %t.216, %t.220, !dbg !13
  store float %t.221, float* %krn.lane.acc.172.slot, !dbg !13
  %t.222 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.223 = bitcast float %t.222 to i32, !dbg !13
  %t.224 = trunc i32 8 to i16, !dbg !13
  %t.225 = call i32 @air.simd_shuffle_xor.i32(i32 %t.223, i16 %t.224), !dbg !13
  %t.226 = bitcast i32 %t.225 to float, !dbg !13
  %t.227 = fadd float %t.222, %t.226, !dbg !13
  store float %t.227, float* %krn.lane.acc.172.slot, !dbg !13
  %t.228 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.229 = bitcast float %t.228 to i32, !dbg !13
  %t.230 = trunc i32 4 to i16, !dbg !13
  %t.231 = call i32 @air.simd_shuffle_xor.i32(i32 %t.229, i16 %t.230), !dbg !13
  %t.232 = bitcast i32 %t.231 to float, !dbg !13
  %t.233 = fadd float %t.228, %t.232, !dbg !13
  store float %t.233, float* %krn.lane.acc.172.slot, !dbg !13
  %t.234 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.235 = bitcast float %t.234 to i32, !dbg !13
  %t.236 = trunc i32 2 to i16, !dbg !13
  %t.237 = call i32 @air.simd_shuffle_xor.i32(i32 %t.235, i16 %t.236), !dbg !13
  %t.238 = bitcast i32 %t.237 to float, !dbg !13
  %t.239 = fadd float %t.234, %t.238, !dbg !13
  store float %t.239, float* %krn.lane.acc.172.slot, !dbg !13
  %t.240 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  %t.241 = bitcast float %t.240 to i32, !dbg !13
  %t.242 = trunc i32 1 to i16, !dbg !13
  %t.243 = call i32 @air.simd_shuffle_xor.i32(i32 %t.241, i16 %t.242), !dbg !13
  %t.244 = bitcast i32 %t.243 to float, !dbg !13
  %t.245 = fadd float %t.240, %t.244, !dbg !13
  store float %t.245, float* %krn.lane.acc.172.slot, !dbg !13
  %t.246 = lshr i32 %t.171, 5, !dbg !13
  %t.247 = and i32 %t.171, 31, !dbg !13
  %t.248 = icmp eq i32 %t.247, 0, !dbg !13
  br i1 %t.248, label %lane.lead.249, label %lane.merged.250, !dbg !13
lane.lead.249:
  %t.251 = mul i32 %t.246, 4, !dbg !13
  %t.252 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.251, !dbg !13
  %t.253 = bitcast i8 addrspace(3)* %t.252 to float addrspace(3)*, !dbg !13
  %t.254 = load float, float* %krn.lane.acc.172.slot, !dbg !13
  store float %t.254, float addrspace(3)* %t.253, align 4, !dbg !13
  br label %lane.merged.250, !dbg !13
lane.merged.250:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.255 = mul i32 0, 4, !dbg !13
  %t.256 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.255, !dbg !13
  %t.257 = bitcast i8 addrspace(3)* %t.256 to float addrspace(3)*, !dbg !13
  %t.258 = load float, float addrspace(3)* %t.257, align 4, !dbg !13
  %t.259 = mul i32 1, 4, !dbg !13
  %t.260 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.259, !dbg !13
  %t.261 = bitcast i8 addrspace(3)* %t.260 to float addrspace(3)*, !dbg !13
  %t.262 = load float, float addrspace(3)* %t.261, align 4, !dbg !13
  %t.263 = fadd float %t.258, %t.262, !dbg !13
  %t.264 = mul i32 2, 4, !dbg !13
  %t.265 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.264, !dbg !13
  %t.266 = bitcast i8 addrspace(3)* %t.265 to float addrspace(3)*, !dbg !13
  %t.267 = load float, float addrspace(3)* %t.266, align 4, !dbg !13
  %t.268 = fadd float %t.263, %t.267, !dbg !13
  %t.269 = mul i32 3, 4, !dbg !13
  %t.270 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.269, !dbg !13
  %t.271 = bitcast i8 addrspace(3)* %t.270 to float addrspace(3)*, !dbg !13
  %t.272 = load float, float addrspace(3)* %t.271, align 4, !dbg !13
  %t.273 = fadd float %t.268, %t.272, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.274 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.275 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.276 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.277 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.278 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.279 = mul i32 %t.275, %t.277, !dbg !13
  %t.280 = mul i32 %t.276, %t.277, !dbg !13
  %t.281 = mul i32 %t.280, %t.278, !dbg !13
  %t.282 = add i32 %t.274, %t.279, !dbg !13
  %t.283 = add i32 %t.282, %t.281, !dbg !13
  %t.284 = zext i32 %t.283 to i64, !dbg !13
  %t.285 = trunc i64 %t.284 to i32, !dbg !13
  store i32 0, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.287 = icmp ult i64 %t.284, 64, !dbg !13
  %t.288 = select i1 %t.287, i64 %t.284, i64 0, !dbg !13
  %t.289 = load i32, i32* %b.slot, !dbg !13
  %t.290 = zext i32 %t.289 to i64, !dbg !13
  %t.291 = icmp ult i64 %t.290, %x_n0, !dbg !13
  %t.292 = load i64, i64* %r_start.slot, !dbg !13
  %t.293 = add i64 %t.292, %t.288, !dbg !13
  %t.294 = icmp ult i64 %t.293, %x_n1, !dbg !13
  %t.295 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.296 = zext i32 %t.295 to i64, !dbg !13
  %t.297 = mul i64 %t.296, 64, !dbg !13
  %t.298 = add i64 %t.297, %t.159, !dbg !13
  %t.299 = icmp ult i64 %t.298, %x_n2, !dbg !13
  %t.300 = and i1 %t.291, %t.294, !dbg !13
  %t.301 = and i1 %t.300, %t.299, !dbg !13
  br i1 %t.301, label %tile.load.302, label %tile.miss.303, !dbg !13
tile.load.302:
  %t.305 = mul i64 %t.290, %x_s0, !dbg !13
  %t.306 = add i64 %x_off, %t.305, !dbg !13
  %t.307 = mul i64 %t.293, %x_s1, !dbg !13
  %t.308 = add i64 %t.306, %t.307, !dbg !13
  %t.309 = mul i64 %t.298, %x_s2, !dbg !13
  %t.310 = add i64 %t.308, %t.309, !dbg !13
  %t.311 = mul i64 %t.310, 4, !dbg !13
  %t.312 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.311, !dbg !13
  %t.313 = bitcast i8 addrspace(1)* %t.312 to float addrspace(1)*, !dbg !13
  %t.314 = load float, float addrspace(1)* %t.313, align 4, !dbg !13
  br label %tile.end.304, !dbg !13
tile.miss.303:
  br label %tile.end.304, !dbg !13
tile.end.304:
  %t.315 = phi float [ %t.314, %tile.load.302 ], [ 0x0000000000000000, %tile.miss.303 ], !dbg !13
  %t.316 = mul i64 0, 64, !dbg !13
  %t.317 = add i64 %t.316, %t.159, !dbg !13
  %t.318 = getelementptr float, float* %top.local, i64 %t.317, !dbg !13
  %t.319 = getelementptr i1, i1* %top.valid.local, i64 %t.317, !dbg !13
  %t.320 = load float, float* %t.318, align 4, !dbg !13
  %t.321 = load i1, i1* %t.319, align 1, !dbg !13
  %t.322 = fsub float %t.315, %t.320, !dbg !13
  %t.323 = and i1 %t.301, %t.321, !dbg !13
  %t.324 = call float @air.exp.f32(float %t.322), !dbg !13
  %t.325 = zext i1 %t.323 to i32, !dbg !13
  %t.326 = and i1 %t.287, %t.287, !dbg !13
  %t.327 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.328 = add i32 %t.327, %t.325, !dbg !13
  %t.329 = select i1 %t.326, i32 %t.328, i32 %t.327, !dbg !13
  store i32 %t.329, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.330 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.331 = trunc i32 16 to i16, !dbg !13
  %t.332 = call i32 @air.simd_shuffle_xor.i32(i32 %t.330, i16 %t.331), !dbg !13
  %t.333 = add i32 %t.330, %t.332, !dbg !13
  store i32 %t.333, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.334 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.335 = trunc i32 8 to i16, !dbg !13
  %t.336 = call i32 @air.simd_shuffle_xor.i32(i32 %t.334, i16 %t.335), !dbg !13
  %t.337 = add i32 %t.334, %t.336, !dbg !13
  store i32 %t.337, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.338 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.339 = trunc i32 4 to i16, !dbg !13
  %t.340 = call i32 @air.simd_shuffle_xor.i32(i32 %t.338, i16 %t.339), !dbg !13
  %t.341 = add i32 %t.338, %t.340, !dbg !13
  store i32 %t.341, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.342 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.343 = trunc i32 2 to i16, !dbg !13
  %t.344 = call i32 @air.simd_shuffle_xor.i32(i32 %t.342, i16 %t.343), !dbg !13
  %t.345 = add i32 %t.342, %t.344, !dbg !13
  store i32 %t.345, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.346 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.347 = trunc i32 1 to i16, !dbg !13
  %t.348 = call i32 @air.simd_shuffle_xor.i32(i32 %t.346, i16 %t.347), !dbg !13
  %t.349 = add i32 %t.346, %t.348, !dbg !13
  store i32 %t.349, i32* %krn.lane.acc.286.slot, !dbg !13
  %t.350 = lshr i32 %t.285, 5, !dbg !13
  %t.351 = and i32 %t.285, 31, !dbg !13
  %t.352 = icmp eq i32 %t.351, 0, !dbg !13
  br i1 %t.352, label %lane.lead.353, label %lane.merged.354, !dbg !13
lane.lead.353:
  %t.355 = mul i32 %t.350, 4, !dbg !13
  %t.356 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.355, !dbg !13
  %t.357 = bitcast i8 addrspace(3)* %t.356 to i32 addrspace(3)*, !dbg !13
  %t.358 = load i32, i32* %krn.lane.acc.286.slot, !dbg !13
  store i32 %t.358, i32 addrspace(3)* %t.357, align 4, !dbg !13
  br label %lane.merged.354, !dbg !13
lane.merged.354:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.359 = mul i32 0, 4, !dbg !13
  %t.360 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.359, !dbg !13
  %t.361 = bitcast i8 addrspace(3)* %t.360 to i32 addrspace(3)*, !dbg !13
  %t.362 = load i32, i32 addrspace(3)* %t.361, align 4, !dbg !13
  %t.363 = mul i32 1, 4, !dbg !13
  %t.364 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.363, !dbg !13
  %t.365 = bitcast i8 addrspace(3)* %t.364 to i32 addrspace(3)*, !dbg !13
  %t.366 = load i32, i32 addrspace(3)* %t.365, align 4, !dbg !13
  %t.367 = add i32 %t.362, %t.366, !dbg !13
  %t.368 = mul i32 2, 4, !dbg !13
  %t.369 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.368, !dbg !13
  %t.370 = bitcast i8 addrspace(3)* %t.369 to i32 addrspace(3)*, !dbg !13
  %t.371 = load i32, i32 addrspace(3)* %t.370, align 4, !dbg !13
  %t.372 = add i32 %t.367, %t.371, !dbg !13
  %t.373 = mul i32 3, 4, !dbg !13
  %t.374 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.373, !dbg !13
  %t.375 = bitcast i8 addrspace(3)* %t.374 to i32 addrspace(3)*, !dbg !13
  %t.376 = load i32, i32 addrspace(3)* %t.375, align 4, !dbg !13
  %t.377 = add i32 %t.372, %t.376, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.378 = icmp ne i32 %t.377, 0, !dbg !13
  %t.379 = select i1 %t.378, float %t.273, float 0x0000000000000000, !dbg !13
  %t.380 = mul i64 %t.152, 64, !dbg !13
  %t.381 = add i64 %t.380, %t.159, !dbg !13
  %t.382 = getelementptr float, float* %krn.table.145.local, i64 %t.381, !dbg !13
  store float %t.379, float* %t.382, align 4, !dbg !13
  %t.383 = getelementptr i1, i1* %krn.table.145.valid.local, i64 %t.381, !dbg !13
  store i1 %t.378, i1* %t.383, align 1, !dbg !13
  %t.384 = load i64, i64* %krn.tile.axis.153.slot, !dbg !13
  %t.385 = add i64 %t.384, 1, !dbg !13
  store i64 %t.385, i64* %krn.tile.axis.153.slot, !dbg !13
  br label %tile.head.154, !dbg !10
tile.end.156:
  %t.386 = load i64, i64* %krn.tile.axis.146.slot, !dbg !13
  %t.387 = add i64 %t.386, 1, !dbg !13
  store i64 %t.387, i64* %krn.tile.axis.146.slot, !dbg !13
  br label %tile.head.147, !dbg !10
tile.end.149:
  %t.388 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.389 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.390 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.391 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.392 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.393 = mul i32 %t.389, %t.391, !dbg !13
  %t.394 = mul i32 %t.390, %t.391, !dbg !13
  %t.395 = mul i32 %t.394, %t.392, !dbg !13
  %t.396 = add i32 %t.388, %t.393, !dbg !13
  %t.397 = add i32 %t.396, %t.395, !dbg !13
  %t.398 = zext i32 %t.397 to i64, !dbg !13
  store i64 0, i64* %krn.count.399.slot, !dbg !13
  br label %count.head.400, !dbg !13
count.head.400:
  %t.403 = load i64, i64* %krn.count.399.slot, !dbg !13
  %t.404 = icmp slt i64 %t.403, 1, !dbg !13
  br i1 %t.404, label %count.body.401, label %count.end.402, !dbg !13
count.body.401:
  %t.405 = load i64, i64* %krn.count.399.slot, !dbg !13
  %t.406 = mul i64 %t.405, 128, !dbg !13
  %t.407 = add i64 %t.398, %t.406, !dbg !13
  %t.408 = icmp ult i64 %t.407, 64, !dbg !13
  %t.409 = select i1 %t.408, i64 %t.407, i64 63, !dbg !13
  %t.410 = urem i64 %t.409, 64, !dbg !13
  %t.411 = udiv i64 %t.409, 64, !dbg !13
  %t.412 = getelementptr float, float* %acc.local, i64 %t.405, !dbg !13
  %t.413 = getelementptr i1, i1* %acc.valid.local, i64 %t.405, !dbg !13
  %t.414 = load float, float* %t.412, align 4, !dbg !13
  %t.415 = load i1, i1* %t.413, align 1, !dbg !13
  %t.416 = mul i64 0, 64, !dbg !13
  %t.417 = add i64 %t.416, %t.410, !dbg !13
  %t.418 = getelementptr float, float* %krn.table.145.local, i64 %t.417, !dbg !13
  %t.419 = getelementptr i1, i1* %krn.table.145.valid.local, i64 %t.417, !dbg !13
  %t.420 = load float, float* %t.418, align 4, !dbg !13
  %t.421 = load i1, i1* %t.419, align 1, !dbg !13
  %t.422 = fadd float %t.414, %t.420, !dbg !13
  %t.423 = and i1 %t.415, %t.421, !dbg !13
  %t.424 = getelementptr float, float* %acc.local, i64 %t.405, !dbg !13
  store float %t.422, float* %t.424, align 4, !dbg !13
  %t.425 = getelementptr i1, i1* %acc.valid.local, i64 %t.405, !dbg !13
  store i1 %t.423, i1* %t.425, align 1, !dbg !13
  %t.426 = load i64, i64* %krn.count.399.slot, !dbg !13
  %t.427 = add i64 %t.426, 1, !dbg !13
  store i64 %t.427, i64* %krn.count.399.slot, !dbg !13
  br label %count.head.400, !dbg !10
count.end.402:
  %t.428 = load i64, i64* %krn.count.94.slot, !dbg !13
  %t.429 = add i64 %t.428, 64, !dbg !13
  store i64 %t.429, i64* %krn.count.94.slot, !dbg !13
  br label %for.head.95, !dbg !13
for.end.97:
  %t.430 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.431 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.432 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.433 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.434 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.435 = mul i32 %t.431, %t.433, !dbg !14
  %t.436 = mul i32 %t.432, %t.433, !dbg !14
  %t.437 = mul i32 %t.436, %t.434, !dbg !14
  %t.438 = add i32 %t.430, %t.435, !dbg !14
  %t.439 = add i32 %t.438, %t.437, !dbg !14
  %t.440 = zext i32 %t.439 to i64, !dbg !14
  store i64 0, i64* %krn.count.441.slot, !dbg !14
  br label %count.head.442, !dbg !14
count.head.442:
  %t.445 = load i64, i64* %krn.count.441.slot, !dbg !14
  %t.446 = icmp slt i64 %t.445, 1, !dbg !14
  br i1 %t.446, label %count.body.443, label %count.end.444, !dbg !14
count.body.443:
  %t.447 = load i64, i64* %krn.count.441.slot, !dbg !14
  %t.448 = mul i64 %t.447, 128, !dbg !14
  %t.449 = add i64 %t.440, %t.448, !dbg !14
  %t.450 = icmp ult i64 %t.449, 64, !dbg !14
  %t.451 = select i1 %t.450, i64 %t.449, i64 63, !dbg !14
  %t.452 = urem i64 %t.451, 64, !dbg !14
  %t.453 = udiv i64 %t.451, 64, !dbg !14
  %t.454 = getelementptr float, float* %acc.local, i64 %t.447, !dbg !14
  %t.455 = getelementptr i1, i1* %acc.valid.local, i64 %t.447, !dbg !14
  %t.456 = load float, float* %t.454, align 4, !dbg !14
  %t.457 = load i1, i1* %t.455, align 1, !dbg !14
  %t.458 = load i32, i32* %b.slot, !dbg !14
  %t.459 = zext i32 %t.458 to i64, !dbg !14
  %t.460 = icmp ult i64 %t.459, %total_n0, !dbg !14
  %t.461 = add i64 0, %t.453, !dbg !14
  %t.462 = icmp ult i64 %t.461, %total_n1, !dbg !14
  %t.463 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !14
  %t.464 = zext i32 %t.463 to i64, !dbg !14
  %t.465 = mul i64 %t.464, 64, !dbg !14
  %t.466 = add i64 %t.465, %t.452, !dbg !14
  %t.467 = icmp ult i64 %t.466, %total_n2, !dbg !14
  %t.468 = and i1 %t.457, %t.450, !dbg !14
  %t.469 = and i1 %t.468, %t.460, !dbg !14
  %t.470 = and i1 %t.469, %t.462, !dbg !14
  %t.471 = and i1 %t.470, %t.467, !dbg !14
  br i1 %t.471, label %guard.taken.472, label %guard.skip.473, !dbg !14
guard.taken.472:
  %t.474 = mul i64 %t.459, %total_s0, !dbg !14
  %t.475 = add i64 %total_off, %t.474, !dbg !14
  %t.476 = mul i64 %t.461, %total_s1, !dbg !14
  %t.477 = add i64 %t.475, %t.476, !dbg !14
  %t.478 = mul i64 %t.466, %total_s2, !dbg !14
  %t.479 = add i64 %t.477, %t.478, !dbg !14
  %t.480 = mul i64 %t.479, 4, !dbg !14
  %t.481 = getelementptr i8, i8 addrspace(1)* %total, i64 %t.480, !dbg !14
  %t.482 = bitcast i8 addrspace(1)* %t.481 to float addrspace(1)*, !dbg !14
  store float %t.456, float addrspace(1)* %t.482, align 4, !dbg !14
  br label %guard.skip.473, !dbg !14
guard.skip.473:
  %t.483 = load i64, i64* %krn.count.441.slot, !dbg !14
  %t.484 = add i64 %t.483, 1, !dbg !14
  store i64 %t.484, i64* %krn.count.441.slot, !dbg !14
  br label %count.head.442, !dbg !10
count.end.444:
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
!15 = !{}
!16 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!18 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!19 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 168, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!20 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!21 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!22 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!23 = !{!16, !17, !18, !19, !20, !21, !22}
!24 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_exp_middle, !15, !23}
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
