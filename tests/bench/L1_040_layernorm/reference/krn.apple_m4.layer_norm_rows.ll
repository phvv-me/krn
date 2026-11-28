; krn 0.0.1, kernel layer_norm_rows, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
@krn.stage.766 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.766.valid = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1404 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1404.valid = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1455 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1455.valid = internal addrspace(3) global [16 x i8] undef, align 16
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)
declare float @llvm.sqrt.f32(float)

define void @layer_norm_rows(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(2)* %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n1.slot = getelementptr i64, i64 addrspace(2)* %x_n1.base, i64 1
  %x_n1 = load i64, i64 addrspace(2)* %x_n1.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 4
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %y_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n0.slot = getelementptr i64, i64 addrspace(2)* %y_n0.base, i64 5
  %y_n0 = load i64, i64 addrspace(2)* %y_n0.slot, align 8
  %y_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n1.slot = getelementptr i64, i64 addrspace(2)* %y_n1.base, i64 6
  %y_n1 = load i64, i64 addrspace(2)* %y_n1.slot, align 8
  %y_s0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_s0.slot = getelementptr i64, i64 addrspace(2)* %y_s0.base, i64 7
  %y_s0 = load i64, i64 addrspace(2)* %y_s0.slot, align 8
  %y_s1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_s1.slot = getelementptr i64, i64 addrspace(2)* %y_s1.base, i64 8
  %y_s1 = load i64, i64 addrspace(2)* %y_s1.slot, align 8
  %y_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_off.slot = getelementptr i64, i64 addrspace(2)* %y_off.base, i64 9
  %y_off = load i64, i64 addrspace(2)* %y_off.slot, align 8
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %mean.box0.low.slot = alloca i64, !dbg !6
  %mean.box0.high.slot = alloca i64, !dbg !6
  %mean.box1.low.slot = alloca i64, !dbg !6
  %mean.box1.high.slot = alloca i64, !dbg !6
  %krn.count.12.slot = alloca i64, !dbg !6
  %cs_start.slot = alloca i64, !dbg !6
  %krn.count.29.slot = alloca i64, !dbg !6
  %krn.tile.axis.67.slot = alloca i64, !dbg !6
  %krn.tile.axis.74.slot = alloca i64, !dbg !6
  %krn.lane.acc.93.slot = alloca float, !dbg !6
  %krn.lane.acc.363.slot = alloca i32, !dbg !6
  %krn.count.632.slot = alloca i64, !dbg !6
  %krn.count.678.slot = alloca i64, !dbg !6
  %variance.box0.low.slot = alloca i64, !dbg !6
  %variance.box0.high.slot = alloca i64, !dbg !6
  %variance.box1.low.slot = alloca i64, !dbg !6
  %variance.box1.high.slot = alloca i64, !dbg !6
  %krn.count.712.slot = alloca i64, !dbg !6
  %cs_start_2.slot = alloca i64, !dbg !6
  %krn.count.729.slot = alloca i64, !dbg !6
  %centered.box0.low.slot = alloca i64, !dbg !6
  %centered.box0.high.slot = alloca i64, !dbg !6
  %centered.box1.low.slot = alloca i64, !dbg !6
  %centered.box1.high.slot = alloca i64, !dbg !6
  %krn.count.778.slot = alloca i64, !dbg !6
  %krn.count.828.slot = alloca i64, !dbg !6
  %krn.tile.axis.919.slot = alloca i64, !dbg !6
  %krn.tile.axis.926.slot = alloca i64, !dbg !6
  %krn.lane.acc.946.slot = alloca float, !dbg !6
  %krn.lane.acc.1136.slot = alloca i32, !dbg !6
  %krn.count.1325.slot = alloca i64, !dbg !6
  %scale.box0.low.slot = alloca i64, !dbg !6
  %scale.box0.high.slot = alloca i64, !dbg !6
  %scale.box1.low.slot = alloca i64, !dbg !6
  %scale.box1.high.slot = alloca i64, !dbg !6
  %krn.count.1371.slot = alloca i64, !dbg !6
  %cs_start_3.slot = alloca i64, !dbg !6
  %krn.count.1397.slot = alloca i64, !dbg !6
  %krn.count.1416.slot = alloca i64, !dbg !6
  %krn.count.1467.slot = alloca i64, !dbg !6
  %krn.count.1517.slot = alloca i64, !dbg !6
  %mean.slot = alloca [1 x float], !dbg !6
  %mean.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.66.slot = alloca [1 x float], !dbg !6
  %krn.table.66.valid.slot = alloca [1 x i1], !dbg !6
  %variance.slot = alloca [1 x float], !dbg !6
  %variance.valid.slot = alloca [1 x i1], !dbg !6
  %centered.slot = alloca [8 x float], !dbg !6
  %centered.valid.slot = alloca [8 x i1], !dbg !6
  %krn.table.918.slot = alloca [1 x float], !dbg !6
  %krn.table.918.valid.slot = alloca [1 x i1], !dbg !6
  %scale.slot = alloca [1 x float], !dbg !6
  %scale.valid.slot = alloca [1 x i1], !dbg !6
  %mean.local = bitcast [1 x float]* %mean.slot to float*, !dbg !6
  %mean.valid.local = bitcast [1 x i1]* %mean.valid.slot to i1*, !dbg !6
  %krn.table.66.local = bitcast [1 x float]* %krn.table.66.slot to float*, !dbg !6
  %krn.table.66.valid.local = bitcast [1 x i1]* %krn.table.66.valid.slot to i1*, !dbg !6
  %variance.local = bitcast [1 x float]* %variance.slot to float*, !dbg !6
  %variance.valid.local = bitcast [1 x i1]* %variance.valid.slot to i1*, !dbg !6
  %centered.local = bitcast [8 x float]* %centered.slot to float*, !dbg !6
  %centered.valid.local = bitcast [8 x i1]* %centered.valid.slot to i1*, !dbg !6
  %krn.table.918.local = bitcast [1 x float]* %krn.table.918.slot to float*, !dbg !6
  %krn.table.918.valid.local = bitcast [1 x i1]* %krn.table.918.valid.slot to i1*, !dbg !6
  %scale.local = bitcast [1 x float]* %scale.slot to float*, !dbg !6
  %scale.valid.local = bitcast [1 x i1]* %scale.valid.slot to i1*, !dbg !6
  store i64 0, i64* %mean.box0.low.slot, !dbg !7
  store i64 1, i64* %mean.box0.high.slot, !dbg !7
  store i64 0, i64* %mean.box1.low.slot, !dbg !7
  store i64 1, i64* %mean.box1.high.slot, !dbg !7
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
  %t.17 = icmp slt i64 %t.16, 1, !dbg !7
  br i1 %t.17, label %count.body.14, label %count.end.15, !dbg !7
count.body.14:
  %t.18 = load i64, i64* %krn.count.12.slot, !dbg !7
  %t.19 = mul i64 %t.18, 128, !dbg !7
  %t.20 = add i64 %t.11, %t.19, !dbg !7
  %t.21 = icmp ult i64 %t.20, 1, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 0, !dbg !7
  %t.23 = urem i64 %t.22, 1, !dbg !7
  %t.24 = udiv i64 %t.22, 1, !dbg !7
  %t.25 = getelementptr float, float* %mean.local, i64 %t.18, !dbg !7
  store float 0x0000000000000000, float* %t.25, align 4, !dbg !7
  %t.26 = getelementptr i1, i1* %mean.valid.local, i64 %t.18, !dbg !7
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
  %t.34 = icmp slt i64 %t.33, %x_n1, !dbg !9
  br i1 %t.34, label %for.body.31, label %for.end.32, !dbg !9
for.body.31:
  %t.35 = load i64, i64* %krn.count.29.slot, !dbg !9
  store i64 %t.35, i64* %cs_start.slot, !dbg !9
  %t.36 = load i64, i64* %mean.box0.low.slot, !dbg !10
  %t.37 = load i64, i64* %mean.box0.high.slot, !dbg !10
  %t.38 = load i64, i64* %mean.box1.low.slot, !dbg !10
  %t.39 = load i64, i64* %mean.box1.high.slot, !dbg !10
  %t.40 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.41 = zext i32 %t.40 to i64, !dbg !10
  %t.42 = mul i64 %t.41, 1, !dbg !10
  %t.43 = icmp slt i64 %t.42, 0, !dbg !10
  %t.44 = sub i64 0, %t.42, !dbg !10
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !10
  %t.46 = sub i64 %x_n0, %t.42, !dbg !10
  %t.47 = icmp slt i64 1, %t.46, !dbg !10
  %t.48 = select i1 %t.47, i64 1, i64 %t.46, !dbg !10
  %t.49 = load i64, i64* %cs_start.slot, !dbg !10
  %t.50 = icmp slt i64 %t.49, 0, !dbg !10
  %t.51 = sub i64 0, %t.49, !dbg !10
  %t.52 = select i1 %t.50, i64 %t.51, i64 0, !dbg !10
  %t.53 = sub i64 %x_n1, %t.49, !dbg !10
  %t.54 = icmp slt i64 1024, %t.53, !dbg !10
  %t.55 = select i1 %t.54, i64 1024, i64 %t.53, !dbg !10
  %t.56 = icmp slt i64 %t.52, %t.55, !dbg !10
  %t.57 = select i1 %t.56, i64 1, i64 0, !dbg !10
  %t.58 = icmp sgt i64 %t.36, %t.45, !dbg !10
  %t.59 = select i1 %t.58, i64 %t.36, i64 %t.45, !dbg !10
  %t.60 = icmp slt i64 %t.48, %t.37, !dbg !10
  %t.61 = select i1 %t.60, i64 %t.48, i64 %t.37, !dbg !10
  %t.62 = icmp sgt i64 %t.38, 0, !dbg !10
  %t.63 = select i1 %t.62, i64 %t.38, i64 0, !dbg !10
  %t.64 = icmp slt i64 %t.57, %t.39, !dbg !10
  %t.65 = select i1 %t.64, i64 %t.57, i64 %t.39, !dbg !10
  store i64 %t.59, i64* %mean.box0.low.slot, !dbg !10
  store i64 %t.61, i64* %mean.box0.high.slot, !dbg !10
  store i64 %t.63, i64* %mean.box1.low.slot, !dbg !10
  store i64 %t.65, i64* %mean.box1.high.slot, !dbg !10
  store i64 0, i64* %krn.tile.axis.67.slot, !dbg !10
  br label %tile.head.68, !dbg !10
tile.head.68:
  %t.71 = load i64, i64* %krn.tile.axis.67.slot, !dbg !10
  %t.72 = icmp slt i64 %t.71, 1, !dbg !10
  br i1 %t.72, label %tile.body.69, label %tile.end.70, !dbg !10
tile.body.69:
  %t.73 = load i64, i64* %krn.tile.axis.67.slot, !dbg !10
  store i64 0, i64* %krn.tile.axis.74.slot, !dbg !10
  br label %tile.head.75, !dbg !10
tile.head.75:
  %t.78 = load i64, i64* %krn.tile.axis.74.slot, !dbg !10
  %t.79 = icmp slt i64 %t.78, 1, !dbg !10
  br i1 %t.79, label %tile.body.76, label %tile.end.77, !dbg !10
tile.body.76:
  %t.80 = load i64, i64* %krn.tile.axis.74.slot, !dbg !10
  %t.81 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.82 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.83 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.84 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.85 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.86 = mul i32 %t.82, %t.84, !dbg !10
  %t.87 = mul i32 %t.83, %t.84, !dbg !10
  %t.88 = mul i32 %t.87, %t.85, !dbg !10
  %t.89 = add i32 %t.81, %t.86, !dbg !10
  %t.90 = add i32 %t.89, %t.88, !dbg !10
  %t.91 = zext i32 %t.90 to i64, !dbg !10
  %t.92 = trunc i64 %t.91 to i32, !dbg !10
  store float 0x8000000000000000, float* %krn.lane.acc.93.slot, !dbg !10
  %t.94 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.95 = zext i32 %t.94 to i64, !dbg !10
  %t.96 = mul i64 %t.95, 1, !dbg !10
  %t.97 = add i64 %t.96, %t.73, !dbg !10
  %t.98 = icmp ult i64 %t.97, %x_n0, !dbg !10
  %t.99 = load i64, i64* %cs_start.slot, !dbg !10
  %t.100 = add i64 %t.99, %t.91, !dbg !10
  %t.101 = icmp ult i64 %t.100, %x_n1, !dbg !10
  %t.102 = and i1 %t.98, %t.101, !dbg !10
  br i1 %t.102, label %tile.load.103, label %tile.miss.104, !dbg !10
tile.load.103:
  %t.106 = mul i64 %t.97, %x_s0, !dbg !10
  %t.107 = add i64 %x_off, %t.106, !dbg !10
  %t.108 = mul i64 %t.100, %x_s1, !dbg !10
  %t.109 = add i64 %t.107, %t.108, !dbg !10
  %t.110 = mul i64 %t.109, 4, !dbg !10
  %t.111 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.110, !dbg !10
  %t.112 = bitcast i8 addrspace(1)* %t.111 to float addrspace(1)*, !dbg !10
  %t.113 = load float, float addrspace(1)* %t.112, align 4, !dbg !10
  br label %tile.end.105, !dbg !10
tile.miss.104:
  br label %tile.end.105, !dbg !10
tile.end.105:
  %t.114 = phi float [ %t.113, %tile.load.103 ], [ 0x0000000000000000, %tile.miss.104 ], !dbg !10
  %t.115 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.116 = fadd float %t.115, %t.114, !dbg !10
  %t.117 = select i1 %t.102, float %t.116, float %t.115, !dbg !10
  store float %t.117, float* %krn.lane.acc.93.slot, !dbg !10
  %t.118 = add i64 %t.91, 128, !dbg !10
  %t.119 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.120 = zext i32 %t.119 to i64, !dbg !10
  %t.121 = mul i64 %t.120, 1, !dbg !10
  %t.122 = add i64 %t.121, %t.73, !dbg !10
  %t.123 = icmp ult i64 %t.122, %x_n0, !dbg !10
  %t.124 = load i64, i64* %cs_start.slot, !dbg !10
  %t.125 = add i64 %t.124, %t.118, !dbg !10
  %t.126 = icmp ult i64 %t.125, %x_n1, !dbg !10
  %t.127 = and i1 %t.123, %t.126, !dbg !10
  br i1 %t.127, label %tile.load.128, label %tile.miss.129, !dbg !10
tile.load.128:
  %t.131 = mul i64 %t.122, %x_s0, !dbg !10
  %t.132 = add i64 %x_off, %t.131, !dbg !10
  %t.133 = mul i64 %t.125, %x_s1, !dbg !10
  %t.134 = add i64 %t.132, %t.133, !dbg !10
  %t.135 = mul i64 %t.134, 4, !dbg !10
  %t.136 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.135, !dbg !10
  %t.137 = bitcast i8 addrspace(1)* %t.136 to float addrspace(1)*, !dbg !10
  %t.138 = load float, float addrspace(1)* %t.137, align 4, !dbg !10
  br label %tile.end.130, !dbg !10
tile.miss.129:
  br label %tile.end.130, !dbg !10
tile.end.130:
  %t.139 = phi float [ %t.138, %tile.load.128 ], [ 0x0000000000000000, %tile.miss.129 ], !dbg !10
  %t.140 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.141 = fadd float %t.140, %t.139, !dbg !10
  %t.142 = select i1 %t.127, float %t.141, float %t.140, !dbg !10
  store float %t.142, float* %krn.lane.acc.93.slot, !dbg !10
  %t.143 = add i64 %t.91, 256, !dbg !10
  %t.144 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.145 = zext i32 %t.144 to i64, !dbg !10
  %t.146 = mul i64 %t.145, 1, !dbg !10
  %t.147 = add i64 %t.146, %t.73, !dbg !10
  %t.148 = icmp ult i64 %t.147, %x_n0, !dbg !10
  %t.149 = load i64, i64* %cs_start.slot, !dbg !10
  %t.150 = add i64 %t.149, %t.143, !dbg !10
  %t.151 = icmp ult i64 %t.150, %x_n1, !dbg !10
  %t.152 = and i1 %t.148, %t.151, !dbg !10
  br i1 %t.152, label %tile.load.153, label %tile.miss.154, !dbg !10
tile.load.153:
  %t.156 = mul i64 %t.147, %x_s0, !dbg !10
  %t.157 = add i64 %x_off, %t.156, !dbg !10
  %t.158 = mul i64 %t.150, %x_s1, !dbg !10
  %t.159 = add i64 %t.157, %t.158, !dbg !10
  %t.160 = mul i64 %t.159, 4, !dbg !10
  %t.161 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.160, !dbg !10
  %t.162 = bitcast i8 addrspace(1)* %t.161 to float addrspace(1)*, !dbg !10
  %t.163 = load float, float addrspace(1)* %t.162, align 4, !dbg !10
  br label %tile.end.155, !dbg !10
tile.miss.154:
  br label %tile.end.155, !dbg !10
tile.end.155:
  %t.164 = phi float [ %t.163, %tile.load.153 ], [ 0x0000000000000000, %tile.miss.154 ], !dbg !10
  %t.165 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.166 = fadd float %t.165, %t.164, !dbg !10
  %t.167 = select i1 %t.152, float %t.166, float %t.165, !dbg !10
  store float %t.167, float* %krn.lane.acc.93.slot, !dbg !10
  %t.168 = add i64 %t.91, 384, !dbg !10
  %t.169 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.170 = zext i32 %t.169 to i64, !dbg !10
  %t.171 = mul i64 %t.170, 1, !dbg !10
  %t.172 = add i64 %t.171, %t.73, !dbg !10
  %t.173 = icmp ult i64 %t.172, %x_n0, !dbg !10
  %t.174 = load i64, i64* %cs_start.slot, !dbg !10
  %t.175 = add i64 %t.174, %t.168, !dbg !10
  %t.176 = icmp ult i64 %t.175, %x_n1, !dbg !10
  %t.177 = and i1 %t.173, %t.176, !dbg !10
  br i1 %t.177, label %tile.load.178, label %tile.miss.179, !dbg !10
tile.load.178:
  %t.181 = mul i64 %t.172, %x_s0, !dbg !10
  %t.182 = add i64 %x_off, %t.181, !dbg !10
  %t.183 = mul i64 %t.175, %x_s1, !dbg !10
  %t.184 = add i64 %t.182, %t.183, !dbg !10
  %t.185 = mul i64 %t.184, 4, !dbg !10
  %t.186 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.185, !dbg !10
  %t.187 = bitcast i8 addrspace(1)* %t.186 to float addrspace(1)*, !dbg !10
  %t.188 = load float, float addrspace(1)* %t.187, align 4, !dbg !10
  br label %tile.end.180, !dbg !10
tile.miss.179:
  br label %tile.end.180, !dbg !10
tile.end.180:
  %t.189 = phi float [ %t.188, %tile.load.178 ], [ 0x0000000000000000, %tile.miss.179 ], !dbg !10
  %t.190 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.191 = fadd float %t.190, %t.189, !dbg !10
  %t.192 = select i1 %t.177, float %t.191, float %t.190, !dbg !10
  store float %t.192, float* %krn.lane.acc.93.slot, !dbg !10
  %t.193 = add i64 %t.91, 512, !dbg !10
  %t.194 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.195 = zext i32 %t.194 to i64, !dbg !10
  %t.196 = mul i64 %t.195, 1, !dbg !10
  %t.197 = add i64 %t.196, %t.73, !dbg !10
  %t.198 = icmp ult i64 %t.197, %x_n0, !dbg !10
  %t.199 = load i64, i64* %cs_start.slot, !dbg !10
  %t.200 = add i64 %t.199, %t.193, !dbg !10
  %t.201 = icmp ult i64 %t.200, %x_n1, !dbg !10
  %t.202 = and i1 %t.198, %t.201, !dbg !10
  br i1 %t.202, label %tile.load.203, label %tile.miss.204, !dbg !10
tile.load.203:
  %t.206 = mul i64 %t.197, %x_s0, !dbg !10
  %t.207 = add i64 %x_off, %t.206, !dbg !10
  %t.208 = mul i64 %t.200, %x_s1, !dbg !10
  %t.209 = add i64 %t.207, %t.208, !dbg !10
  %t.210 = mul i64 %t.209, 4, !dbg !10
  %t.211 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.210, !dbg !10
  %t.212 = bitcast i8 addrspace(1)* %t.211 to float addrspace(1)*, !dbg !10
  %t.213 = load float, float addrspace(1)* %t.212, align 4, !dbg !10
  br label %tile.end.205, !dbg !10
tile.miss.204:
  br label %tile.end.205, !dbg !10
tile.end.205:
  %t.214 = phi float [ %t.213, %tile.load.203 ], [ 0x0000000000000000, %tile.miss.204 ], !dbg !10
  %t.215 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.216 = fadd float %t.215, %t.214, !dbg !10
  %t.217 = select i1 %t.202, float %t.216, float %t.215, !dbg !10
  store float %t.217, float* %krn.lane.acc.93.slot, !dbg !10
  %t.218 = add i64 %t.91, 640, !dbg !10
  %t.219 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.220 = zext i32 %t.219 to i64, !dbg !10
  %t.221 = mul i64 %t.220, 1, !dbg !10
  %t.222 = add i64 %t.221, %t.73, !dbg !10
  %t.223 = icmp ult i64 %t.222, %x_n0, !dbg !10
  %t.224 = load i64, i64* %cs_start.slot, !dbg !10
  %t.225 = add i64 %t.224, %t.218, !dbg !10
  %t.226 = icmp ult i64 %t.225, %x_n1, !dbg !10
  %t.227 = and i1 %t.223, %t.226, !dbg !10
  br i1 %t.227, label %tile.load.228, label %tile.miss.229, !dbg !10
tile.load.228:
  %t.231 = mul i64 %t.222, %x_s0, !dbg !10
  %t.232 = add i64 %x_off, %t.231, !dbg !10
  %t.233 = mul i64 %t.225, %x_s1, !dbg !10
  %t.234 = add i64 %t.232, %t.233, !dbg !10
  %t.235 = mul i64 %t.234, 4, !dbg !10
  %t.236 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.235, !dbg !10
  %t.237 = bitcast i8 addrspace(1)* %t.236 to float addrspace(1)*, !dbg !10
  %t.238 = load float, float addrspace(1)* %t.237, align 4, !dbg !10
  br label %tile.end.230, !dbg !10
tile.miss.229:
  br label %tile.end.230, !dbg !10
tile.end.230:
  %t.239 = phi float [ %t.238, %tile.load.228 ], [ 0x0000000000000000, %tile.miss.229 ], !dbg !10
  %t.240 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.241 = fadd float %t.240, %t.239, !dbg !10
  %t.242 = select i1 %t.227, float %t.241, float %t.240, !dbg !10
  store float %t.242, float* %krn.lane.acc.93.slot, !dbg !10
  %t.243 = add i64 %t.91, 768, !dbg !10
  %t.244 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.245 = zext i32 %t.244 to i64, !dbg !10
  %t.246 = mul i64 %t.245, 1, !dbg !10
  %t.247 = add i64 %t.246, %t.73, !dbg !10
  %t.248 = icmp ult i64 %t.247, %x_n0, !dbg !10
  %t.249 = load i64, i64* %cs_start.slot, !dbg !10
  %t.250 = add i64 %t.249, %t.243, !dbg !10
  %t.251 = icmp ult i64 %t.250, %x_n1, !dbg !10
  %t.252 = and i1 %t.248, %t.251, !dbg !10
  br i1 %t.252, label %tile.load.253, label %tile.miss.254, !dbg !10
tile.load.253:
  %t.256 = mul i64 %t.247, %x_s0, !dbg !10
  %t.257 = add i64 %x_off, %t.256, !dbg !10
  %t.258 = mul i64 %t.250, %x_s1, !dbg !10
  %t.259 = add i64 %t.257, %t.258, !dbg !10
  %t.260 = mul i64 %t.259, 4, !dbg !10
  %t.261 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.260, !dbg !10
  %t.262 = bitcast i8 addrspace(1)* %t.261 to float addrspace(1)*, !dbg !10
  %t.263 = load float, float addrspace(1)* %t.262, align 4, !dbg !10
  br label %tile.end.255, !dbg !10
tile.miss.254:
  br label %tile.end.255, !dbg !10
tile.end.255:
  %t.264 = phi float [ %t.263, %tile.load.253 ], [ 0x0000000000000000, %tile.miss.254 ], !dbg !10
  %t.265 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.266 = fadd float %t.265, %t.264, !dbg !10
  %t.267 = select i1 %t.252, float %t.266, float %t.265, !dbg !10
  store float %t.267, float* %krn.lane.acc.93.slot, !dbg !10
  %t.268 = add i64 %t.91, 896, !dbg !10
  %t.269 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.270 = zext i32 %t.269 to i64, !dbg !10
  %t.271 = mul i64 %t.270, 1, !dbg !10
  %t.272 = add i64 %t.271, %t.73, !dbg !10
  %t.273 = icmp ult i64 %t.272, %x_n0, !dbg !10
  %t.274 = load i64, i64* %cs_start.slot, !dbg !10
  %t.275 = add i64 %t.274, %t.268, !dbg !10
  %t.276 = icmp ult i64 %t.275, %x_n1, !dbg !10
  %t.277 = and i1 %t.273, %t.276, !dbg !10
  br i1 %t.277, label %tile.load.278, label %tile.miss.279, !dbg !10
tile.load.278:
  %t.281 = mul i64 %t.272, %x_s0, !dbg !10
  %t.282 = add i64 %x_off, %t.281, !dbg !10
  %t.283 = mul i64 %t.275, %x_s1, !dbg !10
  %t.284 = add i64 %t.282, %t.283, !dbg !10
  %t.285 = mul i64 %t.284, 4, !dbg !10
  %t.286 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.285, !dbg !10
  %t.287 = bitcast i8 addrspace(1)* %t.286 to float addrspace(1)*, !dbg !10
  %t.288 = load float, float addrspace(1)* %t.287, align 4, !dbg !10
  br label %tile.end.280, !dbg !10
tile.miss.279:
  br label %tile.end.280, !dbg !10
tile.end.280:
  %t.289 = phi float [ %t.288, %tile.load.278 ], [ 0x0000000000000000, %tile.miss.279 ], !dbg !10
  %t.290 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.291 = fadd float %t.290, %t.289, !dbg !10
  %t.292 = select i1 %t.277, float %t.291, float %t.290, !dbg !10
  store float %t.292, float* %krn.lane.acc.93.slot, !dbg !10
  %t.293 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.294 = bitcast float %t.293 to i32, !dbg !10
  %t.295 = trunc i32 16 to i16, !dbg !10
  %t.296 = call i32 @air.simd_shuffle_xor.i32(i32 %t.294, i16 %t.295), !dbg !10
  %t.297 = bitcast i32 %t.296 to float, !dbg !10
  %t.298 = fadd float %t.293, %t.297, !dbg !10
  store float %t.298, float* %krn.lane.acc.93.slot, !dbg !10
  %t.299 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.300 = bitcast float %t.299 to i32, !dbg !10
  %t.301 = trunc i32 8 to i16, !dbg !10
  %t.302 = call i32 @air.simd_shuffle_xor.i32(i32 %t.300, i16 %t.301), !dbg !10
  %t.303 = bitcast i32 %t.302 to float, !dbg !10
  %t.304 = fadd float %t.299, %t.303, !dbg !10
  store float %t.304, float* %krn.lane.acc.93.slot, !dbg !10
  %t.305 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.306 = bitcast float %t.305 to i32, !dbg !10
  %t.307 = trunc i32 4 to i16, !dbg !10
  %t.308 = call i32 @air.simd_shuffle_xor.i32(i32 %t.306, i16 %t.307), !dbg !10
  %t.309 = bitcast i32 %t.308 to float, !dbg !10
  %t.310 = fadd float %t.305, %t.309, !dbg !10
  store float %t.310, float* %krn.lane.acc.93.slot, !dbg !10
  %t.311 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.312 = bitcast float %t.311 to i32, !dbg !10
  %t.313 = trunc i32 2 to i16, !dbg !10
  %t.314 = call i32 @air.simd_shuffle_xor.i32(i32 %t.312, i16 %t.313), !dbg !10
  %t.315 = bitcast i32 %t.314 to float, !dbg !10
  %t.316 = fadd float %t.311, %t.315, !dbg !10
  store float %t.316, float* %krn.lane.acc.93.slot, !dbg !10
  %t.317 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  %t.318 = bitcast float %t.317 to i32, !dbg !10
  %t.319 = trunc i32 1 to i16, !dbg !10
  %t.320 = call i32 @air.simd_shuffle_xor.i32(i32 %t.318, i16 %t.319), !dbg !10
  %t.321 = bitcast i32 %t.320 to float, !dbg !10
  %t.322 = fadd float %t.317, %t.321, !dbg !10
  store float %t.322, float* %krn.lane.acc.93.slot, !dbg !10
  %t.323 = lshr i32 %t.92, 5, !dbg !10
  %t.324 = and i32 %t.92, 31, !dbg !10
  %t.325 = icmp eq i32 %t.324, 0, !dbg !10
  br i1 %t.325, label %lane.lead.326, label %lane.merged.327, !dbg !10
lane.lead.326:
  %t.328 = mul i32 %t.323, 4, !dbg !10
  %t.329 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.328, !dbg !10
  %t.330 = bitcast i8 addrspace(3)* %t.329 to float addrspace(3)*, !dbg !10
  %t.331 = load float, float* %krn.lane.acc.93.slot, !dbg !10
  store float %t.331, float addrspace(3)* %t.330, align 4, !dbg !10
  br label %lane.merged.327, !dbg !10
lane.merged.327:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.332 = mul i32 0, 4, !dbg !10
  %t.333 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.332, !dbg !10
  %t.334 = bitcast i8 addrspace(3)* %t.333 to float addrspace(3)*, !dbg !10
  %t.335 = load float, float addrspace(3)* %t.334, align 4, !dbg !10
  %t.336 = mul i32 1, 4, !dbg !10
  %t.337 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.336, !dbg !10
  %t.338 = bitcast i8 addrspace(3)* %t.337 to float addrspace(3)*, !dbg !10
  %t.339 = load float, float addrspace(3)* %t.338, align 4, !dbg !10
  %t.340 = fadd float %t.335, %t.339, !dbg !10
  %t.341 = mul i32 2, 4, !dbg !10
  %t.342 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.341, !dbg !10
  %t.343 = bitcast i8 addrspace(3)* %t.342 to float addrspace(3)*, !dbg !10
  %t.344 = load float, float addrspace(3)* %t.343, align 4, !dbg !10
  %t.345 = fadd float %t.340, %t.344, !dbg !10
  %t.346 = mul i32 3, 4, !dbg !10
  %t.347 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.346, !dbg !10
  %t.348 = bitcast i8 addrspace(3)* %t.347 to float addrspace(3)*, !dbg !10
  %t.349 = load float, float addrspace(3)* %t.348, align 4, !dbg !10
  %t.350 = fadd float %t.345, %t.349, !dbg !10
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.351 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.352 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.353 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.354 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.355 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.356 = mul i32 %t.352, %t.354, !dbg !10
  %t.357 = mul i32 %t.353, %t.354, !dbg !10
  %t.358 = mul i32 %t.357, %t.355, !dbg !10
  %t.359 = add i32 %t.351, %t.356, !dbg !10
  %t.360 = add i32 %t.359, %t.358, !dbg !10
  %t.361 = zext i32 %t.360 to i64, !dbg !10
  %t.362 = trunc i64 %t.361 to i32, !dbg !10
  store i32 0, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.364 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.365 = zext i32 %t.364 to i64, !dbg !10
  %t.366 = mul i64 %t.365, 1, !dbg !10
  %t.367 = add i64 %t.366, %t.73, !dbg !10
  %t.368 = icmp ult i64 %t.367, %x_n0, !dbg !10
  %t.369 = load i64, i64* %cs_start.slot, !dbg !10
  %t.370 = add i64 %t.369, %t.361, !dbg !10
  %t.371 = icmp ult i64 %t.370, %x_n1, !dbg !10
  %t.372 = and i1 %t.368, %t.371, !dbg !10
  br i1 %t.372, label %tile.load.373, label %tile.miss.374, !dbg !10
tile.load.373:
  %t.376 = mul i64 %t.367, %x_s0, !dbg !10
  %t.377 = add i64 %x_off, %t.376, !dbg !10
  %t.378 = mul i64 %t.370, %x_s1, !dbg !10
  %t.379 = add i64 %t.377, %t.378, !dbg !10
  %t.380 = mul i64 %t.379, 4, !dbg !10
  %t.381 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.380, !dbg !10
  %t.382 = bitcast i8 addrspace(1)* %t.381 to float addrspace(1)*, !dbg !10
  %t.383 = load float, float addrspace(1)* %t.382, align 4, !dbg !10
  br label %tile.end.375, !dbg !10
tile.miss.374:
  br label %tile.end.375, !dbg !10
tile.end.375:
  %t.384 = phi float [ %t.383, %tile.load.373 ], [ 0x0000000000000000, %tile.miss.374 ], !dbg !10
  %t.385 = zext i1 %t.372 to i32, !dbg !10
  %t.386 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.387 = add i32 %t.386, %t.385, !dbg !10
  store i32 %t.387, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.388 = add i64 %t.361, 128, !dbg !10
  %t.389 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.390 = zext i32 %t.389 to i64, !dbg !10
  %t.391 = mul i64 %t.390, 1, !dbg !10
  %t.392 = add i64 %t.391, %t.73, !dbg !10
  %t.393 = icmp ult i64 %t.392, %x_n0, !dbg !10
  %t.394 = load i64, i64* %cs_start.slot, !dbg !10
  %t.395 = add i64 %t.394, %t.388, !dbg !10
  %t.396 = icmp ult i64 %t.395, %x_n1, !dbg !10
  %t.397 = and i1 %t.393, %t.396, !dbg !10
  br i1 %t.397, label %tile.load.398, label %tile.miss.399, !dbg !10
tile.load.398:
  %t.401 = mul i64 %t.392, %x_s0, !dbg !10
  %t.402 = add i64 %x_off, %t.401, !dbg !10
  %t.403 = mul i64 %t.395, %x_s1, !dbg !10
  %t.404 = add i64 %t.402, %t.403, !dbg !10
  %t.405 = mul i64 %t.404, 4, !dbg !10
  %t.406 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.405, !dbg !10
  %t.407 = bitcast i8 addrspace(1)* %t.406 to float addrspace(1)*, !dbg !10
  %t.408 = load float, float addrspace(1)* %t.407, align 4, !dbg !10
  br label %tile.end.400, !dbg !10
tile.miss.399:
  br label %tile.end.400, !dbg !10
tile.end.400:
  %t.409 = phi float [ %t.408, %tile.load.398 ], [ 0x0000000000000000, %tile.miss.399 ], !dbg !10
  %t.410 = zext i1 %t.397 to i32, !dbg !10
  %t.411 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.412 = add i32 %t.411, %t.410, !dbg !10
  store i32 %t.412, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.413 = add i64 %t.361, 256, !dbg !10
  %t.414 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.415 = zext i32 %t.414 to i64, !dbg !10
  %t.416 = mul i64 %t.415, 1, !dbg !10
  %t.417 = add i64 %t.416, %t.73, !dbg !10
  %t.418 = icmp ult i64 %t.417, %x_n0, !dbg !10
  %t.419 = load i64, i64* %cs_start.slot, !dbg !10
  %t.420 = add i64 %t.419, %t.413, !dbg !10
  %t.421 = icmp ult i64 %t.420, %x_n1, !dbg !10
  %t.422 = and i1 %t.418, %t.421, !dbg !10
  br i1 %t.422, label %tile.load.423, label %tile.miss.424, !dbg !10
tile.load.423:
  %t.426 = mul i64 %t.417, %x_s0, !dbg !10
  %t.427 = add i64 %x_off, %t.426, !dbg !10
  %t.428 = mul i64 %t.420, %x_s1, !dbg !10
  %t.429 = add i64 %t.427, %t.428, !dbg !10
  %t.430 = mul i64 %t.429, 4, !dbg !10
  %t.431 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.430, !dbg !10
  %t.432 = bitcast i8 addrspace(1)* %t.431 to float addrspace(1)*, !dbg !10
  %t.433 = load float, float addrspace(1)* %t.432, align 4, !dbg !10
  br label %tile.end.425, !dbg !10
tile.miss.424:
  br label %tile.end.425, !dbg !10
tile.end.425:
  %t.434 = phi float [ %t.433, %tile.load.423 ], [ 0x0000000000000000, %tile.miss.424 ], !dbg !10
  %t.435 = zext i1 %t.422 to i32, !dbg !10
  %t.436 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.437 = add i32 %t.436, %t.435, !dbg !10
  store i32 %t.437, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.438 = add i64 %t.361, 384, !dbg !10
  %t.439 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.440 = zext i32 %t.439 to i64, !dbg !10
  %t.441 = mul i64 %t.440, 1, !dbg !10
  %t.442 = add i64 %t.441, %t.73, !dbg !10
  %t.443 = icmp ult i64 %t.442, %x_n0, !dbg !10
  %t.444 = load i64, i64* %cs_start.slot, !dbg !10
  %t.445 = add i64 %t.444, %t.438, !dbg !10
  %t.446 = icmp ult i64 %t.445, %x_n1, !dbg !10
  %t.447 = and i1 %t.443, %t.446, !dbg !10
  br i1 %t.447, label %tile.load.448, label %tile.miss.449, !dbg !10
tile.load.448:
  %t.451 = mul i64 %t.442, %x_s0, !dbg !10
  %t.452 = add i64 %x_off, %t.451, !dbg !10
  %t.453 = mul i64 %t.445, %x_s1, !dbg !10
  %t.454 = add i64 %t.452, %t.453, !dbg !10
  %t.455 = mul i64 %t.454, 4, !dbg !10
  %t.456 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.455, !dbg !10
  %t.457 = bitcast i8 addrspace(1)* %t.456 to float addrspace(1)*, !dbg !10
  %t.458 = load float, float addrspace(1)* %t.457, align 4, !dbg !10
  br label %tile.end.450, !dbg !10
tile.miss.449:
  br label %tile.end.450, !dbg !10
tile.end.450:
  %t.459 = phi float [ %t.458, %tile.load.448 ], [ 0x0000000000000000, %tile.miss.449 ], !dbg !10
  %t.460 = zext i1 %t.447 to i32, !dbg !10
  %t.461 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.462 = add i32 %t.461, %t.460, !dbg !10
  store i32 %t.462, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.463 = add i64 %t.361, 512, !dbg !10
  %t.464 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.465 = zext i32 %t.464 to i64, !dbg !10
  %t.466 = mul i64 %t.465, 1, !dbg !10
  %t.467 = add i64 %t.466, %t.73, !dbg !10
  %t.468 = icmp ult i64 %t.467, %x_n0, !dbg !10
  %t.469 = load i64, i64* %cs_start.slot, !dbg !10
  %t.470 = add i64 %t.469, %t.463, !dbg !10
  %t.471 = icmp ult i64 %t.470, %x_n1, !dbg !10
  %t.472 = and i1 %t.468, %t.471, !dbg !10
  br i1 %t.472, label %tile.load.473, label %tile.miss.474, !dbg !10
tile.load.473:
  %t.476 = mul i64 %t.467, %x_s0, !dbg !10
  %t.477 = add i64 %x_off, %t.476, !dbg !10
  %t.478 = mul i64 %t.470, %x_s1, !dbg !10
  %t.479 = add i64 %t.477, %t.478, !dbg !10
  %t.480 = mul i64 %t.479, 4, !dbg !10
  %t.481 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.480, !dbg !10
  %t.482 = bitcast i8 addrspace(1)* %t.481 to float addrspace(1)*, !dbg !10
  %t.483 = load float, float addrspace(1)* %t.482, align 4, !dbg !10
  br label %tile.end.475, !dbg !10
tile.miss.474:
  br label %tile.end.475, !dbg !10
tile.end.475:
  %t.484 = phi float [ %t.483, %tile.load.473 ], [ 0x0000000000000000, %tile.miss.474 ], !dbg !10
  %t.485 = zext i1 %t.472 to i32, !dbg !10
  %t.486 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.487 = add i32 %t.486, %t.485, !dbg !10
  store i32 %t.487, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.488 = add i64 %t.361, 640, !dbg !10
  %t.489 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.490 = zext i32 %t.489 to i64, !dbg !10
  %t.491 = mul i64 %t.490, 1, !dbg !10
  %t.492 = add i64 %t.491, %t.73, !dbg !10
  %t.493 = icmp ult i64 %t.492, %x_n0, !dbg !10
  %t.494 = load i64, i64* %cs_start.slot, !dbg !10
  %t.495 = add i64 %t.494, %t.488, !dbg !10
  %t.496 = icmp ult i64 %t.495, %x_n1, !dbg !10
  %t.497 = and i1 %t.493, %t.496, !dbg !10
  br i1 %t.497, label %tile.load.498, label %tile.miss.499, !dbg !10
tile.load.498:
  %t.501 = mul i64 %t.492, %x_s0, !dbg !10
  %t.502 = add i64 %x_off, %t.501, !dbg !10
  %t.503 = mul i64 %t.495, %x_s1, !dbg !10
  %t.504 = add i64 %t.502, %t.503, !dbg !10
  %t.505 = mul i64 %t.504, 4, !dbg !10
  %t.506 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.505, !dbg !10
  %t.507 = bitcast i8 addrspace(1)* %t.506 to float addrspace(1)*, !dbg !10
  %t.508 = load float, float addrspace(1)* %t.507, align 4, !dbg !10
  br label %tile.end.500, !dbg !10
tile.miss.499:
  br label %tile.end.500, !dbg !10
tile.end.500:
  %t.509 = phi float [ %t.508, %tile.load.498 ], [ 0x0000000000000000, %tile.miss.499 ], !dbg !10
  %t.510 = zext i1 %t.497 to i32, !dbg !10
  %t.511 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.512 = add i32 %t.511, %t.510, !dbg !10
  store i32 %t.512, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.513 = add i64 %t.361, 768, !dbg !10
  %t.514 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.515 = zext i32 %t.514 to i64, !dbg !10
  %t.516 = mul i64 %t.515, 1, !dbg !10
  %t.517 = add i64 %t.516, %t.73, !dbg !10
  %t.518 = icmp ult i64 %t.517, %x_n0, !dbg !10
  %t.519 = load i64, i64* %cs_start.slot, !dbg !10
  %t.520 = add i64 %t.519, %t.513, !dbg !10
  %t.521 = icmp ult i64 %t.520, %x_n1, !dbg !10
  %t.522 = and i1 %t.518, %t.521, !dbg !10
  br i1 %t.522, label %tile.load.523, label %tile.miss.524, !dbg !10
tile.load.523:
  %t.526 = mul i64 %t.517, %x_s0, !dbg !10
  %t.527 = add i64 %x_off, %t.526, !dbg !10
  %t.528 = mul i64 %t.520, %x_s1, !dbg !10
  %t.529 = add i64 %t.527, %t.528, !dbg !10
  %t.530 = mul i64 %t.529, 4, !dbg !10
  %t.531 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.530, !dbg !10
  %t.532 = bitcast i8 addrspace(1)* %t.531 to float addrspace(1)*, !dbg !10
  %t.533 = load float, float addrspace(1)* %t.532, align 4, !dbg !10
  br label %tile.end.525, !dbg !10
tile.miss.524:
  br label %tile.end.525, !dbg !10
tile.end.525:
  %t.534 = phi float [ %t.533, %tile.load.523 ], [ 0x0000000000000000, %tile.miss.524 ], !dbg !10
  %t.535 = zext i1 %t.522 to i32, !dbg !10
  %t.536 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.537 = add i32 %t.536, %t.535, !dbg !10
  store i32 %t.537, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.538 = add i64 %t.361, 896, !dbg !10
  %t.539 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !10
  %t.540 = zext i32 %t.539 to i64, !dbg !10
  %t.541 = mul i64 %t.540, 1, !dbg !10
  %t.542 = add i64 %t.541, %t.73, !dbg !10
  %t.543 = icmp ult i64 %t.542, %x_n0, !dbg !10
  %t.544 = load i64, i64* %cs_start.slot, !dbg !10
  %t.545 = add i64 %t.544, %t.538, !dbg !10
  %t.546 = icmp ult i64 %t.545, %x_n1, !dbg !10
  %t.547 = and i1 %t.543, %t.546, !dbg !10
  br i1 %t.547, label %tile.load.548, label %tile.miss.549, !dbg !10
tile.load.548:
  %t.551 = mul i64 %t.542, %x_s0, !dbg !10
  %t.552 = add i64 %x_off, %t.551, !dbg !10
  %t.553 = mul i64 %t.545, %x_s1, !dbg !10
  %t.554 = add i64 %t.552, %t.553, !dbg !10
  %t.555 = mul i64 %t.554, 4, !dbg !10
  %t.556 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.555, !dbg !10
  %t.557 = bitcast i8 addrspace(1)* %t.556 to float addrspace(1)*, !dbg !10
  %t.558 = load float, float addrspace(1)* %t.557, align 4, !dbg !10
  br label %tile.end.550, !dbg !10
tile.miss.549:
  br label %tile.end.550, !dbg !10
tile.end.550:
  %t.559 = phi float [ %t.558, %tile.load.548 ], [ 0x0000000000000000, %tile.miss.549 ], !dbg !10
  %t.560 = zext i1 %t.547 to i32, !dbg !10
  %t.561 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.562 = add i32 %t.561, %t.560, !dbg !10
  store i32 %t.562, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.563 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.564 = trunc i32 16 to i16, !dbg !10
  %t.565 = call i32 @air.simd_shuffle_xor.i32(i32 %t.563, i16 %t.564), !dbg !10
  %t.566 = add i32 %t.563, %t.565, !dbg !10
  store i32 %t.566, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.567 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.568 = trunc i32 8 to i16, !dbg !10
  %t.569 = call i32 @air.simd_shuffle_xor.i32(i32 %t.567, i16 %t.568), !dbg !10
  %t.570 = add i32 %t.567, %t.569, !dbg !10
  store i32 %t.570, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.571 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.572 = trunc i32 4 to i16, !dbg !10
  %t.573 = call i32 @air.simd_shuffle_xor.i32(i32 %t.571, i16 %t.572), !dbg !10
  %t.574 = add i32 %t.571, %t.573, !dbg !10
  store i32 %t.574, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.575 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.576 = trunc i32 2 to i16, !dbg !10
  %t.577 = call i32 @air.simd_shuffle_xor.i32(i32 %t.575, i16 %t.576), !dbg !10
  %t.578 = add i32 %t.575, %t.577, !dbg !10
  store i32 %t.578, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.579 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.580 = trunc i32 1 to i16, !dbg !10
  %t.581 = call i32 @air.simd_shuffle_xor.i32(i32 %t.579, i16 %t.580), !dbg !10
  %t.582 = add i32 %t.579, %t.581, !dbg !10
  store i32 %t.582, i32* %krn.lane.acc.363.slot, !dbg !10
  %t.583 = lshr i32 %t.362, 5, !dbg !10
  %t.584 = and i32 %t.362, 31, !dbg !10
  %t.585 = icmp eq i32 %t.584, 0, !dbg !10
  br i1 %t.585, label %lane.lead.586, label %lane.merged.587, !dbg !10
lane.lead.586:
  %t.588 = mul i32 %t.583, 4, !dbg !10
  %t.589 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.588, !dbg !10
  %t.590 = bitcast i8 addrspace(3)* %t.589 to i32 addrspace(3)*, !dbg !10
  %t.591 = load i32, i32* %krn.lane.acc.363.slot, !dbg !10
  store i32 %t.591, i32 addrspace(3)* %t.590, align 4, !dbg !10
  br label %lane.merged.587, !dbg !10
lane.merged.587:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.592 = mul i32 0, 4, !dbg !10
  %t.593 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.592, !dbg !10
  %t.594 = bitcast i8 addrspace(3)* %t.593 to i32 addrspace(3)*, !dbg !10
  %t.595 = load i32, i32 addrspace(3)* %t.594, align 4, !dbg !10
  %t.596 = mul i32 1, 4, !dbg !10
  %t.597 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.596, !dbg !10
  %t.598 = bitcast i8 addrspace(3)* %t.597 to i32 addrspace(3)*, !dbg !10
  %t.599 = load i32, i32 addrspace(3)* %t.598, align 4, !dbg !10
  %t.600 = add i32 %t.595, %t.599, !dbg !10
  %t.601 = mul i32 2, 4, !dbg !10
  %t.602 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.601, !dbg !10
  %t.603 = bitcast i8 addrspace(3)* %t.602 to i32 addrspace(3)*, !dbg !10
  %t.604 = load i32, i32 addrspace(3)* %t.603, align 4, !dbg !10
  %t.605 = add i32 %t.600, %t.604, !dbg !10
  %t.606 = mul i32 3, 4, !dbg !10
  %t.607 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.606, !dbg !10
  %t.608 = bitcast i8 addrspace(3)* %t.607 to i32 addrspace(3)*, !dbg !10
  %t.609 = load i32, i32 addrspace(3)* %t.608, align 4, !dbg !10
  %t.610 = add i32 %t.605, %t.609, !dbg !10
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !10
  %t.611 = icmp ne i32 %t.610, 0, !dbg !10
  %t.612 = select i1 %t.611, float %t.350, float 0x0000000000000000, !dbg !10
  %t.613 = mul i64 %t.73, 1, !dbg !10
  %t.614 = add i64 %t.613, %t.80, !dbg !10
  %t.615 = getelementptr float, float* %krn.table.66.local, i64 %t.614, !dbg !10
  store float %t.612, float* %t.615, align 4, !dbg !10
  %t.616 = getelementptr i1, i1* %krn.table.66.valid.local, i64 %t.614, !dbg !10
  store i1 %t.611, i1* %t.616, align 1, !dbg !10
  %t.617 = load i64, i64* %krn.tile.axis.74.slot, !dbg !10
  %t.618 = add i64 %t.617, 1, !dbg !10
  store i64 %t.618, i64* %krn.tile.axis.74.slot, !dbg !10
  br label %tile.head.75, !dbg !8
tile.end.77:
  %t.619 = load i64, i64* %krn.tile.axis.67.slot, !dbg !10
  %t.620 = add i64 %t.619, 1, !dbg !10
  store i64 %t.620, i64* %krn.tile.axis.67.slot, !dbg !10
  br label %tile.head.68, !dbg !8
tile.end.70:
  %t.621 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.622 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.623 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.624 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.625 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.626 = mul i32 %t.622, %t.624, !dbg !10
  %t.627 = mul i32 %t.623, %t.624, !dbg !10
  %t.628 = mul i32 %t.627, %t.625, !dbg !10
  %t.629 = add i32 %t.621, %t.626, !dbg !10
  %t.630 = add i32 %t.629, %t.628, !dbg !10
  %t.631 = zext i32 %t.630 to i64, !dbg !10
  store i64 0, i64* %krn.count.632.slot, !dbg !10
  br label %count.head.633, !dbg !10
count.head.633:
  %t.636 = load i64, i64* %krn.count.632.slot, !dbg !10
  %t.637 = icmp slt i64 %t.636, 1, !dbg !10
  br i1 %t.637, label %count.body.634, label %count.end.635, !dbg !10
count.body.634:
  %t.638 = load i64, i64* %krn.count.632.slot, !dbg !10
  %t.639 = mul i64 %t.638, 128, !dbg !10
  %t.640 = add i64 %t.631, %t.639, !dbg !10
  %t.641 = icmp ult i64 %t.640, 1, !dbg !10
  %t.642 = select i1 %t.641, i64 %t.640, i64 0, !dbg !10
  %t.643 = urem i64 %t.642, 1, !dbg !10
  %t.644 = udiv i64 %t.642, 1, !dbg !10
  %t.645 = getelementptr float, float* %mean.local, i64 %t.638, !dbg !10
  %t.646 = getelementptr i1, i1* %mean.valid.local, i64 %t.638, !dbg !10
  %t.647 = load float, float* %t.645, align 4, !dbg !10
  %t.648 = load i1, i1* %t.646, align 1, !dbg !10
  %t.649 = mul i64 0, 1, !dbg !10
  %t.650 = add i64 %t.649, 0, !dbg !10
  %t.651 = getelementptr float, float* %krn.table.66.local, i64 %t.650, !dbg !10
  %t.652 = getelementptr i1, i1* %krn.table.66.valid.local, i64 %t.650, !dbg !10
  %t.653 = load float, float* %t.651, align 4, !dbg !10
  %t.654 = load i1, i1* %t.652, align 1, !dbg !10
  %t.655 = fadd float %t.647, %t.653, !dbg !10
  %t.656 = and i1 %t.648, %t.654, !dbg !10
  %t.657 = getelementptr float, float* %mean.local, i64 %t.638, !dbg !10
  store float %t.655, float* %t.657, align 4, !dbg !10
  %t.658 = getelementptr i1, i1* %mean.valid.local, i64 %t.638, !dbg !10
  store i1 %t.656, i1* %t.658, align 1, !dbg !10
  %t.659 = load i64, i64* %krn.count.632.slot, !dbg !10
  %t.660 = add i64 %t.659, 1, !dbg !10
  store i64 %t.660, i64* %krn.count.632.slot, !dbg !10
  br label %count.head.633, !dbg !8
count.end.635:
  %t.661 = load i64, i64* %krn.count.29.slot, !dbg !10
  %t.662 = add i64 %t.661, 1024, !dbg !10
  store i64 %t.662, i64* %krn.count.29.slot, !dbg !10
  br label %for.head.30, !dbg !10
for.end.32:
  %t.663 = load i64, i64* %mean.box0.low.slot, !dbg !11
  %t.664 = load i64, i64* %mean.box0.high.slot, !dbg !11
  %t.665 = load i64, i64* %mean.box1.low.slot, !dbg !11
  %t.666 = load i64, i64* %mean.box1.high.slot, !dbg !11
  store i64 %t.663, i64* %mean.box0.low.slot, !dbg !11
  store i64 %t.664, i64* %mean.box0.high.slot, !dbg !11
  store i64 %t.665, i64* %mean.box1.low.slot, !dbg !11
  store i64 %t.666, i64* %mean.box1.high.slot, !dbg !11
  %t.667 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.668 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.669 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.670 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.671 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.672 = mul i32 %t.668, %t.670, !dbg !11
  %t.673 = mul i32 %t.669, %t.670, !dbg !11
  %t.674 = mul i32 %t.673, %t.671, !dbg !11
  %t.675 = add i32 %t.667, %t.672, !dbg !11
  %t.676 = add i32 %t.675, %t.674, !dbg !11
  %t.677 = zext i32 %t.676 to i64, !dbg !11
  store i64 0, i64* %krn.count.678.slot, !dbg !11
  br label %count.head.679, !dbg !11
count.head.679:
  %t.682 = load i64, i64* %krn.count.678.slot, !dbg !11
  %t.683 = icmp slt i64 %t.682, 1, !dbg !11
  br i1 %t.683, label %count.body.680, label %count.end.681, !dbg !11
count.body.680:
  %t.684 = load i64, i64* %krn.count.678.slot, !dbg !11
  %t.685 = mul i64 %t.684, 128, !dbg !11
  %t.686 = add i64 %t.677, %t.685, !dbg !11
  %t.687 = icmp ult i64 %t.686, 1, !dbg !11
  %t.688 = select i1 %t.687, i64 %t.686, i64 0, !dbg !11
  %t.689 = urem i64 %t.688, 1, !dbg !11
  %t.690 = udiv i64 %t.688, 1, !dbg !11
  %t.691 = getelementptr float, float* %mean.local, i64 %t.684, !dbg !11
  %t.692 = getelementptr i1, i1* %mean.valid.local, i64 %t.684, !dbg !11
  %t.693 = load float, float* %t.691, align 4, !dbg !11
  %t.694 = load i1, i1* %t.692, align 1, !dbg !11
  %t.695 = sitofp i64 %x_n1 to float, !dbg !11
  %t.696 = fdiv float %t.693, %t.695, !dbg !11
  %t.697 = getelementptr float, float* %mean.local, i64 %t.684, !dbg !11
  store float %t.696, float* %t.697, align 4, !dbg !11
  %t.698 = getelementptr i1, i1* %mean.valid.local, i64 %t.684, !dbg !11
  store i1 %t.694, i1* %t.698, align 1, !dbg !11
  %t.699 = load i64, i64* %krn.count.678.slot, !dbg !11
  %t.700 = add i64 %t.699, 1, !dbg !11
  store i64 %t.700, i64* %krn.count.678.slot, !dbg !11
  br label %count.head.679, !dbg !8
count.end.681:
  store i64 0, i64* %variance.box0.low.slot, !dbg !12
  store i64 1, i64* %variance.box0.high.slot, !dbg !12
  store i64 0, i64* %variance.box1.low.slot, !dbg !12
  store i64 1, i64* %variance.box1.high.slot, !dbg !12
  %t.701 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.702 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.703 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.704 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.705 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.706 = mul i32 %t.702, %t.704, !dbg !12
  %t.707 = mul i32 %t.703, %t.704, !dbg !12
  %t.708 = mul i32 %t.707, %t.705, !dbg !12
  %t.709 = add i32 %t.701, %t.706, !dbg !12
  %t.710 = add i32 %t.709, %t.708, !dbg !12
  %t.711 = zext i32 %t.710 to i64, !dbg !12
  store i64 0, i64* %krn.count.712.slot, !dbg !12
  br label %count.head.713, !dbg !12
count.head.713:
  %t.716 = load i64, i64* %krn.count.712.slot, !dbg !12
  %t.717 = icmp slt i64 %t.716, 1, !dbg !12
  br i1 %t.717, label %count.body.714, label %count.end.715, !dbg !12
count.body.714:
  %t.718 = load i64, i64* %krn.count.712.slot, !dbg !12
  %t.719 = mul i64 %t.718, 128, !dbg !12
  %t.720 = add i64 %t.711, %t.719, !dbg !12
  %t.721 = icmp ult i64 %t.720, 1, !dbg !12
  %t.722 = select i1 %t.721, i64 %t.720, i64 0, !dbg !12
  %t.723 = urem i64 %t.722, 1, !dbg !12
  %t.724 = udiv i64 %t.722, 1, !dbg !12
  %t.725 = getelementptr float, float* %variance.local, i64 %t.718, !dbg !12
  store float 0x0000000000000000, float* %t.725, align 4, !dbg !12
  %t.726 = getelementptr i1, i1* %variance.valid.local, i64 %t.718, !dbg !12
  store i1 true, i1* %t.726, align 1, !dbg !12
  %t.727 = load i64, i64* %krn.count.712.slot, !dbg !12
  %t.728 = add i64 %t.727, 1, !dbg !12
  store i64 %t.728, i64* %krn.count.712.slot, !dbg !12
  br label %count.head.713, !dbg !8
count.end.715:
  store i64 0, i64* %krn.count.729.slot, !dbg !13
  br label %for.head.730, !dbg !13
for.head.730:
  %t.733 = load i64, i64* %krn.count.729.slot, !dbg !13
  %t.734 = icmp slt i64 %t.733, %x_n1, !dbg !13
  br i1 %t.734, label %for.body.731, label %for.end.732, !dbg !13
for.body.731:
  %t.735 = load i64, i64* %krn.count.729.slot, !dbg !13
  store i64 %t.735, i64* %cs_start_2.slot, !dbg !13
  %t.736 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !14
  %t.737 = zext i32 %t.736 to i64, !dbg !14
  %t.738 = mul i64 %t.737, 1, !dbg !14
  %t.739 = icmp slt i64 %t.738, 0, !dbg !14
  %t.740 = sub i64 0, %t.738, !dbg !14
  %t.741 = select i1 %t.739, i64 %t.740, i64 0, !dbg !14
  %t.742 = sub i64 %x_n0, %t.738, !dbg !14
  %t.743 = icmp slt i64 1, %t.742, !dbg !14
  %t.744 = select i1 %t.743, i64 1, i64 %t.742, !dbg !14
  %t.745 = load i64, i64* %cs_start_2.slot, !dbg !14
  %t.746 = icmp slt i64 %t.745, 0, !dbg !14
  %t.747 = sub i64 0, %t.745, !dbg !14
  %t.748 = select i1 %t.746, i64 %t.747, i64 0, !dbg !14
  %t.749 = sub i64 %x_n1, %t.745, !dbg !14
  %t.750 = icmp slt i64 1024, %t.749, !dbg !14
  %t.751 = select i1 %t.750, i64 1024, i64 %t.749, !dbg !14
  %t.752 = load i64, i64* %mean.box0.low.slot, !dbg !14
  %t.753 = load i64, i64* %mean.box0.high.slot, !dbg !14
  %t.754 = load i64, i64* %mean.box1.low.slot, !dbg !14
  %t.755 = load i64, i64* %mean.box1.high.slot, !dbg !14
  %t.756 = icmp slt i64 %t.754, %t.755, !dbg !14
  %t.757 = select i1 %t.756, i64 1024, i64 0, !dbg !14
  %t.758 = icmp sgt i64 %t.741, %t.752, !dbg !14
  %t.759 = select i1 %t.758, i64 %t.741, i64 %t.752, !dbg !14
  %t.760 = icmp slt i64 %t.753, %t.744, !dbg !14
  %t.761 = select i1 %t.760, i64 %t.753, i64 %t.744, !dbg !14
  %t.762 = icmp sgt i64 %t.748, 0, !dbg !14
  %t.763 = select i1 %t.762, i64 %t.748, i64 0, !dbg !14
  %t.764 = icmp slt i64 %t.757, %t.751, !dbg !14
  %t.765 = select i1 %t.764, i64 %t.757, i64 %t.751, !dbg !14
  store i64 %t.759, i64* %centered.box0.low.slot, !dbg !14
  store i64 %t.761, i64* %centered.box0.high.slot, !dbg !14
  store i64 %t.763, i64* %centered.box1.low.slot, !dbg !14
  store i64 %t.765, i64* %centered.box1.high.slot, !dbg !14
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.767 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.768 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.769 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.770 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.771 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.772 = mul i32 %t.768, %t.770, !dbg !14
  %t.773 = mul i32 %t.769, %t.770, !dbg !14
  %t.774 = mul i32 %t.773, %t.771, !dbg !14
  %t.775 = add i32 %t.767, %t.772, !dbg !14
  %t.776 = add i32 %t.775, %t.774, !dbg !14
  %t.777 = zext i32 %t.776 to i64, !dbg !14
  store i64 0, i64* %krn.count.778.slot, !dbg !14
  br label %count.head.779, !dbg !14
count.head.779:
  %t.782 = load i64, i64* %krn.count.778.slot, !dbg !14
  %t.783 = icmp slt i64 %t.782, 1, !dbg !14
  br i1 %t.783, label %count.body.780, label %count.end.781, !dbg !14
count.body.780:
  %t.784 = load i64, i64* %krn.count.778.slot, !dbg !14
  %t.785 = mul i64 %t.784, 128, !dbg !14
  %t.786 = add i64 %t.777, %t.785, !dbg !14
  %t.787 = icmp ult i64 %t.786, 1, !dbg !14
  %t.788 = select i1 %t.787, i64 %t.786, i64 0, !dbg !14
  %t.789 = urem i64 %t.788, 1, !dbg !14
  %t.790 = udiv i64 %t.788, 1, !dbg !14
  %t.791 = getelementptr float, float* %mean.local, i64 %t.784, !dbg !14
  %t.792 = getelementptr i1, i1* %mean.valid.local, i64 %t.784, !dbg !14
  %t.793 = load float, float* %t.791, align 4, !dbg !14
  %t.794 = load i1, i1* %t.792, align 1, !dbg !14
  br i1 %t.787, label %stage.store.795, label %stage.skip.796, !dbg !14
stage.store.795:
  %t.797 = mul i64 %t.790, 16, !dbg !14
  %t.798 = mul i64 %t.789, 4, !dbg !14
  %t.799 = add i64 %t.797, %t.798, !dbg !14
  %t.800 = lshr i64 %t.799, 2, !dbg !14
  %t.801 = and i64 %t.799, 3, !dbg !14
  %t.802 = shl i64 %t.800, 2, !dbg !14
  %t.803 = add i64 %t.802, %t.801, !dbg !14
  %t.804 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.766 to i8 addrspace(3)*), i64 %t.803, !dbg !14
  %t.805 = bitcast i8 addrspace(3)* %t.804 to float addrspace(3)*, !dbg !14
  store float %t.793, float addrspace(3)* %t.805, align 4, !dbg !14
  %t.806 = mul i64 %t.790, 16, !dbg !14
  %t.807 = mul i64 %t.789, 4, !dbg !14
  %t.808 = add i64 %t.806, %t.807, !dbg !14
  %t.809 = lshr i64 %t.808, 2, !dbg !14
  %t.810 = and i64 %t.808, 3, !dbg !14
  %t.811 = shl i64 %t.809, 2, !dbg !14
  %t.812 = add i64 %t.811, %t.810, !dbg !14
  %t.813 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.766.valid to i8 addrspace(3)*), i64 %t.812, !dbg !14
  %t.814 = bitcast i8 addrspace(3)* %t.813 to i1 addrspace(3)*, !dbg !14
  store i1 %t.794, i1 addrspace(3)* %t.814, align 1, !dbg !14
  br label %stage.skip.796, !dbg !14
stage.skip.796:
  %t.815 = load i64, i64* %krn.count.778.slot, !dbg !14
  %t.816 = add i64 %t.815, 1, !dbg !14
  store i64 %t.816, i64* %krn.count.778.slot, !dbg !14
  br label %count.head.779, !dbg !8
count.end.781:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.817 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.818 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.819 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.820 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.821 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.822 = mul i32 %t.818, %t.820, !dbg !14
  %t.823 = mul i32 %t.819, %t.820, !dbg !14
  %t.824 = mul i32 %t.823, %t.821, !dbg !14
  %t.825 = add i32 %t.817, %t.822, !dbg !14
  %t.826 = add i32 %t.825, %t.824, !dbg !14
  %t.827 = zext i32 %t.826 to i64, !dbg !14
  store i64 0, i64* %krn.count.828.slot, !dbg !14
  br label %count.head.829, !dbg !14
count.head.829:
  %t.832 = load i64, i64* %krn.count.828.slot, !dbg !14
  %t.833 = icmp slt i64 %t.832, 8, !dbg !14
  br i1 %t.833, label %count.body.830, label %count.end.831, !dbg !14
count.body.830:
  %t.834 = load i64, i64* %krn.count.828.slot, !dbg !14
  %t.835 = mul i64 %t.834, 128, !dbg !14
  %t.836 = add i64 %t.827, %t.835, !dbg !14
  %t.837 = icmp ult i64 %t.836, 1024, !dbg !14
  %t.838 = select i1 %t.837, i64 %t.836, i64 1023, !dbg !14
  %t.839 = urem i64 %t.838, 1024, !dbg !14
  %t.840 = udiv i64 %t.838, 1024, !dbg !14
  %t.841 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !14
  %t.842 = zext i32 %t.841 to i64, !dbg !14
  %t.843 = mul i64 %t.842, 1, !dbg !14
  %t.844 = add i64 %t.843, 0, !dbg !14
  %t.845 = icmp ult i64 %t.844, %x_n0, !dbg !14
  %t.846 = load i64, i64* %cs_start_2.slot, !dbg !14
  %t.847 = add i64 %t.846, %t.839, !dbg !14
  %t.848 = icmp ult i64 %t.847, %x_n1, !dbg !14
  %t.849 = and i1 %t.845, %t.848, !dbg !14
  br i1 %t.849, label %tile.load.850, label %tile.miss.851, !dbg !14
tile.load.850:
  %t.853 = mul i64 %t.844, %x_s0, !dbg !14
  %t.854 = add i64 %x_off, %t.853, !dbg !14
  %t.855 = mul i64 %t.847, %x_s1, !dbg !14
  %t.856 = add i64 %t.854, %t.855, !dbg !14
  %t.857 = mul i64 %t.856, 4, !dbg !14
  %t.858 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.857, !dbg !14
  %t.859 = bitcast i8 addrspace(1)* %t.858 to float addrspace(1)*, !dbg !14
  %t.860 = load float, float addrspace(1)* %t.859, align 4, !dbg !14
  br label %tile.end.852, !dbg !14
tile.miss.851:
  br label %tile.end.852, !dbg !14
tile.end.852:
  %t.861 = phi float [ %t.860, %tile.load.850 ], [ 0x0000000000000000, %tile.miss.851 ], !dbg !14
  %t.862 = mul i64 0, 16, !dbg !14
  %t.863 = mul i64 0, 4, !dbg !14
  %t.864 = add i64 %t.862, %t.863, !dbg !14
  %t.865 = lshr i64 %t.864, 2, !dbg !14
  %t.866 = and i64 %t.864, 3, !dbg !14
  %t.867 = shl i64 %t.865, 2, !dbg !14
  %t.868 = add i64 %t.867, %t.866, !dbg !14
  %t.869 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.766 to i8 addrspace(3)*), i64 %t.868, !dbg !14
  %t.870 = bitcast i8 addrspace(3)* %t.869 to float addrspace(3)*, !dbg !14
  %t.871 = load float, float addrspace(3)* %t.870, align 4, !dbg !14
  %t.872 = mul i64 0, 16, !dbg !14
  %t.873 = mul i64 0, 4, !dbg !14
  %t.874 = add i64 %t.872, %t.873, !dbg !14
  %t.875 = lshr i64 %t.874, 2, !dbg !14
  %t.876 = and i64 %t.874, 3, !dbg !14
  %t.877 = shl i64 %t.875, 2, !dbg !14
  %t.878 = add i64 %t.877, %t.876, !dbg !14
  %t.879 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.766.valid to i8 addrspace(3)*), i64 %t.878, !dbg !14
  %t.880 = bitcast i8 addrspace(3)* %t.879 to i1 addrspace(3)*, !dbg !14
  %t.881 = load i1, i1 addrspace(3)* %t.880, align 1, !dbg !14
  %t.882 = fsub float %t.861, %t.871, !dbg !14
  %t.883 = and i1 %t.849, %t.881, !dbg !14
  %t.884 = getelementptr float, float* %centered.local, i64 %t.834, !dbg !14
  store float %t.882, float* %t.884, align 4, !dbg !14
  %t.885 = getelementptr i1, i1* %centered.valid.local, i64 %t.834, !dbg !14
  store i1 %t.883, i1* %t.885, align 1, !dbg !14
  %t.886 = load i64, i64* %krn.count.828.slot, !dbg !14
  %t.887 = add i64 %t.886, 1, !dbg !14
  store i64 %t.887, i64* %krn.count.828.slot, !dbg !14
  br label %count.head.829, !dbg !8
count.end.831:
  %t.888 = load i64, i64* %variance.box0.low.slot, !dbg !15
  %t.889 = load i64, i64* %variance.box0.high.slot, !dbg !15
  %t.890 = load i64, i64* %variance.box1.low.slot, !dbg !15
  %t.891 = load i64, i64* %variance.box1.high.slot, !dbg !15
  %t.892 = load i64, i64* %centered.box0.low.slot, !dbg !15
  %t.893 = load i64, i64* %centered.box0.high.slot, !dbg !15
  %t.894 = load i64, i64* %centered.box1.low.slot, !dbg !15
  %t.895 = load i64, i64* %centered.box1.high.slot, !dbg !15
  %t.896 = load i64, i64* %centered.box0.low.slot, !dbg !15
  %t.897 = load i64, i64* %centered.box0.high.slot, !dbg !15
  %t.898 = load i64, i64* %centered.box1.low.slot, !dbg !15
  %t.899 = load i64, i64* %centered.box1.high.slot, !dbg !15
  %t.900 = icmp sgt i64 %t.892, %t.896, !dbg !15
  %t.901 = select i1 %t.900, i64 %t.892, i64 %t.896, !dbg !15
  %t.902 = icmp slt i64 %t.897, %t.893, !dbg !15
  %t.903 = select i1 %t.902, i64 %t.897, i64 %t.893, !dbg !15
  %t.904 = icmp sgt i64 %t.894, %t.898, !dbg !15
  %t.905 = select i1 %t.904, i64 %t.894, i64 %t.898, !dbg !15
  %t.906 = icmp slt i64 %t.899, %t.895, !dbg !15
  %t.907 = select i1 %t.906, i64 %t.899, i64 %t.895, !dbg !15
  %t.908 = icmp slt i64 %t.905, %t.907, !dbg !15
  %t.909 = select i1 %t.908, i64 1, i64 0, !dbg !15
  %t.910 = icmp sgt i64 %t.888, %t.901, !dbg !15
  %t.911 = select i1 %t.910, i64 %t.888, i64 %t.901, !dbg !15
  %t.912 = icmp slt i64 %t.903, %t.889, !dbg !15
  %t.913 = select i1 %t.912, i64 %t.903, i64 %t.889, !dbg !15
  %t.914 = icmp sgt i64 %t.890, 0, !dbg !15
  %t.915 = select i1 %t.914, i64 %t.890, i64 0, !dbg !15
  %t.916 = icmp slt i64 %t.909, %t.891, !dbg !15
  %t.917 = select i1 %t.916, i64 %t.909, i64 %t.891, !dbg !15
  store i64 %t.911, i64* %variance.box0.low.slot, !dbg !15
  store i64 %t.913, i64* %variance.box0.high.slot, !dbg !15
  store i64 %t.915, i64* %variance.box1.low.slot, !dbg !15
  store i64 %t.917, i64* %variance.box1.high.slot, !dbg !15
  store i64 0, i64* %krn.tile.axis.919.slot, !dbg !15
  br label %tile.head.920, !dbg !15
tile.head.920:
  %t.923 = load i64, i64* %krn.tile.axis.919.slot, !dbg !15
  %t.924 = icmp slt i64 %t.923, 1, !dbg !15
  br i1 %t.924, label %tile.body.921, label %tile.end.922, !dbg !15
tile.body.921:
  %t.925 = load i64, i64* %krn.tile.axis.919.slot, !dbg !15
  store i64 0, i64* %krn.tile.axis.926.slot, !dbg !15
  br label %tile.head.927, !dbg !15
tile.head.927:
  %t.930 = load i64, i64* %krn.tile.axis.926.slot, !dbg !15
  %t.931 = icmp slt i64 %t.930, 1, !dbg !15
  br i1 %t.931, label %tile.body.928, label %tile.end.929, !dbg !15
tile.body.928:
  %t.932 = load i64, i64* %krn.tile.axis.926.slot, !dbg !15
  %t.933 = mul i64 %t.925, 8, !dbg !15
  %t.934 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !15
  %t.935 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !15
  %t.936 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !15
  %t.937 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !15
  %t.938 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !15
  %t.939 = mul i32 %t.935, %t.937, !dbg !15
  %t.940 = mul i32 %t.936, %t.937, !dbg !15
  %t.941 = mul i32 %t.940, %t.938, !dbg !15
  %t.942 = add i32 %t.934, %t.939, !dbg !15
  %t.943 = add i32 %t.942, %t.941, !dbg !15
  %t.944 = zext i32 %t.943 to i64, !dbg !15
  %t.945 = trunc i64 %t.944 to i32, !dbg !15
  store float 0x8000000000000000, float* %krn.lane.acc.946.slot, !dbg !15
  %t.947 = add i64 %t.933, 0, !dbg !15
  %t.948 = getelementptr float, float* %centered.local, i64 %t.947, !dbg !15
  %t.949 = getelementptr i1, i1* %centered.valid.local, i64 %t.947, !dbg !15
  %t.950 = load float, float* %t.948, align 4, !dbg !15
  %t.951 = load i1, i1* %t.949, align 1, !dbg !15
  %t.952 = getelementptr float, float* %centered.local, i64 %t.947, !dbg !15
  %t.953 = getelementptr i1, i1* %centered.valid.local, i64 %t.947, !dbg !15
  %t.954 = load float, float* %t.952, align 4, !dbg !15
  %t.955 = load i1, i1* %t.953, align 1, !dbg !15
  %t.956 = fmul float %t.950, %t.954, !dbg !15
  %t.957 = and i1 %t.951, %t.955, !dbg !15
  %t.958 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.959 = fadd float %t.958, %t.956, !dbg !15
  %t.960 = select i1 %t.957, float %t.959, float %t.958, !dbg !15
  store float %t.960, float* %krn.lane.acc.946.slot, !dbg !15
  %t.961 = add i64 %t.944, 128, !dbg !15
  %t.962 = add i64 %t.933, 1, !dbg !15
  %t.963 = getelementptr float, float* %centered.local, i64 %t.962, !dbg !15
  %t.964 = getelementptr i1, i1* %centered.valid.local, i64 %t.962, !dbg !15
  %t.965 = load float, float* %t.963, align 4, !dbg !15
  %t.966 = load i1, i1* %t.964, align 1, !dbg !15
  %t.967 = getelementptr float, float* %centered.local, i64 %t.962, !dbg !15
  %t.968 = getelementptr i1, i1* %centered.valid.local, i64 %t.962, !dbg !15
  %t.969 = load float, float* %t.967, align 4, !dbg !15
  %t.970 = load i1, i1* %t.968, align 1, !dbg !15
  %t.971 = fmul float %t.965, %t.969, !dbg !15
  %t.972 = and i1 %t.966, %t.970, !dbg !15
  %t.973 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.974 = fadd float %t.973, %t.971, !dbg !15
  %t.975 = select i1 %t.972, float %t.974, float %t.973, !dbg !15
  store float %t.975, float* %krn.lane.acc.946.slot, !dbg !15
  %t.976 = add i64 %t.944, 256, !dbg !15
  %t.977 = add i64 %t.933, 2, !dbg !15
  %t.978 = getelementptr float, float* %centered.local, i64 %t.977, !dbg !15
  %t.979 = getelementptr i1, i1* %centered.valid.local, i64 %t.977, !dbg !15
  %t.980 = load float, float* %t.978, align 4, !dbg !15
  %t.981 = load i1, i1* %t.979, align 1, !dbg !15
  %t.982 = getelementptr float, float* %centered.local, i64 %t.977, !dbg !15
  %t.983 = getelementptr i1, i1* %centered.valid.local, i64 %t.977, !dbg !15
  %t.984 = load float, float* %t.982, align 4, !dbg !15
  %t.985 = load i1, i1* %t.983, align 1, !dbg !15
  %t.986 = fmul float %t.980, %t.984, !dbg !15
  %t.987 = and i1 %t.981, %t.985, !dbg !15
  %t.988 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.989 = fadd float %t.988, %t.986, !dbg !15
  %t.990 = select i1 %t.987, float %t.989, float %t.988, !dbg !15
  store float %t.990, float* %krn.lane.acc.946.slot, !dbg !15
  %t.991 = add i64 %t.944, 384, !dbg !15
  %t.992 = add i64 %t.933, 3, !dbg !15
  %t.993 = getelementptr float, float* %centered.local, i64 %t.992, !dbg !15
  %t.994 = getelementptr i1, i1* %centered.valid.local, i64 %t.992, !dbg !15
  %t.995 = load float, float* %t.993, align 4, !dbg !15
  %t.996 = load i1, i1* %t.994, align 1, !dbg !15
  %t.997 = getelementptr float, float* %centered.local, i64 %t.992, !dbg !15
  %t.998 = getelementptr i1, i1* %centered.valid.local, i64 %t.992, !dbg !15
  %t.999 = load float, float* %t.997, align 4, !dbg !15
  %t.1000 = load i1, i1* %t.998, align 1, !dbg !15
  %t.1001 = fmul float %t.995, %t.999, !dbg !15
  %t.1002 = and i1 %t.996, %t.1000, !dbg !15
  %t.1003 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1004 = fadd float %t.1003, %t.1001, !dbg !15
  %t.1005 = select i1 %t.1002, float %t.1004, float %t.1003, !dbg !15
  store float %t.1005, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1006 = add i64 %t.944, 512, !dbg !15
  %t.1007 = add i64 %t.933, 4, !dbg !15
  %t.1008 = getelementptr float, float* %centered.local, i64 %t.1007, !dbg !15
  %t.1009 = getelementptr i1, i1* %centered.valid.local, i64 %t.1007, !dbg !15
  %t.1010 = load float, float* %t.1008, align 4, !dbg !15
  %t.1011 = load i1, i1* %t.1009, align 1, !dbg !15
  %t.1012 = getelementptr float, float* %centered.local, i64 %t.1007, !dbg !15
  %t.1013 = getelementptr i1, i1* %centered.valid.local, i64 %t.1007, !dbg !15
  %t.1014 = load float, float* %t.1012, align 4, !dbg !15
  %t.1015 = load i1, i1* %t.1013, align 1, !dbg !15
  %t.1016 = fmul float %t.1010, %t.1014, !dbg !15
  %t.1017 = and i1 %t.1011, %t.1015, !dbg !15
  %t.1018 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1019 = fadd float %t.1018, %t.1016, !dbg !15
  %t.1020 = select i1 %t.1017, float %t.1019, float %t.1018, !dbg !15
  store float %t.1020, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1021 = add i64 %t.944, 640, !dbg !15
  %t.1022 = add i64 %t.933, 5, !dbg !15
  %t.1023 = getelementptr float, float* %centered.local, i64 %t.1022, !dbg !15
  %t.1024 = getelementptr i1, i1* %centered.valid.local, i64 %t.1022, !dbg !15
  %t.1025 = load float, float* %t.1023, align 4, !dbg !15
  %t.1026 = load i1, i1* %t.1024, align 1, !dbg !15
  %t.1027 = getelementptr float, float* %centered.local, i64 %t.1022, !dbg !15
  %t.1028 = getelementptr i1, i1* %centered.valid.local, i64 %t.1022, !dbg !15
  %t.1029 = load float, float* %t.1027, align 4, !dbg !15
  %t.1030 = load i1, i1* %t.1028, align 1, !dbg !15
  %t.1031 = fmul float %t.1025, %t.1029, !dbg !15
  %t.1032 = and i1 %t.1026, %t.1030, !dbg !15
  %t.1033 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1034 = fadd float %t.1033, %t.1031, !dbg !15
  %t.1035 = select i1 %t.1032, float %t.1034, float %t.1033, !dbg !15
  store float %t.1035, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1036 = add i64 %t.944, 768, !dbg !15
  %t.1037 = add i64 %t.933, 6, !dbg !15
  %t.1038 = getelementptr float, float* %centered.local, i64 %t.1037, !dbg !15
  %t.1039 = getelementptr i1, i1* %centered.valid.local, i64 %t.1037, !dbg !15
  %t.1040 = load float, float* %t.1038, align 4, !dbg !15
  %t.1041 = load i1, i1* %t.1039, align 1, !dbg !15
  %t.1042 = getelementptr float, float* %centered.local, i64 %t.1037, !dbg !15
  %t.1043 = getelementptr i1, i1* %centered.valid.local, i64 %t.1037, !dbg !15
  %t.1044 = load float, float* %t.1042, align 4, !dbg !15
  %t.1045 = load i1, i1* %t.1043, align 1, !dbg !15
  %t.1046 = fmul float %t.1040, %t.1044, !dbg !15
  %t.1047 = and i1 %t.1041, %t.1045, !dbg !15
  %t.1048 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1049 = fadd float %t.1048, %t.1046, !dbg !15
  %t.1050 = select i1 %t.1047, float %t.1049, float %t.1048, !dbg !15
  store float %t.1050, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1051 = add i64 %t.944, 896, !dbg !15
  %t.1052 = add i64 %t.933, 7, !dbg !15
  %t.1053 = getelementptr float, float* %centered.local, i64 %t.1052, !dbg !15
  %t.1054 = getelementptr i1, i1* %centered.valid.local, i64 %t.1052, !dbg !15
  %t.1055 = load float, float* %t.1053, align 4, !dbg !15
  %t.1056 = load i1, i1* %t.1054, align 1, !dbg !15
  %t.1057 = getelementptr float, float* %centered.local, i64 %t.1052, !dbg !15
  %t.1058 = getelementptr i1, i1* %centered.valid.local, i64 %t.1052, !dbg !15
  %t.1059 = load float, float* %t.1057, align 4, !dbg !15
  %t.1060 = load i1, i1* %t.1058, align 1, !dbg !15
  %t.1061 = fmul float %t.1055, %t.1059, !dbg !15
  %t.1062 = and i1 %t.1056, %t.1060, !dbg !15
  %t.1063 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1064 = fadd float %t.1063, %t.1061, !dbg !15
  %t.1065 = select i1 %t.1062, float %t.1064, float %t.1063, !dbg !15
  store float %t.1065, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1066 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1067 = bitcast float %t.1066 to i32, !dbg !15
  %t.1068 = trunc i32 16 to i16, !dbg !15
  %t.1069 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1067, i16 %t.1068), !dbg !15
  %t.1070 = bitcast i32 %t.1069 to float, !dbg !15
  %t.1071 = fadd float %t.1066, %t.1070, !dbg !15
  store float %t.1071, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1072 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1073 = bitcast float %t.1072 to i32, !dbg !15
  %t.1074 = trunc i32 8 to i16, !dbg !15
  %t.1075 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1073, i16 %t.1074), !dbg !15
  %t.1076 = bitcast i32 %t.1075 to float, !dbg !15
  %t.1077 = fadd float %t.1072, %t.1076, !dbg !15
  store float %t.1077, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1078 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1079 = bitcast float %t.1078 to i32, !dbg !15
  %t.1080 = trunc i32 4 to i16, !dbg !15
  %t.1081 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1079, i16 %t.1080), !dbg !15
  %t.1082 = bitcast i32 %t.1081 to float, !dbg !15
  %t.1083 = fadd float %t.1078, %t.1082, !dbg !15
  store float %t.1083, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1084 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1085 = bitcast float %t.1084 to i32, !dbg !15
  %t.1086 = trunc i32 2 to i16, !dbg !15
  %t.1087 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1085, i16 %t.1086), !dbg !15
  %t.1088 = bitcast i32 %t.1087 to float, !dbg !15
  %t.1089 = fadd float %t.1084, %t.1088, !dbg !15
  store float %t.1089, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1090 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1091 = bitcast float %t.1090 to i32, !dbg !15
  %t.1092 = trunc i32 1 to i16, !dbg !15
  %t.1093 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1091, i16 %t.1092), !dbg !15
  %t.1094 = bitcast i32 %t.1093 to float, !dbg !15
  %t.1095 = fadd float %t.1090, %t.1094, !dbg !15
  store float %t.1095, float* %krn.lane.acc.946.slot, !dbg !15
  %t.1096 = lshr i32 %t.945, 5, !dbg !15
  %t.1097 = and i32 %t.945, 31, !dbg !15
  %t.1098 = icmp eq i32 %t.1097, 0, !dbg !15
  br i1 %t.1098, label %lane.lead.1099, label %lane.merged.1100, !dbg !15
lane.lead.1099:
  %t.1101 = mul i32 %t.1096, 4, !dbg !15
  %t.1102 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1101, !dbg !15
  %t.1103 = bitcast i8 addrspace(3)* %t.1102 to float addrspace(3)*, !dbg !15
  %t.1104 = load float, float* %krn.lane.acc.946.slot, !dbg !15
  store float %t.1104, float addrspace(3)* %t.1103, align 4, !dbg !15
  br label %lane.merged.1100, !dbg !15
lane.merged.1100:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !15
  %t.1105 = mul i32 0, 4, !dbg !15
  %t.1106 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1105, !dbg !15
  %t.1107 = bitcast i8 addrspace(3)* %t.1106 to float addrspace(3)*, !dbg !15
  %t.1108 = load float, float addrspace(3)* %t.1107, align 4, !dbg !15
  %t.1109 = mul i32 1, 4, !dbg !15
  %t.1110 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1109, !dbg !15
  %t.1111 = bitcast i8 addrspace(3)* %t.1110 to float addrspace(3)*, !dbg !15
  %t.1112 = load float, float addrspace(3)* %t.1111, align 4, !dbg !15
  %t.1113 = fadd float %t.1108, %t.1112, !dbg !15
  %t.1114 = mul i32 2, 4, !dbg !15
  %t.1115 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1114, !dbg !15
  %t.1116 = bitcast i8 addrspace(3)* %t.1115 to float addrspace(3)*, !dbg !15
  %t.1117 = load float, float addrspace(3)* %t.1116, align 4, !dbg !15
  %t.1118 = fadd float %t.1113, %t.1117, !dbg !15
  %t.1119 = mul i32 3, 4, !dbg !15
  %t.1120 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1119, !dbg !15
  %t.1121 = bitcast i8 addrspace(3)* %t.1120 to float addrspace(3)*, !dbg !15
  %t.1122 = load float, float addrspace(3)* %t.1121, align 4, !dbg !15
  %t.1123 = fadd float %t.1118, %t.1122, !dbg !15
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !15
  %t.1124 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !15
  %t.1125 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !15
  %t.1126 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !15
  %t.1127 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !15
  %t.1128 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !15
  %t.1129 = mul i32 %t.1125, %t.1127, !dbg !15
  %t.1130 = mul i32 %t.1126, %t.1127, !dbg !15
  %t.1131 = mul i32 %t.1130, %t.1128, !dbg !15
  %t.1132 = add i32 %t.1124, %t.1129, !dbg !15
  %t.1133 = add i32 %t.1132, %t.1131, !dbg !15
  %t.1134 = zext i32 %t.1133 to i64, !dbg !15
  %t.1135 = trunc i64 %t.1134 to i32, !dbg !15
  store i32 0, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1137 = add i64 %t.933, 0, !dbg !15
  %t.1138 = getelementptr float, float* %centered.local, i64 %t.1137, !dbg !15
  %t.1139 = getelementptr i1, i1* %centered.valid.local, i64 %t.1137, !dbg !15
  %t.1140 = load float, float* %t.1138, align 4, !dbg !15
  %t.1141 = load i1, i1* %t.1139, align 1, !dbg !15
  %t.1142 = getelementptr float, float* %centered.local, i64 %t.1137, !dbg !15
  %t.1143 = getelementptr i1, i1* %centered.valid.local, i64 %t.1137, !dbg !15
  %t.1144 = load float, float* %t.1142, align 4, !dbg !15
  %t.1145 = load i1, i1* %t.1143, align 1, !dbg !15
  %t.1146 = fmul float %t.1140, %t.1144, !dbg !15
  %t.1147 = and i1 %t.1141, %t.1145, !dbg !15
  %t.1148 = zext i1 %t.1147 to i32, !dbg !15
  %t.1149 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1150 = add i32 %t.1149, %t.1148, !dbg !15
  store i32 %t.1150, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1151 = add i64 %t.1134, 128, !dbg !15
  %t.1152 = add i64 %t.933, 1, !dbg !15
  %t.1153 = getelementptr float, float* %centered.local, i64 %t.1152, !dbg !15
  %t.1154 = getelementptr i1, i1* %centered.valid.local, i64 %t.1152, !dbg !15
  %t.1155 = load float, float* %t.1153, align 4, !dbg !15
  %t.1156 = load i1, i1* %t.1154, align 1, !dbg !15
  %t.1157 = getelementptr float, float* %centered.local, i64 %t.1152, !dbg !15
  %t.1158 = getelementptr i1, i1* %centered.valid.local, i64 %t.1152, !dbg !15
  %t.1159 = load float, float* %t.1157, align 4, !dbg !15
  %t.1160 = load i1, i1* %t.1158, align 1, !dbg !15
  %t.1161 = fmul float %t.1155, %t.1159, !dbg !15
  %t.1162 = and i1 %t.1156, %t.1160, !dbg !15
  %t.1163 = zext i1 %t.1162 to i32, !dbg !15
  %t.1164 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1165 = add i32 %t.1164, %t.1163, !dbg !15
  store i32 %t.1165, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1166 = add i64 %t.1134, 256, !dbg !15
  %t.1167 = add i64 %t.933, 2, !dbg !15
  %t.1168 = getelementptr float, float* %centered.local, i64 %t.1167, !dbg !15
  %t.1169 = getelementptr i1, i1* %centered.valid.local, i64 %t.1167, !dbg !15
  %t.1170 = load float, float* %t.1168, align 4, !dbg !15
  %t.1171 = load i1, i1* %t.1169, align 1, !dbg !15
  %t.1172 = getelementptr float, float* %centered.local, i64 %t.1167, !dbg !15
  %t.1173 = getelementptr i1, i1* %centered.valid.local, i64 %t.1167, !dbg !15
  %t.1174 = load float, float* %t.1172, align 4, !dbg !15
  %t.1175 = load i1, i1* %t.1173, align 1, !dbg !15
  %t.1176 = fmul float %t.1170, %t.1174, !dbg !15
  %t.1177 = and i1 %t.1171, %t.1175, !dbg !15
  %t.1178 = zext i1 %t.1177 to i32, !dbg !15
  %t.1179 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1180 = add i32 %t.1179, %t.1178, !dbg !15
  store i32 %t.1180, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1181 = add i64 %t.1134, 384, !dbg !15
  %t.1182 = add i64 %t.933, 3, !dbg !15
  %t.1183 = getelementptr float, float* %centered.local, i64 %t.1182, !dbg !15
  %t.1184 = getelementptr i1, i1* %centered.valid.local, i64 %t.1182, !dbg !15
  %t.1185 = load float, float* %t.1183, align 4, !dbg !15
  %t.1186 = load i1, i1* %t.1184, align 1, !dbg !15
  %t.1187 = getelementptr float, float* %centered.local, i64 %t.1182, !dbg !15
  %t.1188 = getelementptr i1, i1* %centered.valid.local, i64 %t.1182, !dbg !15
  %t.1189 = load float, float* %t.1187, align 4, !dbg !15
  %t.1190 = load i1, i1* %t.1188, align 1, !dbg !15
  %t.1191 = fmul float %t.1185, %t.1189, !dbg !15
  %t.1192 = and i1 %t.1186, %t.1190, !dbg !15
  %t.1193 = zext i1 %t.1192 to i32, !dbg !15
  %t.1194 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1195 = add i32 %t.1194, %t.1193, !dbg !15
  store i32 %t.1195, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1196 = add i64 %t.1134, 512, !dbg !15
  %t.1197 = add i64 %t.933, 4, !dbg !15
  %t.1198 = getelementptr float, float* %centered.local, i64 %t.1197, !dbg !15
  %t.1199 = getelementptr i1, i1* %centered.valid.local, i64 %t.1197, !dbg !15
  %t.1200 = load float, float* %t.1198, align 4, !dbg !15
  %t.1201 = load i1, i1* %t.1199, align 1, !dbg !15
  %t.1202 = getelementptr float, float* %centered.local, i64 %t.1197, !dbg !15
  %t.1203 = getelementptr i1, i1* %centered.valid.local, i64 %t.1197, !dbg !15
  %t.1204 = load float, float* %t.1202, align 4, !dbg !15
  %t.1205 = load i1, i1* %t.1203, align 1, !dbg !15
  %t.1206 = fmul float %t.1200, %t.1204, !dbg !15
  %t.1207 = and i1 %t.1201, %t.1205, !dbg !15
  %t.1208 = zext i1 %t.1207 to i32, !dbg !15
  %t.1209 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1210 = add i32 %t.1209, %t.1208, !dbg !15
  store i32 %t.1210, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1211 = add i64 %t.1134, 640, !dbg !15
  %t.1212 = add i64 %t.933, 5, !dbg !15
  %t.1213 = getelementptr float, float* %centered.local, i64 %t.1212, !dbg !15
  %t.1214 = getelementptr i1, i1* %centered.valid.local, i64 %t.1212, !dbg !15
  %t.1215 = load float, float* %t.1213, align 4, !dbg !15
  %t.1216 = load i1, i1* %t.1214, align 1, !dbg !15
  %t.1217 = getelementptr float, float* %centered.local, i64 %t.1212, !dbg !15
  %t.1218 = getelementptr i1, i1* %centered.valid.local, i64 %t.1212, !dbg !15
  %t.1219 = load float, float* %t.1217, align 4, !dbg !15
  %t.1220 = load i1, i1* %t.1218, align 1, !dbg !15
  %t.1221 = fmul float %t.1215, %t.1219, !dbg !15
  %t.1222 = and i1 %t.1216, %t.1220, !dbg !15
  %t.1223 = zext i1 %t.1222 to i32, !dbg !15
  %t.1224 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1225 = add i32 %t.1224, %t.1223, !dbg !15
  store i32 %t.1225, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1226 = add i64 %t.1134, 768, !dbg !15
  %t.1227 = add i64 %t.933, 6, !dbg !15
  %t.1228 = getelementptr float, float* %centered.local, i64 %t.1227, !dbg !15
  %t.1229 = getelementptr i1, i1* %centered.valid.local, i64 %t.1227, !dbg !15
  %t.1230 = load float, float* %t.1228, align 4, !dbg !15
  %t.1231 = load i1, i1* %t.1229, align 1, !dbg !15
  %t.1232 = getelementptr float, float* %centered.local, i64 %t.1227, !dbg !15
  %t.1233 = getelementptr i1, i1* %centered.valid.local, i64 %t.1227, !dbg !15
  %t.1234 = load float, float* %t.1232, align 4, !dbg !15
  %t.1235 = load i1, i1* %t.1233, align 1, !dbg !15
  %t.1236 = fmul float %t.1230, %t.1234, !dbg !15
  %t.1237 = and i1 %t.1231, %t.1235, !dbg !15
  %t.1238 = zext i1 %t.1237 to i32, !dbg !15
  %t.1239 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1240 = add i32 %t.1239, %t.1238, !dbg !15
  store i32 %t.1240, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1241 = add i64 %t.1134, 896, !dbg !15
  %t.1242 = add i64 %t.933, 7, !dbg !15
  %t.1243 = getelementptr float, float* %centered.local, i64 %t.1242, !dbg !15
  %t.1244 = getelementptr i1, i1* %centered.valid.local, i64 %t.1242, !dbg !15
  %t.1245 = load float, float* %t.1243, align 4, !dbg !15
  %t.1246 = load i1, i1* %t.1244, align 1, !dbg !15
  %t.1247 = getelementptr float, float* %centered.local, i64 %t.1242, !dbg !15
  %t.1248 = getelementptr i1, i1* %centered.valid.local, i64 %t.1242, !dbg !15
  %t.1249 = load float, float* %t.1247, align 4, !dbg !15
  %t.1250 = load i1, i1* %t.1248, align 1, !dbg !15
  %t.1251 = fmul float %t.1245, %t.1249, !dbg !15
  %t.1252 = and i1 %t.1246, %t.1250, !dbg !15
  %t.1253 = zext i1 %t.1252 to i32, !dbg !15
  %t.1254 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1255 = add i32 %t.1254, %t.1253, !dbg !15
  store i32 %t.1255, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1256 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1257 = trunc i32 16 to i16, !dbg !15
  %t.1258 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1256, i16 %t.1257), !dbg !15
  %t.1259 = add i32 %t.1256, %t.1258, !dbg !15
  store i32 %t.1259, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1260 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1261 = trunc i32 8 to i16, !dbg !15
  %t.1262 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1260, i16 %t.1261), !dbg !15
  %t.1263 = add i32 %t.1260, %t.1262, !dbg !15
  store i32 %t.1263, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1264 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1265 = trunc i32 4 to i16, !dbg !15
  %t.1266 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1264, i16 %t.1265), !dbg !15
  %t.1267 = add i32 %t.1264, %t.1266, !dbg !15
  store i32 %t.1267, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1268 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1269 = trunc i32 2 to i16, !dbg !15
  %t.1270 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1268, i16 %t.1269), !dbg !15
  %t.1271 = add i32 %t.1268, %t.1270, !dbg !15
  store i32 %t.1271, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1272 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1273 = trunc i32 1 to i16, !dbg !15
  %t.1274 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1272, i16 %t.1273), !dbg !15
  %t.1275 = add i32 %t.1272, %t.1274, !dbg !15
  store i32 %t.1275, i32* %krn.lane.acc.1136.slot, !dbg !15
  %t.1276 = lshr i32 %t.1135, 5, !dbg !15
  %t.1277 = and i32 %t.1135, 31, !dbg !15
  %t.1278 = icmp eq i32 %t.1277, 0, !dbg !15
  br i1 %t.1278, label %lane.lead.1279, label %lane.merged.1280, !dbg !15
lane.lead.1279:
  %t.1281 = mul i32 %t.1276, 4, !dbg !15
  %t.1282 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1281, !dbg !15
  %t.1283 = bitcast i8 addrspace(3)* %t.1282 to i32 addrspace(3)*, !dbg !15
  %t.1284 = load i32, i32* %krn.lane.acc.1136.slot, !dbg !15
  store i32 %t.1284, i32 addrspace(3)* %t.1283, align 4, !dbg !15
  br label %lane.merged.1280, !dbg !15
lane.merged.1280:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !15
  %t.1285 = mul i32 0, 4, !dbg !15
  %t.1286 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1285, !dbg !15
  %t.1287 = bitcast i8 addrspace(3)* %t.1286 to i32 addrspace(3)*, !dbg !15
  %t.1288 = load i32, i32 addrspace(3)* %t.1287, align 4, !dbg !15
  %t.1289 = mul i32 1, 4, !dbg !15
  %t.1290 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1289, !dbg !15
  %t.1291 = bitcast i8 addrspace(3)* %t.1290 to i32 addrspace(3)*, !dbg !15
  %t.1292 = load i32, i32 addrspace(3)* %t.1291, align 4, !dbg !15
  %t.1293 = add i32 %t.1288, %t.1292, !dbg !15
  %t.1294 = mul i32 2, 4, !dbg !15
  %t.1295 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1294, !dbg !15
  %t.1296 = bitcast i8 addrspace(3)* %t.1295 to i32 addrspace(3)*, !dbg !15
  %t.1297 = load i32, i32 addrspace(3)* %t.1296, align 4, !dbg !15
  %t.1298 = add i32 %t.1293, %t.1297, !dbg !15
  %t.1299 = mul i32 3, 4, !dbg !15
  %t.1300 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1299, !dbg !15
  %t.1301 = bitcast i8 addrspace(3)* %t.1300 to i32 addrspace(3)*, !dbg !15
  %t.1302 = load i32, i32 addrspace(3)* %t.1301, align 4, !dbg !15
  %t.1303 = add i32 %t.1298, %t.1302, !dbg !15
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !15
  %t.1304 = icmp ne i32 %t.1303, 0, !dbg !15
  %t.1305 = select i1 %t.1304, float %t.1123, float 0x0000000000000000, !dbg !15
  %t.1306 = mul i64 %t.925, 1, !dbg !15
  %t.1307 = add i64 %t.1306, %t.932, !dbg !15
  %t.1308 = getelementptr float, float* %krn.table.918.local, i64 %t.1307, !dbg !15
  store float %t.1305, float* %t.1308, align 4, !dbg !15
  %t.1309 = getelementptr i1, i1* %krn.table.918.valid.local, i64 %t.1307, !dbg !15
  store i1 %t.1304, i1* %t.1309, align 1, !dbg !15
  %t.1310 = load i64, i64* %krn.tile.axis.926.slot, !dbg !15
  %t.1311 = add i64 %t.1310, 1, !dbg !15
  store i64 %t.1311, i64* %krn.tile.axis.926.slot, !dbg !15
  br label %tile.head.927, !dbg !8
tile.end.929:
  %t.1312 = load i64, i64* %krn.tile.axis.919.slot, !dbg !15
  %t.1313 = add i64 %t.1312, 1, !dbg !15
  store i64 %t.1313, i64* %krn.tile.axis.919.slot, !dbg !15
  br label %tile.head.920, !dbg !8
tile.end.922:
  %t.1314 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !15
  %t.1315 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !15
  %t.1316 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !15
  %t.1317 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !15
  %t.1318 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !15
  %t.1319 = mul i32 %t.1315, %t.1317, !dbg !15
  %t.1320 = mul i32 %t.1316, %t.1317, !dbg !15
  %t.1321 = mul i32 %t.1320, %t.1318, !dbg !15
  %t.1322 = add i32 %t.1314, %t.1319, !dbg !15
  %t.1323 = add i32 %t.1322, %t.1321, !dbg !15
  %t.1324 = zext i32 %t.1323 to i64, !dbg !15
  store i64 0, i64* %krn.count.1325.slot, !dbg !15
  br label %count.head.1326, !dbg !15
count.head.1326:
  %t.1329 = load i64, i64* %krn.count.1325.slot, !dbg !15
  %t.1330 = icmp slt i64 %t.1329, 1, !dbg !15
  br i1 %t.1330, label %count.body.1327, label %count.end.1328, !dbg !15
count.body.1327:
  %t.1331 = load i64, i64* %krn.count.1325.slot, !dbg !15
  %t.1332 = mul i64 %t.1331, 128, !dbg !15
  %t.1333 = add i64 %t.1324, %t.1332, !dbg !15
  %t.1334 = icmp ult i64 %t.1333, 1, !dbg !15
  %t.1335 = select i1 %t.1334, i64 %t.1333, i64 0, !dbg !15
  %t.1336 = urem i64 %t.1335, 1, !dbg !15
  %t.1337 = udiv i64 %t.1335, 1, !dbg !15
  %t.1338 = getelementptr float, float* %variance.local, i64 %t.1331, !dbg !15
  %t.1339 = getelementptr i1, i1* %variance.valid.local, i64 %t.1331, !dbg !15
  %t.1340 = load float, float* %t.1338, align 4, !dbg !15
  %t.1341 = load i1, i1* %t.1339, align 1, !dbg !15
  %t.1342 = mul i64 0, 1, !dbg !15
  %t.1343 = add i64 %t.1342, 0, !dbg !15
  %t.1344 = getelementptr float, float* %krn.table.918.local, i64 %t.1343, !dbg !15
  %t.1345 = getelementptr i1, i1* %krn.table.918.valid.local, i64 %t.1343, !dbg !15
  %t.1346 = load float, float* %t.1344, align 4, !dbg !15
  %t.1347 = load i1, i1* %t.1345, align 1, !dbg !15
  %t.1348 = fadd float %t.1340, %t.1346, !dbg !15
  %t.1349 = and i1 %t.1341, %t.1347, !dbg !15
  %t.1350 = getelementptr float, float* %variance.local, i64 %t.1331, !dbg !15
  store float %t.1348, float* %t.1350, align 4, !dbg !15
  %t.1351 = getelementptr i1, i1* %variance.valid.local, i64 %t.1331, !dbg !15
  store i1 %t.1349, i1* %t.1351, align 1, !dbg !15
  %t.1352 = load i64, i64* %krn.count.1325.slot, !dbg !15
  %t.1353 = add i64 %t.1352, 1, !dbg !15
  store i64 %t.1353, i64* %krn.count.1325.slot, !dbg !15
  br label %count.head.1326, !dbg !8
count.end.1328:
  %t.1354 = load i64, i64* %krn.count.729.slot, !dbg !15
  %t.1355 = add i64 %t.1354, 1024, !dbg !15
  store i64 %t.1355, i64* %krn.count.729.slot, !dbg !15
  br label %for.head.730, !dbg !15
for.end.732:
  %t.1356 = load i64, i64* %variance.box0.low.slot, !dbg !16
  %t.1357 = load i64, i64* %variance.box0.high.slot, !dbg !16
  %t.1358 = load i64, i64* %variance.box1.low.slot, !dbg !16
  %t.1359 = load i64, i64* %variance.box1.high.slot, !dbg !16
  store i64 %t.1356, i64* %scale.box0.low.slot, !dbg !16
  store i64 %t.1357, i64* %scale.box0.high.slot, !dbg !16
  store i64 %t.1358, i64* %scale.box1.low.slot, !dbg !16
  store i64 %t.1359, i64* %scale.box1.high.slot, !dbg !16
  %t.1360 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !16
  %t.1361 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !16
  %t.1362 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !16
  %t.1363 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !16
  %t.1364 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !16
  %t.1365 = mul i32 %t.1361, %t.1363, !dbg !16
  %t.1366 = mul i32 %t.1362, %t.1363, !dbg !16
  %t.1367 = mul i32 %t.1366, %t.1364, !dbg !16
  %t.1368 = add i32 %t.1360, %t.1365, !dbg !16
  %t.1369 = add i32 %t.1368, %t.1367, !dbg !16
  %t.1370 = zext i32 %t.1369 to i64, !dbg !16
  store i64 0, i64* %krn.count.1371.slot, !dbg !16
  br label %count.head.1372, !dbg !16
count.head.1372:
  %t.1375 = load i64, i64* %krn.count.1371.slot, !dbg !16
  %t.1376 = icmp slt i64 %t.1375, 1, !dbg !16
  br i1 %t.1376, label %count.body.1373, label %count.end.1374, !dbg !16
count.body.1373:
  %t.1377 = load i64, i64* %krn.count.1371.slot, !dbg !16
  %t.1378 = mul i64 %t.1377, 128, !dbg !16
  %t.1379 = add i64 %t.1370, %t.1378, !dbg !16
  %t.1380 = icmp ult i64 %t.1379, 1, !dbg !16
  %t.1381 = select i1 %t.1380, i64 %t.1379, i64 0, !dbg !16
  %t.1382 = urem i64 %t.1381, 1, !dbg !16
  %t.1383 = udiv i64 %t.1381, 1, !dbg !16
  %t.1384 = getelementptr float, float* %variance.local, i64 %t.1377, !dbg !16
  %t.1385 = getelementptr i1, i1* %variance.valid.local, i64 %t.1377, !dbg !16
  %t.1386 = load float, float* %t.1384, align 4, !dbg !16
  %t.1387 = load i1, i1* %t.1385, align 1, !dbg !16
  %t.1388 = sitofp i64 %x_n1 to float, !dbg !16
  %t.1389 = fdiv float %t.1386, %t.1388, !dbg !16
  %t.1390 = fadd float %t.1389, 0x3EE4F8B580000000, !dbg !16
  %t.1391 = call float @llvm.sqrt.f32(float %t.1390), !dbg !16
  %t.1392 = fdiv float 0x3FF0000000000000, %t.1391, !dbg !16
  %t.1393 = getelementptr float, float* %scale.local, i64 %t.1377, !dbg !16
  store float %t.1392, float* %t.1393, align 4, !dbg !16
  %t.1394 = getelementptr i1, i1* %scale.valid.local, i64 %t.1377, !dbg !16
  store i1 %t.1387, i1* %t.1394, align 1, !dbg !16
  %t.1395 = load i64, i64* %krn.count.1371.slot, !dbg !16
  %t.1396 = add i64 %t.1395, 1, !dbg !16
  store i64 %t.1396, i64* %krn.count.1371.slot, !dbg !16
  br label %count.head.1372, !dbg !8
count.end.1374:
  store i64 0, i64* %krn.count.1397.slot, !dbg !17
  br label %for.head.1398, !dbg !17
for.head.1398:
  %t.1401 = load i64, i64* %krn.count.1397.slot, !dbg !17
  %t.1402 = icmp slt i64 %t.1401, %x_n1, !dbg !17
  br i1 %t.1402, label %for.body.1399, label %for.end.1400, !dbg !17
for.body.1399:
  %t.1403 = load i64, i64* %krn.count.1397.slot, !dbg !17
  store i64 %t.1403, i64* %cs_start_3.slot, !dbg !17
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !18
  %t.1405 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !18
  %t.1406 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !18
  %t.1407 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !18
  %t.1408 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !18
  %t.1409 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !18
  %t.1410 = mul i32 %t.1406, %t.1408, !dbg !18
  %t.1411 = mul i32 %t.1407, %t.1408, !dbg !18
  %t.1412 = mul i32 %t.1411, %t.1409, !dbg !18
  %t.1413 = add i32 %t.1405, %t.1410, !dbg !18
  %t.1414 = add i32 %t.1413, %t.1412, !dbg !18
  %t.1415 = zext i32 %t.1414 to i64, !dbg !18
  store i64 0, i64* %krn.count.1416.slot, !dbg !18
  br label %count.head.1417, !dbg !18
count.head.1417:
  %t.1420 = load i64, i64* %krn.count.1416.slot, !dbg !18
  %t.1421 = icmp slt i64 %t.1420, 1, !dbg !18
  br i1 %t.1421, label %count.body.1418, label %count.end.1419, !dbg !18
count.body.1418:
  %t.1422 = load i64, i64* %krn.count.1416.slot, !dbg !18
  %t.1423 = mul i64 %t.1422, 128, !dbg !18
  %t.1424 = add i64 %t.1415, %t.1423, !dbg !18
  %t.1425 = icmp ult i64 %t.1424, 1, !dbg !18
  %t.1426 = select i1 %t.1425, i64 %t.1424, i64 0, !dbg !18
  %t.1427 = urem i64 %t.1426, 1, !dbg !18
  %t.1428 = udiv i64 %t.1426, 1, !dbg !18
  %t.1429 = getelementptr float, float* %mean.local, i64 %t.1422, !dbg !18
  %t.1430 = getelementptr i1, i1* %mean.valid.local, i64 %t.1422, !dbg !18
  %t.1431 = load float, float* %t.1429, align 4, !dbg !18
  %t.1432 = load i1, i1* %t.1430, align 1, !dbg !18
  br i1 %t.1425, label %stage.store.1433, label %stage.skip.1434, !dbg !18
stage.store.1433:
  %t.1435 = mul i64 %t.1428, 16, !dbg !18
  %t.1436 = mul i64 %t.1427, 4, !dbg !18
  %t.1437 = add i64 %t.1435, %t.1436, !dbg !18
  %t.1438 = lshr i64 %t.1437, 2, !dbg !18
  %t.1439 = and i64 %t.1437, 3, !dbg !18
  %t.1440 = shl i64 %t.1438, 2, !dbg !18
  %t.1441 = add i64 %t.1440, %t.1439, !dbg !18
  %t.1442 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1404 to i8 addrspace(3)*), i64 %t.1441, !dbg !18
  %t.1443 = bitcast i8 addrspace(3)* %t.1442 to float addrspace(3)*, !dbg !18
  store float %t.1431, float addrspace(3)* %t.1443, align 4, !dbg !18
  %t.1444 = mul i64 %t.1428, 16, !dbg !18
  %t.1445 = mul i64 %t.1427, 4, !dbg !18
  %t.1446 = add i64 %t.1444, %t.1445, !dbg !18
  %t.1447 = lshr i64 %t.1446, 2, !dbg !18
  %t.1448 = and i64 %t.1446, 3, !dbg !18
  %t.1449 = shl i64 %t.1447, 2, !dbg !18
  %t.1450 = add i64 %t.1449, %t.1448, !dbg !18
  %t.1451 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1404.valid to i8 addrspace(3)*), i64 %t.1450, !dbg !18
  %t.1452 = bitcast i8 addrspace(3)* %t.1451 to i1 addrspace(3)*, !dbg !18
  store i1 %t.1432, i1 addrspace(3)* %t.1452, align 1, !dbg !18
  br label %stage.skip.1434, !dbg !18
stage.skip.1434:
  %t.1453 = load i64, i64* %krn.count.1416.slot, !dbg !18
  %t.1454 = add i64 %t.1453, 1, !dbg !18
  store i64 %t.1454, i64* %krn.count.1416.slot, !dbg !18
  br label %count.head.1417, !dbg !8
count.end.1419:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !18
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !18
  %t.1456 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !18
  %t.1457 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !18
  %t.1458 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !18
  %t.1459 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !18
  %t.1460 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !18
  %t.1461 = mul i32 %t.1457, %t.1459, !dbg !18
  %t.1462 = mul i32 %t.1458, %t.1459, !dbg !18
  %t.1463 = mul i32 %t.1462, %t.1460, !dbg !18
  %t.1464 = add i32 %t.1456, %t.1461, !dbg !18
  %t.1465 = add i32 %t.1464, %t.1463, !dbg !18
  %t.1466 = zext i32 %t.1465 to i64, !dbg !18
  store i64 0, i64* %krn.count.1467.slot, !dbg !18
  br label %count.head.1468, !dbg !18
count.head.1468:
  %t.1471 = load i64, i64* %krn.count.1467.slot, !dbg !18
  %t.1472 = icmp slt i64 %t.1471, 1, !dbg !18
  br i1 %t.1472, label %count.body.1469, label %count.end.1470, !dbg !18
count.body.1469:
  %t.1473 = load i64, i64* %krn.count.1467.slot, !dbg !18
  %t.1474 = mul i64 %t.1473, 128, !dbg !18
  %t.1475 = add i64 %t.1466, %t.1474, !dbg !18
  %t.1476 = icmp ult i64 %t.1475, 1, !dbg !18
  %t.1477 = select i1 %t.1476, i64 %t.1475, i64 0, !dbg !18
  %t.1478 = urem i64 %t.1477, 1, !dbg !18
  %t.1479 = udiv i64 %t.1477, 1, !dbg !18
  %t.1480 = getelementptr float, float* %scale.local, i64 %t.1473, !dbg !18
  %t.1481 = getelementptr i1, i1* %scale.valid.local, i64 %t.1473, !dbg !18
  %t.1482 = load float, float* %t.1480, align 4, !dbg !18
  %t.1483 = load i1, i1* %t.1481, align 1, !dbg !18
  br i1 %t.1476, label %stage.store.1484, label %stage.skip.1485, !dbg !18
stage.store.1484:
  %t.1486 = mul i64 %t.1479, 16, !dbg !18
  %t.1487 = mul i64 %t.1478, 4, !dbg !18
  %t.1488 = add i64 %t.1486, %t.1487, !dbg !18
  %t.1489 = lshr i64 %t.1488, 2, !dbg !18
  %t.1490 = and i64 %t.1488, 3, !dbg !18
  %t.1491 = shl i64 %t.1489, 2, !dbg !18
  %t.1492 = add i64 %t.1491, %t.1490, !dbg !18
  %t.1493 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1455 to i8 addrspace(3)*), i64 %t.1492, !dbg !18
  %t.1494 = bitcast i8 addrspace(3)* %t.1493 to float addrspace(3)*, !dbg !18
  store float %t.1482, float addrspace(3)* %t.1494, align 4, !dbg !18
  %t.1495 = mul i64 %t.1479, 16, !dbg !18
  %t.1496 = mul i64 %t.1478, 4, !dbg !18
  %t.1497 = add i64 %t.1495, %t.1496, !dbg !18
  %t.1498 = lshr i64 %t.1497, 2, !dbg !18
  %t.1499 = and i64 %t.1497, 3, !dbg !18
  %t.1500 = shl i64 %t.1498, 2, !dbg !18
  %t.1501 = add i64 %t.1500, %t.1499, !dbg !18
  %t.1502 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1455.valid to i8 addrspace(3)*), i64 %t.1501, !dbg !18
  %t.1503 = bitcast i8 addrspace(3)* %t.1502 to i1 addrspace(3)*, !dbg !18
  store i1 %t.1483, i1 addrspace(3)* %t.1503, align 1, !dbg !18
  br label %stage.skip.1485, !dbg !18
stage.skip.1485:
  %t.1504 = load i64, i64* %krn.count.1467.slot, !dbg !18
  %t.1505 = add i64 %t.1504, 1, !dbg !18
  store i64 %t.1505, i64* %krn.count.1467.slot, !dbg !18
  br label %count.head.1468, !dbg !8
count.end.1470:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !18
  %t.1506 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !18
  %t.1507 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !18
  %t.1508 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !18
  %t.1509 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !18
  %t.1510 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !18
  %t.1511 = mul i32 %t.1507, %t.1509, !dbg !18
  %t.1512 = mul i32 %t.1508, %t.1509, !dbg !18
  %t.1513 = mul i32 %t.1512, %t.1510, !dbg !18
  %t.1514 = add i32 %t.1506, %t.1511, !dbg !18
  %t.1515 = add i32 %t.1514, %t.1513, !dbg !18
  %t.1516 = zext i32 %t.1515 to i64, !dbg !18
  store i64 0, i64* %krn.count.1517.slot, !dbg !18
  br label %count.head.1518, !dbg !18
count.head.1518:
  %t.1521 = load i64, i64* %krn.count.1517.slot, !dbg !18
  %t.1522 = icmp slt i64 %t.1521, 8, !dbg !18
  br i1 %t.1522, label %count.body.1519, label %count.end.1520, !dbg !18
count.body.1519:
  %t.1523 = load i64, i64* %krn.count.1517.slot, !dbg !18
  %t.1524 = mul i64 %t.1523, 128, !dbg !18
  %t.1525 = add i64 %t.1516, %t.1524, !dbg !18
  %t.1526 = icmp ult i64 %t.1525, 1024, !dbg !18
  %t.1527 = select i1 %t.1526, i64 %t.1525, i64 1023, !dbg !18
  %t.1528 = urem i64 %t.1527, 1024, !dbg !18
  %t.1529 = udiv i64 %t.1527, 1024, !dbg !18
  %t.1530 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !18
  %t.1531 = zext i32 %t.1530 to i64, !dbg !18
  %t.1532 = mul i64 %t.1531, 1, !dbg !18
  %t.1533 = add i64 %t.1532, 0, !dbg !18
  %t.1534 = icmp ult i64 %t.1533, %x_n0, !dbg !18
  %t.1535 = load i64, i64* %cs_start_3.slot, !dbg !18
  %t.1536 = add i64 %t.1535, %t.1528, !dbg !18
  %t.1537 = icmp ult i64 %t.1536, %x_n1, !dbg !18
  %t.1538 = and i1 %t.1534, %t.1537, !dbg !18
  br i1 %t.1538, label %tile.load.1539, label %tile.miss.1540, !dbg !18
tile.load.1539:
  %t.1542 = mul i64 %t.1533, %x_s0, !dbg !18
  %t.1543 = add i64 %x_off, %t.1542, !dbg !18
  %t.1544 = mul i64 %t.1536, %x_s1, !dbg !18
  %t.1545 = add i64 %t.1543, %t.1544, !dbg !18
  %t.1546 = mul i64 %t.1545, 4, !dbg !18
  %t.1547 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.1546, !dbg !18
  %t.1548 = bitcast i8 addrspace(1)* %t.1547 to float addrspace(1)*, !dbg !18
  %t.1549 = load float, float addrspace(1)* %t.1548, align 4, !dbg !18
  br label %tile.end.1541, !dbg !18
tile.miss.1540:
  br label %tile.end.1541, !dbg !18
tile.end.1541:
  %t.1550 = phi float [ %t.1549, %tile.load.1539 ], [ 0x0000000000000000, %tile.miss.1540 ], !dbg !18
  %t.1551 = mul i64 0, 16, !dbg !18
  %t.1552 = mul i64 0, 4, !dbg !18
  %t.1553 = add i64 %t.1551, %t.1552, !dbg !18
  %t.1554 = lshr i64 %t.1553, 2, !dbg !18
  %t.1555 = and i64 %t.1553, 3, !dbg !18
  %t.1556 = shl i64 %t.1554, 2, !dbg !18
  %t.1557 = add i64 %t.1556, %t.1555, !dbg !18
  %t.1558 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1404 to i8 addrspace(3)*), i64 %t.1557, !dbg !18
  %t.1559 = bitcast i8 addrspace(3)* %t.1558 to float addrspace(3)*, !dbg !18
  %t.1560 = load float, float addrspace(3)* %t.1559, align 4, !dbg !18
  %t.1561 = mul i64 0, 16, !dbg !18
  %t.1562 = mul i64 0, 4, !dbg !18
  %t.1563 = add i64 %t.1561, %t.1562, !dbg !18
  %t.1564 = lshr i64 %t.1563, 2, !dbg !18
  %t.1565 = and i64 %t.1563, 3, !dbg !18
  %t.1566 = shl i64 %t.1564, 2, !dbg !18
  %t.1567 = add i64 %t.1566, %t.1565, !dbg !18
  %t.1568 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1404.valid to i8 addrspace(3)*), i64 %t.1567, !dbg !18
  %t.1569 = bitcast i8 addrspace(3)* %t.1568 to i1 addrspace(3)*, !dbg !18
  %t.1570 = load i1, i1 addrspace(3)* %t.1569, align 1, !dbg !18
  %t.1571 = fsub float %t.1550, %t.1560, !dbg !18
  %t.1572 = and i1 %t.1538, %t.1570, !dbg !18
  %t.1573 = mul i64 0, 16, !dbg !18
  %t.1574 = mul i64 0, 4, !dbg !18
  %t.1575 = add i64 %t.1573, %t.1574, !dbg !18
  %t.1576 = lshr i64 %t.1575, 2, !dbg !18
  %t.1577 = and i64 %t.1575, 3, !dbg !18
  %t.1578 = shl i64 %t.1576, 2, !dbg !18
  %t.1579 = add i64 %t.1578, %t.1577, !dbg !18
  %t.1580 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1455 to i8 addrspace(3)*), i64 %t.1579, !dbg !18
  %t.1581 = bitcast i8 addrspace(3)* %t.1580 to float addrspace(3)*, !dbg !18
  %t.1582 = load float, float addrspace(3)* %t.1581, align 4, !dbg !18
  %t.1583 = mul i64 0, 16, !dbg !18
  %t.1584 = mul i64 0, 4, !dbg !18
  %t.1585 = add i64 %t.1583, %t.1584, !dbg !18
  %t.1586 = lshr i64 %t.1585, 2, !dbg !18
  %t.1587 = and i64 %t.1585, 3, !dbg !18
  %t.1588 = shl i64 %t.1586, 2, !dbg !18
  %t.1589 = add i64 %t.1588, %t.1587, !dbg !18
  %t.1590 = getelementptr i8, i8 addrspace(3)* bitcast ([16 x i8] addrspace(3)* @krn.stage.1455.valid to i8 addrspace(3)*), i64 %t.1589, !dbg !18
  %t.1591 = bitcast i8 addrspace(3)* %t.1590 to i1 addrspace(3)*, !dbg !18
  %t.1592 = load i1, i1 addrspace(3)* %t.1591, align 1, !dbg !18
  %t.1593 = fmul float %t.1571, %t.1582, !dbg !18
  %t.1594 = and i1 %t.1572, %t.1592, !dbg !18
  %t.1595 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !18
  %t.1596 = zext i32 %t.1595 to i64, !dbg !18
  %t.1597 = mul i64 %t.1596, 1, !dbg !18
  %t.1598 = add i64 %t.1597, %t.1529, !dbg !18
  %t.1599 = icmp ult i64 %t.1598, %y_n0, !dbg !18
  %t.1600 = load i64, i64* %cs_start_3.slot, !dbg !18
  %t.1601 = add i64 %t.1600, %t.1528, !dbg !18
  %t.1602 = icmp ult i64 %t.1601, %y_n1, !dbg !18
  %t.1603 = and i1 %t.1594, %t.1526, !dbg !18
  %t.1604 = and i1 %t.1603, %t.1599, !dbg !18
  %t.1605 = and i1 %t.1604, %t.1602, !dbg !18
  br i1 %t.1605, label %guard.taken.1606, label %guard.skip.1607, !dbg !18
guard.taken.1606:
  %t.1608 = mul i64 %t.1598, %y_s0, !dbg !18
  %t.1609 = add i64 %y_off, %t.1608, !dbg !18
  %t.1610 = mul i64 %t.1601, %y_s1, !dbg !18
  %t.1611 = add i64 %t.1609, %t.1610, !dbg !18
  %t.1612 = mul i64 %t.1611, 4, !dbg !18
  %t.1613 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.1612, !dbg !18
  %t.1614 = bitcast i8 addrspace(1)* %t.1613 to float addrspace(1)*, !dbg !18
  store float %t.1593, float addrspace(1)* %t.1614, align 4, !dbg !18
  br label %guard.skip.1607, !dbg !18
guard.skip.1607:
  %t.1615 = load i64, i64* %krn.count.1517.slot, !dbg !18
  %t.1616 = add i64 %t.1615, 1, !dbg !18
  store i64 %t.1616, i64* %krn.count.1517.slot, !dbg !18
  br label %count.head.1518, !dbg !8
count.end.1520:
  %t.1617 = load i64, i64* %krn.count.1397.slot, !dbg !18
  %t.1618 = add i64 %t.1617, 1024, !dbg !18
  store i64 %t.1618, i64* %krn.count.1397.slot, !dbg !18
  br label %for.head.1398, !dbg !18
for.end.1400:
  ret void, !dbg !6
}
!air.kernel = !{!27}
!air.version = !{!28}
!air.language_version = !{!29}
!air.compile_options = !{!30, !31}
!llvm.module.flags = !{!32, !33, !34, !35, !36, !37, !38}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_040_layernorm/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_040_layernorm")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "layer_norm_rows", scope: !1, file: !1, line: 13, type: !4, scopeLine: 13, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 13, column: 1, scope: !5)
!7 = !DILocation(line: 16, column: 5, scope: !5)
!8 = !DILocation(line: 0, scope: !5)
!9 = !DILocation(line: 17, column: 5, scope: !5)
!10 = !DILocation(line: 18, column: 9, scope: !5)
!11 = !DILocation(line: 19, column: 5, scope: !5)
!12 = !DILocation(line: 20, column: 5, scope: !5)
!13 = !DILocation(line: 21, column: 5, scope: !5)
!14 = !DILocation(line: 22, column: 9, scope: !5)
!15 = !DILocation(line: 23, column: 9, scope: !5)
!16 = !DILocation(line: 24, column: 5, scope: !5)
!17 = !DILocation(line: 25, column: 5, scope: !5)
!18 = !DILocation(line: 26, column: 9, scope: !5)
!19 = !{}
!20 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!21 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!22 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!23 = !{i32 3, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!24 = !{i32 4, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!25 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!26 = !{!20, !21, !22, !23, !24, !25}
!27 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @layer_norm_rows, !19, !26}
!28 = !{i32 2, i32 9, i32 0}
!29 = !{!"Metal", i32 4, i32 1, i32 0}
!30 = !{!"air.compile.denorms_disable"}
!31 = !{!"air.compile.fast_math_disable"}
!32 = !{i32 1, !"wchar_size", i32 4}
!33 = !{i32 7, !"air.max_device_buffers", i32 31}
!34 = !{i32 7, !"air.max_constant_buffers", i32 31}
!35 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!36 = !{i32 7, !"air.max_textures", i32 128}
!37 = !{i32 7, !"air.max_read_write_textures", i32 8}
!38 = !{i32 7, !"air.max_samplers", i32 16}
