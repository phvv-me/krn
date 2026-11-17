; krn 0.0.1, kernel peak_middle, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)
%krn.record = type <{ i8, i8, i8, i8, i16, i16, i16, i16, i32, i32, i32, i64, [8 x i64] }>
define internal void @_krn_report(i8 addrspace(1)* %buffer, %krn.record* %record, i32 %block, i32 %thread) {
  %counter = bitcast i8 addrspace(1)* %buffer to i32 addrspace(1)*
  %claim = atomicrmw add i32 addrspace(1)* %counter, i32 1 monotonic
  %wrapped = icmp eq i32 %claim, 4294967295
  br i1 %wrapped, label %saturate, label %room
saturate:
  %flags.at = getelementptr i8, i8 addrspace(1)* %buffer, i64 4
  %flags = bitcast i8 addrspace(1)* %flags.at to i32 addrspace(1)*
  %unused = atomicrmw or i32 addrspace(1)* %flags, i32 1 monotonic
  br label %room
room:
  %capacity.at = getelementptr i8, i8 addrspace(1)* %buffer, i64 8
  %capacity.p = bitcast i8 addrspace(1)* %capacity.at to i32 addrspace(1)*
  %capacity = load i32, i32 addrspace(1)* %capacity.p, align 4
  %fits = icmp ult i32 %claim, %capacity
  br i1 %fits, label %write, label %done
write:
  %index = zext i32 %claim to i64
  %offset = mul i64 %index, 96
  %records = getelementptr i8, i8 addrspace(1)* %buffer, i64 16
  %slot.at = getelementptr i8, i8 addrspace(1)* %records, i64 %offset
  %slot = bitcast i8 addrspace(1)* %slot.at to %krn.record addrspace(1)*
  %word.value = load %krn.record, %krn.record* %record, align 8
  %stamped = insertvalue %krn.record %word.value, i8 2, 0
  %kinded = insertvalue %krn.record %stamped, i8 2, 1
  %sequenced = insertvalue %krn.record %kinded, i32 %claim, 8
  %blocked = insertvalue %krn.record %sequenced, i32 %block, 9
  %threaded = insertvalue %krn.record %blocked, i32 %thread, 10
  store %krn.record %threaded, %krn.record addrspace(1)* %slot, align 8
  br label %done
done:
  ret void
}

define void @peak_middle(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %peak, i8 addrspace(1)* %krn.err, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroups_per_grid) !dbg !5 {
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
  %peak_s2 = add i64 0, 1
  %peak_s1 = mul i64 %peak_s2, %peak_n2
  %peak_s0 = mul i64 %peak_s1, %peak_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %krn.record.slot = alloca %krn.record, !dbg !6
  %krn.failed.slot = alloca i1, !dbg !6
  %krn.masked.slot = alloca i1, !dbg !6
  %_element_2.slot = alloca i32, !dbg !6
  %b.slot = alloca i32, !dbg !6
  %total.box0.low.slot = alloca i64, !dbg !6
  %total.box0.high.slot = alloca i64, !dbg !6
  %total.box1.low.slot = alloca i64, !dbg !6
  %total.box1.high.slot = alloca i64, !dbg !6
  %krn.count.29.slot = alloca i64, !dbg !6
  %r_start.slot = alloca i64, !dbg !6
  %krn.count.79.slot = alloca i64, !dbg !6
  %krn.tile.axis.87.slot = alloca i64, !dbg !6
  %krn.tile.axis.94.slot = alloca i64, !dbg !6
  %krn.lane.acc.113.slot = alloca i32, !dbg !6
  %krn.count.244.slot = alloca i64, !dbg !6
  %krn.tile.axis.327.slot = alloca i64, !dbg !6
  %krn.tile.axis.334.slot = alloca i64, !dbg !6
  %krn.lane.acc.353.slot = alloca float, !dbg !6
  %krn.lane.acc.492.slot = alloca i32, !dbg !6
  %krn.count.602.slot = alloca i64, !dbg !6
  %krn.count.647.slot = alloca i64, !dbg !6
  %total.slot = alloca [1 x float], !dbg !6
  %total.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.86.slot = alloca [64 x i32], !dbg !6
  %krn.table.86.valid.slot = alloca [64 x i1], !dbg !6
  %krn.table.326.slot = alloca [64 x float], !dbg !6
  %krn.table.326.valid.slot = alloca [64 x i1], !dbg !6
  %total.local = bitcast [1 x float]* %total.slot to float*, !dbg !6
  %total.valid.local = bitcast [1 x i1]* %total.valid.slot to i1*, !dbg !6
  %krn.table.86.local = bitcast [64 x i32]* %krn.table.86.slot to i32*, !dbg !6
  %krn.table.86.valid.local = bitcast [64 x i1]* %krn.table.86.valid.slot to i1*, !dbg !6
  %krn.table.326.local = bitcast [64 x float]* %krn.table.326.slot to float*, !dbg !6
  %krn.table.326.valid.local = bitcast [64 x i1]* %krn.table.326.valid.slot to i1*, !dbg !6
  store i1 false, i1* %krn.failed.slot, !dbg !6
  store i1 false, i1* %krn.masked.slot, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  store i32 %t.1, i32* %_element_2.slot, !dbg !7
  %t.2 = load i32, i32* %_element_2.slot, !dbg !8
  store i32 %t.2, i32* %b.slot, !dbg !8
  %t.3 = icmp slt i64 0, 0, !dbg !9
  %t.4 = sub i64 0, 0, !dbg !9
  %t.5 = select i1 %t.3, i64 %t.4, i64 0, !dbg !9
  %t.6 = sub i64 %x_n1, 0, !dbg !9
  %t.7 = icmp slt i64 1, %t.6, !dbg !9
  %t.8 = select i1 %t.7, i64 1, i64 %t.6, !dbg !9
  %t.9 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.10 = zext i32 %t.9 to i64, !dbg !9
  %t.11 = mul i64 %t.10, 64, !dbg !9
  %t.12 = icmp slt i64 %t.11, 0, !dbg !9
  %t.13 = sub i64 0, %t.11, !dbg !9
  %t.14 = select i1 %t.12, i64 %t.13, i64 0, !dbg !9
  %t.15 = sub i64 %x_n2, %t.11, !dbg !9
  %t.16 = icmp slt i64 64, %t.15, !dbg !9
  %t.17 = select i1 %t.16, i64 64, i64 %t.15, !dbg !9
  store i64 %t.5, i64* %total.box0.low.slot, !dbg !9
  store i64 %t.8, i64* %total.box0.high.slot, !dbg !9
  store i64 %t.14, i64* %total.box1.low.slot, !dbg !9
  store i64 %t.17, i64* %total.box1.high.slot, !dbg !9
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
  %t.44 = icmp ult i64 %t.43, %x_n0, !dbg !9
  %t.45 = add i64 0, %t.41, !dbg !9
  %t.46 = icmp ult i64 %t.45, %x_n1, !dbg !9
  %t.47 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !9
  %t.48 = zext i32 %t.47 to i64, !dbg !9
  %t.49 = mul i64 %t.48, 64, !dbg !9
  %t.50 = add i64 %t.49, %t.40, !dbg !9
  %t.51 = icmp ult i64 %t.50, %x_n2, !dbg !9
  %t.52 = and i1 %t.44, %t.46, !dbg !9
  %t.53 = and i1 %t.52, %t.51, !dbg !9
  %t.57 = load i1, i1* %krn.failed.slot, !dbg !9
  %t.58 = load i1, i1* %krn.masked.slot, !dbg !9
  %t.59 = or i1 %t.57, %t.58, !dbg !9
  br i1 %t.59, label %suppressed.55, label %unfailed.54, !dbg !9
unfailed.54:
  br i1 %t.53, label %tile.load.60, label %tile.miss.61, !dbg !9
tile.load.60:
  %t.63 = mul i64 %t.43, %x_s0, !dbg !9
  %t.64 = add i64 %x_off, %t.63, !dbg !9
  %t.65 = mul i64 %t.45, %x_s1, !dbg !9
  %t.66 = add i64 %t.64, %t.65, !dbg !9
  %t.67 = mul i64 %t.50, %x_s2, !dbg !9
  %t.68 = add i64 %t.66, %t.67, !dbg !9
  %t.69 = mul i64 %t.68, 4, !dbg !9
  %t.70 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.69, !dbg !9
  %t.71 = bitcast i8 addrspace(1)* %t.70 to float addrspace(1)*, !dbg !9
  %t.72 = load float, float addrspace(1)* %t.71, align 4, !dbg !9
  br label %tile.end.62, !dbg !9
tile.miss.61:
  br label %tile.end.62, !dbg !9
tile.end.62:
  %t.73 = phi float [ %t.72, %tile.load.60 ], [ 0x0000000000000000, %tile.miss.61 ], !dbg !9
  br label %joined.56, !dbg !9
suppressed.55:
  br label %joined.56, !dbg !9
joined.56:
  %t.74 = phi float [ %t.73, %tile.end.62 ], [ 0x0000000000000000, %suppressed.55 ], !dbg !9
  %t.75 = getelementptr float, float* %total.local, i64 %t.35, !dbg !9
  store float %t.74, float* %t.75, align 4, !dbg !9
  %t.76 = getelementptr i1, i1* %total.valid.local, i64 %t.35, !dbg !9
  store i1 %t.53, i1* %t.76, align 1, !dbg !9
  %t.77 = load i64, i64* %krn.count.29.slot, !dbg !9
  %t.78 = add i64 %t.77, 1, !dbg !9
  store i64 %t.78, i64* %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !10
count.end.32:
  store i64 0, i64* %krn.count.79.slot, !dbg !11
  br label %for.head.80, !dbg !11
for.head.80:
  %t.83 = load i64, i64* %krn.count.79.slot, !dbg !11
  %t.84 = icmp slt i64 %t.83, %x_n1, !dbg !11
  br i1 %t.84, label %for.body.81, label %for.end.82, !dbg !11
for.body.81:
  %t.85 = load i64, i64* %krn.count.79.slot, !dbg !11
  store i64 %t.85, i64* %r_start.slot, !dbg !11
  store i64 0, i64* %krn.tile.axis.87.slot, !dbg !12
  br label %tile.head.88, !dbg !12
tile.head.88:
  %t.91 = load i64, i64* %krn.tile.axis.87.slot, !dbg !12
  %t.92 = icmp slt i64 %t.91, 1, !dbg !12
  br i1 %t.92, label %tile.body.89, label %tile.end.90, !dbg !12
tile.body.89:
  %t.93 = load i64, i64* %krn.tile.axis.87.slot, !dbg !12
  store i64 0, i64* %krn.tile.axis.94.slot, !dbg !12
  br label %tile.head.95, !dbg !12
tile.head.95:
  %t.98 = load i64, i64* %krn.tile.axis.94.slot, !dbg !12
  %t.99 = icmp slt i64 %t.98, 64, !dbg !12
  br i1 %t.99, label %tile.body.96, label %tile.end.97, !dbg !12
tile.body.96:
  %t.100 = load i64, i64* %krn.tile.axis.94.slot, !dbg !12
  %t.101 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.102 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.103 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.104 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.105 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.106 = mul i32 %t.102, %t.104, !dbg !12
  %t.107 = mul i32 %t.103, %t.104, !dbg !12
  %t.108 = mul i32 %t.107, %t.105, !dbg !12
  %t.109 = add i32 %t.101, %t.106, !dbg !12
  %t.110 = add i32 %t.109, %t.108, !dbg !12
  %t.111 = zext i32 %t.110 to i64, !dbg !12
  %t.112 = trunc i64 %t.111 to i32, !dbg !12
  store i32 0, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.114 = icmp ult i64 %t.111, 64, !dbg !12
  %t.115 = select i1 %t.114, i64 %t.111, i64 0, !dbg !12
  %t.116 = load i32, i32* %b.slot, !dbg !12
  %t.117 = zext i32 %t.116 to i64, !dbg !12
  %t.118 = icmp ult i64 %t.117, %x_n0, !dbg !12
  %t.119 = load i64, i64* %r_start.slot, !dbg !12
  %t.120 = add i64 %t.119, %t.115, !dbg !12
  %t.121 = icmp ult i64 %t.120, %x_n1, !dbg !12
  %t.122 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.123 = zext i32 %t.122 to i64, !dbg !12
  %t.124 = mul i64 %t.123, 64, !dbg !12
  %t.125 = add i64 %t.124, %t.100, !dbg !12
  %t.126 = icmp ult i64 %t.125, %x_n2, !dbg !12
  %t.127 = and i1 %t.118, %t.121, !dbg !12
  %t.128 = and i1 %t.127, %t.126, !dbg !12
  %t.132 = load i1, i1* %krn.failed.slot, !dbg !12
  %t.133 = load i1, i1* %krn.masked.slot, !dbg !12
  %t.134 = or i1 %t.132, %t.133, !dbg !12
  br i1 %t.134, label %suppressed.130, label %unfailed.129, !dbg !12
unfailed.129:
  br i1 %t.128, label %tile.load.135, label %tile.miss.136, !dbg !12
tile.load.135:
  %t.138 = mul i64 %t.117, %x_s0, !dbg !12
  %t.139 = add i64 %x_off, %t.138, !dbg !12
  %t.140 = mul i64 %t.120, %x_s1, !dbg !12
  %t.141 = add i64 %t.139, %t.140, !dbg !12
  %t.142 = mul i64 %t.125, %x_s2, !dbg !12
  %t.143 = add i64 %t.141, %t.142, !dbg !12
  %t.144 = mul i64 %t.143, 4, !dbg !12
  %t.145 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.144, !dbg !12
  %t.146 = bitcast i8 addrspace(1)* %t.145 to float addrspace(1)*, !dbg !12
  %t.147 = load float, float addrspace(1)* %t.146, align 4, !dbg !12
  br label %tile.end.137, !dbg !12
tile.miss.136:
  br label %tile.end.137, !dbg !12
tile.end.137:
  %t.148 = phi float [ %t.147, %tile.load.135 ], [ 0x0000000000000000, %tile.miss.136 ], !dbg !12
  br label %joined.131, !dbg !12
suppressed.130:
  br label %joined.131, !dbg !12
joined.131:
  %t.149 = phi float [ %t.148, %tile.end.137 ], [ 0x0000000000000000, %suppressed.130 ], !dbg !12
  %t.150 = zext i1 %t.128 to i32, !dbg !12
  %t.151 = and i1 %t.114, %t.114, !dbg !12
  %t.152 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.153 = add i32 %t.152, %t.150, !dbg !12
  %t.154 = select i1 %t.151, i32 %t.153, i32 %t.152, !dbg !12
  store i32 %t.154, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.155 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.156 = trunc i32 16 to i16, !dbg !12
  %t.157 = call i32 @air.simd_shuffle_xor.i32(i32 %t.155, i16 %t.156), !dbg !12
  %t.158 = add i32 %t.155, %t.157, !dbg !12
  store i32 %t.158, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.159 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.160 = trunc i32 8 to i16, !dbg !12
  %t.161 = call i32 @air.simd_shuffle_xor.i32(i32 %t.159, i16 %t.160), !dbg !12
  %t.162 = add i32 %t.159, %t.161, !dbg !12
  store i32 %t.162, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.163 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.164 = trunc i32 4 to i16, !dbg !12
  %t.165 = call i32 @air.simd_shuffle_xor.i32(i32 %t.163, i16 %t.164), !dbg !12
  %t.166 = add i32 %t.163, %t.165, !dbg !12
  store i32 %t.166, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.167 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.168 = trunc i32 2 to i16, !dbg !12
  %t.169 = call i32 @air.simd_shuffle_xor.i32(i32 %t.167, i16 %t.168), !dbg !12
  %t.170 = add i32 %t.167, %t.169, !dbg !12
  store i32 %t.170, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.171 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.172 = trunc i32 1 to i16, !dbg !12
  %t.173 = call i32 @air.simd_shuffle_xor.i32(i32 %t.171, i16 %t.172), !dbg !12
  %t.174 = add i32 %t.171, %t.173, !dbg !12
  store i32 %t.174, i32* %krn.lane.acc.113.slot, !dbg !12
  %t.175 = lshr i32 %t.112, 5, !dbg !12
  %t.176 = and i32 %t.112, 31, !dbg !12
  %t.177 = icmp eq i32 %t.176, 0, !dbg !12
  br i1 %t.177, label %lane.lead.178, label %lane.merged.179, !dbg !12
lane.lead.178:
  %t.180 = mul i32 %t.175, 4, !dbg !12
  %t.181 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.180, !dbg !12
  %t.182 = bitcast i8 addrspace(3)* %t.181 to i32 addrspace(3)*, !dbg !12
  %t.183 = load i32, i32* %krn.lane.acc.113.slot, !dbg !12
  store i32 %t.183, i32 addrspace(3)* %t.182, align 4, !dbg !12
  br label %lane.merged.179, !dbg !12
lane.merged.179:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.184 = mul i32 0, 4, !dbg !12
  %t.185 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.184, !dbg !12
  %t.186 = bitcast i8 addrspace(3)* %t.185 to i32 addrspace(3)*, !dbg !12
  %t.187 = load i32, i32 addrspace(3)* %t.186, align 4, !dbg !12
  %t.188 = mul i32 1, 4, !dbg !12
  %t.189 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.188, !dbg !12
  %t.190 = bitcast i8 addrspace(3)* %t.189 to i32 addrspace(3)*, !dbg !12
  %t.191 = load i32, i32 addrspace(3)* %t.190, align 4, !dbg !12
  %t.192 = add i32 %t.187, %t.191, !dbg !12
  %t.193 = mul i32 2, 4, !dbg !12
  %t.194 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.193, !dbg !12
  %t.195 = bitcast i8 addrspace(3)* %t.194 to i32 addrspace(3)*, !dbg !12
  %t.196 = load i32, i32 addrspace(3)* %t.195, align 4, !dbg !12
  %t.197 = add i32 %t.192, %t.196, !dbg !12
  %t.198 = mul i32 3, 4, !dbg !12
  %t.199 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.198, !dbg !12
  %t.200 = bitcast i8 addrspace(3)* %t.199 to i32 addrspace(3)*, !dbg !12
  %t.201 = load i32, i32 addrspace(3)* %t.200, align 4, !dbg !12
  %t.202 = add i32 %t.197, %t.201, !dbg !12
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.203 = load i64, i64* %r_start.slot, !dbg !12
  %t.204 = icmp slt i64 %t.203, 0, !dbg !12
  %t.205 = sub i64 0, %t.203, !dbg !12
  %t.206 = select i1 %t.204, i64 %t.205, i64 0, !dbg !12
  %t.207 = sub i64 %x_n1, %t.203, !dbg !12
  %t.208 = icmp slt i64 64, %t.207, !dbg !12
  %t.209 = select i1 %t.208, i64 64, i64 %t.207, !dbg !12
  %t.210 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.211 = zext i32 %t.210 to i64, !dbg !12
  %t.212 = mul i64 %t.211, 64, !dbg !12
  %t.213 = icmp slt i64 %t.212, 0, !dbg !12
  %t.214 = sub i64 0, %t.212, !dbg !12
  %t.215 = select i1 %t.213, i64 %t.214, i64 0, !dbg !12
  %t.216 = sub i64 %x_n2, %t.212, !dbg !12
  %t.217 = icmp slt i64 64, %t.216, !dbg !12
  %t.218 = select i1 %t.217, i64 64, i64 %t.216, !dbg !12
  %t.219 = icmp sle i64 %t.215, %t.100, !dbg !12
  %t.220 = icmp slt i64 %t.100, %t.218, !dbg !12
  %t.221 = and i1 %t.219, %t.220, !dbg !12
  %t.222 = mul i64 %t.93, 64, !dbg !12
  %t.223 = add i64 %t.222, %t.100, !dbg !12
  %t.224 = getelementptr i32, i32* %krn.table.86.local, i64 %t.223, !dbg !12
  store i32 %t.202, i32* %t.224, align 4, !dbg !12
  %t.225 = getelementptr i1, i1* %krn.table.86.valid.local, i64 %t.223, !dbg !12
  store i1 %t.221, i1* %t.225, align 1, !dbg !12
  %t.226 = load i64, i64* %krn.tile.axis.94.slot, !dbg !12
  %t.227 = add i64 %t.226, 1, !dbg !12
  store i64 %t.227, i64* %krn.tile.axis.94.slot, !dbg !12
  br label %tile.head.95, !dbg !10
tile.end.97:
  %t.228 = load i64, i64* %krn.tile.axis.87.slot, !dbg !12
  %t.229 = add i64 %t.228, 1, !dbg !12
  store i64 %t.229, i64* %krn.tile.axis.87.slot, !dbg !12
  br label %tile.head.88, !dbg !10
tile.end.90:
  %t.230 = load i1, i1* %krn.failed.slot, !dbg !12
  %t.231 = load i1, i1* %krn.masked.slot, !dbg !12
  %t.232 = or i1 %t.230, %t.231, !dbg !12
  %t.233 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.234 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.235 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.236 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.237 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.238 = mul i32 %t.234, %t.236, !dbg !12
  %t.239 = mul i32 %t.235, %t.236, !dbg !12
  %t.240 = mul i32 %t.239, %t.237, !dbg !12
  %t.241 = add i32 %t.233, %t.238, !dbg !12
  %t.242 = add i32 %t.241, %t.240, !dbg !12
  %t.243 = zext i32 %t.242 to i64, !dbg !12
  store i64 0, i64* %krn.count.244.slot, !dbg !12
  br label %count.head.245, !dbg !12
count.head.245:
  %t.248 = load i64, i64* %krn.count.244.slot, !dbg !12
  %t.249 = icmp slt i64 %t.248, 1, !dbg !12
  br i1 %t.249, label %count.body.246, label %count.end.247, !dbg !12
count.body.246:
  %t.250 = load i64, i64* %krn.count.244.slot, !dbg !12
  %t.251 = mul i64 %t.250, 128, !dbg !12
  %t.252 = add i64 %t.243, %t.251, !dbg !12
  %t.253 = icmp ult i64 %t.252, 64, !dbg !12
  %t.254 = select i1 %t.253, i64 %t.252, i64 63, !dbg !12
  %t.255 = urem i64 %t.254, 64, !dbg !12
  %t.256 = udiv i64 %t.254, 64, !dbg !12
  %t.257 = mul i64 0, 64, !dbg !12
  %t.258 = add i64 %t.257, %t.255, !dbg !12
  %t.259 = getelementptr i32, i32* %krn.table.86.local, i64 %t.258, !dbg !12
  %t.260 = getelementptr i1, i1* %krn.table.86.valid.local, i64 %t.258, !dbg !12
  %t.261 = load i32, i32* %t.259, align 4, !dbg !12
  %t.262 = load i1, i1* %t.260, align 1, !dbg !12
  %t.263 = icmp eq i32 %t.261, 0, !dbg !12
  %t.264 = xor i1 %t.232, true, !dbg !12
  %t.267 = and i1 %t.262, %t.253, !dbg !12
  %t.268 = and i1 %t.267, %t.263, !dbg !12
  %t.269 = and i1 %t.268, %t.264, !dbg !12
  br i1 %t.269, label %raise.element.265, label %raise.skip.266, !dbg !12
raise.element.265:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !12
  %t.270 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !12
  store i16 9, i16* %t.270, !dbg !12
  %t.271 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !12
  store i16 0, i16* %t.271, !dbg !12
  %t.272 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !12
  store i8 1, i8* %t.272, !dbg !12
  %t.273 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !12
  store i64 -1, i64* %t.273, !dbg !12
  %t.274 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.275 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !12
  %t.276 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !12
  %t.277 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !12
  %t.278 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !12
  %t.279 = mul i32 %t.275, %t.277, !dbg !12
  %t.280 = mul i32 %t.276, %t.277, !dbg !12
  %t.281 = mul i32 %t.280, %t.278, !dbg !12
  %t.282 = add i32 %t.274, %t.279, !dbg !12
  %t.283 = add i32 %t.282, %t.281, !dbg !12
  %t.284 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.285 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.286 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.287 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.288 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.289 = mul i32 %t.285, %t.287, !dbg !12
  %t.290 = mul i32 %t.286, %t.287, !dbg !12
  %t.291 = mul i32 %t.290, %t.288, !dbg !12
  %t.292 = add i32 %t.284, %t.289, !dbg !12
  %t.293 = add i32 %t.292, %t.291, !dbg !12
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.283, i32 %t.293), !dbg !12
  store i1 true, i1* %krn.masked.slot, !dbg !12
  br label %raise.skip.266, !dbg !12
raise.skip.266:
  %t.294 = load i64, i64* %krn.count.244.slot, !dbg !12
  %t.295 = add i64 %t.294, 1, !dbg !12
  store i64 %t.295, i64* %krn.count.244.slot, !dbg !12
  br label %count.head.245, !dbg !10
count.end.247:
  %t.296 = load i64, i64* %total.box0.low.slot, !dbg !13
  %t.297 = load i64, i64* %total.box0.high.slot, !dbg !13
  %t.298 = load i64, i64* %total.box1.low.slot, !dbg !13
  %t.299 = load i64, i64* %total.box1.high.slot, !dbg !13
  %t.300 = load i64, i64* %r_start.slot, !dbg !13
  %t.301 = icmp slt i64 %t.300, 0, !dbg !13
  %t.302 = sub i64 0, %t.300, !dbg !13
  %t.303 = select i1 %t.301, i64 %t.302, i64 0, !dbg !13
  %t.304 = sub i64 %x_n1, %t.300, !dbg !13
  %t.305 = icmp slt i64 64, %t.304, !dbg !13
  %t.306 = select i1 %t.305, i64 64, i64 %t.304, !dbg !13
  %t.307 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.308 = zext i32 %t.307 to i64, !dbg !13
  %t.309 = mul i64 %t.308, 64, !dbg !13
  %t.310 = icmp slt i64 %t.309, 0, !dbg !13
  %t.311 = sub i64 0, %t.309, !dbg !13
  %t.312 = select i1 %t.310, i64 %t.311, i64 0, !dbg !13
  %t.313 = sub i64 %x_n2, %t.309, !dbg !13
  %t.314 = icmp slt i64 64, %t.313, !dbg !13
  %t.315 = select i1 %t.314, i64 64, i64 %t.313, !dbg !13
  %t.316 = icmp slt i64 %t.303, %t.306, !dbg !13
  %t.317 = select i1 %t.316, i64 1, i64 0, !dbg !13
  %t.318 = icmp sgt i64 %t.296, 0, !dbg !13
  %t.319 = select i1 %t.318, i64 %t.296, i64 0, !dbg !13
  %t.320 = icmp slt i64 %t.317, %t.297, !dbg !13
  %t.321 = select i1 %t.320, i64 %t.317, i64 %t.297, !dbg !13
  %t.322 = icmp sgt i64 %t.298, %t.312, !dbg !13
  %t.323 = select i1 %t.322, i64 %t.298, i64 %t.312, !dbg !13
  %t.324 = icmp slt i64 %t.315, %t.299, !dbg !13
  %t.325 = select i1 %t.324, i64 %t.315, i64 %t.299, !dbg !13
  store i64 %t.319, i64* %total.box0.low.slot, !dbg !13
  store i64 %t.321, i64* %total.box0.high.slot, !dbg !13
  store i64 %t.323, i64* %total.box1.low.slot, !dbg !13
  store i64 %t.325, i64* %total.box1.high.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.327.slot, !dbg !13
  br label %tile.head.328, !dbg !13
tile.head.328:
  %t.331 = load i64, i64* %krn.tile.axis.327.slot, !dbg !13
  %t.332 = icmp slt i64 %t.331, 1, !dbg !13
  br i1 %t.332, label %tile.body.329, label %tile.end.330, !dbg !13
tile.body.329:
  %t.333 = load i64, i64* %krn.tile.axis.327.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.334.slot, !dbg !13
  br label %tile.head.335, !dbg !13
tile.head.335:
  %t.338 = load i64, i64* %krn.tile.axis.334.slot, !dbg !13
  %t.339 = icmp slt i64 %t.338, 64, !dbg !13
  br i1 %t.339, label %tile.body.336, label %tile.end.337, !dbg !13
tile.body.336:
  %t.340 = load i64, i64* %krn.tile.axis.334.slot, !dbg !13
  %t.341 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.342 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.343 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.344 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.345 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.346 = mul i32 %t.342, %t.344, !dbg !13
  %t.347 = mul i32 %t.343, %t.344, !dbg !13
  %t.348 = mul i32 %t.347, %t.345, !dbg !13
  %t.349 = add i32 %t.341, %t.346, !dbg !13
  %t.350 = add i32 %t.349, %t.348, !dbg !13
  %t.351 = zext i32 %t.350 to i64, !dbg !13
  %t.352 = trunc i64 %t.351 to i32, !dbg !13
  store float 0xFFF0000000000000, float* %krn.lane.acc.353.slot, !dbg !13
  %t.354 = icmp ult i64 %t.351, 64, !dbg !13
  %t.355 = select i1 %t.354, i64 %t.351, i64 0, !dbg !13
  %t.356 = load i32, i32* %b.slot, !dbg !13
  %t.357 = zext i32 %t.356 to i64, !dbg !13
  %t.358 = icmp ult i64 %t.357, %x_n0, !dbg !13
  %t.359 = load i64, i64* %r_start.slot, !dbg !13
  %t.360 = add i64 %t.359, %t.355, !dbg !13
  %t.361 = icmp ult i64 %t.360, %x_n1, !dbg !13
  %t.362 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.363 = zext i32 %t.362 to i64, !dbg !13
  %t.364 = mul i64 %t.363, 64, !dbg !13
  %t.365 = add i64 %t.364, %t.340, !dbg !13
  %t.366 = icmp ult i64 %t.365, %x_n2, !dbg !13
  %t.367 = and i1 %t.358, %t.361, !dbg !13
  %t.368 = and i1 %t.367, %t.366, !dbg !13
  %t.372 = load i1, i1* %krn.failed.slot, !dbg !13
  %t.373 = load i1, i1* %krn.masked.slot, !dbg !13
  %t.374 = or i1 %t.372, %t.373, !dbg !13
  br i1 %t.374, label %suppressed.370, label %unfailed.369, !dbg !13
unfailed.369:
  br i1 %t.368, label %tile.load.375, label %tile.miss.376, !dbg !13
tile.load.375:
  %t.378 = mul i64 %t.357, %x_s0, !dbg !13
  %t.379 = add i64 %x_off, %t.378, !dbg !13
  %t.380 = mul i64 %t.360, %x_s1, !dbg !13
  %t.381 = add i64 %t.379, %t.380, !dbg !13
  %t.382 = mul i64 %t.365, %x_s2, !dbg !13
  %t.383 = add i64 %t.381, %t.382, !dbg !13
  %t.384 = mul i64 %t.383, 4, !dbg !13
  %t.385 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.384, !dbg !13
  %t.386 = bitcast i8 addrspace(1)* %t.385 to float addrspace(1)*, !dbg !13
  %t.387 = load float, float addrspace(1)* %t.386, align 4, !dbg !13
  br label %tile.end.377, !dbg !13
tile.miss.376:
  br label %tile.end.377, !dbg !13
tile.end.377:
  %t.388 = phi float [ %t.387, %tile.load.375 ], [ 0x0000000000000000, %tile.miss.376 ], !dbg !13
  br label %joined.371, !dbg !13
suppressed.370:
  br label %joined.371, !dbg !13
joined.371:
  %t.389 = phi float [ %t.388, %tile.end.377 ], [ 0x0000000000000000, %suppressed.370 ], !dbg !13
  %t.390 = and i1 %t.368, %t.354, !dbg !13
  %t.391 = and i1 %t.390, %t.354, !dbg !13
  %t.392 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.393 = fcmp ogt float %t.392, %t.389, !dbg !13
  %t.394 = fcmp uno float %t.392, %t.392, !dbg !13
  %t.395 = or i1 %t.393, %t.394, !dbg !13
  %t.396 = select i1 %t.395, float %t.392, float %t.389, !dbg !13
  %t.397 = select i1 %t.391, float %t.396, float %t.392, !dbg !13
  store float %t.397, float* %krn.lane.acc.353.slot, !dbg !13
  %t.398 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.399 = bitcast float %t.398 to i32, !dbg !13
  %t.400 = trunc i32 16 to i16, !dbg !13
  %t.401 = call i32 @air.simd_shuffle_xor.i32(i32 %t.399, i16 %t.400), !dbg !13
  %t.402 = bitcast i32 %t.401 to float, !dbg !13
  %t.403 = fcmp ogt float %t.398, %t.402, !dbg !13
  %t.404 = fcmp uno float %t.398, %t.398, !dbg !13
  %t.405 = or i1 %t.403, %t.404, !dbg !13
  %t.406 = select i1 %t.405, float %t.398, float %t.402, !dbg !13
  store float %t.406, float* %krn.lane.acc.353.slot, !dbg !13
  %t.407 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.408 = bitcast float %t.407 to i32, !dbg !13
  %t.409 = trunc i32 8 to i16, !dbg !13
  %t.410 = call i32 @air.simd_shuffle_xor.i32(i32 %t.408, i16 %t.409), !dbg !13
  %t.411 = bitcast i32 %t.410 to float, !dbg !13
  %t.412 = fcmp ogt float %t.407, %t.411, !dbg !13
  %t.413 = fcmp uno float %t.407, %t.407, !dbg !13
  %t.414 = or i1 %t.412, %t.413, !dbg !13
  %t.415 = select i1 %t.414, float %t.407, float %t.411, !dbg !13
  store float %t.415, float* %krn.lane.acc.353.slot, !dbg !13
  %t.416 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.417 = bitcast float %t.416 to i32, !dbg !13
  %t.418 = trunc i32 4 to i16, !dbg !13
  %t.419 = call i32 @air.simd_shuffle_xor.i32(i32 %t.417, i16 %t.418), !dbg !13
  %t.420 = bitcast i32 %t.419 to float, !dbg !13
  %t.421 = fcmp ogt float %t.416, %t.420, !dbg !13
  %t.422 = fcmp uno float %t.416, %t.416, !dbg !13
  %t.423 = or i1 %t.421, %t.422, !dbg !13
  %t.424 = select i1 %t.423, float %t.416, float %t.420, !dbg !13
  store float %t.424, float* %krn.lane.acc.353.slot, !dbg !13
  %t.425 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.426 = bitcast float %t.425 to i32, !dbg !13
  %t.427 = trunc i32 2 to i16, !dbg !13
  %t.428 = call i32 @air.simd_shuffle_xor.i32(i32 %t.426, i16 %t.427), !dbg !13
  %t.429 = bitcast i32 %t.428 to float, !dbg !13
  %t.430 = fcmp ogt float %t.425, %t.429, !dbg !13
  %t.431 = fcmp uno float %t.425, %t.425, !dbg !13
  %t.432 = or i1 %t.430, %t.431, !dbg !13
  %t.433 = select i1 %t.432, float %t.425, float %t.429, !dbg !13
  store float %t.433, float* %krn.lane.acc.353.slot, !dbg !13
  %t.434 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  %t.435 = bitcast float %t.434 to i32, !dbg !13
  %t.436 = trunc i32 1 to i16, !dbg !13
  %t.437 = call i32 @air.simd_shuffle_xor.i32(i32 %t.435, i16 %t.436), !dbg !13
  %t.438 = bitcast i32 %t.437 to float, !dbg !13
  %t.439 = fcmp ogt float %t.434, %t.438, !dbg !13
  %t.440 = fcmp uno float %t.434, %t.434, !dbg !13
  %t.441 = or i1 %t.439, %t.440, !dbg !13
  %t.442 = select i1 %t.441, float %t.434, float %t.438, !dbg !13
  store float %t.442, float* %krn.lane.acc.353.slot, !dbg !13
  %t.443 = lshr i32 %t.352, 5, !dbg !13
  %t.444 = and i32 %t.352, 31, !dbg !13
  %t.445 = icmp eq i32 %t.444, 0, !dbg !13
  br i1 %t.445, label %lane.lead.446, label %lane.merged.447, !dbg !13
lane.lead.446:
  %t.448 = mul i32 %t.443, 4, !dbg !13
  %t.449 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.448, !dbg !13
  %t.450 = bitcast i8 addrspace(3)* %t.449 to float addrspace(3)*, !dbg !13
  %t.451 = load float, float* %krn.lane.acc.353.slot, !dbg !13
  store float %t.451, float addrspace(3)* %t.450, align 4, !dbg !13
  br label %lane.merged.447, !dbg !13
lane.merged.447:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.452 = mul i32 0, 4, !dbg !13
  %t.453 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.452, !dbg !13
  %t.454 = bitcast i8 addrspace(3)* %t.453 to float addrspace(3)*, !dbg !13
  %t.455 = load float, float addrspace(3)* %t.454, align 4, !dbg !13
  %t.456 = mul i32 1, 4, !dbg !13
  %t.457 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.456, !dbg !13
  %t.458 = bitcast i8 addrspace(3)* %t.457 to float addrspace(3)*, !dbg !13
  %t.459 = load float, float addrspace(3)* %t.458, align 4, !dbg !13
  %t.460 = fcmp ogt float %t.455, %t.459, !dbg !13
  %t.461 = fcmp uno float %t.455, %t.455, !dbg !13
  %t.462 = or i1 %t.460, %t.461, !dbg !13
  %t.463 = select i1 %t.462, float %t.455, float %t.459, !dbg !13
  %t.464 = mul i32 2, 4, !dbg !13
  %t.465 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.464, !dbg !13
  %t.466 = bitcast i8 addrspace(3)* %t.465 to float addrspace(3)*, !dbg !13
  %t.467 = load float, float addrspace(3)* %t.466, align 4, !dbg !13
  %t.468 = fcmp ogt float %t.463, %t.467, !dbg !13
  %t.469 = fcmp uno float %t.463, %t.463, !dbg !13
  %t.470 = or i1 %t.468, %t.469, !dbg !13
  %t.471 = select i1 %t.470, float %t.463, float %t.467, !dbg !13
  %t.472 = mul i32 3, 4, !dbg !13
  %t.473 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.472, !dbg !13
  %t.474 = bitcast i8 addrspace(3)* %t.473 to float addrspace(3)*, !dbg !13
  %t.475 = load float, float addrspace(3)* %t.474, align 4, !dbg !13
  %t.476 = fcmp ogt float %t.471, %t.475, !dbg !13
  %t.477 = fcmp uno float %t.471, %t.471, !dbg !13
  %t.478 = or i1 %t.476, %t.477, !dbg !13
  %t.479 = select i1 %t.478, float %t.471, float %t.475, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.480 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.481 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.482 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.483 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.484 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.485 = mul i32 %t.481, %t.483, !dbg !13
  %t.486 = mul i32 %t.482, %t.483, !dbg !13
  %t.487 = mul i32 %t.486, %t.484, !dbg !13
  %t.488 = add i32 %t.480, %t.485, !dbg !13
  %t.489 = add i32 %t.488, %t.487, !dbg !13
  %t.490 = zext i32 %t.489 to i64, !dbg !13
  %t.491 = trunc i64 %t.490 to i32, !dbg !13
  store i32 0, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.493 = icmp ult i64 %t.490, 64, !dbg !13
  %t.494 = select i1 %t.493, i64 %t.490, i64 0, !dbg !13
  %t.495 = load i32, i32* %b.slot, !dbg !13
  %t.496 = zext i32 %t.495 to i64, !dbg !13
  %t.497 = icmp ult i64 %t.496, %x_n0, !dbg !13
  %t.498 = load i64, i64* %r_start.slot, !dbg !13
  %t.499 = add i64 %t.498, %t.494, !dbg !13
  %t.500 = icmp ult i64 %t.499, %x_n1, !dbg !13
  %t.501 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !13
  %t.502 = zext i32 %t.501 to i64, !dbg !13
  %t.503 = mul i64 %t.502, 64, !dbg !13
  %t.504 = add i64 %t.503, %t.340, !dbg !13
  %t.505 = icmp ult i64 %t.504, %x_n2, !dbg !13
  %t.506 = and i1 %t.497, %t.500, !dbg !13
  %t.507 = and i1 %t.506, %t.505, !dbg !13
  %t.511 = load i1, i1* %krn.failed.slot, !dbg !13
  %t.512 = load i1, i1* %krn.masked.slot, !dbg !13
  %t.513 = or i1 %t.511, %t.512, !dbg !13
  br i1 %t.513, label %suppressed.509, label %unfailed.508, !dbg !13
unfailed.508:
  br i1 %t.507, label %tile.load.514, label %tile.miss.515, !dbg !13
tile.load.514:
  %t.517 = mul i64 %t.496, %x_s0, !dbg !13
  %t.518 = add i64 %x_off, %t.517, !dbg !13
  %t.519 = mul i64 %t.499, %x_s1, !dbg !13
  %t.520 = add i64 %t.518, %t.519, !dbg !13
  %t.521 = mul i64 %t.504, %x_s2, !dbg !13
  %t.522 = add i64 %t.520, %t.521, !dbg !13
  %t.523 = mul i64 %t.522, 4, !dbg !13
  %t.524 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.523, !dbg !13
  %t.525 = bitcast i8 addrspace(1)* %t.524 to float addrspace(1)*, !dbg !13
  %t.526 = load float, float addrspace(1)* %t.525, align 4, !dbg !13
  br label %tile.end.516, !dbg !13
tile.miss.515:
  br label %tile.end.516, !dbg !13
tile.end.516:
  %t.527 = phi float [ %t.526, %tile.load.514 ], [ 0x0000000000000000, %tile.miss.515 ], !dbg !13
  br label %joined.510, !dbg !13
suppressed.509:
  br label %joined.510, !dbg !13
joined.510:
  %t.528 = phi float [ %t.527, %tile.end.516 ], [ 0x0000000000000000, %suppressed.509 ], !dbg !13
  %t.529 = zext i1 %t.507 to i32, !dbg !13
  %t.530 = and i1 %t.493, %t.493, !dbg !13
  %t.531 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.532 = add i32 %t.531, %t.529, !dbg !13
  %t.533 = select i1 %t.530, i32 %t.532, i32 %t.531, !dbg !13
  store i32 %t.533, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.534 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.535 = trunc i32 16 to i16, !dbg !13
  %t.536 = call i32 @air.simd_shuffle_xor.i32(i32 %t.534, i16 %t.535), !dbg !13
  %t.537 = add i32 %t.534, %t.536, !dbg !13
  store i32 %t.537, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.538 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.539 = trunc i32 8 to i16, !dbg !13
  %t.540 = call i32 @air.simd_shuffle_xor.i32(i32 %t.538, i16 %t.539), !dbg !13
  %t.541 = add i32 %t.538, %t.540, !dbg !13
  store i32 %t.541, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.542 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.543 = trunc i32 4 to i16, !dbg !13
  %t.544 = call i32 @air.simd_shuffle_xor.i32(i32 %t.542, i16 %t.543), !dbg !13
  %t.545 = add i32 %t.542, %t.544, !dbg !13
  store i32 %t.545, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.546 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.547 = trunc i32 2 to i16, !dbg !13
  %t.548 = call i32 @air.simd_shuffle_xor.i32(i32 %t.546, i16 %t.547), !dbg !13
  %t.549 = add i32 %t.546, %t.548, !dbg !13
  store i32 %t.549, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.550 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.551 = trunc i32 1 to i16, !dbg !13
  %t.552 = call i32 @air.simd_shuffle_xor.i32(i32 %t.550, i16 %t.551), !dbg !13
  %t.553 = add i32 %t.550, %t.552, !dbg !13
  store i32 %t.553, i32* %krn.lane.acc.492.slot, !dbg !13
  %t.554 = lshr i32 %t.491, 5, !dbg !13
  %t.555 = and i32 %t.491, 31, !dbg !13
  %t.556 = icmp eq i32 %t.555, 0, !dbg !13
  br i1 %t.556, label %lane.lead.557, label %lane.merged.558, !dbg !13
lane.lead.557:
  %t.559 = mul i32 %t.554, 4, !dbg !13
  %t.560 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.559, !dbg !13
  %t.561 = bitcast i8 addrspace(3)* %t.560 to i32 addrspace(3)*, !dbg !13
  %t.562 = load i32, i32* %krn.lane.acc.492.slot, !dbg !13
  store i32 %t.562, i32 addrspace(3)* %t.561, align 4, !dbg !13
  br label %lane.merged.558, !dbg !13
lane.merged.558:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.563 = mul i32 0, 4, !dbg !13
  %t.564 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.563, !dbg !13
  %t.565 = bitcast i8 addrspace(3)* %t.564 to i32 addrspace(3)*, !dbg !13
  %t.566 = load i32, i32 addrspace(3)* %t.565, align 4, !dbg !13
  %t.567 = mul i32 1, 4, !dbg !13
  %t.568 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.567, !dbg !13
  %t.569 = bitcast i8 addrspace(3)* %t.568 to i32 addrspace(3)*, !dbg !13
  %t.570 = load i32, i32 addrspace(3)* %t.569, align 4, !dbg !13
  %t.571 = add i32 %t.566, %t.570, !dbg !13
  %t.572 = mul i32 2, 4, !dbg !13
  %t.573 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.572, !dbg !13
  %t.574 = bitcast i8 addrspace(3)* %t.573 to i32 addrspace(3)*, !dbg !13
  %t.575 = load i32, i32 addrspace(3)* %t.574, align 4, !dbg !13
  %t.576 = add i32 %t.571, %t.575, !dbg !13
  %t.577 = mul i32 3, 4, !dbg !13
  %t.578 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.577, !dbg !13
  %t.579 = bitcast i8 addrspace(3)* %t.578 to i32 addrspace(3)*, !dbg !13
  %t.580 = load i32, i32 addrspace(3)* %t.579, align 4, !dbg !13
  %t.581 = add i32 %t.576, %t.580, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.582 = icmp ne i32 %t.581, 0, !dbg !13
  %t.583 = mul i64 %t.333, 64, !dbg !13
  %t.584 = add i64 %t.583, %t.340, !dbg !13
  %t.585 = getelementptr float, float* %krn.table.326.local, i64 %t.584, !dbg !13
  store float %t.479, float* %t.585, align 4, !dbg !13
  %t.586 = getelementptr i1, i1* %krn.table.326.valid.local, i64 %t.584, !dbg !13
  store i1 %t.582, i1* %t.586, align 1, !dbg !13
  %t.587 = load i64, i64* %krn.tile.axis.334.slot, !dbg !13
  %t.588 = add i64 %t.587, 1, !dbg !13
  store i64 %t.588, i64* %krn.tile.axis.334.slot, !dbg !13
  br label %tile.head.335, !dbg !10
tile.end.337:
  %t.589 = load i64, i64* %krn.tile.axis.327.slot, !dbg !13
  %t.590 = add i64 %t.589, 1, !dbg !13
  store i64 %t.590, i64* %krn.tile.axis.327.slot, !dbg !13
  br label %tile.head.328, !dbg !10
tile.end.330:
  %t.591 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.592 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.593 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.594 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.595 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.596 = mul i32 %t.592, %t.594, !dbg !13
  %t.597 = mul i32 %t.593, %t.594, !dbg !13
  %t.598 = mul i32 %t.597, %t.595, !dbg !13
  %t.599 = add i32 %t.591, %t.596, !dbg !13
  %t.600 = add i32 %t.599, %t.598, !dbg !13
  %t.601 = zext i32 %t.600 to i64, !dbg !13
  store i64 0, i64* %krn.count.602.slot, !dbg !13
  br label %count.head.603, !dbg !13
count.head.603:
  %t.606 = load i64, i64* %krn.count.602.slot, !dbg !13
  %t.607 = icmp slt i64 %t.606, 1, !dbg !13
  br i1 %t.607, label %count.body.604, label %count.end.605, !dbg !13
count.body.604:
  %t.608 = load i64, i64* %krn.count.602.slot, !dbg !13
  %t.609 = mul i64 %t.608, 128, !dbg !13
  %t.610 = add i64 %t.601, %t.609, !dbg !13
  %t.611 = icmp ult i64 %t.610, 64, !dbg !13
  %t.612 = select i1 %t.611, i64 %t.610, i64 63, !dbg !13
  %t.613 = urem i64 %t.612, 64, !dbg !13
  %t.614 = udiv i64 %t.612, 64, !dbg !13
  %t.615 = getelementptr float, float* %total.local, i64 %t.608, !dbg !13
  %t.616 = getelementptr i1, i1* %total.valid.local, i64 %t.608, !dbg !13
  %t.617 = load float, float* %t.615, align 4, !dbg !13
  %t.618 = load i1, i1* %t.616, align 1, !dbg !13
  %t.619 = mul i64 0, 64, !dbg !13
  %t.620 = add i64 %t.619, %t.613, !dbg !13
  %t.621 = getelementptr float, float* %krn.table.326.local, i64 %t.620, !dbg !13
  %t.622 = getelementptr i1, i1* %krn.table.326.valid.local, i64 %t.620, !dbg !13
  %t.623 = load float, float* %t.621, align 4, !dbg !13
  %t.624 = load i1, i1* %t.622, align 1, !dbg !13
  %t.625 = fcmp ogt float %t.617, %t.623, !dbg !13
  %t.626 = fcmp une float %t.617, %t.617, !dbg !13
  %t.627 = or i1 %t.625, %t.626, !dbg !13
  %t.628 = select i1 %t.627, float %t.617, float %t.623, !dbg !13
  %t.629 = and i1 %t.618, %t.624, !dbg !13
  %t.630 = getelementptr float, float* %total.local, i64 %t.608, !dbg !13
  store float %t.628, float* %t.630, align 4, !dbg !13
  %t.631 = getelementptr i1, i1* %total.valid.local, i64 %t.608, !dbg !13
  store i1 %t.629, i1* %t.631, align 1, !dbg !13
  %t.632 = load i64, i64* %krn.count.602.slot, !dbg !13
  %t.633 = add i64 %t.632, 1, !dbg !13
  store i64 %t.633, i64* %krn.count.602.slot, !dbg !13
  br label %count.head.603, !dbg !10
count.end.605:
  %t.634 = load i64, i64* %krn.count.79.slot, !dbg !13
  %t.635 = add i64 %t.634, 64, !dbg !13
  store i64 %t.635, i64* %krn.count.79.slot, !dbg !13
  br label %for.head.80, !dbg !13
for.end.82:
  %t.636 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.637 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.638 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.639 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.640 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.641 = mul i32 %t.637, %t.639, !dbg !14
  %t.642 = mul i32 %t.638, %t.639, !dbg !14
  %t.643 = mul i32 %t.642, %t.640, !dbg !14
  %t.644 = add i32 %t.636, %t.641, !dbg !14
  %t.645 = add i32 %t.644, %t.643, !dbg !14
  %t.646 = zext i32 %t.645 to i64, !dbg !14
  store i64 0, i64* %krn.count.647.slot, !dbg !14
  br label %count.head.648, !dbg !14
count.head.648:
  %t.651 = load i64, i64* %krn.count.647.slot, !dbg !14
  %t.652 = icmp slt i64 %t.651, 1, !dbg !14
  br i1 %t.652, label %count.body.649, label %count.end.650, !dbg !14
count.body.649:
  %t.653 = load i64, i64* %krn.count.647.slot, !dbg !14
  %t.654 = mul i64 %t.653, 128, !dbg !14
  %t.655 = add i64 %t.646, %t.654, !dbg !14
  %t.656 = icmp ult i64 %t.655, 64, !dbg !14
  %t.657 = select i1 %t.656, i64 %t.655, i64 63, !dbg !14
  %t.658 = urem i64 %t.657, 64, !dbg !14
  %t.659 = udiv i64 %t.657, 64, !dbg !14
  %t.660 = getelementptr float, float* %total.local, i64 %t.653, !dbg !14
  %t.661 = getelementptr i1, i1* %total.valid.local, i64 %t.653, !dbg !14
  %t.662 = load float, float* %t.660, align 4, !dbg !14
  %t.663 = load i1, i1* %t.661, align 1, !dbg !14
  %t.664 = load i32, i32* %b.slot, !dbg !14
  %t.665 = zext i32 %t.664 to i64, !dbg !14
  %t.666 = icmp ult i64 %t.665, %peak_n0, !dbg !14
  %t.667 = add i64 0, %t.659, !dbg !14
  %t.668 = icmp ult i64 %t.667, %peak_n1, !dbg !14
  %t.669 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !14
  %t.670 = zext i32 %t.669 to i64, !dbg !14
  %t.671 = mul i64 %t.670, 64, !dbg !14
  %t.672 = add i64 %t.671, %t.658, !dbg !14
  %t.673 = icmp ult i64 %t.672, %peak_n2, !dbg !14
  %t.674 = and i1 %t.663, %t.656, !dbg !14
  %t.675 = and i1 %t.674, %t.666, !dbg !14
  %t.676 = and i1 %t.675, %t.668, !dbg !14
  %t.677 = and i1 %t.676, %t.673, !dbg !14
  br i1 %t.677, label %guard.taken.678, label %guard.skip.679, !dbg !14
guard.taken.678:
  %t.682 = load i1, i1* %krn.failed.slot, !dbg !14
  %t.683 = load i1, i1* %krn.masked.slot, !dbg !14
  %t.684 = or i1 %t.682, %t.683, !dbg !14
  br i1 %t.684, label %suppressed.681, label %unfailed.680, !dbg !14
unfailed.680:
  %t.685 = mul i64 %t.665, %peak_s0, !dbg !14
  %t.686 = add i64 %peak_off, %t.685, !dbg !14
  %t.687 = mul i64 %t.667, %peak_s1, !dbg !14
  %t.688 = add i64 %t.686, %t.687, !dbg !14
  %t.689 = mul i64 %t.672, %peak_s2, !dbg !14
  %t.690 = add i64 %t.688, %t.689, !dbg !14
  %t.691 = mul i64 %t.690, 4, !dbg !14
  %t.692 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.691, !dbg !14
  %t.693 = bitcast i8 addrspace(1)* %t.692 to float addrspace(1)*, !dbg !14
  store float %t.662, float addrspace(1)* %t.693, align 4, !dbg !14
  br label %suppressed.681, !dbg !14
suppressed.681:
  br label %guard.skip.679, !dbg !14
guard.skip.679:
  %t.694 = load i64, i64* %krn.count.647.slot, !dbg !14
  %t.695 = add i64 %t.694, 1, !dbg !14
  store i64 %t.695, i64* %krn.count.647.slot, !dbg !14
  br label %count.head.648, !dbg !10
count.end.650:
  br label %return, !dbg !6
return:
  %t.698 = load i1, i1* %krn.failed.slot, !dbg !6
  br i1 %t.698, label %report.696, label %done.697, !dbg !6
report.696:
  %t.699 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !6
  %t.700 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !6
  %t.701 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !6
  %t.702 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !6
  %t.703 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !6
  %t.704 = mul i32 %t.700, %t.702, !dbg !6
  %t.705 = mul i32 %t.701, %t.702, !dbg !6
  %t.706 = mul i32 %t.705, %t.703, !dbg !6
  %t.707 = add i32 %t.699, %t.704, !dbg !6
  %t.708 = add i32 %t.707, %t.706, !dbg !6
  %t.709 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !6
  %t.710 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !6
  %t.711 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !6
  %t.712 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !6
  %t.713 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !6
  %t.714 = mul i32 %t.710, %t.712, !dbg !6
  %t.715 = mul i32 %t.711, %t.712, !dbg !6
  %t.716 = mul i32 %t.715, %t.713, !dbg !6
  %t.717 = add i32 %t.709, %t.714, !dbg !6
  %t.718 = add i32 %t.717, %t.716, !dbg !6
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.708, i32 %t.718), !dbg !6
  br label %done.697, !dbg !6
done.697:
  ret void, !dbg !6
}
!air.kernel = !{!25}
!air.version = !{!26}
!air.language_version = !{!27}
!air.compile_options = !{!28, !29}
!llvm.module.flags = !{!30, !31, !32, !33, !34, !35, !36}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "peak_middle", scope: !1, file: !1, line: 24, type: !4, scopeLine: 24, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 24, column: 1, scope: !5)
!7 = !DILocation(line: 25, column: 15, scope: !5)
!8 = !DILocation(line: 25, column: 5, scope: !5)
!9 = !DILocation(line: 26, column: 5, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !DILocation(line: 27, column: 5, scope: !5)
!12 = !DILocation(line: 28, column: 62, scope: !5)
!13 = !DILocation(line: 28, column: 9, scope: !5)
!14 = !DILocation(line: 29, column: 5, scope: !5)
!15 = !{}
!16 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!17 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!18 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!19 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!20 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!21 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!22 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!23 = !{i32 7, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!24 = !{!16, !17, !18, !19, !20, !21, !22, !23}
!25 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @peak_middle, !15, !24}
!26 = !{i32 2, i32 9, i32 0}
!27 = !{!"Metal", i32 4, i32 1, i32 0}
!28 = !{!"air.compile.denorms_disable"}
!29 = !{!"air.compile.fast_math_disable"}
!30 = !{i32 1, !"wchar_size", i32 4}
!31 = !{i32 7, !"air.max_device_buffers", i32 31}
!32 = !{i32 7, !"air.max_constant_buffers", i32 31}
!33 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!34 = !{i32 7, !"air.max_textures", i32 128}
!35 = !{i32 7, !"air.max_read_write_textures", i32 8}
!36 = !{i32 7, !"air.max_samplers", i32 16}
