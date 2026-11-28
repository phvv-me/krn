; krn 0.0.1, kernel softmax_rows-af4c36aa, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
@krn.stage.830 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.830.valid = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1647 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1647.valid = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1698 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1698.valid = internal addrspace(3) global [64 x i8] undef, align 16
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)
declare float @air.exp.f32(float)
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

define void @softmax_rows(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(1)* %krn.err, i8 addrspace(2)* %krn.block, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid) !dbg !5 {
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
  %krn.record.slot = alloca %krn.record, !dbg !6
  %krn.failed.slot = alloca i1, !dbg !6
  %krn.masked.slot = alloca i1, !dbg !6
  %m.box0.low.slot = alloca i64, !dbg !6
  %m.box0.high.slot = alloca i64, !dbg !6
  %m.box1.low.slot = alloca i64, !dbg !6
  %m.box1.high.slot = alloca i64, !dbg !6
  %krn.count.12.slot = alloca i64, !dbg !6
  %s.box0.low.slot = alloca i64, !dbg !6
  %s.box0.high.slot = alloca i64, !dbg !6
  %s.box1.low.slot = alloca i64, !dbg !6
  %s.box1.high.slot = alloca i64, !dbg !6
  %krn.count.41.slot = alloca i64, !dbg !6
  %cs_start.slot = alloca i64, !dbg !6
  %krn.count.58.slot = alloca i64, !dbg !6
  %v.box0.low.slot = alloca i64, !dbg !6
  %v.box0.high.slot = alloca i64, !dbg !6
  %v.box1.low.slot = alloca i64, !dbg !6
  %v.box1.high.slot = alloca i64, !dbg !6
  %krn.count.92.slot = alloca i64, !dbg !6
  %krn.tile.axis.138.slot = alloca i64, !dbg !6
  %krn.tile.axis.145.slot = alloca i64, !dbg !6
  %krn.lane.acc.165.slot = alloca i32, !dbg !6
  %krn.count.314.slot = alloca i64, !dbg !6
  %m_new.box0.low.slot = alloca i64, !dbg !6
  %m_new.box0.high.slot = alloca i64, !dbg !6
  %m_new.box1.low.slot = alloca i64, !dbg !6
  %m_new.box1.high.slot = alloca i64, !dbg !6
  %krn.tile.axis.385.slot = alloca i64, !dbg !6
  %krn.tile.axis.392.slot = alloca i64, !dbg !6
  %krn.lane.acc.412.slot = alloca float, !dbg !6
  %krn.lane.acc.602.slot = alloca i32, !dbg !6
  %krn.count.742.slot = alloca i64, !dbg !6
  %krn.count.842.slot = alloca i64, !dbg !6
  %krn.tile.axis.882.slot = alloca i64, !dbg !6
  %krn.tile.axis.889.slot = alloca i64, !dbg !6
  %krn.lane.acc.909.slot = alloca float, !dbg !6
  %krn.lane.acc.1235.slot = alloca i32, !dbg !6
  %krn.count.1560.slot = alloca i64, !dbg !6
  %krn.count.1617.slot = alloca i64, !dbg !6
  %cs_start_2.slot = alloca i64, !dbg !6
  %krn.count.1640.slot = alloca i64, !dbg !6
  %krn.count.1659.slot = alloca i64, !dbg !6
  %krn.count.1710.slot = alloca i64, !dbg !6
  %krn.count.1760.slot = alloca i64, !dbg !6
  %m.slot = alloca [1 x float], !dbg !6
  %m.valid.slot = alloca [1 x i1], !dbg !6
  %s.slot = alloca [1 x float], !dbg !6
  %s.valid.slot = alloca [1 x i1], !dbg !6
  %v.slot = alloca [32 x float], !dbg !6
  %v.valid.slot = alloca [32 x i1], !dbg !6
  %krn.table.137.slot = alloca [4 x i32], !dbg !6
  %krn.table.137.valid.slot = alloca [4 x i1], !dbg !6
  %m_new.slot = alloca [1 x float], !dbg !6
  %m_new.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.384.slot = alloca [4 x float], !dbg !6
  %krn.table.384.valid.slot = alloca [4 x i1], !dbg !6
  %krn.table.881.slot = alloca [4 x float], !dbg !6
  %krn.table.881.valid.slot = alloca [4 x i1], !dbg !6
  %m.local = bitcast [1 x float]* %m.slot to float*, !dbg !6
  %m.valid.local = bitcast [1 x i1]* %m.valid.slot to i1*, !dbg !6
  %s.local = bitcast [1 x float]* %s.slot to float*, !dbg !6
  %s.valid.local = bitcast [1 x i1]* %s.valid.slot to i1*, !dbg !6
  %v.local = bitcast [32 x float]* %v.slot to float*, !dbg !6
  %v.valid.local = bitcast [32 x i1]* %v.valid.slot to i1*, !dbg !6
  %krn.table.137.local = bitcast [4 x i32]* %krn.table.137.slot to i32*, !dbg !6
  %krn.table.137.valid.local = bitcast [4 x i1]* %krn.table.137.valid.slot to i1*, !dbg !6
  %m_new.local = bitcast [1 x float]* %m_new.slot to float*, !dbg !6
  %m_new.valid.local = bitcast [1 x i1]* %m_new.valid.slot to i1*, !dbg !6
  %krn.table.384.local = bitcast [4 x float]* %krn.table.384.slot to float*, !dbg !6
  %krn.table.384.valid.local = bitcast [4 x i1]* %krn.table.384.valid.slot to i1*, !dbg !6
  %krn.table.881.local = bitcast [4 x float]* %krn.table.881.slot to float*, !dbg !6
  %krn.table.881.valid.local = bitcast [4 x i1]* %krn.table.881.valid.slot to i1*, !dbg !6
  store i1 false, i1* %krn.failed.slot, !dbg !6
  store i1 false, i1* %krn.masked.slot, !dbg !6
  store i64 0, i64* %m.box0.low.slot, !dbg !7
  store i64 4, i64* %m.box0.high.slot, !dbg !7
  store i64 0, i64* %m.box1.low.slot, !dbg !7
  store i64 1, i64* %m.box1.high.slot, !dbg !7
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
  %t.21 = icmp ult i64 %t.20, 4, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 3, !dbg !7
  %t.23 = urem i64 %t.22, 1, !dbg !7
  %t.24 = udiv i64 %t.22, 1, !dbg !7
  %t.25 = fadd float 0x0000000000000000, 0xFFF0000000000000, !dbg !7
  %t.26 = getelementptr float, float* %m.local, i64 %t.18, !dbg !7
  store float %t.25, float* %t.26, align 4, !dbg !7
  %t.27 = getelementptr i1, i1* %m.valid.local, i64 %t.18, !dbg !7
  store i1 true, i1* %t.27, align 1, !dbg !7
  %t.28 = load i64, i64* %krn.count.12.slot, !dbg !7
  %t.29 = add i64 %t.28, 1, !dbg !7
  store i64 %t.29, i64* %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !8
count.end.15:
  store i64 0, i64* %s.box0.low.slot, !dbg !9
  store i64 4, i64* %s.box0.high.slot, !dbg !9
  store i64 0, i64* %s.box1.low.slot, !dbg !9
  store i64 1, i64* %s.box1.high.slot, !dbg !9
  %t.30 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !9
  %t.31 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !9
  %t.32 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !9
  %t.33 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !9
  %t.34 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !9
  %t.35 = mul i32 %t.31, %t.33, !dbg !9
  %t.36 = mul i32 %t.32, %t.33, !dbg !9
  %t.37 = mul i32 %t.36, %t.34, !dbg !9
  %t.38 = add i32 %t.30, %t.35, !dbg !9
  %t.39 = add i32 %t.38, %t.37, !dbg !9
  %t.40 = zext i32 %t.39 to i64, !dbg !9
  store i64 0, i64* %krn.count.41.slot, !dbg !9
  br label %count.head.42, !dbg !9
count.head.42:
  %t.45 = load i64, i64* %krn.count.41.slot, !dbg !9
  %t.46 = icmp slt i64 %t.45, 1, !dbg !9
  br i1 %t.46, label %count.body.43, label %count.end.44, !dbg !9
count.body.43:
  %t.47 = load i64, i64* %krn.count.41.slot, !dbg !9
  %t.48 = mul i64 %t.47, 128, !dbg !9
  %t.49 = add i64 %t.40, %t.48, !dbg !9
  %t.50 = icmp ult i64 %t.49, 4, !dbg !9
  %t.51 = select i1 %t.50, i64 %t.49, i64 3, !dbg !9
  %t.52 = urem i64 %t.51, 1, !dbg !9
  %t.53 = udiv i64 %t.51, 1, !dbg !9
  %t.54 = getelementptr float, float* %s.local, i64 %t.47, !dbg !9
  store float 0x0000000000000000, float* %t.54, align 4, !dbg !9
  %t.55 = getelementptr i1, i1* %s.valid.local, i64 %t.47, !dbg !9
  store i1 true, i1* %t.55, align 1, !dbg !9
  %t.56 = load i64, i64* %krn.count.41.slot, !dbg !9
  %t.57 = add i64 %t.56, 1, !dbg !9
  store i64 %t.57, i64* %krn.count.41.slot, !dbg !9
  br label %count.head.42, !dbg !8
count.end.44:
  store i64 0, i64* %krn.count.58.slot, !dbg !10
  br label %for.head.59, !dbg !10
for.head.59:
  %t.62 = load i64, i64* %krn.count.58.slot, !dbg !10
  %t.63 = icmp slt i64 %t.62, %x_n1, !dbg !10
  br i1 %t.63, label %for.body.60, label %for.end.61, !dbg !10
for.body.60:
  %t.64 = load i64, i64* %krn.count.58.slot, !dbg !10
  store i64 %t.64, i64* %cs_start.slot, !dbg !10
  %t.65 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.66 = zext i32 %t.65 to i64, !dbg !11
  %t.67 = mul i64 %t.66, 4, !dbg !11
  %t.68 = icmp slt i64 %t.67, 0, !dbg !11
  %t.69 = sub i64 0, %t.67, !dbg !11
  %t.70 = select i1 %t.68, i64 %t.69, i64 0, !dbg !11
  %t.71 = sub i64 %x_n0, %t.67, !dbg !11
  %t.72 = icmp slt i64 4, %t.71, !dbg !11
  %t.73 = select i1 %t.72, i64 4, i64 %t.71, !dbg !11
  %t.74 = load i64, i64* %cs_start.slot, !dbg !11
  %t.75 = icmp slt i64 %t.74, 0, !dbg !11
  %t.76 = sub i64 0, %t.74, !dbg !11
  %t.77 = select i1 %t.75, i64 %t.76, i64 0, !dbg !11
  %t.78 = sub i64 %x_n1, %t.74, !dbg !11
  %t.79 = icmp slt i64 1024, %t.78, !dbg !11
  %t.80 = select i1 %t.79, i64 1024, i64 %t.78, !dbg !11
  store i64 %t.70, i64* %v.box0.low.slot, !dbg !11
  store i64 %t.73, i64* %v.box0.high.slot, !dbg !11
  store i64 %t.77, i64* %v.box1.low.slot, !dbg !11
  store i64 %t.80, i64* %v.box1.high.slot, !dbg !11
  %t.81 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !11
  %t.82 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !11
  %t.83 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !11
  %t.84 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !11
  %t.85 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !11
  %t.86 = mul i32 %t.82, %t.84, !dbg !11
  %t.87 = mul i32 %t.83, %t.84, !dbg !11
  %t.88 = mul i32 %t.87, %t.85, !dbg !11
  %t.89 = add i32 %t.81, %t.86, !dbg !11
  %t.90 = add i32 %t.89, %t.88, !dbg !11
  %t.91 = zext i32 %t.90 to i64, !dbg !11
  store i64 0, i64* %krn.count.92.slot, !dbg !11
  br label %count.head.93, !dbg !11
count.head.93:
  %t.96 = load i64, i64* %krn.count.92.slot, !dbg !11
  %t.97 = icmp slt i64 %t.96, 32, !dbg !11
  br i1 %t.97, label %count.body.94, label %count.end.95, !dbg !11
count.body.94:
  %t.98 = load i64, i64* %krn.count.92.slot, !dbg !11
  %t.99 = mul i64 %t.98, 128, !dbg !11
  %t.100 = add i64 %t.91, %t.99, !dbg !11
  %t.101 = icmp ult i64 %t.100, 4096, !dbg !11
  %t.102 = select i1 %t.101, i64 %t.100, i64 4095, !dbg !11
  %t.103 = urem i64 %t.102, 1024, !dbg !11
  %t.104 = udiv i64 %t.102, 1024, !dbg !11
  %t.105 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !11
  %t.106 = zext i32 %t.105 to i64, !dbg !11
  %t.107 = mul i64 %t.106, 4, !dbg !11
  %t.108 = add i64 %t.107, %t.104, !dbg !11
  %t.109 = icmp ult i64 %t.108, %x_n0, !dbg !11
  %t.110 = load i64, i64* %cs_start.slot, !dbg !11
  %t.111 = add i64 %t.110, %t.103, !dbg !11
  %t.112 = icmp ult i64 %t.111, %x_n1, !dbg !11
  %t.113 = and i1 %t.109, %t.112, !dbg !11
  %t.117 = load i1, i1* %krn.failed.slot, !dbg !11
  %t.118 = load i1, i1* %krn.masked.slot, !dbg !11
  %t.119 = or i1 %t.117, %t.118, !dbg !11
  br i1 %t.119, label %suppressed.115, label %unfailed.114, !dbg !11
unfailed.114:
  br i1 %t.113, label %tile.load.120, label %tile.miss.121, !dbg !11
tile.load.120:
  %t.123 = mul i64 %t.108, %x_s0, !dbg !11
  %t.124 = add i64 %x_off, %t.123, !dbg !11
  %t.125 = mul i64 %t.111, %x_s1, !dbg !11
  %t.126 = add i64 %t.124, %t.125, !dbg !11
  %t.127 = mul i64 %t.126, 4, !dbg !11
  %t.128 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.127, !dbg !11
  %t.129 = bitcast i8 addrspace(1)* %t.128 to float addrspace(1)*, !dbg !11
  %t.130 = load float, float addrspace(1)* %t.129, align 4, !dbg !11
  br label %tile.end.122, !dbg !11
tile.miss.121:
  br label %tile.end.122, !dbg !11
tile.end.122:
  %t.131 = phi float [ %t.130, %tile.load.120 ], [ 0x0000000000000000, %tile.miss.121 ], !dbg !11
  br label %joined.116, !dbg !11
suppressed.115:
  br label %joined.116, !dbg !11
joined.116:
  %t.132 = phi float [ %t.131, %tile.end.122 ], [ 0x0000000000000000, %suppressed.115 ], !dbg !11
  %t.133 = getelementptr float, float* %v.local, i64 %t.98, !dbg !11
  store float %t.132, float* %t.133, align 4, !dbg !11
  %t.134 = getelementptr i1, i1* %v.valid.local, i64 %t.98, !dbg !11
  store i1 %t.113, i1* %t.134, align 1, !dbg !11
  %t.135 = load i64, i64* %krn.count.92.slot, !dbg !11
  %t.136 = add i64 %t.135, 1, !dbg !11
  store i64 %t.136, i64* %krn.count.92.slot, !dbg !11
  br label %count.head.93, !dbg !8
count.end.95:
  store i64 0, i64* %krn.tile.axis.138.slot, !dbg !12
  br label %tile.head.139, !dbg !12
tile.head.139:
  %t.142 = load i64, i64* %krn.tile.axis.138.slot, !dbg !12
  %t.143 = icmp slt i64 %t.142, 4, !dbg !12
  br i1 %t.143, label %tile.body.140, label %tile.end.141, !dbg !12
tile.body.140:
  %t.144 = load i64, i64* %krn.tile.axis.138.slot, !dbg !12
  store i64 0, i64* %krn.tile.axis.145.slot, !dbg !12
  br label %tile.head.146, !dbg !12
tile.head.146:
  %t.149 = load i64, i64* %krn.tile.axis.145.slot, !dbg !12
  %t.150 = icmp slt i64 %t.149, 1, !dbg !12
  br i1 %t.150, label %tile.body.147, label %tile.end.148, !dbg !12
tile.body.147:
  %t.151 = load i64, i64* %krn.tile.axis.145.slot, !dbg !12
  %t.152 = mul i64 %t.144, 8, !dbg !12
  %t.153 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.154 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.155 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.156 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.157 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.158 = mul i32 %t.154, %t.156, !dbg !12
  %t.159 = mul i32 %t.155, %t.156, !dbg !12
  %t.160 = mul i32 %t.159, %t.157, !dbg !12
  %t.161 = add i32 %t.153, %t.158, !dbg !12
  %t.162 = add i32 %t.161, %t.160, !dbg !12
  %t.163 = zext i32 %t.162 to i64, !dbg !12
  %t.164 = trunc i64 %t.163 to i32, !dbg !12
  store i32 0, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.166 = add i64 %t.152, 0, !dbg !12
  %t.167 = getelementptr float, float* %v.local, i64 %t.166, !dbg !12
  %t.168 = getelementptr i1, i1* %v.valid.local, i64 %t.166, !dbg !12
  %t.169 = load float, float* %t.167, align 4, !dbg !12
  %t.170 = load i1, i1* %t.168, align 1, !dbg !12
  %t.171 = zext i1 %t.170 to i32, !dbg !12
  %t.172 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.173 = add i32 %t.172, %t.171, !dbg !12
  store i32 %t.173, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.174 = add i64 %t.163, 128, !dbg !12
  %t.175 = add i64 %t.152, 1, !dbg !12
  %t.176 = getelementptr float, float* %v.local, i64 %t.175, !dbg !12
  %t.177 = getelementptr i1, i1* %v.valid.local, i64 %t.175, !dbg !12
  %t.178 = load float, float* %t.176, align 4, !dbg !12
  %t.179 = load i1, i1* %t.177, align 1, !dbg !12
  %t.180 = zext i1 %t.179 to i32, !dbg !12
  %t.181 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.182 = add i32 %t.181, %t.180, !dbg !12
  store i32 %t.182, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.183 = add i64 %t.163, 256, !dbg !12
  %t.184 = add i64 %t.152, 2, !dbg !12
  %t.185 = getelementptr float, float* %v.local, i64 %t.184, !dbg !12
  %t.186 = getelementptr i1, i1* %v.valid.local, i64 %t.184, !dbg !12
  %t.187 = load float, float* %t.185, align 4, !dbg !12
  %t.188 = load i1, i1* %t.186, align 1, !dbg !12
  %t.189 = zext i1 %t.188 to i32, !dbg !12
  %t.190 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.191 = add i32 %t.190, %t.189, !dbg !12
  store i32 %t.191, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.192 = add i64 %t.163, 384, !dbg !12
  %t.193 = add i64 %t.152, 3, !dbg !12
  %t.194 = getelementptr float, float* %v.local, i64 %t.193, !dbg !12
  %t.195 = getelementptr i1, i1* %v.valid.local, i64 %t.193, !dbg !12
  %t.196 = load float, float* %t.194, align 4, !dbg !12
  %t.197 = load i1, i1* %t.195, align 1, !dbg !12
  %t.198 = zext i1 %t.197 to i32, !dbg !12
  %t.199 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.200 = add i32 %t.199, %t.198, !dbg !12
  store i32 %t.200, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.201 = add i64 %t.163, 512, !dbg !12
  %t.202 = add i64 %t.152, 4, !dbg !12
  %t.203 = getelementptr float, float* %v.local, i64 %t.202, !dbg !12
  %t.204 = getelementptr i1, i1* %v.valid.local, i64 %t.202, !dbg !12
  %t.205 = load float, float* %t.203, align 4, !dbg !12
  %t.206 = load i1, i1* %t.204, align 1, !dbg !12
  %t.207 = zext i1 %t.206 to i32, !dbg !12
  %t.208 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.209 = add i32 %t.208, %t.207, !dbg !12
  store i32 %t.209, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.210 = add i64 %t.163, 640, !dbg !12
  %t.211 = add i64 %t.152, 5, !dbg !12
  %t.212 = getelementptr float, float* %v.local, i64 %t.211, !dbg !12
  %t.213 = getelementptr i1, i1* %v.valid.local, i64 %t.211, !dbg !12
  %t.214 = load float, float* %t.212, align 4, !dbg !12
  %t.215 = load i1, i1* %t.213, align 1, !dbg !12
  %t.216 = zext i1 %t.215 to i32, !dbg !12
  %t.217 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.218 = add i32 %t.217, %t.216, !dbg !12
  store i32 %t.218, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.219 = add i64 %t.163, 768, !dbg !12
  %t.220 = add i64 %t.152, 6, !dbg !12
  %t.221 = getelementptr float, float* %v.local, i64 %t.220, !dbg !12
  %t.222 = getelementptr i1, i1* %v.valid.local, i64 %t.220, !dbg !12
  %t.223 = load float, float* %t.221, align 4, !dbg !12
  %t.224 = load i1, i1* %t.222, align 1, !dbg !12
  %t.225 = zext i1 %t.224 to i32, !dbg !12
  %t.226 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.227 = add i32 %t.226, %t.225, !dbg !12
  store i32 %t.227, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.228 = add i64 %t.163, 896, !dbg !12
  %t.229 = add i64 %t.152, 7, !dbg !12
  %t.230 = getelementptr float, float* %v.local, i64 %t.229, !dbg !12
  %t.231 = getelementptr i1, i1* %v.valid.local, i64 %t.229, !dbg !12
  %t.232 = load float, float* %t.230, align 4, !dbg !12
  %t.233 = load i1, i1* %t.231, align 1, !dbg !12
  %t.234 = zext i1 %t.233 to i32, !dbg !12
  %t.235 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.236 = add i32 %t.235, %t.234, !dbg !12
  store i32 %t.236, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.237 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.238 = trunc i32 16 to i16, !dbg !12
  %t.239 = call i32 @air.simd_shuffle_xor.i32(i32 %t.237, i16 %t.238), !dbg !12
  %t.240 = add i32 %t.237, %t.239, !dbg !12
  store i32 %t.240, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.241 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.242 = trunc i32 8 to i16, !dbg !12
  %t.243 = call i32 @air.simd_shuffle_xor.i32(i32 %t.241, i16 %t.242), !dbg !12
  %t.244 = add i32 %t.241, %t.243, !dbg !12
  store i32 %t.244, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.245 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.246 = trunc i32 4 to i16, !dbg !12
  %t.247 = call i32 @air.simd_shuffle_xor.i32(i32 %t.245, i16 %t.246), !dbg !12
  %t.248 = add i32 %t.245, %t.247, !dbg !12
  store i32 %t.248, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.249 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.250 = trunc i32 2 to i16, !dbg !12
  %t.251 = call i32 @air.simd_shuffle_xor.i32(i32 %t.249, i16 %t.250), !dbg !12
  %t.252 = add i32 %t.249, %t.251, !dbg !12
  store i32 %t.252, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.253 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.254 = trunc i32 1 to i16, !dbg !12
  %t.255 = call i32 @air.simd_shuffle_xor.i32(i32 %t.253, i16 %t.254), !dbg !12
  %t.256 = add i32 %t.253, %t.255, !dbg !12
  store i32 %t.256, i32* %krn.lane.acc.165.slot, !dbg !12
  %t.257 = lshr i32 %t.164, 5, !dbg !12
  %t.258 = and i32 %t.164, 31, !dbg !12
  %t.259 = icmp eq i32 %t.258, 0, !dbg !12
  br i1 %t.259, label %lane.lead.260, label %lane.merged.261, !dbg !12
lane.lead.260:
  %t.262 = mul i32 %t.257, 4, !dbg !12
  %t.263 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.262, !dbg !12
  %t.264 = bitcast i8 addrspace(3)* %t.263 to i32 addrspace(3)*, !dbg !12
  %t.265 = load i32, i32* %krn.lane.acc.165.slot, !dbg !12
  store i32 %t.265, i32 addrspace(3)* %t.264, align 4, !dbg !12
  br label %lane.merged.261, !dbg !12
lane.merged.261:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.266 = mul i32 0, 4, !dbg !12
  %t.267 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.266, !dbg !12
  %t.268 = bitcast i8 addrspace(3)* %t.267 to i32 addrspace(3)*, !dbg !12
  %t.269 = load i32, i32 addrspace(3)* %t.268, align 4, !dbg !12
  %t.270 = mul i32 1, 4, !dbg !12
  %t.271 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.270, !dbg !12
  %t.272 = bitcast i8 addrspace(3)* %t.271 to i32 addrspace(3)*, !dbg !12
  %t.273 = load i32, i32 addrspace(3)* %t.272, align 4, !dbg !12
  %t.274 = add i32 %t.269, %t.273, !dbg !12
  %t.275 = mul i32 2, 4, !dbg !12
  %t.276 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.275, !dbg !12
  %t.277 = bitcast i8 addrspace(3)* %t.276 to i32 addrspace(3)*, !dbg !12
  %t.278 = load i32, i32 addrspace(3)* %t.277, align 4, !dbg !12
  %t.279 = add i32 %t.274, %t.278, !dbg !12
  %t.280 = mul i32 3, 4, !dbg !12
  %t.281 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.280, !dbg !12
  %t.282 = bitcast i8 addrspace(3)* %t.281 to i32 addrspace(3)*, !dbg !12
  %t.283 = load i32, i32 addrspace(3)* %t.282, align 4, !dbg !12
  %t.284 = add i32 %t.279, %t.283, !dbg !12
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !12
  %t.285 = load i64, i64* %v.box0.low.slot, !dbg !12
  %t.286 = load i64, i64* %v.box0.high.slot, !dbg !12
  %t.287 = load i64, i64* %v.box1.low.slot, !dbg !12
  %t.288 = load i64, i64* %v.box1.high.slot, !dbg !12
  %t.289 = icmp sle i64 %t.285, %t.144, !dbg !12
  %t.290 = icmp slt i64 %t.144, %t.286, !dbg !12
  %t.291 = and i1 %t.289, %t.290, !dbg !12
  %t.292 = mul i64 %t.144, 1, !dbg !12
  %t.293 = add i64 %t.292, %t.151, !dbg !12
  %t.294 = getelementptr i32, i32* %krn.table.137.local, i64 %t.293, !dbg !12
  store i32 %t.284, i32* %t.294, align 4, !dbg !12
  %t.295 = getelementptr i1, i1* %krn.table.137.valid.local, i64 %t.293, !dbg !12
  store i1 %t.291, i1* %t.295, align 1, !dbg !12
  %t.296 = load i64, i64* %krn.tile.axis.145.slot, !dbg !12
  %t.297 = add i64 %t.296, 1, !dbg !12
  store i64 %t.297, i64* %krn.tile.axis.145.slot, !dbg !12
  br label %tile.head.146, !dbg !8
tile.end.148:
  %t.298 = load i64, i64* %krn.tile.axis.138.slot, !dbg !12
  %t.299 = add i64 %t.298, 1, !dbg !12
  store i64 %t.299, i64* %krn.tile.axis.138.slot, !dbg !12
  br label %tile.head.139, !dbg !8
tile.end.141:
  %t.300 = load i1, i1* %krn.failed.slot, !dbg !12
  %t.301 = load i1, i1* %krn.masked.slot, !dbg !12
  %t.302 = or i1 %t.300, %t.301, !dbg !12
  %t.303 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.304 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.305 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.306 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.307 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.308 = mul i32 %t.304, %t.306, !dbg !12
  %t.309 = mul i32 %t.305, %t.306, !dbg !12
  %t.310 = mul i32 %t.309, %t.307, !dbg !12
  %t.311 = add i32 %t.303, %t.308, !dbg !12
  %t.312 = add i32 %t.311, %t.310, !dbg !12
  %t.313 = zext i32 %t.312 to i64, !dbg !12
  store i64 0, i64* %krn.count.314.slot, !dbg !12
  br label %count.head.315, !dbg !12
count.head.315:
  %t.318 = load i64, i64* %krn.count.314.slot, !dbg !12
  %t.319 = icmp slt i64 %t.318, 1, !dbg !12
  br i1 %t.319, label %count.body.316, label %count.end.317, !dbg !12
count.body.316:
  %t.320 = load i64, i64* %krn.count.314.slot, !dbg !12
  %t.321 = mul i64 %t.320, 128, !dbg !12
  %t.322 = add i64 %t.313, %t.321, !dbg !12
  %t.323 = icmp ult i64 %t.322, 4, !dbg !12
  %t.324 = select i1 %t.323, i64 %t.322, i64 3, !dbg !12
  %t.325 = urem i64 %t.324, 1, !dbg !12
  %t.326 = udiv i64 %t.324, 1, !dbg !12
  %t.327 = mul i64 %t.326, 1, !dbg !12
  %t.328 = add i64 %t.327, 0, !dbg !12
  %t.329 = getelementptr i32, i32* %krn.table.137.local, i64 %t.328, !dbg !12
  %t.330 = getelementptr i1, i1* %krn.table.137.valid.local, i64 %t.328, !dbg !12
  %t.331 = load i32, i32* %t.329, align 4, !dbg !12
  %t.332 = load i1, i1* %t.330, align 1, !dbg !12
  %t.333 = icmp eq i32 %t.331, 0, !dbg !12
  %t.334 = xor i1 %t.302, true, !dbg !12
  %t.337 = and i1 %t.332, %t.323, !dbg !12
  %t.338 = and i1 %t.337, %t.333, !dbg !12
  %t.339 = and i1 %t.338, %t.334, !dbg !12
  br i1 %t.339, label %raise.element.335, label %raise.skip.336, !dbg !12
raise.element.335:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !12
  %t.340 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !12
  store i16 9, i16* %t.340, !dbg !12
  %t.341 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !12
  store i16 0, i16* %t.341, !dbg !12
  %t.342 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !12
  store i8 1, i8* %t.342, !dbg !12
  %t.343 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !12
  store i64 -1, i64* %t.343, !dbg !12
  %t.344 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !12
  %t.345 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !12
  %t.346 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !12
  %t.347 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !12
  %t.348 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !12
  %t.349 = mul i32 %t.345, %t.347, !dbg !12
  %t.350 = mul i32 %t.346, %t.347, !dbg !12
  %t.351 = mul i32 %t.350, %t.348, !dbg !12
  %t.352 = add i32 %t.344, %t.349, !dbg !12
  %t.353 = add i32 %t.352, %t.351, !dbg !12
  %t.354 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !12
  %t.355 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !12
  %t.356 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !12
  %t.357 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !12
  %t.358 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !12
  %t.359 = mul i32 %t.355, %t.357, !dbg !12
  %t.360 = mul i32 %t.356, %t.357, !dbg !12
  %t.361 = mul i32 %t.360, %t.358, !dbg !12
  %t.362 = add i32 %t.354, %t.359, !dbg !12
  %t.363 = add i32 %t.362, %t.361, !dbg !12
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.353, i32 %t.363), !dbg !12
  store i1 true, i1* %krn.masked.slot, !dbg !12
  br label %raise.skip.336, !dbg !12
raise.skip.336:
  %t.364 = load i64, i64* %krn.count.314.slot, !dbg !12
  %t.365 = add i64 %t.364, 1, !dbg !12
  store i64 %t.365, i64* %krn.count.314.slot, !dbg !12
  br label %count.head.315, !dbg !8
count.end.317:
  %t.366 = load i64, i64* %m.box0.low.slot, !dbg !13
  %t.367 = load i64, i64* %m.box0.high.slot, !dbg !13
  %t.368 = load i64, i64* %m.box1.low.slot, !dbg !13
  %t.369 = load i64, i64* %m.box1.high.slot, !dbg !13
  %t.370 = load i64, i64* %v.box0.low.slot, !dbg !13
  %t.371 = load i64, i64* %v.box0.high.slot, !dbg !13
  %t.372 = load i64, i64* %v.box1.low.slot, !dbg !13
  %t.373 = load i64, i64* %v.box1.high.slot, !dbg !13
  %t.374 = icmp slt i64 %t.372, %t.373, !dbg !13
  %t.375 = select i1 %t.374, i64 1, i64 0, !dbg !13
  %t.376 = icmp sgt i64 %t.366, %t.370, !dbg !13
  %t.377 = select i1 %t.376, i64 %t.366, i64 %t.370, !dbg !13
  %t.378 = icmp slt i64 %t.371, %t.367, !dbg !13
  %t.379 = select i1 %t.378, i64 %t.371, i64 %t.367, !dbg !13
  %t.380 = icmp sgt i64 %t.368, 0, !dbg !13
  %t.381 = select i1 %t.380, i64 %t.368, i64 0, !dbg !13
  %t.382 = icmp slt i64 %t.375, %t.369, !dbg !13
  %t.383 = select i1 %t.382, i64 %t.375, i64 %t.369, !dbg !13
  store i64 %t.377, i64* %m_new.box0.low.slot, !dbg !13
  store i64 %t.379, i64* %m_new.box0.high.slot, !dbg !13
  store i64 %t.381, i64* %m_new.box1.low.slot, !dbg !13
  store i64 %t.383, i64* %m_new.box1.high.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.385.slot, !dbg !13
  br label %tile.head.386, !dbg !13
tile.head.386:
  %t.389 = load i64, i64* %krn.tile.axis.385.slot, !dbg !13
  %t.390 = icmp slt i64 %t.389, 4, !dbg !13
  br i1 %t.390, label %tile.body.387, label %tile.end.388, !dbg !13
tile.body.387:
  %t.391 = load i64, i64* %krn.tile.axis.385.slot, !dbg !13
  store i64 0, i64* %krn.tile.axis.392.slot, !dbg !13
  br label %tile.head.393, !dbg !13
tile.head.393:
  %t.396 = load i64, i64* %krn.tile.axis.392.slot, !dbg !13
  %t.397 = icmp slt i64 %t.396, 1, !dbg !13
  br i1 %t.397, label %tile.body.394, label %tile.end.395, !dbg !13
tile.body.394:
  %t.398 = load i64, i64* %krn.tile.axis.392.slot, !dbg !13
  %t.399 = mul i64 %t.391, 8, !dbg !13
  %t.400 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.401 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.402 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.403 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.404 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.405 = mul i32 %t.401, %t.403, !dbg !13
  %t.406 = mul i32 %t.402, %t.403, !dbg !13
  %t.407 = mul i32 %t.406, %t.404, !dbg !13
  %t.408 = add i32 %t.400, %t.405, !dbg !13
  %t.409 = add i32 %t.408, %t.407, !dbg !13
  %t.410 = zext i32 %t.409 to i64, !dbg !13
  %t.411 = trunc i64 %t.410 to i32, !dbg !13
  store float 0xFFF0000000000000, float* %krn.lane.acc.412.slot, !dbg !13
  %t.413 = add i64 %t.399, 0, !dbg !13
  %t.414 = getelementptr float, float* %v.local, i64 %t.413, !dbg !13
  %t.415 = getelementptr i1, i1* %v.valid.local, i64 %t.413, !dbg !13
  %t.416 = load float, float* %t.414, align 4, !dbg !13
  %t.417 = load i1, i1* %t.415, align 1, !dbg !13
  %t.418 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.419 = fcmp ogt float %t.418, %t.416, !dbg !13
  %t.420 = fcmp uno float %t.418, %t.418, !dbg !13
  %t.421 = or i1 %t.419, %t.420, !dbg !13
  %t.422 = select i1 %t.421, float %t.418, float %t.416, !dbg !13
  %t.423 = select i1 %t.417, float %t.422, float %t.418, !dbg !13
  store float %t.423, float* %krn.lane.acc.412.slot, !dbg !13
  %t.424 = add i64 %t.410, 128, !dbg !13
  %t.425 = add i64 %t.399, 1, !dbg !13
  %t.426 = getelementptr float, float* %v.local, i64 %t.425, !dbg !13
  %t.427 = getelementptr i1, i1* %v.valid.local, i64 %t.425, !dbg !13
  %t.428 = load float, float* %t.426, align 4, !dbg !13
  %t.429 = load i1, i1* %t.427, align 1, !dbg !13
  %t.430 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.431 = fcmp ogt float %t.430, %t.428, !dbg !13
  %t.432 = fcmp uno float %t.430, %t.430, !dbg !13
  %t.433 = or i1 %t.431, %t.432, !dbg !13
  %t.434 = select i1 %t.433, float %t.430, float %t.428, !dbg !13
  %t.435 = select i1 %t.429, float %t.434, float %t.430, !dbg !13
  store float %t.435, float* %krn.lane.acc.412.slot, !dbg !13
  %t.436 = add i64 %t.410, 256, !dbg !13
  %t.437 = add i64 %t.399, 2, !dbg !13
  %t.438 = getelementptr float, float* %v.local, i64 %t.437, !dbg !13
  %t.439 = getelementptr i1, i1* %v.valid.local, i64 %t.437, !dbg !13
  %t.440 = load float, float* %t.438, align 4, !dbg !13
  %t.441 = load i1, i1* %t.439, align 1, !dbg !13
  %t.442 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.443 = fcmp ogt float %t.442, %t.440, !dbg !13
  %t.444 = fcmp uno float %t.442, %t.442, !dbg !13
  %t.445 = or i1 %t.443, %t.444, !dbg !13
  %t.446 = select i1 %t.445, float %t.442, float %t.440, !dbg !13
  %t.447 = select i1 %t.441, float %t.446, float %t.442, !dbg !13
  store float %t.447, float* %krn.lane.acc.412.slot, !dbg !13
  %t.448 = add i64 %t.410, 384, !dbg !13
  %t.449 = add i64 %t.399, 3, !dbg !13
  %t.450 = getelementptr float, float* %v.local, i64 %t.449, !dbg !13
  %t.451 = getelementptr i1, i1* %v.valid.local, i64 %t.449, !dbg !13
  %t.452 = load float, float* %t.450, align 4, !dbg !13
  %t.453 = load i1, i1* %t.451, align 1, !dbg !13
  %t.454 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.455 = fcmp ogt float %t.454, %t.452, !dbg !13
  %t.456 = fcmp uno float %t.454, %t.454, !dbg !13
  %t.457 = or i1 %t.455, %t.456, !dbg !13
  %t.458 = select i1 %t.457, float %t.454, float %t.452, !dbg !13
  %t.459 = select i1 %t.453, float %t.458, float %t.454, !dbg !13
  store float %t.459, float* %krn.lane.acc.412.slot, !dbg !13
  %t.460 = add i64 %t.410, 512, !dbg !13
  %t.461 = add i64 %t.399, 4, !dbg !13
  %t.462 = getelementptr float, float* %v.local, i64 %t.461, !dbg !13
  %t.463 = getelementptr i1, i1* %v.valid.local, i64 %t.461, !dbg !13
  %t.464 = load float, float* %t.462, align 4, !dbg !13
  %t.465 = load i1, i1* %t.463, align 1, !dbg !13
  %t.466 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.467 = fcmp ogt float %t.466, %t.464, !dbg !13
  %t.468 = fcmp uno float %t.466, %t.466, !dbg !13
  %t.469 = or i1 %t.467, %t.468, !dbg !13
  %t.470 = select i1 %t.469, float %t.466, float %t.464, !dbg !13
  %t.471 = select i1 %t.465, float %t.470, float %t.466, !dbg !13
  store float %t.471, float* %krn.lane.acc.412.slot, !dbg !13
  %t.472 = add i64 %t.410, 640, !dbg !13
  %t.473 = add i64 %t.399, 5, !dbg !13
  %t.474 = getelementptr float, float* %v.local, i64 %t.473, !dbg !13
  %t.475 = getelementptr i1, i1* %v.valid.local, i64 %t.473, !dbg !13
  %t.476 = load float, float* %t.474, align 4, !dbg !13
  %t.477 = load i1, i1* %t.475, align 1, !dbg !13
  %t.478 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.479 = fcmp ogt float %t.478, %t.476, !dbg !13
  %t.480 = fcmp uno float %t.478, %t.478, !dbg !13
  %t.481 = or i1 %t.479, %t.480, !dbg !13
  %t.482 = select i1 %t.481, float %t.478, float %t.476, !dbg !13
  %t.483 = select i1 %t.477, float %t.482, float %t.478, !dbg !13
  store float %t.483, float* %krn.lane.acc.412.slot, !dbg !13
  %t.484 = add i64 %t.410, 768, !dbg !13
  %t.485 = add i64 %t.399, 6, !dbg !13
  %t.486 = getelementptr float, float* %v.local, i64 %t.485, !dbg !13
  %t.487 = getelementptr i1, i1* %v.valid.local, i64 %t.485, !dbg !13
  %t.488 = load float, float* %t.486, align 4, !dbg !13
  %t.489 = load i1, i1* %t.487, align 1, !dbg !13
  %t.490 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.491 = fcmp ogt float %t.490, %t.488, !dbg !13
  %t.492 = fcmp uno float %t.490, %t.490, !dbg !13
  %t.493 = or i1 %t.491, %t.492, !dbg !13
  %t.494 = select i1 %t.493, float %t.490, float %t.488, !dbg !13
  %t.495 = select i1 %t.489, float %t.494, float %t.490, !dbg !13
  store float %t.495, float* %krn.lane.acc.412.slot, !dbg !13
  %t.496 = add i64 %t.410, 896, !dbg !13
  %t.497 = add i64 %t.399, 7, !dbg !13
  %t.498 = getelementptr float, float* %v.local, i64 %t.497, !dbg !13
  %t.499 = getelementptr i1, i1* %v.valid.local, i64 %t.497, !dbg !13
  %t.500 = load float, float* %t.498, align 4, !dbg !13
  %t.501 = load i1, i1* %t.499, align 1, !dbg !13
  %t.502 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.503 = fcmp ogt float %t.502, %t.500, !dbg !13
  %t.504 = fcmp uno float %t.502, %t.502, !dbg !13
  %t.505 = or i1 %t.503, %t.504, !dbg !13
  %t.506 = select i1 %t.505, float %t.502, float %t.500, !dbg !13
  %t.507 = select i1 %t.501, float %t.506, float %t.502, !dbg !13
  store float %t.507, float* %krn.lane.acc.412.slot, !dbg !13
  %t.508 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.509 = bitcast float %t.508 to i32, !dbg !13
  %t.510 = trunc i32 16 to i16, !dbg !13
  %t.511 = call i32 @air.simd_shuffle_xor.i32(i32 %t.509, i16 %t.510), !dbg !13
  %t.512 = bitcast i32 %t.511 to float, !dbg !13
  %t.513 = fcmp ogt float %t.508, %t.512, !dbg !13
  %t.514 = fcmp uno float %t.508, %t.508, !dbg !13
  %t.515 = or i1 %t.513, %t.514, !dbg !13
  %t.516 = select i1 %t.515, float %t.508, float %t.512, !dbg !13
  store float %t.516, float* %krn.lane.acc.412.slot, !dbg !13
  %t.517 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.518 = bitcast float %t.517 to i32, !dbg !13
  %t.519 = trunc i32 8 to i16, !dbg !13
  %t.520 = call i32 @air.simd_shuffle_xor.i32(i32 %t.518, i16 %t.519), !dbg !13
  %t.521 = bitcast i32 %t.520 to float, !dbg !13
  %t.522 = fcmp ogt float %t.517, %t.521, !dbg !13
  %t.523 = fcmp uno float %t.517, %t.517, !dbg !13
  %t.524 = or i1 %t.522, %t.523, !dbg !13
  %t.525 = select i1 %t.524, float %t.517, float %t.521, !dbg !13
  store float %t.525, float* %krn.lane.acc.412.slot, !dbg !13
  %t.526 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.527 = bitcast float %t.526 to i32, !dbg !13
  %t.528 = trunc i32 4 to i16, !dbg !13
  %t.529 = call i32 @air.simd_shuffle_xor.i32(i32 %t.527, i16 %t.528), !dbg !13
  %t.530 = bitcast i32 %t.529 to float, !dbg !13
  %t.531 = fcmp ogt float %t.526, %t.530, !dbg !13
  %t.532 = fcmp uno float %t.526, %t.526, !dbg !13
  %t.533 = or i1 %t.531, %t.532, !dbg !13
  %t.534 = select i1 %t.533, float %t.526, float %t.530, !dbg !13
  store float %t.534, float* %krn.lane.acc.412.slot, !dbg !13
  %t.535 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.536 = bitcast float %t.535 to i32, !dbg !13
  %t.537 = trunc i32 2 to i16, !dbg !13
  %t.538 = call i32 @air.simd_shuffle_xor.i32(i32 %t.536, i16 %t.537), !dbg !13
  %t.539 = bitcast i32 %t.538 to float, !dbg !13
  %t.540 = fcmp ogt float %t.535, %t.539, !dbg !13
  %t.541 = fcmp uno float %t.535, %t.535, !dbg !13
  %t.542 = or i1 %t.540, %t.541, !dbg !13
  %t.543 = select i1 %t.542, float %t.535, float %t.539, !dbg !13
  store float %t.543, float* %krn.lane.acc.412.slot, !dbg !13
  %t.544 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  %t.545 = bitcast float %t.544 to i32, !dbg !13
  %t.546 = trunc i32 1 to i16, !dbg !13
  %t.547 = call i32 @air.simd_shuffle_xor.i32(i32 %t.545, i16 %t.546), !dbg !13
  %t.548 = bitcast i32 %t.547 to float, !dbg !13
  %t.549 = fcmp ogt float %t.544, %t.548, !dbg !13
  %t.550 = fcmp uno float %t.544, %t.544, !dbg !13
  %t.551 = or i1 %t.549, %t.550, !dbg !13
  %t.552 = select i1 %t.551, float %t.544, float %t.548, !dbg !13
  store float %t.552, float* %krn.lane.acc.412.slot, !dbg !13
  %t.553 = lshr i32 %t.411, 5, !dbg !13
  %t.554 = and i32 %t.411, 31, !dbg !13
  %t.555 = icmp eq i32 %t.554, 0, !dbg !13
  br i1 %t.555, label %lane.lead.556, label %lane.merged.557, !dbg !13
lane.lead.556:
  %t.558 = mul i32 %t.553, 4, !dbg !13
  %t.559 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.558, !dbg !13
  %t.560 = bitcast i8 addrspace(3)* %t.559 to float addrspace(3)*, !dbg !13
  %t.561 = load float, float* %krn.lane.acc.412.slot, !dbg !13
  store float %t.561, float addrspace(3)* %t.560, align 4, !dbg !13
  br label %lane.merged.557, !dbg !13
lane.merged.557:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.562 = mul i32 0, 4, !dbg !13
  %t.563 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.562, !dbg !13
  %t.564 = bitcast i8 addrspace(3)* %t.563 to float addrspace(3)*, !dbg !13
  %t.565 = load float, float addrspace(3)* %t.564, align 4, !dbg !13
  %t.566 = mul i32 1, 4, !dbg !13
  %t.567 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.566, !dbg !13
  %t.568 = bitcast i8 addrspace(3)* %t.567 to float addrspace(3)*, !dbg !13
  %t.569 = load float, float addrspace(3)* %t.568, align 4, !dbg !13
  %t.570 = fcmp ogt float %t.565, %t.569, !dbg !13
  %t.571 = fcmp uno float %t.565, %t.565, !dbg !13
  %t.572 = or i1 %t.570, %t.571, !dbg !13
  %t.573 = select i1 %t.572, float %t.565, float %t.569, !dbg !13
  %t.574 = mul i32 2, 4, !dbg !13
  %t.575 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.574, !dbg !13
  %t.576 = bitcast i8 addrspace(3)* %t.575 to float addrspace(3)*, !dbg !13
  %t.577 = load float, float addrspace(3)* %t.576, align 4, !dbg !13
  %t.578 = fcmp ogt float %t.573, %t.577, !dbg !13
  %t.579 = fcmp uno float %t.573, %t.573, !dbg !13
  %t.580 = or i1 %t.578, %t.579, !dbg !13
  %t.581 = select i1 %t.580, float %t.573, float %t.577, !dbg !13
  %t.582 = mul i32 3, 4, !dbg !13
  %t.583 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.582, !dbg !13
  %t.584 = bitcast i8 addrspace(3)* %t.583 to float addrspace(3)*, !dbg !13
  %t.585 = load float, float addrspace(3)* %t.584, align 4, !dbg !13
  %t.586 = fcmp ogt float %t.581, %t.585, !dbg !13
  %t.587 = fcmp uno float %t.581, %t.581, !dbg !13
  %t.588 = or i1 %t.586, %t.587, !dbg !13
  %t.589 = select i1 %t.588, float %t.581, float %t.585, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.590 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.591 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.592 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.593 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.594 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.595 = mul i32 %t.591, %t.593, !dbg !13
  %t.596 = mul i32 %t.592, %t.593, !dbg !13
  %t.597 = mul i32 %t.596, %t.594, !dbg !13
  %t.598 = add i32 %t.590, %t.595, !dbg !13
  %t.599 = add i32 %t.598, %t.597, !dbg !13
  %t.600 = zext i32 %t.599 to i64, !dbg !13
  %t.601 = trunc i64 %t.600 to i32, !dbg !13
  store i32 0, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.603 = add i64 %t.399, 0, !dbg !13
  %t.604 = getelementptr float, float* %v.local, i64 %t.603, !dbg !13
  %t.605 = getelementptr i1, i1* %v.valid.local, i64 %t.603, !dbg !13
  %t.606 = load float, float* %t.604, align 4, !dbg !13
  %t.607 = load i1, i1* %t.605, align 1, !dbg !13
  %t.608 = zext i1 %t.607 to i32, !dbg !13
  %t.609 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.610 = add i32 %t.609, %t.608, !dbg !13
  store i32 %t.610, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.611 = add i64 %t.600, 128, !dbg !13
  %t.612 = add i64 %t.399, 1, !dbg !13
  %t.613 = getelementptr float, float* %v.local, i64 %t.612, !dbg !13
  %t.614 = getelementptr i1, i1* %v.valid.local, i64 %t.612, !dbg !13
  %t.615 = load float, float* %t.613, align 4, !dbg !13
  %t.616 = load i1, i1* %t.614, align 1, !dbg !13
  %t.617 = zext i1 %t.616 to i32, !dbg !13
  %t.618 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.619 = add i32 %t.618, %t.617, !dbg !13
  store i32 %t.619, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.620 = add i64 %t.600, 256, !dbg !13
  %t.621 = add i64 %t.399, 2, !dbg !13
  %t.622 = getelementptr float, float* %v.local, i64 %t.621, !dbg !13
  %t.623 = getelementptr i1, i1* %v.valid.local, i64 %t.621, !dbg !13
  %t.624 = load float, float* %t.622, align 4, !dbg !13
  %t.625 = load i1, i1* %t.623, align 1, !dbg !13
  %t.626 = zext i1 %t.625 to i32, !dbg !13
  %t.627 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.628 = add i32 %t.627, %t.626, !dbg !13
  store i32 %t.628, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.629 = add i64 %t.600, 384, !dbg !13
  %t.630 = add i64 %t.399, 3, !dbg !13
  %t.631 = getelementptr float, float* %v.local, i64 %t.630, !dbg !13
  %t.632 = getelementptr i1, i1* %v.valid.local, i64 %t.630, !dbg !13
  %t.633 = load float, float* %t.631, align 4, !dbg !13
  %t.634 = load i1, i1* %t.632, align 1, !dbg !13
  %t.635 = zext i1 %t.634 to i32, !dbg !13
  %t.636 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.637 = add i32 %t.636, %t.635, !dbg !13
  store i32 %t.637, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.638 = add i64 %t.600, 512, !dbg !13
  %t.639 = add i64 %t.399, 4, !dbg !13
  %t.640 = getelementptr float, float* %v.local, i64 %t.639, !dbg !13
  %t.641 = getelementptr i1, i1* %v.valid.local, i64 %t.639, !dbg !13
  %t.642 = load float, float* %t.640, align 4, !dbg !13
  %t.643 = load i1, i1* %t.641, align 1, !dbg !13
  %t.644 = zext i1 %t.643 to i32, !dbg !13
  %t.645 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.646 = add i32 %t.645, %t.644, !dbg !13
  store i32 %t.646, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.647 = add i64 %t.600, 640, !dbg !13
  %t.648 = add i64 %t.399, 5, !dbg !13
  %t.649 = getelementptr float, float* %v.local, i64 %t.648, !dbg !13
  %t.650 = getelementptr i1, i1* %v.valid.local, i64 %t.648, !dbg !13
  %t.651 = load float, float* %t.649, align 4, !dbg !13
  %t.652 = load i1, i1* %t.650, align 1, !dbg !13
  %t.653 = zext i1 %t.652 to i32, !dbg !13
  %t.654 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.655 = add i32 %t.654, %t.653, !dbg !13
  store i32 %t.655, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.656 = add i64 %t.600, 768, !dbg !13
  %t.657 = add i64 %t.399, 6, !dbg !13
  %t.658 = getelementptr float, float* %v.local, i64 %t.657, !dbg !13
  %t.659 = getelementptr i1, i1* %v.valid.local, i64 %t.657, !dbg !13
  %t.660 = load float, float* %t.658, align 4, !dbg !13
  %t.661 = load i1, i1* %t.659, align 1, !dbg !13
  %t.662 = zext i1 %t.661 to i32, !dbg !13
  %t.663 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.664 = add i32 %t.663, %t.662, !dbg !13
  store i32 %t.664, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.665 = add i64 %t.600, 896, !dbg !13
  %t.666 = add i64 %t.399, 7, !dbg !13
  %t.667 = getelementptr float, float* %v.local, i64 %t.666, !dbg !13
  %t.668 = getelementptr i1, i1* %v.valid.local, i64 %t.666, !dbg !13
  %t.669 = load float, float* %t.667, align 4, !dbg !13
  %t.670 = load i1, i1* %t.668, align 1, !dbg !13
  %t.671 = zext i1 %t.670 to i32, !dbg !13
  %t.672 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.673 = add i32 %t.672, %t.671, !dbg !13
  store i32 %t.673, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.674 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.675 = trunc i32 16 to i16, !dbg !13
  %t.676 = call i32 @air.simd_shuffle_xor.i32(i32 %t.674, i16 %t.675), !dbg !13
  %t.677 = add i32 %t.674, %t.676, !dbg !13
  store i32 %t.677, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.678 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.679 = trunc i32 8 to i16, !dbg !13
  %t.680 = call i32 @air.simd_shuffle_xor.i32(i32 %t.678, i16 %t.679), !dbg !13
  %t.681 = add i32 %t.678, %t.680, !dbg !13
  store i32 %t.681, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.682 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.683 = trunc i32 4 to i16, !dbg !13
  %t.684 = call i32 @air.simd_shuffle_xor.i32(i32 %t.682, i16 %t.683), !dbg !13
  %t.685 = add i32 %t.682, %t.684, !dbg !13
  store i32 %t.685, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.686 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.687 = trunc i32 2 to i16, !dbg !13
  %t.688 = call i32 @air.simd_shuffle_xor.i32(i32 %t.686, i16 %t.687), !dbg !13
  %t.689 = add i32 %t.686, %t.688, !dbg !13
  store i32 %t.689, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.690 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.691 = trunc i32 1 to i16, !dbg !13
  %t.692 = call i32 @air.simd_shuffle_xor.i32(i32 %t.690, i16 %t.691), !dbg !13
  %t.693 = add i32 %t.690, %t.692, !dbg !13
  store i32 %t.693, i32* %krn.lane.acc.602.slot, !dbg !13
  %t.694 = lshr i32 %t.601, 5, !dbg !13
  %t.695 = and i32 %t.601, 31, !dbg !13
  %t.696 = icmp eq i32 %t.695, 0, !dbg !13
  br i1 %t.696, label %lane.lead.697, label %lane.merged.698, !dbg !13
lane.lead.697:
  %t.699 = mul i32 %t.694, 4, !dbg !13
  %t.700 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.699, !dbg !13
  %t.701 = bitcast i8 addrspace(3)* %t.700 to i32 addrspace(3)*, !dbg !13
  %t.702 = load i32, i32* %krn.lane.acc.602.slot, !dbg !13
  store i32 %t.702, i32 addrspace(3)* %t.701, align 4, !dbg !13
  br label %lane.merged.698, !dbg !13
lane.merged.698:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.703 = mul i32 0, 4, !dbg !13
  %t.704 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.703, !dbg !13
  %t.705 = bitcast i8 addrspace(3)* %t.704 to i32 addrspace(3)*, !dbg !13
  %t.706 = load i32, i32 addrspace(3)* %t.705, align 4, !dbg !13
  %t.707 = mul i32 1, 4, !dbg !13
  %t.708 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.707, !dbg !13
  %t.709 = bitcast i8 addrspace(3)* %t.708 to i32 addrspace(3)*, !dbg !13
  %t.710 = load i32, i32 addrspace(3)* %t.709, align 4, !dbg !13
  %t.711 = add i32 %t.706, %t.710, !dbg !13
  %t.712 = mul i32 2, 4, !dbg !13
  %t.713 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.712, !dbg !13
  %t.714 = bitcast i8 addrspace(3)* %t.713 to i32 addrspace(3)*, !dbg !13
  %t.715 = load i32, i32 addrspace(3)* %t.714, align 4, !dbg !13
  %t.716 = add i32 %t.711, %t.715, !dbg !13
  %t.717 = mul i32 3, 4, !dbg !13
  %t.718 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.717, !dbg !13
  %t.719 = bitcast i8 addrspace(3)* %t.718 to i32 addrspace(3)*, !dbg !13
  %t.720 = load i32, i32 addrspace(3)* %t.719, align 4, !dbg !13
  %t.721 = add i32 %t.716, %t.720, !dbg !13
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !13
  %t.722 = icmp ne i32 %t.721, 0, !dbg !13
  %t.723 = mul i64 %t.391, 1, !dbg !13
  %t.724 = add i64 %t.723, %t.398, !dbg !13
  %t.725 = getelementptr float, float* %krn.table.384.local, i64 %t.724, !dbg !13
  store float %t.589, float* %t.725, align 4, !dbg !13
  %t.726 = getelementptr i1, i1* %krn.table.384.valid.local, i64 %t.724, !dbg !13
  store i1 %t.722, i1* %t.726, align 1, !dbg !13
  %t.727 = load i64, i64* %krn.tile.axis.392.slot, !dbg !13
  %t.728 = add i64 %t.727, 1, !dbg !13
  store i64 %t.728, i64* %krn.tile.axis.392.slot, !dbg !13
  br label %tile.head.393, !dbg !8
tile.end.395:
  %t.729 = load i64, i64* %krn.tile.axis.385.slot, !dbg !13
  %t.730 = add i64 %t.729, 1, !dbg !13
  store i64 %t.730, i64* %krn.tile.axis.385.slot, !dbg !13
  br label %tile.head.386, !dbg !8
tile.end.388:
  %t.731 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !13
  %t.732 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !13
  %t.733 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !13
  %t.734 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !13
  %t.735 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !13
  %t.736 = mul i32 %t.732, %t.734, !dbg !13
  %t.737 = mul i32 %t.733, %t.734, !dbg !13
  %t.738 = mul i32 %t.737, %t.735, !dbg !13
  %t.739 = add i32 %t.731, %t.736, !dbg !13
  %t.740 = add i32 %t.739, %t.738, !dbg !13
  %t.741 = zext i32 %t.740 to i64, !dbg !13
  store i64 0, i64* %krn.count.742.slot, !dbg !13
  br label %count.head.743, !dbg !13
count.head.743:
  %t.746 = load i64, i64* %krn.count.742.slot, !dbg !13
  %t.747 = icmp slt i64 %t.746, 1, !dbg !13
  br i1 %t.747, label %count.body.744, label %count.end.745, !dbg !13
count.body.744:
  %t.748 = load i64, i64* %krn.count.742.slot, !dbg !13
  %t.749 = mul i64 %t.748, 128, !dbg !13
  %t.750 = add i64 %t.741, %t.749, !dbg !13
  %t.751 = icmp ult i64 %t.750, 4, !dbg !13
  %t.752 = select i1 %t.751, i64 %t.750, i64 3, !dbg !13
  %t.753 = urem i64 %t.752, 1, !dbg !13
  %t.754 = udiv i64 %t.752, 1, !dbg !13
  %t.755 = getelementptr float, float* %m.local, i64 %t.748, !dbg !13
  %t.756 = getelementptr i1, i1* %m.valid.local, i64 %t.748, !dbg !13
  %t.757 = load float, float* %t.755, align 4, !dbg !13
  %t.758 = load i1, i1* %t.756, align 1, !dbg !13
  %t.759 = mul i64 %t.754, 1, !dbg !13
  %t.760 = add i64 %t.759, 0, !dbg !13
  %t.761 = getelementptr float, float* %krn.table.384.local, i64 %t.760, !dbg !13
  %t.762 = getelementptr i1, i1* %krn.table.384.valid.local, i64 %t.760, !dbg !13
  %t.763 = load float, float* %t.761, align 4, !dbg !13
  %t.764 = load i1, i1* %t.762, align 1, !dbg !13
  %t.765 = fcmp ogt float %t.757, %t.763, !dbg !13
  %t.766 = fcmp une float %t.757, %t.757, !dbg !13
  %t.767 = or i1 %t.765, %t.766, !dbg !13
  %t.768 = select i1 %t.767, float %t.757, float %t.763, !dbg !13
  %t.769 = and i1 %t.758, %t.764, !dbg !13
  %t.770 = getelementptr float, float* %m_new.local, i64 %t.748, !dbg !13
  store float %t.768, float* %t.770, align 4, !dbg !13
  %t.771 = getelementptr i1, i1* %m_new.valid.local, i64 %t.748, !dbg !13
  store i1 %t.769, i1* %t.771, align 1, !dbg !13
  %t.772 = load i64, i64* %krn.count.742.slot, !dbg !13
  %t.773 = add i64 %t.772, 1, !dbg !13
  store i64 %t.773, i64* %krn.count.742.slot, !dbg !13
  br label %count.head.743, !dbg !8
count.end.745:
  %t.774 = load i64, i64* %s.box0.low.slot, !dbg !14
  %t.775 = load i64, i64* %s.box0.high.slot, !dbg !14
  %t.776 = load i64, i64* %s.box1.low.slot, !dbg !14
  %t.777 = load i64, i64* %s.box1.high.slot, !dbg !14
  %t.778 = load i64, i64* %m.box0.low.slot, !dbg !14
  %t.779 = load i64, i64* %m.box0.high.slot, !dbg !14
  %t.780 = load i64, i64* %m.box1.low.slot, !dbg !14
  %t.781 = load i64, i64* %m.box1.high.slot, !dbg !14
  %t.782 = load i64, i64* %m_new.box0.low.slot, !dbg !14
  %t.783 = load i64, i64* %m_new.box0.high.slot, !dbg !14
  %t.784 = load i64, i64* %m_new.box1.low.slot, !dbg !14
  %t.785 = load i64, i64* %m_new.box1.high.slot, !dbg !14
  %t.786 = icmp sgt i64 %t.778, %t.782, !dbg !14
  %t.787 = select i1 %t.786, i64 %t.778, i64 %t.782, !dbg !14
  %t.788 = icmp slt i64 %t.783, %t.779, !dbg !14
  %t.789 = select i1 %t.788, i64 %t.783, i64 %t.779, !dbg !14
  %t.790 = icmp sgt i64 %t.780, %t.784, !dbg !14
  %t.791 = select i1 %t.790, i64 %t.780, i64 %t.784, !dbg !14
  %t.792 = icmp slt i64 %t.785, %t.781, !dbg !14
  %t.793 = select i1 %t.792, i64 %t.785, i64 %t.781, !dbg !14
  %t.794 = icmp sgt i64 %t.774, %t.787, !dbg !14
  %t.795 = select i1 %t.794, i64 %t.774, i64 %t.787, !dbg !14
  %t.796 = icmp slt i64 %t.789, %t.775, !dbg !14
  %t.797 = select i1 %t.796, i64 %t.789, i64 %t.775, !dbg !14
  %t.798 = icmp sgt i64 %t.776, %t.791, !dbg !14
  %t.799 = select i1 %t.798, i64 %t.776, i64 %t.791, !dbg !14
  %t.800 = icmp slt i64 %t.793, %t.777, !dbg !14
  %t.801 = select i1 %t.800, i64 %t.793, i64 %t.777, !dbg !14
  %t.802 = load i64, i64* %v.box0.low.slot, !dbg !14
  %t.803 = load i64, i64* %v.box0.high.slot, !dbg !14
  %t.804 = load i64, i64* %v.box1.low.slot, !dbg !14
  %t.805 = load i64, i64* %v.box1.high.slot, !dbg !14
  %t.806 = load i64, i64* %m_new.box0.low.slot, !dbg !14
  %t.807 = load i64, i64* %m_new.box0.high.slot, !dbg !14
  %t.808 = load i64, i64* %m_new.box1.low.slot, !dbg !14
  %t.809 = load i64, i64* %m_new.box1.high.slot, !dbg !14
  %t.810 = icmp slt i64 %t.808, %t.809, !dbg !14
  %t.811 = select i1 %t.810, i64 1024, i64 0, !dbg !14
  %t.812 = icmp sgt i64 %t.802, %t.806, !dbg !14
  %t.813 = select i1 %t.812, i64 %t.802, i64 %t.806, !dbg !14
  %t.814 = icmp slt i64 %t.807, %t.803, !dbg !14
  %t.815 = select i1 %t.814, i64 %t.807, i64 %t.803, !dbg !14
  %t.816 = icmp sgt i64 %t.804, 0, !dbg !14
  %t.817 = select i1 %t.816, i64 %t.804, i64 0, !dbg !14
  %t.818 = icmp slt i64 %t.811, %t.805, !dbg !14
  %t.819 = select i1 %t.818, i64 %t.811, i64 %t.805, !dbg !14
  %t.820 = icmp slt i64 %t.817, %t.819, !dbg !14
  %t.821 = select i1 %t.820, i64 1, i64 0, !dbg !14
  %t.822 = icmp sgt i64 %t.795, %t.813, !dbg !14
  %t.823 = select i1 %t.822, i64 %t.795, i64 %t.813, !dbg !14
  %t.824 = icmp slt i64 %t.815, %t.797, !dbg !14
  %t.825 = select i1 %t.824, i64 %t.815, i64 %t.797, !dbg !14
  %t.826 = icmp sgt i64 %t.799, 0, !dbg !14
  %t.827 = select i1 %t.826, i64 %t.799, i64 0, !dbg !14
  %t.828 = icmp slt i64 %t.821, %t.801, !dbg !14
  %t.829 = select i1 %t.828, i64 %t.821, i64 %t.801, !dbg !14
  store i64 %t.823, i64* %s.box0.low.slot, !dbg !14
  store i64 %t.825, i64* %s.box0.high.slot, !dbg !14
  store i64 %t.827, i64* %s.box1.low.slot, !dbg !14
  store i64 %t.829, i64* %s.box1.high.slot, !dbg !14
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.831 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.832 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.833 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.834 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.835 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.836 = mul i32 %t.832, %t.834, !dbg !14
  %t.837 = mul i32 %t.833, %t.834, !dbg !14
  %t.838 = mul i32 %t.837, %t.835, !dbg !14
  %t.839 = add i32 %t.831, %t.836, !dbg !14
  %t.840 = add i32 %t.839, %t.838, !dbg !14
  %t.841 = zext i32 %t.840 to i64, !dbg !14
  store i64 0, i64* %krn.count.842.slot, !dbg !14
  br label %count.head.843, !dbg !14
count.head.843:
  %t.846 = load i64, i64* %krn.count.842.slot, !dbg !14
  %t.847 = icmp slt i64 %t.846, 1, !dbg !14
  br i1 %t.847, label %count.body.844, label %count.end.845, !dbg !14
count.body.844:
  %t.848 = load i64, i64* %krn.count.842.slot, !dbg !14
  %t.849 = mul i64 %t.848, 128, !dbg !14
  %t.850 = add i64 %t.841, %t.849, !dbg !14
  %t.851 = icmp ult i64 %t.850, 4, !dbg !14
  %t.852 = select i1 %t.851, i64 %t.850, i64 3, !dbg !14
  %t.853 = urem i64 %t.852, 1, !dbg !14
  %t.854 = udiv i64 %t.852, 1, !dbg !14
  %t.855 = getelementptr float, float* %m_new.local, i64 %t.848, !dbg !14
  %t.856 = getelementptr i1, i1* %m_new.valid.local, i64 %t.848, !dbg !14
  %t.857 = load float, float* %t.855, align 4, !dbg !14
  %t.858 = load i1, i1* %t.856, align 1, !dbg !14
  br i1 %t.851, label %stage.store.859, label %stage.skip.860, !dbg !14
stage.store.859:
  %t.861 = mul i64 %t.854, 16, !dbg !14
  %t.862 = mul i64 %t.853, 4, !dbg !14
  %t.863 = add i64 %t.861, %t.862, !dbg !14
  %t.864 = lshr i64 %t.863, 2, !dbg !14
  %t.865 = and i64 %t.863, 3, !dbg !14
  %t.866 = shl i64 %t.864, 2, !dbg !14
  %t.867 = add i64 %t.866, %t.865, !dbg !14
  %t.868 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.867, !dbg !14
  %t.869 = bitcast i8 addrspace(3)* %t.868 to float addrspace(3)*, !dbg !14
  store float %t.857, float addrspace(3)* %t.869, align 4, !dbg !14
  %t.870 = mul i64 %t.854, 16, !dbg !14
  %t.871 = mul i64 %t.853, 4, !dbg !14
  %t.872 = add i64 %t.870, %t.871, !dbg !14
  %t.873 = lshr i64 %t.872, 2, !dbg !14
  %t.874 = and i64 %t.872, 3, !dbg !14
  %t.875 = shl i64 %t.873, 2, !dbg !14
  %t.876 = add i64 %t.875, %t.874, !dbg !14
  %t.877 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.876, !dbg !14
  %t.878 = bitcast i8 addrspace(3)* %t.877 to i1 addrspace(3)*, !dbg !14
  store i1 %t.858, i1 addrspace(3)* %t.878, align 1, !dbg !14
  br label %stage.skip.860, !dbg !14
stage.skip.860:
  %t.879 = load i64, i64* %krn.count.842.slot, !dbg !14
  %t.880 = add i64 %t.879, 1, !dbg !14
  store i64 %t.880, i64* %krn.count.842.slot, !dbg !14
  br label %count.head.843, !dbg !8
count.end.845:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  store i64 0, i64* %krn.tile.axis.882.slot, !dbg !14
  br label %tile.head.883, !dbg !14
tile.head.883:
  %t.886 = load i64, i64* %krn.tile.axis.882.slot, !dbg !14
  %t.887 = icmp slt i64 %t.886, 4, !dbg !14
  br i1 %t.887, label %tile.body.884, label %tile.end.885, !dbg !14
tile.body.884:
  %t.888 = load i64, i64* %krn.tile.axis.882.slot, !dbg !14
  store i64 0, i64* %krn.tile.axis.889.slot, !dbg !14
  br label %tile.head.890, !dbg !14
tile.head.890:
  %t.893 = load i64, i64* %krn.tile.axis.889.slot, !dbg !14
  %t.894 = icmp slt i64 %t.893, 1, !dbg !14
  br i1 %t.894, label %tile.body.891, label %tile.end.892, !dbg !14
tile.body.891:
  %t.895 = load i64, i64* %krn.tile.axis.889.slot, !dbg !14
  %t.896 = mul i64 %t.888, 8, !dbg !14
  %t.897 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.898 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.899 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.900 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.901 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.902 = mul i32 %t.898, %t.900, !dbg !14
  %t.903 = mul i32 %t.899, %t.900, !dbg !14
  %t.904 = mul i32 %t.903, %t.901, !dbg !14
  %t.905 = add i32 %t.897, %t.902, !dbg !14
  %t.906 = add i32 %t.905, %t.904, !dbg !14
  %t.907 = zext i32 %t.906 to i64, !dbg !14
  %t.908 = trunc i64 %t.907 to i32, !dbg !14
  store float 0x8000000000000000, float* %krn.lane.acc.909.slot, !dbg !14
  %t.910 = add i64 %t.896, 0, !dbg !14
  %t.911 = getelementptr float, float* %v.local, i64 %t.910, !dbg !14
  %t.912 = getelementptr i1, i1* %v.valid.local, i64 %t.910, !dbg !14
  %t.913 = load float, float* %t.911, align 4, !dbg !14
  %t.914 = load i1, i1* %t.912, align 1, !dbg !14
  %t.915 = mul i64 %t.888, 16, !dbg !14
  %t.916 = mul i64 0, 4, !dbg !14
  %t.917 = add i64 %t.915, %t.916, !dbg !14
  %t.918 = lshr i64 %t.917, 2, !dbg !14
  %t.919 = and i64 %t.917, 3, !dbg !14
  %t.920 = shl i64 %t.918, 2, !dbg !14
  %t.921 = add i64 %t.920, %t.919, !dbg !14
  %t.922 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.921, !dbg !14
  %t.923 = bitcast i8 addrspace(3)* %t.922 to float addrspace(3)*, !dbg !14
  %t.924 = load float, float addrspace(3)* %t.923, align 4, !dbg !14
  %t.925 = mul i64 %t.888, 16, !dbg !14
  %t.926 = mul i64 0, 4, !dbg !14
  %t.927 = add i64 %t.925, %t.926, !dbg !14
  %t.928 = lshr i64 %t.927, 2, !dbg !14
  %t.929 = and i64 %t.927, 3, !dbg !14
  %t.930 = shl i64 %t.928, 2, !dbg !14
  %t.931 = add i64 %t.930, %t.929, !dbg !14
  %t.932 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.931, !dbg !14
  %t.933 = bitcast i8 addrspace(3)* %t.932 to i1 addrspace(3)*, !dbg !14
  %t.934 = load i1, i1 addrspace(3)* %t.933, align 1, !dbg !14
  %t.935 = fsub float %t.913, %t.924, !dbg !14
  %t.936 = and i1 %t.914, %t.934, !dbg !14
  %t.937 = call float @air.exp.f32(float %t.935), !dbg !14
  %t.938 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.939 = fadd float %t.938, %t.937, !dbg !14
  %t.940 = select i1 %t.936, float %t.939, float %t.938, !dbg !14
  store float %t.940, float* %krn.lane.acc.909.slot, !dbg !14
  %t.941 = add i64 %t.907, 128, !dbg !14
  %t.942 = add i64 %t.896, 1, !dbg !14
  %t.943 = getelementptr float, float* %v.local, i64 %t.942, !dbg !14
  %t.944 = getelementptr i1, i1* %v.valid.local, i64 %t.942, !dbg !14
  %t.945 = load float, float* %t.943, align 4, !dbg !14
  %t.946 = load i1, i1* %t.944, align 1, !dbg !14
  %t.947 = mul i64 %t.888, 16, !dbg !14
  %t.948 = mul i64 0, 4, !dbg !14
  %t.949 = add i64 %t.947, %t.948, !dbg !14
  %t.950 = lshr i64 %t.949, 2, !dbg !14
  %t.951 = and i64 %t.949, 3, !dbg !14
  %t.952 = shl i64 %t.950, 2, !dbg !14
  %t.953 = add i64 %t.952, %t.951, !dbg !14
  %t.954 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.953, !dbg !14
  %t.955 = bitcast i8 addrspace(3)* %t.954 to float addrspace(3)*, !dbg !14
  %t.956 = load float, float addrspace(3)* %t.955, align 4, !dbg !14
  %t.957 = mul i64 %t.888, 16, !dbg !14
  %t.958 = mul i64 0, 4, !dbg !14
  %t.959 = add i64 %t.957, %t.958, !dbg !14
  %t.960 = lshr i64 %t.959, 2, !dbg !14
  %t.961 = and i64 %t.959, 3, !dbg !14
  %t.962 = shl i64 %t.960, 2, !dbg !14
  %t.963 = add i64 %t.962, %t.961, !dbg !14
  %t.964 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.963, !dbg !14
  %t.965 = bitcast i8 addrspace(3)* %t.964 to i1 addrspace(3)*, !dbg !14
  %t.966 = load i1, i1 addrspace(3)* %t.965, align 1, !dbg !14
  %t.967 = fsub float %t.945, %t.956, !dbg !14
  %t.968 = and i1 %t.946, %t.966, !dbg !14
  %t.969 = call float @air.exp.f32(float %t.967), !dbg !14
  %t.970 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.971 = fadd float %t.970, %t.969, !dbg !14
  %t.972 = select i1 %t.968, float %t.971, float %t.970, !dbg !14
  store float %t.972, float* %krn.lane.acc.909.slot, !dbg !14
  %t.973 = add i64 %t.907, 256, !dbg !14
  %t.974 = add i64 %t.896, 2, !dbg !14
  %t.975 = getelementptr float, float* %v.local, i64 %t.974, !dbg !14
  %t.976 = getelementptr i1, i1* %v.valid.local, i64 %t.974, !dbg !14
  %t.977 = load float, float* %t.975, align 4, !dbg !14
  %t.978 = load i1, i1* %t.976, align 1, !dbg !14
  %t.979 = mul i64 %t.888, 16, !dbg !14
  %t.980 = mul i64 0, 4, !dbg !14
  %t.981 = add i64 %t.979, %t.980, !dbg !14
  %t.982 = lshr i64 %t.981, 2, !dbg !14
  %t.983 = and i64 %t.981, 3, !dbg !14
  %t.984 = shl i64 %t.982, 2, !dbg !14
  %t.985 = add i64 %t.984, %t.983, !dbg !14
  %t.986 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.985, !dbg !14
  %t.987 = bitcast i8 addrspace(3)* %t.986 to float addrspace(3)*, !dbg !14
  %t.988 = load float, float addrspace(3)* %t.987, align 4, !dbg !14
  %t.989 = mul i64 %t.888, 16, !dbg !14
  %t.990 = mul i64 0, 4, !dbg !14
  %t.991 = add i64 %t.989, %t.990, !dbg !14
  %t.992 = lshr i64 %t.991, 2, !dbg !14
  %t.993 = and i64 %t.991, 3, !dbg !14
  %t.994 = shl i64 %t.992, 2, !dbg !14
  %t.995 = add i64 %t.994, %t.993, !dbg !14
  %t.996 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.995, !dbg !14
  %t.997 = bitcast i8 addrspace(3)* %t.996 to i1 addrspace(3)*, !dbg !14
  %t.998 = load i1, i1 addrspace(3)* %t.997, align 1, !dbg !14
  %t.999 = fsub float %t.977, %t.988, !dbg !14
  %t.1000 = and i1 %t.978, %t.998, !dbg !14
  %t.1001 = call float @air.exp.f32(float %t.999), !dbg !14
  %t.1002 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1003 = fadd float %t.1002, %t.1001, !dbg !14
  %t.1004 = select i1 %t.1000, float %t.1003, float %t.1002, !dbg !14
  store float %t.1004, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1005 = add i64 %t.907, 384, !dbg !14
  %t.1006 = add i64 %t.896, 3, !dbg !14
  %t.1007 = getelementptr float, float* %v.local, i64 %t.1006, !dbg !14
  %t.1008 = getelementptr i1, i1* %v.valid.local, i64 %t.1006, !dbg !14
  %t.1009 = load float, float* %t.1007, align 4, !dbg !14
  %t.1010 = load i1, i1* %t.1008, align 1, !dbg !14
  %t.1011 = mul i64 %t.888, 16, !dbg !14
  %t.1012 = mul i64 0, 4, !dbg !14
  %t.1013 = add i64 %t.1011, %t.1012, !dbg !14
  %t.1014 = lshr i64 %t.1013, 2, !dbg !14
  %t.1015 = and i64 %t.1013, 3, !dbg !14
  %t.1016 = shl i64 %t.1014, 2, !dbg !14
  %t.1017 = add i64 %t.1016, %t.1015, !dbg !14
  %t.1018 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1017, !dbg !14
  %t.1019 = bitcast i8 addrspace(3)* %t.1018 to float addrspace(3)*, !dbg !14
  %t.1020 = load float, float addrspace(3)* %t.1019, align 4, !dbg !14
  %t.1021 = mul i64 %t.888, 16, !dbg !14
  %t.1022 = mul i64 0, 4, !dbg !14
  %t.1023 = add i64 %t.1021, %t.1022, !dbg !14
  %t.1024 = lshr i64 %t.1023, 2, !dbg !14
  %t.1025 = and i64 %t.1023, 3, !dbg !14
  %t.1026 = shl i64 %t.1024, 2, !dbg !14
  %t.1027 = add i64 %t.1026, %t.1025, !dbg !14
  %t.1028 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1027, !dbg !14
  %t.1029 = bitcast i8 addrspace(3)* %t.1028 to i1 addrspace(3)*, !dbg !14
  %t.1030 = load i1, i1 addrspace(3)* %t.1029, align 1, !dbg !14
  %t.1031 = fsub float %t.1009, %t.1020, !dbg !14
  %t.1032 = and i1 %t.1010, %t.1030, !dbg !14
  %t.1033 = call float @air.exp.f32(float %t.1031), !dbg !14
  %t.1034 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1035 = fadd float %t.1034, %t.1033, !dbg !14
  %t.1036 = select i1 %t.1032, float %t.1035, float %t.1034, !dbg !14
  store float %t.1036, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1037 = add i64 %t.907, 512, !dbg !14
  %t.1038 = add i64 %t.896, 4, !dbg !14
  %t.1039 = getelementptr float, float* %v.local, i64 %t.1038, !dbg !14
  %t.1040 = getelementptr i1, i1* %v.valid.local, i64 %t.1038, !dbg !14
  %t.1041 = load float, float* %t.1039, align 4, !dbg !14
  %t.1042 = load i1, i1* %t.1040, align 1, !dbg !14
  %t.1043 = mul i64 %t.888, 16, !dbg !14
  %t.1044 = mul i64 0, 4, !dbg !14
  %t.1045 = add i64 %t.1043, %t.1044, !dbg !14
  %t.1046 = lshr i64 %t.1045, 2, !dbg !14
  %t.1047 = and i64 %t.1045, 3, !dbg !14
  %t.1048 = shl i64 %t.1046, 2, !dbg !14
  %t.1049 = add i64 %t.1048, %t.1047, !dbg !14
  %t.1050 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1049, !dbg !14
  %t.1051 = bitcast i8 addrspace(3)* %t.1050 to float addrspace(3)*, !dbg !14
  %t.1052 = load float, float addrspace(3)* %t.1051, align 4, !dbg !14
  %t.1053 = mul i64 %t.888, 16, !dbg !14
  %t.1054 = mul i64 0, 4, !dbg !14
  %t.1055 = add i64 %t.1053, %t.1054, !dbg !14
  %t.1056 = lshr i64 %t.1055, 2, !dbg !14
  %t.1057 = and i64 %t.1055, 3, !dbg !14
  %t.1058 = shl i64 %t.1056, 2, !dbg !14
  %t.1059 = add i64 %t.1058, %t.1057, !dbg !14
  %t.1060 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1059, !dbg !14
  %t.1061 = bitcast i8 addrspace(3)* %t.1060 to i1 addrspace(3)*, !dbg !14
  %t.1062 = load i1, i1 addrspace(3)* %t.1061, align 1, !dbg !14
  %t.1063 = fsub float %t.1041, %t.1052, !dbg !14
  %t.1064 = and i1 %t.1042, %t.1062, !dbg !14
  %t.1065 = call float @air.exp.f32(float %t.1063), !dbg !14
  %t.1066 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1067 = fadd float %t.1066, %t.1065, !dbg !14
  %t.1068 = select i1 %t.1064, float %t.1067, float %t.1066, !dbg !14
  store float %t.1068, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1069 = add i64 %t.907, 640, !dbg !14
  %t.1070 = add i64 %t.896, 5, !dbg !14
  %t.1071 = getelementptr float, float* %v.local, i64 %t.1070, !dbg !14
  %t.1072 = getelementptr i1, i1* %v.valid.local, i64 %t.1070, !dbg !14
  %t.1073 = load float, float* %t.1071, align 4, !dbg !14
  %t.1074 = load i1, i1* %t.1072, align 1, !dbg !14
  %t.1075 = mul i64 %t.888, 16, !dbg !14
  %t.1076 = mul i64 0, 4, !dbg !14
  %t.1077 = add i64 %t.1075, %t.1076, !dbg !14
  %t.1078 = lshr i64 %t.1077, 2, !dbg !14
  %t.1079 = and i64 %t.1077, 3, !dbg !14
  %t.1080 = shl i64 %t.1078, 2, !dbg !14
  %t.1081 = add i64 %t.1080, %t.1079, !dbg !14
  %t.1082 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1081, !dbg !14
  %t.1083 = bitcast i8 addrspace(3)* %t.1082 to float addrspace(3)*, !dbg !14
  %t.1084 = load float, float addrspace(3)* %t.1083, align 4, !dbg !14
  %t.1085 = mul i64 %t.888, 16, !dbg !14
  %t.1086 = mul i64 0, 4, !dbg !14
  %t.1087 = add i64 %t.1085, %t.1086, !dbg !14
  %t.1088 = lshr i64 %t.1087, 2, !dbg !14
  %t.1089 = and i64 %t.1087, 3, !dbg !14
  %t.1090 = shl i64 %t.1088, 2, !dbg !14
  %t.1091 = add i64 %t.1090, %t.1089, !dbg !14
  %t.1092 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1091, !dbg !14
  %t.1093 = bitcast i8 addrspace(3)* %t.1092 to i1 addrspace(3)*, !dbg !14
  %t.1094 = load i1, i1 addrspace(3)* %t.1093, align 1, !dbg !14
  %t.1095 = fsub float %t.1073, %t.1084, !dbg !14
  %t.1096 = and i1 %t.1074, %t.1094, !dbg !14
  %t.1097 = call float @air.exp.f32(float %t.1095), !dbg !14
  %t.1098 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1099 = fadd float %t.1098, %t.1097, !dbg !14
  %t.1100 = select i1 %t.1096, float %t.1099, float %t.1098, !dbg !14
  store float %t.1100, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1101 = add i64 %t.907, 768, !dbg !14
  %t.1102 = add i64 %t.896, 6, !dbg !14
  %t.1103 = getelementptr float, float* %v.local, i64 %t.1102, !dbg !14
  %t.1104 = getelementptr i1, i1* %v.valid.local, i64 %t.1102, !dbg !14
  %t.1105 = load float, float* %t.1103, align 4, !dbg !14
  %t.1106 = load i1, i1* %t.1104, align 1, !dbg !14
  %t.1107 = mul i64 %t.888, 16, !dbg !14
  %t.1108 = mul i64 0, 4, !dbg !14
  %t.1109 = add i64 %t.1107, %t.1108, !dbg !14
  %t.1110 = lshr i64 %t.1109, 2, !dbg !14
  %t.1111 = and i64 %t.1109, 3, !dbg !14
  %t.1112 = shl i64 %t.1110, 2, !dbg !14
  %t.1113 = add i64 %t.1112, %t.1111, !dbg !14
  %t.1114 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1113, !dbg !14
  %t.1115 = bitcast i8 addrspace(3)* %t.1114 to float addrspace(3)*, !dbg !14
  %t.1116 = load float, float addrspace(3)* %t.1115, align 4, !dbg !14
  %t.1117 = mul i64 %t.888, 16, !dbg !14
  %t.1118 = mul i64 0, 4, !dbg !14
  %t.1119 = add i64 %t.1117, %t.1118, !dbg !14
  %t.1120 = lshr i64 %t.1119, 2, !dbg !14
  %t.1121 = and i64 %t.1119, 3, !dbg !14
  %t.1122 = shl i64 %t.1120, 2, !dbg !14
  %t.1123 = add i64 %t.1122, %t.1121, !dbg !14
  %t.1124 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1123, !dbg !14
  %t.1125 = bitcast i8 addrspace(3)* %t.1124 to i1 addrspace(3)*, !dbg !14
  %t.1126 = load i1, i1 addrspace(3)* %t.1125, align 1, !dbg !14
  %t.1127 = fsub float %t.1105, %t.1116, !dbg !14
  %t.1128 = and i1 %t.1106, %t.1126, !dbg !14
  %t.1129 = call float @air.exp.f32(float %t.1127), !dbg !14
  %t.1130 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1131 = fadd float %t.1130, %t.1129, !dbg !14
  %t.1132 = select i1 %t.1128, float %t.1131, float %t.1130, !dbg !14
  store float %t.1132, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1133 = add i64 %t.907, 896, !dbg !14
  %t.1134 = add i64 %t.896, 7, !dbg !14
  %t.1135 = getelementptr float, float* %v.local, i64 %t.1134, !dbg !14
  %t.1136 = getelementptr i1, i1* %v.valid.local, i64 %t.1134, !dbg !14
  %t.1137 = load float, float* %t.1135, align 4, !dbg !14
  %t.1138 = load i1, i1* %t.1136, align 1, !dbg !14
  %t.1139 = mul i64 %t.888, 16, !dbg !14
  %t.1140 = mul i64 0, 4, !dbg !14
  %t.1141 = add i64 %t.1139, %t.1140, !dbg !14
  %t.1142 = lshr i64 %t.1141, 2, !dbg !14
  %t.1143 = and i64 %t.1141, 3, !dbg !14
  %t.1144 = shl i64 %t.1142, 2, !dbg !14
  %t.1145 = add i64 %t.1144, %t.1143, !dbg !14
  %t.1146 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1145, !dbg !14
  %t.1147 = bitcast i8 addrspace(3)* %t.1146 to float addrspace(3)*, !dbg !14
  %t.1148 = load float, float addrspace(3)* %t.1147, align 4, !dbg !14
  %t.1149 = mul i64 %t.888, 16, !dbg !14
  %t.1150 = mul i64 0, 4, !dbg !14
  %t.1151 = add i64 %t.1149, %t.1150, !dbg !14
  %t.1152 = lshr i64 %t.1151, 2, !dbg !14
  %t.1153 = and i64 %t.1151, 3, !dbg !14
  %t.1154 = shl i64 %t.1152, 2, !dbg !14
  %t.1155 = add i64 %t.1154, %t.1153, !dbg !14
  %t.1156 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1155, !dbg !14
  %t.1157 = bitcast i8 addrspace(3)* %t.1156 to i1 addrspace(3)*, !dbg !14
  %t.1158 = load i1, i1 addrspace(3)* %t.1157, align 1, !dbg !14
  %t.1159 = fsub float %t.1137, %t.1148, !dbg !14
  %t.1160 = and i1 %t.1138, %t.1158, !dbg !14
  %t.1161 = call float @air.exp.f32(float %t.1159), !dbg !14
  %t.1162 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1163 = fadd float %t.1162, %t.1161, !dbg !14
  %t.1164 = select i1 %t.1160, float %t.1163, float %t.1162, !dbg !14
  store float %t.1164, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1165 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1166 = bitcast float %t.1165 to i32, !dbg !14
  %t.1167 = trunc i32 16 to i16, !dbg !14
  %t.1168 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1166, i16 %t.1167), !dbg !14
  %t.1169 = bitcast i32 %t.1168 to float, !dbg !14
  %t.1170 = fadd float %t.1165, %t.1169, !dbg !14
  store float %t.1170, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1171 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1172 = bitcast float %t.1171 to i32, !dbg !14
  %t.1173 = trunc i32 8 to i16, !dbg !14
  %t.1174 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1172, i16 %t.1173), !dbg !14
  %t.1175 = bitcast i32 %t.1174 to float, !dbg !14
  %t.1176 = fadd float %t.1171, %t.1175, !dbg !14
  store float %t.1176, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1177 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1178 = bitcast float %t.1177 to i32, !dbg !14
  %t.1179 = trunc i32 4 to i16, !dbg !14
  %t.1180 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1178, i16 %t.1179), !dbg !14
  %t.1181 = bitcast i32 %t.1180 to float, !dbg !14
  %t.1182 = fadd float %t.1177, %t.1181, !dbg !14
  store float %t.1182, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1183 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1184 = bitcast float %t.1183 to i32, !dbg !14
  %t.1185 = trunc i32 2 to i16, !dbg !14
  %t.1186 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1184, i16 %t.1185), !dbg !14
  %t.1187 = bitcast i32 %t.1186 to float, !dbg !14
  %t.1188 = fadd float %t.1183, %t.1187, !dbg !14
  store float %t.1188, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1189 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1190 = bitcast float %t.1189 to i32, !dbg !14
  %t.1191 = trunc i32 1 to i16, !dbg !14
  %t.1192 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1190, i16 %t.1191), !dbg !14
  %t.1193 = bitcast i32 %t.1192 to float, !dbg !14
  %t.1194 = fadd float %t.1189, %t.1193, !dbg !14
  store float %t.1194, float* %krn.lane.acc.909.slot, !dbg !14
  %t.1195 = lshr i32 %t.908, 5, !dbg !14
  %t.1196 = and i32 %t.908, 31, !dbg !14
  %t.1197 = icmp eq i32 %t.1196, 0, !dbg !14
  br i1 %t.1197, label %lane.lead.1198, label %lane.merged.1199, !dbg !14
lane.lead.1198:
  %t.1200 = mul i32 %t.1195, 4, !dbg !14
  %t.1201 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1200, !dbg !14
  %t.1202 = bitcast i8 addrspace(3)* %t.1201 to float addrspace(3)*, !dbg !14
  %t.1203 = load float, float* %krn.lane.acc.909.slot, !dbg !14
  store float %t.1203, float addrspace(3)* %t.1202, align 4, !dbg !14
  br label %lane.merged.1199, !dbg !14
lane.merged.1199:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.1204 = mul i32 0, 4, !dbg !14
  %t.1205 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1204, !dbg !14
  %t.1206 = bitcast i8 addrspace(3)* %t.1205 to float addrspace(3)*, !dbg !14
  %t.1207 = load float, float addrspace(3)* %t.1206, align 4, !dbg !14
  %t.1208 = mul i32 1, 4, !dbg !14
  %t.1209 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1208, !dbg !14
  %t.1210 = bitcast i8 addrspace(3)* %t.1209 to float addrspace(3)*, !dbg !14
  %t.1211 = load float, float addrspace(3)* %t.1210, align 4, !dbg !14
  %t.1212 = fadd float %t.1207, %t.1211, !dbg !14
  %t.1213 = mul i32 2, 4, !dbg !14
  %t.1214 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1213, !dbg !14
  %t.1215 = bitcast i8 addrspace(3)* %t.1214 to float addrspace(3)*, !dbg !14
  %t.1216 = load float, float addrspace(3)* %t.1215, align 4, !dbg !14
  %t.1217 = fadd float %t.1212, %t.1216, !dbg !14
  %t.1218 = mul i32 3, 4, !dbg !14
  %t.1219 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i32 %t.1218, !dbg !14
  %t.1220 = bitcast i8 addrspace(3)* %t.1219 to float addrspace(3)*, !dbg !14
  %t.1221 = load float, float addrspace(3)* %t.1220, align 4, !dbg !14
  %t.1222 = fadd float %t.1217, %t.1221, !dbg !14
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.1223 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.1224 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.1225 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.1226 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.1227 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.1228 = mul i32 %t.1224, %t.1226, !dbg !14
  %t.1229 = mul i32 %t.1225, %t.1226, !dbg !14
  %t.1230 = mul i32 %t.1229, %t.1227, !dbg !14
  %t.1231 = add i32 %t.1223, %t.1228, !dbg !14
  %t.1232 = add i32 %t.1231, %t.1230, !dbg !14
  %t.1233 = zext i32 %t.1232 to i64, !dbg !14
  %t.1234 = trunc i64 %t.1233 to i32, !dbg !14
  store i32 0, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1236 = add i64 %t.896, 0, !dbg !14
  %t.1237 = getelementptr float, float* %v.local, i64 %t.1236, !dbg !14
  %t.1238 = getelementptr i1, i1* %v.valid.local, i64 %t.1236, !dbg !14
  %t.1239 = load float, float* %t.1237, align 4, !dbg !14
  %t.1240 = load i1, i1* %t.1238, align 1, !dbg !14
  %t.1241 = mul i64 %t.888, 16, !dbg !14
  %t.1242 = mul i64 0, 4, !dbg !14
  %t.1243 = add i64 %t.1241, %t.1242, !dbg !14
  %t.1244 = lshr i64 %t.1243, 2, !dbg !14
  %t.1245 = and i64 %t.1243, 3, !dbg !14
  %t.1246 = shl i64 %t.1244, 2, !dbg !14
  %t.1247 = add i64 %t.1246, %t.1245, !dbg !14
  %t.1248 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1247, !dbg !14
  %t.1249 = bitcast i8 addrspace(3)* %t.1248 to float addrspace(3)*, !dbg !14
  %t.1250 = load float, float addrspace(3)* %t.1249, align 4, !dbg !14
  %t.1251 = mul i64 %t.888, 16, !dbg !14
  %t.1252 = mul i64 0, 4, !dbg !14
  %t.1253 = add i64 %t.1251, %t.1252, !dbg !14
  %t.1254 = lshr i64 %t.1253, 2, !dbg !14
  %t.1255 = and i64 %t.1253, 3, !dbg !14
  %t.1256 = shl i64 %t.1254, 2, !dbg !14
  %t.1257 = add i64 %t.1256, %t.1255, !dbg !14
  %t.1258 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1257, !dbg !14
  %t.1259 = bitcast i8 addrspace(3)* %t.1258 to i1 addrspace(3)*, !dbg !14
  %t.1260 = load i1, i1 addrspace(3)* %t.1259, align 1, !dbg !14
  %t.1261 = fsub float %t.1239, %t.1250, !dbg !14
  %t.1262 = and i1 %t.1240, %t.1260, !dbg !14
  %t.1263 = call float @air.exp.f32(float %t.1261), !dbg !14
  %t.1264 = zext i1 %t.1262 to i32, !dbg !14
  %t.1265 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1266 = add i32 %t.1265, %t.1264, !dbg !14
  store i32 %t.1266, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1267 = add i64 %t.1233, 128, !dbg !14
  %t.1268 = add i64 %t.896, 1, !dbg !14
  %t.1269 = getelementptr float, float* %v.local, i64 %t.1268, !dbg !14
  %t.1270 = getelementptr i1, i1* %v.valid.local, i64 %t.1268, !dbg !14
  %t.1271 = load float, float* %t.1269, align 4, !dbg !14
  %t.1272 = load i1, i1* %t.1270, align 1, !dbg !14
  %t.1273 = mul i64 %t.888, 16, !dbg !14
  %t.1274 = mul i64 0, 4, !dbg !14
  %t.1275 = add i64 %t.1273, %t.1274, !dbg !14
  %t.1276 = lshr i64 %t.1275, 2, !dbg !14
  %t.1277 = and i64 %t.1275, 3, !dbg !14
  %t.1278 = shl i64 %t.1276, 2, !dbg !14
  %t.1279 = add i64 %t.1278, %t.1277, !dbg !14
  %t.1280 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1279, !dbg !14
  %t.1281 = bitcast i8 addrspace(3)* %t.1280 to float addrspace(3)*, !dbg !14
  %t.1282 = load float, float addrspace(3)* %t.1281, align 4, !dbg !14
  %t.1283 = mul i64 %t.888, 16, !dbg !14
  %t.1284 = mul i64 0, 4, !dbg !14
  %t.1285 = add i64 %t.1283, %t.1284, !dbg !14
  %t.1286 = lshr i64 %t.1285, 2, !dbg !14
  %t.1287 = and i64 %t.1285, 3, !dbg !14
  %t.1288 = shl i64 %t.1286, 2, !dbg !14
  %t.1289 = add i64 %t.1288, %t.1287, !dbg !14
  %t.1290 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1289, !dbg !14
  %t.1291 = bitcast i8 addrspace(3)* %t.1290 to i1 addrspace(3)*, !dbg !14
  %t.1292 = load i1, i1 addrspace(3)* %t.1291, align 1, !dbg !14
  %t.1293 = fsub float %t.1271, %t.1282, !dbg !14
  %t.1294 = and i1 %t.1272, %t.1292, !dbg !14
  %t.1295 = call float @air.exp.f32(float %t.1293), !dbg !14
  %t.1296 = zext i1 %t.1294 to i32, !dbg !14
  %t.1297 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1298 = add i32 %t.1297, %t.1296, !dbg !14
  store i32 %t.1298, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1299 = add i64 %t.1233, 256, !dbg !14
  %t.1300 = add i64 %t.896, 2, !dbg !14
  %t.1301 = getelementptr float, float* %v.local, i64 %t.1300, !dbg !14
  %t.1302 = getelementptr i1, i1* %v.valid.local, i64 %t.1300, !dbg !14
  %t.1303 = load float, float* %t.1301, align 4, !dbg !14
  %t.1304 = load i1, i1* %t.1302, align 1, !dbg !14
  %t.1305 = mul i64 %t.888, 16, !dbg !14
  %t.1306 = mul i64 0, 4, !dbg !14
  %t.1307 = add i64 %t.1305, %t.1306, !dbg !14
  %t.1308 = lshr i64 %t.1307, 2, !dbg !14
  %t.1309 = and i64 %t.1307, 3, !dbg !14
  %t.1310 = shl i64 %t.1308, 2, !dbg !14
  %t.1311 = add i64 %t.1310, %t.1309, !dbg !14
  %t.1312 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1311, !dbg !14
  %t.1313 = bitcast i8 addrspace(3)* %t.1312 to float addrspace(3)*, !dbg !14
  %t.1314 = load float, float addrspace(3)* %t.1313, align 4, !dbg !14
  %t.1315 = mul i64 %t.888, 16, !dbg !14
  %t.1316 = mul i64 0, 4, !dbg !14
  %t.1317 = add i64 %t.1315, %t.1316, !dbg !14
  %t.1318 = lshr i64 %t.1317, 2, !dbg !14
  %t.1319 = and i64 %t.1317, 3, !dbg !14
  %t.1320 = shl i64 %t.1318, 2, !dbg !14
  %t.1321 = add i64 %t.1320, %t.1319, !dbg !14
  %t.1322 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1321, !dbg !14
  %t.1323 = bitcast i8 addrspace(3)* %t.1322 to i1 addrspace(3)*, !dbg !14
  %t.1324 = load i1, i1 addrspace(3)* %t.1323, align 1, !dbg !14
  %t.1325 = fsub float %t.1303, %t.1314, !dbg !14
  %t.1326 = and i1 %t.1304, %t.1324, !dbg !14
  %t.1327 = call float @air.exp.f32(float %t.1325), !dbg !14
  %t.1328 = zext i1 %t.1326 to i32, !dbg !14
  %t.1329 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1330 = add i32 %t.1329, %t.1328, !dbg !14
  store i32 %t.1330, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1331 = add i64 %t.1233, 384, !dbg !14
  %t.1332 = add i64 %t.896, 3, !dbg !14
  %t.1333 = getelementptr float, float* %v.local, i64 %t.1332, !dbg !14
  %t.1334 = getelementptr i1, i1* %v.valid.local, i64 %t.1332, !dbg !14
  %t.1335 = load float, float* %t.1333, align 4, !dbg !14
  %t.1336 = load i1, i1* %t.1334, align 1, !dbg !14
  %t.1337 = mul i64 %t.888, 16, !dbg !14
  %t.1338 = mul i64 0, 4, !dbg !14
  %t.1339 = add i64 %t.1337, %t.1338, !dbg !14
  %t.1340 = lshr i64 %t.1339, 2, !dbg !14
  %t.1341 = and i64 %t.1339, 3, !dbg !14
  %t.1342 = shl i64 %t.1340, 2, !dbg !14
  %t.1343 = add i64 %t.1342, %t.1341, !dbg !14
  %t.1344 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1343, !dbg !14
  %t.1345 = bitcast i8 addrspace(3)* %t.1344 to float addrspace(3)*, !dbg !14
  %t.1346 = load float, float addrspace(3)* %t.1345, align 4, !dbg !14
  %t.1347 = mul i64 %t.888, 16, !dbg !14
  %t.1348 = mul i64 0, 4, !dbg !14
  %t.1349 = add i64 %t.1347, %t.1348, !dbg !14
  %t.1350 = lshr i64 %t.1349, 2, !dbg !14
  %t.1351 = and i64 %t.1349, 3, !dbg !14
  %t.1352 = shl i64 %t.1350, 2, !dbg !14
  %t.1353 = add i64 %t.1352, %t.1351, !dbg !14
  %t.1354 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1353, !dbg !14
  %t.1355 = bitcast i8 addrspace(3)* %t.1354 to i1 addrspace(3)*, !dbg !14
  %t.1356 = load i1, i1 addrspace(3)* %t.1355, align 1, !dbg !14
  %t.1357 = fsub float %t.1335, %t.1346, !dbg !14
  %t.1358 = and i1 %t.1336, %t.1356, !dbg !14
  %t.1359 = call float @air.exp.f32(float %t.1357), !dbg !14
  %t.1360 = zext i1 %t.1358 to i32, !dbg !14
  %t.1361 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1362 = add i32 %t.1361, %t.1360, !dbg !14
  store i32 %t.1362, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1363 = add i64 %t.1233, 512, !dbg !14
  %t.1364 = add i64 %t.896, 4, !dbg !14
  %t.1365 = getelementptr float, float* %v.local, i64 %t.1364, !dbg !14
  %t.1366 = getelementptr i1, i1* %v.valid.local, i64 %t.1364, !dbg !14
  %t.1367 = load float, float* %t.1365, align 4, !dbg !14
  %t.1368 = load i1, i1* %t.1366, align 1, !dbg !14
  %t.1369 = mul i64 %t.888, 16, !dbg !14
  %t.1370 = mul i64 0, 4, !dbg !14
  %t.1371 = add i64 %t.1369, %t.1370, !dbg !14
  %t.1372 = lshr i64 %t.1371, 2, !dbg !14
  %t.1373 = and i64 %t.1371, 3, !dbg !14
  %t.1374 = shl i64 %t.1372, 2, !dbg !14
  %t.1375 = add i64 %t.1374, %t.1373, !dbg !14
  %t.1376 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1375, !dbg !14
  %t.1377 = bitcast i8 addrspace(3)* %t.1376 to float addrspace(3)*, !dbg !14
  %t.1378 = load float, float addrspace(3)* %t.1377, align 4, !dbg !14
  %t.1379 = mul i64 %t.888, 16, !dbg !14
  %t.1380 = mul i64 0, 4, !dbg !14
  %t.1381 = add i64 %t.1379, %t.1380, !dbg !14
  %t.1382 = lshr i64 %t.1381, 2, !dbg !14
  %t.1383 = and i64 %t.1381, 3, !dbg !14
  %t.1384 = shl i64 %t.1382, 2, !dbg !14
  %t.1385 = add i64 %t.1384, %t.1383, !dbg !14
  %t.1386 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1385, !dbg !14
  %t.1387 = bitcast i8 addrspace(3)* %t.1386 to i1 addrspace(3)*, !dbg !14
  %t.1388 = load i1, i1 addrspace(3)* %t.1387, align 1, !dbg !14
  %t.1389 = fsub float %t.1367, %t.1378, !dbg !14
  %t.1390 = and i1 %t.1368, %t.1388, !dbg !14
  %t.1391 = call float @air.exp.f32(float %t.1389), !dbg !14
  %t.1392 = zext i1 %t.1390 to i32, !dbg !14
  %t.1393 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1394 = add i32 %t.1393, %t.1392, !dbg !14
  store i32 %t.1394, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1395 = add i64 %t.1233, 640, !dbg !14
  %t.1396 = add i64 %t.896, 5, !dbg !14
  %t.1397 = getelementptr float, float* %v.local, i64 %t.1396, !dbg !14
  %t.1398 = getelementptr i1, i1* %v.valid.local, i64 %t.1396, !dbg !14
  %t.1399 = load float, float* %t.1397, align 4, !dbg !14
  %t.1400 = load i1, i1* %t.1398, align 1, !dbg !14
  %t.1401 = mul i64 %t.888, 16, !dbg !14
  %t.1402 = mul i64 0, 4, !dbg !14
  %t.1403 = add i64 %t.1401, %t.1402, !dbg !14
  %t.1404 = lshr i64 %t.1403, 2, !dbg !14
  %t.1405 = and i64 %t.1403, 3, !dbg !14
  %t.1406 = shl i64 %t.1404, 2, !dbg !14
  %t.1407 = add i64 %t.1406, %t.1405, !dbg !14
  %t.1408 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1407, !dbg !14
  %t.1409 = bitcast i8 addrspace(3)* %t.1408 to float addrspace(3)*, !dbg !14
  %t.1410 = load float, float addrspace(3)* %t.1409, align 4, !dbg !14
  %t.1411 = mul i64 %t.888, 16, !dbg !14
  %t.1412 = mul i64 0, 4, !dbg !14
  %t.1413 = add i64 %t.1411, %t.1412, !dbg !14
  %t.1414 = lshr i64 %t.1413, 2, !dbg !14
  %t.1415 = and i64 %t.1413, 3, !dbg !14
  %t.1416 = shl i64 %t.1414, 2, !dbg !14
  %t.1417 = add i64 %t.1416, %t.1415, !dbg !14
  %t.1418 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1417, !dbg !14
  %t.1419 = bitcast i8 addrspace(3)* %t.1418 to i1 addrspace(3)*, !dbg !14
  %t.1420 = load i1, i1 addrspace(3)* %t.1419, align 1, !dbg !14
  %t.1421 = fsub float %t.1399, %t.1410, !dbg !14
  %t.1422 = and i1 %t.1400, %t.1420, !dbg !14
  %t.1423 = call float @air.exp.f32(float %t.1421), !dbg !14
  %t.1424 = zext i1 %t.1422 to i32, !dbg !14
  %t.1425 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1426 = add i32 %t.1425, %t.1424, !dbg !14
  store i32 %t.1426, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1427 = add i64 %t.1233, 768, !dbg !14
  %t.1428 = add i64 %t.896, 6, !dbg !14
  %t.1429 = getelementptr float, float* %v.local, i64 %t.1428, !dbg !14
  %t.1430 = getelementptr i1, i1* %v.valid.local, i64 %t.1428, !dbg !14
  %t.1431 = load float, float* %t.1429, align 4, !dbg !14
  %t.1432 = load i1, i1* %t.1430, align 1, !dbg !14
  %t.1433 = mul i64 %t.888, 16, !dbg !14
  %t.1434 = mul i64 0, 4, !dbg !14
  %t.1435 = add i64 %t.1433, %t.1434, !dbg !14
  %t.1436 = lshr i64 %t.1435, 2, !dbg !14
  %t.1437 = and i64 %t.1435, 3, !dbg !14
  %t.1438 = shl i64 %t.1436, 2, !dbg !14
  %t.1439 = add i64 %t.1438, %t.1437, !dbg !14
  %t.1440 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1439, !dbg !14
  %t.1441 = bitcast i8 addrspace(3)* %t.1440 to float addrspace(3)*, !dbg !14
  %t.1442 = load float, float addrspace(3)* %t.1441, align 4, !dbg !14
  %t.1443 = mul i64 %t.888, 16, !dbg !14
  %t.1444 = mul i64 0, 4, !dbg !14
  %t.1445 = add i64 %t.1443, %t.1444, !dbg !14
  %t.1446 = lshr i64 %t.1445, 2, !dbg !14
  %t.1447 = and i64 %t.1445, 3, !dbg !14
  %t.1448 = shl i64 %t.1446, 2, !dbg !14
  %t.1449 = add i64 %t.1448, %t.1447, !dbg !14
  %t.1450 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1449, !dbg !14
  %t.1451 = bitcast i8 addrspace(3)* %t.1450 to i1 addrspace(3)*, !dbg !14
  %t.1452 = load i1, i1 addrspace(3)* %t.1451, align 1, !dbg !14
  %t.1453 = fsub float %t.1431, %t.1442, !dbg !14
  %t.1454 = and i1 %t.1432, %t.1452, !dbg !14
  %t.1455 = call float @air.exp.f32(float %t.1453), !dbg !14
  %t.1456 = zext i1 %t.1454 to i32, !dbg !14
  %t.1457 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1458 = add i32 %t.1457, %t.1456, !dbg !14
  store i32 %t.1458, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1459 = add i64 %t.1233, 896, !dbg !14
  %t.1460 = add i64 %t.896, 7, !dbg !14
  %t.1461 = getelementptr float, float* %v.local, i64 %t.1460, !dbg !14
  %t.1462 = getelementptr i1, i1* %v.valid.local, i64 %t.1460, !dbg !14
  %t.1463 = load float, float* %t.1461, align 4, !dbg !14
  %t.1464 = load i1, i1* %t.1462, align 1, !dbg !14
  %t.1465 = mul i64 %t.888, 16, !dbg !14
  %t.1466 = mul i64 0, 4, !dbg !14
  %t.1467 = add i64 %t.1465, %t.1466, !dbg !14
  %t.1468 = lshr i64 %t.1467, 2, !dbg !14
  %t.1469 = and i64 %t.1467, 3, !dbg !14
  %t.1470 = shl i64 %t.1468, 2, !dbg !14
  %t.1471 = add i64 %t.1470, %t.1469, !dbg !14
  %t.1472 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830 to i8 addrspace(3)*), i64 %t.1471, !dbg !14
  %t.1473 = bitcast i8 addrspace(3)* %t.1472 to float addrspace(3)*, !dbg !14
  %t.1474 = load float, float addrspace(3)* %t.1473, align 4, !dbg !14
  %t.1475 = mul i64 %t.888, 16, !dbg !14
  %t.1476 = mul i64 0, 4, !dbg !14
  %t.1477 = add i64 %t.1475, %t.1476, !dbg !14
  %t.1478 = lshr i64 %t.1477, 2, !dbg !14
  %t.1479 = and i64 %t.1477, 3, !dbg !14
  %t.1480 = shl i64 %t.1478, 2, !dbg !14
  %t.1481 = add i64 %t.1480, %t.1479, !dbg !14
  %t.1482 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.830.valid to i8 addrspace(3)*), i64 %t.1481, !dbg !14
  %t.1483 = bitcast i8 addrspace(3)* %t.1482 to i1 addrspace(3)*, !dbg !14
  %t.1484 = load i1, i1 addrspace(3)* %t.1483, align 1, !dbg !14
  %t.1485 = fsub float %t.1463, %t.1474, !dbg !14
  %t.1486 = and i1 %t.1464, %t.1484, !dbg !14
  %t.1487 = call float @air.exp.f32(float %t.1485), !dbg !14
  %t.1488 = zext i1 %t.1486 to i32, !dbg !14
  %t.1489 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1490 = add i32 %t.1489, %t.1488, !dbg !14
  store i32 %t.1490, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1491 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1492 = trunc i32 16 to i16, !dbg !14
  %t.1493 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1491, i16 %t.1492), !dbg !14
  %t.1494 = add i32 %t.1491, %t.1493, !dbg !14
  store i32 %t.1494, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1495 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1496 = trunc i32 8 to i16, !dbg !14
  %t.1497 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1495, i16 %t.1496), !dbg !14
  %t.1498 = add i32 %t.1495, %t.1497, !dbg !14
  store i32 %t.1498, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1499 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1500 = trunc i32 4 to i16, !dbg !14
  %t.1501 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1499, i16 %t.1500), !dbg !14
  %t.1502 = add i32 %t.1499, %t.1501, !dbg !14
  store i32 %t.1502, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1503 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1504 = trunc i32 2 to i16, !dbg !14
  %t.1505 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1503, i16 %t.1504), !dbg !14
  %t.1506 = add i32 %t.1503, %t.1505, !dbg !14
  store i32 %t.1506, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1507 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1508 = trunc i32 1 to i16, !dbg !14
  %t.1509 = call i32 @air.simd_shuffle_xor.i32(i32 %t.1507, i16 %t.1508), !dbg !14
  %t.1510 = add i32 %t.1507, %t.1509, !dbg !14
  store i32 %t.1510, i32* %krn.lane.acc.1235.slot, !dbg !14
  %t.1511 = lshr i32 %t.1234, 5, !dbg !14
  %t.1512 = and i32 %t.1234, 31, !dbg !14
  %t.1513 = icmp eq i32 %t.1512, 0, !dbg !14
  br i1 %t.1513, label %lane.lead.1514, label %lane.merged.1515, !dbg !14
lane.lead.1514:
  %t.1516 = mul i32 %t.1511, 4, !dbg !14
  %t.1517 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1516, !dbg !14
  %t.1518 = bitcast i8 addrspace(3)* %t.1517 to i32 addrspace(3)*, !dbg !14
  %t.1519 = load i32, i32* %krn.lane.acc.1235.slot, !dbg !14
  store i32 %t.1519, i32 addrspace(3)* %t.1518, align 4, !dbg !14
  br label %lane.merged.1515, !dbg !14
lane.merged.1515:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.1520 = mul i32 0, 4, !dbg !14
  %t.1521 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1520, !dbg !14
  %t.1522 = bitcast i8 addrspace(3)* %t.1521 to i32 addrspace(3)*, !dbg !14
  %t.1523 = load i32, i32 addrspace(3)* %t.1522, align 4, !dbg !14
  %t.1524 = mul i32 1, 4, !dbg !14
  %t.1525 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1524, !dbg !14
  %t.1526 = bitcast i8 addrspace(3)* %t.1525 to i32 addrspace(3)*, !dbg !14
  %t.1527 = load i32, i32 addrspace(3)* %t.1526, align 4, !dbg !14
  %t.1528 = add i32 %t.1523, %t.1527, !dbg !14
  %t.1529 = mul i32 2, 4, !dbg !14
  %t.1530 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1529, !dbg !14
  %t.1531 = bitcast i8 addrspace(3)* %t.1530 to i32 addrspace(3)*, !dbg !14
  %t.1532 = load i32, i32 addrspace(3)* %t.1531, align 4, !dbg !14
  %t.1533 = add i32 %t.1528, %t.1532, !dbg !14
  %t.1534 = mul i32 3, 4, !dbg !14
  %t.1535 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i32 %t.1534, !dbg !14
  %t.1536 = bitcast i8 addrspace(3)* %t.1535 to i32 addrspace(3)*, !dbg !14
  %t.1537 = load i32, i32 addrspace(3)* %t.1536, align 4, !dbg !14
  %t.1538 = add i32 %t.1533, %t.1537, !dbg !14
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !14
  %t.1539 = icmp ne i32 %t.1538, 0, !dbg !14
  %t.1540 = select i1 %t.1539, float %t.1222, float 0x0000000000000000, !dbg !14
  %t.1541 = mul i64 %t.888, 1, !dbg !14
  %t.1542 = add i64 %t.1541, %t.895, !dbg !14
  %t.1543 = getelementptr float, float* %krn.table.881.local, i64 %t.1542, !dbg !14
  store float %t.1540, float* %t.1543, align 4, !dbg !14
  %t.1544 = getelementptr i1, i1* %krn.table.881.valid.local, i64 %t.1542, !dbg !14
  store i1 %t.1539, i1* %t.1544, align 1, !dbg !14
  %t.1545 = load i64, i64* %krn.tile.axis.889.slot, !dbg !14
  %t.1546 = add i64 %t.1545, 1, !dbg !14
  store i64 %t.1546, i64* %krn.tile.axis.889.slot, !dbg !14
  br label %tile.head.890, !dbg !8
tile.end.892:
  %t.1547 = load i64, i64* %krn.tile.axis.882.slot, !dbg !14
  %t.1548 = add i64 %t.1547, 1, !dbg !14
  store i64 %t.1548, i64* %krn.tile.axis.882.slot, !dbg !14
  br label %tile.head.883, !dbg !8
tile.end.885:
  %t.1549 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !14
  %t.1550 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !14
  %t.1551 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !14
  %t.1552 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !14
  %t.1553 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !14
  %t.1554 = mul i32 %t.1550, %t.1552, !dbg !14
  %t.1555 = mul i32 %t.1551, %t.1552, !dbg !14
  %t.1556 = mul i32 %t.1555, %t.1553, !dbg !14
  %t.1557 = add i32 %t.1549, %t.1554, !dbg !14
  %t.1558 = add i32 %t.1557, %t.1556, !dbg !14
  %t.1559 = zext i32 %t.1558 to i64, !dbg !14
  store i64 0, i64* %krn.count.1560.slot, !dbg !14
  br label %count.head.1561, !dbg !14
count.head.1561:
  %t.1564 = load i64, i64* %krn.count.1560.slot, !dbg !14
  %t.1565 = icmp slt i64 %t.1564, 1, !dbg !14
  br i1 %t.1565, label %count.body.1562, label %count.end.1563, !dbg !14
count.body.1562:
  %t.1566 = load i64, i64* %krn.count.1560.slot, !dbg !14
  %t.1567 = mul i64 %t.1566, 128, !dbg !14
  %t.1568 = add i64 %t.1559, %t.1567, !dbg !14
  %t.1569 = icmp ult i64 %t.1568, 4, !dbg !14
  %t.1570 = select i1 %t.1569, i64 %t.1568, i64 3, !dbg !14
  %t.1571 = urem i64 %t.1570, 1, !dbg !14
  %t.1572 = udiv i64 %t.1570, 1, !dbg !14
  %t.1573 = getelementptr float, float* %s.local, i64 %t.1566, !dbg !14
  %t.1574 = getelementptr i1, i1* %s.valid.local, i64 %t.1566, !dbg !14
  %t.1575 = load float, float* %t.1573, align 4, !dbg !14
  %t.1576 = load i1, i1* %t.1574, align 1, !dbg !14
  %t.1577 = getelementptr float, float* %m.local, i64 %t.1566, !dbg !14
  %t.1578 = getelementptr i1, i1* %m.valid.local, i64 %t.1566, !dbg !14
  %t.1579 = load float, float* %t.1577, align 4, !dbg !14
  %t.1580 = load i1, i1* %t.1578, align 1, !dbg !14
  %t.1581 = getelementptr float, float* %m_new.local, i64 %t.1566, !dbg !14
  %t.1582 = getelementptr i1, i1* %m_new.valid.local, i64 %t.1566, !dbg !14
  %t.1583 = load float, float* %t.1581, align 4, !dbg !14
  %t.1584 = load i1, i1* %t.1582, align 1, !dbg !14
  %t.1585 = fsub float %t.1579, %t.1583, !dbg !14
  %t.1586 = and i1 %t.1580, %t.1584, !dbg !14
  %t.1587 = call float @air.exp.f32(float %t.1585), !dbg !14
  %t.1588 = fmul float %t.1575, %t.1587, !dbg !14
  %t.1589 = and i1 %t.1576, %t.1586, !dbg !14
  %t.1590 = mul i64 %t.1572, 1, !dbg !14
  %t.1591 = add i64 %t.1590, 0, !dbg !14
  %t.1592 = getelementptr float, float* %krn.table.881.local, i64 %t.1591, !dbg !14
  %t.1593 = getelementptr i1, i1* %krn.table.881.valid.local, i64 %t.1591, !dbg !14
  %t.1594 = load float, float* %t.1592, align 4, !dbg !14
  %t.1595 = load i1, i1* %t.1593, align 1, !dbg !14
  %t.1596 = fadd float %t.1588, %t.1594, !dbg !14
  %t.1597 = and i1 %t.1589, %t.1595, !dbg !14
  %t.1598 = getelementptr float, float* %s.local, i64 %t.1566, !dbg !14
  store float %t.1596, float* %t.1598, align 4, !dbg !14
  %t.1599 = getelementptr i1, i1* %s.valid.local, i64 %t.1566, !dbg !14
  store i1 %t.1597, i1* %t.1599, align 1, !dbg !14
  %t.1600 = load i64, i64* %krn.count.1560.slot, !dbg !14
  %t.1601 = add i64 %t.1600, 1, !dbg !14
  store i64 %t.1601, i64* %krn.count.1560.slot, !dbg !14
  br label %count.head.1561, !dbg !8
count.end.1563:
  %t.1602 = load i64, i64* %m_new.box0.low.slot, !dbg !15
  %t.1603 = load i64, i64* %m_new.box0.high.slot, !dbg !15
  %t.1604 = load i64, i64* %m_new.box1.low.slot, !dbg !15
  %t.1605 = load i64, i64* %m_new.box1.high.slot, !dbg !15
  store i64 %t.1602, i64* %m.box0.low.slot, !dbg !15
  store i64 %t.1603, i64* %m.box0.high.slot, !dbg !15
  store i64 %t.1604, i64* %m.box1.low.slot, !dbg !15
  store i64 %t.1605, i64* %m.box1.high.slot, !dbg !15
  %t.1606 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !15
  %t.1607 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !15
  %t.1608 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !15
  %t.1609 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !15
  %t.1610 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !15
  %t.1611 = mul i32 %t.1607, %t.1609, !dbg !15
  %t.1612 = mul i32 %t.1608, %t.1609, !dbg !15
  %t.1613 = mul i32 %t.1612, %t.1610, !dbg !15
  %t.1614 = add i32 %t.1606, %t.1611, !dbg !15
  %t.1615 = add i32 %t.1614, %t.1613, !dbg !15
  %t.1616 = zext i32 %t.1615 to i64, !dbg !15
  store i64 0, i64* %krn.count.1617.slot, !dbg !15
  br label %count.head.1618, !dbg !15
count.head.1618:
  %t.1621 = load i64, i64* %krn.count.1617.slot, !dbg !15
  %t.1622 = icmp slt i64 %t.1621, 1, !dbg !15
  br i1 %t.1622, label %count.body.1619, label %count.end.1620, !dbg !15
count.body.1619:
  %t.1623 = load i64, i64* %krn.count.1617.slot, !dbg !15
  %t.1624 = mul i64 %t.1623, 128, !dbg !15
  %t.1625 = add i64 %t.1616, %t.1624, !dbg !15
  %t.1626 = icmp ult i64 %t.1625, 4, !dbg !15
  %t.1627 = select i1 %t.1626, i64 %t.1625, i64 3, !dbg !15
  %t.1628 = urem i64 %t.1627, 1, !dbg !15
  %t.1629 = udiv i64 %t.1627, 1, !dbg !15
  %t.1630 = getelementptr float, float* %m_new.local, i64 %t.1623, !dbg !15
  %t.1631 = getelementptr i1, i1* %m_new.valid.local, i64 %t.1623, !dbg !15
  %t.1632 = load float, float* %t.1630, align 4, !dbg !15
  %t.1633 = load i1, i1* %t.1631, align 1, !dbg !15
  %t.1634 = getelementptr float, float* %m.local, i64 %t.1623, !dbg !15
  store float %t.1632, float* %t.1634, align 4, !dbg !15
  %t.1635 = getelementptr i1, i1* %m.valid.local, i64 %t.1623, !dbg !15
  store i1 %t.1633, i1* %t.1635, align 1, !dbg !15
  %t.1636 = load i64, i64* %krn.count.1617.slot, !dbg !15
  %t.1637 = add i64 %t.1636, 1, !dbg !15
  store i64 %t.1637, i64* %krn.count.1617.slot, !dbg !15
  br label %count.head.1618, !dbg !8
count.end.1620:
  %t.1638 = load i64, i64* %krn.count.58.slot, !dbg !15
  %t.1639 = add i64 %t.1638, 1024, !dbg !15
  store i64 %t.1639, i64* %krn.count.58.slot, !dbg !15
  br label %for.head.59, !dbg !15
for.end.61:
  store i64 0, i64* %krn.count.1640.slot, !dbg !16
  br label %for.head.1641, !dbg !16
for.head.1641:
  %t.1644 = load i64, i64* %krn.count.1640.slot, !dbg !16
  %t.1645 = icmp slt i64 %t.1644, %x_n1, !dbg !16
  br i1 %t.1645, label %for.body.1642, label %for.end.1643, !dbg !16
for.body.1642:
  %t.1646 = load i64, i64* %krn.count.1640.slot, !dbg !16
  store i64 %t.1646, i64* %cs_start_2.slot, !dbg !16
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !17
  %t.1648 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !17
  %t.1649 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !17
  %t.1650 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !17
  %t.1651 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !17
  %t.1652 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !17
  %t.1653 = mul i32 %t.1649, %t.1651, !dbg !17
  %t.1654 = mul i32 %t.1650, %t.1651, !dbg !17
  %t.1655 = mul i32 %t.1654, %t.1652, !dbg !17
  %t.1656 = add i32 %t.1648, %t.1653, !dbg !17
  %t.1657 = add i32 %t.1656, %t.1655, !dbg !17
  %t.1658 = zext i32 %t.1657 to i64, !dbg !17
  store i64 0, i64* %krn.count.1659.slot, !dbg !17
  br label %count.head.1660, !dbg !17
count.head.1660:
  %t.1663 = load i64, i64* %krn.count.1659.slot, !dbg !17
  %t.1664 = icmp slt i64 %t.1663, 1, !dbg !17
  br i1 %t.1664, label %count.body.1661, label %count.end.1662, !dbg !17
count.body.1661:
  %t.1665 = load i64, i64* %krn.count.1659.slot, !dbg !17
  %t.1666 = mul i64 %t.1665, 128, !dbg !17
  %t.1667 = add i64 %t.1658, %t.1666, !dbg !17
  %t.1668 = icmp ult i64 %t.1667, 4, !dbg !17
  %t.1669 = select i1 %t.1668, i64 %t.1667, i64 3, !dbg !17
  %t.1670 = urem i64 %t.1669, 1, !dbg !17
  %t.1671 = udiv i64 %t.1669, 1, !dbg !17
  %t.1672 = getelementptr float, float* %m.local, i64 %t.1665, !dbg !17
  %t.1673 = getelementptr i1, i1* %m.valid.local, i64 %t.1665, !dbg !17
  %t.1674 = load float, float* %t.1672, align 4, !dbg !17
  %t.1675 = load i1, i1* %t.1673, align 1, !dbg !17
  br i1 %t.1668, label %stage.store.1676, label %stage.skip.1677, !dbg !17
stage.store.1676:
  %t.1678 = mul i64 %t.1671, 16, !dbg !17
  %t.1679 = mul i64 %t.1670, 4, !dbg !17
  %t.1680 = add i64 %t.1678, %t.1679, !dbg !17
  %t.1681 = lshr i64 %t.1680, 2, !dbg !17
  %t.1682 = and i64 %t.1680, 3, !dbg !17
  %t.1683 = shl i64 %t.1681, 2, !dbg !17
  %t.1684 = add i64 %t.1683, %t.1682, !dbg !17
  %t.1685 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1647 to i8 addrspace(3)*), i64 %t.1684, !dbg !17
  %t.1686 = bitcast i8 addrspace(3)* %t.1685 to float addrspace(3)*, !dbg !17
  store float %t.1674, float addrspace(3)* %t.1686, align 4, !dbg !17
  %t.1687 = mul i64 %t.1671, 16, !dbg !17
  %t.1688 = mul i64 %t.1670, 4, !dbg !17
  %t.1689 = add i64 %t.1687, %t.1688, !dbg !17
  %t.1690 = lshr i64 %t.1689, 2, !dbg !17
  %t.1691 = and i64 %t.1689, 3, !dbg !17
  %t.1692 = shl i64 %t.1690, 2, !dbg !17
  %t.1693 = add i64 %t.1692, %t.1691, !dbg !17
  %t.1694 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1647.valid to i8 addrspace(3)*), i64 %t.1693, !dbg !17
  %t.1695 = bitcast i8 addrspace(3)* %t.1694 to i1 addrspace(3)*, !dbg !17
  store i1 %t.1675, i1 addrspace(3)* %t.1695, align 1, !dbg !17
  br label %stage.skip.1677, !dbg !17
stage.skip.1677:
  %t.1696 = load i64, i64* %krn.count.1659.slot, !dbg !17
  %t.1697 = add i64 %t.1696, 1, !dbg !17
  store i64 %t.1697, i64* %krn.count.1659.slot, !dbg !17
  br label %count.head.1660, !dbg !8
count.end.1662:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !17
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !17
  %t.1699 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !17
  %t.1700 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !17
  %t.1701 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !17
  %t.1702 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !17
  %t.1703 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !17
  %t.1704 = mul i32 %t.1700, %t.1702, !dbg !17
  %t.1705 = mul i32 %t.1701, %t.1702, !dbg !17
  %t.1706 = mul i32 %t.1705, %t.1703, !dbg !17
  %t.1707 = add i32 %t.1699, %t.1704, !dbg !17
  %t.1708 = add i32 %t.1707, %t.1706, !dbg !17
  %t.1709 = zext i32 %t.1708 to i64, !dbg !17
  store i64 0, i64* %krn.count.1710.slot, !dbg !17
  br label %count.head.1711, !dbg !17
count.head.1711:
  %t.1714 = load i64, i64* %krn.count.1710.slot, !dbg !17
  %t.1715 = icmp slt i64 %t.1714, 1, !dbg !17
  br i1 %t.1715, label %count.body.1712, label %count.end.1713, !dbg !17
count.body.1712:
  %t.1716 = load i64, i64* %krn.count.1710.slot, !dbg !17
  %t.1717 = mul i64 %t.1716, 128, !dbg !17
  %t.1718 = add i64 %t.1709, %t.1717, !dbg !17
  %t.1719 = icmp ult i64 %t.1718, 4, !dbg !17
  %t.1720 = select i1 %t.1719, i64 %t.1718, i64 3, !dbg !17
  %t.1721 = urem i64 %t.1720, 1, !dbg !17
  %t.1722 = udiv i64 %t.1720, 1, !dbg !17
  %t.1723 = getelementptr float, float* %s.local, i64 %t.1716, !dbg !17
  %t.1724 = getelementptr i1, i1* %s.valid.local, i64 %t.1716, !dbg !17
  %t.1725 = load float, float* %t.1723, align 4, !dbg !17
  %t.1726 = load i1, i1* %t.1724, align 1, !dbg !17
  br i1 %t.1719, label %stage.store.1727, label %stage.skip.1728, !dbg !17
stage.store.1727:
  %t.1729 = mul i64 %t.1722, 16, !dbg !17
  %t.1730 = mul i64 %t.1721, 4, !dbg !17
  %t.1731 = add i64 %t.1729, %t.1730, !dbg !17
  %t.1732 = lshr i64 %t.1731, 2, !dbg !17
  %t.1733 = and i64 %t.1731, 3, !dbg !17
  %t.1734 = shl i64 %t.1732, 2, !dbg !17
  %t.1735 = add i64 %t.1734, %t.1733, !dbg !17
  %t.1736 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1698 to i8 addrspace(3)*), i64 %t.1735, !dbg !17
  %t.1737 = bitcast i8 addrspace(3)* %t.1736 to float addrspace(3)*, !dbg !17
  store float %t.1725, float addrspace(3)* %t.1737, align 4, !dbg !17
  %t.1738 = mul i64 %t.1722, 16, !dbg !17
  %t.1739 = mul i64 %t.1721, 4, !dbg !17
  %t.1740 = add i64 %t.1738, %t.1739, !dbg !17
  %t.1741 = lshr i64 %t.1740, 2, !dbg !17
  %t.1742 = and i64 %t.1740, 3, !dbg !17
  %t.1743 = shl i64 %t.1741, 2, !dbg !17
  %t.1744 = add i64 %t.1743, %t.1742, !dbg !17
  %t.1745 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1698.valid to i8 addrspace(3)*), i64 %t.1744, !dbg !17
  %t.1746 = bitcast i8 addrspace(3)* %t.1745 to i1 addrspace(3)*, !dbg !17
  store i1 %t.1726, i1 addrspace(3)* %t.1746, align 1, !dbg !17
  br label %stage.skip.1728, !dbg !17
stage.skip.1728:
  %t.1747 = load i64, i64* %krn.count.1710.slot, !dbg !17
  %t.1748 = add i64 %t.1747, 1, !dbg !17
  store i64 %t.1748, i64* %krn.count.1710.slot, !dbg !17
  br label %count.head.1711, !dbg !8
count.end.1713:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !17
  %t.1749 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !17
  %t.1750 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !17
  %t.1751 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !17
  %t.1752 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !17
  %t.1753 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !17
  %t.1754 = mul i32 %t.1750, %t.1752, !dbg !17
  %t.1755 = mul i32 %t.1751, %t.1752, !dbg !17
  %t.1756 = mul i32 %t.1755, %t.1753, !dbg !17
  %t.1757 = add i32 %t.1749, %t.1754, !dbg !17
  %t.1758 = add i32 %t.1757, %t.1756, !dbg !17
  %t.1759 = zext i32 %t.1758 to i64, !dbg !17
  store i64 0, i64* %krn.count.1760.slot, !dbg !17
  br label %count.head.1761, !dbg !17
count.head.1761:
  %t.1764 = load i64, i64* %krn.count.1760.slot, !dbg !17
  %t.1765 = icmp slt i64 %t.1764, 32, !dbg !17
  br i1 %t.1765, label %count.body.1762, label %count.end.1763, !dbg !17
count.body.1762:
  %t.1766 = load i64, i64* %krn.count.1760.slot, !dbg !17
  %t.1767 = mul i64 %t.1766, 128, !dbg !17
  %t.1768 = add i64 %t.1759, %t.1767, !dbg !17
  %t.1769 = icmp ult i64 %t.1768, 4096, !dbg !17
  %t.1770 = select i1 %t.1769, i64 %t.1768, i64 4095, !dbg !17
  %t.1771 = urem i64 %t.1770, 1024, !dbg !17
  %t.1772 = udiv i64 %t.1770, 1024, !dbg !17
  %t.1773 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !17
  %t.1774 = zext i32 %t.1773 to i64, !dbg !17
  %t.1775 = mul i64 %t.1774, 4, !dbg !17
  %t.1776 = add i64 %t.1775, %t.1772, !dbg !17
  %t.1777 = icmp ult i64 %t.1776, %x_n0, !dbg !17
  %t.1778 = load i64, i64* %cs_start_2.slot, !dbg !17
  %t.1779 = add i64 %t.1778, %t.1771, !dbg !17
  %t.1780 = icmp ult i64 %t.1779, %x_n1, !dbg !17
  %t.1781 = and i1 %t.1777, %t.1780, !dbg !17
  %t.1785 = load i1, i1* %krn.failed.slot, !dbg !17
  %t.1786 = load i1, i1* %krn.masked.slot, !dbg !17
  %t.1787 = or i1 %t.1785, %t.1786, !dbg !17
  br i1 %t.1787, label %suppressed.1783, label %unfailed.1782, !dbg !17
unfailed.1782:
  br i1 %t.1781, label %tile.load.1788, label %tile.miss.1789, !dbg !17
tile.load.1788:
  %t.1791 = mul i64 %t.1776, %x_s0, !dbg !17
  %t.1792 = add i64 %x_off, %t.1791, !dbg !17
  %t.1793 = mul i64 %t.1779, %x_s1, !dbg !17
  %t.1794 = add i64 %t.1792, %t.1793, !dbg !17
  %t.1795 = mul i64 %t.1794, 4, !dbg !17
  %t.1796 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.1795, !dbg !17
  %t.1797 = bitcast i8 addrspace(1)* %t.1796 to float addrspace(1)*, !dbg !17
  %t.1798 = load float, float addrspace(1)* %t.1797, align 4, !dbg !17
  br label %tile.end.1790, !dbg !17
tile.miss.1789:
  br label %tile.end.1790, !dbg !17
tile.end.1790:
  %t.1799 = phi float [ %t.1798, %tile.load.1788 ], [ 0x0000000000000000, %tile.miss.1789 ], !dbg !17
  br label %joined.1784, !dbg !17
suppressed.1783:
  br label %joined.1784, !dbg !17
joined.1784:
  %t.1800 = phi float [ %t.1799, %tile.end.1790 ], [ 0x0000000000000000, %suppressed.1783 ], !dbg !17
  %t.1801 = mul i64 %t.1772, 16, !dbg !17
  %t.1802 = mul i64 0, 4, !dbg !17
  %t.1803 = add i64 %t.1801, %t.1802, !dbg !17
  %t.1804 = lshr i64 %t.1803, 2, !dbg !17
  %t.1805 = and i64 %t.1803, 3, !dbg !17
  %t.1806 = shl i64 %t.1804, 2, !dbg !17
  %t.1807 = add i64 %t.1806, %t.1805, !dbg !17
  %t.1808 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1647 to i8 addrspace(3)*), i64 %t.1807, !dbg !17
  %t.1809 = bitcast i8 addrspace(3)* %t.1808 to float addrspace(3)*, !dbg !17
  %t.1810 = load float, float addrspace(3)* %t.1809, align 4, !dbg !17
  %t.1811 = mul i64 %t.1772, 16, !dbg !17
  %t.1812 = mul i64 0, 4, !dbg !17
  %t.1813 = add i64 %t.1811, %t.1812, !dbg !17
  %t.1814 = lshr i64 %t.1813, 2, !dbg !17
  %t.1815 = and i64 %t.1813, 3, !dbg !17
  %t.1816 = shl i64 %t.1814, 2, !dbg !17
  %t.1817 = add i64 %t.1816, %t.1815, !dbg !17
  %t.1818 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1647.valid to i8 addrspace(3)*), i64 %t.1817, !dbg !17
  %t.1819 = bitcast i8 addrspace(3)* %t.1818 to i1 addrspace(3)*, !dbg !17
  %t.1820 = load i1, i1 addrspace(3)* %t.1819, align 1, !dbg !17
  %t.1821 = fsub float %t.1800, %t.1810, !dbg !17
  %t.1822 = and i1 %t.1781, %t.1820, !dbg !17
  %t.1823 = call float @air.exp.f32(float %t.1821), !dbg !17
  %t.1824 = mul i64 %t.1772, 16, !dbg !17
  %t.1825 = mul i64 0, 4, !dbg !17
  %t.1826 = add i64 %t.1824, %t.1825, !dbg !17
  %t.1827 = lshr i64 %t.1826, 2, !dbg !17
  %t.1828 = and i64 %t.1826, 3, !dbg !17
  %t.1829 = shl i64 %t.1827, 2, !dbg !17
  %t.1830 = add i64 %t.1829, %t.1828, !dbg !17
  %t.1831 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1698 to i8 addrspace(3)*), i64 %t.1830, !dbg !17
  %t.1832 = bitcast i8 addrspace(3)* %t.1831 to float addrspace(3)*, !dbg !17
  %t.1833 = load float, float addrspace(3)* %t.1832, align 4, !dbg !17
  %t.1834 = mul i64 %t.1772, 16, !dbg !17
  %t.1835 = mul i64 0, 4, !dbg !17
  %t.1836 = add i64 %t.1834, %t.1835, !dbg !17
  %t.1837 = lshr i64 %t.1836, 2, !dbg !17
  %t.1838 = and i64 %t.1836, 3, !dbg !17
  %t.1839 = shl i64 %t.1837, 2, !dbg !17
  %t.1840 = add i64 %t.1839, %t.1838, !dbg !17
  %t.1841 = getelementptr i8, i8 addrspace(3)* bitcast ([64 x i8] addrspace(3)* @krn.stage.1698.valid to i8 addrspace(3)*), i64 %t.1840, !dbg !17
  %t.1842 = bitcast i8 addrspace(3)* %t.1841 to i1 addrspace(3)*, !dbg !17
  %t.1843 = load i1, i1 addrspace(3)* %t.1842, align 1, !dbg !17
  %t.1844 = fdiv float %t.1823, %t.1833, !dbg !17
  %t.1845 = and i1 %t.1822, %t.1843, !dbg !17
  %t.1846 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !17
  %t.1847 = zext i32 %t.1846 to i64, !dbg !17
  %t.1848 = mul i64 %t.1847, 4, !dbg !17
  %t.1849 = add i64 %t.1848, %t.1772, !dbg !17
  %t.1850 = icmp ult i64 %t.1849, %y_n0, !dbg !17
  %t.1851 = load i64, i64* %cs_start_2.slot, !dbg !17
  %t.1852 = add i64 %t.1851, %t.1771, !dbg !17
  %t.1853 = icmp ult i64 %t.1852, %y_n1, !dbg !17
  %t.1854 = and i1 %t.1845, %t.1769, !dbg !17
  %t.1855 = and i1 %t.1854, %t.1850, !dbg !17
  %t.1856 = and i1 %t.1855, %t.1853, !dbg !17
  br i1 %t.1856, label %guard.taken.1857, label %guard.skip.1858, !dbg !17
guard.taken.1857:
  %t.1861 = load i1, i1* %krn.failed.slot, !dbg !17
  %t.1862 = load i1, i1* %krn.masked.slot, !dbg !17
  %t.1863 = or i1 %t.1861, %t.1862, !dbg !17
  br i1 %t.1863, label %suppressed.1860, label %unfailed.1859, !dbg !17
unfailed.1859:
  %t.1864 = mul i64 %t.1849, %y_s0, !dbg !17
  %t.1865 = add i64 %y_off, %t.1864, !dbg !17
  %t.1866 = mul i64 %t.1852, %y_s1, !dbg !17
  %t.1867 = add i64 %t.1865, %t.1866, !dbg !17
  %t.1868 = mul i64 %t.1867, 4, !dbg !17
  %t.1869 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.1868, !dbg !17
  %t.1870 = bitcast i8 addrspace(1)* %t.1869 to float addrspace(1)*, !dbg !17
  store float %t.1844, float addrspace(1)* %t.1870, align 4, !dbg !17
  br label %suppressed.1860, !dbg !17
suppressed.1860:
  br label %guard.skip.1858, !dbg !17
guard.skip.1858:
  %t.1871 = load i64, i64* %krn.count.1760.slot, !dbg !17
  %t.1872 = add i64 %t.1871, 1, !dbg !17
  store i64 %t.1872, i64* %krn.count.1760.slot, !dbg !17
  br label %count.head.1761, !dbg !8
count.end.1763:
  %t.1873 = load i64, i64* %krn.count.1640.slot, !dbg !17
  %t.1874 = add i64 %t.1873, 1024, !dbg !17
  store i64 %t.1874, i64* %krn.count.1640.slot, !dbg !17
  br label %for.head.1641, !dbg !17
for.end.1643:
  br label %return, !dbg !6
return:
  %t.1877 = load i1, i1* %krn.failed.slot, !dbg !6
  br i1 %t.1877, label %report.1875, label %done.1876, !dbg !6
report.1875:
  %t.1878 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !6
  %t.1879 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !6
  %t.1880 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !6
  %t.1881 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !6
  %t.1882 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !6
  %t.1883 = mul i32 %t.1879, %t.1881, !dbg !6
  %t.1884 = mul i32 %t.1880, %t.1881, !dbg !6
  %t.1885 = mul i32 %t.1884, %t.1882, !dbg !6
  %t.1886 = add i32 %t.1878, %t.1883, !dbg !6
  %t.1887 = add i32 %t.1886, %t.1885, !dbg !6
  %t.1888 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !6
  %t.1889 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !6
  %t.1890 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !6
  %t.1891 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !6
  %t.1892 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !6
  %t.1893 = mul i32 %t.1889, %t.1891, !dbg !6
  %t.1894 = mul i32 %t.1890, %t.1891, !dbg !6
  %t.1895 = mul i32 %t.1894, %t.1892, !dbg !6
  %t.1896 = add i32 %t.1888, %t.1893, !dbg !6
  %t.1897 = add i32 %t.1896, %t.1895, !dbg !6
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.1887, i32 %t.1897), !dbg !6
  br label %done.1876, !dbg !6
done.1876:
  ret void, !dbg !6
}
!air.kernel = !{!28}
!air.version = !{!29}
!air.language_version = !{!30}
!air.compile_options = !{!31, !32}
!llvm.module.flags = !{!33, !34, !35, !36, !37, !38, !39}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_023_softmax/_krn_fast.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_023_softmax")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "softmax_rows", scope: !1, file: !1, line: 16, type: !4, scopeLine: 16, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 16, column: 1, scope: !5)
!7 = !DILocation(line: 19, column: 5, scope: !5)
!8 = !DILocation(line: 0, scope: !5)
!9 = !DILocation(line: 20, column: 5, scope: !5)
!10 = !DILocation(line: 21, column: 5, scope: !5)
!11 = !DILocation(line: 22, column: 9, scope: !5)
!12 = !DILocation(line: 23, column: 31, scope: !5)
!13 = !DILocation(line: 23, column: 9, scope: !5)
!14 = !DILocation(line: 24, column: 9, scope: !5)
!15 = !DILocation(line: 25, column: 9, scope: !5)
!16 = !DILocation(line: 26, column: 5, scope: !5)
!17 = !DILocation(line: 27, column: 9, scope: !5)
!18 = !{}
!19 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!20 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!21 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!22 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!23 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!24 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!25 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!26 = !{i32 7, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!27 = !{!19, !20, !21, !22, !23, !24, !25, !26}
!28 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @softmax_rows, !18, !27}
!29 = !{i32 2, i32 9, i32 0}
!30 = !{!"Metal", i32 4, i32 1, i32 0}
!31 = !{!"air.compile.denorms_disable"}
!32 = !{!"air.compile.fast_math_disable"}
!33 = !{i32 1, !"wchar_size", i32 4}
!34 = !{i32 7, !"air.max_device_buffers", i32 31}
!35 = !{i32 7, !"air.max_constant_buffers", i32 31}
!36 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!37 = !{i32 7, !"air.max_textures", i32 128}
!38 = !{i32 7, !"air.max_read_write_textures", i32 8}
!39 = !{i32 7, !"air.max_samplers", i32 16}
