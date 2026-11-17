; krn 0.0.1, kernel cumsum_rows-97164da5, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@shared.shared0 = internal addrspace(3) global [32 x float] undef, align 16
@shared.shared1 = internal addrspace(3) global [32 x float] undef, align 16
declare i32 @air.simd_shuffle_up.i32(i32, i16)
declare void @air.wg.barrier(i32, i32, i32)
declare i32 @air.simd_shuffle_xor.i32(i32, i16)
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

define void @cumsum_rows(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(1)* %krn.err, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) !dbg !5 {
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
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 5
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 6
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 9
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s1 = add i64 0, 1
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %krn.record.slot = alloca %krn.record, !dbg !6
  %krn.failed.slot = alloca i1, !dbg !6
  %krn.masked.slot = alloca i1, !dbg !6
  %row.slot = alloca i32, !dbg !6
  %carry.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %start.slot = alloca i64, !dbg !6
  %krn.count.11.slot = alloca i64, !dbg !6
  %i.slot = alloca i32, !dbg !6
  %value.slot = alloca float, !dbg !6
  %x_2.slot = alloca float, !dbg !6
  %x_3.slot = alloca float, !dbg !6
  %x_4.slot = alloca float, !dbg !6
  %x_5.slot = alloca float, !dbg !6
  %x_6.slot = alloca float, !dbg !6
  %y.slot = alloca float, !dbg !6
  %a.slot = alloca float, !dbg !6
  %b.slot = alloca float, !dbg !6
  %x_7.slot = alloca float, !dbg !6
  %a_2.slot = alloca float, !dbg !6
  %b_2.slot = alloca float, !dbg !6
  %x_8.slot = alloca float, !dbg !6
  %a_3.slot = alloca float, !dbg !6
  %b_3.slot = alloca float, !dbg !6
  %x_9.slot = alloca float, !dbg !6
  %a_4.slot = alloca float, !dbg !6
  %b_4.slot = alloca float, !dbg !6
  %x_10.slot = alloca float, !dbg !6
  %a_5.slot = alloca float, !dbg !6
  %b_5.slot = alloca float, !dbg !6
  %carry_2.slot = alloca float, !dbg !6
  %_stop_3_2.slot = alloca i32, !dbg !6
  %w.slot = alloca i32, !dbg !6
  %krn.count.378.slot = alloca i64, !dbg !6
  %a_6.slot = alloca float, !dbg !6
  %b_6.slot = alloca float, !dbg !6
  %a_7.slot = alloca float, !dbg !6
  %b_7.slot = alloca float, !dbg !6
  %scan.slot = alloca float, !dbg !6
  %x_11.slot = alloca float, !dbg !6
  %x_12.slot = alloca float, !dbg !6
  %x_13.slot = alloca float, !dbg !6
  %a_8.slot = alloca float, !dbg !6
  %b_8.slot = alloca float, !dbg !6
  %x_14.slot = alloca float, !dbg !6
  %a_9.slot = alloca float, !dbg !6
  %b_9.slot = alloca float, !dbg !6
  %x_15.slot = alloca float, !dbg !6
  %a_10.slot = alloca float, !dbg !6
  %b_10.slot = alloca float, !dbg !6
  %x_16.slot = alloca float, !dbg !6
  %a_11.slot = alloca float, !dbg !6
  %b_11.slot = alloca float, !dbg !6
  %x_17.slot = alloca float, !dbg !6
  %a_12.slot = alloca float, !dbg !6
  %b_12.slot = alloca float, !dbg !6
  %_stop_4_2.slot = alloca i32, !dbg !6
  %w_2.slot = alloca i32, !dbg !6
  %krn.count.566.slot = alloca i64, !dbg !6
  %a_13.slot = alloca float, !dbg !6
  %b_13.slot = alloca float, !dbg !6
  store i1 false, i1* %krn.failed.slot, !dbg !6
  store i1 false, i1* %krn.masked.slot, !dbg !6
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !7
  %t.2 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !7
  %t.3 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !7
  %t.4 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.5 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  store i32 %t.10, i32* %row.slot, !dbg !7
  store float 0x0000000000000000, float* %carry.slot, !dbg !8
  store i64 %x_n1, i64* %_stop_2.slot, !dbg !9
  store i64 0, i64* %krn.count.11.slot, !dbg !9
  %t.12 = load i64, i64* %_stop_2.slot, !dbg !9
  br label %for.head.13, !dbg !9
for.head.13:
  %t.16 = load i64, i64* %krn.count.11.slot, !dbg !9
  %t.17 = icmp slt i64 %t.16, %t.12, !dbg !9
  br i1 %t.17, label %for.body.14, label %for.end.15, !dbg !9
for.body.14:
  %t.18 = load i64, i64* %krn.count.11.slot, !dbg !9
  store i64 %t.18, i64* %start.slot, !dbg !9
  %t.19 = load i64, i64* %start.slot, !dbg !10
  %t.20 = trunc i64 %t.19 to i32, !dbg !10
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !10
  %t.22 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !10
  %t.23 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !10
  %t.24 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !10
  %t.25 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !10
  %t.26 = mul i32 %t.22, %t.24, !dbg !10
  %t.27 = mul i32 %t.23, %t.24, !dbg !10
  %t.28 = mul i32 %t.27, %t.25, !dbg !10
  %t.29 = add i32 %t.21, %t.26, !dbg !10
  %t.30 = add i32 %t.29, %t.28, !dbg !10
  %t.31 = add i32 %t.20, %t.30, !dbg !10
  store i32 %t.31, i32* %i.slot, !dbg !10
  %t.32 = load i32, i32* %i.slot, !dbg !11
  %t.33 = trunc i64 %x_n1 to i32, !dbg !11
  %t.34 = icmp ult i32 %t.32, %t.33, !dbg !11
  br i1 %t.34, label %select.then.35, label %select.else.36, !dbg !11
select.then.35:
  %t.38 = load i32, i32* %row.slot, !dbg !11
  %t.39 = zext i32 %t.38 to i64, !dbg !11
  %t.40 = load i32, i32* %i.slot, !dbg !11
  %t.41 = zext i32 %t.40 to i64, !dbg !11
  %t.45 = load i1, i1* %krn.failed.slot, !dbg !11
  %t.46 = load i1, i1* %krn.masked.slot, !dbg !11
  %t.47 = or i1 %t.45, %t.46, !dbg !11
  br i1 %t.47, label %suppressed.43, label %unfailed.42, !dbg !11
unfailed.42:
  %t.48 = mul i64 %t.39, %x_s0, !dbg !11
  %t.49 = add i64 %x_off, %t.48, !dbg !11
  %t.50 = mul i64 %t.41, %x_s1, !dbg !11
  %t.51 = add i64 %t.49, %t.50, !dbg !11
  %t.52 = mul i64 %t.51, 4, !dbg !11
  %t.53 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.52, !dbg !11
  %t.54 = bitcast i8 addrspace(1)* %t.53 to float addrspace(1)*, !dbg !11
  %t.55 = load float, float addrspace(1)* %t.54, align 4, !dbg !11
  br label %joined.44, !dbg !11
suppressed.43:
  br label %joined.44, !dbg !11
joined.44:
  %t.56 = phi float [ %t.55, %unfailed.42 ], [ 0x0000000000000000, %suppressed.43 ], !dbg !11
  br label %select.end.37, !dbg !11
select.else.36:
  br label %select.end.37, !dbg !11
select.end.37:
  %t.57 = phi float [ %t.56, %joined.44 ], [ 0x0000000000000000, %select.else.36 ], !dbg !11
  store float %t.57, float* %value.slot, !dbg !11
  %t.58 = load float, float* %value.slot, !dbg !12
  store float %t.58, float* %x_2.slot, !dbg !12
  %t.59 = load float, float* %x_2.slot, !dbg !15
  store float %t.59, float* %x_3.slot, !dbg !15
  %t.60 = load float, float* %x_3.slot, !dbg !16
  store float %t.60, float* %x_2.slot, !dbg !16
  %t.61 = load float, float* %x_2.slot, !dbg !17
  store float %t.61, float* %x_4.slot, !dbg !17
  %t.62 = load float, float* %x_4.slot, !dbg !18
  store float %t.62, float* %x_5.slot, !dbg !18
  %t.63 = load float, float* %x_5.slot, !dbg !19
  store float %t.63, float* %x_4.slot, !dbg !19
  %t.64 = load float, float* %x_4.slot, !dbg !20
  store float %t.64, float* %x_6.slot, !dbg !20
  %t.65 = load float, float* %x_6.slot, !dbg !21
  %t.66 = bitcast float %t.65 to i32, !dbg !21
  %t.67 = trunc i32 1 to i16, !dbg !21
  %t.68 = call i32 @air.simd_shuffle_up.i32(i32 %t.66, i16 %t.67), !dbg !21
  %t.69 = bitcast i32 %t.68 to float, !dbg !21
  store float %t.69, float* %y.slot, !dbg !21
  %t.70 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.70, label %if.then.71, label %if.else.72, !dbg !22
if.then.71:
  %t.76 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.77 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.78 = or i1 %t.76, %t.77, !dbg !22
  br i1 %t.78, label %raise.held.75, label %raise.record.74, !dbg !22
raise.record.74:
  %t.81 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.82 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.83 = or i1 %t.81, %t.82, !dbg !22
  br i1 %t.83, label %record.done.80, label %record.write.79, !dbg !22
record.write.79:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !22
  %t.84 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, i16* %t.84, !dbg !22
  %t.85 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, i16* %t.85, !dbg !22
  %t.86 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, i8* %t.86, !dbg !22
  %t.87 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, i64* %t.87, !dbg !22
  br label %link.done.88, !dbg !22
link.done.88:
  store i1 true, i1* %krn.failed.slot, !dbg !22
  br label %record.done.80, !dbg !22
record.done.80:
  br label %return, !dbg !22
raise.held.75:
  br label %if.end.73, !dbg !22
if.else.72:
  br label %if.end.73, !dbg !22
if.end.73:
  %t.89 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !23
  %t.90 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !23
  %t.91 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !23
  %t.92 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !23
  %t.93 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !23
  %t.94 = mul i32 %t.90, %t.92, !dbg !23
  %t.95 = mul i32 %t.91, %t.92, !dbg !23
  %t.96 = mul i32 %t.95, %t.93, !dbg !23
  %t.97 = add i32 %t.89, %t.94, !dbg !23
  %t.98 = add i32 %t.97, %t.96, !dbg !23
  %t.99 = urem i32 %t.98, 32, !dbg !23
  %t.100 = icmp eq i32 32, 0, !dbg !23
  %t.101 = select i1 %t.100, i32 1, i32 32, !dbg !23
  %t.102 = urem i32 %t.99, %t.101, !dbg !23
  %t.103 = icmp uge i32 %t.102, 1, !dbg !23
  br i1 %t.103, label %if.then.104, label %if.else.105, !dbg !23
if.then.104:
  %t.107 = load float, float* %y.slot, !dbg !24
  store float %t.107, float* %a.slot, !dbg !24
  %t.108 = load float, float* %x_4.slot, !dbg !25
  store float %t.108, float* %b.slot, !dbg !25
  %t.109 = load float, float* %a.slot, !dbg !26
  %t.110 = load float, float* %b.slot, !dbg !26
  %t.111 = fadd float %t.109, %t.110, !dbg !26
  store float %t.111, float* %x_4.slot, !dbg !26
  br label %if.end.106, !dbg !26
if.else.105:
  br label %if.end.106, !dbg !23
if.end.106:
  %t.112 = load float, float* %x_4.slot, !dbg !20
  store float %t.112, float* %x_7.slot, !dbg !20
  %t.113 = load float, float* %x_7.slot, !dbg !21
  %t.114 = bitcast float %t.113 to i32, !dbg !21
  %t.115 = trunc i32 2 to i16, !dbg !21
  %t.116 = call i32 @air.simd_shuffle_up.i32(i32 %t.114, i16 %t.115), !dbg !21
  %t.117 = bitcast i32 %t.116 to float, !dbg !21
  store float %t.117, float* %y.slot, !dbg !21
  %t.118 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.118, label %if.then.119, label %if.else.120, !dbg !22
if.then.119:
  %t.124 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.125 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.126 = or i1 %t.124, %t.125, !dbg !22
  br i1 %t.126, label %raise.held.123, label %raise.record.122, !dbg !22
raise.record.122:
  %t.129 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.130 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.131 = or i1 %t.129, %t.130, !dbg !22
  br i1 %t.131, label %record.done.128, label %record.write.127, !dbg !22
record.write.127:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !22
  %t.132 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, i16* %t.132, !dbg !22
  %t.133 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, i16* %t.133, !dbg !22
  %t.134 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, i8* %t.134, !dbg !22
  %t.135 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, i64* %t.135, !dbg !22
  br label %link.done.136, !dbg !22
link.done.136:
  store i1 true, i1* %krn.failed.slot, !dbg !22
  br label %record.done.128, !dbg !22
record.done.128:
  br label %return, !dbg !22
raise.held.123:
  br label %if.end.121, !dbg !22
if.else.120:
  br label %if.end.121, !dbg !22
if.end.121:
  %t.137 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !23
  %t.138 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !23
  %t.139 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !23
  %t.140 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !23
  %t.141 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !23
  %t.142 = mul i32 %t.138, %t.140, !dbg !23
  %t.143 = mul i32 %t.139, %t.140, !dbg !23
  %t.144 = mul i32 %t.143, %t.141, !dbg !23
  %t.145 = add i32 %t.137, %t.142, !dbg !23
  %t.146 = add i32 %t.145, %t.144, !dbg !23
  %t.147 = urem i32 %t.146, 32, !dbg !23
  %t.148 = icmp eq i32 32, 0, !dbg !23
  %t.149 = select i1 %t.148, i32 1, i32 32, !dbg !23
  %t.150 = urem i32 %t.147, %t.149, !dbg !23
  %t.151 = icmp uge i32 %t.150, 2, !dbg !23
  br i1 %t.151, label %if.then.152, label %if.else.153, !dbg !23
if.then.152:
  %t.155 = load float, float* %y.slot, !dbg !24
  store float %t.155, float* %a_2.slot, !dbg !24
  %t.156 = load float, float* %x_4.slot, !dbg !25
  store float %t.156, float* %b_2.slot, !dbg !25
  %t.157 = load float, float* %a_2.slot, !dbg !26
  %t.158 = load float, float* %b_2.slot, !dbg !26
  %t.159 = fadd float %t.157, %t.158, !dbg !26
  store float %t.159, float* %x_4.slot, !dbg !26
  br label %if.end.154, !dbg !26
if.else.153:
  br label %if.end.154, !dbg !23
if.end.154:
  %t.160 = load float, float* %x_4.slot, !dbg !20
  store float %t.160, float* %x_8.slot, !dbg !20
  %t.161 = load float, float* %x_8.slot, !dbg !21
  %t.162 = bitcast float %t.161 to i32, !dbg !21
  %t.163 = trunc i32 4 to i16, !dbg !21
  %t.164 = call i32 @air.simd_shuffle_up.i32(i32 %t.162, i16 %t.163), !dbg !21
  %t.165 = bitcast i32 %t.164 to float, !dbg !21
  store float %t.165, float* %y.slot, !dbg !21
  %t.166 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.166, label %if.then.167, label %if.else.168, !dbg !22
if.then.167:
  %t.172 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.173 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.174 = or i1 %t.172, %t.173, !dbg !22
  br i1 %t.174, label %raise.held.171, label %raise.record.170, !dbg !22
raise.record.170:
  %t.177 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.178 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.179 = or i1 %t.177, %t.178, !dbg !22
  br i1 %t.179, label %record.done.176, label %record.write.175, !dbg !22
record.write.175:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !22
  %t.180 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, i16* %t.180, !dbg !22
  %t.181 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, i16* %t.181, !dbg !22
  %t.182 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, i8* %t.182, !dbg !22
  %t.183 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, i64* %t.183, !dbg !22
  br label %link.done.184, !dbg !22
link.done.184:
  store i1 true, i1* %krn.failed.slot, !dbg !22
  br label %record.done.176, !dbg !22
record.done.176:
  br label %return, !dbg !22
raise.held.171:
  br label %if.end.169, !dbg !22
if.else.168:
  br label %if.end.169, !dbg !22
if.end.169:
  %t.185 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !23
  %t.186 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !23
  %t.187 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !23
  %t.188 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !23
  %t.189 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !23
  %t.190 = mul i32 %t.186, %t.188, !dbg !23
  %t.191 = mul i32 %t.187, %t.188, !dbg !23
  %t.192 = mul i32 %t.191, %t.189, !dbg !23
  %t.193 = add i32 %t.185, %t.190, !dbg !23
  %t.194 = add i32 %t.193, %t.192, !dbg !23
  %t.195 = urem i32 %t.194, 32, !dbg !23
  %t.196 = icmp eq i32 32, 0, !dbg !23
  %t.197 = select i1 %t.196, i32 1, i32 32, !dbg !23
  %t.198 = urem i32 %t.195, %t.197, !dbg !23
  %t.199 = icmp uge i32 %t.198, 4, !dbg !23
  br i1 %t.199, label %if.then.200, label %if.else.201, !dbg !23
if.then.200:
  %t.203 = load float, float* %y.slot, !dbg !24
  store float %t.203, float* %a_3.slot, !dbg !24
  %t.204 = load float, float* %x_4.slot, !dbg !25
  store float %t.204, float* %b_3.slot, !dbg !25
  %t.205 = load float, float* %a_3.slot, !dbg !26
  %t.206 = load float, float* %b_3.slot, !dbg !26
  %t.207 = fadd float %t.205, %t.206, !dbg !26
  store float %t.207, float* %x_4.slot, !dbg !26
  br label %if.end.202, !dbg !26
if.else.201:
  br label %if.end.202, !dbg !23
if.end.202:
  %t.208 = load float, float* %x_4.slot, !dbg !20
  store float %t.208, float* %x_9.slot, !dbg !20
  %t.209 = load float, float* %x_9.slot, !dbg !21
  %t.210 = bitcast float %t.209 to i32, !dbg !21
  %t.211 = trunc i32 8 to i16, !dbg !21
  %t.212 = call i32 @air.simd_shuffle_up.i32(i32 %t.210, i16 %t.211), !dbg !21
  %t.213 = bitcast i32 %t.212 to float, !dbg !21
  store float %t.213, float* %y.slot, !dbg !21
  %t.214 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.214, label %if.then.215, label %if.else.216, !dbg !22
if.then.215:
  %t.220 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.221 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.222 = or i1 %t.220, %t.221, !dbg !22
  br i1 %t.222, label %raise.held.219, label %raise.record.218, !dbg !22
raise.record.218:
  %t.225 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.226 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.227 = or i1 %t.225, %t.226, !dbg !22
  br i1 %t.227, label %record.done.224, label %record.write.223, !dbg !22
record.write.223:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !22
  %t.228 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, i16* %t.228, !dbg !22
  %t.229 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, i16* %t.229, !dbg !22
  %t.230 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, i8* %t.230, !dbg !22
  %t.231 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, i64* %t.231, !dbg !22
  br label %link.done.232, !dbg !22
link.done.232:
  store i1 true, i1* %krn.failed.slot, !dbg !22
  br label %record.done.224, !dbg !22
record.done.224:
  br label %return, !dbg !22
raise.held.219:
  br label %if.end.217, !dbg !22
if.else.216:
  br label %if.end.217, !dbg !22
if.end.217:
  %t.233 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !23
  %t.234 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !23
  %t.235 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !23
  %t.236 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !23
  %t.237 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !23
  %t.238 = mul i32 %t.234, %t.236, !dbg !23
  %t.239 = mul i32 %t.235, %t.236, !dbg !23
  %t.240 = mul i32 %t.239, %t.237, !dbg !23
  %t.241 = add i32 %t.233, %t.238, !dbg !23
  %t.242 = add i32 %t.241, %t.240, !dbg !23
  %t.243 = urem i32 %t.242, 32, !dbg !23
  %t.244 = icmp eq i32 32, 0, !dbg !23
  %t.245 = select i1 %t.244, i32 1, i32 32, !dbg !23
  %t.246 = urem i32 %t.243, %t.245, !dbg !23
  %t.247 = icmp uge i32 %t.246, 8, !dbg !23
  br i1 %t.247, label %if.then.248, label %if.else.249, !dbg !23
if.then.248:
  %t.251 = load float, float* %y.slot, !dbg !24
  store float %t.251, float* %a_4.slot, !dbg !24
  %t.252 = load float, float* %x_4.slot, !dbg !25
  store float %t.252, float* %b_4.slot, !dbg !25
  %t.253 = load float, float* %a_4.slot, !dbg !26
  %t.254 = load float, float* %b_4.slot, !dbg !26
  %t.255 = fadd float %t.253, %t.254, !dbg !26
  store float %t.255, float* %x_4.slot, !dbg !26
  br label %if.end.250, !dbg !26
if.else.249:
  br label %if.end.250, !dbg !23
if.end.250:
  %t.256 = load float, float* %x_4.slot, !dbg !20
  store float %t.256, float* %x_10.slot, !dbg !20
  %t.257 = load float, float* %x_10.slot, !dbg !21
  %t.258 = bitcast float %t.257 to i32, !dbg !21
  %t.259 = trunc i32 16 to i16, !dbg !21
  %t.260 = call i32 @air.simd_shuffle_up.i32(i32 %t.258, i16 %t.259), !dbg !21
  %t.261 = bitcast i32 %t.260 to float, !dbg !21
  store float %t.261, float* %y.slot, !dbg !21
  %t.262 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.262, label %if.then.263, label %if.else.264, !dbg !22
if.then.263:
  %t.268 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.269 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.270 = or i1 %t.268, %t.269, !dbg !22
  br i1 %t.270, label %raise.held.267, label %raise.record.266, !dbg !22
raise.record.266:
  %t.273 = load i1, i1* %krn.failed.slot, !dbg !22
  %t.274 = load i1, i1* %krn.masked.slot, !dbg !22
  %t.275 = or i1 %t.273, %t.274, !dbg !22
  br i1 %t.275, label %record.done.272, label %record.write.271, !dbg !22
record.write.271:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !22
  %t.276 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, i16* %t.276, !dbg !22
  %t.277 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, i16* %t.277, !dbg !22
  %t.278 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, i8* %t.278, !dbg !22
  %t.279 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, i64* %t.279, !dbg !22
  br label %link.done.280, !dbg !22
link.done.280:
  store i1 true, i1* %krn.failed.slot, !dbg !22
  br label %record.done.272, !dbg !22
record.done.272:
  br label %return, !dbg !22
raise.held.267:
  br label %if.end.265, !dbg !22
if.else.264:
  br label %if.end.265, !dbg !22
if.end.265:
  %t.281 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !23
  %t.282 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !23
  %t.283 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !23
  %t.284 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !23
  %t.285 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !23
  %t.286 = mul i32 %t.282, %t.284, !dbg !23
  %t.287 = mul i32 %t.283, %t.284, !dbg !23
  %t.288 = mul i32 %t.287, %t.285, !dbg !23
  %t.289 = add i32 %t.281, %t.286, !dbg !23
  %t.290 = add i32 %t.289, %t.288, !dbg !23
  %t.291 = urem i32 %t.290, 32, !dbg !23
  %t.292 = icmp eq i32 32, 0, !dbg !23
  %t.293 = select i1 %t.292, i32 1, i32 32, !dbg !23
  %t.294 = urem i32 %t.291, %t.293, !dbg !23
  %t.295 = icmp uge i32 %t.294, 16, !dbg !23
  br i1 %t.295, label %if.then.296, label %if.else.297, !dbg !23
if.then.296:
  %t.299 = load float, float* %y.slot, !dbg !24
  store float %t.299, float* %a_5.slot, !dbg !24
  %t.300 = load float, float* %x_4.slot, !dbg !25
  store float %t.300, float* %b_5.slot, !dbg !25
  %t.301 = load float, float* %a_5.slot, !dbg !26
  %t.302 = load float, float* %b_5.slot, !dbg !26
  %t.303 = fadd float %t.301, %t.302, !dbg !26
  store float %t.303, float* %x_4.slot, !dbg !26
  br label %if.end.298, !dbg !26
if.else.297:
  br label %if.end.298, !dbg !23
if.end.298:
  %t.304 = load float, float* %x_4.slot, !dbg !27
  store float %t.304, float* %x_2.slot, !dbg !27
  %t.305 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !28
  %t.306 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !28
  %t.307 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !28
  %t.308 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !28
  %t.309 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !28
  %t.310 = mul i32 %t.306, %t.308, !dbg !28
  %t.311 = mul i32 %t.307, %t.308, !dbg !28
  %t.312 = mul i32 %t.311, %t.309, !dbg !28
  %t.313 = add i32 %t.305, %t.310, !dbg !28
  %t.314 = add i32 %t.313, %t.312, !dbg !28
  %t.315 = urem i32 %t.314, 32, !dbg !28
  %t.316 = icmp eq i32 %t.315, 31, !dbg !28
  br i1 %t.316, label %if.then.317, label %if.else.318, !dbg !28
if.then.317:
  %t.320 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !29
  %t.321 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !29
  %t.322 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !29
  %t.323 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !29
  %t.324 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !29
  %t.325 = mul i32 %t.321, %t.323, !dbg !29
  %t.326 = mul i32 %t.322, %t.323, !dbg !29
  %t.327 = mul i32 %t.326, %t.324, !dbg !29
  %t.328 = add i32 %t.320, %t.325, !dbg !29
  %t.329 = add i32 %t.328, %t.327, !dbg !29
  %t.330 = udiv i32 %t.329, 32, !dbg !29
  %t.331 = zext i32 %t.330 to i64, !dbg !29
  %t.332 = load float, float* %x_2.slot, !dbg !29
  %t.335 = load i1, i1* %krn.failed.slot, !dbg !29
  %t.336 = load i1, i1* %krn.masked.slot, !dbg !29
  %t.337 = or i1 %t.335, %t.336, !dbg !29
  br i1 %t.337, label %suppressed.334, label %unfailed.333, !dbg !29
unfailed.333:
  %t.338 = mul i64 %t.331, 4, !dbg !29
  %t.339 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.338, !dbg !29
  %t.340 = bitcast i8 addrspace(3)* %t.339 to float addrspace(3)*, !dbg !29
  store float %t.332, float addrspace(3)* %t.340, align 4, !dbg !29
  br label %suppressed.334, !dbg !29
suppressed.334:
  br label %if.end.319, !dbg !29
if.else.318:
  br label %if.end.319, !dbg !28
if.end.319:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !30
  %t.341 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !31
  %t.342 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !31
  %t.343 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !31
  %t.344 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !31
  %t.345 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !31
  %t.346 = mul i32 %t.342, %t.344, !dbg !31
  %t.347 = mul i32 %t.343, %t.344, !dbg !31
  %t.348 = mul i32 %t.347, %t.345, !dbg !31
  %t.349 = add i32 %t.341, %t.346, !dbg !31
  %t.350 = add i32 %t.349, %t.348, !dbg !31
  %t.351 = udiv i32 %t.350, 32, !dbg !31
  %t.352 = icmp ugt i32 %t.351, 0, !dbg !31
  br i1 %t.352, label %if.then.353, label %if.else.354, !dbg !31
if.then.353:
  %t.359 = load i1, i1* %krn.failed.slot, !dbg !32
  %t.360 = load i1, i1* %krn.masked.slot, !dbg !32
  %t.361 = or i1 %t.359, %t.360, !dbg !32
  br i1 %t.361, label %suppressed.357, label %unfailed.356, !dbg !32
unfailed.356:
  %t.362 = mul i64 0, 4, !dbg !32
  %t.363 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.362, !dbg !32
  %t.364 = bitcast i8 addrspace(3)* %t.363 to float addrspace(3)*, !dbg !32
  %t.365 = load float, float addrspace(3)* %t.364, align 4, !dbg !32
  br label %joined.358, !dbg !32
suppressed.357:
  br label %joined.358, !dbg !32
joined.358:
  %t.366 = phi float [ %t.365, %unfailed.356 ], [ 0x0000000000000000, %suppressed.357 ], !dbg !32
  store float %t.366, float* %carry_2.slot, !dbg !32
  %t.367 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !33
  %t.368 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !33
  %t.369 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !33
  %t.370 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !33
  %t.371 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !33
  %t.372 = mul i32 %t.368, %t.370, !dbg !33
  %t.373 = mul i32 %t.369, %t.370, !dbg !33
  %t.374 = mul i32 %t.373, %t.371, !dbg !33
  %t.375 = add i32 %t.367, %t.372, !dbg !33
  %t.376 = add i32 %t.375, %t.374, !dbg !33
  %t.377 = udiv i32 %t.376, 32, !dbg !33
  store i32 %t.377, i32* %_stop_3_2.slot, !dbg !33
  %t.379 = zext i32 1 to i64, !dbg !33
  store i64 %t.379, i64* %krn.count.378.slot, !dbg !33
  %t.380 = load i32, i32* %_stop_3_2.slot, !dbg !33
  %t.381 = zext i32 %t.380 to i64, !dbg !33
  br label %for.head.382, !dbg !33
for.head.382:
  %t.385 = load i64, i64* %krn.count.378.slot, !dbg !33
  %t.386 = icmp ult i64 %t.385, %t.381, !dbg !33
  br i1 %t.386, label %for.body.383, label %for.end.384, !dbg !33
for.body.383:
  %t.387 = load i64, i64* %krn.count.378.slot, !dbg !33
  %t.388 = trunc i64 %t.387 to i32, !dbg !33
  store i32 %t.388, i32* %w.slot, !dbg !33
  %t.389 = load float, float* %carry_2.slot, !dbg !34
  store float %t.389, float* %a_6.slot, !dbg !34
  %t.390 = load i32, i32* %w.slot, !dbg !35
  %t.391 = zext i32 %t.390 to i64, !dbg !35
  %t.395 = load i1, i1* %krn.failed.slot, !dbg !35
  %t.396 = load i1, i1* %krn.masked.slot, !dbg !35
  %t.397 = or i1 %t.395, %t.396, !dbg !35
  br i1 %t.397, label %suppressed.393, label %unfailed.392, !dbg !35
unfailed.392:
  %t.398 = mul i64 %t.391, 4, !dbg !35
  %t.399 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.398, !dbg !35
  %t.400 = bitcast i8 addrspace(3)* %t.399 to float addrspace(3)*, !dbg !35
  %t.401 = load float, float addrspace(3)* %t.400, align 4, !dbg !35
  br label %joined.394, !dbg !35
suppressed.393:
  br label %joined.394, !dbg !35
joined.394:
  %t.402 = phi float [ %t.401, %unfailed.392 ], [ 0x0000000000000000, %suppressed.393 ], !dbg !35
  store float %t.402, float* %b_6.slot, !dbg !35
  %t.403 = load float, float* %a_6.slot, !dbg !36
  %t.404 = load float, float* %b_6.slot, !dbg !36
  %t.405 = fadd float %t.403, %t.404, !dbg !36
  store float %t.405, float* %carry_2.slot, !dbg !36
  %t.406 = load i64, i64* %krn.count.378.slot, !dbg !36
  %t.407 = add i64 %t.406, 1, !dbg !36
  store i64 %t.407, i64* %krn.count.378.slot, !dbg !36
  br label %for.head.382, !dbg !36
for.end.384:
  %t.408 = load float, float* %carry_2.slot, !dbg !37
  store float %t.408, float* %a_7.slot, !dbg !37
  %t.409 = load float, float* %x_2.slot, !dbg !38
  store float %t.409, float* %b_7.slot, !dbg !38
  %t.410 = load float, float* %a_7.slot, !dbg !39
  %t.411 = load float, float* %b_7.slot, !dbg !39
  %t.412 = fadd float %t.410, %t.411, !dbg !39
  store float %t.412, float* %x_2.slot, !dbg !39
  br label %if.end.355, !dbg !39
if.else.354:
  br label %if.end.355, !dbg !31
if.end.355:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !40
  %t.413 = load float, float* %x_2.slot, !dbg !41
  store float %t.413, float* %scan.slot, !dbg !41
  %t.414 = load i32, i32* %i.slot, !dbg !42
  %t.415 = trunc i64 %x_n1 to i32, !dbg !42
  %t.416 = icmp ult i32 %t.414, %t.415, !dbg !42
  br i1 %t.416, label %if.then.417, label %if.else.418, !dbg !42
if.then.417:
  %t.420 = load i32, i32* %row.slot, !dbg !43
  %t.421 = zext i32 %t.420 to i64, !dbg !43
  %t.422 = load i32, i32* %i.slot, !dbg !43
  %t.423 = zext i32 %t.422 to i64, !dbg !43
  %t.424 = load float, float* %carry.slot, !dbg !43
  %t.425 = load float, float* %scan.slot, !dbg !43
  %t.426 = fadd float %t.424, %t.425, !dbg !43
  %t.429 = load i1, i1* %krn.failed.slot, !dbg !43
  %t.430 = load i1, i1* %krn.masked.slot, !dbg !43
  %t.431 = or i1 %t.429, %t.430, !dbg !43
  br i1 %t.431, label %suppressed.428, label %unfailed.427, !dbg !43
unfailed.427:
  %t.432 = mul i64 %t.421, %out_s0, !dbg !43
  %t.433 = add i64 %out_off, %t.432, !dbg !43
  %t.434 = mul i64 %t.423, %out_s1, !dbg !43
  %t.435 = add i64 %t.433, %t.434, !dbg !43
  %t.436 = mul i64 %t.435, 4, !dbg !43
  %t.437 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.436, !dbg !43
  %t.438 = bitcast i8 addrspace(1)* %t.437 to float addrspace(1)*, !dbg !43
  store float %t.426, float addrspace(1)* %t.438, align 4, !dbg !43
  br label %suppressed.428, !dbg !43
suppressed.428:
  br label %if.end.419, !dbg !43
if.else.418:
  br label %if.end.419, !dbg !42
if.end.419:
  %t.439 = load float, float* %value.slot, !dbg !44
  store float %t.439, float* %x_11.slot, !dbg !44
  %t.440 = load float, float* %x_11.slot, !dbg !45
  store float %t.440, float* %x_12.slot, !dbg !45
  %t.441 = load float, float* %x_12.slot, !dbg !46
  store float %t.441, float* %x_13.slot, !dbg !46
  %t.442 = load float, float* %x_12.slot, !dbg !47
  store float %t.442, float* %a_8.slot, !dbg !47
  %t.443 = load float, float* %x_13.slot, !dbg !48
  %t.444 = bitcast float %t.443 to i32, !dbg !48
  %t.445 = trunc i32 16 to i16, !dbg !48
  %t.446 = call i32 @air.simd_shuffle_xor.i32(i32 %t.444, i16 %t.445), !dbg !48
  %t.447 = bitcast i32 %t.446 to float, !dbg !48
  store float %t.447, float* %b_8.slot, !dbg !48
  %t.448 = load float, float* %a_8.slot, !dbg !49
  %t.449 = load float, float* %b_8.slot, !dbg !49
  %t.450 = fadd float %t.448, %t.449, !dbg !49
  store float %t.450, float* %x_12.slot, !dbg !49
  %t.451 = load float, float* %x_12.slot, !dbg !46
  store float %t.451, float* %x_14.slot, !dbg !46
  %t.452 = load float, float* %x_12.slot, !dbg !47
  store float %t.452, float* %a_9.slot, !dbg !47
  %t.453 = load float, float* %x_14.slot, !dbg !48
  %t.454 = bitcast float %t.453 to i32, !dbg !48
  %t.455 = trunc i32 8 to i16, !dbg !48
  %t.456 = call i32 @air.simd_shuffle_xor.i32(i32 %t.454, i16 %t.455), !dbg !48
  %t.457 = bitcast i32 %t.456 to float, !dbg !48
  store float %t.457, float* %b_9.slot, !dbg !48
  %t.458 = load float, float* %a_9.slot, !dbg !49
  %t.459 = load float, float* %b_9.slot, !dbg !49
  %t.460 = fadd float %t.458, %t.459, !dbg !49
  store float %t.460, float* %x_12.slot, !dbg !49
  %t.461 = load float, float* %x_12.slot, !dbg !46
  store float %t.461, float* %x_15.slot, !dbg !46
  %t.462 = load float, float* %x_12.slot, !dbg !47
  store float %t.462, float* %a_10.slot, !dbg !47
  %t.463 = load float, float* %x_15.slot, !dbg !48
  %t.464 = bitcast float %t.463 to i32, !dbg !48
  %t.465 = trunc i32 4 to i16, !dbg !48
  %t.466 = call i32 @air.simd_shuffle_xor.i32(i32 %t.464, i16 %t.465), !dbg !48
  %t.467 = bitcast i32 %t.466 to float, !dbg !48
  store float %t.467, float* %b_10.slot, !dbg !48
  %t.468 = load float, float* %a_10.slot, !dbg !49
  %t.469 = load float, float* %b_10.slot, !dbg !49
  %t.470 = fadd float %t.468, %t.469, !dbg !49
  store float %t.470, float* %x_12.slot, !dbg !49
  %t.471 = load float, float* %x_12.slot, !dbg !46
  store float %t.471, float* %x_16.slot, !dbg !46
  %t.472 = load float, float* %x_12.slot, !dbg !47
  store float %t.472, float* %a_11.slot, !dbg !47
  %t.473 = load float, float* %x_16.slot, !dbg !48
  %t.474 = bitcast float %t.473 to i32, !dbg !48
  %t.475 = trunc i32 2 to i16, !dbg !48
  %t.476 = call i32 @air.simd_shuffle_xor.i32(i32 %t.474, i16 %t.475), !dbg !48
  %t.477 = bitcast i32 %t.476 to float, !dbg !48
  store float %t.477, float* %b_11.slot, !dbg !48
  %t.478 = load float, float* %a_11.slot, !dbg !49
  %t.479 = load float, float* %b_11.slot, !dbg !49
  %t.480 = fadd float %t.478, %t.479, !dbg !49
  store float %t.480, float* %x_12.slot, !dbg !49
  %t.481 = load float, float* %x_12.slot, !dbg !46
  store float %t.481, float* %x_17.slot, !dbg !46
  %t.482 = load float, float* %x_12.slot, !dbg !47
  store float %t.482, float* %a_12.slot, !dbg !47
  %t.483 = load float, float* %x_17.slot, !dbg !48
  %t.484 = bitcast float %t.483 to i32, !dbg !48
  %t.485 = trunc i32 1 to i16, !dbg !48
  %t.486 = call i32 @air.simd_shuffle_xor.i32(i32 %t.484, i16 %t.485), !dbg !48
  %t.487 = bitcast i32 %t.486 to float, !dbg !48
  store float %t.487, float* %b_12.slot, !dbg !48
  %t.488 = load float, float* %a_12.slot, !dbg !49
  %t.489 = load float, float* %b_12.slot, !dbg !49
  %t.490 = fadd float %t.488, %t.489, !dbg !49
  store float %t.490, float* %x_12.slot, !dbg !49
  %t.491 = load float, float* %x_12.slot, !dbg !50
  store float %t.491, float* %x_11.slot, !dbg !50
  %t.492 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !51
  %t.493 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !51
  %t.494 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !51
  %t.495 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !51
  %t.496 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !51
  %t.497 = mul i32 %t.493, %t.495, !dbg !51
  %t.498 = mul i32 %t.494, %t.495, !dbg !51
  %t.499 = mul i32 %t.498, %t.496, !dbg !51
  %t.500 = add i32 %t.492, %t.497, !dbg !51
  %t.501 = add i32 %t.500, %t.499, !dbg !51
  %t.502 = urem i32 %t.501, 32, !dbg !51
  %t.503 = icmp eq i32 %t.502, 0, !dbg !51
  br i1 %t.503, label %if.then.504, label %if.else.505, !dbg !51
if.then.504:
  %t.507 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !52
  %t.508 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !52
  %t.509 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !52
  %t.510 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !52
  %t.511 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !52
  %t.512 = mul i32 %t.508, %t.510, !dbg !52
  %t.513 = mul i32 %t.509, %t.510, !dbg !52
  %t.514 = mul i32 %t.513, %t.511, !dbg !52
  %t.515 = add i32 %t.507, %t.512, !dbg !52
  %t.516 = add i32 %t.515, %t.514, !dbg !52
  %t.517 = udiv i32 %t.516, 32, !dbg !52
  %t.518 = zext i32 %t.517 to i64, !dbg !52
  %t.519 = load float, float* %x_11.slot, !dbg !52
  %t.522 = load i1, i1* %krn.failed.slot, !dbg !52
  %t.523 = load i1, i1* %krn.masked.slot, !dbg !52
  %t.524 = or i1 %t.522, %t.523, !dbg !52
  br i1 %t.524, label %suppressed.521, label %unfailed.520, !dbg !52
unfailed.520:
  %t.525 = mul i64 %t.518, 4, !dbg !52
  %t.526 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared1 to i8 addrspace(3)*), i64 %t.525, !dbg !52
  %t.527 = bitcast i8 addrspace(3)* %t.526 to float addrspace(3)*, !dbg !52
  store float %t.519, float addrspace(3)* %t.527, align 4, !dbg !52
  br label %suppressed.521, !dbg !52
suppressed.521:
  br label %if.end.506, !dbg !52
if.else.505:
  br label %if.end.506, !dbg !51
if.end.506:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !53
  %t.531 = load i1, i1* %krn.failed.slot, !dbg !54
  %t.532 = load i1, i1* %krn.masked.slot, !dbg !54
  %t.533 = or i1 %t.531, %t.532, !dbg !54
  br i1 %t.533, label %suppressed.529, label %unfailed.528, !dbg !54
unfailed.528:
  %t.534 = mul i64 0, 4, !dbg !54
  %t.535 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared1 to i8 addrspace(3)*), i64 %t.534, !dbg !54
  %t.536 = bitcast i8 addrspace(3)* %t.535 to float addrspace(3)*, !dbg !54
  %t.537 = load float, float addrspace(3)* %t.536, align 4, !dbg !54
  br label %joined.530, !dbg !54
suppressed.529:
  br label %joined.530, !dbg !54
joined.530:
  %t.538 = phi float [ %t.537, %unfailed.528 ], [ 0x0000000000000000, %suppressed.529 ], !dbg !54
  store float %t.538, float* %x_11.slot, !dbg !54
  %t.539 = icmp eq i32 32, 0, !dbg !55
  br i1 %t.539, label %if.then.540, label %if.else.541, !dbg !55
if.then.540:
  %t.545 = load i1, i1* %krn.failed.slot, !dbg !55
  %t.546 = load i1, i1* %krn.masked.slot, !dbg !55
  %t.547 = or i1 %t.545, %t.546, !dbg !55
  br i1 %t.547, label %raise.held.544, label %raise.record.543, !dbg !55
raise.record.543:
  %t.550 = load i1, i1* %krn.failed.slot, !dbg !55
  %t.551 = load i1, i1* %krn.masked.slot, !dbg !55
  %t.552 = or i1 %t.550, %t.551, !dbg !55
  br i1 %t.552, label %record.done.549, label %record.write.548, !dbg !55
record.write.548:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !55
  %t.553 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !55
  store i16 9, i16* %t.553, !dbg !55
  %t.554 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !55
  store i16 1, i16* %t.554, !dbg !55
  %t.555 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !55
  store i8 1, i8* %t.555, !dbg !55
  %t.556 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !55
  store i64 -1, i64* %t.556, !dbg !55
  br label %link.done.557, !dbg !55
link.done.557:
  store i1 true, i1* %krn.failed.slot, !dbg !55
  br label %record.done.549, !dbg !55
record.done.549:
  br label %return, !dbg !55
raise.held.544:
  br label %if.end.542, !dbg !55
if.else.541:
  br label %if.end.542, !dbg !55
if.end.542:
  %t.558 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !56
  %t.559 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !56
  %t.560 = mul i32 %t.558, %t.559, !dbg !56
  %t.561 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !56
  %t.562 = mul i32 %t.560, %t.561, !dbg !56
  %t.563 = icmp eq i32 32, 0, !dbg !56
  %t.564 = select i1 %t.563, i32 1, i32 32, !dbg !56
  %t.565 = udiv i32 %t.562, %t.564, !dbg !56
  store i32 %t.565, i32* %_stop_4_2.slot, !dbg !56
  %t.567 = zext i32 1 to i64, !dbg !56
  store i64 %t.567, i64* %krn.count.566.slot, !dbg !56
  %t.568 = load i32, i32* %_stop_4_2.slot, !dbg !56
  %t.569 = zext i32 %t.568 to i64, !dbg !56
  br label %for.head.570, !dbg !56
for.head.570:
  %t.573 = load i64, i64* %krn.count.566.slot, !dbg !56
  %t.574 = icmp ult i64 %t.573, %t.569, !dbg !56
  br i1 %t.574, label %for.body.571, label %for.end.572, !dbg !56
for.body.571:
  %t.575 = load i64, i64* %krn.count.566.slot, !dbg !56
  %t.576 = trunc i64 %t.575 to i32, !dbg !56
  store i32 %t.576, i32* %w_2.slot, !dbg !56
  %t.577 = load float, float* %x_11.slot, !dbg !57
  store float %t.577, float* %a_13.slot, !dbg !57
  %t.578 = load i32, i32* %w_2.slot, !dbg !58
  %t.579 = zext i32 %t.578 to i64, !dbg !58
  %t.583 = load i1, i1* %krn.failed.slot, !dbg !58
  %t.584 = load i1, i1* %krn.masked.slot, !dbg !58
  %t.585 = or i1 %t.583, %t.584, !dbg !58
  br i1 %t.585, label %suppressed.581, label %unfailed.580, !dbg !58
unfailed.580:
  %t.586 = mul i64 %t.579, 4, !dbg !58
  %t.587 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared1 to i8 addrspace(3)*), i64 %t.586, !dbg !58
  %t.588 = bitcast i8 addrspace(3)* %t.587 to float addrspace(3)*, !dbg !58
  %t.589 = load float, float addrspace(3)* %t.588, align 4, !dbg !58
  br label %joined.582, !dbg !58
suppressed.581:
  br label %joined.582, !dbg !58
joined.582:
  %t.590 = phi float [ %t.589, %unfailed.580 ], [ 0x0000000000000000, %suppressed.581 ], !dbg !58
  store float %t.590, float* %b_13.slot, !dbg !58
  %t.591 = load float, float* %a_13.slot, !dbg !59
  %t.592 = load float, float* %b_13.slot, !dbg !59
  %t.593 = fadd float %t.591, %t.592, !dbg !59
  store float %t.593, float* %x_11.slot, !dbg !59
  %t.594 = load i64, i64* %krn.count.566.slot, !dbg !59
  %t.595 = add i64 %t.594, 1, !dbg !59
  store i64 %t.595, i64* %krn.count.566.slot, !dbg !59
  br label %for.head.570, !dbg !59
for.end.572:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !60
  %t.596 = load float, float* %carry.slot, !dbg !61
  %t.597 = load float, float* %x_11.slot, !dbg !61
  %t.598 = fadd float %t.596, %t.597, !dbg !61
  store float %t.598, float* %carry.slot, !dbg !61
  %t.599 = load i64, i64* %krn.count.11.slot, !dbg !61
  %t.600 = add i64 %t.599, 256, !dbg !61
  store i64 %t.600, i64* %krn.count.11.slot, !dbg !61
  br label %for.head.13, !dbg !61
for.end.15:
  br label %return, !dbg !6
return:
  %t.603 = load i1, i1* %krn.failed.slot, !dbg !6
  br i1 %t.603, label %report.601, label %done.602, !dbg !6
report.601:
  %t.604 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !6
  %t.605 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !6
  %t.606 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !6
  %t.607 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !6
  %t.608 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !6
  %t.609 = mul i32 %t.605, %t.607, !dbg !6
  %t.610 = mul i32 %t.606, %t.607, !dbg !6
  %t.611 = mul i32 %t.610, %t.608, !dbg !6
  %t.612 = add i32 %t.604, %t.609, !dbg !6
  %t.613 = add i32 %t.612, %t.611, !dbg !6
  %t.614 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !6
  %t.615 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !6
  %t.616 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !6
  %t.617 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !6
  %t.618 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !6
  %t.619 = mul i32 %t.615, %t.617, !dbg !6
  %t.620 = mul i32 %t.616, %t.617, !dbg !6
  %t.621 = mul i32 %t.620, %t.618, !dbg !6
  %t.622 = add i32 %t.614, %t.619, !dbg !6
  %t.623 = add i32 %t.622, %t.621, !dbg !6
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.613, i32 %t.623), !dbg !6
  br label %done.602, !dbg !6
done.602:
  ret void, !dbg !6
}
!air.kernel = !{!72}
!air.version = !{!73}
!air.language_version = !{!74}
!air.compile_options = !{!75, !76}
!llvm.module.flags = !{!77, !78, !79, !80, !81, !82, !83}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_089_cumsum/_krn_fast.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_089_cumsum")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "cumsum_rows", scope: !1, file: !1, line: 15, type: !4, scopeLine: 15, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 15, column: 1, scope: !5)
!7 = !DILocation(line: 17, column: 5, scope: !5)
!8 = !DILocation(line: 18, column: 5, scope: !5)
!9 = !DILocation(line: 19, column: 5, scope: !5)
!10 = !DILocation(line: 20, column: 9, scope: !5)
!11 = !DILocation(line: 21, column: 9, scope: !5)
!12 = !DILocation(line: 22, column: 37, scope: !5)
!13 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/frontend/groups/cg.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/frontend/groups")
!14 = !DILexicalBlockFile(scope: !5, file: !13, discriminator: 0)
!15 = !DILocation(line: 262, column: 29, scope: !14)
!16 = !DILocation(line: 262, column: 9, scope: !14)
!17 = !DILocation(line: 266, column: 33, scope: !14)
!18 = !DILocation(line: 441, column: 29, scope: !14)
!19 = !DILocation(line: 441, column: 9, scope: !14)
!20 = !DILocation(line: 443, column: 30, scope: !14)
!21 = !DILocation(line: 443, column: 13, scope: !14)
!22 = !DILocation(line: 386, column: 16, scope: !14)
!23 = !DILocation(line: 444, column: 13, scope: !14)
!24 = !DILocation(line: 445, column: 24, scope: !14)
!25 = !DILocation(line: 445, column: 27, scope: !14)
!26 = !DILocation(line: 445, column: 17, scope: !14)
!27 = !DILocation(line: 266, column: 9, scope: !14)
!28 = !DILocation(line: 267, column: 9, scope: !14)
!29 = !DILocation(line: 268, column: 13, scope: !14)
!30 = !DILocation(line: 269, column: 9, scope: !14)
!31 = !DILocation(line: 270, column: 9, scope: !14)
!32 = !DILocation(line: 271, column: 13, scope: !14)
!33 = !DILocation(line: 272, column: 13, scope: !14)
!34 = !DILocation(line: 273, column: 28, scope: !14)
!35 = !DILocation(line: 273, column: 35, scope: !14)
!36 = !DILocation(line: 273, column: 17, scope: !14)
!37 = !DILocation(line: 274, column: 20, scope: !14)
!38 = !DILocation(line: 274, column: 27, scope: !14)
!39 = !DILocation(line: 274, column: 13, scope: !14)
!40 = !DILocation(line: 275, column: 9, scope: !14)
!41 = !DILocation(line: 22, column: 9, scope: !5)
!42 = !DILocation(line: 23, column: 9, scope: !5)
!43 = !DILocation(line: 24, column: 13, scope: !5)
!44 = !DILocation(line: 25, column: 31, scope: !5)
!45 = !DILocation(line: 232, column: 25, scope: !14)
!46 = !DILocation(line: 437, column: 37, scope: !14)
!47 = !DILocation(line: 437, column: 20, scope: !14)
!48 = !DILocation(line: 437, column: 23, scope: !14)
!49 = !DILocation(line: 437, column: 13, scope: !14)
!50 = !DILocation(line: 232, column: 9, scope: !14)
!51 = !DILocation(line: 233, column: 9, scope: !14)
!52 = !DILocation(line: 234, column: 13, scope: !14)
!53 = !DILocation(line: 235, column: 9, scope: !14)
!54 = !DILocation(line: 236, column: 9, scope: !14)
!55 = !DILocation(line: 237, column: 27, scope: !14)
!56 = !DILocation(line: 237, column: 9, scope: !14)
!57 = !DILocation(line: 238, column: 20, scope: !14)
!58 = !DILocation(line: 238, column: 23, scope: !14)
!59 = !DILocation(line: 238, column: 13, scope: !14)
!60 = !DILocation(line: 239, column: 9, scope: !14)
!61 = !DILocation(line: 25, column: 9, scope: !5)
!62 = !{}
!63 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!64 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!65 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!66 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!67 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!68 = !{i32 5, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!69 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!70 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!71 = !{!63, !64, !65, !66, !67, !68, !69, !70}
!72 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_rows, !62, !71}
!73 = !{i32 2, i32 9, i32 0}
!74 = !{!"Metal", i32 4, i32 1, i32 0}
!75 = !{!"air.compile.denorms_disable"}
!76 = !{!"air.compile.fast_math_disable"}
!77 = !{i32 1, !"wchar_size", i32 4}
!78 = !{i32 7, !"air.max_device_buffers", i32 31}
!79 = !{i32 7, !"air.max_constant_buffers", i32 31}
!80 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!81 = !{i32 7, !"air.max_textures", i32 128}
!82 = !{i32 7, !"air.max_read_write_textures", i32 8}
!83 = !{i32 7, !"air.max_samplers", i32 16}
