; krn 0.0.1, kernel block_scan, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
@shared.shared0 = internal addrspace(3) global [32 x float] undef, align 16
declare i32 @air.simd_shuffle_up.i32(i32, i16)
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

define void @block_scan(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(1)* noalias nocapture %totals, i8 addrspace(1)* %krn.err, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 2
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 3
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 5
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %totals_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %totals_n0.slot = getelementptr i64, i64 addrspace(2)* %totals_n0.base, i64 6
  %totals_n0 = load i64, i64 addrspace(2)* %totals_n0.slot, align 8
  %totals_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %totals_off.slot = getelementptr i64, i64 addrspace(2)* %totals_off.base, i64 8
  %totals_off = load i64, i64 addrspace(2)* %totals_off.slot, align 8
  %identity.base = bitcast i8 addrspace(2)* %krn.block to float addrspace(2)*
  %identity.slot = getelementptr float, float addrspace(2)* %identity.base, i64 18
  %identity = load float, float addrspace(2)* %identity.slot, align 4
  %product.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %product.slot = getelementptr i64, i64 addrspace(2)* %product.base, i64 10
  %product = load i64, i64 addrspace(2)* %product.slot, align 8
  %exclusive.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %exclusive.slot = getelementptr i64, i64 addrspace(2)* %exclusive.base, i64 11
  %exclusive = load i64, i64 addrspace(2)* %exclusive.slot, align 8
  %totals_s0 = add i64 0, 1
  %out_s0 = add i64 0, 1
  %x_s0 = add i64 0, 1
  %krn.record.slot = alloca %krn.record, !dbg !6
  %krn.failed.slot = alloca i1, !dbg !6
  %krn.masked.slot = alloca i1, !dbg !6
  %i.slot = alloca i64, !dbg !6
  %value.slot = alloca float, !dbg !6
  %x_2.slot = alloca float, !dbg !6
  %identity_2.slot = alloca float, !dbg !6
  %x_3.slot = alloca float, !dbg !6
  %x_4.slot = alloca float, !dbg !6
  %x_5.slot = alloca float, !dbg !6
  %y.slot = alloca float, !dbg !6
  %a.slot = alloca float, !dbg !6
  %b.slot = alloca float, !dbg !6
  %x_6.slot = alloca float, !dbg !6
  %a_2.slot = alloca float, !dbg !6
  %b_2.slot = alloca float, !dbg !6
  %x_7.slot = alloca float, !dbg !6
  %a_3.slot = alloca float, !dbg !6
  %b_3.slot = alloca float, !dbg !6
  %x_8.slot = alloca float, !dbg !6
  %a_4.slot = alloca float, !dbg !6
  %b_4.slot = alloca float, !dbg !6
  %x_9.slot = alloca float, !dbg !6
  %a_5.slot = alloca float, !dbg !6
  %b_5.slot = alloca float, !dbg !6
  %total.slot = alloca float, !dbg !6
  %x_10.slot = alloca float, !dbg !6
  %carry.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i32, !dbg !6
  %w.slot = alloca i32, !dbg !6
  %krn.count.404.slot = alloca i64, !dbg !6
  %a_6.slot = alloca float, !dbg !6
  %b_6.slot = alloca float, !dbg !6
  %conditional_2.slot = alloca float, !dbg !6
  %a_7.slot = alloca float, !dbg !6
  %b_7.slot = alloca float, !dbg !6
  %before.slot = alloca float, !dbg !6
  %a_8.slot = alloca float, !dbg !6
  %b_8.slot = alloca float, !dbg !6
  %scan.slot = alloca float, !dbg !6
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
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  %t.12 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.13 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.14 = mul i32 %t.12, %t.13, !dbg !7
  %t.15 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.16 = mul i32 %t.14, %t.15, !dbg !7
  %t.17 = zext i32 %t.16 to i64, !dbg !7
  %t.18 = mul i64 %t.11, %t.17, !dbg !7
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !7
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !7
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !7
  %t.22 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.23 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.24 = mul i32 %t.20, %t.22, !dbg !7
  %t.25 = mul i32 %t.21, %t.22, !dbg !7
  %t.26 = mul i32 %t.25, %t.23, !dbg !7
  %t.27 = add i32 %t.19, %t.24, !dbg !7
  %t.28 = add i32 %t.27, %t.26, !dbg !7
  %t.29 = zext i32 %t.28 to i64, !dbg !7
  %t.30 = add i64 %t.18, %t.29, !dbg !7
  store i64 %t.30, i64* %i.slot, !dbg !7
  %t.31 = load i64, i64* %i.slot, !dbg !8
  %t.32 = icmp ult i64 %t.31, %x_n0, !dbg !8
  br i1 %t.32, label %select.then.33, label %select.else.34, !dbg !8
select.then.33:
  %t.36 = load i64, i64* %i.slot, !dbg !8
  %t.40 = load i1, i1* %krn.failed.slot, !dbg !8
  %t.41 = load i1, i1* %krn.masked.slot, !dbg !8
  %t.42 = or i1 %t.40, %t.41, !dbg !8
  br i1 %t.42, label %suppressed.38, label %unfailed.37, !dbg !8
unfailed.37:
  %t.43 = mul i64 %t.36, %x_s0, !dbg !8
  %t.44 = add i64 %x_off, %t.43, !dbg !8
  %t.45 = mul i64 %t.44, 4, !dbg !8
  %t.46 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.45, !dbg !8
  %t.47 = bitcast i8 addrspace(1)* %t.46 to float addrspace(1)*, !dbg !8
  %t.48 = load float, float addrspace(1)* %t.47, align 4, !dbg !8
  br label %joined.39, !dbg !8
suppressed.38:
  br label %joined.39, !dbg !8
joined.39:
  %t.49 = phi float [ %t.48, %unfailed.37 ], [ 0x0000000000000000, %suppressed.38 ], !dbg !8
  br label %select.end.35, !dbg !8
select.else.34:
  %t.53 = load i1, i1* %krn.failed.slot, !dbg !8
  %t.54 = load i1, i1* %krn.masked.slot, !dbg !8
  %t.55 = or i1 %t.53, %t.54, !dbg !8
  br i1 %t.55, label %suppressed.51, label %unfailed.50, !dbg !8
unfailed.50:
  %t.56 = mul i64 0, %x_s0, !dbg !8
  %t.57 = add i64 %x_off, %t.56, !dbg !8
  %t.58 = mul i64 %t.57, 4, !dbg !8
  %t.59 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.58, !dbg !8
  %t.60 = bitcast i8 addrspace(1)* %t.59 to float addrspace(1)*, !dbg !8
  %t.61 = load float, float addrspace(1)* %t.60, align 4, !dbg !8
  br label %joined.52, !dbg !8
suppressed.51:
  br label %joined.52, !dbg !8
joined.52:
  %t.62 = phi float [ %t.61, %unfailed.50 ], [ 0x0000000000000000, %suppressed.51 ], !dbg !8
  br label %select.end.35, !dbg !8
select.end.35:
  %t.63 = phi float [ %t.49, %joined.39 ], [ %t.62, %joined.52 ], !dbg !8
  store float %t.63, float* %value.slot, !dbg !8
  %t.64 = load float, float* %value.slot, !dbg !9
  store float %t.64, float* %x_2.slot, !dbg !9
  store float %identity, float* %identity_2.slot, !dbg !10
  %t.65 = load float, float* %x_2.slot, !dbg !13
  store float %t.65, float* %x_3.slot, !dbg !13
  %t.66 = load float, float* %x_3.slot, !dbg !14
  store float %t.66, float* %x_4.slot, !dbg !14
  %t.67 = load float, float* %x_4.slot, !dbg !15
  store float %t.67, float* %x_3.slot, !dbg !15
  %t.68 = load float, float* %x_3.slot, !dbg !16
  store float %t.68, float* %x_5.slot, !dbg !16
  %t.69 = load float, float* %x_5.slot, !dbg !17
  %t.70 = bitcast float %t.69 to i32, !dbg !17
  %t.71 = trunc i32 1 to i16, !dbg !17
  %t.72 = call i32 @air.simd_shuffle_up.i32(i32 %t.70, i16 %t.71), !dbg !17
  %t.73 = bitcast i32 %t.72 to float, !dbg !17
  store float %t.73, float* %y.slot, !dbg !17
  %t.74 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.74, label %if.then.75, label %if.else.76, !dbg !18
if.then.75:
  %t.80 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.81 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.82 = or i1 %t.80, %t.81, !dbg !18
  br i1 %t.82, label %raise.held.79, label %raise.record.78, !dbg !18
raise.record.78:
  %t.85 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.86 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.87 = or i1 %t.85, %t.86, !dbg !18
  br i1 %t.87, label %record.done.84, label %record.write.83, !dbg !18
record.write.83:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !18
  %t.88 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, i16* %t.88, !dbg !18
  %t.89 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, i16* %t.89, !dbg !18
  %t.90 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, i8* %t.90, !dbg !18
  %t.91 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, i64* %t.91, !dbg !18
  br label %link.done.92, !dbg !18
link.done.92:
  store i1 true, i1* %krn.failed.slot, !dbg !18
  br label %record.done.84, !dbg !18
record.done.84:
  br label %return, !dbg !18
raise.held.79:
  br label %if.end.77, !dbg !18
if.else.76:
  br label %if.end.77, !dbg !18
if.end.77:
  %t.93 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !19
  %t.94 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !19
  %t.95 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !19
  %t.96 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !19
  %t.97 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !19
  %t.98 = mul i32 %t.94, %t.96, !dbg !19
  %t.99 = mul i32 %t.95, %t.96, !dbg !19
  %t.100 = mul i32 %t.99, %t.97, !dbg !19
  %t.101 = add i32 %t.93, %t.98, !dbg !19
  %t.102 = add i32 %t.101, %t.100, !dbg !19
  %t.103 = urem i32 %t.102, 32, !dbg !19
  %t.104 = icmp eq i32 32, 0, !dbg !19
  %t.105 = select i1 %t.104, i32 1, i32 32, !dbg !19
  %t.106 = urem i32 %t.103, %t.105, !dbg !19
  %t.107 = icmp uge i32 %t.106, 1, !dbg !19
  br i1 %t.107, label %if.then.108, label %if.else.109, !dbg !19
if.then.108:
  %t.111 = load float, float* %y.slot, !dbg !20
  store float %t.111, float* %a.slot, !dbg !20
  %t.112 = load float, float* %x_3.slot, !dbg !21
  store float %t.112, float* %b.slot, !dbg !21
  %t.113 = load float, float* %a.slot, !dbg !22
  %t.114 = load float, float* %b.slot, !dbg !22
  %t.115 = fadd float %t.113, %t.114, !dbg !22
  store float %t.115, float* %x_3.slot, !dbg !22
  br label %if.end.110, !dbg !22
if.else.109:
  br label %if.end.110, !dbg !19
if.end.110:
  %t.116 = load float, float* %x_3.slot, !dbg !16
  store float %t.116, float* %x_6.slot, !dbg !16
  %t.117 = load float, float* %x_6.slot, !dbg !17
  %t.118 = bitcast float %t.117 to i32, !dbg !17
  %t.119 = trunc i32 2 to i16, !dbg !17
  %t.120 = call i32 @air.simd_shuffle_up.i32(i32 %t.118, i16 %t.119), !dbg !17
  %t.121 = bitcast i32 %t.120 to float, !dbg !17
  store float %t.121, float* %y.slot, !dbg !17
  %t.122 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.122, label %if.then.123, label %if.else.124, !dbg !18
if.then.123:
  %t.128 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.129 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.130 = or i1 %t.128, %t.129, !dbg !18
  br i1 %t.130, label %raise.held.127, label %raise.record.126, !dbg !18
raise.record.126:
  %t.133 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.134 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.135 = or i1 %t.133, %t.134, !dbg !18
  br i1 %t.135, label %record.done.132, label %record.write.131, !dbg !18
record.write.131:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !18
  %t.136 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, i16* %t.136, !dbg !18
  %t.137 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, i16* %t.137, !dbg !18
  %t.138 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, i8* %t.138, !dbg !18
  %t.139 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, i64* %t.139, !dbg !18
  br label %link.done.140, !dbg !18
link.done.140:
  store i1 true, i1* %krn.failed.slot, !dbg !18
  br label %record.done.132, !dbg !18
record.done.132:
  br label %return, !dbg !18
raise.held.127:
  br label %if.end.125, !dbg !18
if.else.124:
  br label %if.end.125, !dbg !18
if.end.125:
  %t.141 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !19
  %t.142 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !19
  %t.143 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !19
  %t.144 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !19
  %t.145 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !19
  %t.146 = mul i32 %t.142, %t.144, !dbg !19
  %t.147 = mul i32 %t.143, %t.144, !dbg !19
  %t.148 = mul i32 %t.147, %t.145, !dbg !19
  %t.149 = add i32 %t.141, %t.146, !dbg !19
  %t.150 = add i32 %t.149, %t.148, !dbg !19
  %t.151 = urem i32 %t.150, 32, !dbg !19
  %t.152 = icmp eq i32 32, 0, !dbg !19
  %t.153 = select i1 %t.152, i32 1, i32 32, !dbg !19
  %t.154 = urem i32 %t.151, %t.153, !dbg !19
  %t.155 = icmp uge i32 %t.154, 2, !dbg !19
  br i1 %t.155, label %if.then.156, label %if.else.157, !dbg !19
if.then.156:
  %t.159 = load float, float* %y.slot, !dbg !20
  store float %t.159, float* %a_2.slot, !dbg !20
  %t.160 = load float, float* %x_3.slot, !dbg !21
  store float %t.160, float* %b_2.slot, !dbg !21
  %t.161 = load float, float* %a_2.slot, !dbg !22
  %t.162 = load float, float* %b_2.slot, !dbg !22
  %t.163 = fadd float %t.161, %t.162, !dbg !22
  store float %t.163, float* %x_3.slot, !dbg !22
  br label %if.end.158, !dbg !22
if.else.157:
  br label %if.end.158, !dbg !19
if.end.158:
  %t.164 = load float, float* %x_3.slot, !dbg !16
  store float %t.164, float* %x_7.slot, !dbg !16
  %t.165 = load float, float* %x_7.slot, !dbg !17
  %t.166 = bitcast float %t.165 to i32, !dbg !17
  %t.167 = trunc i32 4 to i16, !dbg !17
  %t.168 = call i32 @air.simd_shuffle_up.i32(i32 %t.166, i16 %t.167), !dbg !17
  %t.169 = bitcast i32 %t.168 to float, !dbg !17
  store float %t.169, float* %y.slot, !dbg !17
  %t.170 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.170, label %if.then.171, label %if.else.172, !dbg !18
if.then.171:
  %t.176 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.177 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.178 = or i1 %t.176, %t.177, !dbg !18
  br i1 %t.178, label %raise.held.175, label %raise.record.174, !dbg !18
raise.record.174:
  %t.181 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.182 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.183 = or i1 %t.181, %t.182, !dbg !18
  br i1 %t.183, label %record.done.180, label %record.write.179, !dbg !18
record.write.179:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !18
  %t.184 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, i16* %t.184, !dbg !18
  %t.185 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, i16* %t.185, !dbg !18
  %t.186 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, i8* %t.186, !dbg !18
  %t.187 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, i64* %t.187, !dbg !18
  br label %link.done.188, !dbg !18
link.done.188:
  store i1 true, i1* %krn.failed.slot, !dbg !18
  br label %record.done.180, !dbg !18
record.done.180:
  br label %return, !dbg !18
raise.held.175:
  br label %if.end.173, !dbg !18
if.else.172:
  br label %if.end.173, !dbg !18
if.end.173:
  %t.189 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !19
  %t.190 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !19
  %t.191 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !19
  %t.192 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !19
  %t.193 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !19
  %t.194 = mul i32 %t.190, %t.192, !dbg !19
  %t.195 = mul i32 %t.191, %t.192, !dbg !19
  %t.196 = mul i32 %t.195, %t.193, !dbg !19
  %t.197 = add i32 %t.189, %t.194, !dbg !19
  %t.198 = add i32 %t.197, %t.196, !dbg !19
  %t.199 = urem i32 %t.198, 32, !dbg !19
  %t.200 = icmp eq i32 32, 0, !dbg !19
  %t.201 = select i1 %t.200, i32 1, i32 32, !dbg !19
  %t.202 = urem i32 %t.199, %t.201, !dbg !19
  %t.203 = icmp uge i32 %t.202, 4, !dbg !19
  br i1 %t.203, label %if.then.204, label %if.else.205, !dbg !19
if.then.204:
  %t.207 = load float, float* %y.slot, !dbg !20
  store float %t.207, float* %a_3.slot, !dbg !20
  %t.208 = load float, float* %x_3.slot, !dbg !21
  store float %t.208, float* %b_3.slot, !dbg !21
  %t.209 = load float, float* %a_3.slot, !dbg !22
  %t.210 = load float, float* %b_3.slot, !dbg !22
  %t.211 = fadd float %t.209, %t.210, !dbg !22
  store float %t.211, float* %x_3.slot, !dbg !22
  br label %if.end.206, !dbg !22
if.else.205:
  br label %if.end.206, !dbg !19
if.end.206:
  %t.212 = load float, float* %x_3.slot, !dbg !16
  store float %t.212, float* %x_8.slot, !dbg !16
  %t.213 = load float, float* %x_8.slot, !dbg !17
  %t.214 = bitcast float %t.213 to i32, !dbg !17
  %t.215 = trunc i32 8 to i16, !dbg !17
  %t.216 = call i32 @air.simd_shuffle_up.i32(i32 %t.214, i16 %t.215), !dbg !17
  %t.217 = bitcast i32 %t.216 to float, !dbg !17
  store float %t.217, float* %y.slot, !dbg !17
  %t.218 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.218, label %if.then.219, label %if.else.220, !dbg !18
if.then.219:
  %t.224 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.225 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.226 = or i1 %t.224, %t.225, !dbg !18
  br i1 %t.226, label %raise.held.223, label %raise.record.222, !dbg !18
raise.record.222:
  %t.229 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.230 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.231 = or i1 %t.229, %t.230, !dbg !18
  br i1 %t.231, label %record.done.228, label %record.write.227, !dbg !18
record.write.227:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !18
  %t.232 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, i16* %t.232, !dbg !18
  %t.233 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, i16* %t.233, !dbg !18
  %t.234 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, i8* %t.234, !dbg !18
  %t.235 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, i64* %t.235, !dbg !18
  br label %link.done.236, !dbg !18
link.done.236:
  store i1 true, i1* %krn.failed.slot, !dbg !18
  br label %record.done.228, !dbg !18
record.done.228:
  br label %return, !dbg !18
raise.held.223:
  br label %if.end.221, !dbg !18
if.else.220:
  br label %if.end.221, !dbg !18
if.end.221:
  %t.237 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !19
  %t.238 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !19
  %t.239 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !19
  %t.240 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !19
  %t.241 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !19
  %t.242 = mul i32 %t.238, %t.240, !dbg !19
  %t.243 = mul i32 %t.239, %t.240, !dbg !19
  %t.244 = mul i32 %t.243, %t.241, !dbg !19
  %t.245 = add i32 %t.237, %t.242, !dbg !19
  %t.246 = add i32 %t.245, %t.244, !dbg !19
  %t.247 = urem i32 %t.246, 32, !dbg !19
  %t.248 = icmp eq i32 32, 0, !dbg !19
  %t.249 = select i1 %t.248, i32 1, i32 32, !dbg !19
  %t.250 = urem i32 %t.247, %t.249, !dbg !19
  %t.251 = icmp uge i32 %t.250, 8, !dbg !19
  br i1 %t.251, label %if.then.252, label %if.else.253, !dbg !19
if.then.252:
  %t.255 = load float, float* %y.slot, !dbg !20
  store float %t.255, float* %a_4.slot, !dbg !20
  %t.256 = load float, float* %x_3.slot, !dbg !21
  store float %t.256, float* %b_4.slot, !dbg !21
  %t.257 = load float, float* %a_4.slot, !dbg !22
  %t.258 = load float, float* %b_4.slot, !dbg !22
  %t.259 = fadd float %t.257, %t.258, !dbg !22
  store float %t.259, float* %x_3.slot, !dbg !22
  br label %if.end.254, !dbg !22
if.else.253:
  br label %if.end.254, !dbg !19
if.end.254:
  %t.260 = load float, float* %x_3.slot, !dbg !16
  store float %t.260, float* %x_9.slot, !dbg !16
  %t.261 = load float, float* %x_9.slot, !dbg !17
  %t.262 = bitcast float %t.261 to i32, !dbg !17
  %t.263 = trunc i32 16 to i16, !dbg !17
  %t.264 = call i32 @air.simd_shuffle_up.i32(i32 %t.262, i16 %t.263), !dbg !17
  %t.265 = bitcast i32 %t.264 to float, !dbg !17
  store float %t.265, float* %y.slot, !dbg !17
  %t.266 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.266, label %if.then.267, label %if.else.268, !dbg !18
if.then.267:
  %t.272 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.273 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.274 = or i1 %t.272, %t.273, !dbg !18
  br i1 %t.274, label %raise.held.271, label %raise.record.270, !dbg !18
raise.record.270:
  %t.277 = load i1, i1* %krn.failed.slot, !dbg !18
  %t.278 = load i1, i1* %krn.masked.slot, !dbg !18
  %t.279 = or i1 %t.277, %t.278, !dbg !18
  br i1 %t.279, label %record.done.276, label %record.write.275, !dbg !18
record.write.275:
  store %krn.record zeroinitializer, %krn.record* %krn.record.slot, !dbg !18
  %t.280 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, i16* %t.280, !dbg !18
  %t.281 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, i16* %t.281, !dbg !18
  %t.282 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, i8* %t.282, !dbg !18
  %t.283 = getelementptr inbounds %krn.record, %krn.record* %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, i64* %t.283, !dbg !18
  br label %link.done.284, !dbg !18
link.done.284:
  store i1 true, i1* %krn.failed.slot, !dbg !18
  br label %record.done.276, !dbg !18
record.done.276:
  br label %return, !dbg !18
raise.held.271:
  br label %if.end.269, !dbg !18
if.else.268:
  br label %if.end.269, !dbg !18
if.end.269:
  %t.285 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !19
  %t.286 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !19
  %t.287 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !19
  %t.288 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !19
  %t.289 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !19
  %t.290 = mul i32 %t.286, %t.288, !dbg !19
  %t.291 = mul i32 %t.287, %t.288, !dbg !19
  %t.292 = mul i32 %t.291, %t.289, !dbg !19
  %t.293 = add i32 %t.285, %t.290, !dbg !19
  %t.294 = add i32 %t.293, %t.292, !dbg !19
  %t.295 = urem i32 %t.294, 32, !dbg !19
  %t.296 = icmp eq i32 32, 0, !dbg !19
  %t.297 = select i1 %t.296, i32 1, i32 32, !dbg !19
  %t.298 = urem i32 %t.295, %t.297, !dbg !19
  %t.299 = icmp uge i32 %t.298, 16, !dbg !19
  br i1 %t.299, label %if.then.300, label %if.else.301, !dbg !19
if.then.300:
  %t.303 = load float, float* %y.slot, !dbg !20
  store float %t.303, float* %a_5.slot, !dbg !20
  %t.304 = load float, float* %x_3.slot, !dbg !21
  store float %t.304, float* %b_5.slot, !dbg !21
  %t.305 = load float, float* %a_5.slot, !dbg !22
  %t.306 = load float, float* %b_5.slot, !dbg !22
  %t.307 = fadd float %t.305, %t.306, !dbg !22
  store float %t.307, float* %x_3.slot, !dbg !22
  br label %if.end.302, !dbg !22
if.else.301:
  br label %if.end.302, !dbg !19
if.end.302:
  %t.308 = load float, float* %x_3.slot, !dbg !23
  store float %t.308, float* %total.slot, !dbg !23
  %t.309 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !24
  %t.310 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !24
  %t.311 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !24
  %t.312 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !24
  %t.313 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !24
  %t.314 = mul i32 %t.310, %t.312, !dbg !24
  %t.315 = mul i32 %t.311, %t.312, !dbg !24
  %t.316 = mul i32 %t.315, %t.313, !dbg !24
  %t.317 = add i32 %t.309, %t.314, !dbg !24
  %t.318 = add i32 %t.317, %t.316, !dbg !24
  %t.319 = urem i32 %t.318, 32, !dbg !24
  %t.320 = icmp eq i32 %t.319, 31, !dbg !24
  br i1 %t.320, label %if.then.321, label %if.else.322, !dbg !24
if.then.321:
  %t.324 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !25
  %t.325 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !25
  %t.326 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !25
  %t.327 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !25
  %t.328 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !25
  %t.329 = mul i32 %t.325, %t.327, !dbg !25
  %t.330 = mul i32 %t.326, %t.327, !dbg !25
  %t.331 = mul i32 %t.330, %t.328, !dbg !25
  %t.332 = add i32 %t.324, %t.329, !dbg !25
  %t.333 = add i32 %t.332, %t.331, !dbg !25
  %t.334 = udiv i32 %t.333, 32, !dbg !25
  %t.335 = zext i32 %t.334 to i64, !dbg !25
  %t.336 = load float, float* %total.slot, !dbg !25
  %t.339 = load i1, i1* %krn.failed.slot, !dbg !25
  %t.340 = load i1, i1* %krn.masked.slot, !dbg !25
  %t.341 = or i1 %t.339, %t.340, !dbg !25
  br i1 %t.341, label %suppressed.338, label %unfailed.337, !dbg !25
unfailed.337:
  %t.342 = mul i64 %t.335, 4, !dbg !25
  %t.343 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.342, !dbg !25
  %t.344 = bitcast i8 addrspace(3)* %t.343 to float addrspace(3)*, !dbg !25
  store float %t.336, float addrspace(3)* %t.344, align 4, !dbg !25
  br label %suppressed.338, !dbg !25
suppressed.338:
  br label %if.end.323, !dbg !25
if.else.322:
  br label %if.end.323, !dbg !24
if.end.323:
  %t.345 = load float, float* %total.slot, !dbg !26
  store float %t.345, float* %x_10.slot, !dbg !26
  %t.346 = load float, float* %x_10.slot, !dbg !27
  %t.347 = bitcast float %t.346 to i32, !dbg !27
  %t.348 = trunc i32 1 to i16, !dbg !27
  %t.349 = call i32 @air.simd_shuffle_up.i32(i32 %t.347, i16 %t.348), !dbg !27
  %t.350 = bitcast i32 %t.349 to float, !dbg !27
  store float %t.350, float* %x_2.slot, !dbg !27
  %t.351 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !28
  %t.352 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !28
  %t.353 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !28
  %t.354 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !28
  %t.355 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !28
  %t.356 = mul i32 %t.352, %t.354, !dbg !28
  %t.357 = mul i32 %t.353, %t.354, !dbg !28
  %t.358 = mul i32 %t.357, %t.355, !dbg !28
  %t.359 = add i32 %t.351, %t.356, !dbg !28
  %t.360 = add i32 %t.359, %t.358, !dbg !28
  %t.361 = urem i32 %t.360, 32, !dbg !28
  %t.362 = icmp eq i32 %t.361, 0, !dbg !28
  br i1 %t.362, label %if.then.363, label %if.else.364, !dbg !28
if.then.363:
  %t.366 = load float, float* %identity_2.slot, !dbg !29
  store float %t.366, float* %x_2.slot, !dbg !29
  br label %if.end.365, !dbg !29
if.else.364:
  br label %if.end.365, !dbg !28
if.end.365:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !30
  %t.367 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !31
  %t.368 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !31
  %t.369 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !31
  %t.370 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !31
  %t.371 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !31
  %t.372 = mul i32 %t.368, %t.370, !dbg !31
  %t.373 = mul i32 %t.369, %t.370, !dbg !31
  %t.374 = mul i32 %t.373, %t.371, !dbg !31
  %t.375 = add i32 %t.367, %t.372, !dbg !31
  %t.376 = add i32 %t.375, %t.374, !dbg !31
  %t.377 = udiv i32 %t.376, 32, !dbg !31
  %t.378 = icmp ugt i32 %t.377, 0, !dbg !31
  br i1 %t.378, label %if.then.379, label %if.else.380, !dbg !31
if.then.379:
  %t.385 = load i1, i1* %krn.failed.slot, !dbg !32
  %t.386 = load i1, i1* %krn.masked.slot, !dbg !32
  %t.387 = or i1 %t.385, %t.386, !dbg !32
  br i1 %t.387, label %suppressed.383, label %unfailed.382, !dbg !32
unfailed.382:
  %t.388 = mul i64 0, 4, !dbg !32
  %t.389 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.388, !dbg !32
  %t.390 = bitcast i8 addrspace(3)* %t.389 to float addrspace(3)*, !dbg !32
  %t.391 = load float, float addrspace(3)* %t.390, align 4, !dbg !32
  br label %joined.384, !dbg !32
suppressed.383:
  br label %joined.384, !dbg !32
joined.384:
  %t.392 = phi float [ %t.391, %unfailed.382 ], [ 0x0000000000000000, %suppressed.383 ], !dbg !32
  store float %t.392, float* %carry.slot, !dbg !32
  %t.393 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !33
  %t.394 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !33
  %t.395 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !33
  %t.396 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !33
  %t.397 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !33
  %t.398 = mul i32 %t.394, %t.396, !dbg !33
  %t.399 = mul i32 %t.395, %t.396, !dbg !33
  %t.400 = mul i32 %t.399, %t.397, !dbg !33
  %t.401 = add i32 %t.393, %t.398, !dbg !33
  %t.402 = add i32 %t.401, %t.400, !dbg !33
  %t.403 = udiv i32 %t.402, 32, !dbg !33
  store i32 %t.403, i32* %_stop_2.slot, !dbg !33
  %t.405 = zext i32 1 to i64, !dbg !33
  store i64 %t.405, i64* %krn.count.404.slot, !dbg !33
  %t.406 = load i32, i32* %_stop_2.slot, !dbg !33
  %t.407 = zext i32 %t.406 to i64, !dbg !33
  br label %for.head.408, !dbg !33
for.head.408:
  %t.411 = load i64, i64* %krn.count.404.slot, !dbg !33
  %t.412 = icmp ult i64 %t.411, %t.407, !dbg !33
  br i1 %t.412, label %for.body.409, label %for.end.410, !dbg !33
for.body.409:
  %t.413 = load i64, i64* %krn.count.404.slot, !dbg !33
  %t.414 = trunc i64 %t.413 to i32, !dbg !33
  store i32 %t.414, i32* %w.slot, !dbg !33
  %t.415 = load float, float* %carry.slot, !dbg !34
  store float %t.415, float* %a_6.slot, !dbg !34
  %t.416 = load i32, i32* %w.slot, !dbg !35
  %t.417 = zext i32 %t.416 to i64, !dbg !35
  %t.421 = load i1, i1* %krn.failed.slot, !dbg !35
  %t.422 = load i1, i1* %krn.masked.slot, !dbg !35
  %t.423 = or i1 %t.421, %t.422, !dbg !35
  br i1 %t.423, label %suppressed.419, label %unfailed.418, !dbg !35
unfailed.418:
  %t.424 = mul i64 %t.417, 4, !dbg !35
  %t.425 = getelementptr i8, i8 addrspace(3)* bitcast ([32 x float] addrspace(3)* @shared.shared0 to i8 addrspace(3)*), i64 %t.424, !dbg !35
  %t.426 = bitcast i8 addrspace(3)* %t.425 to float addrspace(3)*, !dbg !35
  %t.427 = load float, float addrspace(3)* %t.426, align 4, !dbg !35
  br label %joined.420, !dbg !35
suppressed.419:
  br label %joined.420, !dbg !35
joined.420:
  %t.428 = phi float [ %t.427, %unfailed.418 ], [ 0x0000000000000000, %suppressed.419 ], !dbg !35
  store float %t.428, float* %b_6.slot, !dbg !35
  %t.429 = load float, float* %a_6.slot, !dbg !36
  %t.430 = load float, float* %b_6.slot, !dbg !36
  %t.431 = fadd float %t.429, %t.430, !dbg !36
  store float %t.431, float* %carry.slot, !dbg !36
  %t.432 = load i64, i64* %krn.count.404.slot, !dbg !36
  %t.433 = add i64 %t.432, 1, !dbg !36
  store i64 %t.433, i64* %krn.count.404.slot, !dbg !36
  br label %for.head.408, !dbg !36
for.end.410:
  %t.434 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !37
  %t.435 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !37
  %t.436 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !37
  %t.437 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !37
  %t.438 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !37
  %t.439 = mul i32 %t.435, %t.437, !dbg !37
  %t.440 = mul i32 %t.436, %t.437, !dbg !37
  %t.441 = mul i32 %t.440, %t.438, !dbg !37
  %t.442 = add i32 %t.434, %t.439, !dbg !37
  %t.443 = add i32 %t.442, %t.441, !dbg !37
  %t.444 = urem i32 %t.443, 32, !dbg !37
  %t.445 = icmp eq i32 %t.444, 0, !dbg !37
  br i1 %t.445, label %if.then.446, label %if.else.447, !dbg !37
if.then.446:
  %t.449 = load float, float* %carry.slot, !dbg !37
  store float %t.449, float* %conditional_2.slot, !dbg !37
  br label %if.end.448, !dbg !37
if.else.447:
  %t.450 = load float, float* %carry.slot, !dbg !38
  store float %t.450, float* %a_7.slot, !dbg !38
  %t.451 = load float, float* %x_2.slot, !dbg !39
  store float %t.451, float* %b_7.slot, !dbg !39
  %t.452 = load float, float* %a_7.slot, !dbg !37
  %t.453 = load float, float* %b_7.slot, !dbg !37
  %t.454 = fadd float %t.452, %t.453, !dbg !37
  store float %t.454, float* %conditional_2.slot, !dbg !37
  br label %if.end.448, !dbg !37
if.end.448:
  %t.455 = load float, float* %conditional_2.slot, !dbg !40
  store float %t.455, float* %x_2.slot, !dbg !40
  br label %if.end.381, !dbg !40
if.else.380:
  br label %if.end.381, !dbg !31
if.end.381:
  call void @air.wg.barrier(i32 3, i32 5, i32 1), !dbg !41
  %t.456 = load float, float* %x_2.slot, !dbg !42
  store float %t.456, float* %before.slot, !dbg !42
  %t.457 = load float, float* %before.slot, !dbg !43
  store float %t.457, float* %a_8.slot, !dbg !43
  %t.458 = load float, float* %value.slot, !dbg !44
  store float %t.458, float* %b_8.slot, !dbg !44
  %t.459 = load float, float* %a_8.slot, !dbg !45
  %t.460 = load float, float* %b_8.slot, !dbg !45
  %t.461 = fadd float %t.459, %t.460, !dbg !45
  store float %t.461, float* %scan.slot, !dbg !45
  %t.462 = load i64, i64* %i.slot, !dbg !46
  %t.463 = icmp ult i64 %t.462, %x_n0, !dbg !46
  br i1 %t.463, label %if.then.464, label %if.else.465, !dbg !46
if.then.464:
  %t.467 = load i64, i64* %i.slot, !dbg !47
  %t.468 = load float, float* %scan.slot, !dbg !47
  %t.471 = load i1, i1* %krn.failed.slot, !dbg !47
  %t.472 = load i1, i1* %krn.masked.slot, !dbg !47
  %t.473 = or i1 %t.471, %t.472, !dbg !47
  br i1 %t.473, label %suppressed.470, label %unfailed.469, !dbg !47
unfailed.469:
  %t.474 = mul i64 %t.467, %out_s0, !dbg !47
  %t.475 = add i64 %out_off, %t.474, !dbg !47
  %t.476 = mul i64 %t.475, 4, !dbg !47
  %t.477 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.476, !dbg !47
  %t.478 = bitcast i8 addrspace(1)* %t.477 to float addrspace(1)*, !dbg !47
  store float %t.468, float addrspace(1)* %t.478, align 4, !dbg !47
  br label %suppressed.470, !dbg !47
suppressed.470:
  br label %if.end.466, !dbg !47
if.else.465:
  br label %if.end.466, !dbg !46
if.end.466:
  %t.479 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !48
  %t.480 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !48
  %t.481 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !48
  %t.482 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !48
  %t.483 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !48
  %t.484 = mul i32 %t.480, %t.482, !dbg !48
  %t.485 = mul i32 %t.481, %t.482, !dbg !48
  %t.486 = mul i32 %t.485, %t.483, !dbg !48
  %t.487 = add i32 %t.479, %t.484, !dbg !48
  %t.488 = add i32 %t.487, %t.486, !dbg !48
  %t.489 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !48
  %t.490 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !48
  %t.491 = mul i32 %t.489, %t.490, !dbg !48
  %t.492 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !48
  %t.493 = mul i32 %t.491, %t.492, !dbg !48
  %t.494 = sub i32 %t.493, 1, !dbg !48
  %t.495 = icmp eq i32 %t.488, %t.494, !dbg !48
  br i1 %t.495, label %if.then.496, label %if.else.497, !dbg !48
if.then.496:
  %t.499 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !49
  %t.500 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !49
  %t.501 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !49
  %t.502 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !49
  %t.503 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !49
  %t.504 = mul i32 %t.500, %t.502, !dbg !49
  %t.505 = mul i32 %t.501, %t.502, !dbg !49
  %t.506 = mul i32 %t.505, %t.503, !dbg !49
  %t.507 = add i32 %t.499, %t.504, !dbg !49
  %t.508 = add i32 %t.507, %t.506, !dbg !49
  %t.509 = zext i32 %t.508 to i64, !dbg !49
  %t.510 = load float, float* %scan.slot, !dbg !49
  %t.513 = load i1, i1* %krn.failed.slot, !dbg !49
  %t.514 = load i1, i1* %krn.masked.slot, !dbg !49
  %t.515 = or i1 %t.513, %t.514, !dbg !49
  br i1 %t.515, label %suppressed.512, label %unfailed.511, !dbg !49
unfailed.511:
  %t.516 = mul i64 %t.509, %totals_s0, !dbg !49
  %t.517 = add i64 %totals_off, %t.516, !dbg !49
  %t.518 = mul i64 %t.517, 4, !dbg !49
  %t.519 = getelementptr i8, i8 addrspace(1)* %totals, i64 %t.518, !dbg !49
  %t.520 = bitcast i8 addrspace(1)* %t.519 to float addrspace(1)*, !dbg !49
  store float %t.510, float addrspace(1)* %t.520, align 4, !dbg !49
  br label %suppressed.512, !dbg !49
suppressed.512:
  br label %if.end.498, !dbg !49
if.else.497:
  br label %if.end.498, !dbg !48
if.end.498:
  br label %return, !dbg !6
return:
  %t.523 = load i1, i1* %krn.failed.slot, !dbg !6
  br i1 %t.523, label %report.521, label %done.522, !dbg !6
report.521:
  %t.524 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !6
  %t.525 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !6
  %t.526 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2, !dbg !6
  %t.527 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !6
  %t.528 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !6
  %t.529 = mul i32 %t.525, %t.527, !dbg !6
  %t.530 = mul i32 %t.526, %t.527, !dbg !6
  %t.531 = mul i32 %t.530, %t.528, !dbg !6
  %t.532 = add i32 %t.524, %t.529, !dbg !6
  %t.533 = add i32 %t.532, %t.531, !dbg !6
  %t.534 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !6
  %t.535 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !6
  %t.536 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !6
  %t.537 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !6
  %t.538 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !6
  %t.539 = mul i32 %t.535, %t.537, !dbg !6
  %t.540 = mul i32 %t.536, %t.537, !dbg !6
  %t.541 = mul i32 %t.540, %t.538, !dbg !6
  %t.542 = add i32 %t.534, %t.539, !dbg !6
  %t.543 = add i32 %t.542, %t.541, !dbg !6
  call void @_krn_report(i8 addrspace(1)* %krn.err, %krn.record* %krn.record.slot, i32 %t.533, i32 %t.543), !dbg !6
  br label %done.522, !dbg !6
done.522:
  ret void, !dbg !6
}
!air.kernel = !{!61}
!air.version = !{!62}
!air.language_version = !{!63}
!air.compile_options = !{!64, !65}
!llvm.module.flags = !{!66, !67, !68, !69, !70, !71, !72}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib/tensor_prefix.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "block_scan", scope: !1, file: !1, line: 29, type: !4, scopeLine: 29, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 29, column: 1, scope: !5)
!7 = !DILocation(line: 37, column: 5, scope: !5)
!8 = !DILocation(line: 38, column: 5, scope: !5)
!9 = !DILocation(line: 40, column: 35, scope: !5)
!10 = !DILocation(line: 40, column: 52, scope: !5)
!11 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/frontend/groups/cg.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/frontend/groups")
!12 = !DILexicalBlockFile(scope: !5, file: !11, discriminator: 0)
!13 = !DILocation(line: 328, column: 37, scope: !12)
!14 = !DILocation(line: 441, column: 29, scope: !12)
!15 = !DILocation(line: 441, column: 9, scope: !12)
!16 = !DILocation(line: 443, column: 30, scope: !12)
!17 = !DILocation(line: 443, column: 13, scope: !12)
!18 = !DILocation(line: 386, column: 16, scope: !12)
!19 = !DILocation(line: 444, column: 13, scope: !12)
!20 = !DILocation(line: 445, column: 24, scope: !12)
!21 = !DILocation(line: 445, column: 27, scope: !12)
!22 = !DILocation(line: 445, column: 17, scope: !12)
!23 = !DILocation(line: 328, column: 9, scope: !12)
!24 = !DILocation(line: 329, column: 9, scope: !12)
!25 = !DILocation(line: 330, column: 13, scope: !12)
!26 = !DILocation(line: 331, column: 26, scope: !12)
!27 = !DILocation(line: 331, column: 9, scope: !12)
!28 = !DILocation(line: 332, column: 9, scope: !12)
!29 = !DILocation(line: 333, column: 13, scope: !12)
!30 = !DILocation(line: 334, column: 9, scope: !12)
!31 = !DILocation(line: 335, column: 9, scope: !12)
!32 = !DILocation(line: 336, column: 13, scope: !12)
!33 = !DILocation(line: 337, column: 13, scope: !12)
!34 = !DILocation(line: 338, column: 28, scope: !12)
!35 = !DILocation(line: 338, column: 35, scope: !12)
!36 = !DILocation(line: 338, column: 17, scope: !12)
!37 = !DILocation(line: 339, column: 17, scope: !12)
!38 = !DILocation(line: 339, column: 51, scope: !12)
!39 = !DILocation(line: 339, column: 58, scope: !12)
!40 = !DILocation(line: 339, column: 13, scope: !12)
!41 = !DILocation(line: 340, column: 9, scope: !12)
!42 = !DILocation(line: 40, column: 5, scope: !5)
!43 = !DILocation(line: 41, column: 21, scope: !5)
!44 = !DILocation(line: 41, column: 29, scope: !5)
!45 = !DILocation(line: 41, column: 5, scope: !5)
!46 = !DILocation(line: 42, column: 5, scope: !5)
!47 = !DILocation(line: 46, column: 13, scope: !5)
!48 = !DILocation(line: 47, column: 5, scope: !5)
!49 = !DILocation(line: 48, column: 9, scope: !5)
!50 = !{}
!51 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!52 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!53 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!54 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uchar"}
!55 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 96, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!56 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!57 = !{i32 6, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!58 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!59 = !{i32 8, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!60 = !{!51, !52, !53, !54, !55, !56, !57, !58, !59}
!61 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @block_scan, !50, !60}
!62 = !{i32 2, i32 9, i32 0}
!63 = !{!"Metal", i32 4, i32 1, i32 0}
!64 = !{!"air.compile.denorms_disable"}
!65 = !{!"air.compile.fast_math_disable"}
!66 = !{i32 1, !"wchar_size", i32 4}
!67 = !{i32 7, !"air.max_device_buffers", i32 31}
!68 = !{i32 7, !"air.max_constant_buffers", i32 31}
!69 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!70 = !{i32 7, !"air.max_textures", i32 128}
!71 = !{i32 7, !"air.max_read_write_textures", i32 8}
!72 = !{i32 7, !"air.max_samplers", i32 16}
