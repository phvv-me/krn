; krn 0.0.1, kernel block_scan, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@shared.shared0 = internal addrspace(3) global [32 x float] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.shfl.sync.up.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()
%krn.record = type <{ i8, i8, i8, i8, i16, i16, i16, i16, i32, i32, i32, i64, [8 x i64] }>
define internal void @_krn_report(ptr addrspace(1) %buffer, ptr %record, i32 %block, i32 %thread) {
  %claim = atomicrmw add ptr addrspace(1) %buffer, i32 1 monotonic
  %wrapped = icmp eq i32 %claim, 4294967295
  br i1 %wrapped, label %saturate, label %room
saturate:
  %flags = getelementptr i8, ptr addrspace(1) %buffer, i64 4
  %unused = atomicrmw or ptr addrspace(1) %flags, i32 1 monotonic
  br label %room
room:
  %capacity.at = getelementptr i8, ptr addrspace(1) %buffer, i64 8
  %capacity = load i32, ptr addrspace(1) %capacity.at, align 4
  %fits = icmp ult i32 %claim, %capacity
  br i1 %fits, label %write, label %done
write:
  %index = zext i32 %claim to i64
  %offset = mul i64 %index, 96
  %records = getelementptr i8, ptr addrspace(1) %buffer, i64 16
  %slot = getelementptr i8, ptr addrspace(1) %records, i64 %offset
  %word = load %krn.record, ptr %record, align 8
  %stamped = insertvalue %krn.record %word, i8 2, 0
  %kinded = insertvalue %krn.record %stamped, i8 2, 1
  %sequenced = insertvalue %krn.record %kinded, i32 %claim, 8
  %blocked = insertvalue %krn.record %sequenced, i32 %block, 9
  %threaded = insertvalue %krn.record %blocked, i32 %thread, 10
  store %krn.record %threaded, ptr addrspace(1) %slot, align 8
  br label %done
done:
  ret void
}

define ptx_kernel void @block_scan(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_s0.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_s0.arg, i64 %out_off, ptr addrspace(1) noalias nocapture %totals, i64 %totals_n0, i64 %totals_s0.arg, i64 %totals_off, float %identity, i64 %product, i64 %exclusive, ptr addrspace(1) %krn.err) !dbg !5 {
krn.entry:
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
  %krn.count.390.slot = alloca i64, !dbg !6
  %a_6.slot = alloca float, !dbg !6
  %b_6.slot = alloca float, !dbg !6
  %conditional_2.slot = alloca float, !dbg !6
  %a_7.slot = alloca float, !dbg !6
  %b_7.slot = alloca float, !dbg !6
  %before.slot = alloca float, !dbg !6
  %a_8.slot = alloca float, !dbg !6
  %b_8.slot = alloca float, !dbg !6
  %scan.slot = alloca float, !dbg !6
  store i1 false, ptr %krn.failed.slot, !dbg !6
  store i1 false, ptr %krn.masked.slot, !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !7
  %t.2 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  %t.3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !7
  %t.4 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !7
  %t.5 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  %t.12 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.13 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.14 = mul i32 %t.12, %t.13, !dbg !7
  %t.15 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !7
  %t.16 = mul i32 %t.14, %t.15, !dbg !7
  %t.17 = zext i32 %t.16 to i64, !dbg !7
  %t.18 = mul i64 %t.11, %t.17, !dbg !7
  %t.19 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !7
  %t.20 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !7
  %t.21 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !7
  %t.22 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.23 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.24 = mul i32 %t.20, %t.22, !dbg !7
  %t.25 = mul i32 %t.21, %t.22, !dbg !7
  %t.26 = mul i32 %t.25, %t.23, !dbg !7
  %t.27 = add i32 %t.19, %t.24, !dbg !7
  %t.28 = add i32 %t.27, %t.26, !dbg !7
  %t.29 = zext i32 %t.28 to i64, !dbg !7
  %t.30 = add i64 %t.18, %t.29, !dbg !7
  store i64 %t.30, ptr %i.slot, !dbg !7
  %t.31 = load i64, ptr %i.slot, !dbg !8
  %t.32 = icmp ult i64 %t.31, %x_n0, !dbg !8
  br i1 %t.32, label %select.then.33, label %select.else.34, !dbg !8
select.then.33:
  %t.36 = load i64, ptr %i.slot, !dbg !8
  %t.40 = load i1, ptr %krn.failed.slot, !dbg !8
  %t.41 = load i1, ptr %krn.masked.slot, !dbg !8
  %t.42 = or i1 %t.40, %t.41, !dbg !8
  br i1 %t.42, label %suppressed.38, label %unfailed.37, !dbg !8
unfailed.37:
  %t.43 = mul i64 %t.36, %x_s0, !dbg !8
  %t.44 = add i64 %x_off, %t.43, !dbg !8
  %t.45 = getelementptr float, ptr addrspace(1) %x, i64 %t.44, !dbg !8
  %t.46 = load float, ptr addrspace(1) %t.45, align 4, !dbg !8
  br label %joined.39, !dbg !8
suppressed.38:
  br label %joined.39, !dbg !8
joined.39:
  %t.47 = phi float [ %t.46, %unfailed.37 ], [ 0x0000000000000000, %suppressed.38 ], !dbg !8
  br label %select.end.35, !dbg !8
select.else.34:
  %t.51 = load i1, ptr %krn.failed.slot, !dbg !8
  %t.52 = load i1, ptr %krn.masked.slot, !dbg !8
  %t.53 = or i1 %t.51, %t.52, !dbg !8
  br i1 %t.53, label %suppressed.49, label %unfailed.48, !dbg !8
unfailed.48:
  %t.54 = mul i64 0, %x_s0, !dbg !8
  %t.55 = add i64 %x_off, %t.54, !dbg !8
  %t.56 = getelementptr float, ptr addrspace(1) %x, i64 %t.55, !dbg !8
  %t.57 = load float, ptr addrspace(1) %t.56, align 4, !dbg !8
  br label %joined.50, !dbg !8
suppressed.49:
  br label %joined.50, !dbg !8
joined.50:
  %t.58 = phi float [ %t.57, %unfailed.48 ], [ 0x0000000000000000, %suppressed.49 ], !dbg !8
  br label %select.end.35, !dbg !8
select.end.35:
  %t.59 = phi float [ %t.47, %joined.39 ], [ %t.58, %joined.50 ], !dbg !8
  store float %t.59, ptr %value.slot, !dbg !8
  %t.60 = load float, ptr %value.slot, !dbg !9
  store float %t.60, ptr %x_2.slot, !dbg !9
  store float %identity, ptr %identity_2.slot, !dbg !10
  %t.61 = load float, ptr %x_2.slot, !dbg !13
  store float %t.61, ptr %x_3.slot, !dbg !13
  %t.62 = load float, ptr %x_3.slot, !dbg !14
  store float %t.62, ptr %x_4.slot, !dbg !14
  %t.63 = load float, ptr %x_4.slot, !dbg !15
  store float %t.63, ptr %x_3.slot, !dbg !15
  %t.64 = load float, ptr %x_3.slot, !dbg !16
  store float %t.64, ptr %x_5.slot, !dbg !16
  %t.65 = load float, ptr %x_5.slot, !dbg !17
  %t.66 = bitcast float %t.65 to i32, !dbg !17
  %t.67 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.66, i32 1, i32 0), !dbg !17
  %t.68 = bitcast i32 %t.67 to float, !dbg !17
  store float %t.68, ptr %y.slot, !dbg !17
  %t.69 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.69, label %if.then.70, label %if.else.71, !dbg !18
if.then.70:
  %t.75 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.76 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.77 = or i1 %t.75, %t.76, !dbg !18
  br i1 %t.77, label %raise.held.74, label %raise.record.73, !dbg !18
raise.record.73:
  %t.80 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.81 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.82 = or i1 %t.80, %t.81, !dbg !18
  br i1 %t.82, label %record.done.79, label %record.write.78, !dbg !18
record.write.78:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.83 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, ptr %t.83, !dbg !18
  %t.84 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.84, !dbg !18
  %t.85 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.85, !dbg !18
  %t.86 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, ptr %t.86, !dbg !18
  br label %link.done.87, !dbg !18
link.done.87:
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.79, !dbg !18
record.done.79:
  br label %return, !dbg !18
raise.held.74:
  br label %if.end.72, !dbg !18
if.else.71:
  br label %if.end.72, !dbg !18
if.end.72:
  %t.88 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !19
  %t.89 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !19
  %t.90 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !19
  %t.91 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !19
  %t.92 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !19
  %t.93 = mul i32 %t.89, %t.91, !dbg !19
  %t.94 = mul i32 %t.90, %t.91, !dbg !19
  %t.95 = mul i32 %t.94, %t.92, !dbg !19
  %t.96 = add i32 %t.88, %t.93, !dbg !19
  %t.97 = add i32 %t.96, %t.95, !dbg !19
  %t.98 = urem i32 %t.97, 32, !dbg !19
  %t.99 = icmp eq i32 32, 0, !dbg !19
  %t.100 = select i1 %t.99, i32 1, i32 32, !dbg !19
  %t.101 = urem i32 %t.98, %t.100, !dbg !19
  %t.102 = icmp uge i32 %t.101, 1, !dbg !19
  br i1 %t.102, label %if.then.103, label %if.else.104, !dbg !19
if.then.103:
  %t.106 = load float, ptr %y.slot, !dbg !20
  store float %t.106, ptr %a.slot, !dbg !20
  %t.107 = load float, ptr %x_3.slot, !dbg !21
  store float %t.107, ptr %b.slot, !dbg !21
  %t.108 = load float, ptr %a.slot, !dbg !22
  %t.109 = load float, ptr %b.slot, !dbg !22
  %t.110 = fadd float %t.108, %t.109, !dbg !22
  store float %t.110, ptr %x_3.slot, !dbg !22
  br label %if.end.105, !dbg !22
if.else.104:
  br label %if.end.105, !dbg !19
if.end.105:
  %t.111 = load float, ptr %x_3.slot, !dbg !16
  store float %t.111, ptr %x_6.slot, !dbg !16
  %t.112 = load float, ptr %x_6.slot, !dbg !17
  %t.113 = bitcast float %t.112 to i32, !dbg !17
  %t.114 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.113, i32 2, i32 0), !dbg !17
  %t.115 = bitcast i32 %t.114 to float, !dbg !17
  store float %t.115, ptr %y.slot, !dbg !17
  %t.116 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.116, label %if.then.117, label %if.else.118, !dbg !18
if.then.117:
  %t.122 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.123 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.124 = or i1 %t.122, %t.123, !dbg !18
  br i1 %t.124, label %raise.held.121, label %raise.record.120, !dbg !18
raise.record.120:
  %t.127 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.128 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.129 = or i1 %t.127, %t.128, !dbg !18
  br i1 %t.129, label %record.done.126, label %record.write.125, !dbg !18
record.write.125:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.130 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, ptr %t.130, !dbg !18
  %t.131 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.131, !dbg !18
  %t.132 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.132, !dbg !18
  %t.133 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, ptr %t.133, !dbg !18
  br label %link.done.134, !dbg !18
link.done.134:
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.126, !dbg !18
record.done.126:
  br label %return, !dbg !18
raise.held.121:
  br label %if.end.119, !dbg !18
if.else.118:
  br label %if.end.119, !dbg !18
if.end.119:
  %t.135 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !19
  %t.136 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !19
  %t.137 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !19
  %t.138 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !19
  %t.139 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !19
  %t.140 = mul i32 %t.136, %t.138, !dbg !19
  %t.141 = mul i32 %t.137, %t.138, !dbg !19
  %t.142 = mul i32 %t.141, %t.139, !dbg !19
  %t.143 = add i32 %t.135, %t.140, !dbg !19
  %t.144 = add i32 %t.143, %t.142, !dbg !19
  %t.145 = urem i32 %t.144, 32, !dbg !19
  %t.146 = icmp eq i32 32, 0, !dbg !19
  %t.147 = select i1 %t.146, i32 1, i32 32, !dbg !19
  %t.148 = urem i32 %t.145, %t.147, !dbg !19
  %t.149 = icmp uge i32 %t.148, 2, !dbg !19
  br i1 %t.149, label %if.then.150, label %if.else.151, !dbg !19
if.then.150:
  %t.153 = load float, ptr %y.slot, !dbg !20
  store float %t.153, ptr %a_2.slot, !dbg !20
  %t.154 = load float, ptr %x_3.slot, !dbg !21
  store float %t.154, ptr %b_2.slot, !dbg !21
  %t.155 = load float, ptr %a_2.slot, !dbg !22
  %t.156 = load float, ptr %b_2.slot, !dbg !22
  %t.157 = fadd float %t.155, %t.156, !dbg !22
  store float %t.157, ptr %x_3.slot, !dbg !22
  br label %if.end.152, !dbg !22
if.else.151:
  br label %if.end.152, !dbg !19
if.end.152:
  %t.158 = load float, ptr %x_3.slot, !dbg !16
  store float %t.158, ptr %x_7.slot, !dbg !16
  %t.159 = load float, ptr %x_7.slot, !dbg !17
  %t.160 = bitcast float %t.159 to i32, !dbg !17
  %t.161 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.160, i32 4, i32 0), !dbg !17
  %t.162 = bitcast i32 %t.161 to float, !dbg !17
  store float %t.162, ptr %y.slot, !dbg !17
  %t.163 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.163, label %if.then.164, label %if.else.165, !dbg !18
if.then.164:
  %t.169 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.170 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.171 = or i1 %t.169, %t.170, !dbg !18
  br i1 %t.171, label %raise.held.168, label %raise.record.167, !dbg !18
raise.record.167:
  %t.174 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.175 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.176 = or i1 %t.174, %t.175, !dbg !18
  br i1 %t.176, label %record.done.173, label %record.write.172, !dbg !18
record.write.172:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.177 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, ptr %t.177, !dbg !18
  %t.178 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.178, !dbg !18
  %t.179 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.179, !dbg !18
  %t.180 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, ptr %t.180, !dbg !18
  br label %link.done.181, !dbg !18
link.done.181:
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.173, !dbg !18
record.done.173:
  br label %return, !dbg !18
raise.held.168:
  br label %if.end.166, !dbg !18
if.else.165:
  br label %if.end.166, !dbg !18
if.end.166:
  %t.182 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !19
  %t.183 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !19
  %t.184 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !19
  %t.185 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !19
  %t.186 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !19
  %t.187 = mul i32 %t.183, %t.185, !dbg !19
  %t.188 = mul i32 %t.184, %t.185, !dbg !19
  %t.189 = mul i32 %t.188, %t.186, !dbg !19
  %t.190 = add i32 %t.182, %t.187, !dbg !19
  %t.191 = add i32 %t.190, %t.189, !dbg !19
  %t.192 = urem i32 %t.191, 32, !dbg !19
  %t.193 = icmp eq i32 32, 0, !dbg !19
  %t.194 = select i1 %t.193, i32 1, i32 32, !dbg !19
  %t.195 = urem i32 %t.192, %t.194, !dbg !19
  %t.196 = icmp uge i32 %t.195, 4, !dbg !19
  br i1 %t.196, label %if.then.197, label %if.else.198, !dbg !19
if.then.197:
  %t.200 = load float, ptr %y.slot, !dbg !20
  store float %t.200, ptr %a_3.slot, !dbg !20
  %t.201 = load float, ptr %x_3.slot, !dbg !21
  store float %t.201, ptr %b_3.slot, !dbg !21
  %t.202 = load float, ptr %a_3.slot, !dbg !22
  %t.203 = load float, ptr %b_3.slot, !dbg !22
  %t.204 = fadd float %t.202, %t.203, !dbg !22
  store float %t.204, ptr %x_3.slot, !dbg !22
  br label %if.end.199, !dbg !22
if.else.198:
  br label %if.end.199, !dbg !19
if.end.199:
  %t.205 = load float, ptr %x_3.slot, !dbg !16
  store float %t.205, ptr %x_8.slot, !dbg !16
  %t.206 = load float, ptr %x_8.slot, !dbg !17
  %t.207 = bitcast float %t.206 to i32, !dbg !17
  %t.208 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.207, i32 8, i32 0), !dbg !17
  %t.209 = bitcast i32 %t.208 to float, !dbg !17
  store float %t.209, ptr %y.slot, !dbg !17
  %t.210 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.210, label %if.then.211, label %if.else.212, !dbg !18
if.then.211:
  %t.216 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.217 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.218 = or i1 %t.216, %t.217, !dbg !18
  br i1 %t.218, label %raise.held.215, label %raise.record.214, !dbg !18
raise.record.214:
  %t.221 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.222 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.223 = or i1 %t.221, %t.222, !dbg !18
  br i1 %t.223, label %record.done.220, label %record.write.219, !dbg !18
record.write.219:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.224 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, ptr %t.224, !dbg !18
  %t.225 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.225, !dbg !18
  %t.226 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.226, !dbg !18
  %t.227 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, ptr %t.227, !dbg !18
  br label %link.done.228, !dbg !18
link.done.228:
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.220, !dbg !18
record.done.220:
  br label %return, !dbg !18
raise.held.215:
  br label %if.end.213, !dbg !18
if.else.212:
  br label %if.end.213, !dbg !18
if.end.213:
  %t.229 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !19
  %t.230 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !19
  %t.231 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !19
  %t.232 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !19
  %t.233 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !19
  %t.234 = mul i32 %t.230, %t.232, !dbg !19
  %t.235 = mul i32 %t.231, %t.232, !dbg !19
  %t.236 = mul i32 %t.235, %t.233, !dbg !19
  %t.237 = add i32 %t.229, %t.234, !dbg !19
  %t.238 = add i32 %t.237, %t.236, !dbg !19
  %t.239 = urem i32 %t.238, 32, !dbg !19
  %t.240 = icmp eq i32 32, 0, !dbg !19
  %t.241 = select i1 %t.240, i32 1, i32 32, !dbg !19
  %t.242 = urem i32 %t.239, %t.241, !dbg !19
  %t.243 = icmp uge i32 %t.242, 8, !dbg !19
  br i1 %t.243, label %if.then.244, label %if.else.245, !dbg !19
if.then.244:
  %t.247 = load float, ptr %y.slot, !dbg !20
  store float %t.247, ptr %a_4.slot, !dbg !20
  %t.248 = load float, ptr %x_3.slot, !dbg !21
  store float %t.248, ptr %b_4.slot, !dbg !21
  %t.249 = load float, ptr %a_4.slot, !dbg !22
  %t.250 = load float, ptr %b_4.slot, !dbg !22
  %t.251 = fadd float %t.249, %t.250, !dbg !22
  store float %t.251, ptr %x_3.slot, !dbg !22
  br label %if.end.246, !dbg !22
if.else.245:
  br label %if.end.246, !dbg !19
if.end.246:
  %t.252 = load float, ptr %x_3.slot, !dbg !16
  store float %t.252, ptr %x_9.slot, !dbg !16
  %t.253 = load float, ptr %x_9.slot, !dbg !17
  %t.254 = bitcast float %t.253 to i32, !dbg !17
  %t.255 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.254, i32 16, i32 0), !dbg !17
  %t.256 = bitcast i32 %t.255 to float, !dbg !17
  store float %t.256, ptr %y.slot, !dbg !17
  %t.257 = icmp eq i32 32, 0, !dbg !18
  br i1 %t.257, label %if.then.258, label %if.else.259, !dbg !18
if.then.258:
  %t.263 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.264 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.265 = or i1 %t.263, %t.264, !dbg !18
  br i1 %t.265, label %raise.held.262, label %raise.record.261, !dbg !18
raise.record.261:
  %t.268 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.269 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.270 = or i1 %t.268, %t.269, !dbg !18
  br i1 %t.270, label %record.done.267, label %record.write.266, !dbg !18
record.write.266:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.271 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 9, ptr %t.271, !dbg !18
  %t.272 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.272, !dbg !18
  %t.273 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.273, !dbg !18
  %t.274 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 -1, ptr %t.274, !dbg !18
  br label %link.done.275, !dbg !18
link.done.275:
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.267, !dbg !18
record.done.267:
  br label %return, !dbg !18
raise.held.262:
  br label %if.end.260, !dbg !18
if.else.259:
  br label %if.end.260, !dbg !18
if.end.260:
  %t.276 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !19
  %t.277 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !19
  %t.278 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !19
  %t.279 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !19
  %t.280 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !19
  %t.281 = mul i32 %t.277, %t.279, !dbg !19
  %t.282 = mul i32 %t.278, %t.279, !dbg !19
  %t.283 = mul i32 %t.282, %t.280, !dbg !19
  %t.284 = add i32 %t.276, %t.281, !dbg !19
  %t.285 = add i32 %t.284, %t.283, !dbg !19
  %t.286 = urem i32 %t.285, 32, !dbg !19
  %t.287 = icmp eq i32 32, 0, !dbg !19
  %t.288 = select i1 %t.287, i32 1, i32 32, !dbg !19
  %t.289 = urem i32 %t.286, %t.288, !dbg !19
  %t.290 = icmp uge i32 %t.289, 16, !dbg !19
  br i1 %t.290, label %if.then.291, label %if.else.292, !dbg !19
if.then.291:
  %t.294 = load float, ptr %y.slot, !dbg !20
  store float %t.294, ptr %a_5.slot, !dbg !20
  %t.295 = load float, ptr %x_3.slot, !dbg !21
  store float %t.295, ptr %b_5.slot, !dbg !21
  %t.296 = load float, ptr %a_5.slot, !dbg !22
  %t.297 = load float, ptr %b_5.slot, !dbg !22
  %t.298 = fadd float %t.296, %t.297, !dbg !22
  store float %t.298, ptr %x_3.slot, !dbg !22
  br label %if.end.293, !dbg !22
if.else.292:
  br label %if.end.293, !dbg !19
if.end.293:
  %t.299 = load float, ptr %x_3.slot, !dbg !23
  store float %t.299, ptr %total.slot, !dbg !23
  %t.300 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !24
  %t.301 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !24
  %t.302 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !24
  %t.303 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !24
  %t.304 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !24
  %t.305 = mul i32 %t.301, %t.303, !dbg !24
  %t.306 = mul i32 %t.302, %t.303, !dbg !24
  %t.307 = mul i32 %t.306, %t.304, !dbg !24
  %t.308 = add i32 %t.300, %t.305, !dbg !24
  %t.309 = add i32 %t.308, %t.307, !dbg !24
  %t.310 = urem i32 %t.309, 32, !dbg !24
  %t.311 = icmp eq i32 %t.310, 31, !dbg !24
  br i1 %t.311, label %if.then.312, label %if.else.313, !dbg !24
if.then.312:
  %t.315 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !25
  %t.316 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !25
  %t.317 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !25
  %t.318 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !25
  %t.319 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !25
  %t.320 = mul i32 %t.316, %t.318, !dbg !25
  %t.321 = mul i32 %t.317, %t.318, !dbg !25
  %t.322 = mul i32 %t.321, %t.319, !dbg !25
  %t.323 = add i32 %t.315, %t.320, !dbg !25
  %t.324 = add i32 %t.323, %t.322, !dbg !25
  %t.325 = udiv i32 %t.324, 32, !dbg !25
  %t.326 = zext i32 %t.325 to i64, !dbg !25
  %t.327 = load float, ptr %total.slot, !dbg !25
  %t.330 = load i1, ptr %krn.failed.slot, !dbg !25
  %t.331 = load i1, ptr %krn.masked.slot, !dbg !25
  %t.332 = or i1 %t.330, %t.331, !dbg !25
  br i1 %t.332, label %suppressed.329, label %unfailed.328, !dbg !25
unfailed.328:
  %t.333 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 %t.326, !dbg !25
  store float %t.327, ptr addrspace(3) %t.333, align 4, !dbg !25
  br label %suppressed.329, !dbg !25
suppressed.329:
  br label %if.end.314, !dbg !25
if.else.313:
  br label %if.end.314, !dbg !24
if.end.314:
  %t.334 = load float, ptr %total.slot, !dbg !26
  store float %t.334, ptr %x_10.slot, !dbg !26
  %t.335 = load float, ptr %x_10.slot, !dbg !27
  %t.336 = bitcast float %t.335 to i32, !dbg !27
  %t.337 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.336, i32 1, i32 0), !dbg !27
  %t.338 = bitcast i32 %t.337 to float, !dbg !27
  store float %t.338, ptr %x_2.slot, !dbg !27
  %t.339 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !28
  %t.340 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !28
  %t.341 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !28
  %t.342 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !28
  %t.343 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !28
  %t.344 = mul i32 %t.340, %t.342, !dbg !28
  %t.345 = mul i32 %t.341, %t.342, !dbg !28
  %t.346 = mul i32 %t.345, %t.343, !dbg !28
  %t.347 = add i32 %t.339, %t.344, !dbg !28
  %t.348 = add i32 %t.347, %t.346, !dbg !28
  %t.349 = urem i32 %t.348, 32, !dbg !28
  %t.350 = icmp eq i32 %t.349, 0, !dbg !28
  br i1 %t.350, label %if.then.351, label %if.else.352, !dbg !28
if.then.351:
  %t.354 = load float, ptr %identity_2.slot, !dbg !29
  store float %t.354, ptr %x_2.slot, !dbg !29
  br label %if.end.353, !dbg !29
if.else.352:
  br label %if.end.353, !dbg !28
if.end.353:
  call void @llvm.nvvm.barrier0(), !dbg !30
  %t.355 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !31
  %t.356 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !31
  %t.357 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !31
  %t.358 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !31
  %t.359 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !31
  %t.360 = mul i32 %t.356, %t.358, !dbg !31
  %t.361 = mul i32 %t.357, %t.358, !dbg !31
  %t.362 = mul i32 %t.361, %t.359, !dbg !31
  %t.363 = add i32 %t.355, %t.360, !dbg !31
  %t.364 = add i32 %t.363, %t.362, !dbg !31
  %t.365 = udiv i32 %t.364, 32, !dbg !31
  %t.366 = icmp ugt i32 %t.365, 0, !dbg !31
  br i1 %t.366, label %if.then.367, label %if.else.368, !dbg !31
if.then.367:
  %t.373 = load i1, ptr %krn.failed.slot, !dbg !32
  %t.374 = load i1, ptr %krn.masked.slot, !dbg !32
  %t.375 = or i1 %t.373, %t.374, !dbg !32
  br i1 %t.375, label %suppressed.371, label %unfailed.370, !dbg !32
unfailed.370:
  %t.376 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 0, !dbg !32
  %t.377 = load float, ptr addrspace(3) %t.376, align 4, !dbg !32
  br label %joined.372, !dbg !32
suppressed.371:
  br label %joined.372, !dbg !32
joined.372:
  %t.378 = phi float [ %t.377, %unfailed.370 ], [ 0x0000000000000000, %suppressed.371 ], !dbg !32
  store float %t.378, ptr %carry.slot, !dbg !32
  %t.379 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !33
  %t.380 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !33
  %t.381 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !33
  %t.382 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !33
  %t.383 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !33
  %t.384 = mul i32 %t.380, %t.382, !dbg !33
  %t.385 = mul i32 %t.381, %t.382, !dbg !33
  %t.386 = mul i32 %t.385, %t.383, !dbg !33
  %t.387 = add i32 %t.379, %t.384, !dbg !33
  %t.388 = add i32 %t.387, %t.386, !dbg !33
  %t.389 = udiv i32 %t.388, 32, !dbg !33
  store i32 %t.389, ptr %_stop_2.slot, !dbg !33
  %t.391 = zext i32 1 to i64, !dbg !33
  store i64 %t.391, ptr %krn.count.390.slot, !dbg !33
  %t.392 = load i32, ptr %_stop_2.slot, !dbg !33
  %t.393 = zext i32 %t.392 to i64, !dbg !33
  br label %for.head.394, !dbg !33
for.head.394:
  %t.397 = load i64, ptr %krn.count.390.slot, !dbg !33
  %t.398 = icmp ult i64 %t.397, %t.393, !dbg !33
  br i1 %t.398, label %for.body.395, label %for.end.396, !dbg !33
for.body.395:
  %t.399 = load i64, ptr %krn.count.390.slot, !dbg !33
  %t.400 = trunc i64 %t.399 to i32, !dbg !33
  store i32 %t.400, ptr %w.slot, !dbg !33
  %t.401 = load float, ptr %carry.slot, !dbg !34
  store float %t.401, ptr %a_6.slot, !dbg !34
  %t.402 = load i32, ptr %w.slot, !dbg !35
  %t.403 = zext i32 %t.402 to i64, !dbg !35
  %t.407 = load i1, ptr %krn.failed.slot, !dbg !35
  %t.408 = load i1, ptr %krn.masked.slot, !dbg !35
  %t.409 = or i1 %t.407, %t.408, !dbg !35
  br i1 %t.409, label %suppressed.405, label %unfailed.404, !dbg !35
unfailed.404:
  %t.410 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 %t.403, !dbg !35
  %t.411 = load float, ptr addrspace(3) %t.410, align 4, !dbg !35
  br label %joined.406, !dbg !35
suppressed.405:
  br label %joined.406, !dbg !35
joined.406:
  %t.412 = phi float [ %t.411, %unfailed.404 ], [ 0x0000000000000000, %suppressed.405 ], !dbg !35
  store float %t.412, ptr %b_6.slot, !dbg !35
  %t.413 = load float, ptr %a_6.slot, !dbg !36
  %t.414 = load float, ptr %b_6.slot, !dbg !36
  %t.415 = fadd float %t.413, %t.414, !dbg !36
  store float %t.415, ptr %carry.slot, !dbg !36
  %t.416 = load i64, ptr %krn.count.390.slot, !dbg !36
  %t.417 = add i64 %t.416, 1, !dbg !36
  store i64 %t.417, ptr %krn.count.390.slot, !dbg !36
  br label %for.head.394, !dbg !36
for.end.396:
  %t.418 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !37
  %t.419 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !37
  %t.420 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !37
  %t.421 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !37
  %t.422 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !37
  %t.423 = mul i32 %t.419, %t.421, !dbg !37
  %t.424 = mul i32 %t.420, %t.421, !dbg !37
  %t.425 = mul i32 %t.424, %t.422, !dbg !37
  %t.426 = add i32 %t.418, %t.423, !dbg !37
  %t.427 = add i32 %t.426, %t.425, !dbg !37
  %t.428 = urem i32 %t.427, 32, !dbg !37
  %t.429 = icmp eq i32 %t.428, 0, !dbg !37
  br i1 %t.429, label %if.then.430, label %if.else.431, !dbg !37
if.then.430:
  %t.433 = load float, ptr %carry.slot, !dbg !37
  store float %t.433, ptr %conditional_2.slot, !dbg !37
  br label %if.end.432, !dbg !37
if.else.431:
  %t.434 = load float, ptr %carry.slot, !dbg !38
  store float %t.434, ptr %a_7.slot, !dbg !38
  %t.435 = load float, ptr %x_2.slot, !dbg !39
  store float %t.435, ptr %b_7.slot, !dbg !39
  %t.436 = load float, ptr %a_7.slot, !dbg !37
  %t.437 = load float, ptr %b_7.slot, !dbg !37
  %t.438 = fadd float %t.436, %t.437, !dbg !37
  store float %t.438, ptr %conditional_2.slot, !dbg !37
  br label %if.end.432, !dbg !37
if.end.432:
  %t.439 = load float, ptr %conditional_2.slot, !dbg !40
  store float %t.439, ptr %x_2.slot, !dbg !40
  br label %if.end.369, !dbg !40
if.else.368:
  br label %if.end.369, !dbg !31
if.end.369:
  call void @llvm.nvvm.barrier0(), !dbg !41
  %t.440 = load float, ptr %x_2.slot, !dbg !42
  store float %t.440, ptr %before.slot, !dbg !42
  %t.441 = load float, ptr %before.slot, !dbg !43
  store float %t.441, ptr %a_8.slot, !dbg !43
  %t.442 = load float, ptr %value.slot, !dbg !44
  store float %t.442, ptr %b_8.slot, !dbg !44
  %t.443 = load float, ptr %a_8.slot, !dbg !45
  %t.444 = load float, ptr %b_8.slot, !dbg !45
  %t.445 = fadd float %t.443, %t.444, !dbg !45
  store float %t.445, ptr %scan.slot, !dbg !45
  %t.446 = load i64, ptr %i.slot, !dbg !46
  %t.447 = icmp ult i64 %t.446, %x_n0, !dbg !46
  br i1 %t.447, label %if.then.448, label %if.else.449, !dbg !46
if.then.448:
  %t.451 = load i64, ptr %i.slot, !dbg !47
  %t.452 = load float, ptr %scan.slot, !dbg !47
  %t.455 = load i1, ptr %krn.failed.slot, !dbg !47
  %t.456 = load i1, ptr %krn.masked.slot, !dbg !47
  %t.457 = or i1 %t.455, %t.456, !dbg !47
  br i1 %t.457, label %suppressed.454, label %unfailed.453, !dbg !47
unfailed.453:
  %t.458 = mul i64 %t.451, %out_s0, !dbg !47
  %t.459 = add i64 %out_off, %t.458, !dbg !47
  %t.460 = getelementptr float, ptr addrspace(1) %out, i64 %t.459, !dbg !47
  store float %t.452, ptr addrspace(1) %t.460, align 4, !dbg !47
  br label %suppressed.454, !dbg !47
suppressed.454:
  br label %if.end.450, !dbg !47
if.else.449:
  br label %if.end.450, !dbg !46
if.end.450:
  %t.461 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !48
  %t.462 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !48
  %t.463 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !48
  %t.464 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !48
  %t.465 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !48
  %t.466 = mul i32 %t.462, %t.464, !dbg !48
  %t.467 = mul i32 %t.463, %t.464, !dbg !48
  %t.468 = mul i32 %t.467, %t.465, !dbg !48
  %t.469 = add i32 %t.461, %t.466, !dbg !48
  %t.470 = add i32 %t.469, %t.468, !dbg !48
  %t.471 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !48
  %t.472 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !48
  %t.473 = mul i32 %t.471, %t.472, !dbg !48
  %t.474 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !48
  %t.475 = mul i32 %t.473, %t.474, !dbg !48
  %t.476 = sub i32 %t.475, 1, !dbg !48
  %t.477 = icmp eq i32 %t.470, %t.476, !dbg !48
  br i1 %t.477, label %if.then.478, label %if.else.479, !dbg !48
if.then.478:
  %t.481 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !49
  %t.482 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !49
  %t.483 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !49
  %t.484 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !49
  %t.485 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !49
  %t.486 = mul i32 %t.482, %t.484, !dbg !49
  %t.487 = mul i32 %t.483, %t.484, !dbg !49
  %t.488 = mul i32 %t.487, %t.485, !dbg !49
  %t.489 = add i32 %t.481, %t.486, !dbg !49
  %t.490 = add i32 %t.489, %t.488, !dbg !49
  %t.491 = zext i32 %t.490 to i64, !dbg !49
  %t.492 = load float, ptr %scan.slot, !dbg !49
  %t.495 = load i1, ptr %krn.failed.slot, !dbg !49
  %t.496 = load i1, ptr %krn.masked.slot, !dbg !49
  %t.497 = or i1 %t.495, %t.496, !dbg !49
  br i1 %t.497, label %suppressed.494, label %unfailed.493, !dbg !49
unfailed.493:
  %t.498 = mul i64 %t.491, %totals_s0, !dbg !49
  %t.499 = add i64 %totals_off, %t.498, !dbg !49
  %t.500 = getelementptr float, ptr addrspace(1) %totals, i64 %t.499, !dbg !49
  store float %t.492, ptr addrspace(1) %t.500, align 4, !dbg !49
  br label %suppressed.494, !dbg !49
suppressed.494:
  br label %if.end.480, !dbg !49
if.else.479:
  br label %if.end.480, !dbg !48
if.end.480:
  br label %return, !dbg !6
return:
  %t.503 = load i1, ptr %krn.failed.slot, !dbg !6
  br i1 %t.503, label %report.501, label %done.502, !dbg !6
report.501:
  %t.504 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !6
  %t.505 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !6
  %t.506 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !6
  %t.507 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !6
  %t.508 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !6
  %t.509 = mul i32 %t.505, %t.507, !dbg !6
  %t.510 = mul i32 %t.506, %t.507, !dbg !6
  %t.511 = mul i32 %t.510, %t.508, !dbg !6
  %t.512 = add i32 %t.504, %t.509, !dbg !6
  %t.513 = add i32 %t.512, %t.511, !dbg !6
  %t.514 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !6
  %t.515 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !6
  %t.516 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !6
  %t.517 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !6
  %t.518 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !6
  %t.519 = mul i32 %t.515, %t.517, !dbg !6
  %t.520 = mul i32 %t.516, %t.517, !dbg !6
  %t.521 = mul i32 %t.520, %t.518, !dbg !6
  %t.522 = add i32 %t.514, %t.519, !dbg !6
  %t.523 = add i32 %t.522, %t.521, !dbg !6
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.513, i32 %t.523), !dbg !6
  br label %done.502, !dbg !6
done.502:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!50}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_prefix.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "block_scan", scope: !1, file: !1, line: 29, type: !4, scopeLine: 29, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 29, column: 1, scope: !5)
!7 = !DILocation(line: 37, column: 5, scope: !5)
!8 = !DILocation(line: 38, column: 5, scope: !5)
!9 = !DILocation(line: 40, column: 35, scope: !5)
!10 = !DILocation(line: 40, column: 52, scope: !5)
!11 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/frontend/groups/cg.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/frontend/groups")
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
!50 = !{ptr @block_scan, !"maxntidx", i32 1024, !"maxntidy", i32 1, !"maxntidz", i32 1}
