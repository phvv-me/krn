; krn 0.0.1, kernel cumsum_rows-d819c10e, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@shared.shared0 = internal addrspace(3) global [32 x float] undef, align 16
@shared.shared1 = internal addrspace(3) global [32 x float] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.shfl.sync.up.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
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

define ptx_kernel void @cumsum_rows(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0.arg, i64 %out_s1.arg, i64 %out_off, ptr addrspace(1) %krn.err) !dbg !5 {
krn.entry:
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
  %krn.count.367.slot = alloca i64, !dbg !6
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
  %krn.count.542.slot = alloca i64, !dbg !6
  %a_13.slot = alloca float, !dbg !6
  %b_13.slot = alloca float, !dbg !6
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
  store i32 %t.10, ptr %row.slot, !dbg !7
  store float 0x0000000000000000, ptr %carry.slot, !dbg !8
  store i64 %x_n1, ptr %_stop_2.slot, !dbg !9
  store i64 0, ptr %krn.count.11.slot, !dbg !9
  %t.12 = load i64, ptr %_stop_2.slot, !dbg !9
  br label %for.head.13, !dbg !9
for.head.13:
  %t.16 = load i64, ptr %krn.count.11.slot, !dbg !9
  %t.17 = icmp slt i64 %t.16, %t.12, !dbg !9
  br i1 %t.17, label %for.body.14, label %for.end.15, !dbg !9
for.body.14:
  %t.18 = load i64, ptr %krn.count.11.slot, !dbg !9
  store i64 %t.18, ptr %start.slot, !dbg !9
  %t.19 = load i64, ptr %start.slot, !dbg !10
  %t.20 = trunc i64 %t.19 to i32, !dbg !10
  %t.21 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.22 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.23 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.24 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.25 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.26 = mul i32 %t.22, %t.24, !dbg !10
  %t.27 = mul i32 %t.23, %t.24, !dbg !10
  %t.28 = mul i32 %t.27, %t.25, !dbg !10
  %t.29 = add i32 %t.21, %t.26, !dbg !10
  %t.30 = add i32 %t.29, %t.28, !dbg !10
  %t.31 = add i32 %t.20, %t.30, !dbg !10
  store i32 %t.31, ptr %i.slot, !dbg !10
  %t.32 = load i32, ptr %i.slot, !dbg !11
  %t.33 = trunc i64 %x_n1 to i32, !dbg !11
  %t.34 = icmp ult i32 %t.32, %t.33, !dbg !11
  br i1 %t.34, label %select.then.35, label %select.else.36, !dbg !11
select.then.35:
  %t.38 = load i32, ptr %row.slot, !dbg !11
  %t.39 = zext i32 %t.38 to i64, !dbg !11
  %t.40 = load i32, ptr %i.slot, !dbg !11
  %t.41 = zext i32 %t.40 to i64, !dbg !11
  %t.45 = load i1, ptr %krn.failed.slot, !dbg !11
  %t.46 = load i1, ptr %krn.masked.slot, !dbg !11
  %t.47 = or i1 %t.45, %t.46, !dbg !11
  br i1 %t.47, label %suppressed.43, label %unfailed.42, !dbg !11
unfailed.42:
  %t.48 = mul i64 %t.39, %x_s0, !dbg !11
  %t.49 = add i64 %x_off, %t.48, !dbg !11
  %t.50 = mul i64 %t.41, %x_s1, !dbg !11
  %t.51 = add i64 %t.49, %t.50, !dbg !11
  %t.52 = getelementptr float, ptr addrspace(1) %x, i64 %t.51, !dbg !11
  %t.53 = load float, ptr addrspace(1) %t.52, align 4, !dbg !11
  br label %joined.44, !dbg !11
suppressed.43:
  br label %joined.44, !dbg !11
joined.44:
  %t.54 = phi float [ %t.53, %unfailed.42 ], [ 0x0000000000000000, %suppressed.43 ], !dbg !11
  br label %select.end.37, !dbg !11
select.else.36:
  br label %select.end.37, !dbg !11
select.end.37:
  %t.55 = phi float [ %t.54, %joined.44 ], [ 0x0000000000000000, %select.else.36 ], !dbg !11
  store float %t.55, ptr %value.slot, !dbg !11
  %t.56 = load float, ptr %value.slot, !dbg !12
  store float %t.56, ptr %x_2.slot, !dbg !12
  %t.57 = load float, ptr %x_2.slot, !dbg !15
  store float %t.57, ptr %x_3.slot, !dbg !15
  %t.58 = load float, ptr %x_3.slot, !dbg !16
  store float %t.58, ptr %x_2.slot, !dbg !16
  %t.59 = load float, ptr %x_2.slot, !dbg !17
  store float %t.59, ptr %x_4.slot, !dbg !17
  %t.60 = load float, ptr %x_4.slot, !dbg !18
  store float %t.60, ptr %x_5.slot, !dbg !18
  %t.61 = load float, ptr %x_5.slot, !dbg !19
  store float %t.61, ptr %x_4.slot, !dbg !19
  %t.62 = load float, ptr %x_4.slot, !dbg !20
  store float %t.62, ptr %x_6.slot, !dbg !20
  %t.63 = load float, ptr %x_6.slot, !dbg !21
  %t.64 = bitcast float %t.63 to i32, !dbg !21
  %t.65 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.64, i32 1, i32 0), !dbg !21
  %t.66 = bitcast i32 %t.65 to float, !dbg !21
  store float %t.66, ptr %y.slot, !dbg !21
  %t.67 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.67, label %if.then.68, label %if.else.69, !dbg !22
if.then.68:
  %t.73 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.74 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.75 = or i1 %t.73, %t.74, !dbg !22
  br i1 %t.75, label %raise.held.72, label %raise.record.71, !dbg !22
raise.record.71:
  %t.78 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.79 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.80 = or i1 %t.78, %t.79, !dbg !22
  br i1 %t.80, label %record.done.77, label %record.write.76, !dbg !22
record.write.76:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !22
  %t.81 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, ptr %t.81, !dbg !22
  %t.82 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, ptr %t.82, !dbg !22
  %t.83 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, ptr %t.83, !dbg !22
  %t.84 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, ptr %t.84, !dbg !22
  br label %link.done.85, !dbg !22
link.done.85:
  store i1 true, ptr %krn.failed.slot, !dbg !22
  br label %record.done.77, !dbg !22
record.done.77:
  br label %return, !dbg !22
raise.held.72:
  br label %if.end.70, !dbg !22
if.else.69:
  br label %if.end.70, !dbg !22
if.end.70:
  %t.86 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !23
  %t.87 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !23
  %t.88 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !23
  %t.89 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !23
  %t.90 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !23
  %t.91 = mul i32 %t.87, %t.89, !dbg !23
  %t.92 = mul i32 %t.88, %t.89, !dbg !23
  %t.93 = mul i32 %t.92, %t.90, !dbg !23
  %t.94 = add i32 %t.86, %t.91, !dbg !23
  %t.95 = add i32 %t.94, %t.93, !dbg !23
  %t.96 = urem i32 %t.95, 32, !dbg !23
  %t.97 = icmp eq i32 32, 0, !dbg !23
  %t.98 = select i1 %t.97, i32 1, i32 32, !dbg !23
  %t.99 = urem i32 %t.96, %t.98, !dbg !23
  %t.100 = icmp uge i32 %t.99, 1, !dbg !23
  br i1 %t.100, label %if.then.101, label %if.else.102, !dbg !23
if.then.101:
  %t.104 = load float, ptr %y.slot, !dbg !24
  store float %t.104, ptr %a.slot, !dbg !24
  %t.105 = load float, ptr %x_4.slot, !dbg !25
  store float %t.105, ptr %b.slot, !dbg !25
  %t.106 = load float, ptr %a.slot, !dbg !26
  %t.107 = load float, ptr %b.slot, !dbg !26
  %t.108 = fadd float %t.106, %t.107, !dbg !26
  store float %t.108, ptr %x_4.slot, !dbg !26
  br label %if.end.103, !dbg !26
if.else.102:
  br label %if.end.103, !dbg !23
if.end.103:
  %t.109 = load float, ptr %x_4.slot, !dbg !20
  store float %t.109, ptr %x_7.slot, !dbg !20
  %t.110 = load float, ptr %x_7.slot, !dbg !21
  %t.111 = bitcast float %t.110 to i32, !dbg !21
  %t.112 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.111, i32 2, i32 0), !dbg !21
  %t.113 = bitcast i32 %t.112 to float, !dbg !21
  store float %t.113, ptr %y.slot, !dbg !21
  %t.114 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.114, label %if.then.115, label %if.else.116, !dbg !22
if.then.115:
  %t.120 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.121 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.122 = or i1 %t.120, %t.121, !dbg !22
  br i1 %t.122, label %raise.held.119, label %raise.record.118, !dbg !22
raise.record.118:
  %t.125 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.126 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.127 = or i1 %t.125, %t.126, !dbg !22
  br i1 %t.127, label %record.done.124, label %record.write.123, !dbg !22
record.write.123:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !22
  %t.128 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, ptr %t.128, !dbg !22
  %t.129 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, ptr %t.129, !dbg !22
  %t.130 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, ptr %t.130, !dbg !22
  %t.131 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, ptr %t.131, !dbg !22
  br label %link.done.132, !dbg !22
link.done.132:
  store i1 true, ptr %krn.failed.slot, !dbg !22
  br label %record.done.124, !dbg !22
record.done.124:
  br label %return, !dbg !22
raise.held.119:
  br label %if.end.117, !dbg !22
if.else.116:
  br label %if.end.117, !dbg !22
if.end.117:
  %t.133 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !23
  %t.134 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !23
  %t.135 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !23
  %t.136 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !23
  %t.137 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !23
  %t.138 = mul i32 %t.134, %t.136, !dbg !23
  %t.139 = mul i32 %t.135, %t.136, !dbg !23
  %t.140 = mul i32 %t.139, %t.137, !dbg !23
  %t.141 = add i32 %t.133, %t.138, !dbg !23
  %t.142 = add i32 %t.141, %t.140, !dbg !23
  %t.143 = urem i32 %t.142, 32, !dbg !23
  %t.144 = icmp eq i32 32, 0, !dbg !23
  %t.145 = select i1 %t.144, i32 1, i32 32, !dbg !23
  %t.146 = urem i32 %t.143, %t.145, !dbg !23
  %t.147 = icmp uge i32 %t.146, 2, !dbg !23
  br i1 %t.147, label %if.then.148, label %if.else.149, !dbg !23
if.then.148:
  %t.151 = load float, ptr %y.slot, !dbg !24
  store float %t.151, ptr %a_2.slot, !dbg !24
  %t.152 = load float, ptr %x_4.slot, !dbg !25
  store float %t.152, ptr %b_2.slot, !dbg !25
  %t.153 = load float, ptr %a_2.slot, !dbg !26
  %t.154 = load float, ptr %b_2.slot, !dbg !26
  %t.155 = fadd float %t.153, %t.154, !dbg !26
  store float %t.155, ptr %x_4.slot, !dbg !26
  br label %if.end.150, !dbg !26
if.else.149:
  br label %if.end.150, !dbg !23
if.end.150:
  %t.156 = load float, ptr %x_4.slot, !dbg !20
  store float %t.156, ptr %x_8.slot, !dbg !20
  %t.157 = load float, ptr %x_8.slot, !dbg !21
  %t.158 = bitcast float %t.157 to i32, !dbg !21
  %t.159 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.158, i32 4, i32 0), !dbg !21
  %t.160 = bitcast i32 %t.159 to float, !dbg !21
  store float %t.160, ptr %y.slot, !dbg !21
  %t.161 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.161, label %if.then.162, label %if.else.163, !dbg !22
if.then.162:
  %t.167 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.168 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.169 = or i1 %t.167, %t.168, !dbg !22
  br i1 %t.169, label %raise.held.166, label %raise.record.165, !dbg !22
raise.record.165:
  %t.172 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.173 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.174 = or i1 %t.172, %t.173, !dbg !22
  br i1 %t.174, label %record.done.171, label %record.write.170, !dbg !22
record.write.170:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !22
  %t.175 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, ptr %t.175, !dbg !22
  %t.176 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, ptr %t.176, !dbg !22
  %t.177 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, ptr %t.177, !dbg !22
  %t.178 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, ptr %t.178, !dbg !22
  br label %link.done.179, !dbg !22
link.done.179:
  store i1 true, ptr %krn.failed.slot, !dbg !22
  br label %record.done.171, !dbg !22
record.done.171:
  br label %return, !dbg !22
raise.held.166:
  br label %if.end.164, !dbg !22
if.else.163:
  br label %if.end.164, !dbg !22
if.end.164:
  %t.180 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !23
  %t.181 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !23
  %t.182 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !23
  %t.183 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !23
  %t.184 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !23
  %t.185 = mul i32 %t.181, %t.183, !dbg !23
  %t.186 = mul i32 %t.182, %t.183, !dbg !23
  %t.187 = mul i32 %t.186, %t.184, !dbg !23
  %t.188 = add i32 %t.180, %t.185, !dbg !23
  %t.189 = add i32 %t.188, %t.187, !dbg !23
  %t.190 = urem i32 %t.189, 32, !dbg !23
  %t.191 = icmp eq i32 32, 0, !dbg !23
  %t.192 = select i1 %t.191, i32 1, i32 32, !dbg !23
  %t.193 = urem i32 %t.190, %t.192, !dbg !23
  %t.194 = icmp uge i32 %t.193, 4, !dbg !23
  br i1 %t.194, label %if.then.195, label %if.else.196, !dbg !23
if.then.195:
  %t.198 = load float, ptr %y.slot, !dbg !24
  store float %t.198, ptr %a_3.slot, !dbg !24
  %t.199 = load float, ptr %x_4.slot, !dbg !25
  store float %t.199, ptr %b_3.slot, !dbg !25
  %t.200 = load float, ptr %a_3.slot, !dbg !26
  %t.201 = load float, ptr %b_3.slot, !dbg !26
  %t.202 = fadd float %t.200, %t.201, !dbg !26
  store float %t.202, ptr %x_4.slot, !dbg !26
  br label %if.end.197, !dbg !26
if.else.196:
  br label %if.end.197, !dbg !23
if.end.197:
  %t.203 = load float, ptr %x_4.slot, !dbg !20
  store float %t.203, ptr %x_9.slot, !dbg !20
  %t.204 = load float, ptr %x_9.slot, !dbg !21
  %t.205 = bitcast float %t.204 to i32, !dbg !21
  %t.206 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.205, i32 8, i32 0), !dbg !21
  %t.207 = bitcast i32 %t.206 to float, !dbg !21
  store float %t.207, ptr %y.slot, !dbg !21
  %t.208 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.208, label %if.then.209, label %if.else.210, !dbg !22
if.then.209:
  %t.214 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.215 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.216 = or i1 %t.214, %t.215, !dbg !22
  br i1 %t.216, label %raise.held.213, label %raise.record.212, !dbg !22
raise.record.212:
  %t.219 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.220 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.221 = or i1 %t.219, %t.220, !dbg !22
  br i1 %t.221, label %record.done.218, label %record.write.217, !dbg !22
record.write.217:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !22
  %t.222 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, ptr %t.222, !dbg !22
  %t.223 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, ptr %t.223, !dbg !22
  %t.224 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, ptr %t.224, !dbg !22
  %t.225 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, ptr %t.225, !dbg !22
  br label %link.done.226, !dbg !22
link.done.226:
  store i1 true, ptr %krn.failed.slot, !dbg !22
  br label %record.done.218, !dbg !22
record.done.218:
  br label %return, !dbg !22
raise.held.213:
  br label %if.end.211, !dbg !22
if.else.210:
  br label %if.end.211, !dbg !22
if.end.211:
  %t.227 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !23
  %t.228 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !23
  %t.229 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !23
  %t.230 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !23
  %t.231 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !23
  %t.232 = mul i32 %t.228, %t.230, !dbg !23
  %t.233 = mul i32 %t.229, %t.230, !dbg !23
  %t.234 = mul i32 %t.233, %t.231, !dbg !23
  %t.235 = add i32 %t.227, %t.232, !dbg !23
  %t.236 = add i32 %t.235, %t.234, !dbg !23
  %t.237 = urem i32 %t.236, 32, !dbg !23
  %t.238 = icmp eq i32 32, 0, !dbg !23
  %t.239 = select i1 %t.238, i32 1, i32 32, !dbg !23
  %t.240 = urem i32 %t.237, %t.239, !dbg !23
  %t.241 = icmp uge i32 %t.240, 8, !dbg !23
  br i1 %t.241, label %if.then.242, label %if.else.243, !dbg !23
if.then.242:
  %t.245 = load float, ptr %y.slot, !dbg !24
  store float %t.245, ptr %a_4.slot, !dbg !24
  %t.246 = load float, ptr %x_4.slot, !dbg !25
  store float %t.246, ptr %b_4.slot, !dbg !25
  %t.247 = load float, ptr %a_4.slot, !dbg !26
  %t.248 = load float, ptr %b_4.slot, !dbg !26
  %t.249 = fadd float %t.247, %t.248, !dbg !26
  store float %t.249, ptr %x_4.slot, !dbg !26
  br label %if.end.244, !dbg !26
if.else.243:
  br label %if.end.244, !dbg !23
if.end.244:
  %t.250 = load float, ptr %x_4.slot, !dbg !20
  store float %t.250, ptr %x_10.slot, !dbg !20
  %t.251 = load float, ptr %x_10.slot, !dbg !21
  %t.252 = bitcast float %t.251 to i32, !dbg !21
  %t.253 = call i32 @llvm.nvvm.shfl.sync.up.i32(i32 -1, i32 %t.252, i32 16, i32 0), !dbg !21
  %t.254 = bitcast i32 %t.253 to float, !dbg !21
  store float %t.254, ptr %y.slot, !dbg !21
  %t.255 = icmp eq i32 32, 0, !dbg !22
  br i1 %t.255, label %if.then.256, label %if.else.257, !dbg !22
if.then.256:
  %t.261 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.262 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.263 = or i1 %t.261, %t.262, !dbg !22
  br i1 %t.263, label %raise.held.260, label %raise.record.259, !dbg !22
raise.record.259:
  %t.266 = load i1, ptr %krn.failed.slot, !dbg !22
  %t.267 = load i1, ptr %krn.masked.slot, !dbg !22
  %t.268 = or i1 %t.266, %t.267, !dbg !22
  br i1 %t.268, label %record.done.265, label %record.write.264, !dbg !22
record.write.264:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !22
  %t.269 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !22
  store i16 9, ptr %t.269, !dbg !22
  %t.270 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !22
  store i16 0, ptr %t.270, !dbg !22
  %t.271 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !22
  store i8 1, ptr %t.271, !dbg !22
  %t.272 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !22
  store i64 -1, ptr %t.272, !dbg !22
  br label %link.done.273, !dbg !22
link.done.273:
  store i1 true, ptr %krn.failed.slot, !dbg !22
  br label %record.done.265, !dbg !22
record.done.265:
  br label %return, !dbg !22
raise.held.260:
  br label %if.end.258, !dbg !22
if.else.257:
  br label %if.end.258, !dbg !22
if.end.258:
  %t.274 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !23
  %t.275 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !23
  %t.276 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !23
  %t.277 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !23
  %t.278 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !23
  %t.279 = mul i32 %t.275, %t.277, !dbg !23
  %t.280 = mul i32 %t.276, %t.277, !dbg !23
  %t.281 = mul i32 %t.280, %t.278, !dbg !23
  %t.282 = add i32 %t.274, %t.279, !dbg !23
  %t.283 = add i32 %t.282, %t.281, !dbg !23
  %t.284 = urem i32 %t.283, 32, !dbg !23
  %t.285 = icmp eq i32 32, 0, !dbg !23
  %t.286 = select i1 %t.285, i32 1, i32 32, !dbg !23
  %t.287 = urem i32 %t.284, %t.286, !dbg !23
  %t.288 = icmp uge i32 %t.287, 16, !dbg !23
  br i1 %t.288, label %if.then.289, label %if.else.290, !dbg !23
if.then.289:
  %t.292 = load float, ptr %y.slot, !dbg !24
  store float %t.292, ptr %a_5.slot, !dbg !24
  %t.293 = load float, ptr %x_4.slot, !dbg !25
  store float %t.293, ptr %b_5.slot, !dbg !25
  %t.294 = load float, ptr %a_5.slot, !dbg !26
  %t.295 = load float, ptr %b_5.slot, !dbg !26
  %t.296 = fadd float %t.294, %t.295, !dbg !26
  store float %t.296, ptr %x_4.slot, !dbg !26
  br label %if.end.291, !dbg !26
if.else.290:
  br label %if.end.291, !dbg !23
if.end.291:
  %t.297 = load float, ptr %x_4.slot, !dbg !27
  store float %t.297, ptr %x_2.slot, !dbg !27
  %t.298 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !28
  %t.299 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !28
  %t.300 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !28
  %t.301 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !28
  %t.302 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !28
  %t.303 = mul i32 %t.299, %t.301, !dbg !28
  %t.304 = mul i32 %t.300, %t.301, !dbg !28
  %t.305 = mul i32 %t.304, %t.302, !dbg !28
  %t.306 = add i32 %t.298, %t.303, !dbg !28
  %t.307 = add i32 %t.306, %t.305, !dbg !28
  %t.308 = urem i32 %t.307, 32, !dbg !28
  %t.309 = icmp eq i32 %t.308, 31, !dbg !28
  br i1 %t.309, label %if.then.310, label %if.else.311, !dbg !28
if.then.310:
  %t.313 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !29
  %t.314 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !29
  %t.315 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !29
  %t.316 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !29
  %t.317 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !29
  %t.318 = mul i32 %t.314, %t.316, !dbg !29
  %t.319 = mul i32 %t.315, %t.316, !dbg !29
  %t.320 = mul i32 %t.319, %t.317, !dbg !29
  %t.321 = add i32 %t.313, %t.318, !dbg !29
  %t.322 = add i32 %t.321, %t.320, !dbg !29
  %t.323 = udiv i32 %t.322, 32, !dbg !29
  %t.324 = zext i32 %t.323 to i64, !dbg !29
  %t.325 = load float, ptr %x_2.slot, !dbg !29
  %t.328 = load i1, ptr %krn.failed.slot, !dbg !29
  %t.329 = load i1, ptr %krn.masked.slot, !dbg !29
  %t.330 = or i1 %t.328, %t.329, !dbg !29
  br i1 %t.330, label %suppressed.327, label %unfailed.326, !dbg !29
unfailed.326:
  %t.331 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 %t.324, !dbg !29
  store float %t.325, ptr addrspace(3) %t.331, align 4, !dbg !29
  br label %suppressed.327, !dbg !29
suppressed.327:
  br label %if.end.312, !dbg !29
if.else.311:
  br label %if.end.312, !dbg !28
if.end.312:
  call void @llvm.nvvm.barrier0(), !dbg !30
  %t.332 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !31
  %t.333 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !31
  %t.334 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !31
  %t.335 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !31
  %t.336 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !31
  %t.337 = mul i32 %t.333, %t.335, !dbg !31
  %t.338 = mul i32 %t.334, %t.335, !dbg !31
  %t.339 = mul i32 %t.338, %t.336, !dbg !31
  %t.340 = add i32 %t.332, %t.337, !dbg !31
  %t.341 = add i32 %t.340, %t.339, !dbg !31
  %t.342 = udiv i32 %t.341, 32, !dbg !31
  %t.343 = icmp ugt i32 %t.342, 0, !dbg !31
  br i1 %t.343, label %if.then.344, label %if.else.345, !dbg !31
if.then.344:
  %t.350 = load i1, ptr %krn.failed.slot, !dbg !32
  %t.351 = load i1, ptr %krn.masked.slot, !dbg !32
  %t.352 = or i1 %t.350, %t.351, !dbg !32
  br i1 %t.352, label %suppressed.348, label %unfailed.347, !dbg !32
unfailed.347:
  %t.353 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 0, !dbg !32
  %t.354 = load float, ptr addrspace(3) %t.353, align 4, !dbg !32
  br label %joined.349, !dbg !32
suppressed.348:
  br label %joined.349, !dbg !32
joined.349:
  %t.355 = phi float [ %t.354, %unfailed.347 ], [ 0x0000000000000000, %suppressed.348 ], !dbg !32
  store float %t.355, ptr %carry_2.slot, !dbg !32
  %t.356 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !33
  %t.357 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !33
  %t.358 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !33
  %t.359 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !33
  %t.360 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !33
  %t.361 = mul i32 %t.357, %t.359, !dbg !33
  %t.362 = mul i32 %t.358, %t.359, !dbg !33
  %t.363 = mul i32 %t.362, %t.360, !dbg !33
  %t.364 = add i32 %t.356, %t.361, !dbg !33
  %t.365 = add i32 %t.364, %t.363, !dbg !33
  %t.366 = udiv i32 %t.365, 32, !dbg !33
  store i32 %t.366, ptr %_stop_3_2.slot, !dbg !33
  %t.368 = zext i32 1 to i64, !dbg !33
  store i64 %t.368, ptr %krn.count.367.slot, !dbg !33
  %t.369 = load i32, ptr %_stop_3_2.slot, !dbg !33
  %t.370 = zext i32 %t.369 to i64, !dbg !33
  br label %for.head.371, !dbg !33
for.head.371:
  %t.374 = load i64, ptr %krn.count.367.slot, !dbg !33
  %t.375 = icmp ult i64 %t.374, %t.370, !dbg !33
  br i1 %t.375, label %for.body.372, label %for.end.373, !dbg !33
for.body.372:
  %t.376 = load i64, ptr %krn.count.367.slot, !dbg !33
  %t.377 = trunc i64 %t.376 to i32, !dbg !33
  store i32 %t.377, ptr %w.slot, !dbg !33
  %t.378 = load float, ptr %carry_2.slot, !dbg !34
  store float %t.378, ptr %a_6.slot, !dbg !34
  %t.379 = load i32, ptr %w.slot, !dbg !35
  %t.380 = zext i32 %t.379 to i64, !dbg !35
  %t.384 = load i1, ptr %krn.failed.slot, !dbg !35
  %t.385 = load i1, ptr %krn.masked.slot, !dbg !35
  %t.386 = or i1 %t.384, %t.385, !dbg !35
  br i1 %t.386, label %suppressed.382, label %unfailed.381, !dbg !35
unfailed.381:
  %t.387 = getelementptr float, ptr addrspace(3) @shared.shared0, i64 %t.380, !dbg !35
  %t.388 = load float, ptr addrspace(3) %t.387, align 4, !dbg !35
  br label %joined.383, !dbg !35
suppressed.382:
  br label %joined.383, !dbg !35
joined.383:
  %t.389 = phi float [ %t.388, %unfailed.381 ], [ 0x0000000000000000, %suppressed.382 ], !dbg !35
  store float %t.389, ptr %b_6.slot, !dbg !35
  %t.390 = load float, ptr %a_6.slot, !dbg !36
  %t.391 = load float, ptr %b_6.slot, !dbg !36
  %t.392 = fadd float %t.390, %t.391, !dbg !36
  store float %t.392, ptr %carry_2.slot, !dbg !36
  %t.393 = load i64, ptr %krn.count.367.slot, !dbg !36
  %t.394 = add i64 %t.393, 1, !dbg !36
  store i64 %t.394, ptr %krn.count.367.slot, !dbg !36
  br label %for.head.371, !dbg !36
for.end.373:
  %t.395 = load float, ptr %carry_2.slot, !dbg !37
  store float %t.395, ptr %a_7.slot, !dbg !37
  %t.396 = load float, ptr %x_2.slot, !dbg !38
  store float %t.396, ptr %b_7.slot, !dbg !38
  %t.397 = load float, ptr %a_7.slot, !dbg !39
  %t.398 = load float, ptr %b_7.slot, !dbg !39
  %t.399 = fadd float %t.397, %t.398, !dbg !39
  store float %t.399, ptr %x_2.slot, !dbg !39
  br label %if.end.346, !dbg !39
if.else.345:
  br label %if.end.346, !dbg !31
if.end.346:
  call void @llvm.nvvm.barrier0(), !dbg !40
  %t.400 = load float, ptr %x_2.slot, !dbg !41
  store float %t.400, ptr %scan.slot, !dbg !41
  %t.401 = load i32, ptr %i.slot, !dbg !42
  %t.402 = trunc i64 %x_n1 to i32, !dbg !42
  %t.403 = icmp ult i32 %t.401, %t.402, !dbg !42
  br i1 %t.403, label %if.then.404, label %if.else.405, !dbg !42
if.then.404:
  %t.407 = load i32, ptr %row.slot, !dbg !43
  %t.408 = zext i32 %t.407 to i64, !dbg !43
  %t.409 = load i32, ptr %i.slot, !dbg !43
  %t.410 = zext i32 %t.409 to i64, !dbg !43
  %t.411 = load float, ptr %carry.slot, !dbg !43
  %t.412 = load float, ptr %scan.slot, !dbg !43
  %t.413 = fadd float %t.411, %t.412, !dbg !43
  %t.416 = load i1, ptr %krn.failed.slot, !dbg !43
  %t.417 = load i1, ptr %krn.masked.slot, !dbg !43
  %t.418 = or i1 %t.416, %t.417, !dbg !43
  br i1 %t.418, label %suppressed.415, label %unfailed.414, !dbg !43
unfailed.414:
  %t.419 = mul i64 %t.408, %out_s0, !dbg !43
  %t.420 = add i64 %out_off, %t.419, !dbg !43
  %t.421 = mul i64 %t.410, %out_s1, !dbg !43
  %t.422 = add i64 %t.420, %t.421, !dbg !43
  %t.423 = getelementptr float, ptr addrspace(1) %out, i64 %t.422, !dbg !43
  store float %t.413, ptr addrspace(1) %t.423, align 4, !dbg !43
  br label %suppressed.415, !dbg !43
suppressed.415:
  br label %if.end.406, !dbg !43
if.else.405:
  br label %if.end.406, !dbg !42
if.end.406:
  %t.424 = load float, ptr %value.slot, !dbg !44
  store float %t.424, ptr %x_11.slot, !dbg !44
  %t.425 = load float, ptr %x_11.slot, !dbg !45
  store float %t.425, ptr %x_12.slot, !dbg !45
  %t.426 = load float, ptr %x_12.slot, !dbg !46
  store float %t.426, ptr %x_13.slot, !dbg !46
  %t.427 = load float, ptr %x_12.slot, !dbg !47
  store float %t.427, ptr %a_8.slot, !dbg !47
  %t.428 = load float, ptr %x_13.slot, !dbg !48
  %t.429 = bitcast float %t.428 to i32, !dbg !48
  %t.430 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.429, i32 16, i32 31), !dbg !48
  %t.431 = bitcast i32 %t.430 to float, !dbg !48
  store float %t.431, ptr %b_8.slot, !dbg !48
  %t.432 = load float, ptr %a_8.slot, !dbg !49
  %t.433 = load float, ptr %b_8.slot, !dbg !49
  %t.434 = fadd float %t.432, %t.433, !dbg !49
  store float %t.434, ptr %x_12.slot, !dbg !49
  %t.435 = load float, ptr %x_12.slot, !dbg !46
  store float %t.435, ptr %x_14.slot, !dbg !46
  %t.436 = load float, ptr %x_12.slot, !dbg !47
  store float %t.436, ptr %a_9.slot, !dbg !47
  %t.437 = load float, ptr %x_14.slot, !dbg !48
  %t.438 = bitcast float %t.437 to i32, !dbg !48
  %t.439 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.438, i32 8, i32 31), !dbg !48
  %t.440 = bitcast i32 %t.439 to float, !dbg !48
  store float %t.440, ptr %b_9.slot, !dbg !48
  %t.441 = load float, ptr %a_9.slot, !dbg !49
  %t.442 = load float, ptr %b_9.slot, !dbg !49
  %t.443 = fadd float %t.441, %t.442, !dbg !49
  store float %t.443, ptr %x_12.slot, !dbg !49
  %t.444 = load float, ptr %x_12.slot, !dbg !46
  store float %t.444, ptr %x_15.slot, !dbg !46
  %t.445 = load float, ptr %x_12.slot, !dbg !47
  store float %t.445, ptr %a_10.slot, !dbg !47
  %t.446 = load float, ptr %x_15.slot, !dbg !48
  %t.447 = bitcast float %t.446 to i32, !dbg !48
  %t.448 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.447, i32 4, i32 31), !dbg !48
  %t.449 = bitcast i32 %t.448 to float, !dbg !48
  store float %t.449, ptr %b_10.slot, !dbg !48
  %t.450 = load float, ptr %a_10.slot, !dbg !49
  %t.451 = load float, ptr %b_10.slot, !dbg !49
  %t.452 = fadd float %t.450, %t.451, !dbg !49
  store float %t.452, ptr %x_12.slot, !dbg !49
  %t.453 = load float, ptr %x_12.slot, !dbg !46
  store float %t.453, ptr %x_16.slot, !dbg !46
  %t.454 = load float, ptr %x_12.slot, !dbg !47
  store float %t.454, ptr %a_11.slot, !dbg !47
  %t.455 = load float, ptr %x_16.slot, !dbg !48
  %t.456 = bitcast float %t.455 to i32, !dbg !48
  %t.457 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.456, i32 2, i32 31), !dbg !48
  %t.458 = bitcast i32 %t.457 to float, !dbg !48
  store float %t.458, ptr %b_11.slot, !dbg !48
  %t.459 = load float, ptr %a_11.slot, !dbg !49
  %t.460 = load float, ptr %b_11.slot, !dbg !49
  %t.461 = fadd float %t.459, %t.460, !dbg !49
  store float %t.461, ptr %x_12.slot, !dbg !49
  %t.462 = load float, ptr %x_12.slot, !dbg !46
  store float %t.462, ptr %x_17.slot, !dbg !46
  %t.463 = load float, ptr %x_12.slot, !dbg !47
  store float %t.463, ptr %a_12.slot, !dbg !47
  %t.464 = load float, ptr %x_17.slot, !dbg !48
  %t.465 = bitcast float %t.464 to i32, !dbg !48
  %t.466 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.465, i32 1, i32 31), !dbg !48
  %t.467 = bitcast i32 %t.466 to float, !dbg !48
  store float %t.467, ptr %b_12.slot, !dbg !48
  %t.468 = load float, ptr %a_12.slot, !dbg !49
  %t.469 = load float, ptr %b_12.slot, !dbg !49
  %t.470 = fadd float %t.468, %t.469, !dbg !49
  store float %t.470, ptr %x_12.slot, !dbg !49
  %t.471 = load float, ptr %x_12.slot, !dbg !50
  store float %t.471, ptr %x_11.slot, !dbg !50
  %t.472 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !51
  %t.473 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !51
  %t.474 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !51
  %t.475 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !51
  %t.476 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !51
  %t.477 = mul i32 %t.473, %t.475, !dbg !51
  %t.478 = mul i32 %t.474, %t.475, !dbg !51
  %t.479 = mul i32 %t.478, %t.476, !dbg !51
  %t.480 = add i32 %t.472, %t.477, !dbg !51
  %t.481 = add i32 %t.480, %t.479, !dbg !51
  %t.482 = urem i32 %t.481, 32, !dbg !51
  %t.483 = icmp eq i32 %t.482, 0, !dbg !51
  br i1 %t.483, label %if.then.484, label %if.else.485, !dbg !51
if.then.484:
  %t.487 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !52
  %t.488 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !52
  %t.489 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !52
  %t.490 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !52
  %t.491 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !52
  %t.492 = mul i32 %t.488, %t.490, !dbg !52
  %t.493 = mul i32 %t.489, %t.490, !dbg !52
  %t.494 = mul i32 %t.493, %t.491, !dbg !52
  %t.495 = add i32 %t.487, %t.492, !dbg !52
  %t.496 = add i32 %t.495, %t.494, !dbg !52
  %t.497 = udiv i32 %t.496, 32, !dbg !52
  %t.498 = zext i32 %t.497 to i64, !dbg !52
  %t.499 = load float, ptr %x_11.slot, !dbg !52
  %t.502 = load i1, ptr %krn.failed.slot, !dbg !52
  %t.503 = load i1, ptr %krn.masked.slot, !dbg !52
  %t.504 = or i1 %t.502, %t.503, !dbg !52
  br i1 %t.504, label %suppressed.501, label %unfailed.500, !dbg !52
unfailed.500:
  %t.505 = getelementptr float, ptr addrspace(3) @shared.shared1, i64 %t.498, !dbg !52
  store float %t.499, ptr addrspace(3) %t.505, align 4, !dbg !52
  br label %suppressed.501, !dbg !52
suppressed.501:
  br label %if.end.486, !dbg !52
if.else.485:
  br label %if.end.486, !dbg !51
if.end.486:
  call void @llvm.nvvm.barrier0(), !dbg !53
  %t.509 = load i1, ptr %krn.failed.slot, !dbg !54
  %t.510 = load i1, ptr %krn.masked.slot, !dbg !54
  %t.511 = or i1 %t.509, %t.510, !dbg !54
  br i1 %t.511, label %suppressed.507, label %unfailed.506, !dbg !54
unfailed.506:
  %t.512 = getelementptr float, ptr addrspace(3) @shared.shared1, i64 0, !dbg !54
  %t.513 = load float, ptr addrspace(3) %t.512, align 4, !dbg !54
  br label %joined.508, !dbg !54
suppressed.507:
  br label %joined.508, !dbg !54
joined.508:
  %t.514 = phi float [ %t.513, %unfailed.506 ], [ 0x0000000000000000, %suppressed.507 ], !dbg !54
  store float %t.514, ptr %x_11.slot, !dbg !54
  %t.515 = icmp eq i32 32, 0, !dbg !55
  br i1 %t.515, label %if.then.516, label %if.else.517, !dbg !55
if.then.516:
  %t.521 = load i1, ptr %krn.failed.slot, !dbg !55
  %t.522 = load i1, ptr %krn.masked.slot, !dbg !55
  %t.523 = or i1 %t.521, %t.522, !dbg !55
  br i1 %t.523, label %raise.held.520, label %raise.record.519, !dbg !55
raise.record.519:
  %t.526 = load i1, ptr %krn.failed.slot, !dbg !55
  %t.527 = load i1, ptr %krn.masked.slot, !dbg !55
  %t.528 = or i1 %t.526, %t.527, !dbg !55
  br i1 %t.528, label %record.done.525, label %record.write.524, !dbg !55
record.write.524:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !55
  %t.529 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !55
  store i16 9, ptr %t.529, !dbg !55
  %t.530 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !55
  store i16 1, ptr %t.530, !dbg !55
  %t.531 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !55
  store i8 1, ptr %t.531, !dbg !55
  %t.532 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !55
  store i64 -1, ptr %t.532, !dbg !55
  br label %link.done.533, !dbg !55
link.done.533:
  store i1 true, ptr %krn.failed.slot, !dbg !55
  br label %record.done.525, !dbg !55
record.done.525:
  br label %return, !dbg !55
raise.held.520:
  br label %if.end.518, !dbg !55
if.else.517:
  br label %if.end.518, !dbg !55
if.end.518:
  %t.534 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !56
  %t.535 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !56
  %t.536 = mul i32 %t.534, %t.535, !dbg !56
  %t.537 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.z(), !dbg !56
  %t.538 = mul i32 %t.536, %t.537, !dbg !56
  %t.539 = icmp eq i32 32, 0, !dbg !56
  %t.540 = select i1 %t.539, i32 1, i32 32, !dbg !56
  %t.541 = udiv i32 %t.538, %t.540, !dbg !56
  store i32 %t.541, ptr %_stop_4_2.slot, !dbg !56
  %t.543 = zext i32 1 to i64, !dbg !56
  store i64 %t.543, ptr %krn.count.542.slot, !dbg !56
  %t.544 = load i32, ptr %_stop_4_2.slot, !dbg !56
  %t.545 = zext i32 %t.544 to i64, !dbg !56
  br label %for.head.546, !dbg !56
for.head.546:
  %t.549 = load i64, ptr %krn.count.542.slot, !dbg !56
  %t.550 = icmp ult i64 %t.549, %t.545, !dbg !56
  br i1 %t.550, label %for.body.547, label %for.end.548, !dbg !56
for.body.547:
  %t.551 = load i64, ptr %krn.count.542.slot, !dbg !56
  %t.552 = trunc i64 %t.551 to i32, !dbg !56
  store i32 %t.552, ptr %w_2.slot, !dbg !56
  %t.553 = load float, ptr %x_11.slot, !dbg !57
  store float %t.553, ptr %a_13.slot, !dbg !57
  %t.554 = load i32, ptr %w_2.slot, !dbg !58
  %t.555 = zext i32 %t.554 to i64, !dbg !58
  %t.559 = load i1, ptr %krn.failed.slot, !dbg !58
  %t.560 = load i1, ptr %krn.masked.slot, !dbg !58
  %t.561 = or i1 %t.559, %t.560, !dbg !58
  br i1 %t.561, label %suppressed.557, label %unfailed.556, !dbg !58
unfailed.556:
  %t.562 = getelementptr float, ptr addrspace(3) @shared.shared1, i64 %t.555, !dbg !58
  %t.563 = load float, ptr addrspace(3) %t.562, align 4, !dbg !58
  br label %joined.558, !dbg !58
suppressed.557:
  br label %joined.558, !dbg !58
joined.558:
  %t.564 = phi float [ %t.563, %unfailed.556 ], [ 0x0000000000000000, %suppressed.557 ], !dbg !58
  store float %t.564, ptr %b_13.slot, !dbg !58
  %t.565 = load float, ptr %a_13.slot, !dbg !59
  %t.566 = load float, ptr %b_13.slot, !dbg !59
  %t.567 = fadd float %t.565, %t.566, !dbg !59
  store float %t.567, ptr %x_11.slot, !dbg !59
  %t.568 = load i64, ptr %krn.count.542.slot, !dbg !59
  %t.569 = add i64 %t.568, 1, !dbg !59
  store i64 %t.569, ptr %krn.count.542.slot, !dbg !59
  br label %for.head.546, !dbg !59
for.end.548:
  call void @llvm.nvvm.barrier0(), !dbg !60
  %t.570 = load float, ptr %carry.slot, !dbg !61
  %t.571 = load float, ptr %x_11.slot, !dbg !61
  %t.572 = fadd float %t.570, %t.571, !dbg !61
  store float %t.572, ptr %carry.slot, !dbg !61
  %t.573 = load i64, ptr %krn.count.11.slot, !dbg !61
  %t.574 = add i64 %t.573, 256, !dbg !61
  store i64 %t.574, ptr %krn.count.11.slot, !dbg !61
  br label %for.head.13, !dbg !61
for.end.15:
  br label %return, !dbg !6
return:
  %t.577 = load i1, ptr %krn.failed.slot, !dbg !6
  br i1 %t.577, label %report.575, label %done.576, !dbg !6
report.575:
  %t.578 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !6
  %t.579 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !6
  %t.580 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !6
  %t.581 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !6
  %t.582 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !6
  %t.583 = mul i32 %t.579, %t.581, !dbg !6
  %t.584 = mul i32 %t.580, %t.581, !dbg !6
  %t.585 = mul i32 %t.584, %t.582, !dbg !6
  %t.586 = add i32 %t.578, %t.583, !dbg !6
  %t.587 = add i32 %t.586, %t.585, !dbg !6
  %t.588 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !6
  %t.589 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !6
  %t.590 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !6
  %t.591 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !6
  %t.592 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !6
  %t.593 = mul i32 %t.589, %t.591, !dbg !6
  %t.594 = mul i32 %t.590, %t.591, !dbg !6
  %t.595 = mul i32 %t.594, %t.592, !dbg !6
  %t.596 = add i32 %t.588, %t.593, !dbg !6
  %t.597 = add i32 %t.596, %t.595, !dbg !6
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.587, i32 %t.597), !dbg !6
  br label %done.576, !dbg !6
done.576:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!62}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_089_cumsum/_krn_fast.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_089_cumsum")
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
!13 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/frontend/groups/cg.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/frontend/groups")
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
!62 = !{ptr @cumsum_rows, !"maxntidx", i32 256, !"maxntidy", i32 1, !"maxntidz", i32 1}
