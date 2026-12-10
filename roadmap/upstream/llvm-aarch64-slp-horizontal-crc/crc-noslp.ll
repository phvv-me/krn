target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "aarch64-unknown-linux-gnu"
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

define void @crc32_blocks.thread(ptr addrspace(1) readonly nocapture %blocks, i64 %blocks_n0, i64 %blocks_s0.arg, i64 %blocks_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_s0.arg, i64 %out_off, ptr addrspace(1) %krn.err, i32 %krn.ctaid.x, i32 %krn.ctaid.y, i32 %krn.ctaid.z, i32 %krn.nctaid.x, i32 %krn.nctaid.y, i32 %krn.tid.x, i32 %krn.tid.y, i32 %krn.tid.z, i32 %krn.ntid.x, i32 %krn.ntid.y, i32 %krn.nctaid.z) !dbg !5 {
krn.entry:
  %out_s0 = add i64 0, 1
  %blocks_s0 = add i64 0, 1
  %krn.record.slot = alloca %krn.record, !dbg !6
  %krn.failed.slot = alloca i1, !dbg !6
  %krn.masked.slot = alloca i1, !dbg !6
  %krn.masked.any.slot = alloca i1, !dbg !6
  store i1 false, ptr %krn.failed.slot, !dbg !6
  store i1 false, ptr %krn.masked.slot, !dbg !6
  store i1 false, ptr %krn.masked.any.slot, !dbg !6
  %t.1 = icmp sgt i64 %out_n0, 1, !dbg !6
  %t.2 = select i1 %t.1, i64 %out_n0, i64 1, !dbg !6
  %t.3 = add i64 %t.2, 4095, !dbg !6
  %t.4 = icmp eq i64 4096, 0, !dbg !6
  %t.5 = icmp eq i64 %t.3, -9223372036854775808, !dbg !6
  %t.6 = icmp eq i64 4096, -1, !dbg !6
  %t.7 = and i1 %t.5, %t.6, !dbg !6
  %t.8 = or i1 %t.4, %t.7, !dbg !6
  %t.9 = select i1 %t.8, i64 1, i64 4096, !dbg !6
  %t.10 = sdiv i64 %t.3, %t.9, !dbg !6
  %t.11 = srem i64 %t.3, %t.9, !dbg !6
  %t.12 = xor i64 %t.11, %t.9, !dbg !6
  %t.13 = icmp ne i64 %t.11, 0, !dbg !6
  %t.14 = icmp slt i64 %t.12, 0, !dbg !6
  %t.15 = and i1 %t.13, %t.14, !dbg !6
  %t.16 = sub i64 %t.10, 1, !dbg !6
  %t.17 = select i1 %t.15, i64 %t.16, i64 %t.10, !dbg !6
  %t.18 = trunc i64 %t.17 to i32, !dbg !6
  %t.19 = icmp eq i64 %out_n0, 0, !dbg !7
  %t.20 = icmp eq i64 %blocks_n0, -9223372036854775808, !dbg !7
  %t.21 = icmp eq i64 %out_n0, -1, !dbg !7
  %t.22 = and i1 %t.20, %t.21, !dbg !7
  %t.23 = or i1 %t.19, %t.22, !dbg !7
  %t.24 = select i1 %t.23, i64 1, i64 %out_n0, !dbg !7
  %t.25 = sdiv i64 %blocks_n0, %t.24, !dbg !7
  %t.26 = srem i64 %blocks_n0, %t.24, !dbg !7
  %t.27 = xor i64 %t.26, %t.24, !dbg !7
  %t.28 = icmp ne i64 %t.26, 0, !dbg !7
  %t.29 = icmp slt i64 %t.27, 0, !dbg !7
  %t.30 = and i1 %t.28, %t.29, !dbg !7
  %t.31 = sub i64 %t.25, 1, !dbg !7
  %t.32 = select i1 %t.30, i64 %t.31, i64 %t.25, !dbg !7
  %t.33 = mul i32 %krn.ctaid.y, %krn.nctaid.x, !dbg !8
  %t.34 = mul i32 %krn.ctaid.z, %krn.nctaid.x, !dbg !8
  %t.35 = mul i32 %t.34, %krn.nctaid.y, !dbg !8
  %t.36 = add i32 %krn.ctaid.x, %t.33, !dbg !8
  %t.37 = add i32 %t.36, %t.35, !dbg !8
  %t.38 = sext i32 %t.37 to i64, !dbg !8
  %t.39 = mul i32 %krn.tid.y, %krn.ntid.x, !dbg !8
  %t.40 = mul i32 %krn.tid.z, %krn.ntid.x, !dbg !8
  %t.41 = mul i32 %t.40, %krn.ntid.y, !dbg !8
  %t.42 = add i32 %krn.tid.x, %t.39, !dbg !8
  %t.43 = add i32 %t.42, %t.41, !dbg !8
  %t.44 = sext i32 %t.43 to i64, !dbg !8
  %t.45 = mul i64 %t.38, 256, !dbg !8
  %t.46 = add i64 %t.45, %t.44, !dbg !8
  %t.47 = sext i32 %krn.nctaid.x to i64, !dbg !8
  %t.48 = sext i32 %krn.nctaid.y to i64, !dbg !8
  %t.49 = sext i32 %krn.nctaid.z to i64, !dbg !8
  %t.50 = mul i64 %t.47, %t.48, !dbg !8
  %t.51 = mul i64 %t.50, %t.49, !dbg !8
  %t.52 = mul i64 %t.51, 256, !dbg !8
  %t.53 = sub i64 %t.52, 1, !dbg !9
  %t.54 = add i64 %out_n0, %t.53, !dbg !9
  %t.55 = sext i32 %krn.nctaid.x to i64, !dbg !8
  %t.56 = sext i32 %krn.nctaid.y to i64, !dbg !8
  %t.57 = sext i32 %krn.nctaid.z to i64, !dbg !8
  %t.58 = mul i64 %t.55, %t.56, !dbg !8
  %t.59 = mul i64 %t.58, %t.57, !dbg !8
  %t.60 = mul i64 %t.59, 256, !dbg !8
  %t.61 = icmp eq i64 %t.60, 0, !dbg !9
  %t.62 = icmp eq i64 %t.54, -9223372036854775808, !dbg !9
  %t.63 = icmp eq i64 %t.60, -1, !dbg !9
  %t.64 = and i1 %t.62, %t.63, !dbg !9
  %t.65 = or i1 %t.61, %t.64, !dbg !9
  %t.66 = select i1 %t.65, i64 1, i64 %t.60, !dbg !9
  %t.67 = sdiv i64 %t.54, %t.66, !dbg !9
  %t.68 = srem i64 %t.54, %t.66, !dbg !9
  %t.69 = xor i64 %t.68, %t.66, !dbg !9
  %t.70 = icmp ne i64 %t.68, 0, !dbg !9
  %t.71 = icmp slt i64 %t.69, 0, !dbg !9
  %t.72 = and i1 %t.70, %t.71, !dbg !9
  %t.73 = sub i64 %t.67, 1, !dbg !9
  %t.74 = select i1 %t.72, i64 %t.73, i64 %t.67, !dbg !9
  %t.75 = mul i64 %t.46, %t.74, !dbg !9
  %t.76 = add i64 %t.75, %t.74, !dbg !9
  %t.77 = icmp slt i64 %t.76, %out_n0, !dbg !9
  %t.78 = add i64 %t.75, %t.74, !dbg !9
  %t.79 = select i1 %t.77, i64 %t.78, i64 %out_n0, !dbg !9
  br label %while.head.80, !dbg !9
while.head.80:
  %t.83 = phi i64 [ %t.75, %krn.entry ], [ %t.154, %suppressed.149 ], !dbg !9
  %t.84 = icmp slt i64 %t.83, %t.79, !dbg !9
  br i1 %t.84, label %while.body.81, label %while.end.82, !dbg !9
while.body.81:
  %t.85 = mul i64 %t.83, %t.32, !dbg !11
  %t.86 = add i64 %t.83, 1, !dbg !12
  %t.87 = mul i64 %t.86, %t.32, !dbg !13
  br label %while.head.88, !dbg !16
while.head.88:
  %t.91 = phi i32 [ -1, %while.body.81 ], [ %t.136, %for.end.133 ], !dbg !16
  %t.92 = phi i64 [ %t.85, %while.body.81 ], [ %t.144, %for.end.133 ], !dbg !16
  %t.93 = icmp slt i64 %t.92, %t.87, !dbg !17
  br i1 %t.93, label %while.body.89, label %while.end.90, !dbg !16
while.body.89:
  %t.94 = icmp slt i64 %t.92, 0, !dbg !18
  %t.95 = icmp sge i64 %t.92, %blocks_n0, !dbg !18
  %t.96 = or i1 %t.94, %t.95, !dbg !18
  br i1 %t.96, label %if.then.97, label %if.else.98, !dbg !18
if.then.97:
  %t.102 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.103 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.104 = or i1 %t.102, %t.103, !dbg !18
  br i1 %t.104, label %raise.held.101, label %raise.record.100, !dbg !18
raise.record.100:
  %t.107 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.108 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.109 = or i1 %t.107, %t.108, !dbg !18
  br i1 %t.109, label %record.done.106, label %record.write.105, !dbg !18
record.write.105:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !18
  %t.110 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !18
  store i16 18, ptr %t.110, !dbg !18
  %t.111 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !18
  store i16 0, ptr %t.111, !dbg !18
  %t.112 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !18
  store i8 1, ptr %t.112, !dbg !18
  %t.113 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !18
  store i64 %t.83, ptr %t.113, !dbg !18
  %t.114 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 12, !dbg !18
  %t.115 = getelementptr inbounds [8 x i64], ptr %t.114, i64 0, i64 0, !dbg !18
  store i64 %t.92, ptr %t.115, !dbg !18
  %t.116 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 12, !dbg !18
  %t.117 = getelementptr inbounds [8 x i64], ptr %t.116, i64 0, i64 1, !dbg !18
  store i64 %blocks_n0, ptr %t.117, !dbg !18
  store i1 true, ptr %krn.failed.slot, !dbg !18
  br label %record.done.106, !dbg !18
record.done.106:
  br label %return, !dbg !18
raise.held.101:
  br label %if.end.99, !dbg !18
if.else.98:
  br label %if.end.99, !dbg !18
if.end.99:
  %t.118 = mul i64 %t.92, %blocks_s0, !dbg !18
  %t.119 = add i64 %blocks_off, %t.118, !dbg !18
  %t.123 = load i1, ptr %krn.failed.slot, !dbg !18
  %t.124 = load i1, ptr %krn.masked.slot, !dbg !18
  %t.125 = or i1 %t.123, %t.124, !dbg !18
  br i1 %t.125, label %suppressed.121, label %unfailed.120, !dbg !18
unfailed.120:
  %t.126 = getelementptr i8, ptr addrspace(1) %blocks, i64 %t.119, !dbg !18
  %t.127 = load i8, ptr addrspace(1) %t.126, align 1, !dbg !18
  br label %joined.122, !dbg !18
suppressed.121:
  br label %joined.122, !dbg !18
joined.122:
  %t.128 = phi i8 [ %t.127, %unfailed.120 ], [ 0, %suppressed.121 ], !dbg !18
  %t.129 = zext i8 %t.128 to i32, !dbg !18
  %t.130 = xor i32 %t.91, %t.129, !dbg !19
  br label %for.head.131, !dbg !20
for.head.131:
  %t.135 = phi i64 [ 0, %joined.122 ], [ %t.143, %for.body.132 ], !dbg !20
  %t.136 = phi i32 [ %t.130, %joined.122 ], [ %t.142, %for.body.132 ], !dbg !20
  %t.137 = icmp slt i64 %t.135, 8, !dbg !20
  br i1 %t.137, label %for.body.132, label %for.end.133, !dbg !20
for.body.132:
  %t.138 = lshr i32 %t.136, 1, !dbg !21
  %t.139 = and i32 %t.136, 1, !dbg !22
  %t.140 = sub i32 0, %t.139, !dbg !23
  %t.141 = and i32 -306674912, %t.140, !dbg !24
  %t.142 = xor i32 %t.138, %t.141, !dbg !25
  %t.143 = add i64 %t.135, 1, !dbg !20
  br label %for.head.131, !dbg !20
for.end.133:
  %t.144 = add i64 %t.92, 1, !dbg !26
  br label %while.head.88, !dbg !16
while.end.90:
  %t.145 = mul i64 %t.83, %out_s0, !dbg !27
  %t.146 = add i64 %out_off, %t.145, !dbg !27
  %t.147 = xor i32 %t.91, -1, !dbg !28
  %t.150 = load i1, ptr %krn.failed.slot, !dbg !27
  %t.151 = load i1, ptr %krn.masked.slot, !dbg !27
  %t.152 = or i1 %t.150, %t.151, !dbg !27
  br i1 %t.152, label %suppressed.149, label %unfailed.148, !dbg !27
unfailed.148:
  %t.153 = getelementptr i32, ptr addrspace(1) %out, i64 %t.146, !dbg !27
  store i32 %t.147, ptr addrspace(1) %t.153, align 4, !dbg !27
  br label %suppressed.149, !dbg !27
suppressed.149:
  %t.154 = add i64 %t.83, 1, !dbg !9
  br label %while.head.80, !dbg !9
while.end.82:
  br label %return, !dbg !6
return:
  %t.157 = load i1, ptr %krn.failed.slot, !dbg !6
  br i1 %t.157, label %report.155, label %done.156, !dbg !6
report.155:
  %t.158 = mul i32 %krn.ctaid.y, %krn.nctaid.x, !dbg !6
  %t.159 = mul i32 %krn.ctaid.z, %krn.nctaid.x, !dbg !6
  %t.160 = mul i32 %t.159, %krn.nctaid.y, !dbg !6
  %t.161 = add i32 %krn.ctaid.x, %t.158, !dbg !6
  %t.162 = add i32 %t.161, %t.160, !dbg !6
  %t.163 = mul i32 %krn.tid.y, %krn.ntid.x, !dbg !6
  %t.164 = mul i32 %krn.tid.z, %krn.ntid.x, !dbg !6
  %t.165 = mul i32 %t.164, %krn.ntid.y, !dbg !6
  %t.166 = add i32 %krn.tid.x, %t.163, !dbg !6
  %t.167 = add i32 %t.166, %t.165, !dbg !6
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.162, i32 %t.167), !dbg !6
  br label %done.156, !dbg !6
done.156:
  ret void, !dbg !6
}

define void @crc32_blocks.grid(ptr addrspace(1) %blocks, i64 %blocks_n0, i64 %blocks_s0, i64 %blocks_off, ptr addrspace(1) %out, i64 %out_n0, i64 %out_s0, i64 %out_off, ptr addrspace(1) %krn.err, i32 %krn.nctaid.x, i32 %krn.nctaid.y, i32 %krn.nctaid.z, i32 %krn.ntid.x, i32 %krn.ntid.y, i32 %krn.ntid.z, i64 %krn.lo, i64 %krn.hi) {
entry:
  %krn.grid.x = zext i32 %krn.nctaid.x to i64
  %krn.grid.y = zext i32 %krn.nctaid.y to i64
  %krn.grid.z = zext i32 %krn.nctaid.z to i64
  %krn.block.x = zext i32 %krn.ntid.x to i64
  %krn.block.y = zext i32 %krn.ntid.y to i64
  %krn.block.z = zext i32 %krn.ntid.z to i64
  %krn.grid.xy = mul i64 %krn.grid.x, %krn.grid.y
  %krn.block.xy = mul i64 %krn.block.x, %krn.block.y
  %krn.block.n = mul i64 %krn.block.xy, %krn.block.z
  br label %block.head
block.head:
  %krn.b = phi i64 [ %krn.lo, %entry ], [ %krn.b.next, %block.latch ]
  %krn.b.more = icmp ult i64 %krn.b, %krn.hi
  br i1 %krn.b.more, label %block.body, label %end
block.body:
  %krn.bx = urem i64 %krn.b, %krn.grid.x
  %krn.byq = udiv i64 %krn.b, %krn.grid.x
  %krn.by = urem i64 %krn.byq, %krn.grid.y
  %krn.bz = udiv i64 %krn.b, %krn.grid.xy
  %krn.ctaid.x = trunc i64 %krn.bx to i32
  %krn.ctaid.y = trunc i64 %krn.by to i32
  %krn.ctaid.z = trunc i64 %krn.bz to i32
  br label %thread.head
thread.head:
  %krn.t = phi i64 [ 0, %block.body ], [ %krn.t.next, %thread.body ]
  %krn.t.more = icmp ult i64 %krn.t, %krn.block.n
  br i1 %krn.t.more, label %thread.body, label %block.latch
thread.body:
  %krn.tx = urem i64 %krn.t, %krn.block.x
  %krn.tyq = udiv i64 %krn.t, %krn.block.x
  %krn.ty = urem i64 %krn.tyq, %krn.block.y
  %krn.tz = udiv i64 %krn.t, %krn.block.xy
  %krn.tid.x = trunc i64 %krn.tx to i32
  %krn.tid.y = trunc i64 %krn.ty to i32
  %krn.tid.z = trunc i64 %krn.tz to i32
  call void @crc32_blocks.thread(ptr addrspace(1) %blocks, i64 %blocks_n0, i64 %blocks_s0, i64 %blocks_off, ptr addrspace(1) %out, i64 %out_n0, i64 %out_s0, i64 %out_off, ptr addrspace(1) %krn.err, i32 %krn.ctaid.x, i32 %krn.ctaid.y, i32 %krn.ctaid.z, i32 %krn.nctaid.x, i32 %krn.nctaid.y, i32 %krn.tid.x, i32 %krn.tid.y, i32 %krn.tid.z, i32 %krn.ntid.x, i32 %krn.ntid.y, i32 %krn.nctaid.z)
  %krn.t.next = add i64 %krn.t, 1
  br label %thread.head
block.latch:
  %krn.b.next = add i64 %krn.b, 1
  br label %block.head
end:
  ret void
}
define void @crc32_blocks.chunk(ptr %krn.frame, i64 %krn.i) {
entry:
  %krn.w0.at = getelementptr i8, ptr %krn.frame, i64 0
  %krn.w0 = load ptr addrspace(1), ptr %krn.w0.at, align 8
  %krn.w1.at = getelementptr i8, ptr %krn.frame, i64 8
  %krn.w1 = load i64, ptr %krn.w1.at, align 8
  %krn.w2.at = getelementptr i8, ptr %krn.frame, i64 16
  %krn.w2 = load i64, ptr %krn.w2.at, align 8
  %krn.w3.at = getelementptr i8, ptr %krn.frame, i64 24
  %krn.w3 = load i64, ptr %krn.w3.at, align 8
  %krn.w4.at = getelementptr i8, ptr %krn.frame, i64 32
  %krn.w4 = load ptr addrspace(1), ptr %krn.w4.at, align 8
  %krn.w5.at = getelementptr i8, ptr %krn.frame, i64 40
  %krn.w5 = load i64, ptr %krn.w5.at, align 8
  %krn.w6.at = getelementptr i8, ptr %krn.frame, i64 48
  %krn.w6 = load i64, ptr %krn.w6.at, align 8
  %krn.w7.at = getelementptr i8, ptr %krn.frame, i64 56
  %krn.w7 = load i64, ptr %krn.w7.at, align 8
  %krn.w8.at = getelementptr i8, ptr %krn.frame, i64 64
  %krn.w8 = load ptr addrspace(1), ptr %krn.w8.at, align 8
  %krn.w9.at = getelementptr i8, ptr %krn.frame, i64 72
  %krn.w9 = load i32, ptr %krn.w9.at, align 8
  %krn.w10.at = getelementptr i8, ptr %krn.frame, i64 80
  %krn.w10 = load i32, ptr %krn.w10.at, align 8
  %krn.w11.at = getelementptr i8, ptr %krn.frame, i64 88
  %krn.w11 = load i32, ptr %krn.w11.at, align 8
  %krn.w12.at = getelementptr i8, ptr %krn.frame, i64 96
  %krn.w12 = load i32, ptr %krn.w12.at, align 8
  %krn.w13.at = getelementptr i8, ptr %krn.frame, i64 104
  %krn.w13 = load i32, ptr %krn.w13.at, align 8
  %krn.w14.at = getelementptr i8, ptr %krn.frame, i64 112
  %krn.w14 = load i32, ptr %krn.w14.at, align 8
  %krn.w15.at = getelementptr i8, ptr %krn.frame, i64 120
  %krn.w15 = load i64, ptr %krn.w15.at, align 8
  %krn.w16.at = getelementptr i8, ptr %krn.frame, i64 128
  %krn.w16 = load i64, ptr %krn.w16.at, align 8
  %krn.lo = mul i64 %krn.i, %krn.w15
  %krn.end = add i64 %krn.lo, %krn.w15
  %krn.past = icmp ugt i64 %krn.end, %krn.w16
  %krn.hi = select i1 %krn.past, i64 %krn.w16, i64 %krn.end
  call void @crc32_blocks.grid(ptr addrspace(1) %krn.w0, i64 %krn.w1, i64 %krn.w2, i64 %krn.w3, ptr addrspace(1) %krn.w4, i64 %krn.w5, i64 %krn.w6, i64 %krn.w7, ptr addrspace(1) %krn.w8, i32 %krn.w9, i32 %krn.w10, i32 %krn.w11, i32 %krn.w12, i32 %krn.w13, i32 %krn.w14, i64 %krn.lo, i64 %krn.hi)
  ret void
}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!1 = !DIFile(filename: "/home/pedro/tiles-products/crc_keep.py", directory: "/home/pedro/tiles-products")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "crc32_blocks.thread", scope: !1, file: !1, line: 19, type: !4, scopeLine: 19, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 19, column: 1, scope: !5)
!7 = !DILocation(line: 20, column: 13, scope: !5)
!8 = !DILocation(line: 21, column: 14, scope: !5)
!9 = !DILocation(line: 21, column: 5, scope: !5)
!10 = !DILocation(line: 20, column: 5, scope: !5)
!11 = !DILocation(line: 22, column: 30, scope: !5)
!12 = !DILocation(line: 22, column: 42, scope: !5)
!13 = !DILocation(line: 22, column: 41, scope: !5)
!14 = !DIFile(filename: "/home/pedro/tiles-noslp/src/krn/hashlib/bytewise.py", directory: "/home/pedro/tiles-noslp/src/krn/hashlib")
!15 = !DILexicalBlockFile(scope: !5, file: !14, discriminator: 0)
!16 = !DILocation(line: 28, column: 5, scope: !15)
!17 = !DILocation(line: 28, column: 11, scope: !15)
!18 = !DILocation(line: 29, column: 25, scope: !15)
!19 = !DILocation(line: 29, column: 17, scope: !15)
!20 = !DILocation(line: 30, column: 9, scope: !15)
!21 = !DILocation(line: 31, column: 22, scope: !15)
!22 = !DILocation(line: 31, column: 56, scope: !15)
!23 = !DILocation(line: 31, column: 51, scope: !15)
!24 = !DILocation(line: 31, column: 37, scope: !15)
!25 = !DILocation(line: 31, column: 21, scope: !15)
!26 = !DILocation(line: 32, column: 9, scope: !15)
!27 = !DILocation(line: 22, column: 9, scope: !5)
!28 = !DILocation(line: 33, column: 12, scope: !15)
