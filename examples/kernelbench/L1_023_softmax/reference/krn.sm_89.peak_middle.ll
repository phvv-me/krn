; krn 0.0.1, kernel peak_middle, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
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

define ptx_kernel void @peak_middle(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_n2, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_s2.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %peak, i64 %peak_n0, i64 %peak_n1, i64 %peak_n2, i64 %peak_s0.arg, i64 %peak_s1.arg, i64 %peak_s2.arg, i64 %peak_off, ptr addrspace(1) %krn.err) !dbg !5 {
krn.entry:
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
  %krn.count.77.slot = alloca i64, !dbg !6
  %krn.tile.axis.85.slot = alloca i64, !dbg !6
  %krn.tile.axis.92.slot = alloca i64, !dbg !6
  %krn.lane.acc.111.slot = alloca i32, !dbg !6
  %krn.count.225.slot = alloca i64, !dbg !6
  %krn.tile.axis.308.slot = alloca i64, !dbg !6
  %krn.tile.axis.315.slot = alloca i64, !dbg !6
  %krn.lane.acc.334.slot = alloca float, !dbg !6
  %krn.lane.acc.456.slot = alloca i32, !dbg !6
  %krn.count.549.slot = alloca i64, !dbg !6
  %krn.count.594.slot = alloca i64, !dbg !6
  %total.slot = alloca [1 x float], !dbg !6
  %total.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.84.slot = alloca [64 x i32], !dbg !6
  %krn.table.84.valid.slot = alloca [64 x i1], !dbg !6
  %krn.table.307.slot = alloca [64 x float], !dbg !6
  %krn.table.307.valid.slot = alloca [64 x i1], !dbg !6
  %total.local = addrspacecast ptr %total.slot to ptr addrspace(5), !dbg !6
  %total.valid.local = addrspacecast ptr %total.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.84.local = addrspacecast ptr %krn.table.84.slot to ptr addrspace(5), !dbg !6
  %krn.table.84.valid.local = addrspacecast ptr %krn.table.84.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.307.local = addrspacecast ptr %krn.table.307.slot to ptr addrspace(5), !dbg !6
  %krn.table.307.valid.local = addrspacecast ptr %krn.table.307.valid.slot to ptr addrspace(5), !dbg !6
  store i1 false, ptr %krn.failed.slot, !dbg !6
  store i1 false, ptr %krn.masked.slot, !dbg !6
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !7
  store i32 %t.1, ptr %_element_2.slot, !dbg !7
  %t.2 = load i32, ptr %_element_2.slot, !dbg !8
  store i32 %t.2, ptr %b.slot, !dbg !8
  %t.3 = icmp slt i64 0, 0, !dbg !9
  %t.4 = sub i64 0, 0, !dbg !9
  %t.5 = select i1 %t.3, i64 %t.4, i64 0, !dbg !9
  %t.6 = sub i64 %x_n1, 0, !dbg !9
  %t.7 = icmp slt i64 1, %t.6, !dbg !9
  %t.8 = select i1 %t.7, i64 1, i64 %t.6, !dbg !9
  %t.9 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !9
  %t.10 = zext i32 %t.9 to i64, !dbg !9
  %t.11 = mul i64 %t.10, 64, !dbg !9
  %t.12 = icmp slt i64 %t.11, 0, !dbg !9
  %t.13 = sub i64 0, %t.11, !dbg !9
  %t.14 = select i1 %t.12, i64 %t.13, i64 0, !dbg !9
  %t.15 = sub i64 %x_n2, %t.11, !dbg !9
  %t.16 = icmp slt i64 64, %t.15, !dbg !9
  %t.17 = select i1 %t.16, i64 64, i64 %t.15, !dbg !9
  store i64 %t.5, ptr %total.box0.low.slot, !dbg !9
  store i64 %t.8, ptr %total.box0.high.slot, !dbg !9
  store i64 %t.14, ptr %total.box1.low.slot, !dbg !9
  store i64 %t.17, ptr %total.box1.high.slot, !dbg !9
  %t.18 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !9
  %t.19 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !9
  %t.20 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !9
  %t.21 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !9
  %t.22 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !9
  %t.23 = mul i32 %t.19, %t.21, !dbg !9
  %t.24 = mul i32 %t.20, %t.21, !dbg !9
  %t.25 = mul i32 %t.24, %t.22, !dbg !9
  %t.26 = add i32 %t.18, %t.23, !dbg !9
  %t.27 = add i32 %t.26, %t.25, !dbg !9
  %t.28 = zext i32 %t.27 to i64, !dbg !9
  store i64 0, ptr %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !9
count.head.30:
  %t.33 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, 1, !dbg !9
  br i1 %t.34, label %count.body.31, label %count.end.32, !dbg !9
count.body.31:
  %t.35 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.36 = mul i64 %t.35, 128, !dbg !9
  %t.37 = add i64 %t.28, %t.36, !dbg !9
  %t.38 = icmp ult i64 %t.37, 64, !dbg !9
  %t.39 = select i1 %t.38, i64 %t.37, i64 63, !dbg !9
  %t.40 = urem i64 %t.39, 64, !dbg !9
  %t.41 = udiv i64 %t.39, 64, !dbg !9
  %t.42 = load i32, ptr %b.slot, !dbg !9
  %t.43 = zext i32 %t.42 to i64, !dbg !9
  %t.44 = icmp ult i64 %t.43, %x_n0, !dbg !9
  %t.45 = add i64 0, %t.41, !dbg !9
  %t.46 = icmp ult i64 %t.45, %x_n1, !dbg !9
  %t.47 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !9
  %t.48 = zext i32 %t.47 to i64, !dbg !9
  %t.49 = mul i64 %t.48, 64, !dbg !9
  %t.50 = add i64 %t.49, %t.40, !dbg !9
  %t.51 = icmp ult i64 %t.50, %x_n2, !dbg !9
  %t.52 = and i1 %t.44, %t.46, !dbg !9
  %t.53 = and i1 %t.52, %t.51, !dbg !9
  %t.57 = load i1, ptr %krn.failed.slot, !dbg !9
  %t.58 = load i1, ptr %krn.masked.slot, !dbg !9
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
  %t.69 = getelementptr float, ptr addrspace(1) %x, i64 %t.68, !dbg !9
  %t.70 = load float, ptr addrspace(1) %t.69, align 4, !dbg !9
  br label %tile.end.62, !dbg !9
tile.miss.61:
  br label %tile.end.62, !dbg !9
tile.end.62:
  %t.71 = phi float [ %t.70, %tile.load.60 ], [ 0x0000000000000000, %tile.miss.61 ], !dbg !9
  br label %joined.56, !dbg !9
suppressed.55:
  br label %joined.56, !dbg !9
joined.56:
  %t.72 = phi float [ %t.71, %tile.end.62 ], [ 0x0000000000000000, %suppressed.55 ], !dbg !9
  %t.73 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.35, !dbg !9
  store float %t.72, ptr addrspace(5) %t.73, align 4, !dbg !9
  %t.74 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.35, !dbg !9
  store i1 %t.53, ptr addrspace(5) %t.74, align 1, !dbg !9
  %t.75 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.76 = add i64 %t.75, 1, !dbg !9
  store i64 %t.76, ptr %krn.count.29.slot, !dbg !9
  br label %count.head.30, !dbg !10
count.end.32:
  store i64 0, ptr %krn.count.77.slot, !dbg !11
  br label %for.head.78, !dbg !11
for.head.78:
  %t.81 = load i64, ptr %krn.count.77.slot, !dbg !11
  %t.82 = icmp slt i64 %t.81, %x_n1, !dbg !11
  br i1 %t.82, label %for.body.79, label %for.end.80, !dbg !11
for.body.79:
  %t.83 = load i64, ptr %krn.count.77.slot, !dbg !11
  store i64 %t.83, ptr %r_start.slot, !dbg !11
  store i64 0, ptr %krn.tile.axis.85.slot, !dbg !12
  br label %tile.head.86, !dbg !12
tile.head.86:
  %t.89 = load i64, ptr %krn.tile.axis.85.slot, !dbg !12
  %t.90 = icmp slt i64 %t.89, 1, !dbg !12
  br i1 %t.90, label %tile.body.87, label %tile.end.88, !dbg !12
tile.body.87:
  %t.91 = load i64, ptr %krn.tile.axis.85.slot, !dbg !12
  store i64 0, ptr %krn.tile.axis.92.slot, !dbg !12
  br label %tile.head.93, !dbg !12
tile.head.93:
  %t.96 = load i64, ptr %krn.tile.axis.92.slot, !dbg !12
  %t.97 = icmp slt i64 %t.96, 64, !dbg !12
  br i1 %t.97, label %tile.body.94, label %tile.end.95, !dbg !12
tile.body.94:
  %t.98 = load i64, ptr %krn.tile.axis.92.slot, !dbg !12
  %t.99 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.100 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.101 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.102 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.103 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.104 = mul i32 %t.100, %t.102, !dbg !12
  %t.105 = mul i32 %t.101, %t.102, !dbg !12
  %t.106 = mul i32 %t.105, %t.103, !dbg !12
  %t.107 = add i32 %t.99, %t.104, !dbg !12
  %t.108 = add i32 %t.107, %t.106, !dbg !12
  %t.109 = zext i32 %t.108 to i64, !dbg !12
  %t.110 = trunc i64 %t.109 to i32, !dbg !12
  store i32 0, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.112 = icmp ult i64 %t.109, 64, !dbg !12
  %t.113 = select i1 %t.112, i64 %t.109, i64 0, !dbg !12
  %t.114 = load i32, ptr %b.slot, !dbg !12
  %t.115 = zext i32 %t.114 to i64, !dbg !12
  %t.116 = icmp ult i64 %t.115, %x_n0, !dbg !12
  %t.117 = load i64, ptr %r_start.slot, !dbg !12
  %t.118 = add i64 %t.117, %t.113, !dbg !12
  %t.119 = icmp ult i64 %t.118, %x_n1, !dbg !12
  %t.120 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.121 = zext i32 %t.120 to i64, !dbg !12
  %t.122 = mul i64 %t.121, 64, !dbg !12
  %t.123 = add i64 %t.122, %t.98, !dbg !12
  %t.124 = icmp ult i64 %t.123, %x_n2, !dbg !12
  %t.125 = and i1 %t.116, %t.119, !dbg !12
  %t.126 = and i1 %t.125, %t.124, !dbg !12
  %t.130 = load i1, ptr %krn.failed.slot, !dbg !12
  %t.131 = load i1, ptr %krn.masked.slot, !dbg !12
  %t.132 = or i1 %t.130, %t.131, !dbg !12
  br i1 %t.132, label %suppressed.128, label %unfailed.127, !dbg !12
unfailed.127:
  br i1 %t.126, label %tile.load.133, label %tile.miss.134, !dbg !12
tile.load.133:
  %t.136 = mul i64 %t.115, %x_s0, !dbg !12
  %t.137 = add i64 %x_off, %t.136, !dbg !12
  %t.138 = mul i64 %t.118, %x_s1, !dbg !12
  %t.139 = add i64 %t.137, %t.138, !dbg !12
  %t.140 = mul i64 %t.123, %x_s2, !dbg !12
  %t.141 = add i64 %t.139, %t.140, !dbg !12
  %t.142 = getelementptr float, ptr addrspace(1) %x, i64 %t.141, !dbg !12
  %t.143 = load float, ptr addrspace(1) %t.142, align 4, !dbg !12
  br label %tile.end.135, !dbg !12
tile.miss.134:
  br label %tile.end.135, !dbg !12
tile.end.135:
  %t.144 = phi float [ %t.143, %tile.load.133 ], [ 0x0000000000000000, %tile.miss.134 ], !dbg !12
  br label %joined.129, !dbg !12
suppressed.128:
  br label %joined.129, !dbg !12
joined.129:
  %t.145 = phi float [ %t.144, %tile.end.135 ], [ 0x0000000000000000, %suppressed.128 ], !dbg !12
  %t.146 = zext i1 %t.126 to i32, !dbg !12
  %t.147 = and i1 %t.112, %t.112, !dbg !12
  %t.148 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.149 = add i32 %t.148, %t.146, !dbg !12
  %t.150 = select i1 %t.147, i32 %t.149, i32 %t.148, !dbg !12
  store i32 %t.150, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.151 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.152 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.151, i32 16, i32 31), !dbg !12
  %t.153 = add i32 %t.151, %t.152, !dbg !12
  store i32 %t.153, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.154 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.155 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.154, i32 8, i32 31), !dbg !12
  %t.156 = add i32 %t.154, %t.155, !dbg !12
  store i32 %t.156, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.157 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.158 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.157, i32 4, i32 31), !dbg !12
  %t.159 = add i32 %t.157, %t.158, !dbg !12
  store i32 %t.159, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.160 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.161 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.160, i32 2, i32 31), !dbg !12
  %t.162 = add i32 %t.160, %t.161, !dbg !12
  store i32 %t.162, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.163 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.164 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.163, i32 1, i32 31), !dbg !12
  %t.165 = add i32 %t.163, %t.164, !dbg !12
  store i32 %t.165, ptr %krn.lane.acc.111.slot, !dbg !12
  %t.166 = lshr i32 %t.110, 5, !dbg !12
  %t.167 = and i32 %t.110, 31, !dbg !12
  %t.168 = icmp eq i32 %t.167, 0, !dbg !12
  br i1 %t.168, label %lane.lead.169, label %lane.merged.170, !dbg !12
lane.lead.169:
  %t.171 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.166, !dbg !12
  %t.172 = load i32, ptr %krn.lane.acc.111.slot, !dbg !12
  store i32 %t.172, ptr addrspace(3) %t.171, align 4, !dbg !12
  br label %lane.merged.170, !dbg !12
lane.merged.170:
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.173 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !12
  %t.174 = load i32, ptr addrspace(3) %t.173, align 4, !dbg !12
  %t.175 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !12
  %t.176 = load i32, ptr addrspace(3) %t.175, align 4, !dbg !12
  %t.177 = add i32 %t.174, %t.176, !dbg !12
  %t.178 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !12
  %t.179 = load i32, ptr addrspace(3) %t.178, align 4, !dbg !12
  %t.180 = add i32 %t.177, %t.179, !dbg !12
  %t.181 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !12
  %t.182 = load i32, ptr addrspace(3) %t.181, align 4, !dbg !12
  %t.183 = add i32 %t.180, %t.182, !dbg !12
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.184 = load i64, ptr %r_start.slot, !dbg !12
  %t.185 = icmp slt i64 %t.184, 0, !dbg !12
  %t.186 = sub i64 0, %t.184, !dbg !12
  %t.187 = select i1 %t.185, i64 %t.186, i64 0, !dbg !12
  %t.188 = sub i64 %x_n1, %t.184, !dbg !12
  %t.189 = icmp slt i64 64, %t.188, !dbg !12
  %t.190 = select i1 %t.189, i64 64, i64 %t.188, !dbg !12
  %t.191 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.192 = zext i32 %t.191 to i64, !dbg !12
  %t.193 = mul i64 %t.192, 64, !dbg !12
  %t.194 = icmp slt i64 %t.193, 0, !dbg !12
  %t.195 = sub i64 0, %t.193, !dbg !12
  %t.196 = select i1 %t.194, i64 %t.195, i64 0, !dbg !12
  %t.197 = sub i64 %x_n2, %t.193, !dbg !12
  %t.198 = icmp slt i64 64, %t.197, !dbg !12
  %t.199 = select i1 %t.198, i64 64, i64 %t.197, !dbg !12
  %t.200 = icmp sle i64 %t.196, %t.98, !dbg !12
  %t.201 = icmp slt i64 %t.98, %t.199, !dbg !12
  %t.202 = and i1 %t.200, %t.201, !dbg !12
  %t.203 = mul i64 %t.91, 64, !dbg !12
  %t.204 = add i64 %t.203, %t.98, !dbg !12
  %t.205 = getelementptr i32, ptr addrspace(5) %krn.table.84.local, i64 %t.204, !dbg !12
  store i32 %t.183, ptr addrspace(5) %t.205, align 4, !dbg !12
  %t.206 = getelementptr i1, ptr addrspace(5) %krn.table.84.valid.local, i64 %t.204, !dbg !12
  store i1 %t.202, ptr addrspace(5) %t.206, align 1, !dbg !12
  %t.207 = load i64, ptr %krn.tile.axis.92.slot, !dbg !12
  %t.208 = add i64 %t.207, 1, !dbg !12
  store i64 %t.208, ptr %krn.tile.axis.92.slot, !dbg !12
  br label %tile.head.93, !dbg !10
tile.end.95:
  %t.209 = load i64, ptr %krn.tile.axis.85.slot, !dbg !12
  %t.210 = add i64 %t.209, 1, !dbg !12
  store i64 %t.210, ptr %krn.tile.axis.85.slot, !dbg !12
  br label %tile.head.86, !dbg !10
tile.end.88:
  %t.211 = load i1, ptr %krn.failed.slot, !dbg !12
  %t.212 = load i1, ptr %krn.masked.slot, !dbg !12
  %t.213 = or i1 %t.211, %t.212, !dbg !12
  %t.214 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.215 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.216 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.217 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.218 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.219 = mul i32 %t.215, %t.217, !dbg !12
  %t.220 = mul i32 %t.216, %t.217, !dbg !12
  %t.221 = mul i32 %t.220, %t.218, !dbg !12
  %t.222 = add i32 %t.214, %t.219, !dbg !12
  %t.223 = add i32 %t.222, %t.221, !dbg !12
  %t.224 = zext i32 %t.223 to i64, !dbg !12
  store i64 0, ptr %krn.count.225.slot, !dbg !12
  br label %count.head.226, !dbg !12
count.head.226:
  %t.229 = load i64, ptr %krn.count.225.slot, !dbg !12
  %t.230 = icmp slt i64 %t.229, 1, !dbg !12
  br i1 %t.230, label %count.body.227, label %count.end.228, !dbg !12
count.body.227:
  %t.231 = load i64, ptr %krn.count.225.slot, !dbg !12
  %t.232 = mul i64 %t.231, 128, !dbg !12
  %t.233 = add i64 %t.224, %t.232, !dbg !12
  %t.234 = icmp ult i64 %t.233, 64, !dbg !12
  %t.235 = select i1 %t.234, i64 %t.233, i64 63, !dbg !12
  %t.236 = urem i64 %t.235, 64, !dbg !12
  %t.237 = udiv i64 %t.235, 64, !dbg !12
  %t.238 = mul i64 0, 64, !dbg !12
  %t.239 = add i64 %t.238, %t.236, !dbg !12
  %t.240 = getelementptr i32, ptr addrspace(5) %krn.table.84.local, i64 %t.239, !dbg !12
  %t.241 = getelementptr i1, ptr addrspace(5) %krn.table.84.valid.local, i64 %t.239, !dbg !12
  %t.242 = load i32, ptr addrspace(5) %t.240, align 4, !dbg !12
  %t.243 = load i1, ptr addrspace(5) %t.241, align 1, !dbg !12
  %t.244 = icmp eq i32 %t.242, 0, !dbg !12
  %t.245 = xor i1 %t.213, true, !dbg !12
  %t.248 = and i1 %t.243, %t.234, !dbg !12
  %t.249 = and i1 %t.248, %t.244, !dbg !12
  %t.250 = and i1 %t.249, %t.245, !dbg !12
  br i1 %t.250, label %raise.element.246, label %raise.skip.247, !dbg !12
raise.element.246:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !12
  %t.251 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !12
  store i16 9, ptr %t.251, !dbg !12
  %t.252 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !12
  store i16 0, ptr %t.252, !dbg !12
  %t.253 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !12
  store i8 1, ptr %t.253, !dbg !12
  %t.254 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !12
  store i64 -1, ptr %t.254, !dbg !12
  %t.255 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.256 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !12
  %t.257 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !12
  %t.258 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !12
  %t.259 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !12
  %t.260 = mul i32 %t.256, %t.258, !dbg !12
  %t.261 = mul i32 %t.257, %t.258, !dbg !12
  %t.262 = mul i32 %t.261, %t.259, !dbg !12
  %t.263 = add i32 %t.255, %t.260, !dbg !12
  %t.264 = add i32 %t.263, %t.262, !dbg !12
  %t.265 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.266 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.267 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.268 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.269 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.270 = mul i32 %t.266, %t.268, !dbg !12
  %t.271 = mul i32 %t.267, %t.268, !dbg !12
  %t.272 = mul i32 %t.271, %t.269, !dbg !12
  %t.273 = add i32 %t.265, %t.270, !dbg !12
  %t.274 = add i32 %t.273, %t.272, !dbg !12
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.264, i32 %t.274), !dbg !12
  store i1 true, ptr %krn.masked.slot, !dbg !12
  br label %raise.skip.247, !dbg !12
raise.skip.247:
  %t.275 = load i64, ptr %krn.count.225.slot, !dbg !12
  %t.276 = add i64 %t.275, 1, !dbg !12
  store i64 %t.276, ptr %krn.count.225.slot, !dbg !12
  br label %count.head.226, !dbg !10
count.end.228:
  %t.277 = load i64, ptr %total.box0.low.slot, !dbg !13
  %t.278 = load i64, ptr %total.box0.high.slot, !dbg !13
  %t.279 = load i64, ptr %total.box1.low.slot, !dbg !13
  %t.280 = load i64, ptr %total.box1.high.slot, !dbg !13
  %t.281 = load i64, ptr %r_start.slot, !dbg !13
  %t.282 = icmp slt i64 %t.281, 0, !dbg !13
  %t.283 = sub i64 0, %t.281, !dbg !13
  %t.284 = select i1 %t.282, i64 %t.283, i64 0, !dbg !13
  %t.285 = sub i64 %x_n1, %t.281, !dbg !13
  %t.286 = icmp slt i64 64, %t.285, !dbg !13
  %t.287 = select i1 %t.286, i64 64, i64 %t.285, !dbg !13
  %t.288 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.289 = zext i32 %t.288 to i64, !dbg !13
  %t.290 = mul i64 %t.289, 64, !dbg !13
  %t.291 = icmp slt i64 %t.290, 0, !dbg !13
  %t.292 = sub i64 0, %t.290, !dbg !13
  %t.293 = select i1 %t.291, i64 %t.292, i64 0, !dbg !13
  %t.294 = sub i64 %x_n2, %t.290, !dbg !13
  %t.295 = icmp slt i64 64, %t.294, !dbg !13
  %t.296 = select i1 %t.295, i64 64, i64 %t.294, !dbg !13
  %t.297 = icmp slt i64 %t.284, %t.287, !dbg !13
  %t.298 = select i1 %t.297, i64 1, i64 0, !dbg !13
  %t.299 = icmp sgt i64 %t.277, 0, !dbg !13
  %t.300 = select i1 %t.299, i64 %t.277, i64 0, !dbg !13
  %t.301 = icmp slt i64 %t.298, %t.278, !dbg !13
  %t.302 = select i1 %t.301, i64 %t.298, i64 %t.278, !dbg !13
  %t.303 = icmp sgt i64 %t.279, %t.293, !dbg !13
  %t.304 = select i1 %t.303, i64 %t.279, i64 %t.293, !dbg !13
  %t.305 = icmp slt i64 %t.296, %t.280, !dbg !13
  %t.306 = select i1 %t.305, i64 %t.296, i64 %t.280, !dbg !13
  store i64 %t.300, ptr %total.box0.low.slot, !dbg !13
  store i64 %t.302, ptr %total.box0.high.slot, !dbg !13
  store i64 %t.304, ptr %total.box1.low.slot, !dbg !13
  store i64 %t.306, ptr %total.box1.high.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.308.slot, !dbg !13
  br label %tile.head.309, !dbg !13
tile.head.309:
  %t.312 = load i64, ptr %krn.tile.axis.308.slot, !dbg !13
  %t.313 = icmp slt i64 %t.312, 1, !dbg !13
  br i1 %t.313, label %tile.body.310, label %tile.end.311, !dbg !13
tile.body.310:
  %t.314 = load i64, ptr %krn.tile.axis.308.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.315.slot, !dbg !13
  br label %tile.head.316, !dbg !13
tile.head.316:
  %t.319 = load i64, ptr %krn.tile.axis.315.slot, !dbg !13
  %t.320 = icmp slt i64 %t.319, 64, !dbg !13
  br i1 %t.320, label %tile.body.317, label %tile.end.318, !dbg !13
tile.body.317:
  %t.321 = load i64, ptr %krn.tile.axis.315.slot, !dbg !13
  %t.322 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.323 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.324 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.325 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.326 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.327 = mul i32 %t.323, %t.325, !dbg !13
  %t.328 = mul i32 %t.324, %t.325, !dbg !13
  %t.329 = mul i32 %t.328, %t.326, !dbg !13
  %t.330 = add i32 %t.322, %t.327, !dbg !13
  %t.331 = add i32 %t.330, %t.329, !dbg !13
  %t.332 = zext i32 %t.331 to i64, !dbg !13
  %t.333 = trunc i64 %t.332 to i32, !dbg !13
  store float 0xFFF0000000000000, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.335 = icmp ult i64 %t.332, 64, !dbg !13
  %t.336 = select i1 %t.335, i64 %t.332, i64 0, !dbg !13
  %t.337 = load i32, ptr %b.slot, !dbg !13
  %t.338 = zext i32 %t.337 to i64, !dbg !13
  %t.339 = icmp ult i64 %t.338, %x_n0, !dbg !13
  %t.340 = load i64, ptr %r_start.slot, !dbg !13
  %t.341 = add i64 %t.340, %t.336, !dbg !13
  %t.342 = icmp ult i64 %t.341, %x_n1, !dbg !13
  %t.343 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.344 = zext i32 %t.343 to i64, !dbg !13
  %t.345 = mul i64 %t.344, 64, !dbg !13
  %t.346 = add i64 %t.345, %t.321, !dbg !13
  %t.347 = icmp ult i64 %t.346, %x_n2, !dbg !13
  %t.348 = and i1 %t.339, %t.342, !dbg !13
  %t.349 = and i1 %t.348, %t.347, !dbg !13
  %t.353 = load i1, ptr %krn.failed.slot, !dbg !13
  %t.354 = load i1, ptr %krn.masked.slot, !dbg !13
  %t.355 = or i1 %t.353, %t.354, !dbg !13
  br i1 %t.355, label %suppressed.351, label %unfailed.350, !dbg !13
unfailed.350:
  br i1 %t.349, label %tile.load.356, label %tile.miss.357, !dbg !13
tile.load.356:
  %t.359 = mul i64 %t.338, %x_s0, !dbg !13
  %t.360 = add i64 %x_off, %t.359, !dbg !13
  %t.361 = mul i64 %t.341, %x_s1, !dbg !13
  %t.362 = add i64 %t.360, %t.361, !dbg !13
  %t.363 = mul i64 %t.346, %x_s2, !dbg !13
  %t.364 = add i64 %t.362, %t.363, !dbg !13
  %t.365 = getelementptr float, ptr addrspace(1) %x, i64 %t.364, !dbg !13
  %t.366 = load float, ptr addrspace(1) %t.365, align 4, !dbg !13
  br label %tile.end.358, !dbg !13
tile.miss.357:
  br label %tile.end.358, !dbg !13
tile.end.358:
  %t.367 = phi float [ %t.366, %tile.load.356 ], [ 0x0000000000000000, %tile.miss.357 ], !dbg !13
  br label %joined.352, !dbg !13
suppressed.351:
  br label %joined.352, !dbg !13
joined.352:
  %t.368 = phi float [ %t.367, %tile.end.358 ], [ 0x0000000000000000, %suppressed.351 ], !dbg !13
  %t.369 = and i1 %t.349, %t.335, !dbg !13
  %t.370 = and i1 %t.369, %t.335, !dbg !13
  %t.371 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.372 = fcmp ogt float %t.371, %t.368, !dbg !13
  %t.373 = fcmp uno float %t.371, %t.371, !dbg !13
  %t.374 = or i1 %t.372, %t.373, !dbg !13
  %t.375 = select i1 %t.374, float %t.371, float %t.368, !dbg !13
  %t.376 = select i1 %t.370, float %t.375, float %t.371, !dbg !13
  store float %t.376, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.377 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.378 = bitcast float %t.377 to i32, !dbg !13
  %t.379 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.378, i32 16, i32 31), !dbg !13
  %t.380 = bitcast i32 %t.379 to float, !dbg !13
  %t.381 = fcmp ogt float %t.377, %t.380, !dbg !13
  %t.382 = fcmp uno float %t.377, %t.377, !dbg !13
  %t.383 = or i1 %t.381, %t.382, !dbg !13
  %t.384 = select i1 %t.383, float %t.377, float %t.380, !dbg !13
  store float %t.384, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.385 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.386 = bitcast float %t.385 to i32, !dbg !13
  %t.387 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.386, i32 8, i32 31), !dbg !13
  %t.388 = bitcast i32 %t.387 to float, !dbg !13
  %t.389 = fcmp ogt float %t.385, %t.388, !dbg !13
  %t.390 = fcmp uno float %t.385, %t.385, !dbg !13
  %t.391 = or i1 %t.389, %t.390, !dbg !13
  %t.392 = select i1 %t.391, float %t.385, float %t.388, !dbg !13
  store float %t.392, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.393 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.394 = bitcast float %t.393 to i32, !dbg !13
  %t.395 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.394, i32 4, i32 31), !dbg !13
  %t.396 = bitcast i32 %t.395 to float, !dbg !13
  %t.397 = fcmp ogt float %t.393, %t.396, !dbg !13
  %t.398 = fcmp uno float %t.393, %t.393, !dbg !13
  %t.399 = or i1 %t.397, %t.398, !dbg !13
  %t.400 = select i1 %t.399, float %t.393, float %t.396, !dbg !13
  store float %t.400, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.401 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.402 = bitcast float %t.401 to i32, !dbg !13
  %t.403 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.402, i32 2, i32 31), !dbg !13
  %t.404 = bitcast i32 %t.403 to float, !dbg !13
  %t.405 = fcmp ogt float %t.401, %t.404, !dbg !13
  %t.406 = fcmp uno float %t.401, %t.401, !dbg !13
  %t.407 = or i1 %t.405, %t.406, !dbg !13
  %t.408 = select i1 %t.407, float %t.401, float %t.404, !dbg !13
  store float %t.408, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.409 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.410 = bitcast float %t.409 to i32, !dbg !13
  %t.411 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.410, i32 1, i32 31), !dbg !13
  %t.412 = bitcast i32 %t.411 to float, !dbg !13
  %t.413 = fcmp ogt float %t.409, %t.412, !dbg !13
  %t.414 = fcmp uno float %t.409, %t.409, !dbg !13
  %t.415 = or i1 %t.413, %t.414, !dbg !13
  %t.416 = select i1 %t.415, float %t.409, float %t.412, !dbg !13
  store float %t.416, ptr %krn.lane.acc.334.slot, !dbg !13
  %t.417 = lshr i32 %t.333, 5, !dbg !13
  %t.418 = and i32 %t.333, 31, !dbg !13
  %t.419 = icmp eq i32 %t.418, 0, !dbg !13
  br i1 %t.419, label %lane.lead.420, label %lane.merged.421, !dbg !13
lane.lead.420:
  %t.422 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.417, !dbg !13
  %t.423 = load float, ptr %krn.lane.acc.334.slot, !dbg !13
  store float %t.423, ptr addrspace(3) %t.422, align 4, !dbg !13
  br label %lane.merged.421, !dbg !13
lane.merged.421:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.424 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !13
  %t.425 = load float, ptr addrspace(3) %t.424, align 4, !dbg !13
  %t.426 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !13
  %t.427 = load float, ptr addrspace(3) %t.426, align 4, !dbg !13
  %t.428 = fcmp ogt float %t.425, %t.427, !dbg !13
  %t.429 = fcmp uno float %t.425, %t.425, !dbg !13
  %t.430 = or i1 %t.428, %t.429, !dbg !13
  %t.431 = select i1 %t.430, float %t.425, float %t.427, !dbg !13
  %t.432 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !13
  %t.433 = load float, ptr addrspace(3) %t.432, align 4, !dbg !13
  %t.434 = fcmp ogt float %t.431, %t.433, !dbg !13
  %t.435 = fcmp uno float %t.431, %t.431, !dbg !13
  %t.436 = or i1 %t.434, %t.435, !dbg !13
  %t.437 = select i1 %t.436, float %t.431, float %t.433, !dbg !13
  %t.438 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !13
  %t.439 = load float, ptr addrspace(3) %t.438, align 4, !dbg !13
  %t.440 = fcmp ogt float %t.437, %t.439, !dbg !13
  %t.441 = fcmp uno float %t.437, %t.437, !dbg !13
  %t.442 = or i1 %t.440, %t.441, !dbg !13
  %t.443 = select i1 %t.442, float %t.437, float %t.439, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.444 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.445 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.446 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.447 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.448 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.449 = mul i32 %t.445, %t.447, !dbg !13
  %t.450 = mul i32 %t.446, %t.447, !dbg !13
  %t.451 = mul i32 %t.450, %t.448, !dbg !13
  %t.452 = add i32 %t.444, %t.449, !dbg !13
  %t.453 = add i32 %t.452, %t.451, !dbg !13
  %t.454 = zext i32 %t.453 to i64, !dbg !13
  %t.455 = trunc i64 %t.454 to i32, !dbg !13
  store i32 0, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.457 = icmp ult i64 %t.454, 64, !dbg !13
  %t.458 = select i1 %t.457, i64 %t.454, i64 0, !dbg !13
  %t.459 = load i32, ptr %b.slot, !dbg !13
  %t.460 = zext i32 %t.459 to i64, !dbg !13
  %t.461 = icmp ult i64 %t.460, %x_n0, !dbg !13
  %t.462 = load i64, ptr %r_start.slot, !dbg !13
  %t.463 = add i64 %t.462, %t.458, !dbg !13
  %t.464 = icmp ult i64 %t.463, %x_n1, !dbg !13
  %t.465 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !13
  %t.466 = zext i32 %t.465 to i64, !dbg !13
  %t.467 = mul i64 %t.466, 64, !dbg !13
  %t.468 = add i64 %t.467, %t.321, !dbg !13
  %t.469 = icmp ult i64 %t.468, %x_n2, !dbg !13
  %t.470 = and i1 %t.461, %t.464, !dbg !13
  %t.471 = and i1 %t.470, %t.469, !dbg !13
  %t.475 = load i1, ptr %krn.failed.slot, !dbg !13
  %t.476 = load i1, ptr %krn.masked.slot, !dbg !13
  %t.477 = or i1 %t.475, %t.476, !dbg !13
  br i1 %t.477, label %suppressed.473, label %unfailed.472, !dbg !13
unfailed.472:
  br i1 %t.471, label %tile.load.478, label %tile.miss.479, !dbg !13
tile.load.478:
  %t.481 = mul i64 %t.460, %x_s0, !dbg !13
  %t.482 = add i64 %x_off, %t.481, !dbg !13
  %t.483 = mul i64 %t.463, %x_s1, !dbg !13
  %t.484 = add i64 %t.482, %t.483, !dbg !13
  %t.485 = mul i64 %t.468, %x_s2, !dbg !13
  %t.486 = add i64 %t.484, %t.485, !dbg !13
  %t.487 = getelementptr float, ptr addrspace(1) %x, i64 %t.486, !dbg !13
  %t.488 = load float, ptr addrspace(1) %t.487, align 4, !dbg !13
  br label %tile.end.480, !dbg !13
tile.miss.479:
  br label %tile.end.480, !dbg !13
tile.end.480:
  %t.489 = phi float [ %t.488, %tile.load.478 ], [ 0x0000000000000000, %tile.miss.479 ], !dbg !13
  br label %joined.474, !dbg !13
suppressed.473:
  br label %joined.474, !dbg !13
joined.474:
  %t.490 = phi float [ %t.489, %tile.end.480 ], [ 0x0000000000000000, %suppressed.473 ], !dbg !13
  %t.491 = zext i1 %t.471 to i32, !dbg !13
  %t.492 = and i1 %t.457, %t.457, !dbg !13
  %t.493 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.494 = add i32 %t.493, %t.491, !dbg !13
  %t.495 = select i1 %t.492, i32 %t.494, i32 %t.493, !dbg !13
  store i32 %t.495, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.496 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.497 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.496, i32 16, i32 31), !dbg !13
  %t.498 = add i32 %t.496, %t.497, !dbg !13
  store i32 %t.498, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.499 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.500 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.499, i32 8, i32 31), !dbg !13
  %t.501 = add i32 %t.499, %t.500, !dbg !13
  store i32 %t.501, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.502 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.503 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.502, i32 4, i32 31), !dbg !13
  %t.504 = add i32 %t.502, %t.503, !dbg !13
  store i32 %t.504, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.505 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.506 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.505, i32 2, i32 31), !dbg !13
  %t.507 = add i32 %t.505, %t.506, !dbg !13
  store i32 %t.507, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.508 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.509 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.508, i32 1, i32 31), !dbg !13
  %t.510 = add i32 %t.508, %t.509, !dbg !13
  store i32 %t.510, ptr %krn.lane.acc.456.slot, !dbg !13
  %t.511 = lshr i32 %t.455, 5, !dbg !13
  %t.512 = and i32 %t.455, 31, !dbg !13
  %t.513 = icmp eq i32 %t.512, 0, !dbg !13
  br i1 %t.513, label %lane.lead.514, label %lane.merged.515, !dbg !13
lane.lead.514:
  %t.516 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.511, !dbg !13
  %t.517 = load i32, ptr %krn.lane.acc.456.slot, !dbg !13
  store i32 %t.517, ptr addrspace(3) %t.516, align 4, !dbg !13
  br label %lane.merged.515, !dbg !13
lane.merged.515:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.518 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !13
  %t.519 = load i32, ptr addrspace(3) %t.518, align 4, !dbg !13
  %t.520 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !13
  %t.521 = load i32, ptr addrspace(3) %t.520, align 4, !dbg !13
  %t.522 = add i32 %t.519, %t.521, !dbg !13
  %t.523 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !13
  %t.524 = load i32, ptr addrspace(3) %t.523, align 4, !dbg !13
  %t.525 = add i32 %t.522, %t.524, !dbg !13
  %t.526 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !13
  %t.527 = load i32, ptr addrspace(3) %t.526, align 4, !dbg !13
  %t.528 = add i32 %t.525, %t.527, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.529 = icmp ne i32 %t.528, 0, !dbg !13
  %t.530 = mul i64 %t.314, 64, !dbg !13
  %t.531 = add i64 %t.530, %t.321, !dbg !13
  %t.532 = getelementptr float, ptr addrspace(5) %krn.table.307.local, i64 %t.531, !dbg !13
  store float %t.443, ptr addrspace(5) %t.532, align 4, !dbg !13
  %t.533 = getelementptr i1, ptr addrspace(5) %krn.table.307.valid.local, i64 %t.531, !dbg !13
  store i1 %t.529, ptr addrspace(5) %t.533, align 1, !dbg !13
  %t.534 = load i64, ptr %krn.tile.axis.315.slot, !dbg !13
  %t.535 = add i64 %t.534, 1, !dbg !13
  store i64 %t.535, ptr %krn.tile.axis.315.slot, !dbg !13
  br label %tile.head.316, !dbg !10
tile.end.318:
  %t.536 = load i64, ptr %krn.tile.axis.308.slot, !dbg !13
  %t.537 = add i64 %t.536, 1, !dbg !13
  store i64 %t.537, ptr %krn.tile.axis.308.slot, !dbg !13
  br label %tile.head.309, !dbg !10
tile.end.311:
  %t.538 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.539 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.540 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.541 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.542 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.543 = mul i32 %t.539, %t.541, !dbg !13
  %t.544 = mul i32 %t.540, %t.541, !dbg !13
  %t.545 = mul i32 %t.544, %t.542, !dbg !13
  %t.546 = add i32 %t.538, %t.543, !dbg !13
  %t.547 = add i32 %t.546, %t.545, !dbg !13
  %t.548 = zext i32 %t.547 to i64, !dbg !13
  store i64 0, ptr %krn.count.549.slot, !dbg !13
  br label %count.head.550, !dbg !13
count.head.550:
  %t.553 = load i64, ptr %krn.count.549.slot, !dbg !13
  %t.554 = icmp slt i64 %t.553, 1, !dbg !13
  br i1 %t.554, label %count.body.551, label %count.end.552, !dbg !13
count.body.551:
  %t.555 = load i64, ptr %krn.count.549.slot, !dbg !13
  %t.556 = mul i64 %t.555, 128, !dbg !13
  %t.557 = add i64 %t.548, %t.556, !dbg !13
  %t.558 = icmp ult i64 %t.557, 64, !dbg !13
  %t.559 = select i1 %t.558, i64 %t.557, i64 63, !dbg !13
  %t.560 = urem i64 %t.559, 64, !dbg !13
  %t.561 = udiv i64 %t.559, 64, !dbg !13
  %t.562 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.555, !dbg !13
  %t.563 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.555, !dbg !13
  %t.564 = load float, ptr addrspace(5) %t.562, align 4, !dbg !13
  %t.565 = load i1, ptr addrspace(5) %t.563, align 1, !dbg !13
  %t.566 = mul i64 0, 64, !dbg !13
  %t.567 = add i64 %t.566, %t.560, !dbg !13
  %t.568 = getelementptr float, ptr addrspace(5) %krn.table.307.local, i64 %t.567, !dbg !13
  %t.569 = getelementptr i1, ptr addrspace(5) %krn.table.307.valid.local, i64 %t.567, !dbg !13
  %t.570 = load float, ptr addrspace(5) %t.568, align 4, !dbg !13
  %t.571 = load i1, ptr addrspace(5) %t.569, align 1, !dbg !13
  %t.572 = fcmp ogt float %t.564, %t.570, !dbg !13
  %t.573 = fcmp une float %t.564, %t.564, !dbg !13
  %t.574 = or i1 %t.572, %t.573, !dbg !13
  %t.575 = select i1 %t.574, float %t.564, float %t.570, !dbg !13
  %t.576 = and i1 %t.565, %t.571, !dbg !13
  %t.577 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.555, !dbg !13
  store float %t.575, ptr addrspace(5) %t.577, align 4, !dbg !13
  %t.578 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.555, !dbg !13
  store i1 %t.576, ptr addrspace(5) %t.578, align 1, !dbg !13
  %t.579 = load i64, ptr %krn.count.549.slot, !dbg !13
  %t.580 = add i64 %t.579, 1, !dbg !13
  store i64 %t.580, ptr %krn.count.549.slot, !dbg !13
  br label %count.head.550, !dbg !10
count.end.552:
  %t.581 = load i64, ptr %krn.count.77.slot, !dbg !13
  %t.582 = add i64 %t.581, 64, !dbg !13
  store i64 %t.582, ptr %krn.count.77.slot, !dbg !13
  br label %for.head.78, !dbg !13
for.end.80:
  %t.583 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.584 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.585 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.586 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.587 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.588 = mul i32 %t.584, %t.586, !dbg !14
  %t.589 = mul i32 %t.585, %t.586, !dbg !14
  %t.590 = mul i32 %t.589, %t.587, !dbg !14
  %t.591 = add i32 %t.583, %t.588, !dbg !14
  %t.592 = add i32 %t.591, %t.590, !dbg !14
  %t.593 = zext i32 %t.592 to i64, !dbg !14
  store i64 0, ptr %krn.count.594.slot, !dbg !14
  br label %count.head.595, !dbg !14
count.head.595:
  %t.598 = load i64, ptr %krn.count.594.slot, !dbg !14
  %t.599 = icmp slt i64 %t.598, 1, !dbg !14
  br i1 %t.599, label %count.body.596, label %count.end.597, !dbg !14
count.body.596:
  %t.600 = load i64, ptr %krn.count.594.slot, !dbg !14
  %t.601 = mul i64 %t.600, 128, !dbg !14
  %t.602 = add i64 %t.593, %t.601, !dbg !14
  %t.603 = icmp ult i64 %t.602, 64, !dbg !14
  %t.604 = select i1 %t.603, i64 %t.602, i64 63, !dbg !14
  %t.605 = urem i64 %t.604, 64, !dbg !14
  %t.606 = udiv i64 %t.604, 64, !dbg !14
  %t.607 = getelementptr float, ptr addrspace(5) %total.local, i64 %t.600, !dbg !14
  %t.608 = getelementptr i1, ptr addrspace(5) %total.valid.local, i64 %t.600, !dbg !14
  %t.609 = load float, ptr addrspace(5) %t.607, align 4, !dbg !14
  %t.610 = load i1, ptr addrspace(5) %t.608, align 1, !dbg !14
  %t.611 = load i32, ptr %b.slot, !dbg !14
  %t.612 = zext i32 %t.611 to i64, !dbg !14
  %t.613 = icmp ult i64 %t.612, %peak_n0, !dbg !14
  %t.614 = add i64 0, %t.606, !dbg !14
  %t.615 = icmp ult i64 %t.614, %peak_n1, !dbg !14
  %t.616 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %t.617 = zext i32 %t.616 to i64, !dbg !14
  %t.618 = mul i64 %t.617, 64, !dbg !14
  %t.619 = add i64 %t.618, %t.605, !dbg !14
  %t.620 = icmp ult i64 %t.619, %peak_n2, !dbg !14
  %t.621 = and i1 %t.610, %t.603, !dbg !14
  %t.622 = and i1 %t.621, %t.613, !dbg !14
  %t.623 = and i1 %t.622, %t.615, !dbg !14
  %t.624 = and i1 %t.623, %t.620, !dbg !14
  br i1 %t.624, label %guard.taken.625, label %guard.skip.626, !dbg !14
guard.taken.625:
  %t.629 = load i1, ptr %krn.failed.slot, !dbg !14
  %t.630 = load i1, ptr %krn.masked.slot, !dbg !14
  %t.631 = or i1 %t.629, %t.630, !dbg !14
  br i1 %t.631, label %suppressed.628, label %unfailed.627, !dbg !14
unfailed.627:
  %t.632 = mul i64 %t.612, %peak_s0, !dbg !14
  %t.633 = add i64 %peak_off, %t.632, !dbg !14
  %t.634 = mul i64 %t.614, %peak_s1, !dbg !14
  %t.635 = add i64 %t.633, %t.634, !dbg !14
  %t.636 = mul i64 %t.619, %peak_s2, !dbg !14
  %t.637 = add i64 %t.635, %t.636, !dbg !14
  %t.638 = getelementptr float, ptr addrspace(1) %peak, i64 %t.637, !dbg !14
  store float %t.609, ptr addrspace(1) %t.638, align 4, !dbg !14
  br label %suppressed.628, !dbg !14
suppressed.628:
  br label %guard.skip.626, !dbg !14
guard.skip.626:
  %t.639 = load i64, ptr %krn.count.594.slot, !dbg !14
  %t.640 = add i64 %t.639, 1, !dbg !14
  store i64 %t.640, ptr %krn.count.594.slot, !dbg !14
  br label %count.head.595, !dbg !10
count.end.597:
  br label %return, !dbg !6
return:
  %t.643 = load i1, ptr %krn.failed.slot, !dbg !6
  br i1 %t.643, label %report.641, label %done.642, !dbg !6
report.641:
  %t.644 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !6
  %t.645 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !6
  %t.646 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !6
  %t.647 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !6
  %t.648 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !6
  %t.649 = mul i32 %t.645, %t.647, !dbg !6
  %t.650 = mul i32 %t.646, %t.647, !dbg !6
  %t.651 = mul i32 %t.650, %t.648, !dbg !6
  %t.652 = add i32 %t.644, %t.649, !dbg !6
  %t.653 = add i32 %t.652, %t.651, !dbg !6
  %t.654 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !6
  %t.655 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !6
  %t.656 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !6
  %t.657 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !6
  %t.658 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !6
  %t.659 = mul i32 %t.655, %t.657, !dbg !6
  %t.660 = mul i32 %t.656, %t.657, !dbg !6
  %t.661 = mul i32 %t.660, %t.658, !dbg !6
  %t.662 = add i32 %t.654, %t.659, !dbg !6
  %t.663 = add i32 %t.662, %t.661, !dbg !6
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.653, i32 %t.663), !dbg !6
  br label %done.642, !dbg !6
done.642:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!15}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib/tensor_scan.py", directory: "/tmp/krn-adhoc/krn/krn.py/src/krn/lib")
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
!15 = !{ptr @peak_middle, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
