; krn 0.0.1, kernel softmax_rows-0d48492f, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
@krn.stage.783 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.783.valid = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1536 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1536.valid = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1585 = internal addrspace(3) global [64 x i8] undef, align 16
@krn.stage.1585.valid = internal addrspace(3) global [64 x i8] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.y()
declare float @__nv_expf(float)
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

define ptx_kernel void @softmax_rows(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %y, i64 %y_n0, i64 %y_n1, i64 %y_s0, i64 %y_s1, i64 %y_off, ptr addrspace(1) %krn.err) !dbg !5 {
krn.entry:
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
  %krn.tile.axis.136.slot = alloca i64, !dbg !6
  %krn.tile.axis.143.slot = alloca i64, !dbg !6
  %krn.lane.acc.163.slot = alloca i32, !dbg !6
  %krn.count.297.slot = alloca i64, !dbg !6
  %m_new.box0.low.slot = alloca i64, !dbg !6
  %m_new.box0.high.slot = alloca i64, !dbg !6
  %m_new.box1.low.slot = alloca i64, !dbg !6
  %m_new.box1.high.slot = alloca i64, !dbg !6
  %krn.tile.axis.368.slot = alloca i64, !dbg !6
  %krn.tile.axis.375.slot = alloca i64, !dbg !6
  %krn.lane.acc.395.slot = alloca float, !dbg !6
  %krn.lane.acc.570.slot = alloca i32, !dbg !6
  %krn.count.695.slot = alloca i64, !dbg !6
  %krn.count.795.slot = alloca i64, !dbg !6
  %krn.tile.axis.833.slot = alloca i64, !dbg !6
  %krn.tile.axis.840.slot = alloca i64, !dbg !6
  %krn.lane.acc.860.slot = alloca float, !dbg !6
  %krn.lane.acc.1155.slot = alloca i32, !dbg !6
  %krn.count.1449.slot = alloca i64, !dbg !6
  %krn.count.1506.slot = alloca i64, !dbg !6
  %cs_start_2.slot = alloca i64, !dbg !6
  %krn.count.1529.slot = alloca i64, !dbg !6
  %krn.count.1548.slot = alloca i64, !dbg !6
  %krn.count.1597.slot = alloca i64, !dbg !6
  %krn.count.1645.slot = alloca i64, !dbg !6
  %m.slot = alloca [1 x float], !dbg !6
  %m.valid.slot = alloca [1 x i1], !dbg !6
  %s.slot = alloca [1 x float], !dbg !6
  %s.valid.slot = alloca [1 x i1], !dbg !6
  %v.slot = alloca [32 x float], !dbg !6
  %v.valid.slot = alloca [32 x i1], !dbg !6
  %krn.table.135.slot = alloca [4 x i32], !dbg !6
  %krn.table.135.valid.slot = alloca [4 x i1], !dbg !6
  %m_new.slot = alloca [1 x float], !dbg !6
  %m_new.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.367.slot = alloca [4 x float], !dbg !6
  %krn.table.367.valid.slot = alloca [4 x i1], !dbg !6
  %krn.table.832.slot = alloca [4 x float], !dbg !6
  %krn.table.832.valid.slot = alloca [4 x i1], !dbg !6
  %m.local = addrspacecast ptr %m.slot to ptr addrspace(5), !dbg !6
  %m.valid.local = addrspacecast ptr %m.valid.slot to ptr addrspace(5), !dbg !6
  %s.local = addrspacecast ptr %s.slot to ptr addrspace(5), !dbg !6
  %s.valid.local = addrspacecast ptr %s.valid.slot to ptr addrspace(5), !dbg !6
  %v.local = addrspacecast ptr %v.slot to ptr addrspace(5), !dbg !6
  %v.valid.local = addrspacecast ptr %v.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.135.local = addrspacecast ptr %krn.table.135.slot to ptr addrspace(5), !dbg !6
  %krn.table.135.valid.local = addrspacecast ptr %krn.table.135.valid.slot to ptr addrspace(5), !dbg !6
  %m_new.local = addrspacecast ptr %m_new.slot to ptr addrspace(5), !dbg !6
  %m_new.valid.local = addrspacecast ptr %m_new.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.367.local = addrspacecast ptr %krn.table.367.slot to ptr addrspace(5), !dbg !6
  %krn.table.367.valid.local = addrspacecast ptr %krn.table.367.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.832.local = addrspacecast ptr %krn.table.832.slot to ptr addrspace(5), !dbg !6
  %krn.table.832.valid.local = addrspacecast ptr %krn.table.832.valid.slot to ptr addrspace(5), !dbg !6
  store i1 false, ptr %krn.failed.slot, !dbg !6
  store i1 false, ptr %krn.masked.slot, !dbg !6
  store i64 0, ptr %m.box0.low.slot, !dbg !7
  store i64 4, ptr %m.box0.high.slot, !dbg !7
  store i64 0, ptr %m.box1.low.slot, !dbg !7
  store i64 1, ptr %m.box1.high.slot, !dbg !7
  %t.1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !7
  %t.2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !7
  %t.3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !7
  %t.4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !7
  %t.5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !7
  %t.6 = mul i32 %t.2, %t.4, !dbg !7
  %t.7 = mul i32 %t.3, %t.4, !dbg !7
  %t.8 = mul i32 %t.7, %t.5, !dbg !7
  %t.9 = add i32 %t.1, %t.6, !dbg !7
  %t.10 = add i32 %t.9, %t.8, !dbg !7
  %t.11 = zext i32 %t.10 to i64, !dbg !7
  store i64 0, ptr %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !7
count.head.13:
  %t.16 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.17 = icmp slt i64 %t.16, 1, !dbg !7
  br i1 %t.17, label %count.body.14, label %count.end.15, !dbg !7
count.body.14:
  %t.18 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.19 = mul i64 %t.18, 128, !dbg !7
  %t.20 = add i64 %t.11, %t.19, !dbg !7
  %t.21 = icmp ult i64 %t.20, 4, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 3, !dbg !7
  %t.23 = urem i64 %t.22, 1, !dbg !7
  %t.24 = udiv i64 %t.22, 1, !dbg !7
  %t.25 = fadd float 0x0000000000000000, 0xFFF0000000000000, !dbg !7
  %t.26 = getelementptr float, ptr addrspace(5) %m.local, i64 %t.18, !dbg !7
  store float %t.25, ptr addrspace(5) %t.26, align 4, !dbg !7
  %t.27 = getelementptr i1, ptr addrspace(5) %m.valid.local, i64 %t.18, !dbg !7
  store i1 true, ptr addrspace(5) %t.27, align 1, !dbg !7
  %t.28 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.29 = add i64 %t.28, 1, !dbg !7
  store i64 %t.29, ptr %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !8
count.end.15:
  store i64 0, ptr %s.box0.low.slot, !dbg !9
  store i64 4, ptr %s.box0.high.slot, !dbg !9
  store i64 0, ptr %s.box1.low.slot, !dbg !9
  store i64 1, ptr %s.box1.high.slot, !dbg !9
  %t.30 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !9
  %t.31 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !9
  %t.32 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !9
  %t.33 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !9
  %t.34 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !9
  %t.35 = mul i32 %t.31, %t.33, !dbg !9
  %t.36 = mul i32 %t.32, %t.33, !dbg !9
  %t.37 = mul i32 %t.36, %t.34, !dbg !9
  %t.38 = add i32 %t.30, %t.35, !dbg !9
  %t.39 = add i32 %t.38, %t.37, !dbg !9
  %t.40 = zext i32 %t.39 to i64, !dbg !9
  store i64 0, ptr %krn.count.41.slot, !dbg !9
  br label %count.head.42, !dbg !9
count.head.42:
  %t.45 = load i64, ptr %krn.count.41.slot, !dbg !9
  %t.46 = icmp slt i64 %t.45, 1, !dbg !9
  br i1 %t.46, label %count.body.43, label %count.end.44, !dbg !9
count.body.43:
  %t.47 = load i64, ptr %krn.count.41.slot, !dbg !9
  %t.48 = mul i64 %t.47, 128, !dbg !9
  %t.49 = add i64 %t.40, %t.48, !dbg !9
  %t.50 = icmp ult i64 %t.49, 4, !dbg !9
  %t.51 = select i1 %t.50, i64 %t.49, i64 3, !dbg !9
  %t.52 = urem i64 %t.51, 1, !dbg !9
  %t.53 = udiv i64 %t.51, 1, !dbg !9
  %t.54 = getelementptr float, ptr addrspace(5) %s.local, i64 %t.47, !dbg !9
  store float 0x0000000000000000, ptr addrspace(5) %t.54, align 4, !dbg !9
  %t.55 = getelementptr i1, ptr addrspace(5) %s.valid.local, i64 %t.47, !dbg !9
  store i1 true, ptr addrspace(5) %t.55, align 1, !dbg !9
  %t.56 = load i64, ptr %krn.count.41.slot, !dbg !9
  %t.57 = add i64 %t.56, 1, !dbg !9
  store i64 %t.57, ptr %krn.count.41.slot, !dbg !9
  br label %count.head.42, !dbg !8
count.end.44:
  store i64 0, ptr %krn.count.58.slot, !dbg !10
  br label %for.head.59, !dbg !10
for.head.59:
  %t.62 = load i64, ptr %krn.count.58.slot, !dbg !10
  %t.63 = icmp slt i64 %t.62, %x_n1, !dbg !10
  br i1 %t.63, label %for.body.60, label %for.end.61, !dbg !10
for.body.60:
  %t.64 = load i64, ptr %krn.count.58.slot, !dbg !10
  store i64 %t.64, ptr %cs_start.slot, !dbg !10
  %t.65 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !11
  %t.66 = zext i32 %t.65 to i64, !dbg !11
  %t.67 = mul i64 %t.66, 4, !dbg !11
  %t.68 = icmp slt i64 %t.67, 0, !dbg !11
  %t.69 = sub i64 0, %t.67, !dbg !11
  %t.70 = select i1 %t.68, i64 %t.69, i64 0, !dbg !11
  %t.71 = sub i64 %x_n0, %t.67, !dbg !11
  %t.72 = icmp slt i64 4, %t.71, !dbg !11
  %t.73 = select i1 %t.72, i64 4, i64 %t.71, !dbg !11
  %t.74 = load i64, ptr %cs_start.slot, !dbg !11
  %t.75 = icmp slt i64 %t.74, 0, !dbg !11
  %t.76 = sub i64 0, %t.74, !dbg !11
  %t.77 = select i1 %t.75, i64 %t.76, i64 0, !dbg !11
  %t.78 = sub i64 %x_n1, %t.74, !dbg !11
  %t.79 = icmp slt i64 1024, %t.78, !dbg !11
  %t.80 = select i1 %t.79, i64 1024, i64 %t.78, !dbg !11
  store i64 %t.70, ptr %v.box0.low.slot, !dbg !11
  store i64 %t.73, ptr %v.box0.high.slot, !dbg !11
  store i64 %t.77, ptr %v.box1.low.slot, !dbg !11
  store i64 %t.80, ptr %v.box1.high.slot, !dbg !11
  %t.81 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !11
  %t.82 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !11
  %t.83 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !11
  %t.84 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !11
  %t.85 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !11
  %t.86 = mul i32 %t.82, %t.84, !dbg !11
  %t.87 = mul i32 %t.83, %t.84, !dbg !11
  %t.88 = mul i32 %t.87, %t.85, !dbg !11
  %t.89 = add i32 %t.81, %t.86, !dbg !11
  %t.90 = add i32 %t.89, %t.88, !dbg !11
  %t.91 = zext i32 %t.90 to i64, !dbg !11
  store i64 0, ptr %krn.count.92.slot, !dbg !11
  br label %count.head.93, !dbg !11
count.head.93:
  %t.96 = load i64, ptr %krn.count.92.slot, !dbg !11
  %t.97 = icmp slt i64 %t.96, 32, !dbg !11
  br i1 %t.97, label %count.body.94, label %count.end.95, !dbg !11
count.body.94:
  %t.98 = load i64, ptr %krn.count.92.slot, !dbg !11
  %t.99 = mul i64 %t.98, 128, !dbg !11
  %t.100 = add i64 %t.91, %t.99, !dbg !11
  %t.101 = icmp ult i64 %t.100, 4096, !dbg !11
  %t.102 = select i1 %t.101, i64 %t.100, i64 4095, !dbg !11
  %t.103 = urem i64 %t.102, 1024, !dbg !11
  %t.104 = udiv i64 %t.102, 1024, !dbg !11
  %t.105 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !11
  %t.106 = zext i32 %t.105 to i64, !dbg !11
  %t.107 = mul i64 %t.106, 4, !dbg !11
  %t.108 = add i64 %t.107, %t.104, !dbg !11
  %t.109 = icmp ult i64 %t.108, %x_n0, !dbg !11
  %t.110 = load i64, ptr %cs_start.slot, !dbg !11
  %t.111 = add i64 %t.110, %t.103, !dbg !11
  %t.112 = icmp ult i64 %t.111, %x_n1, !dbg !11
  %t.113 = and i1 %t.109, %t.112, !dbg !11
  %t.117 = load i1, ptr %krn.failed.slot, !dbg !11
  %t.118 = load i1, ptr %krn.masked.slot, !dbg !11
  %t.119 = or i1 %t.117, %t.118, !dbg !11
  br i1 %t.119, label %suppressed.115, label %unfailed.114, !dbg !11
unfailed.114:
  br i1 %t.113, label %tile.load.120, label %tile.miss.121, !dbg !11
tile.load.120:
  %t.123 = mul i64 %t.108, %x_s0, !dbg !11
  %t.124 = add i64 %x_off, %t.123, !dbg !11
  %t.125 = mul i64 %t.111, %x_s1, !dbg !11
  %t.126 = add i64 %t.124, %t.125, !dbg !11
  %t.127 = getelementptr float, ptr addrspace(1) %x, i64 %t.126, !dbg !11
  %t.128 = load float, ptr addrspace(1) %t.127, align 4, !dbg !11
  br label %tile.end.122, !dbg !11
tile.miss.121:
  br label %tile.end.122, !dbg !11
tile.end.122:
  %t.129 = phi float [ %t.128, %tile.load.120 ], [ 0x0000000000000000, %tile.miss.121 ], !dbg !11
  br label %joined.116, !dbg !11
suppressed.115:
  br label %joined.116, !dbg !11
joined.116:
  %t.130 = phi float [ %t.129, %tile.end.122 ], [ 0x0000000000000000, %suppressed.115 ], !dbg !11
  %t.131 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.98, !dbg !11
  store float %t.130, ptr addrspace(5) %t.131, align 4, !dbg !11
  %t.132 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.98, !dbg !11
  store i1 %t.113, ptr addrspace(5) %t.132, align 1, !dbg !11
  %t.133 = load i64, ptr %krn.count.92.slot, !dbg !11
  %t.134 = add i64 %t.133, 1, !dbg !11
  store i64 %t.134, ptr %krn.count.92.slot, !dbg !11
  br label %count.head.93, !dbg !8
count.end.95:
  store i64 0, ptr %krn.tile.axis.136.slot, !dbg !12
  br label %tile.head.137, !dbg !12
tile.head.137:
  %t.140 = load i64, ptr %krn.tile.axis.136.slot, !dbg !12
  %t.141 = icmp slt i64 %t.140, 4, !dbg !12
  br i1 %t.141, label %tile.body.138, label %tile.end.139, !dbg !12
tile.body.138:
  %t.142 = load i64, ptr %krn.tile.axis.136.slot, !dbg !12
  store i64 0, ptr %krn.tile.axis.143.slot, !dbg !12
  br label %tile.head.144, !dbg !12
tile.head.144:
  %t.147 = load i64, ptr %krn.tile.axis.143.slot, !dbg !12
  %t.148 = icmp slt i64 %t.147, 1, !dbg !12
  br i1 %t.148, label %tile.body.145, label %tile.end.146, !dbg !12
tile.body.145:
  %t.149 = load i64, ptr %krn.tile.axis.143.slot, !dbg !12
  %t.150 = mul i64 %t.142, 8, !dbg !12
  %t.151 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.152 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.153 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.154 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.155 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.156 = mul i32 %t.152, %t.154, !dbg !12
  %t.157 = mul i32 %t.153, %t.154, !dbg !12
  %t.158 = mul i32 %t.157, %t.155, !dbg !12
  %t.159 = add i32 %t.151, %t.156, !dbg !12
  %t.160 = add i32 %t.159, %t.158, !dbg !12
  %t.161 = zext i32 %t.160 to i64, !dbg !12
  %t.162 = trunc i64 %t.161 to i32, !dbg !12
  store i32 0, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.164 = add i64 %t.150, 0, !dbg !12
  %t.165 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.164, !dbg !12
  %t.166 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.164, !dbg !12
  %t.167 = load float, ptr addrspace(5) %t.165, align 4, !dbg !12
  %t.168 = load i1, ptr addrspace(5) %t.166, align 1, !dbg !12
  %t.169 = zext i1 %t.168 to i32, !dbg !12
  %t.170 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.171 = add i32 %t.170, %t.169, !dbg !12
  store i32 %t.171, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.172 = add i64 %t.161, 128, !dbg !12
  %t.173 = add i64 %t.150, 1, !dbg !12
  %t.174 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.173, !dbg !12
  %t.175 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.173, !dbg !12
  %t.176 = load float, ptr addrspace(5) %t.174, align 4, !dbg !12
  %t.177 = load i1, ptr addrspace(5) %t.175, align 1, !dbg !12
  %t.178 = zext i1 %t.177 to i32, !dbg !12
  %t.179 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.180 = add i32 %t.179, %t.178, !dbg !12
  store i32 %t.180, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.181 = add i64 %t.161, 256, !dbg !12
  %t.182 = add i64 %t.150, 2, !dbg !12
  %t.183 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.182, !dbg !12
  %t.184 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.182, !dbg !12
  %t.185 = load float, ptr addrspace(5) %t.183, align 4, !dbg !12
  %t.186 = load i1, ptr addrspace(5) %t.184, align 1, !dbg !12
  %t.187 = zext i1 %t.186 to i32, !dbg !12
  %t.188 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.189 = add i32 %t.188, %t.187, !dbg !12
  store i32 %t.189, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.190 = add i64 %t.161, 384, !dbg !12
  %t.191 = add i64 %t.150, 3, !dbg !12
  %t.192 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.191, !dbg !12
  %t.193 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.191, !dbg !12
  %t.194 = load float, ptr addrspace(5) %t.192, align 4, !dbg !12
  %t.195 = load i1, ptr addrspace(5) %t.193, align 1, !dbg !12
  %t.196 = zext i1 %t.195 to i32, !dbg !12
  %t.197 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.198 = add i32 %t.197, %t.196, !dbg !12
  store i32 %t.198, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.199 = add i64 %t.161, 512, !dbg !12
  %t.200 = add i64 %t.150, 4, !dbg !12
  %t.201 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.200, !dbg !12
  %t.202 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.200, !dbg !12
  %t.203 = load float, ptr addrspace(5) %t.201, align 4, !dbg !12
  %t.204 = load i1, ptr addrspace(5) %t.202, align 1, !dbg !12
  %t.205 = zext i1 %t.204 to i32, !dbg !12
  %t.206 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.207 = add i32 %t.206, %t.205, !dbg !12
  store i32 %t.207, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.208 = add i64 %t.161, 640, !dbg !12
  %t.209 = add i64 %t.150, 5, !dbg !12
  %t.210 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.209, !dbg !12
  %t.211 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.209, !dbg !12
  %t.212 = load float, ptr addrspace(5) %t.210, align 4, !dbg !12
  %t.213 = load i1, ptr addrspace(5) %t.211, align 1, !dbg !12
  %t.214 = zext i1 %t.213 to i32, !dbg !12
  %t.215 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.216 = add i32 %t.215, %t.214, !dbg !12
  store i32 %t.216, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.217 = add i64 %t.161, 768, !dbg !12
  %t.218 = add i64 %t.150, 6, !dbg !12
  %t.219 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.218, !dbg !12
  %t.220 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.218, !dbg !12
  %t.221 = load float, ptr addrspace(5) %t.219, align 4, !dbg !12
  %t.222 = load i1, ptr addrspace(5) %t.220, align 1, !dbg !12
  %t.223 = zext i1 %t.222 to i32, !dbg !12
  %t.224 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.225 = add i32 %t.224, %t.223, !dbg !12
  store i32 %t.225, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.226 = add i64 %t.161, 896, !dbg !12
  %t.227 = add i64 %t.150, 7, !dbg !12
  %t.228 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.227, !dbg !12
  %t.229 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.227, !dbg !12
  %t.230 = load float, ptr addrspace(5) %t.228, align 4, !dbg !12
  %t.231 = load i1, ptr addrspace(5) %t.229, align 1, !dbg !12
  %t.232 = zext i1 %t.231 to i32, !dbg !12
  %t.233 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.234 = add i32 %t.233, %t.232, !dbg !12
  store i32 %t.234, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.235 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.236 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.235, i32 16, i32 31), !dbg !12
  %t.237 = add i32 %t.235, %t.236, !dbg !12
  store i32 %t.237, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.238 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.239 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.238, i32 8, i32 31), !dbg !12
  %t.240 = add i32 %t.238, %t.239, !dbg !12
  store i32 %t.240, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.241 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.242 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.241, i32 4, i32 31), !dbg !12
  %t.243 = add i32 %t.241, %t.242, !dbg !12
  store i32 %t.243, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.244 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.245 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.244, i32 2, i32 31), !dbg !12
  %t.246 = add i32 %t.244, %t.245, !dbg !12
  store i32 %t.246, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.247 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.248 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.247, i32 1, i32 31), !dbg !12
  %t.249 = add i32 %t.247, %t.248, !dbg !12
  store i32 %t.249, ptr %krn.lane.acc.163.slot, !dbg !12
  %t.250 = lshr i32 %t.162, 5, !dbg !12
  %t.251 = and i32 %t.162, 31, !dbg !12
  %t.252 = icmp eq i32 %t.251, 0, !dbg !12
  br i1 %t.252, label %lane.lead.253, label %lane.merged.254, !dbg !12
lane.lead.253:
  %t.255 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.250, !dbg !12
  %t.256 = load i32, ptr %krn.lane.acc.163.slot, !dbg !12
  store i32 %t.256, ptr addrspace(3) %t.255, align 4, !dbg !12
  br label %lane.merged.254, !dbg !12
lane.merged.254:
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.257 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !12
  %t.258 = load i32, ptr addrspace(3) %t.257, align 4, !dbg !12
  %t.259 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !12
  %t.260 = load i32, ptr addrspace(3) %t.259, align 4, !dbg !12
  %t.261 = add i32 %t.258, %t.260, !dbg !12
  %t.262 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !12
  %t.263 = load i32, ptr addrspace(3) %t.262, align 4, !dbg !12
  %t.264 = add i32 %t.261, %t.263, !dbg !12
  %t.265 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !12
  %t.266 = load i32, ptr addrspace(3) %t.265, align 4, !dbg !12
  %t.267 = add i32 %t.264, %t.266, !dbg !12
  call void @llvm.nvvm.barrier0(), !dbg !12
  %t.268 = load i64, ptr %v.box0.low.slot, !dbg !12
  %t.269 = load i64, ptr %v.box0.high.slot, !dbg !12
  %t.270 = load i64, ptr %v.box1.low.slot, !dbg !12
  %t.271 = load i64, ptr %v.box1.high.slot, !dbg !12
  %t.272 = icmp sle i64 %t.268, %t.142, !dbg !12
  %t.273 = icmp slt i64 %t.142, %t.269, !dbg !12
  %t.274 = and i1 %t.272, %t.273, !dbg !12
  %t.275 = mul i64 %t.142, 1, !dbg !12
  %t.276 = add i64 %t.275, %t.149, !dbg !12
  %t.277 = getelementptr i32, ptr addrspace(5) %krn.table.135.local, i64 %t.276, !dbg !12
  store i32 %t.267, ptr addrspace(5) %t.277, align 4, !dbg !12
  %t.278 = getelementptr i1, ptr addrspace(5) %krn.table.135.valid.local, i64 %t.276, !dbg !12
  store i1 %t.274, ptr addrspace(5) %t.278, align 1, !dbg !12
  %t.279 = load i64, ptr %krn.tile.axis.143.slot, !dbg !12
  %t.280 = add i64 %t.279, 1, !dbg !12
  store i64 %t.280, ptr %krn.tile.axis.143.slot, !dbg !12
  br label %tile.head.144, !dbg !8
tile.end.146:
  %t.281 = load i64, ptr %krn.tile.axis.136.slot, !dbg !12
  %t.282 = add i64 %t.281, 1, !dbg !12
  store i64 %t.282, ptr %krn.tile.axis.136.slot, !dbg !12
  br label %tile.head.137, !dbg !8
tile.end.139:
  %t.283 = load i1, ptr %krn.failed.slot, !dbg !12
  %t.284 = load i1, ptr %krn.masked.slot, !dbg !12
  %t.285 = or i1 %t.283, %t.284, !dbg !12
  %t.286 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.287 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.288 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.289 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.290 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.291 = mul i32 %t.287, %t.289, !dbg !12
  %t.292 = mul i32 %t.288, %t.289, !dbg !12
  %t.293 = mul i32 %t.292, %t.290, !dbg !12
  %t.294 = add i32 %t.286, %t.291, !dbg !12
  %t.295 = add i32 %t.294, %t.293, !dbg !12
  %t.296 = zext i32 %t.295 to i64, !dbg !12
  store i64 0, ptr %krn.count.297.slot, !dbg !12
  br label %count.head.298, !dbg !12
count.head.298:
  %t.301 = load i64, ptr %krn.count.297.slot, !dbg !12
  %t.302 = icmp slt i64 %t.301, 1, !dbg !12
  br i1 %t.302, label %count.body.299, label %count.end.300, !dbg !12
count.body.299:
  %t.303 = load i64, ptr %krn.count.297.slot, !dbg !12
  %t.304 = mul i64 %t.303, 128, !dbg !12
  %t.305 = add i64 %t.296, %t.304, !dbg !12
  %t.306 = icmp ult i64 %t.305, 4, !dbg !12
  %t.307 = select i1 %t.306, i64 %t.305, i64 3, !dbg !12
  %t.308 = urem i64 %t.307, 1, !dbg !12
  %t.309 = udiv i64 %t.307, 1, !dbg !12
  %t.310 = mul i64 %t.309, 1, !dbg !12
  %t.311 = add i64 %t.310, 0, !dbg !12
  %t.312 = getelementptr i32, ptr addrspace(5) %krn.table.135.local, i64 %t.311, !dbg !12
  %t.313 = getelementptr i1, ptr addrspace(5) %krn.table.135.valid.local, i64 %t.311, !dbg !12
  %t.314 = load i32, ptr addrspace(5) %t.312, align 4, !dbg !12
  %t.315 = load i1, ptr addrspace(5) %t.313, align 1, !dbg !12
  %t.316 = icmp eq i32 %t.314, 0, !dbg !12
  %t.317 = xor i1 %t.285, true, !dbg !12
  %t.320 = and i1 %t.315, %t.306, !dbg !12
  %t.321 = and i1 %t.320, %t.316, !dbg !12
  %t.322 = and i1 %t.321, %t.317, !dbg !12
  br i1 %t.322, label %raise.element.318, label %raise.skip.319, !dbg !12
raise.element.318:
  store %krn.record zeroinitializer, ptr %krn.record.slot, !dbg !12
  %t.323 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 4, !dbg !12
  store i16 9, ptr %t.323, !dbg !12
  %t.324 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 5, !dbg !12
  store i16 0, ptr %t.324, !dbg !12
  %t.325 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 2, !dbg !12
  store i8 1, ptr %t.325, !dbg !12
  %t.326 = getelementptr inbounds %krn.record, ptr %krn.record.slot, i32 0, i32 11, !dbg !12
  store i64 -1, ptr %t.326, !dbg !12
  %t.327 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !12
  %t.328 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !12
  %t.329 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !12
  %t.330 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !12
  %t.331 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !12
  %t.332 = mul i32 %t.328, %t.330, !dbg !12
  %t.333 = mul i32 %t.329, %t.330, !dbg !12
  %t.334 = mul i32 %t.333, %t.331, !dbg !12
  %t.335 = add i32 %t.327, %t.332, !dbg !12
  %t.336 = add i32 %t.335, %t.334, !dbg !12
  %t.337 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.338 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.339 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.340 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.341 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.342 = mul i32 %t.338, %t.340, !dbg !12
  %t.343 = mul i32 %t.339, %t.340, !dbg !12
  %t.344 = mul i32 %t.343, %t.341, !dbg !12
  %t.345 = add i32 %t.337, %t.342, !dbg !12
  %t.346 = add i32 %t.345, %t.344, !dbg !12
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.336, i32 %t.346), !dbg !12
  store i1 true, ptr %krn.masked.slot, !dbg !12
  br label %raise.skip.319, !dbg !12
raise.skip.319:
  %t.347 = load i64, ptr %krn.count.297.slot, !dbg !12
  %t.348 = add i64 %t.347, 1, !dbg !12
  store i64 %t.348, ptr %krn.count.297.slot, !dbg !12
  br label %count.head.298, !dbg !8
count.end.300:
  %t.349 = load i64, ptr %m.box0.low.slot, !dbg !13
  %t.350 = load i64, ptr %m.box0.high.slot, !dbg !13
  %t.351 = load i64, ptr %m.box1.low.slot, !dbg !13
  %t.352 = load i64, ptr %m.box1.high.slot, !dbg !13
  %t.353 = load i64, ptr %v.box0.low.slot, !dbg !13
  %t.354 = load i64, ptr %v.box0.high.slot, !dbg !13
  %t.355 = load i64, ptr %v.box1.low.slot, !dbg !13
  %t.356 = load i64, ptr %v.box1.high.slot, !dbg !13
  %t.357 = icmp slt i64 %t.355, %t.356, !dbg !13
  %t.358 = select i1 %t.357, i64 1, i64 0, !dbg !13
  %t.359 = icmp sgt i64 %t.349, %t.353, !dbg !13
  %t.360 = select i1 %t.359, i64 %t.349, i64 %t.353, !dbg !13
  %t.361 = icmp slt i64 %t.354, %t.350, !dbg !13
  %t.362 = select i1 %t.361, i64 %t.354, i64 %t.350, !dbg !13
  %t.363 = icmp sgt i64 %t.351, 0, !dbg !13
  %t.364 = select i1 %t.363, i64 %t.351, i64 0, !dbg !13
  %t.365 = icmp slt i64 %t.358, %t.352, !dbg !13
  %t.366 = select i1 %t.365, i64 %t.358, i64 %t.352, !dbg !13
  store i64 %t.360, ptr %m_new.box0.low.slot, !dbg !13
  store i64 %t.362, ptr %m_new.box0.high.slot, !dbg !13
  store i64 %t.364, ptr %m_new.box1.low.slot, !dbg !13
  store i64 %t.366, ptr %m_new.box1.high.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.368.slot, !dbg !13
  br label %tile.head.369, !dbg !13
tile.head.369:
  %t.372 = load i64, ptr %krn.tile.axis.368.slot, !dbg !13
  %t.373 = icmp slt i64 %t.372, 4, !dbg !13
  br i1 %t.373, label %tile.body.370, label %tile.end.371, !dbg !13
tile.body.370:
  %t.374 = load i64, ptr %krn.tile.axis.368.slot, !dbg !13
  store i64 0, ptr %krn.tile.axis.375.slot, !dbg !13
  br label %tile.head.376, !dbg !13
tile.head.376:
  %t.379 = load i64, ptr %krn.tile.axis.375.slot, !dbg !13
  %t.380 = icmp slt i64 %t.379, 1, !dbg !13
  br i1 %t.380, label %tile.body.377, label %tile.end.378, !dbg !13
tile.body.377:
  %t.381 = load i64, ptr %krn.tile.axis.375.slot, !dbg !13
  %t.382 = mul i64 %t.374, 8, !dbg !13
  %t.383 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.384 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.385 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.386 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.387 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.388 = mul i32 %t.384, %t.386, !dbg !13
  %t.389 = mul i32 %t.385, %t.386, !dbg !13
  %t.390 = mul i32 %t.389, %t.387, !dbg !13
  %t.391 = add i32 %t.383, %t.388, !dbg !13
  %t.392 = add i32 %t.391, %t.390, !dbg !13
  %t.393 = zext i32 %t.392 to i64, !dbg !13
  %t.394 = trunc i64 %t.393 to i32, !dbg !13
  store float 0xFFF0000000000000, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.396 = add i64 %t.382, 0, !dbg !13
  %t.397 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.396, !dbg !13
  %t.398 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.396, !dbg !13
  %t.399 = load float, ptr addrspace(5) %t.397, align 4, !dbg !13
  %t.400 = load i1, ptr addrspace(5) %t.398, align 1, !dbg !13
  %t.401 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.402 = fcmp ogt float %t.401, %t.399, !dbg !13
  %t.403 = fcmp uno float %t.401, %t.401, !dbg !13
  %t.404 = or i1 %t.402, %t.403, !dbg !13
  %t.405 = select i1 %t.404, float %t.401, float %t.399, !dbg !13
  %t.406 = select i1 %t.400, float %t.405, float %t.401, !dbg !13
  store float %t.406, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.407 = add i64 %t.393, 128, !dbg !13
  %t.408 = add i64 %t.382, 1, !dbg !13
  %t.409 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.408, !dbg !13
  %t.410 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.408, !dbg !13
  %t.411 = load float, ptr addrspace(5) %t.409, align 4, !dbg !13
  %t.412 = load i1, ptr addrspace(5) %t.410, align 1, !dbg !13
  %t.413 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.414 = fcmp ogt float %t.413, %t.411, !dbg !13
  %t.415 = fcmp uno float %t.413, %t.413, !dbg !13
  %t.416 = or i1 %t.414, %t.415, !dbg !13
  %t.417 = select i1 %t.416, float %t.413, float %t.411, !dbg !13
  %t.418 = select i1 %t.412, float %t.417, float %t.413, !dbg !13
  store float %t.418, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.419 = add i64 %t.393, 256, !dbg !13
  %t.420 = add i64 %t.382, 2, !dbg !13
  %t.421 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.420, !dbg !13
  %t.422 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.420, !dbg !13
  %t.423 = load float, ptr addrspace(5) %t.421, align 4, !dbg !13
  %t.424 = load i1, ptr addrspace(5) %t.422, align 1, !dbg !13
  %t.425 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.426 = fcmp ogt float %t.425, %t.423, !dbg !13
  %t.427 = fcmp uno float %t.425, %t.425, !dbg !13
  %t.428 = or i1 %t.426, %t.427, !dbg !13
  %t.429 = select i1 %t.428, float %t.425, float %t.423, !dbg !13
  %t.430 = select i1 %t.424, float %t.429, float %t.425, !dbg !13
  store float %t.430, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.431 = add i64 %t.393, 384, !dbg !13
  %t.432 = add i64 %t.382, 3, !dbg !13
  %t.433 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.432, !dbg !13
  %t.434 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.432, !dbg !13
  %t.435 = load float, ptr addrspace(5) %t.433, align 4, !dbg !13
  %t.436 = load i1, ptr addrspace(5) %t.434, align 1, !dbg !13
  %t.437 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.438 = fcmp ogt float %t.437, %t.435, !dbg !13
  %t.439 = fcmp uno float %t.437, %t.437, !dbg !13
  %t.440 = or i1 %t.438, %t.439, !dbg !13
  %t.441 = select i1 %t.440, float %t.437, float %t.435, !dbg !13
  %t.442 = select i1 %t.436, float %t.441, float %t.437, !dbg !13
  store float %t.442, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.443 = add i64 %t.393, 512, !dbg !13
  %t.444 = add i64 %t.382, 4, !dbg !13
  %t.445 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.444, !dbg !13
  %t.446 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.444, !dbg !13
  %t.447 = load float, ptr addrspace(5) %t.445, align 4, !dbg !13
  %t.448 = load i1, ptr addrspace(5) %t.446, align 1, !dbg !13
  %t.449 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.450 = fcmp ogt float %t.449, %t.447, !dbg !13
  %t.451 = fcmp uno float %t.449, %t.449, !dbg !13
  %t.452 = or i1 %t.450, %t.451, !dbg !13
  %t.453 = select i1 %t.452, float %t.449, float %t.447, !dbg !13
  %t.454 = select i1 %t.448, float %t.453, float %t.449, !dbg !13
  store float %t.454, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.455 = add i64 %t.393, 640, !dbg !13
  %t.456 = add i64 %t.382, 5, !dbg !13
  %t.457 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.456, !dbg !13
  %t.458 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.456, !dbg !13
  %t.459 = load float, ptr addrspace(5) %t.457, align 4, !dbg !13
  %t.460 = load i1, ptr addrspace(5) %t.458, align 1, !dbg !13
  %t.461 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.462 = fcmp ogt float %t.461, %t.459, !dbg !13
  %t.463 = fcmp uno float %t.461, %t.461, !dbg !13
  %t.464 = or i1 %t.462, %t.463, !dbg !13
  %t.465 = select i1 %t.464, float %t.461, float %t.459, !dbg !13
  %t.466 = select i1 %t.460, float %t.465, float %t.461, !dbg !13
  store float %t.466, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.467 = add i64 %t.393, 768, !dbg !13
  %t.468 = add i64 %t.382, 6, !dbg !13
  %t.469 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.468, !dbg !13
  %t.470 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.468, !dbg !13
  %t.471 = load float, ptr addrspace(5) %t.469, align 4, !dbg !13
  %t.472 = load i1, ptr addrspace(5) %t.470, align 1, !dbg !13
  %t.473 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.474 = fcmp ogt float %t.473, %t.471, !dbg !13
  %t.475 = fcmp uno float %t.473, %t.473, !dbg !13
  %t.476 = or i1 %t.474, %t.475, !dbg !13
  %t.477 = select i1 %t.476, float %t.473, float %t.471, !dbg !13
  %t.478 = select i1 %t.472, float %t.477, float %t.473, !dbg !13
  store float %t.478, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.479 = add i64 %t.393, 896, !dbg !13
  %t.480 = add i64 %t.382, 7, !dbg !13
  %t.481 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.480, !dbg !13
  %t.482 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.480, !dbg !13
  %t.483 = load float, ptr addrspace(5) %t.481, align 4, !dbg !13
  %t.484 = load i1, ptr addrspace(5) %t.482, align 1, !dbg !13
  %t.485 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.486 = fcmp ogt float %t.485, %t.483, !dbg !13
  %t.487 = fcmp uno float %t.485, %t.485, !dbg !13
  %t.488 = or i1 %t.486, %t.487, !dbg !13
  %t.489 = select i1 %t.488, float %t.485, float %t.483, !dbg !13
  %t.490 = select i1 %t.484, float %t.489, float %t.485, !dbg !13
  store float %t.490, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.491 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.492 = bitcast float %t.491 to i32, !dbg !13
  %t.493 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.492, i32 16, i32 31), !dbg !13
  %t.494 = bitcast i32 %t.493 to float, !dbg !13
  %t.495 = fcmp ogt float %t.491, %t.494, !dbg !13
  %t.496 = fcmp uno float %t.491, %t.491, !dbg !13
  %t.497 = or i1 %t.495, %t.496, !dbg !13
  %t.498 = select i1 %t.497, float %t.491, float %t.494, !dbg !13
  store float %t.498, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.499 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.500 = bitcast float %t.499 to i32, !dbg !13
  %t.501 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.500, i32 8, i32 31), !dbg !13
  %t.502 = bitcast i32 %t.501 to float, !dbg !13
  %t.503 = fcmp ogt float %t.499, %t.502, !dbg !13
  %t.504 = fcmp uno float %t.499, %t.499, !dbg !13
  %t.505 = or i1 %t.503, %t.504, !dbg !13
  %t.506 = select i1 %t.505, float %t.499, float %t.502, !dbg !13
  store float %t.506, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.507 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.508 = bitcast float %t.507 to i32, !dbg !13
  %t.509 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.508, i32 4, i32 31), !dbg !13
  %t.510 = bitcast i32 %t.509 to float, !dbg !13
  %t.511 = fcmp ogt float %t.507, %t.510, !dbg !13
  %t.512 = fcmp uno float %t.507, %t.507, !dbg !13
  %t.513 = or i1 %t.511, %t.512, !dbg !13
  %t.514 = select i1 %t.513, float %t.507, float %t.510, !dbg !13
  store float %t.514, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.515 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.516 = bitcast float %t.515 to i32, !dbg !13
  %t.517 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.516, i32 2, i32 31), !dbg !13
  %t.518 = bitcast i32 %t.517 to float, !dbg !13
  %t.519 = fcmp ogt float %t.515, %t.518, !dbg !13
  %t.520 = fcmp uno float %t.515, %t.515, !dbg !13
  %t.521 = or i1 %t.519, %t.520, !dbg !13
  %t.522 = select i1 %t.521, float %t.515, float %t.518, !dbg !13
  store float %t.522, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.523 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.524 = bitcast float %t.523 to i32, !dbg !13
  %t.525 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.524, i32 1, i32 31), !dbg !13
  %t.526 = bitcast i32 %t.525 to float, !dbg !13
  %t.527 = fcmp ogt float %t.523, %t.526, !dbg !13
  %t.528 = fcmp uno float %t.523, %t.523, !dbg !13
  %t.529 = or i1 %t.527, %t.528, !dbg !13
  %t.530 = select i1 %t.529, float %t.523, float %t.526, !dbg !13
  store float %t.530, ptr %krn.lane.acc.395.slot, !dbg !13
  %t.531 = lshr i32 %t.394, 5, !dbg !13
  %t.532 = and i32 %t.394, 31, !dbg !13
  %t.533 = icmp eq i32 %t.532, 0, !dbg !13
  br i1 %t.533, label %lane.lead.534, label %lane.merged.535, !dbg !13
lane.lead.534:
  %t.536 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.531, !dbg !13
  %t.537 = load float, ptr %krn.lane.acc.395.slot, !dbg !13
  store float %t.537, ptr addrspace(3) %t.536, align 4, !dbg !13
  br label %lane.merged.535, !dbg !13
lane.merged.535:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.538 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !13
  %t.539 = load float, ptr addrspace(3) %t.538, align 4, !dbg !13
  %t.540 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !13
  %t.541 = load float, ptr addrspace(3) %t.540, align 4, !dbg !13
  %t.542 = fcmp ogt float %t.539, %t.541, !dbg !13
  %t.543 = fcmp uno float %t.539, %t.539, !dbg !13
  %t.544 = or i1 %t.542, %t.543, !dbg !13
  %t.545 = select i1 %t.544, float %t.539, float %t.541, !dbg !13
  %t.546 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !13
  %t.547 = load float, ptr addrspace(3) %t.546, align 4, !dbg !13
  %t.548 = fcmp ogt float %t.545, %t.547, !dbg !13
  %t.549 = fcmp uno float %t.545, %t.545, !dbg !13
  %t.550 = or i1 %t.548, %t.549, !dbg !13
  %t.551 = select i1 %t.550, float %t.545, float %t.547, !dbg !13
  %t.552 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !13
  %t.553 = load float, ptr addrspace(3) %t.552, align 4, !dbg !13
  %t.554 = fcmp ogt float %t.551, %t.553, !dbg !13
  %t.555 = fcmp uno float %t.551, %t.551, !dbg !13
  %t.556 = or i1 %t.554, %t.555, !dbg !13
  %t.557 = select i1 %t.556, float %t.551, float %t.553, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.558 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.559 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.560 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.561 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.562 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.563 = mul i32 %t.559, %t.561, !dbg !13
  %t.564 = mul i32 %t.560, %t.561, !dbg !13
  %t.565 = mul i32 %t.564, %t.562, !dbg !13
  %t.566 = add i32 %t.558, %t.563, !dbg !13
  %t.567 = add i32 %t.566, %t.565, !dbg !13
  %t.568 = zext i32 %t.567 to i64, !dbg !13
  %t.569 = trunc i64 %t.568 to i32, !dbg !13
  store i32 0, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.571 = add i64 %t.382, 0, !dbg !13
  %t.572 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.571, !dbg !13
  %t.573 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.571, !dbg !13
  %t.574 = load float, ptr addrspace(5) %t.572, align 4, !dbg !13
  %t.575 = load i1, ptr addrspace(5) %t.573, align 1, !dbg !13
  %t.576 = zext i1 %t.575 to i32, !dbg !13
  %t.577 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.578 = add i32 %t.577, %t.576, !dbg !13
  store i32 %t.578, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.579 = add i64 %t.568, 128, !dbg !13
  %t.580 = add i64 %t.382, 1, !dbg !13
  %t.581 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.580, !dbg !13
  %t.582 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.580, !dbg !13
  %t.583 = load float, ptr addrspace(5) %t.581, align 4, !dbg !13
  %t.584 = load i1, ptr addrspace(5) %t.582, align 1, !dbg !13
  %t.585 = zext i1 %t.584 to i32, !dbg !13
  %t.586 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.587 = add i32 %t.586, %t.585, !dbg !13
  store i32 %t.587, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.588 = add i64 %t.568, 256, !dbg !13
  %t.589 = add i64 %t.382, 2, !dbg !13
  %t.590 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.589, !dbg !13
  %t.591 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.589, !dbg !13
  %t.592 = load float, ptr addrspace(5) %t.590, align 4, !dbg !13
  %t.593 = load i1, ptr addrspace(5) %t.591, align 1, !dbg !13
  %t.594 = zext i1 %t.593 to i32, !dbg !13
  %t.595 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.596 = add i32 %t.595, %t.594, !dbg !13
  store i32 %t.596, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.597 = add i64 %t.568, 384, !dbg !13
  %t.598 = add i64 %t.382, 3, !dbg !13
  %t.599 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.598, !dbg !13
  %t.600 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.598, !dbg !13
  %t.601 = load float, ptr addrspace(5) %t.599, align 4, !dbg !13
  %t.602 = load i1, ptr addrspace(5) %t.600, align 1, !dbg !13
  %t.603 = zext i1 %t.602 to i32, !dbg !13
  %t.604 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.605 = add i32 %t.604, %t.603, !dbg !13
  store i32 %t.605, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.606 = add i64 %t.568, 512, !dbg !13
  %t.607 = add i64 %t.382, 4, !dbg !13
  %t.608 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.607, !dbg !13
  %t.609 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.607, !dbg !13
  %t.610 = load float, ptr addrspace(5) %t.608, align 4, !dbg !13
  %t.611 = load i1, ptr addrspace(5) %t.609, align 1, !dbg !13
  %t.612 = zext i1 %t.611 to i32, !dbg !13
  %t.613 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.614 = add i32 %t.613, %t.612, !dbg !13
  store i32 %t.614, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.615 = add i64 %t.568, 640, !dbg !13
  %t.616 = add i64 %t.382, 5, !dbg !13
  %t.617 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.616, !dbg !13
  %t.618 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.616, !dbg !13
  %t.619 = load float, ptr addrspace(5) %t.617, align 4, !dbg !13
  %t.620 = load i1, ptr addrspace(5) %t.618, align 1, !dbg !13
  %t.621 = zext i1 %t.620 to i32, !dbg !13
  %t.622 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.623 = add i32 %t.622, %t.621, !dbg !13
  store i32 %t.623, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.624 = add i64 %t.568, 768, !dbg !13
  %t.625 = add i64 %t.382, 6, !dbg !13
  %t.626 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.625, !dbg !13
  %t.627 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.625, !dbg !13
  %t.628 = load float, ptr addrspace(5) %t.626, align 4, !dbg !13
  %t.629 = load i1, ptr addrspace(5) %t.627, align 1, !dbg !13
  %t.630 = zext i1 %t.629 to i32, !dbg !13
  %t.631 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.632 = add i32 %t.631, %t.630, !dbg !13
  store i32 %t.632, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.633 = add i64 %t.568, 896, !dbg !13
  %t.634 = add i64 %t.382, 7, !dbg !13
  %t.635 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.634, !dbg !13
  %t.636 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.634, !dbg !13
  %t.637 = load float, ptr addrspace(5) %t.635, align 4, !dbg !13
  %t.638 = load i1, ptr addrspace(5) %t.636, align 1, !dbg !13
  %t.639 = zext i1 %t.638 to i32, !dbg !13
  %t.640 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.641 = add i32 %t.640, %t.639, !dbg !13
  store i32 %t.641, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.642 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.643 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.642, i32 16, i32 31), !dbg !13
  %t.644 = add i32 %t.642, %t.643, !dbg !13
  store i32 %t.644, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.645 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.646 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.645, i32 8, i32 31), !dbg !13
  %t.647 = add i32 %t.645, %t.646, !dbg !13
  store i32 %t.647, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.648 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.649 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.648, i32 4, i32 31), !dbg !13
  %t.650 = add i32 %t.648, %t.649, !dbg !13
  store i32 %t.650, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.651 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.652 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.651, i32 2, i32 31), !dbg !13
  %t.653 = add i32 %t.651, %t.652, !dbg !13
  store i32 %t.653, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.654 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.655 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.654, i32 1, i32 31), !dbg !13
  %t.656 = add i32 %t.654, %t.655, !dbg !13
  store i32 %t.656, ptr %krn.lane.acc.570.slot, !dbg !13
  %t.657 = lshr i32 %t.569, 5, !dbg !13
  %t.658 = and i32 %t.569, 31, !dbg !13
  %t.659 = icmp eq i32 %t.658, 0, !dbg !13
  br i1 %t.659, label %lane.lead.660, label %lane.merged.661, !dbg !13
lane.lead.660:
  %t.662 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.657, !dbg !13
  %t.663 = load i32, ptr %krn.lane.acc.570.slot, !dbg !13
  store i32 %t.663, ptr addrspace(3) %t.662, align 4, !dbg !13
  br label %lane.merged.661, !dbg !13
lane.merged.661:
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.664 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !13
  %t.665 = load i32, ptr addrspace(3) %t.664, align 4, !dbg !13
  %t.666 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !13
  %t.667 = load i32, ptr addrspace(3) %t.666, align 4, !dbg !13
  %t.668 = add i32 %t.665, %t.667, !dbg !13
  %t.669 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !13
  %t.670 = load i32, ptr addrspace(3) %t.669, align 4, !dbg !13
  %t.671 = add i32 %t.668, %t.670, !dbg !13
  %t.672 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !13
  %t.673 = load i32, ptr addrspace(3) %t.672, align 4, !dbg !13
  %t.674 = add i32 %t.671, %t.673, !dbg !13
  call void @llvm.nvvm.barrier0(), !dbg !13
  %t.675 = icmp ne i32 %t.674, 0, !dbg !13
  %t.676 = mul i64 %t.374, 1, !dbg !13
  %t.677 = add i64 %t.676, %t.381, !dbg !13
  %t.678 = getelementptr float, ptr addrspace(5) %krn.table.367.local, i64 %t.677, !dbg !13
  store float %t.557, ptr addrspace(5) %t.678, align 4, !dbg !13
  %t.679 = getelementptr i1, ptr addrspace(5) %krn.table.367.valid.local, i64 %t.677, !dbg !13
  store i1 %t.675, ptr addrspace(5) %t.679, align 1, !dbg !13
  %t.680 = load i64, ptr %krn.tile.axis.375.slot, !dbg !13
  %t.681 = add i64 %t.680, 1, !dbg !13
  store i64 %t.681, ptr %krn.tile.axis.375.slot, !dbg !13
  br label %tile.head.376, !dbg !8
tile.end.378:
  %t.682 = load i64, ptr %krn.tile.axis.368.slot, !dbg !13
  %t.683 = add i64 %t.682, 1, !dbg !13
  store i64 %t.683, ptr %krn.tile.axis.368.slot, !dbg !13
  br label %tile.head.369, !dbg !8
tile.end.371:
  %t.684 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !13
  %t.685 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !13
  %t.686 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !13
  %t.687 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !13
  %t.688 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !13
  %t.689 = mul i32 %t.685, %t.687, !dbg !13
  %t.690 = mul i32 %t.686, %t.687, !dbg !13
  %t.691 = mul i32 %t.690, %t.688, !dbg !13
  %t.692 = add i32 %t.684, %t.689, !dbg !13
  %t.693 = add i32 %t.692, %t.691, !dbg !13
  %t.694 = zext i32 %t.693 to i64, !dbg !13
  store i64 0, ptr %krn.count.695.slot, !dbg !13
  br label %count.head.696, !dbg !13
count.head.696:
  %t.699 = load i64, ptr %krn.count.695.slot, !dbg !13
  %t.700 = icmp slt i64 %t.699, 1, !dbg !13
  br i1 %t.700, label %count.body.697, label %count.end.698, !dbg !13
count.body.697:
  %t.701 = load i64, ptr %krn.count.695.slot, !dbg !13
  %t.702 = mul i64 %t.701, 128, !dbg !13
  %t.703 = add i64 %t.694, %t.702, !dbg !13
  %t.704 = icmp ult i64 %t.703, 4, !dbg !13
  %t.705 = select i1 %t.704, i64 %t.703, i64 3, !dbg !13
  %t.706 = urem i64 %t.705, 1, !dbg !13
  %t.707 = udiv i64 %t.705, 1, !dbg !13
  %t.708 = getelementptr float, ptr addrspace(5) %m.local, i64 %t.701, !dbg !13
  %t.709 = getelementptr i1, ptr addrspace(5) %m.valid.local, i64 %t.701, !dbg !13
  %t.710 = load float, ptr addrspace(5) %t.708, align 4, !dbg !13
  %t.711 = load i1, ptr addrspace(5) %t.709, align 1, !dbg !13
  %t.712 = mul i64 %t.707, 1, !dbg !13
  %t.713 = add i64 %t.712, 0, !dbg !13
  %t.714 = getelementptr float, ptr addrspace(5) %krn.table.367.local, i64 %t.713, !dbg !13
  %t.715 = getelementptr i1, ptr addrspace(5) %krn.table.367.valid.local, i64 %t.713, !dbg !13
  %t.716 = load float, ptr addrspace(5) %t.714, align 4, !dbg !13
  %t.717 = load i1, ptr addrspace(5) %t.715, align 1, !dbg !13
  %t.718 = fcmp ogt float %t.710, %t.716, !dbg !13
  %t.719 = fcmp une float %t.710, %t.710, !dbg !13
  %t.720 = or i1 %t.718, %t.719, !dbg !13
  %t.721 = select i1 %t.720, float %t.710, float %t.716, !dbg !13
  %t.722 = and i1 %t.711, %t.717, !dbg !13
  %t.723 = getelementptr float, ptr addrspace(5) %m_new.local, i64 %t.701, !dbg !13
  store float %t.721, ptr addrspace(5) %t.723, align 4, !dbg !13
  %t.724 = getelementptr i1, ptr addrspace(5) %m_new.valid.local, i64 %t.701, !dbg !13
  store i1 %t.722, ptr addrspace(5) %t.724, align 1, !dbg !13
  %t.725 = load i64, ptr %krn.count.695.slot, !dbg !13
  %t.726 = add i64 %t.725, 1, !dbg !13
  store i64 %t.726, ptr %krn.count.695.slot, !dbg !13
  br label %count.head.696, !dbg !8
count.end.698:
  %t.727 = load i64, ptr %s.box0.low.slot, !dbg !14
  %t.728 = load i64, ptr %s.box0.high.slot, !dbg !14
  %t.729 = load i64, ptr %s.box1.low.slot, !dbg !14
  %t.730 = load i64, ptr %s.box1.high.slot, !dbg !14
  %t.731 = load i64, ptr %m.box0.low.slot, !dbg !14
  %t.732 = load i64, ptr %m.box0.high.slot, !dbg !14
  %t.733 = load i64, ptr %m.box1.low.slot, !dbg !14
  %t.734 = load i64, ptr %m.box1.high.slot, !dbg !14
  %t.735 = load i64, ptr %m_new.box0.low.slot, !dbg !14
  %t.736 = load i64, ptr %m_new.box0.high.slot, !dbg !14
  %t.737 = load i64, ptr %m_new.box1.low.slot, !dbg !14
  %t.738 = load i64, ptr %m_new.box1.high.slot, !dbg !14
  %t.739 = icmp sgt i64 %t.731, %t.735, !dbg !14
  %t.740 = select i1 %t.739, i64 %t.731, i64 %t.735, !dbg !14
  %t.741 = icmp slt i64 %t.736, %t.732, !dbg !14
  %t.742 = select i1 %t.741, i64 %t.736, i64 %t.732, !dbg !14
  %t.743 = icmp sgt i64 %t.733, %t.737, !dbg !14
  %t.744 = select i1 %t.743, i64 %t.733, i64 %t.737, !dbg !14
  %t.745 = icmp slt i64 %t.738, %t.734, !dbg !14
  %t.746 = select i1 %t.745, i64 %t.738, i64 %t.734, !dbg !14
  %t.747 = icmp sgt i64 %t.727, %t.740, !dbg !14
  %t.748 = select i1 %t.747, i64 %t.727, i64 %t.740, !dbg !14
  %t.749 = icmp slt i64 %t.742, %t.728, !dbg !14
  %t.750 = select i1 %t.749, i64 %t.742, i64 %t.728, !dbg !14
  %t.751 = icmp sgt i64 %t.729, %t.744, !dbg !14
  %t.752 = select i1 %t.751, i64 %t.729, i64 %t.744, !dbg !14
  %t.753 = icmp slt i64 %t.746, %t.730, !dbg !14
  %t.754 = select i1 %t.753, i64 %t.746, i64 %t.730, !dbg !14
  %t.755 = load i64, ptr %v.box0.low.slot, !dbg !14
  %t.756 = load i64, ptr %v.box0.high.slot, !dbg !14
  %t.757 = load i64, ptr %v.box1.low.slot, !dbg !14
  %t.758 = load i64, ptr %v.box1.high.slot, !dbg !14
  %t.759 = load i64, ptr %m_new.box0.low.slot, !dbg !14
  %t.760 = load i64, ptr %m_new.box0.high.slot, !dbg !14
  %t.761 = load i64, ptr %m_new.box1.low.slot, !dbg !14
  %t.762 = load i64, ptr %m_new.box1.high.slot, !dbg !14
  %t.763 = icmp slt i64 %t.761, %t.762, !dbg !14
  %t.764 = select i1 %t.763, i64 1024, i64 0, !dbg !14
  %t.765 = icmp sgt i64 %t.755, %t.759, !dbg !14
  %t.766 = select i1 %t.765, i64 %t.755, i64 %t.759, !dbg !14
  %t.767 = icmp slt i64 %t.760, %t.756, !dbg !14
  %t.768 = select i1 %t.767, i64 %t.760, i64 %t.756, !dbg !14
  %t.769 = icmp sgt i64 %t.757, 0, !dbg !14
  %t.770 = select i1 %t.769, i64 %t.757, i64 0, !dbg !14
  %t.771 = icmp slt i64 %t.764, %t.758, !dbg !14
  %t.772 = select i1 %t.771, i64 %t.764, i64 %t.758, !dbg !14
  %t.773 = icmp slt i64 %t.770, %t.772, !dbg !14
  %t.774 = select i1 %t.773, i64 1, i64 0, !dbg !14
  %t.775 = icmp sgt i64 %t.748, %t.766, !dbg !14
  %t.776 = select i1 %t.775, i64 %t.748, i64 %t.766, !dbg !14
  %t.777 = icmp slt i64 %t.768, %t.750, !dbg !14
  %t.778 = select i1 %t.777, i64 %t.768, i64 %t.750, !dbg !14
  %t.779 = icmp sgt i64 %t.752, 0, !dbg !14
  %t.780 = select i1 %t.779, i64 %t.752, i64 0, !dbg !14
  %t.781 = icmp slt i64 %t.774, %t.754, !dbg !14
  %t.782 = select i1 %t.781, i64 %t.774, i64 %t.754, !dbg !14
  store i64 %t.776, ptr %s.box0.low.slot, !dbg !14
  store i64 %t.778, ptr %s.box0.high.slot, !dbg !14
  store i64 %t.780, ptr %s.box1.low.slot, !dbg !14
  store i64 %t.782, ptr %s.box1.high.slot, !dbg !14
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.784 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.785 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.786 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.787 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.788 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.789 = mul i32 %t.785, %t.787, !dbg !14
  %t.790 = mul i32 %t.786, %t.787, !dbg !14
  %t.791 = mul i32 %t.790, %t.788, !dbg !14
  %t.792 = add i32 %t.784, %t.789, !dbg !14
  %t.793 = add i32 %t.792, %t.791, !dbg !14
  %t.794 = zext i32 %t.793 to i64, !dbg !14
  store i64 0, ptr %krn.count.795.slot, !dbg !14
  br label %count.head.796, !dbg !14
count.head.796:
  %t.799 = load i64, ptr %krn.count.795.slot, !dbg !14
  %t.800 = icmp slt i64 %t.799, 1, !dbg !14
  br i1 %t.800, label %count.body.797, label %count.end.798, !dbg !14
count.body.797:
  %t.801 = load i64, ptr %krn.count.795.slot, !dbg !14
  %t.802 = mul i64 %t.801, 128, !dbg !14
  %t.803 = add i64 %t.794, %t.802, !dbg !14
  %t.804 = icmp ult i64 %t.803, 4, !dbg !14
  %t.805 = select i1 %t.804, i64 %t.803, i64 3, !dbg !14
  %t.806 = urem i64 %t.805, 1, !dbg !14
  %t.807 = udiv i64 %t.805, 1, !dbg !14
  %t.808 = getelementptr float, ptr addrspace(5) %m_new.local, i64 %t.801, !dbg !14
  %t.809 = getelementptr i1, ptr addrspace(5) %m_new.valid.local, i64 %t.801, !dbg !14
  %t.810 = load float, ptr addrspace(5) %t.808, align 4, !dbg !14
  %t.811 = load i1, ptr addrspace(5) %t.809, align 1, !dbg !14
  br i1 %t.804, label %stage.store.812, label %stage.skip.813, !dbg !14
stage.store.812:
  %t.814 = mul i64 %t.807, 16, !dbg !14
  %t.815 = mul i64 %t.806, 4, !dbg !14
  %t.816 = add i64 %t.814, %t.815, !dbg !14
  %t.817 = lshr i64 %t.816, 2, !dbg !14
  %t.818 = and i64 %t.816, 3, !dbg !14
  %t.819 = shl i64 %t.817, 2, !dbg !14
  %t.820 = add i64 %t.819, %t.818, !dbg !14
  %t.821 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.820, !dbg !14
  store float %t.810, ptr addrspace(3) %t.821, align 4, !dbg !14
  %t.822 = mul i64 %t.807, 16, !dbg !14
  %t.823 = mul i64 %t.806, 4, !dbg !14
  %t.824 = add i64 %t.822, %t.823, !dbg !14
  %t.825 = lshr i64 %t.824, 2, !dbg !14
  %t.826 = and i64 %t.824, 3, !dbg !14
  %t.827 = shl i64 %t.825, 2, !dbg !14
  %t.828 = add i64 %t.827, %t.826, !dbg !14
  %t.829 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.828, !dbg !14
  store i1 %t.811, ptr addrspace(3) %t.829, align 1, !dbg !14
  br label %stage.skip.813, !dbg !14
stage.skip.813:
  %t.830 = load i64, ptr %krn.count.795.slot, !dbg !14
  %t.831 = add i64 %t.830, 1, !dbg !14
  store i64 %t.831, ptr %krn.count.795.slot, !dbg !14
  br label %count.head.796, !dbg !8
count.end.798:
  call void @llvm.nvvm.barrier0(), !dbg !14
  store i64 0, ptr %krn.tile.axis.833.slot, !dbg !14
  br label %tile.head.834, !dbg !14
tile.head.834:
  %t.837 = load i64, ptr %krn.tile.axis.833.slot, !dbg !14
  %t.838 = icmp slt i64 %t.837, 4, !dbg !14
  br i1 %t.838, label %tile.body.835, label %tile.end.836, !dbg !14
tile.body.835:
  %t.839 = load i64, ptr %krn.tile.axis.833.slot, !dbg !14
  store i64 0, ptr %krn.tile.axis.840.slot, !dbg !14
  br label %tile.head.841, !dbg !14
tile.head.841:
  %t.844 = load i64, ptr %krn.tile.axis.840.slot, !dbg !14
  %t.845 = icmp slt i64 %t.844, 1, !dbg !14
  br i1 %t.845, label %tile.body.842, label %tile.end.843, !dbg !14
tile.body.842:
  %t.846 = load i64, ptr %krn.tile.axis.840.slot, !dbg !14
  %t.847 = mul i64 %t.839, 8, !dbg !14
  %t.848 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.849 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.850 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.851 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.852 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.853 = mul i32 %t.849, %t.851, !dbg !14
  %t.854 = mul i32 %t.850, %t.851, !dbg !14
  %t.855 = mul i32 %t.854, %t.852, !dbg !14
  %t.856 = add i32 %t.848, %t.853, !dbg !14
  %t.857 = add i32 %t.856, %t.855, !dbg !14
  %t.858 = zext i32 %t.857 to i64, !dbg !14
  %t.859 = trunc i64 %t.858 to i32, !dbg !14
  store float 0x8000000000000000, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.861 = add i64 %t.847, 0, !dbg !14
  %t.862 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.861, !dbg !14
  %t.863 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.861, !dbg !14
  %t.864 = load float, ptr addrspace(5) %t.862, align 4, !dbg !14
  %t.865 = load i1, ptr addrspace(5) %t.863, align 1, !dbg !14
  %t.866 = mul i64 %t.839, 16, !dbg !14
  %t.867 = mul i64 0, 4, !dbg !14
  %t.868 = add i64 %t.866, %t.867, !dbg !14
  %t.869 = lshr i64 %t.868, 2, !dbg !14
  %t.870 = and i64 %t.868, 3, !dbg !14
  %t.871 = shl i64 %t.869, 2, !dbg !14
  %t.872 = add i64 %t.871, %t.870, !dbg !14
  %t.873 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.872, !dbg !14
  %t.874 = load float, ptr addrspace(3) %t.873, align 4, !dbg !14
  %t.875 = mul i64 %t.839, 16, !dbg !14
  %t.876 = mul i64 0, 4, !dbg !14
  %t.877 = add i64 %t.875, %t.876, !dbg !14
  %t.878 = lshr i64 %t.877, 2, !dbg !14
  %t.879 = and i64 %t.877, 3, !dbg !14
  %t.880 = shl i64 %t.878, 2, !dbg !14
  %t.881 = add i64 %t.880, %t.879, !dbg !14
  %t.882 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.881, !dbg !14
  %t.883 = load i1, ptr addrspace(3) %t.882, align 1, !dbg !14
  %t.884 = fsub float %t.864, %t.874, !dbg !14
  %t.885 = and i1 %t.865, %t.883, !dbg !14
  %t.886 = call float @__nv_expf(float %t.884), !dbg !14
  %t.887 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.888 = fadd float %t.887, %t.886, !dbg !14
  %t.889 = select i1 %t.885, float %t.888, float %t.887, !dbg !14
  store float %t.889, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.890 = add i64 %t.858, 128, !dbg !14
  %t.891 = add i64 %t.847, 1, !dbg !14
  %t.892 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.891, !dbg !14
  %t.893 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.891, !dbg !14
  %t.894 = load float, ptr addrspace(5) %t.892, align 4, !dbg !14
  %t.895 = load i1, ptr addrspace(5) %t.893, align 1, !dbg !14
  %t.896 = mul i64 %t.839, 16, !dbg !14
  %t.897 = mul i64 0, 4, !dbg !14
  %t.898 = add i64 %t.896, %t.897, !dbg !14
  %t.899 = lshr i64 %t.898, 2, !dbg !14
  %t.900 = and i64 %t.898, 3, !dbg !14
  %t.901 = shl i64 %t.899, 2, !dbg !14
  %t.902 = add i64 %t.901, %t.900, !dbg !14
  %t.903 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.902, !dbg !14
  %t.904 = load float, ptr addrspace(3) %t.903, align 4, !dbg !14
  %t.905 = mul i64 %t.839, 16, !dbg !14
  %t.906 = mul i64 0, 4, !dbg !14
  %t.907 = add i64 %t.905, %t.906, !dbg !14
  %t.908 = lshr i64 %t.907, 2, !dbg !14
  %t.909 = and i64 %t.907, 3, !dbg !14
  %t.910 = shl i64 %t.908, 2, !dbg !14
  %t.911 = add i64 %t.910, %t.909, !dbg !14
  %t.912 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.911, !dbg !14
  %t.913 = load i1, ptr addrspace(3) %t.912, align 1, !dbg !14
  %t.914 = fsub float %t.894, %t.904, !dbg !14
  %t.915 = and i1 %t.895, %t.913, !dbg !14
  %t.916 = call float @__nv_expf(float %t.914), !dbg !14
  %t.917 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.918 = fadd float %t.917, %t.916, !dbg !14
  %t.919 = select i1 %t.915, float %t.918, float %t.917, !dbg !14
  store float %t.919, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.920 = add i64 %t.858, 256, !dbg !14
  %t.921 = add i64 %t.847, 2, !dbg !14
  %t.922 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.921, !dbg !14
  %t.923 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.921, !dbg !14
  %t.924 = load float, ptr addrspace(5) %t.922, align 4, !dbg !14
  %t.925 = load i1, ptr addrspace(5) %t.923, align 1, !dbg !14
  %t.926 = mul i64 %t.839, 16, !dbg !14
  %t.927 = mul i64 0, 4, !dbg !14
  %t.928 = add i64 %t.926, %t.927, !dbg !14
  %t.929 = lshr i64 %t.928, 2, !dbg !14
  %t.930 = and i64 %t.928, 3, !dbg !14
  %t.931 = shl i64 %t.929, 2, !dbg !14
  %t.932 = add i64 %t.931, %t.930, !dbg !14
  %t.933 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.932, !dbg !14
  %t.934 = load float, ptr addrspace(3) %t.933, align 4, !dbg !14
  %t.935 = mul i64 %t.839, 16, !dbg !14
  %t.936 = mul i64 0, 4, !dbg !14
  %t.937 = add i64 %t.935, %t.936, !dbg !14
  %t.938 = lshr i64 %t.937, 2, !dbg !14
  %t.939 = and i64 %t.937, 3, !dbg !14
  %t.940 = shl i64 %t.938, 2, !dbg !14
  %t.941 = add i64 %t.940, %t.939, !dbg !14
  %t.942 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.941, !dbg !14
  %t.943 = load i1, ptr addrspace(3) %t.942, align 1, !dbg !14
  %t.944 = fsub float %t.924, %t.934, !dbg !14
  %t.945 = and i1 %t.925, %t.943, !dbg !14
  %t.946 = call float @__nv_expf(float %t.944), !dbg !14
  %t.947 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.948 = fadd float %t.947, %t.946, !dbg !14
  %t.949 = select i1 %t.945, float %t.948, float %t.947, !dbg !14
  store float %t.949, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.950 = add i64 %t.858, 384, !dbg !14
  %t.951 = add i64 %t.847, 3, !dbg !14
  %t.952 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.951, !dbg !14
  %t.953 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.951, !dbg !14
  %t.954 = load float, ptr addrspace(5) %t.952, align 4, !dbg !14
  %t.955 = load i1, ptr addrspace(5) %t.953, align 1, !dbg !14
  %t.956 = mul i64 %t.839, 16, !dbg !14
  %t.957 = mul i64 0, 4, !dbg !14
  %t.958 = add i64 %t.956, %t.957, !dbg !14
  %t.959 = lshr i64 %t.958, 2, !dbg !14
  %t.960 = and i64 %t.958, 3, !dbg !14
  %t.961 = shl i64 %t.959, 2, !dbg !14
  %t.962 = add i64 %t.961, %t.960, !dbg !14
  %t.963 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.962, !dbg !14
  %t.964 = load float, ptr addrspace(3) %t.963, align 4, !dbg !14
  %t.965 = mul i64 %t.839, 16, !dbg !14
  %t.966 = mul i64 0, 4, !dbg !14
  %t.967 = add i64 %t.965, %t.966, !dbg !14
  %t.968 = lshr i64 %t.967, 2, !dbg !14
  %t.969 = and i64 %t.967, 3, !dbg !14
  %t.970 = shl i64 %t.968, 2, !dbg !14
  %t.971 = add i64 %t.970, %t.969, !dbg !14
  %t.972 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.971, !dbg !14
  %t.973 = load i1, ptr addrspace(3) %t.972, align 1, !dbg !14
  %t.974 = fsub float %t.954, %t.964, !dbg !14
  %t.975 = and i1 %t.955, %t.973, !dbg !14
  %t.976 = call float @__nv_expf(float %t.974), !dbg !14
  %t.977 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.978 = fadd float %t.977, %t.976, !dbg !14
  %t.979 = select i1 %t.975, float %t.978, float %t.977, !dbg !14
  store float %t.979, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.980 = add i64 %t.858, 512, !dbg !14
  %t.981 = add i64 %t.847, 4, !dbg !14
  %t.982 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.981, !dbg !14
  %t.983 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.981, !dbg !14
  %t.984 = load float, ptr addrspace(5) %t.982, align 4, !dbg !14
  %t.985 = load i1, ptr addrspace(5) %t.983, align 1, !dbg !14
  %t.986 = mul i64 %t.839, 16, !dbg !14
  %t.987 = mul i64 0, 4, !dbg !14
  %t.988 = add i64 %t.986, %t.987, !dbg !14
  %t.989 = lshr i64 %t.988, 2, !dbg !14
  %t.990 = and i64 %t.988, 3, !dbg !14
  %t.991 = shl i64 %t.989, 2, !dbg !14
  %t.992 = add i64 %t.991, %t.990, !dbg !14
  %t.993 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.992, !dbg !14
  %t.994 = load float, ptr addrspace(3) %t.993, align 4, !dbg !14
  %t.995 = mul i64 %t.839, 16, !dbg !14
  %t.996 = mul i64 0, 4, !dbg !14
  %t.997 = add i64 %t.995, %t.996, !dbg !14
  %t.998 = lshr i64 %t.997, 2, !dbg !14
  %t.999 = and i64 %t.997, 3, !dbg !14
  %t.1000 = shl i64 %t.998, 2, !dbg !14
  %t.1001 = add i64 %t.1000, %t.999, !dbg !14
  %t.1002 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1001, !dbg !14
  %t.1003 = load i1, ptr addrspace(3) %t.1002, align 1, !dbg !14
  %t.1004 = fsub float %t.984, %t.994, !dbg !14
  %t.1005 = and i1 %t.985, %t.1003, !dbg !14
  %t.1006 = call float @__nv_expf(float %t.1004), !dbg !14
  %t.1007 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1008 = fadd float %t.1007, %t.1006, !dbg !14
  %t.1009 = select i1 %t.1005, float %t.1008, float %t.1007, !dbg !14
  store float %t.1009, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1010 = add i64 %t.858, 640, !dbg !14
  %t.1011 = add i64 %t.847, 5, !dbg !14
  %t.1012 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1011, !dbg !14
  %t.1013 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1011, !dbg !14
  %t.1014 = load float, ptr addrspace(5) %t.1012, align 4, !dbg !14
  %t.1015 = load i1, ptr addrspace(5) %t.1013, align 1, !dbg !14
  %t.1016 = mul i64 %t.839, 16, !dbg !14
  %t.1017 = mul i64 0, 4, !dbg !14
  %t.1018 = add i64 %t.1016, %t.1017, !dbg !14
  %t.1019 = lshr i64 %t.1018, 2, !dbg !14
  %t.1020 = and i64 %t.1018, 3, !dbg !14
  %t.1021 = shl i64 %t.1019, 2, !dbg !14
  %t.1022 = add i64 %t.1021, %t.1020, !dbg !14
  %t.1023 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1022, !dbg !14
  %t.1024 = load float, ptr addrspace(3) %t.1023, align 4, !dbg !14
  %t.1025 = mul i64 %t.839, 16, !dbg !14
  %t.1026 = mul i64 0, 4, !dbg !14
  %t.1027 = add i64 %t.1025, %t.1026, !dbg !14
  %t.1028 = lshr i64 %t.1027, 2, !dbg !14
  %t.1029 = and i64 %t.1027, 3, !dbg !14
  %t.1030 = shl i64 %t.1028, 2, !dbg !14
  %t.1031 = add i64 %t.1030, %t.1029, !dbg !14
  %t.1032 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1031, !dbg !14
  %t.1033 = load i1, ptr addrspace(3) %t.1032, align 1, !dbg !14
  %t.1034 = fsub float %t.1014, %t.1024, !dbg !14
  %t.1035 = and i1 %t.1015, %t.1033, !dbg !14
  %t.1036 = call float @__nv_expf(float %t.1034), !dbg !14
  %t.1037 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1038 = fadd float %t.1037, %t.1036, !dbg !14
  %t.1039 = select i1 %t.1035, float %t.1038, float %t.1037, !dbg !14
  store float %t.1039, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1040 = add i64 %t.858, 768, !dbg !14
  %t.1041 = add i64 %t.847, 6, !dbg !14
  %t.1042 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1041, !dbg !14
  %t.1043 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1041, !dbg !14
  %t.1044 = load float, ptr addrspace(5) %t.1042, align 4, !dbg !14
  %t.1045 = load i1, ptr addrspace(5) %t.1043, align 1, !dbg !14
  %t.1046 = mul i64 %t.839, 16, !dbg !14
  %t.1047 = mul i64 0, 4, !dbg !14
  %t.1048 = add i64 %t.1046, %t.1047, !dbg !14
  %t.1049 = lshr i64 %t.1048, 2, !dbg !14
  %t.1050 = and i64 %t.1048, 3, !dbg !14
  %t.1051 = shl i64 %t.1049, 2, !dbg !14
  %t.1052 = add i64 %t.1051, %t.1050, !dbg !14
  %t.1053 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1052, !dbg !14
  %t.1054 = load float, ptr addrspace(3) %t.1053, align 4, !dbg !14
  %t.1055 = mul i64 %t.839, 16, !dbg !14
  %t.1056 = mul i64 0, 4, !dbg !14
  %t.1057 = add i64 %t.1055, %t.1056, !dbg !14
  %t.1058 = lshr i64 %t.1057, 2, !dbg !14
  %t.1059 = and i64 %t.1057, 3, !dbg !14
  %t.1060 = shl i64 %t.1058, 2, !dbg !14
  %t.1061 = add i64 %t.1060, %t.1059, !dbg !14
  %t.1062 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1061, !dbg !14
  %t.1063 = load i1, ptr addrspace(3) %t.1062, align 1, !dbg !14
  %t.1064 = fsub float %t.1044, %t.1054, !dbg !14
  %t.1065 = and i1 %t.1045, %t.1063, !dbg !14
  %t.1066 = call float @__nv_expf(float %t.1064), !dbg !14
  %t.1067 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1068 = fadd float %t.1067, %t.1066, !dbg !14
  %t.1069 = select i1 %t.1065, float %t.1068, float %t.1067, !dbg !14
  store float %t.1069, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1070 = add i64 %t.858, 896, !dbg !14
  %t.1071 = add i64 %t.847, 7, !dbg !14
  %t.1072 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1071, !dbg !14
  %t.1073 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1071, !dbg !14
  %t.1074 = load float, ptr addrspace(5) %t.1072, align 4, !dbg !14
  %t.1075 = load i1, ptr addrspace(5) %t.1073, align 1, !dbg !14
  %t.1076 = mul i64 %t.839, 16, !dbg !14
  %t.1077 = mul i64 0, 4, !dbg !14
  %t.1078 = add i64 %t.1076, %t.1077, !dbg !14
  %t.1079 = lshr i64 %t.1078, 2, !dbg !14
  %t.1080 = and i64 %t.1078, 3, !dbg !14
  %t.1081 = shl i64 %t.1079, 2, !dbg !14
  %t.1082 = add i64 %t.1081, %t.1080, !dbg !14
  %t.1083 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1082, !dbg !14
  %t.1084 = load float, ptr addrspace(3) %t.1083, align 4, !dbg !14
  %t.1085 = mul i64 %t.839, 16, !dbg !14
  %t.1086 = mul i64 0, 4, !dbg !14
  %t.1087 = add i64 %t.1085, %t.1086, !dbg !14
  %t.1088 = lshr i64 %t.1087, 2, !dbg !14
  %t.1089 = and i64 %t.1087, 3, !dbg !14
  %t.1090 = shl i64 %t.1088, 2, !dbg !14
  %t.1091 = add i64 %t.1090, %t.1089, !dbg !14
  %t.1092 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1091, !dbg !14
  %t.1093 = load i1, ptr addrspace(3) %t.1092, align 1, !dbg !14
  %t.1094 = fsub float %t.1074, %t.1084, !dbg !14
  %t.1095 = and i1 %t.1075, %t.1093, !dbg !14
  %t.1096 = call float @__nv_expf(float %t.1094), !dbg !14
  %t.1097 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1098 = fadd float %t.1097, %t.1096, !dbg !14
  %t.1099 = select i1 %t.1095, float %t.1098, float %t.1097, !dbg !14
  store float %t.1099, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1100 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1101 = bitcast float %t.1100 to i32, !dbg !14
  %t.1102 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1101, i32 16, i32 31), !dbg !14
  %t.1103 = bitcast i32 %t.1102 to float, !dbg !14
  %t.1104 = fadd float %t.1100, %t.1103, !dbg !14
  store float %t.1104, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1105 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1106 = bitcast float %t.1105 to i32, !dbg !14
  %t.1107 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1106, i32 8, i32 31), !dbg !14
  %t.1108 = bitcast i32 %t.1107 to float, !dbg !14
  %t.1109 = fadd float %t.1105, %t.1108, !dbg !14
  store float %t.1109, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1110 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1111 = bitcast float %t.1110 to i32, !dbg !14
  %t.1112 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1111, i32 4, i32 31), !dbg !14
  %t.1113 = bitcast i32 %t.1112 to float, !dbg !14
  %t.1114 = fadd float %t.1110, %t.1113, !dbg !14
  store float %t.1114, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1115 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1116 = bitcast float %t.1115 to i32, !dbg !14
  %t.1117 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1116, i32 2, i32 31), !dbg !14
  %t.1118 = bitcast i32 %t.1117 to float, !dbg !14
  %t.1119 = fadd float %t.1115, %t.1118, !dbg !14
  store float %t.1119, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1120 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1121 = bitcast float %t.1120 to i32, !dbg !14
  %t.1122 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1121, i32 1, i32 31), !dbg !14
  %t.1123 = bitcast i32 %t.1122 to float, !dbg !14
  %t.1124 = fadd float %t.1120, %t.1123, !dbg !14
  store float %t.1124, ptr %krn.lane.acc.860.slot, !dbg !14
  %t.1125 = lshr i32 %t.859, 5, !dbg !14
  %t.1126 = and i32 %t.859, 31, !dbg !14
  %t.1127 = icmp eq i32 %t.1126, 0, !dbg !14
  br i1 %t.1127, label %lane.lead.1128, label %lane.merged.1129, !dbg !14
lane.lead.1128:
  %t.1130 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.1125, !dbg !14
  %t.1131 = load float, ptr %krn.lane.acc.860.slot, !dbg !14
  store float %t.1131, ptr addrspace(3) %t.1130, align 4, !dbg !14
  br label %lane.merged.1129, !dbg !14
lane.merged.1129:
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.1132 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !14
  %t.1133 = load float, ptr addrspace(3) %t.1132, align 4, !dbg !14
  %t.1134 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !14
  %t.1135 = load float, ptr addrspace(3) %t.1134, align 4, !dbg !14
  %t.1136 = fadd float %t.1133, %t.1135, !dbg !14
  %t.1137 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !14
  %t.1138 = load float, ptr addrspace(3) %t.1137, align 4, !dbg !14
  %t.1139 = fadd float %t.1136, %t.1138, !dbg !14
  %t.1140 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !14
  %t.1141 = load float, ptr addrspace(3) %t.1140, align 4, !dbg !14
  %t.1142 = fadd float %t.1139, %t.1141, !dbg !14
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.1143 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.1144 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.1145 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.1146 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.1147 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.1148 = mul i32 %t.1144, %t.1146, !dbg !14
  %t.1149 = mul i32 %t.1145, %t.1146, !dbg !14
  %t.1150 = mul i32 %t.1149, %t.1147, !dbg !14
  %t.1151 = add i32 %t.1143, %t.1148, !dbg !14
  %t.1152 = add i32 %t.1151, %t.1150, !dbg !14
  %t.1153 = zext i32 %t.1152 to i64, !dbg !14
  %t.1154 = trunc i64 %t.1153 to i32, !dbg !14
  store i32 0, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1156 = add i64 %t.847, 0, !dbg !14
  %t.1157 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1156, !dbg !14
  %t.1158 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1156, !dbg !14
  %t.1159 = load float, ptr addrspace(5) %t.1157, align 4, !dbg !14
  %t.1160 = load i1, ptr addrspace(5) %t.1158, align 1, !dbg !14
  %t.1161 = mul i64 %t.839, 16, !dbg !14
  %t.1162 = mul i64 0, 4, !dbg !14
  %t.1163 = add i64 %t.1161, %t.1162, !dbg !14
  %t.1164 = lshr i64 %t.1163, 2, !dbg !14
  %t.1165 = and i64 %t.1163, 3, !dbg !14
  %t.1166 = shl i64 %t.1164, 2, !dbg !14
  %t.1167 = add i64 %t.1166, %t.1165, !dbg !14
  %t.1168 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1167, !dbg !14
  %t.1169 = load float, ptr addrspace(3) %t.1168, align 4, !dbg !14
  %t.1170 = mul i64 %t.839, 16, !dbg !14
  %t.1171 = mul i64 0, 4, !dbg !14
  %t.1172 = add i64 %t.1170, %t.1171, !dbg !14
  %t.1173 = lshr i64 %t.1172, 2, !dbg !14
  %t.1174 = and i64 %t.1172, 3, !dbg !14
  %t.1175 = shl i64 %t.1173, 2, !dbg !14
  %t.1176 = add i64 %t.1175, %t.1174, !dbg !14
  %t.1177 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1176, !dbg !14
  %t.1178 = load i1, ptr addrspace(3) %t.1177, align 1, !dbg !14
  %t.1179 = fsub float %t.1159, %t.1169, !dbg !14
  %t.1180 = and i1 %t.1160, %t.1178, !dbg !14
  %t.1181 = call float @__nv_expf(float %t.1179), !dbg !14
  %t.1182 = zext i1 %t.1180 to i32, !dbg !14
  %t.1183 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1184 = add i32 %t.1183, %t.1182, !dbg !14
  store i32 %t.1184, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1185 = add i64 %t.1153, 128, !dbg !14
  %t.1186 = add i64 %t.847, 1, !dbg !14
  %t.1187 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1186, !dbg !14
  %t.1188 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1186, !dbg !14
  %t.1189 = load float, ptr addrspace(5) %t.1187, align 4, !dbg !14
  %t.1190 = load i1, ptr addrspace(5) %t.1188, align 1, !dbg !14
  %t.1191 = mul i64 %t.839, 16, !dbg !14
  %t.1192 = mul i64 0, 4, !dbg !14
  %t.1193 = add i64 %t.1191, %t.1192, !dbg !14
  %t.1194 = lshr i64 %t.1193, 2, !dbg !14
  %t.1195 = and i64 %t.1193, 3, !dbg !14
  %t.1196 = shl i64 %t.1194, 2, !dbg !14
  %t.1197 = add i64 %t.1196, %t.1195, !dbg !14
  %t.1198 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1197, !dbg !14
  %t.1199 = load float, ptr addrspace(3) %t.1198, align 4, !dbg !14
  %t.1200 = mul i64 %t.839, 16, !dbg !14
  %t.1201 = mul i64 0, 4, !dbg !14
  %t.1202 = add i64 %t.1200, %t.1201, !dbg !14
  %t.1203 = lshr i64 %t.1202, 2, !dbg !14
  %t.1204 = and i64 %t.1202, 3, !dbg !14
  %t.1205 = shl i64 %t.1203, 2, !dbg !14
  %t.1206 = add i64 %t.1205, %t.1204, !dbg !14
  %t.1207 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1206, !dbg !14
  %t.1208 = load i1, ptr addrspace(3) %t.1207, align 1, !dbg !14
  %t.1209 = fsub float %t.1189, %t.1199, !dbg !14
  %t.1210 = and i1 %t.1190, %t.1208, !dbg !14
  %t.1211 = call float @__nv_expf(float %t.1209), !dbg !14
  %t.1212 = zext i1 %t.1210 to i32, !dbg !14
  %t.1213 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1214 = add i32 %t.1213, %t.1212, !dbg !14
  store i32 %t.1214, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1215 = add i64 %t.1153, 256, !dbg !14
  %t.1216 = add i64 %t.847, 2, !dbg !14
  %t.1217 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1216, !dbg !14
  %t.1218 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1216, !dbg !14
  %t.1219 = load float, ptr addrspace(5) %t.1217, align 4, !dbg !14
  %t.1220 = load i1, ptr addrspace(5) %t.1218, align 1, !dbg !14
  %t.1221 = mul i64 %t.839, 16, !dbg !14
  %t.1222 = mul i64 0, 4, !dbg !14
  %t.1223 = add i64 %t.1221, %t.1222, !dbg !14
  %t.1224 = lshr i64 %t.1223, 2, !dbg !14
  %t.1225 = and i64 %t.1223, 3, !dbg !14
  %t.1226 = shl i64 %t.1224, 2, !dbg !14
  %t.1227 = add i64 %t.1226, %t.1225, !dbg !14
  %t.1228 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1227, !dbg !14
  %t.1229 = load float, ptr addrspace(3) %t.1228, align 4, !dbg !14
  %t.1230 = mul i64 %t.839, 16, !dbg !14
  %t.1231 = mul i64 0, 4, !dbg !14
  %t.1232 = add i64 %t.1230, %t.1231, !dbg !14
  %t.1233 = lshr i64 %t.1232, 2, !dbg !14
  %t.1234 = and i64 %t.1232, 3, !dbg !14
  %t.1235 = shl i64 %t.1233, 2, !dbg !14
  %t.1236 = add i64 %t.1235, %t.1234, !dbg !14
  %t.1237 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1236, !dbg !14
  %t.1238 = load i1, ptr addrspace(3) %t.1237, align 1, !dbg !14
  %t.1239 = fsub float %t.1219, %t.1229, !dbg !14
  %t.1240 = and i1 %t.1220, %t.1238, !dbg !14
  %t.1241 = call float @__nv_expf(float %t.1239), !dbg !14
  %t.1242 = zext i1 %t.1240 to i32, !dbg !14
  %t.1243 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1244 = add i32 %t.1243, %t.1242, !dbg !14
  store i32 %t.1244, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1245 = add i64 %t.1153, 384, !dbg !14
  %t.1246 = add i64 %t.847, 3, !dbg !14
  %t.1247 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1246, !dbg !14
  %t.1248 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1246, !dbg !14
  %t.1249 = load float, ptr addrspace(5) %t.1247, align 4, !dbg !14
  %t.1250 = load i1, ptr addrspace(5) %t.1248, align 1, !dbg !14
  %t.1251 = mul i64 %t.839, 16, !dbg !14
  %t.1252 = mul i64 0, 4, !dbg !14
  %t.1253 = add i64 %t.1251, %t.1252, !dbg !14
  %t.1254 = lshr i64 %t.1253, 2, !dbg !14
  %t.1255 = and i64 %t.1253, 3, !dbg !14
  %t.1256 = shl i64 %t.1254, 2, !dbg !14
  %t.1257 = add i64 %t.1256, %t.1255, !dbg !14
  %t.1258 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1257, !dbg !14
  %t.1259 = load float, ptr addrspace(3) %t.1258, align 4, !dbg !14
  %t.1260 = mul i64 %t.839, 16, !dbg !14
  %t.1261 = mul i64 0, 4, !dbg !14
  %t.1262 = add i64 %t.1260, %t.1261, !dbg !14
  %t.1263 = lshr i64 %t.1262, 2, !dbg !14
  %t.1264 = and i64 %t.1262, 3, !dbg !14
  %t.1265 = shl i64 %t.1263, 2, !dbg !14
  %t.1266 = add i64 %t.1265, %t.1264, !dbg !14
  %t.1267 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1266, !dbg !14
  %t.1268 = load i1, ptr addrspace(3) %t.1267, align 1, !dbg !14
  %t.1269 = fsub float %t.1249, %t.1259, !dbg !14
  %t.1270 = and i1 %t.1250, %t.1268, !dbg !14
  %t.1271 = call float @__nv_expf(float %t.1269), !dbg !14
  %t.1272 = zext i1 %t.1270 to i32, !dbg !14
  %t.1273 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1274 = add i32 %t.1273, %t.1272, !dbg !14
  store i32 %t.1274, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1275 = add i64 %t.1153, 512, !dbg !14
  %t.1276 = add i64 %t.847, 4, !dbg !14
  %t.1277 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1276, !dbg !14
  %t.1278 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1276, !dbg !14
  %t.1279 = load float, ptr addrspace(5) %t.1277, align 4, !dbg !14
  %t.1280 = load i1, ptr addrspace(5) %t.1278, align 1, !dbg !14
  %t.1281 = mul i64 %t.839, 16, !dbg !14
  %t.1282 = mul i64 0, 4, !dbg !14
  %t.1283 = add i64 %t.1281, %t.1282, !dbg !14
  %t.1284 = lshr i64 %t.1283, 2, !dbg !14
  %t.1285 = and i64 %t.1283, 3, !dbg !14
  %t.1286 = shl i64 %t.1284, 2, !dbg !14
  %t.1287 = add i64 %t.1286, %t.1285, !dbg !14
  %t.1288 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1287, !dbg !14
  %t.1289 = load float, ptr addrspace(3) %t.1288, align 4, !dbg !14
  %t.1290 = mul i64 %t.839, 16, !dbg !14
  %t.1291 = mul i64 0, 4, !dbg !14
  %t.1292 = add i64 %t.1290, %t.1291, !dbg !14
  %t.1293 = lshr i64 %t.1292, 2, !dbg !14
  %t.1294 = and i64 %t.1292, 3, !dbg !14
  %t.1295 = shl i64 %t.1293, 2, !dbg !14
  %t.1296 = add i64 %t.1295, %t.1294, !dbg !14
  %t.1297 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1296, !dbg !14
  %t.1298 = load i1, ptr addrspace(3) %t.1297, align 1, !dbg !14
  %t.1299 = fsub float %t.1279, %t.1289, !dbg !14
  %t.1300 = and i1 %t.1280, %t.1298, !dbg !14
  %t.1301 = call float @__nv_expf(float %t.1299), !dbg !14
  %t.1302 = zext i1 %t.1300 to i32, !dbg !14
  %t.1303 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1304 = add i32 %t.1303, %t.1302, !dbg !14
  store i32 %t.1304, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1305 = add i64 %t.1153, 640, !dbg !14
  %t.1306 = add i64 %t.847, 5, !dbg !14
  %t.1307 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1306, !dbg !14
  %t.1308 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1306, !dbg !14
  %t.1309 = load float, ptr addrspace(5) %t.1307, align 4, !dbg !14
  %t.1310 = load i1, ptr addrspace(5) %t.1308, align 1, !dbg !14
  %t.1311 = mul i64 %t.839, 16, !dbg !14
  %t.1312 = mul i64 0, 4, !dbg !14
  %t.1313 = add i64 %t.1311, %t.1312, !dbg !14
  %t.1314 = lshr i64 %t.1313, 2, !dbg !14
  %t.1315 = and i64 %t.1313, 3, !dbg !14
  %t.1316 = shl i64 %t.1314, 2, !dbg !14
  %t.1317 = add i64 %t.1316, %t.1315, !dbg !14
  %t.1318 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1317, !dbg !14
  %t.1319 = load float, ptr addrspace(3) %t.1318, align 4, !dbg !14
  %t.1320 = mul i64 %t.839, 16, !dbg !14
  %t.1321 = mul i64 0, 4, !dbg !14
  %t.1322 = add i64 %t.1320, %t.1321, !dbg !14
  %t.1323 = lshr i64 %t.1322, 2, !dbg !14
  %t.1324 = and i64 %t.1322, 3, !dbg !14
  %t.1325 = shl i64 %t.1323, 2, !dbg !14
  %t.1326 = add i64 %t.1325, %t.1324, !dbg !14
  %t.1327 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1326, !dbg !14
  %t.1328 = load i1, ptr addrspace(3) %t.1327, align 1, !dbg !14
  %t.1329 = fsub float %t.1309, %t.1319, !dbg !14
  %t.1330 = and i1 %t.1310, %t.1328, !dbg !14
  %t.1331 = call float @__nv_expf(float %t.1329), !dbg !14
  %t.1332 = zext i1 %t.1330 to i32, !dbg !14
  %t.1333 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1334 = add i32 %t.1333, %t.1332, !dbg !14
  store i32 %t.1334, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1335 = add i64 %t.1153, 768, !dbg !14
  %t.1336 = add i64 %t.847, 6, !dbg !14
  %t.1337 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1336, !dbg !14
  %t.1338 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1336, !dbg !14
  %t.1339 = load float, ptr addrspace(5) %t.1337, align 4, !dbg !14
  %t.1340 = load i1, ptr addrspace(5) %t.1338, align 1, !dbg !14
  %t.1341 = mul i64 %t.839, 16, !dbg !14
  %t.1342 = mul i64 0, 4, !dbg !14
  %t.1343 = add i64 %t.1341, %t.1342, !dbg !14
  %t.1344 = lshr i64 %t.1343, 2, !dbg !14
  %t.1345 = and i64 %t.1343, 3, !dbg !14
  %t.1346 = shl i64 %t.1344, 2, !dbg !14
  %t.1347 = add i64 %t.1346, %t.1345, !dbg !14
  %t.1348 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1347, !dbg !14
  %t.1349 = load float, ptr addrspace(3) %t.1348, align 4, !dbg !14
  %t.1350 = mul i64 %t.839, 16, !dbg !14
  %t.1351 = mul i64 0, 4, !dbg !14
  %t.1352 = add i64 %t.1350, %t.1351, !dbg !14
  %t.1353 = lshr i64 %t.1352, 2, !dbg !14
  %t.1354 = and i64 %t.1352, 3, !dbg !14
  %t.1355 = shl i64 %t.1353, 2, !dbg !14
  %t.1356 = add i64 %t.1355, %t.1354, !dbg !14
  %t.1357 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1356, !dbg !14
  %t.1358 = load i1, ptr addrspace(3) %t.1357, align 1, !dbg !14
  %t.1359 = fsub float %t.1339, %t.1349, !dbg !14
  %t.1360 = and i1 %t.1340, %t.1358, !dbg !14
  %t.1361 = call float @__nv_expf(float %t.1359), !dbg !14
  %t.1362 = zext i1 %t.1360 to i32, !dbg !14
  %t.1363 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1364 = add i32 %t.1363, %t.1362, !dbg !14
  store i32 %t.1364, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1365 = add i64 %t.1153, 896, !dbg !14
  %t.1366 = add i64 %t.847, 7, !dbg !14
  %t.1367 = getelementptr float, ptr addrspace(5) %v.local, i64 %t.1366, !dbg !14
  %t.1368 = getelementptr i1, ptr addrspace(5) %v.valid.local, i64 %t.1366, !dbg !14
  %t.1369 = load float, ptr addrspace(5) %t.1367, align 4, !dbg !14
  %t.1370 = load i1, ptr addrspace(5) %t.1368, align 1, !dbg !14
  %t.1371 = mul i64 %t.839, 16, !dbg !14
  %t.1372 = mul i64 0, 4, !dbg !14
  %t.1373 = add i64 %t.1371, %t.1372, !dbg !14
  %t.1374 = lshr i64 %t.1373, 2, !dbg !14
  %t.1375 = and i64 %t.1373, 3, !dbg !14
  %t.1376 = shl i64 %t.1374, 2, !dbg !14
  %t.1377 = add i64 %t.1376, %t.1375, !dbg !14
  %t.1378 = getelementptr i8, ptr addrspace(3) @krn.stage.783, i64 %t.1377, !dbg !14
  %t.1379 = load float, ptr addrspace(3) %t.1378, align 4, !dbg !14
  %t.1380 = mul i64 %t.839, 16, !dbg !14
  %t.1381 = mul i64 0, 4, !dbg !14
  %t.1382 = add i64 %t.1380, %t.1381, !dbg !14
  %t.1383 = lshr i64 %t.1382, 2, !dbg !14
  %t.1384 = and i64 %t.1382, 3, !dbg !14
  %t.1385 = shl i64 %t.1383, 2, !dbg !14
  %t.1386 = add i64 %t.1385, %t.1384, !dbg !14
  %t.1387 = getelementptr i8, ptr addrspace(3) @krn.stage.783.valid, i64 %t.1386, !dbg !14
  %t.1388 = load i1, ptr addrspace(3) %t.1387, align 1, !dbg !14
  %t.1389 = fsub float %t.1369, %t.1379, !dbg !14
  %t.1390 = and i1 %t.1370, %t.1388, !dbg !14
  %t.1391 = call float @__nv_expf(float %t.1389), !dbg !14
  %t.1392 = zext i1 %t.1390 to i32, !dbg !14
  %t.1393 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1394 = add i32 %t.1393, %t.1392, !dbg !14
  store i32 %t.1394, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1395 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1396 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1395, i32 16, i32 31), !dbg !14
  %t.1397 = add i32 %t.1395, %t.1396, !dbg !14
  store i32 %t.1397, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1398 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1399 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1398, i32 8, i32 31), !dbg !14
  %t.1400 = add i32 %t.1398, %t.1399, !dbg !14
  store i32 %t.1400, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1401 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1402 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1401, i32 4, i32 31), !dbg !14
  %t.1403 = add i32 %t.1401, %t.1402, !dbg !14
  store i32 %t.1403, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1404 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1405 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1404, i32 2, i32 31), !dbg !14
  %t.1406 = add i32 %t.1404, %t.1405, !dbg !14
  store i32 %t.1406, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1407 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1408 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1407, i32 1, i32 31), !dbg !14
  %t.1409 = add i32 %t.1407, %t.1408, !dbg !14
  store i32 %t.1409, ptr %krn.lane.acc.1155.slot, !dbg !14
  %t.1410 = lshr i32 %t.1154, 5, !dbg !14
  %t.1411 = and i32 %t.1154, 31, !dbg !14
  %t.1412 = icmp eq i32 %t.1411, 0, !dbg !14
  br i1 %t.1412, label %lane.lead.1413, label %lane.merged.1414, !dbg !14
lane.lead.1413:
  %t.1415 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.1410, !dbg !14
  %t.1416 = load i32, ptr %krn.lane.acc.1155.slot, !dbg !14
  store i32 %t.1416, ptr addrspace(3) %t.1415, align 4, !dbg !14
  br label %lane.merged.1414, !dbg !14
lane.merged.1414:
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.1417 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !14
  %t.1418 = load i32, ptr addrspace(3) %t.1417, align 4, !dbg !14
  %t.1419 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !14
  %t.1420 = load i32, ptr addrspace(3) %t.1419, align 4, !dbg !14
  %t.1421 = add i32 %t.1418, %t.1420, !dbg !14
  %t.1422 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !14
  %t.1423 = load i32, ptr addrspace(3) %t.1422, align 4, !dbg !14
  %t.1424 = add i32 %t.1421, %t.1423, !dbg !14
  %t.1425 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !14
  %t.1426 = load i32, ptr addrspace(3) %t.1425, align 4, !dbg !14
  %t.1427 = add i32 %t.1424, %t.1426, !dbg !14
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.1428 = icmp ne i32 %t.1427, 0, !dbg !14
  %t.1429 = select i1 %t.1428, float %t.1142, float 0x0000000000000000, !dbg !14
  %t.1430 = mul i64 %t.839, 1, !dbg !14
  %t.1431 = add i64 %t.1430, %t.846, !dbg !14
  %t.1432 = getelementptr float, ptr addrspace(5) %krn.table.832.local, i64 %t.1431, !dbg !14
  store float %t.1429, ptr addrspace(5) %t.1432, align 4, !dbg !14
  %t.1433 = getelementptr i1, ptr addrspace(5) %krn.table.832.valid.local, i64 %t.1431, !dbg !14
  store i1 %t.1428, ptr addrspace(5) %t.1433, align 1, !dbg !14
  %t.1434 = load i64, ptr %krn.tile.axis.840.slot, !dbg !14
  %t.1435 = add i64 %t.1434, 1, !dbg !14
  store i64 %t.1435, ptr %krn.tile.axis.840.slot, !dbg !14
  br label %tile.head.841, !dbg !8
tile.end.843:
  %t.1436 = load i64, ptr %krn.tile.axis.833.slot, !dbg !14
  %t.1437 = add i64 %t.1436, 1, !dbg !14
  store i64 %t.1437, ptr %krn.tile.axis.833.slot, !dbg !14
  br label %tile.head.834, !dbg !8
tile.end.836:
  %t.1438 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.1439 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.1440 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.1441 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.1442 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.1443 = mul i32 %t.1439, %t.1441, !dbg !14
  %t.1444 = mul i32 %t.1440, %t.1441, !dbg !14
  %t.1445 = mul i32 %t.1444, %t.1442, !dbg !14
  %t.1446 = add i32 %t.1438, %t.1443, !dbg !14
  %t.1447 = add i32 %t.1446, %t.1445, !dbg !14
  %t.1448 = zext i32 %t.1447 to i64, !dbg !14
  store i64 0, ptr %krn.count.1449.slot, !dbg !14
  br label %count.head.1450, !dbg !14
count.head.1450:
  %t.1453 = load i64, ptr %krn.count.1449.slot, !dbg !14
  %t.1454 = icmp slt i64 %t.1453, 1, !dbg !14
  br i1 %t.1454, label %count.body.1451, label %count.end.1452, !dbg !14
count.body.1451:
  %t.1455 = load i64, ptr %krn.count.1449.slot, !dbg !14
  %t.1456 = mul i64 %t.1455, 128, !dbg !14
  %t.1457 = add i64 %t.1448, %t.1456, !dbg !14
  %t.1458 = icmp ult i64 %t.1457, 4, !dbg !14
  %t.1459 = select i1 %t.1458, i64 %t.1457, i64 3, !dbg !14
  %t.1460 = urem i64 %t.1459, 1, !dbg !14
  %t.1461 = udiv i64 %t.1459, 1, !dbg !14
  %t.1462 = getelementptr float, ptr addrspace(5) %s.local, i64 %t.1455, !dbg !14
  %t.1463 = getelementptr i1, ptr addrspace(5) %s.valid.local, i64 %t.1455, !dbg !14
  %t.1464 = load float, ptr addrspace(5) %t.1462, align 4, !dbg !14
  %t.1465 = load i1, ptr addrspace(5) %t.1463, align 1, !dbg !14
  %t.1466 = getelementptr float, ptr addrspace(5) %m.local, i64 %t.1455, !dbg !14
  %t.1467 = getelementptr i1, ptr addrspace(5) %m.valid.local, i64 %t.1455, !dbg !14
  %t.1468 = load float, ptr addrspace(5) %t.1466, align 4, !dbg !14
  %t.1469 = load i1, ptr addrspace(5) %t.1467, align 1, !dbg !14
  %t.1470 = getelementptr float, ptr addrspace(5) %m_new.local, i64 %t.1455, !dbg !14
  %t.1471 = getelementptr i1, ptr addrspace(5) %m_new.valid.local, i64 %t.1455, !dbg !14
  %t.1472 = load float, ptr addrspace(5) %t.1470, align 4, !dbg !14
  %t.1473 = load i1, ptr addrspace(5) %t.1471, align 1, !dbg !14
  %t.1474 = fsub float %t.1468, %t.1472, !dbg !14
  %t.1475 = and i1 %t.1469, %t.1473, !dbg !14
  %t.1476 = call float @__nv_expf(float %t.1474), !dbg !14
  %t.1477 = fmul float %t.1464, %t.1476, !dbg !14
  %t.1478 = and i1 %t.1465, %t.1475, !dbg !14
  %t.1479 = mul i64 %t.1461, 1, !dbg !14
  %t.1480 = add i64 %t.1479, 0, !dbg !14
  %t.1481 = getelementptr float, ptr addrspace(5) %krn.table.832.local, i64 %t.1480, !dbg !14
  %t.1482 = getelementptr i1, ptr addrspace(5) %krn.table.832.valid.local, i64 %t.1480, !dbg !14
  %t.1483 = load float, ptr addrspace(5) %t.1481, align 4, !dbg !14
  %t.1484 = load i1, ptr addrspace(5) %t.1482, align 1, !dbg !14
  %t.1485 = fadd float %t.1477, %t.1483, !dbg !14
  %t.1486 = and i1 %t.1478, %t.1484, !dbg !14
  %t.1487 = getelementptr float, ptr addrspace(5) %s.local, i64 %t.1455, !dbg !14
  store float %t.1485, ptr addrspace(5) %t.1487, align 4, !dbg !14
  %t.1488 = getelementptr i1, ptr addrspace(5) %s.valid.local, i64 %t.1455, !dbg !14
  store i1 %t.1486, ptr addrspace(5) %t.1488, align 1, !dbg !14
  %t.1489 = load i64, ptr %krn.count.1449.slot, !dbg !14
  %t.1490 = add i64 %t.1489, 1, !dbg !14
  store i64 %t.1490, ptr %krn.count.1449.slot, !dbg !14
  br label %count.head.1450, !dbg !8
count.end.1452:
  %t.1491 = load i64, ptr %m_new.box0.low.slot, !dbg !15
  %t.1492 = load i64, ptr %m_new.box0.high.slot, !dbg !15
  %t.1493 = load i64, ptr %m_new.box1.low.slot, !dbg !15
  %t.1494 = load i64, ptr %m_new.box1.high.slot, !dbg !15
  store i64 %t.1491, ptr %m.box0.low.slot, !dbg !15
  store i64 %t.1492, ptr %m.box0.high.slot, !dbg !15
  store i64 %t.1493, ptr %m.box1.low.slot, !dbg !15
  store i64 %t.1494, ptr %m.box1.high.slot, !dbg !15
  %t.1495 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %t.1496 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !15
  %t.1497 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !15
  %t.1498 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !15
  %t.1499 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !15
  %t.1500 = mul i32 %t.1496, %t.1498, !dbg !15
  %t.1501 = mul i32 %t.1497, %t.1498, !dbg !15
  %t.1502 = mul i32 %t.1501, %t.1499, !dbg !15
  %t.1503 = add i32 %t.1495, %t.1500, !dbg !15
  %t.1504 = add i32 %t.1503, %t.1502, !dbg !15
  %t.1505 = zext i32 %t.1504 to i64, !dbg !15
  store i64 0, ptr %krn.count.1506.slot, !dbg !15
  br label %count.head.1507, !dbg !15
count.head.1507:
  %t.1510 = load i64, ptr %krn.count.1506.slot, !dbg !15
  %t.1511 = icmp slt i64 %t.1510, 1, !dbg !15
  br i1 %t.1511, label %count.body.1508, label %count.end.1509, !dbg !15
count.body.1508:
  %t.1512 = load i64, ptr %krn.count.1506.slot, !dbg !15
  %t.1513 = mul i64 %t.1512, 128, !dbg !15
  %t.1514 = add i64 %t.1505, %t.1513, !dbg !15
  %t.1515 = icmp ult i64 %t.1514, 4, !dbg !15
  %t.1516 = select i1 %t.1515, i64 %t.1514, i64 3, !dbg !15
  %t.1517 = urem i64 %t.1516, 1, !dbg !15
  %t.1518 = udiv i64 %t.1516, 1, !dbg !15
  %t.1519 = getelementptr float, ptr addrspace(5) %m_new.local, i64 %t.1512, !dbg !15
  %t.1520 = getelementptr i1, ptr addrspace(5) %m_new.valid.local, i64 %t.1512, !dbg !15
  %t.1521 = load float, ptr addrspace(5) %t.1519, align 4, !dbg !15
  %t.1522 = load i1, ptr addrspace(5) %t.1520, align 1, !dbg !15
  %t.1523 = getelementptr float, ptr addrspace(5) %m.local, i64 %t.1512, !dbg !15
  store float %t.1521, ptr addrspace(5) %t.1523, align 4, !dbg !15
  %t.1524 = getelementptr i1, ptr addrspace(5) %m.valid.local, i64 %t.1512, !dbg !15
  store i1 %t.1522, ptr addrspace(5) %t.1524, align 1, !dbg !15
  %t.1525 = load i64, ptr %krn.count.1506.slot, !dbg !15
  %t.1526 = add i64 %t.1525, 1, !dbg !15
  store i64 %t.1526, ptr %krn.count.1506.slot, !dbg !15
  br label %count.head.1507, !dbg !8
count.end.1509:
  %t.1527 = load i64, ptr %krn.count.58.slot, !dbg !15
  %t.1528 = add i64 %t.1527, 1024, !dbg !15
  store i64 %t.1528, ptr %krn.count.58.slot, !dbg !15
  br label %for.head.59, !dbg !15
for.end.61:
  store i64 0, ptr %krn.count.1529.slot, !dbg !16
  br label %for.head.1530, !dbg !16
for.head.1530:
  %t.1533 = load i64, ptr %krn.count.1529.slot, !dbg !16
  %t.1534 = icmp slt i64 %t.1533, %x_n1, !dbg !16
  br i1 %t.1534, label %for.body.1531, label %for.end.1532, !dbg !16
for.body.1531:
  %t.1535 = load i64, ptr %krn.count.1529.slot, !dbg !16
  store i64 %t.1535, ptr %cs_start_2.slot, !dbg !16
  call void @llvm.nvvm.barrier0(), !dbg !17
  %t.1537 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !17
  %t.1538 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !17
  %t.1539 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !17
  %t.1540 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !17
  %t.1541 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !17
  %t.1542 = mul i32 %t.1538, %t.1540, !dbg !17
  %t.1543 = mul i32 %t.1539, %t.1540, !dbg !17
  %t.1544 = mul i32 %t.1543, %t.1541, !dbg !17
  %t.1545 = add i32 %t.1537, %t.1542, !dbg !17
  %t.1546 = add i32 %t.1545, %t.1544, !dbg !17
  %t.1547 = zext i32 %t.1546 to i64, !dbg !17
  store i64 0, ptr %krn.count.1548.slot, !dbg !17
  br label %count.head.1549, !dbg !17
count.head.1549:
  %t.1552 = load i64, ptr %krn.count.1548.slot, !dbg !17
  %t.1553 = icmp slt i64 %t.1552, 1, !dbg !17
  br i1 %t.1553, label %count.body.1550, label %count.end.1551, !dbg !17
count.body.1550:
  %t.1554 = load i64, ptr %krn.count.1548.slot, !dbg !17
  %t.1555 = mul i64 %t.1554, 128, !dbg !17
  %t.1556 = add i64 %t.1547, %t.1555, !dbg !17
  %t.1557 = icmp ult i64 %t.1556, 4, !dbg !17
  %t.1558 = select i1 %t.1557, i64 %t.1556, i64 3, !dbg !17
  %t.1559 = urem i64 %t.1558, 1, !dbg !17
  %t.1560 = udiv i64 %t.1558, 1, !dbg !17
  %t.1561 = getelementptr float, ptr addrspace(5) %m.local, i64 %t.1554, !dbg !17
  %t.1562 = getelementptr i1, ptr addrspace(5) %m.valid.local, i64 %t.1554, !dbg !17
  %t.1563 = load float, ptr addrspace(5) %t.1561, align 4, !dbg !17
  %t.1564 = load i1, ptr addrspace(5) %t.1562, align 1, !dbg !17
  br i1 %t.1557, label %stage.store.1565, label %stage.skip.1566, !dbg !17
stage.store.1565:
  %t.1567 = mul i64 %t.1560, 16, !dbg !17
  %t.1568 = mul i64 %t.1559, 4, !dbg !17
  %t.1569 = add i64 %t.1567, %t.1568, !dbg !17
  %t.1570 = lshr i64 %t.1569, 2, !dbg !17
  %t.1571 = and i64 %t.1569, 3, !dbg !17
  %t.1572 = shl i64 %t.1570, 2, !dbg !17
  %t.1573 = add i64 %t.1572, %t.1571, !dbg !17
  %t.1574 = getelementptr i8, ptr addrspace(3) @krn.stage.1536, i64 %t.1573, !dbg !17
  store float %t.1563, ptr addrspace(3) %t.1574, align 4, !dbg !17
  %t.1575 = mul i64 %t.1560, 16, !dbg !17
  %t.1576 = mul i64 %t.1559, 4, !dbg !17
  %t.1577 = add i64 %t.1575, %t.1576, !dbg !17
  %t.1578 = lshr i64 %t.1577, 2, !dbg !17
  %t.1579 = and i64 %t.1577, 3, !dbg !17
  %t.1580 = shl i64 %t.1578, 2, !dbg !17
  %t.1581 = add i64 %t.1580, %t.1579, !dbg !17
  %t.1582 = getelementptr i8, ptr addrspace(3) @krn.stage.1536.valid, i64 %t.1581, !dbg !17
  store i1 %t.1564, ptr addrspace(3) %t.1582, align 1, !dbg !17
  br label %stage.skip.1566, !dbg !17
stage.skip.1566:
  %t.1583 = load i64, ptr %krn.count.1548.slot, !dbg !17
  %t.1584 = add i64 %t.1583, 1, !dbg !17
  store i64 %t.1584, ptr %krn.count.1548.slot, !dbg !17
  br label %count.head.1549, !dbg !8
count.end.1551:
  call void @llvm.nvvm.barrier0(), !dbg !17
  call void @llvm.nvvm.barrier0(), !dbg !17
  %t.1586 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !17
  %t.1587 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !17
  %t.1588 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !17
  %t.1589 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !17
  %t.1590 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !17
  %t.1591 = mul i32 %t.1587, %t.1589, !dbg !17
  %t.1592 = mul i32 %t.1588, %t.1589, !dbg !17
  %t.1593 = mul i32 %t.1592, %t.1590, !dbg !17
  %t.1594 = add i32 %t.1586, %t.1591, !dbg !17
  %t.1595 = add i32 %t.1594, %t.1593, !dbg !17
  %t.1596 = zext i32 %t.1595 to i64, !dbg !17
  store i64 0, ptr %krn.count.1597.slot, !dbg !17
  br label %count.head.1598, !dbg !17
count.head.1598:
  %t.1601 = load i64, ptr %krn.count.1597.slot, !dbg !17
  %t.1602 = icmp slt i64 %t.1601, 1, !dbg !17
  br i1 %t.1602, label %count.body.1599, label %count.end.1600, !dbg !17
count.body.1599:
  %t.1603 = load i64, ptr %krn.count.1597.slot, !dbg !17
  %t.1604 = mul i64 %t.1603, 128, !dbg !17
  %t.1605 = add i64 %t.1596, %t.1604, !dbg !17
  %t.1606 = icmp ult i64 %t.1605, 4, !dbg !17
  %t.1607 = select i1 %t.1606, i64 %t.1605, i64 3, !dbg !17
  %t.1608 = urem i64 %t.1607, 1, !dbg !17
  %t.1609 = udiv i64 %t.1607, 1, !dbg !17
  %t.1610 = getelementptr float, ptr addrspace(5) %s.local, i64 %t.1603, !dbg !17
  %t.1611 = getelementptr i1, ptr addrspace(5) %s.valid.local, i64 %t.1603, !dbg !17
  %t.1612 = load float, ptr addrspace(5) %t.1610, align 4, !dbg !17
  %t.1613 = load i1, ptr addrspace(5) %t.1611, align 1, !dbg !17
  br i1 %t.1606, label %stage.store.1614, label %stage.skip.1615, !dbg !17
stage.store.1614:
  %t.1616 = mul i64 %t.1609, 16, !dbg !17
  %t.1617 = mul i64 %t.1608, 4, !dbg !17
  %t.1618 = add i64 %t.1616, %t.1617, !dbg !17
  %t.1619 = lshr i64 %t.1618, 2, !dbg !17
  %t.1620 = and i64 %t.1618, 3, !dbg !17
  %t.1621 = shl i64 %t.1619, 2, !dbg !17
  %t.1622 = add i64 %t.1621, %t.1620, !dbg !17
  %t.1623 = getelementptr i8, ptr addrspace(3) @krn.stage.1585, i64 %t.1622, !dbg !17
  store float %t.1612, ptr addrspace(3) %t.1623, align 4, !dbg !17
  %t.1624 = mul i64 %t.1609, 16, !dbg !17
  %t.1625 = mul i64 %t.1608, 4, !dbg !17
  %t.1626 = add i64 %t.1624, %t.1625, !dbg !17
  %t.1627 = lshr i64 %t.1626, 2, !dbg !17
  %t.1628 = and i64 %t.1626, 3, !dbg !17
  %t.1629 = shl i64 %t.1627, 2, !dbg !17
  %t.1630 = add i64 %t.1629, %t.1628, !dbg !17
  %t.1631 = getelementptr i8, ptr addrspace(3) @krn.stage.1585.valid, i64 %t.1630, !dbg !17
  store i1 %t.1613, ptr addrspace(3) %t.1631, align 1, !dbg !17
  br label %stage.skip.1615, !dbg !17
stage.skip.1615:
  %t.1632 = load i64, ptr %krn.count.1597.slot, !dbg !17
  %t.1633 = add i64 %t.1632, 1, !dbg !17
  store i64 %t.1633, ptr %krn.count.1597.slot, !dbg !17
  br label %count.head.1598, !dbg !8
count.end.1600:
  call void @llvm.nvvm.barrier0(), !dbg !17
  %t.1634 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !17
  %t.1635 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !17
  %t.1636 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !17
  %t.1637 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !17
  %t.1638 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !17
  %t.1639 = mul i32 %t.1635, %t.1637, !dbg !17
  %t.1640 = mul i32 %t.1636, %t.1637, !dbg !17
  %t.1641 = mul i32 %t.1640, %t.1638, !dbg !17
  %t.1642 = add i32 %t.1634, %t.1639, !dbg !17
  %t.1643 = add i32 %t.1642, %t.1641, !dbg !17
  %t.1644 = zext i32 %t.1643 to i64, !dbg !17
  store i64 0, ptr %krn.count.1645.slot, !dbg !17
  br label %count.head.1646, !dbg !17
count.head.1646:
  %t.1649 = load i64, ptr %krn.count.1645.slot, !dbg !17
  %t.1650 = icmp slt i64 %t.1649, 32, !dbg !17
  br i1 %t.1650, label %count.body.1647, label %count.end.1648, !dbg !17
count.body.1647:
  %t.1651 = load i64, ptr %krn.count.1645.slot, !dbg !17
  %t.1652 = mul i64 %t.1651, 128, !dbg !17
  %t.1653 = add i64 %t.1644, %t.1652, !dbg !17
  %t.1654 = icmp ult i64 %t.1653, 4096, !dbg !17
  %t.1655 = select i1 %t.1654, i64 %t.1653, i64 4095, !dbg !17
  %t.1656 = urem i64 %t.1655, 1024, !dbg !17
  %t.1657 = udiv i64 %t.1655, 1024, !dbg !17
  %t.1658 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !17
  %t.1659 = zext i32 %t.1658 to i64, !dbg !17
  %t.1660 = mul i64 %t.1659, 4, !dbg !17
  %t.1661 = add i64 %t.1660, %t.1657, !dbg !17
  %t.1662 = icmp ult i64 %t.1661, %x_n0, !dbg !17
  %t.1663 = load i64, ptr %cs_start_2.slot, !dbg !17
  %t.1664 = add i64 %t.1663, %t.1656, !dbg !17
  %t.1665 = icmp ult i64 %t.1664, %x_n1, !dbg !17
  %t.1666 = and i1 %t.1662, %t.1665, !dbg !17
  %t.1670 = load i1, ptr %krn.failed.slot, !dbg !17
  %t.1671 = load i1, ptr %krn.masked.slot, !dbg !17
  %t.1672 = or i1 %t.1670, %t.1671, !dbg !17
  br i1 %t.1672, label %suppressed.1668, label %unfailed.1667, !dbg !17
unfailed.1667:
  br i1 %t.1666, label %tile.load.1673, label %tile.miss.1674, !dbg !17
tile.load.1673:
  %t.1676 = mul i64 %t.1661, %x_s0, !dbg !17
  %t.1677 = add i64 %x_off, %t.1676, !dbg !17
  %t.1678 = mul i64 %t.1664, %x_s1, !dbg !17
  %t.1679 = add i64 %t.1677, %t.1678, !dbg !17
  %t.1680 = getelementptr float, ptr addrspace(1) %x, i64 %t.1679, !dbg !17
  %t.1681 = load float, ptr addrspace(1) %t.1680, align 4, !dbg !17
  br label %tile.end.1675, !dbg !17
tile.miss.1674:
  br label %tile.end.1675, !dbg !17
tile.end.1675:
  %t.1682 = phi float [ %t.1681, %tile.load.1673 ], [ 0x0000000000000000, %tile.miss.1674 ], !dbg !17
  br label %joined.1669, !dbg !17
suppressed.1668:
  br label %joined.1669, !dbg !17
joined.1669:
  %t.1683 = phi float [ %t.1682, %tile.end.1675 ], [ 0x0000000000000000, %suppressed.1668 ], !dbg !17
  %t.1684 = mul i64 %t.1657, 16, !dbg !17
  %t.1685 = mul i64 0, 4, !dbg !17
  %t.1686 = add i64 %t.1684, %t.1685, !dbg !17
  %t.1687 = lshr i64 %t.1686, 2, !dbg !17
  %t.1688 = and i64 %t.1686, 3, !dbg !17
  %t.1689 = shl i64 %t.1687, 2, !dbg !17
  %t.1690 = add i64 %t.1689, %t.1688, !dbg !17
  %t.1691 = getelementptr i8, ptr addrspace(3) @krn.stage.1536, i64 %t.1690, !dbg !17
  %t.1692 = load float, ptr addrspace(3) %t.1691, align 4, !dbg !17
  %t.1693 = mul i64 %t.1657, 16, !dbg !17
  %t.1694 = mul i64 0, 4, !dbg !17
  %t.1695 = add i64 %t.1693, %t.1694, !dbg !17
  %t.1696 = lshr i64 %t.1695, 2, !dbg !17
  %t.1697 = and i64 %t.1695, 3, !dbg !17
  %t.1698 = shl i64 %t.1696, 2, !dbg !17
  %t.1699 = add i64 %t.1698, %t.1697, !dbg !17
  %t.1700 = getelementptr i8, ptr addrspace(3) @krn.stage.1536.valid, i64 %t.1699, !dbg !17
  %t.1701 = load i1, ptr addrspace(3) %t.1700, align 1, !dbg !17
  %t.1702 = fsub float %t.1683, %t.1692, !dbg !17
  %t.1703 = and i1 %t.1666, %t.1701, !dbg !17
  %t.1704 = call float @__nv_expf(float %t.1702), !dbg !17
  %t.1705 = mul i64 %t.1657, 16, !dbg !17
  %t.1706 = mul i64 0, 4, !dbg !17
  %t.1707 = add i64 %t.1705, %t.1706, !dbg !17
  %t.1708 = lshr i64 %t.1707, 2, !dbg !17
  %t.1709 = and i64 %t.1707, 3, !dbg !17
  %t.1710 = shl i64 %t.1708, 2, !dbg !17
  %t.1711 = add i64 %t.1710, %t.1709, !dbg !17
  %t.1712 = getelementptr i8, ptr addrspace(3) @krn.stage.1585, i64 %t.1711, !dbg !17
  %t.1713 = load float, ptr addrspace(3) %t.1712, align 4, !dbg !17
  %t.1714 = mul i64 %t.1657, 16, !dbg !17
  %t.1715 = mul i64 0, 4, !dbg !17
  %t.1716 = add i64 %t.1714, %t.1715, !dbg !17
  %t.1717 = lshr i64 %t.1716, 2, !dbg !17
  %t.1718 = and i64 %t.1716, 3, !dbg !17
  %t.1719 = shl i64 %t.1717, 2, !dbg !17
  %t.1720 = add i64 %t.1719, %t.1718, !dbg !17
  %t.1721 = getelementptr i8, ptr addrspace(3) @krn.stage.1585.valid, i64 %t.1720, !dbg !17
  %t.1722 = load i1, ptr addrspace(3) %t.1721, align 1, !dbg !17
  %t.1723 = fdiv float %t.1704, %t.1713, !dbg !17
  %t.1724 = and i1 %t.1703, %t.1722, !dbg !17
  %t.1725 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !17
  %t.1726 = zext i32 %t.1725 to i64, !dbg !17
  %t.1727 = mul i64 %t.1726, 4, !dbg !17
  %t.1728 = add i64 %t.1727, %t.1657, !dbg !17
  %t.1729 = icmp ult i64 %t.1728, %y_n0, !dbg !17
  %t.1730 = load i64, ptr %cs_start_2.slot, !dbg !17
  %t.1731 = add i64 %t.1730, %t.1656, !dbg !17
  %t.1732 = icmp ult i64 %t.1731, %y_n1, !dbg !17
  %t.1733 = and i1 %t.1724, %t.1654, !dbg !17
  %t.1734 = and i1 %t.1733, %t.1729, !dbg !17
  %t.1735 = and i1 %t.1734, %t.1732, !dbg !17
  br i1 %t.1735, label %guard.taken.1736, label %guard.skip.1737, !dbg !17
guard.taken.1736:
  %t.1740 = load i1, ptr %krn.failed.slot, !dbg !17
  %t.1741 = load i1, ptr %krn.masked.slot, !dbg !17
  %t.1742 = or i1 %t.1740, %t.1741, !dbg !17
  br i1 %t.1742, label %suppressed.1739, label %unfailed.1738, !dbg !17
unfailed.1738:
  %t.1743 = mul i64 %t.1728, %y_s0, !dbg !17
  %t.1744 = add i64 %y_off, %t.1743, !dbg !17
  %t.1745 = mul i64 %t.1731, %y_s1, !dbg !17
  %t.1746 = add i64 %t.1744, %t.1745, !dbg !17
  %t.1747 = getelementptr float, ptr addrspace(1) %y, i64 %t.1746, !dbg !17
  store float %t.1723, ptr addrspace(1) %t.1747, align 4, !dbg !17
  br label %suppressed.1739, !dbg !17
suppressed.1739:
  br label %guard.skip.1737, !dbg !17
guard.skip.1737:
  %t.1748 = load i64, ptr %krn.count.1645.slot, !dbg !17
  %t.1749 = add i64 %t.1748, 1, !dbg !17
  store i64 %t.1749, ptr %krn.count.1645.slot, !dbg !17
  br label %count.head.1646, !dbg !8
count.end.1648:
  %t.1750 = load i64, ptr %krn.count.1529.slot, !dbg !17
  %t.1751 = add i64 %t.1750, 1024, !dbg !17
  store i64 %t.1751, ptr %krn.count.1529.slot, !dbg !17
  br label %for.head.1530, !dbg !17
for.end.1532:
  br label %return, !dbg !6
return:
  %t.1754 = load i1, ptr %krn.failed.slot, !dbg !6
  br i1 %t.1754, label %report.1752, label %done.1753, !dbg !6
report.1752:
  %t.1755 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !6
  %t.1756 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !6
  %t.1757 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !6
  %t.1758 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x(), !dbg !6
  %t.1759 = call i32 @llvm.nvvm.read.ptx.sreg.nctaid.y(), !dbg !6
  %t.1760 = mul i32 %t.1756, %t.1758, !dbg !6
  %t.1761 = mul i32 %t.1757, %t.1758, !dbg !6
  %t.1762 = mul i32 %t.1761, %t.1759, !dbg !6
  %t.1763 = add i32 %t.1755, %t.1760, !dbg !6
  %t.1764 = add i32 %t.1763, %t.1762, !dbg !6
  %t.1765 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !6
  %t.1766 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !6
  %t.1767 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !6
  %t.1768 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !6
  %t.1769 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !6
  %t.1770 = mul i32 %t.1766, %t.1768, !dbg !6
  %t.1771 = mul i32 %t.1767, %t.1768, !dbg !6
  %t.1772 = mul i32 %t.1771, %t.1769, !dbg !6
  %t.1773 = add i32 %t.1765, %t.1770, !dbg !6
  %t.1774 = add i32 %t.1773, %t.1772, !dbg !6
  call void @_krn_report(ptr addrspace(1) %krn.err, ptr %krn.record.slot, i32 %t.1764, i32 %t.1774), !dbg !6
  br label %done.1753, !dbg !6
done.1753:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!18}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_023_softmax/_krn_fast.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_023_softmax")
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
!18 = !{ptr @softmax_rows, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
