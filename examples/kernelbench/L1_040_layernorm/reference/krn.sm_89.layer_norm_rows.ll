; krn 0.0.1, kernel layer_norm_rows, target sm_89, as built for the launch
target datalayout = "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"
target triple = "nvptx64-nvidia-cuda"
@krn.lane.partial = internal addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal addrspace(3) global [4 x i32] undef, align 16
@krn.stage.704 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.704.valid = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1306 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1306.valid = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1355 = internal addrspace(3) global [16 x i8] undef, align 16
@krn.stage.1355.valid = internal addrspace(3) global [16 x i8] undef, align 16
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)
declare void @llvm.nvvm.barrier0()
declare float @llvm.sqrt.f32(float)

define ptx_kernel void @layer_norm_rows(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0.arg, i64 %x_s1.arg, i64 %x_off, ptr addrspace(1) noalias nocapture %y, i64 %y_n0, i64 %y_n1, i64 %y_s0, i64 %y_s1, i64 %y_off) !dbg !5 {
krn.entry:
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
  %krn.lane.acc.332.slot = alloca i32, !dbg !6
  %krn.count.570.slot = alloca i64, !dbg !6
  %krn.count.616.slot = alloca i64, !dbg !6
  %variance.box0.low.slot = alloca i64, !dbg !6
  %variance.box0.high.slot = alloca i64, !dbg !6
  %variance.box1.low.slot = alloca i64, !dbg !6
  %variance.box1.high.slot = alloca i64, !dbg !6
  %krn.count.650.slot = alloca i64, !dbg !6
  %cs_start_2.slot = alloca i64, !dbg !6
  %krn.count.667.slot = alloca i64, !dbg !6
  %centered.box0.low.slot = alloca i64, !dbg !6
  %centered.box0.high.slot = alloca i64, !dbg !6
  %centered.box1.low.slot = alloca i64, !dbg !6
  %centered.box1.high.slot = alloca i64, !dbg !6
  %krn.count.716.slot = alloca i64, !dbg !6
  %krn.count.764.slot = alloca i64, !dbg !6
  %krn.tile.axis.851.slot = alloca i64, !dbg !6
  %krn.tile.axis.858.slot = alloca i64, !dbg !6
  %krn.lane.acc.878.slot = alloca float, !dbg !6
  %krn.lane.acc.1053.slot = alloca i32, !dbg !6
  %krn.count.1227.slot = alloca i64, !dbg !6
  %scale.box0.low.slot = alloca i64, !dbg !6
  %scale.box0.high.slot = alloca i64, !dbg !6
  %scale.box1.low.slot = alloca i64, !dbg !6
  %scale.box1.high.slot = alloca i64, !dbg !6
  %krn.count.1273.slot = alloca i64, !dbg !6
  %cs_start_3.slot = alloca i64, !dbg !6
  %krn.count.1299.slot = alloca i64, !dbg !6
  %krn.count.1318.slot = alloca i64, !dbg !6
  %krn.count.1367.slot = alloca i64, !dbg !6
  %krn.count.1415.slot = alloca i64, !dbg !6
  %mean.slot = alloca [1 x float], !dbg !6
  %mean.valid.slot = alloca [1 x i1], !dbg !6
  %krn.table.66.slot = alloca [1 x float], !dbg !6
  %krn.table.66.valid.slot = alloca [1 x i1], !dbg !6
  %variance.slot = alloca [1 x float], !dbg !6
  %variance.valid.slot = alloca [1 x i1], !dbg !6
  %centered.slot = alloca [8 x float], !dbg !6
  %centered.valid.slot = alloca [8 x i1], !dbg !6
  %krn.table.850.slot = alloca [1 x float], !dbg !6
  %krn.table.850.valid.slot = alloca [1 x i1], !dbg !6
  %scale.slot = alloca [1 x float], !dbg !6
  %scale.valid.slot = alloca [1 x i1], !dbg !6
  %mean.local = addrspacecast ptr %mean.slot to ptr addrspace(5), !dbg !6
  %mean.valid.local = addrspacecast ptr %mean.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.66.local = addrspacecast ptr %krn.table.66.slot to ptr addrspace(5), !dbg !6
  %krn.table.66.valid.local = addrspacecast ptr %krn.table.66.valid.slot to ptr addrspace(5), !dbg !6
  %variance.local = addrspacecast ptr %variance.slot to ptr addrspace(5), !dbg !6
  %variance.valid.local = addrspacecast ptr %variance.valid.slot to ptr addrspace(5), !dbg !6
  %centered.local = addrspacecast ptr %centered.slot to ptr addrspace(5), !dbg !6
  %centered.valid.local = addrspacecast ptr %centered.valid.slot to ptr addrspace(5), !dbg !6
  %krn.table.850.local = addrspacecast ptr %krn.table.850.slot to ptr addrspace(5), !dbg !6
  %krn.table.850.valid.local = addrspacecast ptr %krn.table.850.valid.slot to ptr addrspace(5), !dbg !6
  %scale.local = addrspacecast ptr %scale.slot to ptr addrspace(5), !dbg !6
  %scale.valid.local = addrspacecast ptr %scale.valid.slot to ptr addrspace(5), !dbg !6
  store i64 0, ptr %mean.box0.low.slot, !dbg !7
  store i64 1, ptr %mean.box0.high.slot, !dbg !7
  store i64 0, ptr %mean.box1.low.slot, !dbg !7
  store i64 1, ptr %mean.box1.high.slot, !dbg !7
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
  %t.21 = icmp ult i64 %t.20, 1, !dbg !7
  %t.22 = select i1 %t.21, i64 %t.20, i64 0, !dbg !7
  %t.23 = urem i64 %t.22, 1, !dbg !7
  %t.24 = udiv i64 %t.22, 1, !dbg !7
  %t.25 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.18, !dbg !7
  store float 0x0000000000000000, ptr addrspace(5) %t.25, align 4, !dbg !7
  %t.26 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.18, !dbg !7
  store i1 true, ptr addrspace(5) %t.26, align 1, !dbg !7
  %t.27 = load i64, ptr %krn.count.12.slot, !dbg !7
  %t.28 = add i64 %t.27, 1, !dbg !7
  store i64 %t.28, ptr %krn.count.12.slot, !dbg !7
  br label %count.head.13, !dbg !8
count.end.15:
  store i64 0, ptr %krn.count.29.slot, !dbg !9
  br label %for.head.30, !dbg !9
for.head.30:
  %t.33 = load i64, ptr %krn.count.29.slot, !dbg !9
  %t.34 = icmp slt i64 %t.33, %x_n1, !dbg !9
  br i1 %t.34, label %for.body.31, label %for.end.32, !dbg !9
for.body.31:
  %t.35 = load i64, ptr %krn.count.29.slot, !dbg !9
  store i64 %t.35, ptr %cs_start.slot, !dbg !9
  %t.36 = load i64, ptr %mean.box0.low.slot, !dbg !10
  %t.37 = load i64, ptr %mean.box0.high.slot, !dbg !10
  %t.38 = load i64, ptr %mean.box1.low.slot, !dbg !10
  %t.39 = load i64, ptr %mean.box1.high.slot, !dbg !10
  %t.40 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.41 = zext i32 %t.40 to i64, !dbg !10
  %t.42 = mul i64 %t.41, 1, !dbg !10
  %t.43 = icmp slt i64 %t.42, 0, !dbg !10
  %t.44 = sub i64 0, %t.42, !dbg !10
  %t.45 = select i1 %t.43, i64 %t.44, i64 0, !dbg !10
  %t.46 = sub i64 %x_n0, %t.42, !dbg !10
  %t.47 = icmp slt i64 1, %t.46, !dbg !10
  %t.48 = select i1 %t.47, i64 1, i64 %t.46, !dbg !10
  %t.49 = load i64, ptr %cs_start.slot, !dbg !10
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
  store i64 %t.59, ptr %mean.box0.low.slot, !dbg !10
  store i64 %t.61, ptr %mean.box0.high.slot, !dbg !10
  store i64 %t.63, ptr %mean.box1.low.slot, !dbg !10
  store i64 %t.65, ptr %mean.box1.high.slot, !dbg !10
  store i64 0, ptr %krn.tile.axis.67.slot, !dbg !10
  br label %tile.head.68, !dbg !10
tile.head.68:
  %t.71 = load i64, ptr %krn.tile.axis.67.slot, !dbg !10
  %t.72 = icmp slt i64 %t.71, 1, !dbg !10
  br i1 %t.72, label %tile.body.69, label %tile.end.70, !dbg !10
tile.body.69:
  %t.73 = load i64, ptr %krn.tile.axis.67.slot, !dbg !10
  store i64 0, ptr %krn.tile.axis.74.slot, !dbg !10
  br label %tile.head.75, !dbg !10
tile.head.75:
  %t.78 = load i64, ptr %krn.tile.axis.74.slot, !dbg !10
  %t.79 = icmp slt i64 %t.78, 1, !dbg !10
  br i1 %t.79, label %tile.body.76, label %tile.end.77, !dbg !10
tile.body.76:
  %t.80 = load i64, ptr %krn.tile.axis.74.slot, !dbg !10
  %t.81 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.82 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.83 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.84 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.85 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.86 = mul i32 %t.82, %t.84, !dbg !10
  %t.87 = mul i32 %t.83, %t.84, !dbg !10
  %t.88 = mul i32 %t.87, %t.85, !dbg !10
  %t.89 = add i32 %t.81, %t.86, !dbg !10
  %t.90 = add i32 %t.89, %t.88, !dbg !10
  %t.91 = zext i32 %t.90 to i64, !dbg !10
  %t.92 = trunc i64 %t.91 to i32, !dbg !10
  store float 0x8000000000000000, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.94 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.95 = zext i32 %t.94 to i64, !dbg !10
  %t.96 = mul i64 %t.95, 1, !dbg !10
  %t.97 = add i64 %t.96, %t.73, !dbg !10
  %t.98 = icmp ult i64 %t.97, %x_n0, !dbg !10
  %t.99 = load i64, ptr %cs_start.slot, !dbg !10
  %t.100 = add i64 %t.99, %t.91, !dbg !10
  %t.101 = icmp ult i64 %t.100, %x_n1, !dbg !10
  %t.102 = and i1 %t.98, %t.101, !dbg !10
  br i1 %t.102, label %tile.load.103, label %tile.miss.104, !dbg !10
tile.load.103:
  %t.106 = mul i64 %t.97, %x_s0, !dbg !10
  %t.107 = add i64 %x_off, %t.106, !dbg !10
  %t.108 = mul i64 %t.100, %x_s1, !dbg !10
  %t.109 = add i64 %t.107, %t.108, !dbg !10
  %t.110 = getelementptr float, ptr addrspace(1) %x, i64 %t.109, !dbg !10
  %t.111 = load float, ptr addrspace(1) %t.110, align 4, !dbg !10
  br label %tile.end.105, !dbg !10
tile.miss.104:
  br label %tile.end.105, !dbg !10
tile.end.105:
  %t.112 = phi float [ %t.111, %tile.load.103 ], [ 0x0000000000000000, %tile.miss.104 ], !dbg !10
  %t.113 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.114 = fadd float %t.113, %t.112, !dbg !10
  %t.115 = select i1 %t.102, float %t.114, float %t.113, !dbg !10
  store float %t.115, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.116 = add i64 %t.91, 128, !dbg !10
  %t.117 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.118 = zext i32 %t.117 to i64, !dbg !10
  %t.119 = mul i64 %t.118, 1, !dbg !10
  %t.120 = add i64 %t.119, %t.73, !dbg !10
  %t.121 = icmp ult i64 %t.120, %x_n0, !dbg !10
  %t.122 = load i64, ptr %cs_start.slot, !dbg !10
  %t.123 = add i64 %t.122, %t.116, !dbg !10
  %t.124 = icmp ult i64 %t.123, %x_n1, !dbg !10
  %t.125 = and i1 %t.121, %t.124, !dbg !10
  br i1 %t.125, label %tile.load.126, label %tile.miss.127, !dbg !10
tile.load.126:
  %t.129 = mul i64 %t.120, %x_s0, !dbg !10
  %t.130 = add i64 %x_off, %t.129, !dbg !10
  %t.131 = mul i64 %t.123, %x_s1, !dbg !10
  %t.132 = add i64 %t.130, %t.131, !dbg !10
  %t.133 = getelementptr float, ptr addrspace(1) %x, i64 %t.132, !dbg !10
  %t.134 = load float, ptr addrspace(1) %t.133, align 4, !dbg !10
  br label %tile.end.128, !dbg !10
tile.miss.127:
  br label %tile.end.128, !dbg !10
tile.end.128:
  %t.135 = phi float [ %t.134, %tile.load.126 ], [ 0x0000000000000000, %tile.miss.127 ], !dbg !10
  %t.136 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.137 = fadd float %t.136, %t.135, !dbg !10
  %t.138 = select i1 %t.125, float %t.137, float %t.136, !dbg !10
  store float %t.138, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.139 = add i64 %t.91, 256, !dbg !10
  %t.140 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.141 = zext i32 %t.140 to i64, !dbg !10
  %t.142 = mul i64 %t.141, 1, !dbg !10
  %t.143 = add i64 %t.142, %t.73, !dbg !10
  %t.144 = icmp ult i64 %t.143, %x_n0, !dbg !10
  %t.145 = load i64, ptr %cs_start.slot, !dbg !10
  %t.146 = add i64 %t.145, %t.139, !dbg !10
  %t.147 = icmp ult i64 %t.146, %x_n1, !dbg !10
  %t.148 = and i1 %t.144, %t.147, !dbg !10
  br i1 %t.148, label %tile.load.149, label %tile.miss.150, !dbg !10
tile.load.149:
  %t.152 = mul i64 %t.143, %x_s0, !dbg !10
  %t.153 = add i64 %x_off, %t.152, !dbg !10
  %t.154 = mul i64 %t.146, %x_s1, !dbg !10
  %t.155 = add i64 %t.153, %t.154, !dbg !10
  %t.156 = getelementptr float, ptr addrspace(1) %x, i64 %t.155, !dbg !10
  %t.157 = load float, ptr addrspace(1) %t.156, align 4, !dbg !10
  br label %tile.end.151, !dbg !10
tile.miss.150:
  br label %tile.end.151, !dbg !10
tile.end.151:
  %t.158 = phi float [ %t.157, %tile.load.149 ], [ 0x0000000000000000, %tile.miss.150 ], !dbg !10
  %t.159 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.160 = fadd float %t.159, %t.158, !dbg !10
  %t.161 = select i1 %t.148, float %t.160, float %t.159, !dbg !10
  store float %t.161, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.162 = add i64 %t.91, 384, !dbg !10
  %t.163 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.164 = zext i32 %t.163 to i64, !dbg !10
  %t.165 = mul i64 %t.164, 1, !dbg !10
  %t.166 = add i64 %t.165, %t.73, !dbg !10
  %t.167 = icmp ult i64 %t.166, %x_n0, !dbg !10
  %t.168 = load i64, ptr %cs_start.slot, !dbg !10
  %t.169 = add i64 %t.168, %t.162, !dbg !10
  %t.170 = icmp ult i64 %t.169, %x_n1, !dbg !10
  %t.171 = and i1 %t.167, %t.170, !dbg !10
  br i1 %t.171, label %tile.load.172, label %tile.miss.173, !dbg !10
tile.load.172:
  %t.175 = mul i64 %t.166, %x_s0, !dbg !10
  %t.176 = add i64 %x_off, %t.175, !dbg !10
  %t.177 = mul i64 %t.169, %x_s1, !dbg !10
  %t.178 = add i64 %t.176, %t.177, !dbg !10
  %t.179 = getelementptr float, ptr addrspace(1) %x, i64 %t.178, !dbg !10
  %t.180 = load float, ptr addrspace(1) %t.179, align 4, !dbg !10
  br label %tile.end.174, !dbg !10
tile.miss.173:
  br label %tile.end.174, !dbg !10
tile.end.174:
  %t.181 = phi float [ %t.180, %tile.load.172 ], [ 0x0000000000000000, %tile.miss.173 ], !dbg !10
  %t.182 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.183 = fadd float %t.182, %t.181, !dbg !10
  %t.184 = select i1 %t.171, float %t.183, float %t.182, !dbg !10
  store float %t.184, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.185 = add i64 %t.91, 512, !dbg !10
  %t.186 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.187 = zext i32 %t.186 to i64, !dbg !10
  %t.188 = mul i64 %t.187, 1, !dbg !10
  %t.189 = add i64 %t.188, %t.73, !dbg !10
  %t.190 = icmp ult i64 %t.189, %x_n0, !dbg !10
  %t.191 = load i64, ptr %cs_start.slot, !dbg !10
  %t.192 = add i64 %t.191, %t.185, !dbg !10
  %t.193 = icmp ult i64 %t.192, %x_n1, !dbg !10
  %t.194 = and i1 %t.190, %t.193, !dbg !10
  br i1 %t.194, label %tile.load.195, label %tile.miss.196, !dbg !10
tile.load.195:
  %t.198 = mul i64 %t.189, %x_s0, !dbg !10
  %t.199 = add i64 %x_off, %t.198, !dbg !10
  %t.200 = mul i64 %t.192, %x_s1, !dbg !10
  %t.201 = add i64 %t.199, %t.200, !dbg !10
  %t.202 = getelementptr float, ptr addrspace(1) %x, i64 %t.201, !dbg !10
  %t.203 = load float, ptr addrspace(1) %t.202, align 4, !dbg !10
  br label %tile.end.197, !dbg !10
tile.miss.196:
  br label %tile.end.197, !dbg !10
tile.end.197:
  %t.204 = phi float [ %t.203, %tile.load.195 ], [ 0x0000000000000000, %tile.miss.196 ], !dbg !10
  %t.205 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.206 = fadd float %t.205, %t.204, !dbg !10
  %t.207 = select i1 %t.194, float %t.206, float %t.205, !dbg !10
  store float %t.207, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.208 = add i64 %t.91, 640, !dbg !10
  %t.209 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.210 = zext i32 %t.209 to i64, !dbg !10
  %t.211 = mul i64 %t.210, 1, !dbg !10
  %t.212 = add i64 %t.211, %t.73, !dbg !10
  %t.213 = icmp ult i64 %t.212, %x_n0, !dbg !10
  %t.214 = load i64, ptr %cs_start.slot, !dbg !10
  %t.215 = add i64 %t.214, %t.208, !dbg !10
  %t.216 = icmp ult i64 %t.215, %x_n1, !dbg !10
  %t.217 = and i1 %t.213, %t.216, !dbg !10
  br i1 %t.217, label %tile.load.218, label %tile.miss.219, !dbg !10
tile.load.218:
  %t.221 = mul i64 %t.212, %x_s0, !dbg !10
  %t.222 = add i64 %x_off, %t.221, !dbg !10
  %t.223 = mul i64 %t.215, %x_s1, !dbg !10
  %t.224 = add i64 %t.222, %t.223, !dbg !10
  %t.225 = getelementptr float, ptr addrspace(1) %x, i64 %t.224, !dbg !10
  %t.226 = load float, ptr addrspace(1) %t.225, align 4, !dbg !10
  br label %tile.end.220, !dbg !10
tile.miss.219:
  br label %tile.end.220, !dbg !10
tile.end.220:
  %t.227 = phi float [ %t.226, %tile.load.218 ], [ 0x0000000000000000, %tile.miss.219 ], !dbg !10
  %t.228 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.229 = fadd float %t.228, %t.227, !dbg !10
  %t.230 = select i1 %t.217, float %t.229, float %t.228, !dbg !10
  store float %t.230, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.231 = add i64 %t.91, 768, !dbg !10
  %t.232 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.233 = zext i32 %t.232 to i64, !dbg !10
  %t.234 = mul i64 %t.233, 1, !dbg !10
  %t.235 = add i64 %t.234, %t.73, !dbg !10
  %t.236 = icmp ult i64 %t.235, %x_n0, !dbg !10
  %t.237 = load i64, ptr %cs_start.slot, !dbg !10
  %t.238 = add i64 %t.237, %t.231, !dbg !10
  %t.239 = icmp ult i64 %t.238, %x_n1, !dbg !10
  %t.240 = and i1 %t.236, %t.239, !dbg !10
  br i1 %t.240, label %tile.load.241, label %tile.miss.242, !dbg !10
tile.load.241:
  %t.244 = mul i64 %t.235, %x_s0, !dbg !10
  %t.245 = add i64 %x_off, %t.244, !dbg !10
  %t.246 = mul i64 %t.238, %x_s1, !dbg !10
  %t.247 = add i64 %t.245, %t.246, !dbg !10
  %t.248 = getelementptr float, ptr addrspace(1) %x, i64 %t.247, !dbg !10
  %t.249 = load float, ptr addrspace(1) %t.248, align 4, !dbg !10
  br label %tile.end.243, !dbg !10
tile.miss.242:
  br label %tile.end.243, !dbg !10
tile.end.243:
  %t.250 = phi float [ %t.249, %tile.load.241 ], [ 0x0000000000000000, %tile.miss.242 ], !dbg !10
  %t.251 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.252 = fadd float %t.251, %t.250, !dbg !10
  %t.253 = select i1 %t.240, float %t.252, float %t.251, !dbg !10
  store float %t.253, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.254 = add i64 %t.91, 896, !dbg !10
  %t.255 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.256 = zext i32 %t.255 to i64, !dbg !10
  %t.257 = mul i64 %t.256, 1, !dbg !10
  %t.258 = add i64 %t.257, %t.73, !dbg !10
  %t.259 = icmp ult i64 %t.258, %x_n0, !dbg !10
  %t.260 = load i64, ptr %cs_start.slot, !dbg !10
  %t.261 = add i64 %t.260, %t.254, !dbg !10
  %t.262 = icmp ult i64 %t.261, %x_n1, !dbg !10
  %t.263 = and i1 %t.259, %t.262, !dbg !10
  br i1 %t.263, label %tile.load.264, label %tile.miss.265, !dbg !10
tile.load.264:
  %t.267 = mul i64 %t.258, %x_s0, !dbg !10
  %t.268 = add i64 %x_off, %t.267, !dbg !10
  %t.269 = mul i64 %t.261, %x_s1, !dbg !10
  %t.270 = add i64 %t.268, %t.269, !dbg !10
  %t.271 = getelementptr float, ptr addrspace(1) %x, i64 %t.270, !dbg !10
  %t.272 = load float, ptr addrspace(1) %t.271, align 4, !dbg !10
  br label %tile.end.266, !dbg !10
tile.miss.265:
  br label %tile.end.266, !dbg !10
tile.end.266:
  %t.273 = phi float [ %t.272, %tile.load.264 ], [ 0x0000000000000000, %tile.miss.265 ], !dbg !10
  %t.274 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.275 = fadd float %t.274, %t.273, !dbg !10
  %t.276 = select i1 %t.263, float %t.275, float %t.274, !dbg !10
  store float %t.276, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.277 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.278 = bitcast float %t.277 to i32, !dbg !10
  %t.279 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.278, i32 16, i32 31), !dbg !10
  %t.280 = bitcast i32 %t.279 to float, !dbg !10
  %t.281 = fadd float %t.277, %t.280, !dbg !10
  store float %t.281, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.282 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.283 = bitcast float %t.282 to i32, !dbg !10
  %t.284 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.283, i32 8, i32 31), !dbg !10
  %t.285 = bitcast i32 %t.284 to float, !dbg !10
  %t.286 = fadd float %t.282, %t.285, !dbg !10
  store float %t.286, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.287 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.288 = bitcast float %t.287 to i32, !dbg !10
  %t.289 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.288, i32 4, i32 31), !dbg !10
  %t.290 = bitcast i32 %t.289 to float, !dbg !10
  %t.291 = fadd float %t.287, %t.290, !dbg !10
  store float %t.291, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.292 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.293 = bitcast float %t.292 to i32, !dbg !10
  %t.294 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.293, i32 2, i32 31), !dbg !10
  %t.295 = bitcast i32 %t.294 to float, !dbg !10
  %t.296 = fadd float %t.292, %t.295, !dbg !10
  store float %t.296, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.297 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.298 = bitcast float %t.297 to i32, !dbg !10
  %t.299 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.298, i32 1, i32 31), !dbg !10
  %t.300 = bitcast i32 %t.299 to float, !dbg !10
  %t.301 = fadd float %t.297, %t.300, !dbg !10
  store float %t.301, ptr %krn.lane.acc.93.slot, !dbg !10
  %t.302 = lshr i32 %t.92, 5, !dbg !10
  %t.303 = and i32 %t.92, 31, !dbg !10
  %t.304 = icmp eq i32 %t.303, 0, !dbg !10
  br i1 %t.304, label %lane.lead.305, label %lane.merged.306, !dbg !10
lane.lead.305:
  %t.307 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.302, !dbg !10
  %t.308 = load float, ptr %krn.lane.acc.93.slot, !dbg !10
  store float %t.308, ptr addrspace(3) %t.307, align 4, !dbg !10
  br label %lane.merged.306, !dbg !10
lane.merged.306:
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.309 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !10
  %t.310 = load float, ptr addrspace(3) %t.309, align 4, !dbg !10
  %t.311 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !10
  %t.312 = load float, ptr addrspace(3) %t.311, align 4, !dbg !10
  %t.313 = fadd float %t.310, %t.312, !dbg !10
  %t.314 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !10
  %t.315 = load float, ptr addrspace(3) %t.314, align 4, !dbg !10
  %t.316 = fadd float %t.313, %t.315, !dbg !10
  %t.317 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !10
  %t.318 = load float, ptr addrspace(3) %t.317, align 4, !dbg !10
  %t.319 = fadd float %t.316, %t.318, !dbg !10
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.320 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.321 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.322 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.323 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.324 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.325 = mul i32 %t.321, %t.323, !dbg !10
  %t.326 = mul i32 %t.322, %t.323, !dbg !10
  %t.327 = mul i32 %t.326, %t.324, !dbg !10
  %t.328 = add i32 %t.320, %t.325, !dbg !10
  %t.329 = add i32 %t.328, %t.327, !dbg !10
  %t.330 = zext i32 %t.329 to i64, !dbg !10
  %t.331 = trunc i64 %t.330 to i32, !dbg !10
  store i32 0, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.333 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.334 = zext i32 %t.333 to i64, !dbg !10
  %t.335 = mul i64 %t.334, 1, !dbg !10
  %t.336 = add i64 %t.335, %t.73, !dbg !10
  %t.337 = icmp ult i64 %t.336, %x_n0, !dbg !10
  %t.338 = load i64, ptr %cs_start.slot, !dbg !10
  %t.339 = add i64 %t.338, %t.330, !dbg !10
  %t.340 = icmp ult i64 %t.339, %x_n1, !dbg !10
  %t.341 = and i1 %t.337, %t.340, !dbg !10
  br i1 %t.341, label %tile.load.342, label %tile.miss.343, !dbg !10
tile.load.342:
  %t.345 = mul i64 %t.336, %x_s0, !dbg !10
  %t.346 = add i64 %x_off, %t.345, !dbg !10
  %t.347 = mul i64 %t.339, %x_s1, !dbg !10
  %t.348 = add i64 %t.346, %t.347, !dbg !10
  %t.349 = getelementptr float, ptr addrspace(1) %x, i64 %t.348, !dbg !10
  %t.350 = load float, ptr addrspace(1) %t.349, align 4, !dbg !10
  br label %tile.end.344, !dbg !10
tile.miss.343:
  br label %tile.end.344, !dbg !10
tile.end.344:
  %t.351 = phi float [ %t.350, %tile.load.342 ], [ 0x0000000000000000, %tile.miss.343 ], !dbg !10
  %t.352 = zext i1 %t.341 to i32, !dbg !10
  %t.353 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.354 = add i32 %t.353, %t.352, !dbg !10
  store i32 %t.354, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.355 = add i64 %t.330, 128, !dbg !10
  %t.356 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.357 = zext i32 %t.356 to i64, !dbg !10
  %t.358 = mul i64 %t.357, 1, !dbg !10
  %t.359 = add i64 %t.358, %t.73, !dbg !10
  %t.360 = icmp ult i64 %t.359, %x_n0, !dbg !10
  %t.361 = load i64, ptr %cs_start.slot, !dbg !10
  %t.362 = add i64 %t.361, %t.355, !dbg !10
  %t.363 = icmp ult i64 %t.362, %x_n1, !dbg !10
  %t.364 = and i1 %t.360, %t.363, !dbg !10
  br i1 %t.364, label %tile.load.365, label %tile.miss.366, !dbg !10
tile.load.365:
  %t.368 = mul i64 %t.359, %x_s0, !dbg !10
  %t.369 = add i64 %x_off, %t.368, !dbg !10
  %t.370 = mul i64 %t.362, %x_s1, !dbg !10
  %t.371 = add i64 %t.369, %t.370, !dbg !10
  %t.372 = getelementptr float, ptr addrspace(1) %x, i64 %t.371, !dbg !10
  %t.373 = load float, ptr addrspace(1) %t.372, align 4, !dbg !10
  br label %tile.end.367, !dbg !10
tile.miss.366:
  br label %tile.end.367, !dbg !10
tile.end.367:
  %t.374 = phi float [ %t.373, %tile.load.365 ], [ 0x0000000000000000, %tile.miss.366 ], !dbg !10
  %t.375 = zext i1 %t.364 to i32, !dbg !10
  %t.376 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.377 = add i32 %t.376, %t.375, !dbg !10
  store i32 %t.377, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.378 = add i64 %t.330, 256, !dbg !10
  %t.379 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.380 = zext i32 %t.379 to i64, !dbg !10
  %t.381 = mul i64 %t.380, 1, !dbg !10
  %t.382 = add i64 %t.381, %t.73, !dbg !10
  %t.383 = icmp ult i64 %t.382, %x_n0, !dbg !10
  %t.384 = load i64, ptr %cs_start.slot, !dbg !10
  %t.385 = add i64 %t.384, %t.378, !dbg !10
  %t.386 = icmp ult i64 %t.385, %x_n1, !dbg !10
  %t.387 = and i1 %t.383, %t.386, !dbg !10
  br i1 %t.387, label %tile.load.388, label %tile.miss.389, !dbg !10
tile.load.388:
  %t.391 = mul i64 %t.382, %x_s0, !dbg !10
  %t.392 = add i64 %x_off, %t.391, !dbg !10
  %t.393 = mul i64 %t.385, %x_s1, !dbg !10
  %t.394 = add i64 %t.392, %t.393, !dbg !10
  %t.395 = getelementptr float, ptr addrspace(1) %x, i64 %t.394, !dbg !10
  %t.396 = load float, ptr addrspace(1) %t.395, align 4, !dbg !10
  br label %tile.end.390, !dbg !10
tile.miss.389:
  br label %tile.end.390, !dbg !10
tile.end.390:
  %t.397 = phi float [ %t.396, %tile.load.388 ], [ 0x0000000000000000, %tile.miss.389 ], !dbg !10
  %t.398 = zext i1 %t.387 to i32, !dbg !10
  %t.399 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.400 = add i32 %t.399, %t.398, !dbg !10
  store i32 %t.400, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.401 = add i64 %t.330, 384, !dbg !10
  %t.402 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.403 = zext i32 %t.402 to i64, !dbg !10
  %t.404 = mul i64 %t.403, 1, !dbg !10
  %t.405 = add i64 %t.404, %t.73, !dbg !10
  %t.406 = icmp ult i64 %t.405, %x_n0, !dbg !10
  %t.407 = load i64, ptr %cs_start.slot, !dbg !10
  %t.408 = add i64 %t.407, %t.401, !dbg !10
  %t.409 = icmp ult i64 %t.408, %x_n1, !dbg !10
  %t.410 = and i1 %t.406, %t.409, !dbg !10
  br i1 %t.410, label %tile.load.411, label %tile.miss.412, !dbg !10
tile.load.411:
  %t.414 = mul i64 %t.405, %x_s0, !dbg !10
  %t.415 = add i64 %x_off, %t.414, !dbg !10
  %t.416 = mul i64 %t.408, %x_s1, !dbg !10
  %t.417 = add i64 %t.415, %t.416, !dbg !10
  %t.418 = getelementptr float, ptr addrspace(1) %x, i64 %t.417, !dbg !10
  %t.419 = load float, ptr addrspace(1) %t.418, align 4, !dbg !10
  br label %tile.end.413, !dbg !10
tile.miss.412:
  br label %tile.end.413, !dbg !10
tile.end.413:
  %t.420 = phi float [ %t.419, %tile.load.411 ], [ 0x0000000000000000, %tile.miss.412 ], !dbg !10
  %t.421 = zext i1 %t.410 to i32, !dbg !10
  %t.422 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.423 = add i32 %t.422, %t.421, !dbg !10
  store i32 %t.423, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.424 = add i64 %t.330, 512, !dbg !10
  %t.425 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.426 = zext i32 %t.425 to i64, !dbg !10
  %t.427 = mul i64 %t.426, 1, !dbg !10
  %t.428 = add i64 %t.427, %t.73, !dbg !10
  %t.429 = icmp ult i64 %t.428, %x_n0, !dbg !10
  %t.430 = load i64, ptr %cs_start.slot, !dbg !10
  %t.431 = add i64 %t.430, %t.424, !dbg !10
  %t.432 = icmp ult i64 %t.431, %x_n1, !dbg !10
  %t.433 = and i1 %t.429, %t.432, !dbg !10
  br i1 %t.433, label %tile.load.434, label %tile.miss.435, !dbg !10
tile.load.434:
  %t.437 = mul i64 %t.428, %x_s0, !dbg !10
  %t.438 = add i64 %x_off, %t.437, !dbg !10
  %t.439 = mul i64 %t.431, %x_s1, !dbg !10
  %t.440 = add i64 %t.438, %t.439, !dbg !10
  %t.441 = getelementptr float, ptr addrspace(1) %x, i64 %t.440, !dbg !10
  %t.442 = load float, ptr addrspace(1) %t.441, align 4, !dbg !10
  br label %tile.end.436, !dbg !10
tile.miss.435:
  br label %tile.end.436, !dbg !10
tile.end.436:
  %t.443 = phi float [ %t.442, %tile.load.434 ], [ 0x0000000000000000, %tile.miss.435 ], !dbg !10
  %t.444 = zext i1 %t.433 to i32, !dbg !10
  %t.445 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.446 = add i32 %t.445, %t.444, !dbg !10
  store i32 %t.446, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.447 = add i64 %t.330, 640, !dbg !10
  %t.448 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.449 = zext i32 %t.448 to i64, !dbg !10
  %t.450 = mul i64 %t.449, 1, !dbg !10
  %t.451 = add i64 %t.450, %t.73, !dbg !10
  %t.452 = icmp ult i64 %t.451, %x_n0, !dbg !10
  %t.453 = load i64, ptr %cs_start.slot, !dbg !10
  %t.454 = add i64 %t.453, %t.447, !dbg !10
  %t.455 = icmp ult i64 %t.454, %x_n1, !dbg !10
  %t.456 = and i1 %t.452, %t.455, !dbg !10
  br i1 %t.456, label %tile.load.457, label %tile.miss.458, !dbg !10
tile.load.457:
  %t.460 = mul i64 %t.451, %x_s0, !dbg !10
  %t.461 = add i64 %x_off, %t.460, !dbg !10
  %t.462 = mul i64 %t.454, %x_s1, !dbg !10
  %t.463 = add i64 %t.461, %t.462, !dbg !10
  %t.464 = getelementptr float, ptr addrspace(1) %x, i64 %t.463, !dbg !10
  %t.465 = load float, ptr addrspace(1) %t.464, align 4, !dbg !10
  br label %tile.end.459, !dbg !10
tile.miss.458:
  br label %tile.end.459, !dbg !10
tile.end.459:
  %t.466 = phi float [ %t.465, %tile.load.457 ], [ 0x0000000000000000, %tile.miss.458 ], !dbg !10
  %t.467 = zext i1 %t.456 to i32, !dbg !10
  %t.468 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.469 = add i32 %t.468, %t.467, !dbg !10
  store i32 %t.469, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.470 = add i64 %t.330, 768, !dbg !10
  %t.471 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.472 = zext i32 %t.471 to i64, !dbg !10
  %t.473 = mul i64 %t.472, 1, !dbg !10
  %t.474 = add i64 %t.473, %t.73, !dbg !10
  %t.475 = icmp ult i64 %t.474, %x_n0, !dbg !10
  %t.476 = load i64, ptr %cs_start.slot, !dbg !10
  %t.477 = add i64 %t.476, %t.470, !dbg !10
  %t.478 = icmp ult i64 %t.477, %x_n1, !dbg !10
  %t.479 = and i1 %t.475, %t.478, !dbg !10
  br i1 %t.479, label %tile.load.480, label %tile.miss.481, !dbg !10
tile.load.480:
  %t.483 = mul i64 %t.474, %x_s0, !dbg !10
  %t.484 = add i64 %x_off, %t.483, !dbg !10
  %t.485 = mul i64 %t.477, %x_s1, !dbg !10
  %t.486 = add i64 %t.484, %t.485, !dbg !10
  %t.487 = getelementptr float, ptr addrspace(1) %x, i64 %t.486, !dbg !10
  %t.488 = load float, ptr addrspace(1) %t.487, align 4, !dbg !10
  br label %tile.end.482, !dbg !10
tile.miss.481:
  br label %tile.end.482, !dbg !10
tile.end.482:
  %t.489 = phi float [ %t.488, %tile.load.480 ], [ 0x0000000000000000, %tile.miss.481 ], !dbg !10
  %t.490 = zext i1 %t.479 to i32, !dbg !10
  %t.491 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.492 = add i32 %t.491, %t.490, !dbg !10
  store i32 %t.492, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.493 = add i64 %t.330, 896, !dbg !10
  %t.494 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !10
  %t.495 = zext i32 %t.494 to i64, !dbg !10
  %t.496 = mul i64 %t.495, 1, !dbg !10
  %t.497 = add i64 %t.496, %t.73, !dbg !10
  %t.498 = icmp ult i64 %t.497, %x_n0, !dbg !10
  %t.499 = load i64, ptr %cs_start.slot, !dbg !10
  %t.500 = add i64 %t.499, %t.493, !dbg !10
  %t.501 = icmp ult i64 %t.500, %x_n1, !dbg !10
  %t.502 = and i1 %t.498, %t.501, !dbg !10
  br i1 %t.502, label %tile.load.503, label %tile.miss.504, !dbg !10
tile.load.503:
  %t.506 = mul i64 %t.497, %x_s0, !dbg !10
  %t.507 = add i64 %x_off, %t.506, !dbg !10
  %t.508 = mul i64 %t.500, %x_s1, !dbg !10
  %t.509 = add i64 %t.507, %t.508, !dbg !10
  %t.510 = getelementptr float, ptr addrspace(1) %x, i64 %t.509, !dbg !10
  %t.511 = load float, ptr addrspace(1) %t.510, align 4, !dbg !10
  br label %tile.end.505, !dbg !10
tile.miss.504:
  br label %tile.end.505, !dbg !10
tile.end.505:
  %t.512 = phi float [ %t.511, %tile.load.503 ], [ 0x0000000000000000, %tile.miss.504 ], !dbg !10
  %t.513 = zext i1 %t.502 to i32, !dbg !10
  %t.514 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.515 = add i32 %t.514, %t.513, !dbg !10
  store i32 %t.515, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.516 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.517 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.516, i32 16, i32 31), !dbg !10
  %t.518 = add i32 %t.516, %t.517, !dbg !10
  store i32 %t.518, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.519 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.520 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.519, i32 8, i32 31), !dbg !10
  %t.521 = add i32 %t.519, %t.520, !dbg !10
  store i32 %t.521, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.522 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.523 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.522, i32 4, i32 31), !dbg !10
  %t.524 = add i32 %t.522, %t.523, !dbg !10
  store i32 %t.524, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.525 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.526 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.525, i32 2, i32 31), !dbg !10
  %t.527 = add i32 %t.525, %t.526, !dbg !10
  store i32 %t.527, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.528 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.529 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.528, i32 1, i32 31), !dbg !10
  %t.530 = add i32 %t.528, %t.529, !dbg !10
  store i32 %t.530, ptr %krn.lane.acc.332.slot, !dbg !10
  %t.531 = lshr i32 %t.331, 5, !dbg !10
  %t.532 = and i32 %t.331, 31, !dbg !10
  %t.533 = icmp eq i32 %t.532, 0, !dbg !10
  br i1 %t.533, label %lane.lead.534, label %lane.merged.535, !dbg !10
lane.lead.534:
  %t.536 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.531, !dbg !10
  %t.537 = load i32, ptr %krn.lane.acc.332.slot, !dbg !10
  store i32 %t.537, ptr addrspace(3) %t.536, align 4, !dbg !10
  br label %lane.merged.535, !dbg !10
lane.merged.535:
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.538 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !10
  %t.539 = load i32, ptr addrspace(3) %t.538, align 4, !dbg !10
  %t.540 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !10
  %t.541 = load i32, ptr addrspace(3) %t.540, align 4, !dbg !10
  %t.542 = add i32 %t.539, %t.541, !dbg !10
  %t.543 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !10
  %t.544 = load i32, ptr addrspace(3) %t.543, align 4, !dbg !10
  %t.545 = add i32 %t.542, %t.544, !dbg !10
  %t.546 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !10
  %t.547 = load i32, ptr addrspace(3) %t.546, align 4, !dbg !10
  %t.548 = add i32 %t.545, %t.547, !dbg !10
  call void @llvm.nvvm.barrier0(), !dbg !10
  %t.549 = icmp ne i32 %t.548, 0, !dbg !10
  %t.550 = select i1 %t.549, float %t.319, float 0x0000000000000000, !dbg !10
  %t.551 = mul i64 %t.73, 1, !dbg !10
  %t.552 = add i64 %t.551, %t.80, !dbg !10
  %t.553 = getelementptr float, ptr addrspace(5) %krn.table.66.local, i64 %t.552, !dbg !10
  store float %t.550, ptr addrspace(5) %t.553, align 4, !dbg !10
  %t.554 = getelementptr i1, ptr addrspace(5) %krn.table.66.valid.local, i64 %t.552, !dbg !10
  store i1 %t.549, ptr addrspace(5) %t.554, align 1, !dbg !10
  %t.555 = load i64, ptr %krn.tile.axis.74.slot, !dbg !10
  %t.556 = add i64 %t.555, 1, !dbg !10
  store i64 %t.556, ptr %krn.tile.axis.74.slot, !dbg !10
  br label %tile.head.75, !dbg !8
tile.end.77:
  %t.557 = load i64, ptr %krn.tile.axis.67.slot, !dbg !10
  %t.558 = add i64 %t.557, 1, !dbg !10
  store i64 %t.558, ptr %krn.tile.axis.67.slot, !dbg !10
  br label %tile.head.68, !dbg !8
tile.end.70:
  %t.559 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !10
  %t.560 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !10
  %t.561 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !10
  %t.562 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !10
  %t.563 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !10
  %t.564 = mul i32 %t.560, %t.562, !dbg !10
  %t.565 = mul i32 %t.561, %t.562, !dbg !10
  %t.566 = mul i32 %t.565, %t.563, !dbg !10
  %t.567 = add i32 %t.559, %t.564, !dbg !10
  %t.568 = add i32 %t.567, %t.566, !dbg !10
  %t.569 = zext i32 %t.568 to i64, !dbg !10
  store i64 0, ptr %krn.count.570.slot, !dbg !10
  br label %count.head.571, !dbg !10
count.head.571:
  %t.574 = load i64, ptr %krn.count.570.slot, !dbg !10
  %t.575 = icmp slt i64 %t.574, 1, !dbg !10
  br i1 %t.575, label %count.body.572, label %count.end.573, !dbg !10
count.body.572:
  %t.576 = load i64, ptr %krn.count.570.slot, !dbg !10
  %t.577 = mul i64 %t.576, 128, !dbg !10
  %t.578 = add i64 %t.569, %t.577, !dbg !10
  %t.579 = icmp ult i64 %t.578, 1, !dbg !10
  %t.580 = select i1 %t.579, i64 %t.578, i64 0, !dbg !10
  %t.581 = urem i64 %t.580, 1, !dbg !10
  %t.582 = udiv i64 %t.580, 1, !dbg !10
  %t.583 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.576, !dbg !10
  %t.584 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.576, !dbg !10
  %t.585 = load float, ptr addrspace(5) %t.583, align 4, !dbg !10
  %t.586 = load i1, ptr addrspace(5) %t.584, align 1, !dbg !10
  %t.587 = mul i64 0, 1, !dbg !10
  %t.588 = add i64 %t.587, 0, !dbg !10
  %t.589 = getelementptr float, ptr addrspace(5) %krn.table.66.local, i64 %t.588, !dbg !10
  %t.590 = getelementptr i1, ptr addrspace(5) %krn.table.66.valid.local, i64 %t.588, !dbg !10
  %t.591 = load float, ptr addrspace(5) %t.589, align 4, !dbg !10
  %t.592 = load i1, ptr addrspace(5) %t.590, align 1, !dbg !10
  %t.593 = fadd float %t.585, %t.591, !dbg !10
  %t.594 = and i1 %t.586, %t.592, !dbg !10
  %t.595 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.576, !dbg !10
  store float %t.593, ptr addrspace(5) %t.595, align 4, !dbg !10
  %t.596 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.576, !dbg !10
  store i1 %t.594, ptr addrspace(5) %t.596, align 1, !dbg !10
  %t.597 = load i64, ptr %krn.count.570.slot, !dbg !10
  %t.598 = add i64 %t.597, 1, !dbg !10
  store i64 %t.598, ptr %krn.count.570.slot, !dbg !10
  br label %count.head.571, !dbg !8
count.end.573:
  %t.599 = load i64, ptr %krn.count.29.slot, !dbg !10
  %t.600 = add i64 %t.599, 1024, !dbg !10
  store i64 %t.600, ptr %krn.count.29.slot, !dbg !10
  br label %for.head.30, !dbg !10
for.end.32:
  %t.601 = load i64, ptr %mean.box0.low.slot, !dbg !11
  %t.602 = load i64, ptr %mean.box0.high.slot, !dbg !11
  %t.603 = load i64, ptr %mean.box1.low.slot, !dbg !11
  %t.604 = load i64, ptr %mean.box1.high.slot, !dbg !11
  store i64 %t.601, ptr %mean.box0.low.slot, !dbg !11
  store i64 %t.602, ptr %mean.box0.high.slot, !dbg !11
  store i64 %t.603, ptr %mean.box1.low.slot, !dbg !11
  store i64 %t.604, ptr %mean.box1.high.slot, !dbg !11
  %t.605 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !11
  %t.606 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !11
  %t.607 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !11
  %t.608 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !11
  %t.609 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !11
  %t.610 = mul i32 %t.606, %t.608, !dbg !11
  %t.611 = mul i32 %t.607, %t.608, !dbg !11
  %t.612 = mul i32 %t.611, %t.609, !dbg !11
  %t.613 = add i32 %t.605, %t.610, !dbg !11
  %t.614 = add i32 %t.613, %t.612, !dbg !11
  %t.615 = zext i32 %t.614 to i64, !dbg !11
  store i64 0, ptr %krn.count.616.slot, !dbg !11
  br label %count.head.617, !dbg !11
count.head.617:
  %t.620 = load i64, ptr %krn.count.616.slot, !dbg !11
  %t.621 = icmp slt i64 %t.620, 1, !dbg !11
  br i1 %t.621, label %count.body.618, label %count.end.619, !dbg !11
count.body.618:
  %t.622 = load i64, ptr %krn.count.616.slot, !dbg !11
  %t.623 = mul i64 %t.622, 128, !dbg !11
  %t.624 = add i64 %t.615, %t.623, !dbg !11
  %t.625 = icmp ult i64 %t.624, 1, !dbg !11
  %t.626 = select i1 %t.625, i64 %t.624, i64 0, !dbg !11
  %t.627 = urem i64 %t.626, 1, !dbg !11
  %t.628 = udiv i64 %t.626, 1, !dbg !11
  %t.629 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.622, !dbg !11
  %t.630 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.622, !dbg !11
  %t.631 = load float, ptr addrspace(5) %t.629, align 4, !dbg !11
  %t.632 = load i1, ptr addrspace(5) %t.630, align 1, !dbg !11
  %t.633 = sitofp i64 %x_n1 to float, !dbg !11
  %t.634 = fdiv float %t.631, %t.633, !dbg !11
  %t.635 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.622, !dbg !11
  store float %t.634, ptr addrspace(5) %t.635, align 4, !dbg !11
  %t.636 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.622, !dbg !11
  store i1 %t.632, ptr addrspace(5) %t.636, align 1, !dbg !11
  %t.637 = load i64, ptr %krn.count.616.slot, !dbg !11
  %t.638 = add i64 %t.637, 1, !dbg !11
  store i64 %t.638, ptr %krn.count.616.slot, !dbg !11
  br label %count.head.617, !dbg !8
count.end.619:
  store i64 0, ptr %variance.box0.low.slot, !dbg !12
  store i64 1, ptr %variance.box0.high.slot, !dbg !12
  store i64 0, ptr %variance.box1.low.slot, !dbg !12
  store i64 1, ptr %variance.box1.high.slot, !dbg !12
  %t.639 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !12
  %t.640 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !12
  %t.641 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !12
  %t.642 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !12
  %t.643 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !12
  %t.644 = mul i32 %t.640, %t.642, !dbg !12
  %t.645 = mul i32 %t.641, %t.642, !dbg !12
  %t.646 = mul i32 %t.645, %t.643, !dbg !12
  %t.647 = add i32 %t.639, %t.644, !dbg !12
  %t.648 = add i32 %t.647, %t.646, !dbg !12
  %t.649 = zext i32 %t.648 to i64, !dbg !12
  store i64 0, ptr %krn.count.650.slot, !dbg !12
  br label %count.head.651, !dbg !12
count.head.651:
  %t.654 = load i64, ptr %krn.count.650.slot, !dbg !12
  %t.655 = icmp slt i64 %t.654, 1, !dbg !12
  br i1 %t.655, label %count.body.652, label %count.end.653, !dbg !12
count.body.652:
  %t.656 = load i64, ptr %krn.count.650.slot, !dbg !12
  %t.657 = mul i64 %t.656, 128, !dbg !12
  %t.658 = add i64 %t.649, %t.657, !dbg !12
  %t.659 = icmp ult i64 %t.658, 1, !dbg !12
  %t.660 = select i1 %t.659, i64 %t.658, i64 0, !dbg !12
  %t.661 = urem i64 %t.660, 1, !dbg !12
  %t.662 = udiv i64 %t.660, 1, !dbg !12
  %t.663 = getelementptr float, ptr addrspace(5) %variance.local, i64 %t.656, !dbg !12
  store float 0x0000000000000000, ptr addrspace(5) %t.663, align 4, !dbg !12
  %t.664 = getelementptr i1, ptr addrspace(5) %variance.valid.local, i64 %t.656, !dbg !12
  store i1 true, ptr addrspace(5) %t.664, align 1, !dbg !12
  %t.665 = load i64, ptr %krn.count.650.slot, !dbg !12
  %t.666 = add i64 %t.665, 1, !dbg !12
  store i64 %t.666, ptr %krn.count.650.slot, !dbg !12
  br label %count.head.651, !dbg !8
count.end.653:
  store i64 0, ptr %krn.count.667.slot, !dbg !13
  br label %for.head.668, !dbg !13
for.head.668:
  %t.671 = load i64, ptr %krn.count.667.slot, !dbg !13
  %t.672 = icmp slt i64 %t.671, %x_n1, !dbg !13
  br i1 %t.672, label %for.body.669, label %for.end.670, !dbg !13
for.body.669:
  %t.673 = load i64, ptr %krn.count.667.slot, !dbg !13
  store i64 %t.673, ptr %cs_start_2.slot, !dbg !13
  %t.674 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %t.675 = zext i32 %t.674 to i64, !dbg !14
  %t.676 = mul i64 %t.675, 1, !dbg !14
  %t.677 = icmp slt i64 %t.676, 0, !dbg !14
  %t.678 = sub i64 0, %t.676, !dbg !14
  %t.679 = select i1 %t.677, i64 %t.678, i64 0, !dbg !14
  %t.680 = sub i64 %x_n0, %t.676, !dbg !14
  %t.681 = icmp slt i64 1, %t.680, !dbg !14
  %t.682 = select i1 %t.681, i64 1, i64 %t.680, !dbg !14
  %t.683 = load i64, ptr %cs_start_2.slot, !dbg !14
  %t.684 = icmp slt i64 %t.683, 0, !dbg !14
  %t.685 = sub i64 0, %t.683, !dbg !14
  %t.686 = select i1 %t.684, i64 %t.685, i64 0, !dbg !14
  %t.687 = sub i64 %x_n1, %t.683, !dbg !14
  %t.688 = icmp slt i64 1024, %t.687, !dbg !14
  %t.689 = select i1 %t.688, i64 1024, i64 %t.687, !dbg !14
  %t.690 = load i64, ptr %mean.box0.low.slot, !dbg !14
  %t.691 = load i64, ptr %mean.box0.high.slot, !dbg !14
  %t.692 = load i64, ptr %mean.box1.low.slot, !dbg !14
  %t.693 = load i64, ptr %mean.box1.high.slot, !dbg !14
  %t.694 = icmp slt i64 %t.692, %t.693, !dbg !14
  %t.695 = select i1 %t.694, i64 1024, i64 0, !dbg !14
  %t.696 = icmp sgt i64 %t.679, %t.690, !dbg !14
  %t.697 = select i1 %t.696, i64 %t.679, i64 %t.690, !dbg !14
  %t.698 = icmp slt i64 %t.691, %t.682, !dbg !14
  %t.699 = select i1 %t.698, i64 %t.691, i64 %t.682, !dbg !14
  %t.700 = icmp sgt i64 %t.686, 0, !dbg !14
  %t.701 = select i1 %t.700, i64 %t.686, i64 0, !dbg !14
  %t.702 = icmp slt i64 %t.695, %t.689, !dbg !14
  %t.703 = select i1 %t.702, i64 %t.695, i64 %t.689, !dbg !14
  store i64 %t.697, ptr %centered.box0.low.slot, !dbg !14
  store i64 %t.699, ptr %centered.box0.high.slot, !dbg !14
  store i64 %t.701, ptr %centered.box1.low.slot, !dbg !14
  store i64 %t.703, ptr %centered.box1.high.slot, !dbg !14
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.705 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.706 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.707 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.708 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.709 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.710 = mul i32 %t.706, %t.708, !dbg !14
  %t.711 = mul i32 %t.707, %t.708, !dbg !14
  %t.712 = mul i32 %t.711, %t.709, !dbg !14
  %t.713 = add i32 %t.705, %t.710, !dbg !14
  %t.714 = add i32 %t.713, %t.712, !dbg !14
  %t.715 = zext i32 %t.714 to i64, !dbg !14
  store i64 0, ptr %krn.count.716.slot, !dbg !14
  br label %count.head.717, !dbg !14
count.head.717:
  %t.720 = load i64, ptr %krn.count.716.slot, !dbg !14
  %t.721 = icmp slt i64 %t.720, 1, !dbg !14
  br i1 %t.721, label %count.body.718, label %count.end.719, !dbg !14
count.body.718:
  %t.722 = load i64, ptr %krn.count.716.slot, !dbg !14
  %t.723 = mul i64 %t.722, 128, !dbg !14
  %t.724 = add i64 %t.715, %t.723, !dbg !14
  %t.725 = icmp ult i64 %t.724, 1, !dbg !14
  %t.726 = select i1 %t.725, i64 %t.724, i64 0, !dbg !14
  %t.727 = urem i64 %t.726, 1, !dbg !14
  %t.728 = udiv i64 %t.726, 1, !dbg !14
  %t.729 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.722, !dbg !14
  %t.730 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.722, !dbg !14
  %t.731 = load float, ptr addrspace(5) %t.729, align 4, !dbg !14
  %t.732 = load i1, ptr addrspace(5) %t.730, align 1, !dbg !14
  br i1 %t.725, label %stage.store.733, label %stage.skip.734, !dbg !14
stage.store.733:
  %t.735 = mul i64 %t.728, 16, !dbg !14
  %t.736 = mul i64 %t.727, 4, !dbg !14
  %t.737 = add i64 %t.735, %t.736, !dbg !14
  %t.738 = lshr i64 %t.737, 2, !dbg !14
  %t.739 = and i64 %t.737, 3, !dbg !14
  %t.740 = shl i64 %t.738, 2, !dbg !14
  %t.741 = add i64 %t.740, %t.739, !dbg !14
  %t.742 = getelementptr i8, ptr addrspace(3) @krn.stage.704, i64 %t.741, !dbg !14
  store float %t.731, ptr addrspace(3) %t.742, align 4, !dbg !14
  %t.743 = mul i64 %t.728, 16, !dbg !14
  %t.744 = mul i64 %t.727, 4, !dbg !14
  %t.745 = add i64 %t.743, %t.744, !dbg !14
  %t.746 = lshr i64 %t.745, 2, !dbg !14
  %t.747 = and i64 %t.745, 3, !dbg !14
  %t.748 = shl i64 %t.746, 2, !dbg !14
  %t.749 = add i64 %t.748, %t.747, !dbg !14
  %t.750 = getelementptr i8, ptr addrspace(3) @krn.stage.704.valid, i64 %t.749, !dbg !14
  store i1 %t.732, ptr addrspace(3) %t.750, align 1, !dbg !14
  br label %stage.skip.734, !dbg !14
stage.skip.734:
  %t.751 = load i64, ptr %krn.count.716.slot, !dbg !14
  %t.752 = add i64 %t.751, 1, !dbg !14
  store i64 %t.752, ptr %krn.count.716.slot, !dbg !14
  br label %count.head.717, !dbg !8
count.end.719:
  call void @llvm.nvvm.barrier0(), !dbg !14
  %t.753 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !14
  %t.754 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !14
  %t.755 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !14
  %t.756 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !14
  %t.757 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !14
  %t.758 = mul i32 %t.754, %t.756, !dbg !14
  %t.759 = mul i32 %t.755, %t.756, !dbg !14
  %t.760 = mul i32 %t.759, %t.757, !dbg !14
  %t.761 = add i32 %t.753, %t.758, !dbg !14
  %t.762 = add i32 %t.761, %t.760, !dbg !14
  %t.763 = zext i32 %t.762 to i64, !dbg !14
  store i64 0, ptr %krn.count.764.slot, !dbg !14
  br label %count.head.765, !dbg !14
count.head.765:
  %t.768 = load i64, ptr %krn.count.764.slot, !dbg !14
  %t.769 = icmp slt i64 %t.768, 8, !dbg !14
  br i1 %t.769, label %count.body.766, label %count.end.767, !dbg !14
count.body.766:
  %t.770 = load i64, ptr %krn.count.764.slot, !dbg !14
  %t.771 = mul i64 %t.770, 128, !dbg !14
  %t.772 = add i64 %t.763, %t.771, !dbg !14
  %t.773 = icmp ult i64 %t.772, 1024, !dbg !14
  %t.774 = select i1 %t.773, i64 %t.772, i64 1023, !dbg !14
  %t.775 = urem i64 %t.774, 1024, !dbg !14
  %t.776 = udiv i64 %t.774, 1024, !dbg !14
  %t.777 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !14
  %t.778 = zext i32 %t.777 to i64, !dbg !14
  %t.779 = mul i64 %t.778, 1, !dbg !14
  %t.780 = add i64 %t.779, 0, !dbg !14
  %t.781 = icmp ult i64 %t.780, %x_n0, !dbg !14
  %t.782 = load i64, ptr %cs_start_2.slot, !dbg !14
  %t.783 = add i64 %t.782, %t.775, !dbg !14
  %t.784 = icmp ult i64 %t.783, %x_n1, !dbg !14
  %t.785 = and i1 %t.781, %t.784, !dbg !14
  br i1 %t.785, label %tile.load.786, label %tile.miss.787, !dbg !14
tile.load.786:
  %t.789 = mul i64 %t.780, %x_s0, !dbg !14
  %t.790 = add i64 %x_off, %t.789, !dbg !14
  %t.791 = mul i64 %t.783, %x_s1, !dbg !14
  %t.792 = add i64 %t.790, %t.791, !dbg !14
  %t.793 = getelementptr float, ptr addrspace(1) %x, i64 %t.792, !dbg !14
  %t.794 = load float, ptr addrspace(1) %t.793, align 4, !dbg !14
  br label %tile.end.788, !dbg !14
tile.miss.787:
  br label %tile.end.788, !dbg !14
tile.end.788:
  %t.795 = phi float [ %t.794, %tile.load.786 ], [ 0x0000000000000000, %tile.miss.787 ], !dbg !14
  %t.796 = mul i64 0, 16, !dbg !14
  %t.797 = mul i64 0, 4, !dbg !14
  %t.798 = add i64 %t.796, %t.797, !dbg !14
  %t.799 = lshr i64 %t.798, 2, !dbg !14
  %t.800 = and i64 %t.798, 3, !dbg !14
  %t.801 = shl i64 %t.799, 2, !dbg !14
  %t.802 = add i64 %t.801, %t.800, !dbg !14
  %t.803 = getelementptr i8, ptr addrspace(3) @krn.stage.704, i64 %t.802, !dbg !14
  %t.804 = load float, ptr addrspace(3) %t.803, align 4, !dbg !14
  %t.805 = mul i64 0, 16, !dbg !14
  %t.806 = mul i64 0, 4, !dbg !14
  %t.807 = add i64 %t.805, %t.806, !dbg !14
  %t.808 = lshr i64 %t.807, 2, !dbg !14
  %t.809 = and i64 %t.807, 3, !dbg !14
  %t.810 = shl i64 %t.808, 2, !dbg !14
  %t.811 = add i64 %t.810, %t.809, !dbg !14
  %t.812 = getelementptr i8, ptr addrspace(3) @krn.stage.704.valid, i64 %t.811, !dbg !14
  %t.813 = load i1, ptr addrspace(3) %t.812, align 1, !dbg !14
  %t.814 = fsub float %t.795, %t.804, !dbg !14
  %t.815 = and i1 %t.785, %t.813, !dbg !14
  %t.816 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.770, !dbg !14
  store float %t.814, ptr addrspace(5) %t.816, align 4, !dbg !14
  %t.817 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.770, !dbg !14
  store i1 %t.815, ptr addrspace(5) %t.817, align 1, !dbg !14
  %t.818 = load i64, ptr %krn.count.764.slot, !dbg !14
  %t.819 = add i64 %t.818, 1, !dbg !14
  store i64 %t.819, ptr %krn.count.764.slot, !dbg !14
  br label %count.head.765, !dbg !8
count.end.767:
  %t.820 = load i64, ptr %variance.box0.low.slot, !dbg !15
  %t.821 = load i64, ptr %variance.box0.high.slot, !dbg !15
  %t.822 = load i64, ptr %variance.box1.low.slot, !dbg !15
  %t.823 = load i64, ptr %variance.box1.high.slot, !dbg !15
  %t.824 = load i64, ptr %centered.box0.low.slot, !dbg !15
  %t.825 = load i64, ptr %centered.box0.high.slot, !dbg !15
  %t.826 = load i64, ptr %centered.box1.low.slot, !dbg !15
  %t.827 = load i64, ptr %centered.box1.high.slot, !dbg !15
  %t.828 = load i64, ptr %centered.box0.low.slot, !dbg !15
  %t.829 = load i64, ptr %centered.box0.high.slot, !dbg !15
  %t.830 = load i64, ptr %centered.box1.low.slot, !dbg !15
  %t.831 = load i64, ptr %centered.box1.high.slot, !dbg !15
  %t.832 = icmp sgt i64 %t.824, %t.828, !dbg !15
  %t.833 = select i1 %t.832, i64 %t.824, i64 %t.828, !dbg !15
  %t.834 = icmp slt i64 %t.829, %t.825, !dbg !15
  %t.835 = select i1 %t.834, i64 %t.829, i64 %t.825, !dbg !15
  %t.836 = icmp sgt i64 %t.826, %t.830, !dbg !15
  %t.837 = select i1 %t.836, i64 %t.826, i64 %t.830, !dbg !15
  %t.838 = icmp slt i64 %t.831, %t.827, !dbg !15
  %t.839 = select i1 %t.838, i64 %t.831, i64 %t.827, !dbg !15
  %t.840 = icmp slt i64 %t.837, %t.839, !dbg !15
  %t.841 = select i1 %t.840, i64 1, i64 0, !dbg !15
  %t.842 = icmp sgt i64 %t.820, %t.833, !dbg !15
  %t.843 = select i1 %t.842, i64 %t.820, i64 %t.833, !dbg !15
  %t.844 = icmp slt i64 %t.835, %t.821, !dbg !15
  %t.845 = select i1 %t.844, i64 %t.835, i64 %t.821, !dbg !15
  %t.846 = icmp sgt i64 %t.822, 0, !dbg !15
  %t.847 = select i1 %t.846, i64 %t.822, i64 0, !dbg !15
  %t.848 = icmp slt i64 %t.841, %t.823, !dbg !15
  %t.849 = select i1 %t.848, i64 %t.841, i64 %t.823, !dbg !15
  store i64 %t.843, ptr %variance.box0.low.slot, !dbg !15
  store i64 %t.845, ptr %variance.box0.high.slot, !dbg !15
  store i64 %t.847, ptr %variance.box1.low.slot, !dbg !15
  store i64 %t.849, ptr %variance.box1.high.slot, !dbg !15
  store i64 0, ptr %krn.tile.axis.851.slot, !dbg !15
  br label %tile.head.852, !dbg !15
tile.head.852:
  %t.855 = load i64, ptr %krn.tile.axis.851.slot, !dbg !15
  %t.856 = icmp slt i64 %t.855, 1, !dbg !15
  br i1 %t.856, label %tile.body.853, label %tile.end.854, !dbg !15
tile.body.853:
  %t.857 = load i64, ptr %krn.tile.axis.851.slot, !dbg !15
  store i64 0, ptr %krn.tile.axis.858.slot, !dbg !15
  br label %tile.head.859, !dbg !15
tile.head.859:
  %t.862 = load i64, ptr %krn.tile.axis.858.slot, !dbg !15
  %t.863 = icmp slt i64 %t.862, 1, !dbg !15
  br i1 %t.863, label %tile.body.860, label %tile.end.861, !dbg !15
tile.body.860:
  %t.864 = load i64, ptr %krn.tile.axis.858.slot, !dbg !15
  %t.865 = mul i64 %t.857, 8, !dbg !15
  %t.866 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %t.867 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !15
  %t.868 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !15
  %t.869 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !15
  %t.870 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !15
  %t.871 = mul i32 %t.867, %t.869, !dbg !15
  %t.872 = mul i32 %t.868, %t.869, !dbg !15
  %t.873 = mul i32 %t.872, %t.870, !dbg !15
  %t.874 = add i32 %t.866, %t.871, !dbg !15
  %t.875 = add i32 %t.874, %t.873, !dbg !15
  %t.876 = zext i32 %t.875 to i64, !dbg !15
  %t.877 = trunc i64 %t.876 to i32, !dbg !15
  store float 0x8000000000000000, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.879 = add i64 %t.865, 0, !dbg !15
  %t.880 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.879, !dbg !15
  %t.881 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.879, !dbg !15
  %t.882 = load float, ptr addrspace(5) %t.880, align 4, !dbg !15
  %t.883 = load i1, ptr addrspace(5) %t.881, align 1, !dbg !15
  %t.884 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.879, !dbg !15
  %t.885 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.879, !dbg !15
  %t.886 = load float, ptr addrspace(5) %t.884, align 4, !dbg !15
  %t.887 = load i1, ptr addrspace(5) %t.885, align 1, !dbg !15
  %t.888 = fmul float %t.882, %t.886, !dbg !15
  %t.889 = and i1 %t.883, %t.887, !dbg !15
  %t.890 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.891 = fadd float %t.890, %t.888, !dbg !15
  %t.892 = select i1 %t.889, float %t.891, float %t.890, !dbg !15
  store float %t.892, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.893 = add i64 %t.876, 128, !dbg !15
  %t.894 = add i64 %t.865, 1, !dbg !15
  %t.895 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.894, !dbg !15
  %t.896 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.894, !dbg !15
  %t.897 = load float, ptr addrspace(5) %t.895, align 4, !dbg !15
  %t.898 = load i1, ptr addrspace(5) %t.896, align 1, !dbg !15
  %t.899 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.894, !dbg !15
  %t.900 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.894, !dbg !15
  %t.901 = load float, ptr addrspace(5) %t.899, align 4, !dbg !15
  %t.902 = load i1, ptr addrspace(5) %t.900, align 1, !dbg !15
  %t.903 = fmul float %t.897, %t.901, !dbg !15
  %t.904 = and i1 %t.898, %t.902, !dbg !15
  %t.905 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.906 = fadd float %t.905, %t.903, !dbg !15
  %t.907 = select i1 %t.904, float %t.906, float %t.905, !dbg !15
  store float %t.907, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.908 = add i64 %t.876, 256, !dbg !15
  %t.909 = add i64 %t.865, 2, !dbg !15
  %t.910 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.909, !dbg !15
  %t.911 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.909, !dbg !15
  %t.912 = load float, ptr addrspace(5) %t.910, align 4, !dbg !15
  %t.913 = load i1, ptr addrspace(5) %t.911, align 1, !dbg !15
  %t.914 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.909, !dbg !15
  %t.915 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.909, !dbg !15
  %t.916 = load float, ptr addrspace(5) %t.914, align 4, !dbg !15
  %t.917 = load i1, ptr addrspace(5) %t.915, align 1, !dbg !15
  %t.918 = fmul float %t.912, %t.916, !dbg !15
  %t.919 = and i1 %t.913, %t.917, !dbg !15
  %t.920 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.921 = fadd float %t.920, %t.918, !dbg !15
  %t.922 = select i1 %t.919, float %t.921, float %t.920, !dbg !15
  store float %t.922, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.923 = add i64 %t.876, 384, !dbg !15
  %t.924 = add i64 %t.865, 3, !dbg !15
  %t.925 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.924, !dbg !15
  %t.926 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.924, !dbg !15
  %t.927 = load float, ptr addrspace(5) %t.925, align 4, !dbg !15
  %t.928 = load i1, ptr addrspace(5) %t.926, align 1, !dbg !15
  %t.929 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.924, !dbg !15
  %t.930 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.924, !dbg !15
  %t.931 = load float, ptr addrspace(5) %t.929, align 4, !dbg !15
  %t.932 = load i1, ptr addrspace(5) %t.930, align 1, !dbg !15
  %t.933 = fmul float %t.927, %t.931, !dbg !15
  %t.934 = and i1 %t.928, %t.932, !dbg !15
  %t.935 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.936 = fadd float %t.935, %t.933, !dbg !15
  %t.937 = select i1 %t.934, float %t.936, float %t.935, !dbg !15
  store float %t.937, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.938 = add i64 %t.876, 512, !dbg !15
  %t.939 = add i64 %t.865, 4, !dbg !15
  %t.940 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.939, !dbg !15
  %t.941 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.939, !dbg !15
  %t.942 = load float, ptr addrspace(5) %t.940, align 4, !dbg !15
  %t.943 = load i1, ptr addrspace(5) %t.941, align 1, !dbg !15
  %t.944 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.939, !dbg !15
  %t.945 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.939, !dbg !15
  %t.946 = load float, ptr addrspace(5) %t.944, align 4, !dbg !15
  %t.947 = load i1, ptr addrspace(5) %t.945, align 1, !dbg !15
  %t.948 = fmul float %t.942, %t.946, !dbg !15
  %t.949 = and i1 %t.943, %t.947, !dbg !15
  %t.950 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.951 = fadd float %t.950, %t.948, !dbg !15
  %t.952 = select i1 %t.949, float %t.951, float %t.950, !dbg !15
  store float %t.952, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.953 = add i64 %t.876, 640, !dbg !15
  %t.954 = add i64 %t.865, 5, !dbg !15
  %t.955 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.954, !dbg !15
  %t.956 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.954, !dbg !15
  %t.957 = load float, ptr addrspace(5) %t.955, align 4, !dbg !15
  %t.958 = load i1, ptr addrspace(5) %t.956, align 1, !dbg !15
  %t.959 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.954, !dbg !15
  %t.960 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.954, !dbg !15
  %t.961 = load float, ptr addrspace(5) %t.959, align 4, !dbg !15
  %t.962 = load i1, ptr addrspace(5) %t.960, align 1, !dbg !15
  %t.963 = fmul float %t.957, %t.961, !dbg !15
  %t.964 = and i1 %t.958, %t.962, !dbg !15
  %t.965 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.966 = fadd float %t.965, %t.963, !dbg !15
  %t.967 = select i1 %t.964, float %t.966, float %t.965, !dbg !15
  store float %t.967, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.968 = add i64 %t.876, 768, !dbg !15
  %t.969 = add i64 %t.865, 6, !dbg !15
  %t.970 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.969, !dbg !15
  %t.971 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.969, !dbg !15
  %t.972 = load float, ptr addrspace(5) %t.970, align 4, !dbg !15
  %t.973 = load i1, ptr addrspace(5) %t.971, align 1, !dbg !15
  %t.974 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.969, !dbg !15
  %t.975 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.969, !dbg !15
  %t.976 = load float, ptr addrspace(5) %t.974, align 4, !dbg !15
  %t.977 = load i1, ptr addrspace(5) %t.975, align 1, !dbg !15
  %t.978 = fmul float %t.972, %t.976, !dbg !15
  %t.979 = and i1 %t.973, %t.977, !dbg !15
  %t.980 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.981 = fadd float %t.980, %t.978, !dbg !15
  %t.982 = select i1 %t.979, float %t.981, float %t.980, !dbg !15
  store float %t.982, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.983 = add i64 %t.876, 896, !dbg !15
  %t.984 = add i64 %t.865, 7, !dbg !15
  %t.985 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.984, !dbg !15
  %t.986 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.984, !dbg !15
  %t.987 = load float, ptr addrspace(5) %t.985, align 4, !dbg !15
  %t.988 = load i1, ptr addrspace(5) %t.986, align 1, !dbg !15
  %t.989 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.984, !dbg !15
  %t.990 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.984, !dbg !15
  %t.991 = load float, ptr addrspace(5) %t.989, align 4, !dbg !15
  %t.992 = load i1, ptr addrspace(5) %t.990, align 1, !dbg !15
  %t.993 = fmul float %t.987, %t.991, !dbg !15
  %t.994 = and i1 %t.988, %t.992, !dbg !15
  %t.995 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.996 = fadd float %t.995, %t.993, !dbg !15
  %t.997 = select i1 %t.994, float %t.996, float %t.995, !dbg !15
  store float %t.997, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.998 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.999 = bitcast float %t.998 to i32, !dbg !15
  %t.1000 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.999, i32 16, i32 31), !dbg !15
  %t.1001 = bitcast i32 %t.1000 to float, !dbg !15
  %t.1002 = fadd float %t.998, %t.1001, !dbg !15
  store float %t.1002, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1003 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1004 = bitcast float %t.1003 to i32, !dbg !15
  %t.1005 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1004, i32 8, i32 31), !dbg !15
  %t.1006 = bitcast i32 %t.1005 to float, !dbg !15
  %t.1007 = fadd float %t.1003, %t.1006, !dbg !15
  store float %t.1007, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1008 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1009 = bitcast float %t.1008 to i32, !dbg !15
  %t.1010 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1009, i32 4, i32 31), !dbg !15
  %t.1011 = bitcast i32 %t.1010 to float, !dbg !15
  %t.1012 = fadd float %t.1008, %t.1011, !dbg !15
  store float %t.1012, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1013 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1014 = bitcast float %t.1013 to i32, !dbg !15
  %t.1015 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1014, i32 2, i32 31), !dbg !15
  %t.1016 = bitcast i32 %t.1015 to float, !dbg !15
  %t.1017 = fadd float %t.1013, %t.1016, !dbg !15
  store float %t.1017, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1018 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1019 = bitcast float %t.1018 to i32, !dbg !15
  %t.1020 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1019, i32 1, i32 31), !dbg !15
  %t.1021 = bitcast i32 %t.1020 to float, !dbg !15
  %t.1022 = fadd float %t.1018, %t.1021, !dbg !15
  store float %t.1022, ptr %krn.lane.acc.878.slot, !dbg !15
  %t.1023 = lshr i32 %t.877, 5, !dbg !15
  %t.1024 = and i32 %t.877, 31, !dbg !15
  %t.1025 = icmp eq i32 %t.1024, 0, !dbg !15
  br i1 %t.1025, label %lane.lead.1026, label %lane.merged.1027, !dbg !15
lane.lead.1026:
  %t.1028 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 %t.1023, !dbg !15
  %t.1029 = load float, ptr %krn.lane.acc.878.slot, !dbg !15
  store float %t.1029, ptr addrspace(3) %t.1028, align 4, !dbg !15
  br label %lane.merged.1027, !dbg !15
lane.merged.1027:
  call void @llvm.nvvm.barrier0(), !dbg !15
  %t.1030 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 0, !dbg !15
  %t.1031 = load float, ptr addrspace(3) %t.1030, align 4, !dbg !15
  %t.1032 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 1, !dbg !15
  %t.1033 = load float, ptr addrspace(3) %t.1032, align 4, !dbg !15
  %t.1034 = fadd float %t.1031, %t.1033, !dbg !15
  %t.1035 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 2, !dbg !15
  %t.1036 = load float, ptr addrspace(3) %t.1035, align 4, !dbg !15
  %t.1037 = fadd float %t.1034, %t.1036, !dbg !15
  %t.1038 = getelementptr float, ptr addrspace(3) @krn.lane.partial, i32 3, !dbg !15
  %t.1039 = load float, ptr addrspace(3) %t.1038, align 4, !dbg !15
  %t.1040 = fadd float %t.1037, %t.1039, !dbg !15
  call void @llvm.nvvm.barrier0(), !dbg !15
  %t.1041 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %t.1042 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !15
  %t.1043 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !15
  %t.1044 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !15
  %t.1045 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !15
  %t.1046 = mul i32 %t.1042, %t.1044, !dbg !15
  %t.1047 = mul i32 %t.1043, %t.1044, !dbg !15
  %t.1048 = mul i32 %t.1047, %t.1045, !dbg !15
  %t.1049 = add i32 %t.1041, %t.1046, !dbg !15
  %t.1050 = add i32 %t.1049, %t.1048, !dbg !15
  %t.1051 = zext i32 %t.1050 to i64, !dbg !15
  %t.1052 = trunc i64 %t.1051 to i32, !dbg !15
  store i32 0, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1054 = add i64 %t.865, 0, !dbg !15
  %t.1055 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1054, !dbg !15
  %t.1056 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1054, !dbg !15
  %t.1057 = load float, ptr addrspace(5) %t.1055, align 4, !dbg !15
  %t.1058 = load i1, ptr addrspace(5) %t.1056, align 1, !dbg !15
  %t.1059 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1054, !dbg !15
  %t.1060 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1054, !dbg !15
  %t.1061 = load float, ptr addrspace(5) %t.1059, align 4, !dbg !15
  %t.1062 = load i1, ptr addrspace(5) %t.1060, align 1, !dbg !15
  %t.1063 = fmul float %t.1057, %t.1061, !dbg !15
  %t.1064 = and i1 %t.1058, %t.1062, !dbg !15
  %t.1065 = zext i1 %t.1064 to i32, !dbg !15
  %t.1066 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1067 = add i32 %t.1066, %t.1065, !dbg !15
  store i32 %t.1067, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1068 = add i64 %t.1051, 128, !dbg !15
  %t.1069 = add i64 %t.865, 1, !dbg !15
  %t.1070 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1069, !dbg !15
  %t.1071 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1069, !dbg !15
  %t.1072 = load float, ptr addrspace(5) %t.1070, align 4, !dbg !15
  %t.1073 = load i1, ptr addrspace(5) %t.1071, align 1, !dbg !15
  %t.1074 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1069, !dbg !15
  %t.1075 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1069, !dbg !15
  %t.1076 = load float, ptr addrspace(5) %t.1074, align 4, !dbg !15
  %t.1077 = load i1, ptr addrspace(5) %t.1075, align 1, !dbg !15
  %t.1078 = fmul float %t.1072, %t.1076, !dbg !15
  %t.1079 = and i1 %t.1073, %t.1077, !dbg !15
  %t.1080 = zext i1 %t.1079 to i32, !dbg !15
  %t.1081 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1082 = add i32 %t.1081, %t.1080, !dbg !15
  store i32 %t.1082, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1083 = add i64 %t.1051, 256, !dbg !15
  %t.1084 = add i64 %t.865, 2, !dbg !15
  %t.1085 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1084, !dbg !15
  %t.1086 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1084, !dbg !15
  %t.1087 = load float, ptr addrspace(5) %t.1085, align 4, !dbg !15
  %t.1088 = load i1, ptr addrspace(5) %t.1086, align 1, !dbg !15
  %t.1089 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1084, !dbg !15
  %t.1090 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1084, !dbg !15
  %t.1091 = load float, ptr addrspace(5) %t.1089, align 4, !dbg !15
  %t.1092 = load i1, ptr addrspace(5) %t.1090, align 1, !dbg !15
  %t.1093 = fmul float %t.1087, %t.1091, !dbg !15
  %t.1094 = and i1 %t.1088, %t.1092, !dbg !15
  %t.1095 = zext i1 %t.1094 to i32, !dbg !15
  %t.1096 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1097 = add i32 %t.1096, %t.1095, !dbg !15
  store i32 %t.1097, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1098 = add i64 %t.1051, 384, !dbg !15
  %t.1099 = add i64 %t.865, 3, !dbg !15
  %t.1100 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1099, !dbg !15
  %t.1101 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1099, !dbg !15
  %t.1102 = load float, ptr addrspace(5) %t.1100, align 4, !dbg !15
  %t.1103 = load i1, ptr addrspace(5) %t.1101, align 1, !dbg !15
  %t.1104 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1099, !dbg !15
  %t.1105 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1099, !dbg !15
  %t.1106 = load float, ptr addrspace(5) %t.1104, align 4, !dbg !15
  %t.1107 = load i1, ptr addrspace(5) %t.1105, align 1, !dbg !15
  %t.1108 = fmul float %t.1102, %t.1106, !dbg !15
  %t.1109 = and i1 %t.1103, %t.1107, !dbg !15
  %t.1110 = zext i1 %t.1109 to i32, !dbg !15
  %t.1111 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1112 = add i32 %t.1111, %t.1110, !dbg !15
  store i32 %t.1112, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1113 = add i64 %t.1051, 512, !dbg !15
  %t.1114 = add i64 %t.865, 4, !dbg !15
  %t.1115 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1114, !dbg !15
  %t.1116 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1114, !dbg !15
  %t.1117 = load float, ptr addrspace(5) %t.1115, align 4, !dbg !15
  %t.1118 = load i1, ptr addrspace(5) %t.1116, align 1, !dbg !15
  %t.1119 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1114, !dbg !15
  %t.1120 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1114, !dbg !15
  %t.1121 = load float, ptr addrspace(5) %t.1119, align 4, !dbg !15
  %t.1122 = load i1, ptr addrspace(5) %t.1120, align 1, !dbg !15
  %t.1123 = fmul float %t.1117, %t.1121, !dbg !15
  %t.1124 = and i1 %t.1118, %t.1122, !dbg !15
  %t.1125 = zext i1 %t.1124 to i32, !dbg !15
  %t.1126 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1127 = add i32 %t.1126, %t.1125, !dbg !15
  store i32 %t.1127, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1128 = add i64 %t.1051, 640, !dbg !15
  %t.1129 = add i64 %t.865, 5, !dbg !15
  %t.1130 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1129, !dbg !15
  %t.1131 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1129, !dbg !15
  %t.1132 = load float, ptr addrspace(5) %t.1130, align 4, !dbg !15
  %t.1133 = load i1, ptr addrspace(5) %t.1131, align 1, !dbg !15
  %t.1134 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1129, !dbg !15
  %t.1135 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1129, !dbg !15
  %t.1136 = load float, ptr addrspace(5) %t.1134, align 4, !dbg !15
  %t.1137 = load i1, ptr addrspace(5) %t.1135, align 1, !dbg !15
  %t.1138 = fmul float %t.1132, %t.1136, !dbg !15
  %t.1139 = and i1 %t.1133, %t.1137, !dbg !15
  %t.1140 = zext i1 %t.1139 to i32, !dbg !15
  %t.1141 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1142 = add i32 %t.1141, %t.1140, !dbg !15
  store i32 %t.1142, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1143 = add i64 %t.1051, 768, !dbg !15
  %t.1144 = add i64 %t.865, 6, !dbg !15
  %t.1145 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1144, !dbg !15
  %t.1146 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1144, !dbg !15
  %t.1147 = load float, ptr addrspace(5) %t.1145, align 4, !dbg !15
  %t.1148 = load i1, ptr addrspace(5) %t.1146, align 1, !dbg !15
  %t.1149 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1144, !dbg !15
  %t.1150 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1144, !dbg !15
  %t.1151 = load float, ptr addrspace(5) %t.1149, align 4, !dbg !15
  %t.1152 = load i1, ptr addrspace(5) %t.1150, align 1, !dbg !15
  %t.1153 = fmul float %t.1147, %t.1151, !dbg !15
  %t.1154 = and i1 %t.1148, %t.1152, !dbg !15
  %t.1155 = zext i1 %t.1154 to i32, !dbg !15
  %t.1156 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1157 = add i32 %t.1156, %t.1155, !dbg !15
  store i32 %t.1157, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1158 = add i64 %t.1051, 896, !dbg !15
  %t.1159 = add i64 %t.865, 7, !dbg !15
  %t.1160 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1159, !dbg !15
  %t.1161 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1159, !dbg !15
  %t.1162 = load float, ptr addrspace(5) %t.1160, align 4, !dbg !15
  %t.1163 = load i1, ptr addrspace(5) %t.1161, align 1, !dbg !15
  %t.1164 = getelementptr float, ptr addrspace(5) %centered.local, i64 %t.1159, !dbg !15
  %t.1165 = getelementptr i1, ptr addrspace(5) %centered.valid.local, i64 %t.1159, !dbg !15
  %t.1166 = load float, ptr addrspace(5) %t.1164, align 4, !dbg !15
  %t.1167 = load i1, ptr addrspace(5) %t.1165, align 1, !dbg !15
  %t.1168 = fmul float %t.1162, %t.1166, !dbg !15
  %t.1169 = and i1 %t.1163, %t.1167, !dbg !15
  %t.1170 = zext i1 %t.1169 to i32, !dbg !15
  %t.1171 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1172 = add i32 %t.1171, %t.1170, !dbg !15
  store i32 %t.1172, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1173 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1174 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1173, i32 16, i32 31), !dbg !15
  %t.1175 = add i32 %t.1173, %t.1174, !dbg !15
  store i32 %t.1175, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1176 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1177 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1176, i32 8, i32 31), !dbg !15
  %t.1178 = add i32 %t.1176, %t.1177, !dbg !15
  store i32 %t.1178, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1179 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1180 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1179, i32 4, i32 31), !dbg !15
  %t.1181 = add i32 %t.1179, %t.1180, !dbg !15
  store i32 %t.1181, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1182 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1183 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1182, i32 2, i32 31), !dbg !15
  %t.1184 = add i32 %t.1182, %t.1183, !dbg !15
  store i32 %t.1184, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1185 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1186 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %t.1185, i32 1, i32 31), !dbg !15
  %t.1187 = add i32 %t.1185, %t.1186, !dbg !15
  store i32 %t.1187, ptr %krn.lane.acc.1053.slot, !dbg !15
  %t.1188 = lshr i32 %t.1052, 5, !dbg !15
  %t.1189 = and i32 %t.1052, 31, !dbg !15
  %t.1190 = icmp eq i32 %t.1189, 0, !dbg !15
  br i1 %t.1190, label %lane.lead.1191, label %lane.merged.1192, !dbg !15
lane.lead.1191:
  %t.1193 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 %t.1188, !dbg !15
  %t.1194 = load i32, ptr %krn.lane.acc.1053.slot, !dbg !15
  store i32 %t.1194, ptr addrspace(3) %t.1193, align 4, !dbg !15
  br label %lane.merged.1192, !dbg !15
lane.merged.1192:
  call void @llvm.nvvm.barrier0(), !dbg !15
  %t.1195 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 0, !dbg !15
  %t.1196 = load i32, ptr addrspace(3) %t.1195, align 4, !dbg !15
  %t.1197 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 1, !dbg !15
  %t.1198 = load i32, ptr addrspace(3) %t.1197, align 4, !dbg !15
  %t.1199 = add i32 %t.1196, %t.1198, !dbg !15
  %t.1200 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 2, !dbg !15
  %t.1201 = load i32, ptr addrspace(3) %t.1200, align 4, !dbg !15
  %t.1202 = add i32 %t.1199, %t.1201, !dbg !15
  %t.1203 = getelementptr i32, ptr addrspace(3) @krn.lane.count, i32 3, !dbg !15
  %t.1204 = load i32, ptr addrspace(3) %t.1203, align 4, !dbg !15
  %t.1205 = add i32 %t.1202, %t.1204, !dbg !15
  call void @llvm.nvvm.barrier0(), !dbg !15
  %t.1206 = icmp ne i32 %t.1205, 0, !dbg !15
  %t.1207 = select i1 %t.1206, float %t.1040, float 0x0000000000000000, !dbg !15
  %t.1208 = mul i64 %t.857, 1, !dbg !15
  %t.1209 = add i64 %t.1208, %t.864, !dbg !15
  %t.1210 = getelementptr float, ptr addrspace(5) %krn.table.850.local, i64 %t.1209, !dbg !15
  store float %t.1207, ptr addrspace(5) %t.1210, align 4, !dbg !15
  %t.1211 = getelementptr i1, ptr addrspace(5) %krn.table.850.valid.local, i64 %t.1209, !dbg !15
  store i1 %t.1206, ptr addrspace(5) %t.1211, align 1, !dbg !15
  %t.1212 = load i64, ptr %krn.tile.axis.858.slot, !dbg !15
  %t.1213 = add i64 %t.1212, 1, !dbg !15
  store i64 %t.1213, ptr %krn.tile.axis.858.slot, !dbg !15
  br label %tile.head.859, !dbg !8
tile.end.861:
  %t.1214 = load i64, ptr %krn.tile.axis.851.slot, !dbg !15
  %t.1215 = add i64 %t.1214, 1, !dbg !15
  store i64 %t.1215, ptr %krn.tile.axis.851.slot, !dbg !15
  br label %tile.head.852, !dbg !8
tile.end.854:
  %t.1216 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !15
  %t.1217 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !15
  %t.1218 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !15
  %t.1219 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !15
  %t.1220 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !15
  %t.1221 = mul i32 %t.1217, %t.1219, !dbg !15
  %t.1222 = mul i32 %t.1218, %t.1219, !dbg !15
  %t.1223 = mul i32 %t.1222, %t.1220, !dbg !15
  %t.1224 = add i32 %t.1216, %t.1221, !dbg !15
  %t.1225 = add i32 %t.1224, %t.1223, !dbg !15
  %t.1226 = zext i32 %t.1225 to i64, !dbg !15
  store i64 0, ptr %krn.count.1227.slot, !dbg !15
  br label %count.head.1228, !dbg !15
count.head.1228:
  %t.1231 = load i64, ptr %krn.count.1227.slot, !dbg !15
  %t.1232 = icmp slt i64 %t.1231, 1, !dbg !15
  br i1 %t.1232, label %count.body.1229, label %count.end.1230, !dbg !15
count.body.1229:
  %t.1233 = load i64, ptr %krn.count.1227.slot, !dbg !15
  %t.1234 = mul i64 %t.1233, 128, !dbg !15
  %t.1235 = add i64 %t.1226, %t.1234, !dbg !15
  %t.1236 = icmp ult i64 %t.1235, 1, !dbg !15
  %t.1237 = select i1 %t.1236, i64 %t.1235, i64 0, !dbg !15
  %t.1238 = urem i64 %t.1237, 1, !dbg !15
  %t.1239 = udiv i64 %t.1237, 1, !dbg !15
  %t.1240 = getelementptr float, ptr addrspace(5) %variance.local, i64 %t.1233, !dbg !15
  %t.1241 = getelementptr i1, ptr addrspace(5) %variance.valid.local, i64 %t.1233, !dbg !15
  %t.1242 = load float, ptr addrspace(5) %t.1240, align 4, !dbg !15
  %t.1243 = load i1, ptr addrspace(5) %t.1241, align 1, !dbg !15
  %t.1244 = mul i64 0, 1, !dbg !15
  %t.1245 = add i64 %t.1244, 0, !dbg !15
  %t.1246 = getelementptr float, ptr addrspace(5) %krn.table.850.local, i64 %t.1245, !dbg !15
  %t.1247 = getelementptr i1, ptr addrspace(5) %krn.table.850.valid.local, i64 %t.1245, !dbg !15
  %t.1248 = load float, ptr addrspace(5) %t.1246, align 4, !dbg !15
  %t.1249 = load i1, ptr addrspace(5) %t.1247, align 1, !dbg !15
  %t.1250 = fadd float %t.1242, %t.1248, !dbg !15
  %t.1251 = and i1 %t.1243, %t.1249, !dbg !15
  %t.1252 = getelementptr float, ptr addrspace(5) %variance.local, i64 %t.1233, !dbg !15
  store float %t.1250, ptr addrspace(5) %t.1252, align 4, !dbg !15
  %t.1253 = getelementptr i1, ptr addrspace(5) %variance.valid.local, i64 %t.1233, !dbg !15
  store i1 %t.1251, ptr addrspace(5) %t.1253, align 1, !dbg !15
  %t.1254 = load i64, ptr %krn.count.1227.slot, !dbg !15
  %t.1255 = add i64 %t.1254, 1, !dbg !15
  store i64 %t.1255, ptr %krn.count.1227.slot, !dbg !15
  br label %count.head.1228, !dbg !8
count.end.1230:
  %t.1256 = load i64, ptr %krn.count.667.slot, !dbg !15
  %t.1257 = add i64 %t.1256, 1024, !dbg !15
  store i64 %t.1257, ptr %krn.count.667.slot, !dbg !15
  br label %for.head.668, !dbg !15
for.end.670:
  %t.1258 = load i64, ptr %variance.box0.low.slot, !dbg !16
  %t.1259 = load i64, ptr %variance.box0.high.slot, !dbg !16
  %t.1260 = load i64, ptr %variance.box1.low.slot, !dbg !16
  %t.1261 = load i64, ptr %variance.box1.high.slot, !dbg !16
  store i64 %t.1258, ptr %scale.box0.low.slot, !dbg !16
  store i64 %t.1259, ptr %scale.box0.high.slot, !dbg !16
  store i64 %t.1260, ptr %scale.box1.low.slot, !dbg !16
  store i64 %t.1261, ptr %scale.box1.high.slot, !dbg !16
  %t.1262 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !16
  %t.1263 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !16
  %t.1264 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !16
  %t.1265 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !16
  %t.1266 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !16
  %t.1267 = mul i32 %t.1263, %t.1265, !dbg !16
  %t.1268 = mul i32 %t.1264, %t.1265, !dbg !16
  %t.1269 = mul i32 %t.1268, %t.1266, !dbg !16
  %t.1270 = add i32 %t.1262, %t.1267, !dbg !16
  %t.1271 = add i32 %t.1270, %t.1269, !dbg !16
  %t.1272 = zext i32 %t.1271 to i64, !dbg !16
  store i64 0, ptr %krn.count.1273.slot, !dbg !16
  br label %count.head.1274, !dbg !16
count.head.1274:
  %t.1277 = load i64, ptr %krn.count.1273.slot, !dbg !16
  %t.1278 = icmp slt i64 %t.1277, 1, !dbg !16
  br i1 %t.1278, label %count.body.1275, label %count.end.1276, !dbg !16
count.body.1275:
  %t.1279 = load i64, ptr %krn.count.1273.slot, !dbg !16
  %t.1280 = mul i64 %t.1279, 128, !dbg !16
  %t.1281 = add i64 %t.1272, %t.1280, !dbg !16
  %t.1282 = icmp ult i64 %t.1281, 1, !dbg !16
  %t.1283 = select i1 %t.1282, i64 %t.1281, i64 0, !dbg !16
  %t.1284 = urem i64 %t.1283, 1, !dbg !16
  %t.1285 = udiv i64 %t.1283, 1, !dbg !16
  %t.1286 = getelementptr float, ptr addrspace(5) %variance.local, i64 %t.1279, !dbg !16
  %t.1287 = getelementptr i1, ptr addrspace(5) %variance.valid.local, i64 %t.1279, !dbg !16
  %t.1288 = load float, ptr addrspace(5) %t.1286, align 4, !dbg !16
  %t.1289 = load i1, ptr addrspace(5) %t.1287, align 1, !dbg !16
  %t.1290 = sitofp i64 %x_n1 to float, !dbg !16
  %t.1291 = fdiv float %t.1288, %t.1290, !dbg !16
  %t.1292 = fadd float %t.1291, 0x3EE4F8B580000000, !dbg !16
  %t.1293 = call float @llvm.sqrt.f32(float %t.1292), !dbg !16
  %t.1294 = fdiv float 0x3FF0000000000000, %t.1293, !dbg !16
  %t.1295 = getelementptr float, ptr addrspace(5) %scale.local, i64 %t.1279, !dbg !16
  store float %t.1294, ptr addrspace(5) %t.1295, align 4, !dbg !16
  %t.1296 = getelementptr i1, ptr addrspace(5) %scale.valid.local, i64 %t.1279, !dbg !16
  store i1 %t.1289, ptr addrspace(5) %t.1296, align 1, !dbg !16
  %t.1297 = load i64, ptr %krn.count.1273.slot, !dbg !16
  %t.1298 = add i64 %t.1297, 1, !dbg !16
  store i64 %t.1298, ptr %krn.count.1273.slot, !dbg !16
  br label %count.head.1274, !dbg !8
count.end.1276:
  store i64 0, ptr %krn.count.1299.slot, !dbg !17
  br label %for.head.1300, !dbg !17
for.head.1300:
  %t.1303 = load i64, ptr %krn.count.1299.slot, !dbg !17
  %t.1304 = icmp slt i64 %t.1303, %x_n1, !dbg !17
  br i1 %t.1304, label %for.body.1301, label %for.end.1302, !dbg !17
for.body.1301:
  %t.1305 = load i64, ptr %krn.count.1299.slot, !dbg !17
  store i64 %t.1305, ptr %cs_start_3.slot, !dbg !17
  call void @llvm.nvvm.barrier0(), !dbg !18
  %t.1307 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !18
  %t.1308 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !18
  %t.1309 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !18
  %t.1310 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !18
  %t.1311 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !18
  %t.1312 = mul i32 %t.1308, %t.1310, !dbg !18
  %t.1313 = mul i32 %t.1309, %t.1310, !dbg !18
  %t.1314 = mul i32 %t.1313, %t.1311, !dbg !18
  %t.1315 = add i32 %t.1307, %t.1312, !dbg !18
  %t.1316 = add i32 %t.1315, %t.1314, !dbg !18
  %t.1317 = zext i32 %t.1316 to i64, !dbg !18
  store i64 0, ptr %krn.count.1318.slot, !dbg !18
  br label %count.head.1319, !dbg !18
count.head.1319:
  %t.1322 = load i64, ptr %krn.count.1318.slot, !dbg !18
  %t.1323 = icmp slt i64 %t.1322, 1, !dbg !18
  br i1 %t.1323, label %count.body.1320, label %count.end.1321, !dbg !18
count.body.1320:
  %t.1324 = load i64, ptr %krn.count.1318.slot, !dbg !18
  %t.1325 = mul i64 %t.1324, 128, !dbg !18
  %t.1326 = add i64 %t.1317, %t.1325, !dbg !18
  %t.1327 = icmp ult i64 %t.1326, 1, !dbg !18
  %t.1328 = select i1 %t.1327, i64 %t.1326, i64 0, !dbg !18
  %t.1329 = urem i64 %t.1328, 1, !dbg !18
  %t.1330 = udiv i64 %t.1328, 1, !dbg !18
  %t.1331 = getelementptr float, ptr addrspace(5) %mean.local, i64 %t.1324, !dbg !18
  %t.1332 = getelementptr i1, ptr addrspace(5) %mean.valid.local, i64 %t.1324, !dbg !18
  %t.1333 = load float, ptr addrspace(5) %t.1331, align 4, !dbg !18
  %t.1334 = load i1, ptr addrspace(5) %t.1332, align 1, !dbg !18
  br i1 %t.1327, label %stage.store.1335, label %stage.skip.1336, !dbg !18
stage.store.1335:
  %t.1337 = mul i64 %t.1330, 16, !dbg !18
  %t.1338 = mul i64 %t.1329, 4, !dbg !18
  %t.1339 = add i64 %t.1337, %t.1338, !dbg !18
  %t.1340 = lshr i64 %t.1339, 2, !dbg !18
  %t.1341 = and i64 %t.1339, 3, !dbg !18
  %t.1342 = shl i64 %t.1340, 2, !dbg !18
  %t.1343 = add i64 %t.1342, %t.1341, !dbg !18
  %t.1344 = getelementptr i8, ptr addrspace(3) @krn.stage.1306, i64 %t.1343, !dbg !18
  store float %t.1333, ptr addrspace(3) %t.1344, align 4, !dbg !18
  %t.1345 = mul i64 %t.1330, 16, !dbg !18
  %t.1346 = mul i64 %t.1329, 4, !dbg !18
  %t.1347 = add i64 %t.1345, %t.1346, !dbg !18
  %t.1348 = lshr i64 %t.1347, 2, !dbg !18
  %t.1349 = and i64 %t.1347, 3, !dbg !18
  %t.1350 = shl i64 %t.1348, 2, !dbg !18
  %t.1351 = add i64 %t.1350, %t.1349, !dbg !18
  %t.1352 = getelementptr i8, ptr addrspace(3) @krn.stage.1306.valid, i64 %t.1351, !dbg !18
  store i1 %t.1334, ptr addrspace(3) %t.1352, align 1, !dbg !18
  br label %stage.skip.1336, !dbg !18
stage.skip.1336:
  %t.1353 = load i64, ptr %krn.count.1318.slot, !dbg !18
  %t.1354 = add i64 %t.1353, 1, !dbg !18
  store i64 %t.1354, ptr %krn.count.1318.slot, !dbg !18
  br label %count.head.1319, !dbg !8
count.end.1321:
  call void @llvm.nvvm.barrier0(), !dbg !18
  call void @llvm.nvvm.barrier0(), !dbg !18
  %t.1356 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !18
  %t.1357 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !18
  %t.1358 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !18
  %t.1359 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !18
  %t.1360 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !18
  %t.1361 = mul i32 %t.1357, %t.1359, !dbg !18
  %t.1362 = mul i32 %t.1358, %t.1359, !dbg !18
  %t.1363 = mul i32 %t.1362, %t.1360, !dbg !18
  %t.1364 = add i32 %t.1356, %t.1361, !dbg !18
  %t.1365 = add i32 %t.1364, %t.1363, !dbg !18
  %t.1366 = zext i32 %t.1365 to i64, !dbg !18
  store i64 0, ptr %krn.count.1367.slot, !dbg !18
  br label %count.head.1368, !dbg !18
count.head.1368:
  %t.1371 = load i64, ptr %krn.count.1367.slot, !dbg !18
  %t.1372 = icmp slt i64 %t.1371, 1, !dbg !18
  br i1 %t.1372, label %count.body.1369, label %count.end.1370, !dbg !18
count.body.1369:
  %t.1373 = load i64, ptr %krn.count.1367.slot, !dbg !18
  %t.1374 = mul i64 %t.1373, 128, !dbg !18
  %t.1375 = add i64 %t.1366, %t.1374, !dbg !18
  %t.1376 = icmp ult i64 %t.1375, 1, !dbg !18
  %t.1377 = select i1 %t.1376, i64 %t.1375, i64 0, !dbg !18
  %t.1378 = urem i64 %t.1377, 1, !dbg !18
  %t.1379 = udiv i64 %t.1377, 1, !dbg !18
  %t.1380 = getelementptr float, ptr addrspace(5) %scale.local, i64 %t.1373, !dbg !18
  %t.1381 = getelementptr i1, ptr addrspace(5) %scale.valid.local, i64 %t.1373, !dbg !18
  %t.1382 = load float, ptr addrspace(5) %t.1380, align 4, !dbg !18
  %t.1383 = load i1, ptr addrspace(5) %t.1381, align 1, !dbg !18
  br i1 %t.1376, label %stage.store.1384, label %stage.skip.1385, !dbg !18
stage.store.1384:
  %t.1386 = mul i64 %t.1379, 16, !dbg !18
  %t.1387 = mul i64 %t.1378, 4, !dbg !18
  %t.1388 = add i64 %t.1386, %t.1387, !dbg !18
  %t.1389 = lshr i64 %t.1388, 2, !dbg !18
  %t.1390 = and i64 %t.1388, 3, !dbg !18
  %t.1391 = shl i64 %t.1389, 2, !dbg !18
  %t.1392 = add i64 %t.1391, %t.1390, !dbg !18
  %t.1393 = getelementptr i8, ptr addrspace(3) @krn.stage.1355, i64 %t.1392, !dbg !18
  store float %t.1382, ptr addrspace(3) %t.1393, align 4, !dbg !18
  %t.1394 = mul i64 %t.1379, 16, !dbg !18
  %t.1395 = mul i64 %t.1378, 4, !dbg !18
  %t.1396 = add i64 %t.1394, %t.1395, !dbg !18
  %t.1397 = lshr i64 %t.1396, 2, !dbg !18
  %t.1398 = and i64 %t.1396, 3, !dbg !18
  %t.1399 = shl i64 %t.1397, 2, !dbg !18
  %t.1400 = add i64 %t.1399, %t.1398, !dbg !18
  %t.1401 = getelementptr i8, ptr addrspace(3) @krn.stage.1355.valid, i64 %t.1400, !dbg !18
  store i1 %t.1383, ptr addrspace(3) %t.1401, align 1, !dbg !18
  br label %stage.skip.1385, !dbg !18
stage.skip.1385:
  %t.1402 = load i64, ptr %krn.count.1367.slot, !dbg !18
  %t.1403 = add i64 %t.1402, 1, !dbg !18
  store i64 %t.1403, ptr %krn.count.1367.slot, !dbg !18
  br label %count.head.1368, !dbg !8
count.end.1370:
  call void @llvm.nvvm.barrier0(), !dbg !18
  %t.1404 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !18
  %t.1405 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !18
  %t.1406 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !18
  %t.1407 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !18
  %t.1408 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y(), !dbg !18
  %t.1409 = mul i32 %t.1405, %t.1407, !dbg !18
  %t.1410 = mul i32 %t.1406, %t.1407, !dbg !18
  %t.1411 = mul i32 %t.1410, %t.1408, !dbg !18
  %t.1412 = add i32 %t.1404, %t.1409, !dbg !18
  %t.1413 = add i32 %t.1412, %t.1411, !dbg !18
  %t.1414 = zext i32 %t.1413 to i64, !dbg !18
  store i64 0, ptr %krn.count.1415.slot, !dbg !18
  br label %count.head.1416, !dbg !18
count.head.1416:
  %t.1419 = load i64, ptr %krn.count.1415.slot, !dbg !18
  %t.1420 = icmp slt i64 %t.1419, 8, !dbg !18
  br i1 %t.1420, label %count.body.1417, label %count.end.1418, !dbg !18
count.body.1417:
  %t.1421 = load i64, ptr %krn.count.1415.slot, !dbg !18
  %t.1422 = mul i64 %t.1421, 128, !dbg !18
  %t.1423 = add i64 %t.1414, %t.1422, !dbg !18
  %t.1424 = icmp ult i64 %t.1423, 1024, !dbg !18
  %t.1425 = select i1 %t.1424, i64 %t.1423, i64 1023, !dbg !18
  %t.1426 = urem i64 %t.1425, 1024, !dbg !18
  %t.1427 = udiv i64 %t.1425, 1024, !dbg !18
  %t.1428 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !18
  %t.1429 = zext i32 %t.1428 to i64, !dbg !18
  %t.1430 = mul i64 %t.1429, 1, !dbg !18
  %t.1431 = add i64 %t.1430, 0, !dbg !18
  %t.1432 = icmp ult i64 %t.1431, %x_n0, !dbg !18
  %t.1433 = load i64, ptr %cs_start_3.slot, !dbg !18
  %t.1434 = add i64 %t.1433, %t.1426, !dbg !18
  %t.1435 = icmp ult i64 %t.1434, %x_n1, !dbg !18
  %t.1436 = and i1 %t.1432, %t.1435, !dbg !18
  br i1 %t.1436, label %tile.load.1437, label %tile.miss.1438, !dbg !18
tile.load.1437:
  %t.1440 = mul i64 %t.1431, %x_s0, !dbg !18
  %t.1441 = add i64 %x_off, %t.1440, !dbg !18
  %t.1442 = mul i64 %t.1434, %x_s1, !dbg !18
  %t.1443 = add i64 %t.1441, %t.1442, !dbg !18
  %t.1444 = getelementptr float, ptr addrspace(1) %x, i64 %t.1443, !dbg !18
  %t.1445 = load float, ptr addrspace(1) %t.1444, align 4, !dbg !18
  br label %tile.end.1439, !dbg !18
tile.miss.1438:
  br label %tile.end.1439, !dbg !18
tile.end.1439:
  %t.1446 = phi float [ %t.1445, %tile.load.1437 ], [ 0x0000000000000000, %tile.miss.1438 ], !dbg !18
  %t.1447 = mul i64 0, 16, !dbg !18
  %t.1448 = mul i64 0, 4, !dbg !18
  %t.1449 = add i64 %t.1447, %t.1448, !dbg !18
  %t.1450 = lshr i64 %t.1449, 2, !dbg !18
  %t.1451 = and i64 %t.1449, 3, !dbg !18
  %t.1452 = shl i64 %t.1450, 2, !dbg !18
  %t.1453 = add i64 %t.1452, %t.1451, !dbg !18
  %t.1454 = getelementptr i8, ptr addrspace(3) @krn.stage.1306, i64 %t.1453, !dbg !18
  %t.1455 = load float, ptr addrspace(3) %t.1454, align 4, !dbg !18
  %t.1456 = mul i64 0, 16, !dbg !18
  %t.1457 = mul i64 0, 4, !dbg !18
  %t.1458 = add i64 %t.1456, %t.1457, !dbg !18
  %t.1459 = lshr i64 %t.1458, 2, !dbg !18
  %t.1460 = and i64 %t.1458, 3, !dbg !18
  %t.1461 = shl i64 %t.1459, 2, !dbg !18
  %t.1462 = add i64 %t.1461, %t.1460, !dbg !18
  %t.1463 = getelementptr i8, ptr addrspace(3) @krn.stage.1306.valid, i64 %t.1462, !dbg !18
  %t.1464 = load i1, ptr addrspace(3) %t.1463, align 1, !dbg !18
  %t.1465 = fsub float %t.1446, %t.1455, !dbg !18
  %t.1466 = and i1 %t.1436, %t.1464, !dbg !18
  %t.1467 = mul i64 0, 16, !dbg !18
  %t.1468 = mul i64 0, 4, !dbg !18
  %t.1469 = add i64 %t.1467, %t.1468, !dbg !18
  %t.1470 = lshr i64 %t.1469, 2, !dbg !18
  %t.1471 = and i64 %t.1469, 3, !dbg !18
  %t.1472 = shl i64 %t.1470, 2, !dbg !18
  %t.1473 = add i64 %t.1472, %t.1471, !dbg !18
  %t.1474 = getelementptr i8, ptr addrspace(3) @krn.stage.1355, i64 %t.1473, !dbg !18
  %t.1475 = load float, ptr addrspace(3) %t.1474, align 4, !dbg !18
  %t.1476 = mul i64 0, 16, !dbg !18
  %t.1477 = mul i64 0, 4, !dbg !18
  %t.1478 = add i64 %t.1476, %t.1477, !dbg !18
  %t.1479 = lshr i64 %t.1478, 2, !dbg !18
  %t.1480 = and i64 %t.1478, 3, !dbg !18
  %t.1481 = shl i64 %t.1479, 2, !dbg !18
  %t.1482 = add i64 %t.1481, %t.1480, !dbg !18
  %t.1483 = getelementptr i8, ptr addrspace(3) @krn.stage.1355.valid, i64 %t.1482, !dbg !18
  %t.1484 = load i1, ptr addrspace(3) %t.1483, align 1, !dbg !18
  %t.1485 = fmul float %t.1465, %t.1475, !dbg !18
  %t.1486 = and i1 %t.1466, %t.1484, !dbg !18
  %t.1487 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !18
  %t.1488 = zext i32 %t.1487 to i64, !dbg !18
  %t.1489 = mul i64 %t.1488, 1, !dbg !18
  %t.1490 = add i64 %t.1489, %t.1427, !dbg !18
  %t.1491 = icmp ult i64 %t.1490, %y_n0, !dbg !18
  %t.1492 = load i64, ptr %cs_start_3.slot, !dbg !18
  %t.1493 = add i64 %t.1492, %t.1426, !dbg !18
  %t.1494 = icmp ult i64 %t.1493, %y_n1, !dbg !18
  %t.1495 = and i1 %t.1486, %t.1424, !dbg !18
  %t.1496 = and i1 %t.1495, %t.1491, !dbg !18
  %t.1497 = and i1 %t.1496, %t.1494, !dbg !18
  br i1 %t.1497, label %guard.taken.1498, label %guard.skip.1499, !dbg !18
guard.taken.1498:
  %t.1500 = mul i64 %t.1490, %y_s0, !dbg !18
  %t.1501 = add i64 %y_off, %t.1500, !dbg !18
  %t.1502 = mul i64 %t.1493, %y_s1, !dbg !18
  %t.1503 = add i64 %t.1501, %t.1502, !dbg !18
  %t.1504 = getelementptr float, ptr addrspace(1) %y, i64 %t.1503, !dbg !18
  store float %t.1485, ptr addrspace(1) %t.1504, align 4, !dbg !18
  br label %guard.skip.1499, !dbg !18
guard.skip.1499:
  %t.1505 = load i64, ptr %krn.count.1415.slot, !dbg !18
  %t.1506 = add i64 %t.1505, 1, !dbg !18
  store i64 %t.1506, ptr %krn.count.1415.slot, !dbg !18
  br label %count.head.1416, !dbg !8
count.end.1418:
  %t.1507 = load i64, ptr %krn.count.1299.slot, !dbg !18
  %t.1508 = add i64 %t.1507, 1024, !dbg !18
  store i64 %t.1508, ptr %krn.count.1299.slot, !dbg !18
  br label %for.head.1300, !dbg !18
for.end.1302:
  ret void, !dbg !6
}
!nvvmir.version = !{!0}
!0 = !{i32 2, i32 0, i32 3, i32 2}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!nvvm.annotations = !{!19}
!1 = !DIFile(filename: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_040_layernorm/_krn.py", directory: "/tmp/krn-adhoc/krn/krn.py/examples/kernelbench/L1_040_layernorm")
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
!19 = !{ptr @layer_norm_rows, !"maxntidx", i32 128, !"maxntidy", i32 1, !"maxntidz", i32 1}
