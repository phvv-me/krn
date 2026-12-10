target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64v1.5-unknown-unknown"
@shared.slots_i32 = internal addrspace(3) global [16 x i32] undef, align 16
@shared.slots_f32 = internal addrspace(3) global [16 x float] undef, align 16
declare i64 @llvm.spv.thread.id.in.group.i64(i32)
declare i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32)
declare i64 @llvm.spv.group.id.i64(i32)
declare i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv()
declare i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32, i32, i32)
declare void @_Z22__spirv_ControlBarrieriii(i32, i32, i32) convergent nounwind

define spir_kernel void @mean_halves(ptr addrspace(1) readonly nocapture %x, i64 %x_n0, i64 %x_n1, i64 %x_s0, i64 %x_s1, i64 %x_off, ptr addrspace(1) noalias nocapture %out, i64 %out_n0, i64 %out_n1, i64 %out_s0, i64 %out_s1, i64 %out_off) !intel_reqd_sub_group_size !{i32 16} !dbg !5 {
krn.entry:
  %local.44.slot = alloca [4 x i8], !dbg !6
  %local.45.slot = alloca [4 x i32], !dbg !6
  %local.104.slot = alloca [4 x i8], !dbg !6
  %local.105.slot = alloca [4 x float], !dbg !6
  %local.111.slot = alloca [2 x float], !dbg !6
  %local.44.local = getelementptr i8, ptr %local.44.slot, i64 0, !dbg !6
  %local.45.local = getelementptr i32, ptr %local.45.slot, i64 0, !dbg !6
  %local.104.local = getelementptr i8, ptr %local.104.slot, i64 0, !dbg !6
  %local.105.local = getelementptr float, ptr %local.105.slot, i64 0, !dbg !6
  %local.111.local = getelementptr float, ptr %local.111.slot, i64 0, !dbg !6
  %t.1 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !6
  %t.2 = trunc i64 %t.1 to i32, !dbg !6
  %t.3 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !6
  %t.4 = trunc i64 %t.3 to i32, !dbg !6
  %t.5 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !6
  %t.6 = trunc i64 %t.5 to i32, !dbg !6
  %t.7 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !6
  %t.8 = trunc i64 %t.7 to i32, !dbg !6
  %t.9 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !6
  %t.10 = trunc i64 %t.9 to i32, !dbg !6
  %t.11 = mul i32 %t.4, %t.8, !dbg !6
  %t.12 = mul i32 %t.6, %t.8, !dbg !6
  %t.13 = mul i32 %t.12, %t.10, !dbg !6
  %t.14 = add i32 %t.2, %t.11, !dbg !6
  %t.15 = add i32 %t.14, %t.13, !dbg !6
  %t.16 = call i64 @llvm.spv.group.id.i64(i32 1), !dbg !7
  %t.17 = trunc i64 %t.16 to i32, !dbg !7
  %t.18 = zext i32 %t.17 to i64, !dbg !7
  %t.19 = mul i64 %t.18, 2, !dbg !7
  %t.20 = call i64 @llvm.spv.group.id.i64(i32 0), !dbg !7
  %t.21 = trunc i64 %t.20 to i32, !dbg !7
  %t.22 = zext i32 %t.21 to i64, !dbg !7
  %t.23 = mul i64 %t.22, 2, !dbg !7
  %t.24 = mul i64 %t.18, 8, !dbg !8
  %t.25 = mul i64 %t.22, 256, !dbg !8
  br label %for.head.26, !dbg !9
for.head.26:
  %t.30 = phi i64 [ 0, %krn.entry ], [ %t.196, %for.end.171 ], !dbg !9
  %t.31 = icmp slt i64 %t.30, 4, !dbg !9
  br i1 %t.31, label %for.body.27, label %for.end.28, !dbg !9
for.body.27:
  %t.32 = trunc i64 %t.30 to i32, !dbg !9
  %t.33 = and i32 %t.32, 1, !dbg !9
  %t.34 = ashr i32 %t.32, 1, !dbg !9
  br label %for.head.35, !dbg !9
for.head.35:
  %t.39 = phi i64 [ 0, %for.body.27 ], [ %t.60, %for.body.36 ], !dbg !9
  %t.40 = phi i32 [ 0, %for.body.27 ], [ %t.59, %for.body.36 ], !dbg !9
  %t.41 = icmp slt i64 %t.39, 2, !dbg !9
  br i1 %t.41, label %for.body.36, label %for.end.37, !dbg !9
for.body.36:
  %t.42 = trunc i64 %t.39 to i32, !dbg !9
  %t.43 = mul i32 %t.42, 256, !dbg !9
  %t.44 = add i32 %t.43, %t.15, !dbg !9
  %t.45 = and i32 %t.44, 127, !dbg !9
  %t.46 = ashr i32 %t.44, 7, !dbg !9
  %t.47 = mul i32 %t.34, 4, !dbg !9
  %t.48 = add i32 %t.47, %t.46, !dbg !9
  %t.49 = mul i32 %t.33, 128, !dbg !9
  %t.50 = add i32 %t.49, %t.45, !dbg !9
  %t.51 = sext i32 %t.48 to i64, !dbg !9
  %t.52 = sext i32 %t.50 to i64, !dbg !9
  %t.53 = add i64 %t.24, %t.51, !dbg !9
  %t.54 = icmp slt i64 %t.53, %x_n0, !dbg !9
  %t.55 = add i64 %t.25, %t.52, !dbg !9
  %t.56 = icmp slt i64 %t.55, %x_n1, !dbg !9
  %t.57 = and i1 %t.54, %t.56, !dbg !9
  %t.58 = select i1 %t.57, i32 1, i32 0, !dbg !9
  %t.59 = add i32 %t.40, %t.58, !dbg !9
  %t.60 = add i64 %t.39, 1, !dbg !9
  br label %for.head.35, !llvm.loop !11, !dbg !9
for.end.37:
  %t.61 = bitcast i32 %t.40 to i32, !dbg !9
  %t.62 = bitcast i32 %t.61 to i32, !dbg !9
  %t.63 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.64 = lshr i32 15, 8, !dbg !9
  %t.65 = and i32 %t.64, 15, !dbg !9
  %t.66 = xor i32 %t.65, 15, !dbg !9
  %t.67 = and i32 %t.63, %t.66, !dbg !9
  %t.68 = xor i32 %t.63, 8, !dbg !9
  %t.69 = and i32 %t.68, %t.65, !dbg !9
  %t.70 = and i32 %t.63, %t.65, !dbg !9
  %t.71 = icmp eq i32 %t.69, %t.70, !dbg !9
  %t.72 = and i32 %t.68, 15, !dbg !9
  %t.73 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.62, i32 %t.72), !dbg !9
  %t.74 = select i1 %t.71, i32 %t.73, i32 %t.62, !dbg !9
  %t.75 = bitcast i32 %t.74 to i32, !dbg !9
  %t.76 = bitcast i32 %t.75 to i32, !dbg !9
  %t.77 = add i32 %t.40, %t.76, !dbg !9
  %t.78 = bitcast i32 %t.77 to i32, !dbg !9
  %t.79 = bitcast i32 %t.78 to i32, !dbg !9
  %t.80 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.81 = lshr i32 15, 8, !dbg !9
  %t.82 = and i32 %t.81, 15, !dbg !9
  %t.83 = xor i32 %t.82, 15, !dbg !9
  %t.84 = and i32 %t.80, %t.83, !dbg !9
  %t.85 = xor i32 %t.80, 4, !dbg !9
  %t.86 = and i32 %t.85, %t.82, !dbg !9
  %t.87 = and i32 %t.80, %t.82, !dbg !9
  %t.88 = icmp eq i32 %t.86, %t.87, !dbg !9
  %t.89 = and i32 %t.85, 15, !dbg !9
  %t.90 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.79, i32 %t.89), !dbg !9
  %t.91 = select i1 %t.88, i32 %t.90, i32 %t.79, !dbg !9
  %t.92 = bitcast i32 %t.91 to i32, !dbg !9
  %t.93 = bitcast i32 %t.92 to i32, !dbg !9
  %t.94 = add i32 %t.77, %t.93, !dbg !9
  %t.95 = bitcast i32 %t.94 to i32, !dbg !9
  %t.96 = bitcast i32 %t.95 to i32, !dbg !9
  %t.97 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.98 = lshr i32 15, 8, !dbg !9
  %t.99 = and i32 %t.98, 15, !dbg !9
  %t.100 = xor i32 %t.99, 15, !dbg !9
  %t.101 = and i32 %t.97, %t.100, !dbg !9
  %t.102 = xor i32 %t.97, 2, !dbg !9
  %t.103 = and i32 %t.102, %t.99, !dbg !9
  %t.104 = and i32 %t.97, %t.99, !dbg !9
  %t.105 = icmp eq i32 %t.103, %t.104, !dbg !9
  %t.106 = and i32 %t.102, 15, !dbg !9
  %t.107 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.96, i32 %t.106), !dbg !9
  %t.108 = select i1 %t.105, i32 %t.107, i32 %t.96, !dbg !9
  %t.109 = bitcast i32 %t.108 to i32, !dbg !9
  %t.110 = bitcast i32 %t.109 to i32, !dbg !9
  %t.111 = add i32 %t.94, %t.110, !dbg !9
  %t.112 = bitcast i32 %t.111 to i32, !dbg !9
  %t.113 = bitcast i32 %t.112 to i32, !dbg !9
  %t.114 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.115 = lshr i32 15, 8, !dbg !9
  %t.116 = and i32 %t.115, 15, !dbg !9
  %t.117 = xor i32 %t.116, 15, !dbg !9
  %t.118 = and i32 %t.114, %t.117, !dbg !9
  %t.119 = xor i32 %t.114, 1, !dbg !9
  %t.120 = and i32 %t.119, %t.116, !dbg !9
  %t.121 = and i32 %t.114, %t.116, !dbg !9
  %t.122 = icmp eq i32 %t.120, %t.121, !dbg !9
  %t.123 = and i32 %t.119, 15, !dbg !9
  %t.124 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.113, i32 %t.123), !dbg !9
  %t.125 = select i1 %t.122, i32 %t.124, i32 %t.113, !dbg !9
  %t.126 = bitcast i32 %t.125 to i32, !dbg !9
  %t.127 = bitcast i32 %t.126 to i32, !dbg !9
  %t.128 = add i32 %t.111, %t.127, !dbg !9
  %t.129 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !9
  %t.130 = trunc i64 %t.129 to i32, !dbg !9
  %t.131 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !9
  %t.132 = trunc i64 %t.131 to i32, !dbg !9
  %t.133 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !9
  %t.134 = trunc i64 %t.133 to i32, !dbg !9
  %t.135 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !9
  %t.136 = trunc i64 %t.135 to i32, !dbg !9
  %t.137 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !9
  %t.138 = trunc i64 %t.137 to i32, !dbg !9
  %t.139 = mul i32 %t.132, %t.136, !dbg !9
  %t.140 = mul i32 %t.134, %t.136, !dbg !9
  %t.141 = mul i32 %t.140, %t.138, !dbg !9
  %t.142 = add i32 %t.130, %t.139, !dbg !9
  %t.143 = add i32 %t.142, %t.141, !dbg !9
  %t.144 = udiv i32 %t.143, 16, !dbg !9
  %t.145 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !9
  %t.146 = trunc i64 %t.145 to i32, !dbg !9
  %t.147 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !9
  %t.148 = trunc i64 %t.147 to i32, !dbg !9
  %t.149 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !9
  %t.150 = trunc i64 %t.149 to i32, !dbg !9
  %t.151 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !9
  %t.152 = trunc i64 %t.151 to i32, !dbg !9
  %t.153 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !9
  %t.154 = trunc i64 %t.153 to i32, !dbg !9
  %t.155 = mul i32 %t.148, %t.152, !dbg !9
  %t.156 = mul i32 %t.150, %t.152, !dbg !9
  %t.157 = mul i32 %t.156, %t.154, !dbg !9
  %t.158 = add i32 %t.146, %t.155, !dbg !9
  %t.159 = add i32 %t.158, %t.157, !dbg !9
  %t.160 = urem i32 %t.159, 16, !dbg !9
  %t.161 = icmp eq i32 %t.160, 0, !dbg !9
  br i1 %t.161, label %if.then.162, label %if.else.163, !dbg !9
if.then.162:
  %t.165 = sext i32 %t.144 to i64, !dbg !9
  %t.166 = getelementptr i32, ptr addrspace(3) @shared.slots_i32, i64 %t.165, !dbg !9
  store i32 %t.128, ptr addrspace(3) %t.166, align 4, !dbg !9
  br label %if.end.164, !dbg !9
if.else.163:
  br label %if.end.164, !dbg !9
if.end.164:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !9
  %t.167 = getelementptr i32, ptr addrspace(3) @shared.slots_i32, i64 0, !dbg !9
  %t.168 = load i32, ptr addrspace(3) %t.167, align 4, !dbg !9
  br label %for.head.169, !dbg !9
for.head.169:
  %t.173 = phi i64 [ 1, %if.end.164 ], [ %t.181, %for.body.170 ], !dbg !9
  %t.174 = phi i32 [ %t.168, %if.end.164 ], [ %t.180, %for.body.170 ], !dbg !9
  %t.175 = icmp slt i64 %t.173, 16, !dbg !9
  br i1 %t.175, label %for.body.170, label %for.end.171, !dbg !9
for.body.170:
  %t.176 = trunc i64 %t.173 to i32, !dbg !9
  %t.177 = sext i32 %t.176 to i64, !dbg !9
  %t.178 = getelementptr i32, ptr addrspace(3) @shared.slots_i32, i64 %t.177, !dbg !9
  %t.179 = load i32, ptr addrspace(3) %t.178, align 4, !dbg !9
  %t.180 = add i32 %t.174, %t.179, !dbg !9
  %t.181 = add i64 %t.173, 1, !dbg !9
  br label %for.head.169, !dbg !9
for.end.171:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !9
  %t.182 = sext i32 %t.32 to i64, !dbg !9
  %t.183 = getelementptr i32, ptr %local.45.local, i64 %t.182, !dbg !9
  store i32 %t.174, ptr %t.183, align 4, !dbg !9
  %t.184 = mul i32 %t.34, 4, !dbg !9
  %t.185 = mul i32 %t.33, 128, !dbg !9
  %t.186 = sext i32 %t.184 to i64, !dbg !9
  %t.187 = sext i32 %t.185 to i64, !dbg !9
  %t.188 = add i64 %t.24, %t.186, !dbg !9
  %t.189 = icmp slt i64 %t.188, %x_n0, !dbg !9
  %t.190 = add i64 %t.25, %t.187, !dbg !9
  %t.191 = icmp slt i64 %t.190, %x_n1, !dbg !9
  %t.192 = and i1 %t.189, %t.191, !dbg !9
  %t.193 = sext i32 %t.32 to i64, !dbg !9
  %t.194 = getelementptr i8, ptr %local.44.local, i64 %t.193, !dbg !9
  %t.195 = zext i1 %t.192 to i8, !dbg !9
  store i8 %t.195, ptr %t.194, align 1, !dbg !9
  %t.196 = add i64 %t.30, 1, !dbg !9
  br label %for.head.26, !dbg !9
for.end.28:
  br label %for.head.197, !dbg !9
for.head.197:
  %t.201 = phi i64 [ 0, %for.end.28 ], [ %t.382, %for.end.357 ], !dbg !9
  %t.202 = icmp slt i64 %t.201, 4, !dbg !9
  br i1 %t.202, label %for.body.198, label %for.end.199, !dbg !9
for.body.198:
  %t.203 = trunc i64 %t.201 to i32, !dbg !9
  %t.204 = and i32 %t.203, 1, !dbg !9
  %t.205 = ashr i32 %t.203, 1, !dbg !9
  br label %for.head.206, !dbg !9
for.head.206:
  %t.210 = phi i64 [ 0, %for.body.198 ], [ %t.241, %if.end.234 ], !dbg !9
  %t.211 = icmp slt i64 %t.210, 2, !dbg !9
  br i1 %t.211, label %for.body.207, label %for.end.208, !dbg !9
for.body.207:
  %t.212 = trunc i64 %t.210 to i32, !dbg !9
  %t.213 = mul i32 %t.212, 256, !dbg !9
  %t.214 = add i32 %t.213, %t.15, !dbg !9
  %t.215 = and i32 %t.214, 127, !dbg !9
  %t.216 = ashr i32 %t.214, 7, !dbg !9
  %t.217 = mul i32 %t.205, 4, !dbg !9
  %t.218 = add i32 %t.217, %t.216, !dbg !9
  %t.219 = mul i32 %t.204, 128, !dbg !9
  %t.220 = add i32 %t.219, %t.215, !dbg !9
  %t.221 = sext i32 %t.218 to i64, !dbg !9
  %t.222 = sext i32 %t.220 to i64, !dbg !9
  %t.223 = add i64 %t.24, %t.221, !dbg !9
  %t.224 = icmp slt i64 %t.223, %x_n0, !dbg !9
  %t.225 = mul i64 %t.223, %x_s0, !dbg !9
  %t.226 = add i64 %x_off, %t.225, !dbg !9
  %t.227 = add i64 %t.25, %t.222, !dbg !9
  %t.228 = icmp slt i64 %t.227, %x_n1, !dbg !9
  %t.229 = mul i64 %t.227, %x_s1, !dbg !9
  %t.230 = add i64 %t.226, %t.229, !dbg !9
  %t.231 = and i1 %t.224, %t.228, !dbg !9
  br i1 %t.231, label %if.then.232, label %if.else.233, !dbg !9
if.then.232:
  %t.235 = getelementptr float, ptr addrspace(1) %x, i64 %t.230, !dbg !9
  %t.236 = load float, ptr addrspace(1) %t.235, align 4, !dbg !9
  br label %if.end.234, !dbg !9
if.else.233:
  br label %if.end.234, !dbg !9
if.end.234:
  %t.237 = phi float [ %t.236, %if.then.232 ], [ 0x0000000000000000, %if.else.233 ], !dbg !9
  %t.238 = select i1 %t.231, float %t.237, float 0x8000000000000000, !dbg !9
  %t.239 = sext i32 %t.212 to i64, !dbg !9
  %t.240 = getelementptr float, ptr %local.111.local, i64 %t.239, !dbg !9
  store float %t.238, ptr %t.240, align 4, !dbg !9
  %t.241 = add i64 %t.210, 1, !dbg !9
  br label %for.head.206, !llvm.loop !13, !dbg !9
for.end.208:
  %t.242 = getelementptr float, ptr %local.111.local, i64 0, !dbg !9
  %t.243 = load float, ptr %t.242, align 4, !dbg !9
  %t.244 = getelementptr float, ptr %local.111.local, i64 1, !dbg !9
  %t.245 = load float, ptr %t.244, align 4, !dbg !9
  %t.246 = fadd float %t.243, %t.245, !dbg !9
  %t.247 = bitcast float %t.246 to i32, !dbg !9
  %t.248 = bitcast i32 %t.247 to i32, !dbg !9
  %t.249 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.250 = lshr i32 15, 8, !dbg !9
  %t.251 = and i32 %t.250, 15, !dbg !9
  %t.252 = xor i32 %t.251, 15, !dbg !9
  %t.253 = and i32 %t.249, %t.252, !dbg !9
  %t.254 = xor i32 %t.249, 8, !dbg !9
  %t.255 = and i32 %t.254, %t.251, !dbg !9
  %t.256 = and i32 %t.249, %t.251, !dbg !9
  %t.257 = icmp eq i32 %t.255, %t.256, !dbg !9
  %t.258 = and i32 %t.254, 15, !dbg !9
  %t.259 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.248, i32 %t.258), !dbg !9
  %t.260 = select i1 %t.257, i32 %t.259, i32 %t.248, !dbg !9
  %t.261 = bitcast i32 %t.260 to i32, !dbg !9
  %t.262 = bitcast i32 %t.261 to float, !dbg !9
  %t.263 = fadd float %t.246, %t.262, !dbg !9
  %t.264 = bitcast float %t.263 to i32, !dbg !9
  %t.265 = bitcast i32 %t.264 to i32, !dbg !9
  %t.266 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.267 = lshr i32 15, 8, !dbg !9
  %t.268 = and i32 %t.267, 15, !dbg !9
  %t.269 = xor i32 %t.268, 15, !dbg !9
  %t.270 = and i32 %t.266, %t.269, !dbg !9
  %t.271 = xor i32 %t.266, 4, !dbg !9
  %t.272 = and i32 %t.271, %t.268, !dbg !9
  %t.273 = and i32 %t.266, %t.268, !dbg !9
  %t.274 = icmp eq i32 %t.272, %t.273, !dbg !9
  %t.275 = and i32 %t.271, 15, !dbg !9
  %t.276 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.265, i32 %t.275), !dbg !9
  %t.277 = select i1 %t.274, i32 %t.276, i32 %t.265, !dbg !9
  %t.278 = bitcast i32 %t.277 to i32, !dbg !9
  %t.279 = bitcast i32 %t.278 to float, !dbg !9
  %t.280 = fadd float %t.263, %t.279, !dbg !9
  %t.281 = bitcast float %t.280 to i32, !dbg !9
  %t.282 = bitcast i32 %t.281 to i32, !dbg !9
  %t.283 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.284 = lshr i32 15, 8, !dbg !9
  %t.285 = and i32 %t.284, 15, !dbg !9
  %t.286 = xor i32 %t.285, 15, !dbg !9
  %t.287 = and i32 %t.283, %t.286, !dbg !9
  %t.288 = xor i32 %t.283, 2, !dbg !9
  %t.289 = and i32 %t.288, %t.285, !dbg !9
  %t.290 = and i32 %t.283, %t.285, !dbg !9
  %t.291 = icmp eq i32 %t.289, %t.290, !dbg !9
  %t.292 = and i32 %t.288, 15, !dbg !9
  %t.293 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.282, i32 %t.292), !dbg !9
  %t.294 = select i1 %t.291, i32 %t.293, i32 %t.282, !dbg !9
  %t.295 = bitcast i32 %t.294 to i32, !dbg !9
  %t.296 = bitcast i32 %t.295 to float, !dbg !9
  %t.297 = fadd float %t.280, %t.296, !dbg !9
  %t.298 = bitcast float %t.297 to i32, !dbg !9
  %t.299 = bitcast i32 %t.298 to i32, !dbg !9
  %t.300 = call i32 @_Z40__spirv_BuiltInSubgroupLocalInvocationIdv(), !dbg !9
  %t.301 = lshr i32 15, 8, !dbg !9
  %t.302 = and i32 %t.301, 15, !dbg !9
  %t.303 = xor i32 %t.302, 15, !dbg !9
  %t.304 = and i32 %t.300, %t.303, !dbg !9
  %t.305 = xor i32 %t.300, 1, !dbg !9
  %t.306 = and i32 %t.305, %t.302, !dbg !9
  %t.307 = and i32 %t.300, %t.302, !dbg !9
  %t.308 = icmp eq i32 %t.306, %t.307, !dbg !9
  %t.309 = and i32 %t.305, 15, !dbg !9
  %t.310 = call i32 @_Z30__spirv_GroupNonUniformShuffleijj(i32 3, i32 %t.299, i32 %t.309), !dbg !9
  %t.311 = select i1 %t.308, i32 %t.310, i32 %t.299, !dbg !9
  %t.312 = bitcast i32 %t.311 to i32, !dbg !9
  %t.313 = bitcast i32 %t.312 to float, !dbg !9
  %t.314 = fadd float %t.297, %t.313, !dbg !9
  %t.315 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !9
  %t.316 = trunc i64 %t.315 to i32, !dbg !9
  %t.317 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !9
  %t.318 = trunc i64 %t.317 to i32, !dbg !9
  %t.319 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !9
  %t.320 = trunc i64 %t.319 to i32, !dbg !9
  %t.321 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !9
  %t.322 = trunc i64 %t.321 to i32, !dbg !9
  %t.323 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !9
  %t.324 = trunc i64 %t.323 to i32, !dbg !9
  %t.325 = mul i32 %t.318, %t.322, !dbg !9
  %t.326 = mul i32 %t.320, %t.322, !dbg !9
  %t.327 = mul i32 %t.326, %t.324, !dbg !9
  %t.328 = add i32 %t.316, %t.325, !dbg !9
  %t.329 = add i32 %t.328, %t.327, !dbg !9
  %t.330 = udiv i32 %t.329, 16, !dbg !9
  %t.331 = call i64 @llvm.spv.thread.id.in.group.i64(i32 0), !dbg !9
  %t.332 = trunc i64 %t.331 to i32, !dbg !9
  %t.333 = call i64 @llvm.spv.thread.id.in.group.i64(i32 1), !dbg !9
  %t.334 = trunc i64 %t.333 to i32, !dbg !9
  %t.335 = call i64 @llvm.spv.thread.id.in.group.i64(i32 2), !dbg !9
  %t.336 = trunc i64 %t.335 to i32, !dbg !9
  %t.337 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 0), !dbg !9
  %t.338 = trunc i64 %t.337 to i32, !dbg !9
  %t.339 = call i64 @_Z28__spirv_BuiltInWorkgroupSizei(i32 1), !dbg !9
  %t.340 = trunc i64 %t.339 to i32, !dbg !9
  %t.341 = mul i32 %t.334, %t.338, !dbg !9
  %t.342 = mul i32 %t.336, %t.338, !dbg !9
  %t.343 = mul i32 %t.342, %t.340, !dbg !9
  %t.344 = add i32 %t.332, %t.341, !dbg !9
  %t.345 = add i32 %t.344, %t.343, !dbg !9
  %t.346 = urem i32 %t.345, 16, !dbg !9
  %t.347 = icmp eq i32 %t.346, 0, !dbg !9
  br i1 %t.347, label %if.then.348, label %if.else.349, !dbg !9
if.then.348:
  %t.351 = sext i32 %t.330 to i64, !dbg !9
  %t.352 = getelementptr float, ptr addrspace(3) @shared.slots_f32, i64 %t.351, !dbg !9
  store float %t.314, ptr addrspace(3) %t.352, align 4, !dbg !9
  br label %if.end.350, !dbg !9
if.else.349:
  br label %if.end.350, !dbg !9
if.end.350:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !9
  %t.353 = getelementptr float, ptr addrspace(3) @shared.slots_f32, i64 0, !dbg !9
  %t.354 = load float, ptr addrspace(3) %t.353, align 4, !dbg !9
  br label %for.head.355, !dbg !9
for.head.355:
  %t.359 = phi i64 [ 1, %if.end.350 ], [ %t.367, %for.body.356 ], !dbg !9
  %t.360 = phi float [ %t.354, %if.end.350 ], [ %t.366, %for.body.356 ], !dbg !9
  %t.361 = icmp slt i64 %t.359, 16, !dbg !9
  br i1 %t.361, label %for.body.356, label %for.end.357, !dbg !9
for.body.356:
  %t.362 = trunc i64 %t.359 to i32, !dbg !9
  %t.363 = sext i32 %t.362 to i64, !dbg !9
  %t.364 = getelementptr float, ptr addrspace(3) @shared.slots_f32, i64 %t.363, !dbg !9
  %t.365 = load float, ptr addrspace(3) %t.364, align 4, !dbg !9
  %t.366 = fadd float %t.360, %t.365, !dbg !9
  %t.367 = add i64 %t.359, 1, !dbg !9
  br label %for.head.355, !dbg !9
for.end.357:
  call void @_Z22__spirv_ControlBarrieriii(i32 2, i32 2, i32 776), !dbg !9
  %t.368 = sext i32 %t.203 to i64, !dbg !9
  %t.369 = getelementptr float, ptr %local.105.local, i64 %t.368, !dbg !9
  store float %t.360, ptr %t.369, align 4, !dbg !9
  %t.370 = mul i32 %t.205, 4, !dbg !9
  %t.371 = mul i32 %t.204, 128, !dbg !9
  %t.372 = sext i32 %t.370 to i64, !dbg !9
  %t.373 = sext i32 %t.371 to i64, !dbg !9
  %t.374 = add i64 %t.24, %t.372, !dbg !9
  %t.375 = icmp slt i64 %t.374, %x_n0, !dbg !9
  %t.376 = add i64 %t.25, %t.373, !dbg !9
  %t.377 = icmp slt i64 %t.376, %x_n1, !dbg !9
  %t.378 = and i1 %t.375, %t.377, !dbg !9
  %t.379 = sext i32 %t.203 to i64, !dbg !9
  %t.380 = getelementptr i8, ptr %local.104.local, i64 %t.379, !dbg !9
  %t.381 = zext i1 %t.378 to i8, !dbg !9
  store i8 %t.381, ptr %t.380, align 1, !dbg !9
  %t.382 = add i64 %t.201, 1, !dbg !9
  br label %for.head.197, !dbg !9
for.end.199:
  br label %for.head.383, !dbg !14
for.head.383:
  %t.387 = phi i64 [ 0, %for.end.199 ], [ %t.429, %if.end.427 ], !dbg !14
  %t.388 = icmp slt i64 %t.387, 4, !dbg !14
  br i1 %t.388, label %for.body.384, label %for.end.385, !dbg !14
for.body.384:
  %t.389 = trunc i64 %t.387 to i32, !dbg !14
  %t.390 = and i32 %t.389, 1, !dbg !14
  %t.391 = ashr i32 %t.389, 1, !dbg !14
  %t.392 = mul i32 %t.391, 2, !dbg !9
  %t.393 = add i32 %t.392, %t.390, !dbg !9
  %t.394 = sext i32 %t.393 to i64, !dbg !9
  %t.395 = getelementptr float, ptr %local.105.local, i64 %t.394, !dbg !9
  %t.396 = load float, ptr %t.395, align 4, !dbg !9
  %t.397 = sext i32 %t.393 to i64, !dbg !9
  %t.398 = getelementptr i8, ptr %local.104.local, i64 %t.397, !dbg !9
  %t.399 = load i8, ptr %t.398, align 1, !dbg !9
  %t.400 = icmp ne i8 %t.399, 0, !dbg !9
  %t.401 = sext i32 %t.393 to i64, !dbg !9
  %t.402 = getelementptr i32, ptr %local.45.local, i64 %t.401, !dbg !9
  %t.403 = load i32, ptr %t.402, align 4, !dbg !9
  %t.404 = sext i32 %t.393 to i64, !dbg !9
  %t.405 = getelementptr i8, ptr %local.44.local, i64 %t.404, !dbg !9
  %t.406 = load i8, ptr %t.405, align 1, !dbg !9
  %t.407 = icmp ne i8 %t.406, 0, !dbg !9
  %t.408 = sitofp i32 %t.403 to float, !dbg !9
  %t.409 = fdiv float %t.396, %t.408, !dbg !9
  %t.410 = and i1 %t.400, %t.407, !dbg !9
  %t.411 = sext i32 %t.391 to i64, !dbg !14
  %t.412 = sext i32 %t.390 to i64, !dbg !14
  %t.413 = add i64 %t.19, %t.411, !dbg !14
  %t.414 = icmp slt i64 %t.413, %out_n0, !dbg !14
  %t.415 = mul i64 %t.413, %out_s0, !dbg !14
  %t.416 = add i64 %out_off, %t.415, !dbg !14
  %t.417 = add i64 %t.23, %t.412, !dbg !14
  %t.418 = icmp slt i64 %t.417, %out_n1, !dbg !14
  %t.419 = mul i64 %t.417, %out_s1, !dbg !14
  %t.420 = add i64 %t.416, %t.419, !dbg !14
  %t.421 = icmp slt i32 %t.15, 1, !dbg !14
  %t.422 = and i1 %t.421, %t.410, !dbg !14
  %t.423 = and i1 %t.422, %t.414, !dbg !14
  %t.424 = and i1 %t.423, %t.418, !dbg !14
  br i1 %t.424, label %if.then.425, label %if.else.426, !dbg !14
if.then.425:
  %t.428 = getelementptr float, ptr addrspace(1) %out, i64 %t.420, !dbg !14
  store float %t.409, ptr addrspace(1) %t.428, align 4, !dbg !14
  br label %if.end.427, !dbg !14
if.else.426:
  br label %if.end.427, !dbg !14
if.end.427:
  %t.429 = add i64 %t.387, 1, !dbg !14
  br label %for.head.383, !llvm.loop !16, !dbg !14
for.end.385:
  ret void, !dbg !6
}
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/lanes-1210/f/tests/integration/test_tiles.py", directory: "/Users/pedro/Developer/projects/krn/lanes-1210/f/tests/integration")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "mean_halves", scope: !1, file: !1, line: 22, type: !4, scopeLine: 22, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 22, column: 1, scope: !5)
!7 = !DILocation(line: 23, column: 18, scope: !5)
!8 = !DILocation(line: 24, column: 24, scope: !5)
!9 = !DILocation(line: 25, column: 23, scope: !5)
!10 = !{!"llvm.loop.unroll.full"}
!11 = distinct !{!11, !10}
!12 = !{!"llvm.loop.unroll.full"}
!13 = distinct !{!13, !12}
!14 = !DILocation(line: 25, column: 5, scope: !5)
!15 = !{!"llvm.loop.unroll.full"}
!16 = distinct !{!16, !15}
