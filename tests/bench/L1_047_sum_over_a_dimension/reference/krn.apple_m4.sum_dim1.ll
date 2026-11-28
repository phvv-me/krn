; krn 0.0.1, kernel sum_dim1, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @sum_dim1(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0.slot = getelementptr i64, i64 addrspace(2)* %x_n0.base, i64 0
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.slot, align 8
  %x_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n1.slot = getelementptr i64, i64 addrspace(2)* %x_n1.base, i64 1
  %x_n1 = load i64, i64 addrspace(2)* %x_n1.slot, align 8
  %x_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n2.slot = getelementptr i64, i64 addrspace(2)* %x_n2.base, i64 2
  %x_n2 = load i64, i64 addrspace(2)* %x_n2.slot, align 8
  %x_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_off.slot = getelementptr i64, i64 addrspace(2)* %x_off.base, i64 6
  %x_off = load i64, i64 addrspace(2)* %x_off.slot, align 8
  %out_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n0.slot = getelementptr i64, i64 addrspace(2)* %out_n0.base, i64 7
  %out_n0 = load i64, i64 addrspace(2)* %out_n0.slot, align 8
  %out_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n1.slot = getelementptr i64, i64 addrspace(2)* %out_n1.base, i64 8
  %out_n1 = load i64, i64 addrspace(2)* %out_n1.slot, align 8
  %out_n2.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_n2.slot = getelementptr i64, i64 addrspace(2)* %out_n2.base, i64 9
  %out_n2 = load i64, i64 addrspace(2)* %out_n2.slot, align 8
  %out_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %out_off.slot = getelementptr i64, i64 addrspace(2)* %out_off.base, i64 13
  %out_off = load i64, i64 addrspace(2)* %out_off.slot, align 8
  %out_s2 = add i64 0, 1
  %out_s1 = mul i64 %out_s2, %out_n2
  %out_s0 = mul i64 %out_s1, %out_n1
  %x_s2 = add i64 0, 1
  %x_s1 = mul i64 %x_s2, %x_n2
  %x_s0 = mul i64 %x_s1, %x_n1
  %"items().slot" = alloca i64, !dbg !6
  %"items().grid.slot" = alloca i1, !dbg !6
  %"items().grid.row.slot" = alloca i64, !dbg !6
  %"items().grid.col.slot" = alloca i64, !dbg !6
  %"items().grid.base.slot" = alloca i64, !dbg !6
  %"items().grid.limit.slot" = alloca i64, !dbg !6
  %b.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
  %_sum_2.slot = alloca float, !dbg !6
  %_stop_2.slot = alloca i64, !dbg !6
  %r.slot = alloca i64, !dbg !6
  %krn.count.122.slot = alloca i64, !dbg !6
  %krn.count.197.slot = alloca i64, !dbg !6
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
  store i64 %t.30, i64* %"items().slot", !dbg !7
  %t.31 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !8
  %t.32 = zext i32 %t.31 to i64, !dbg !8
  %t.33 = icmp eq i64 %t.32, %out_n0, !dbg !8
  %t.34 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !8
  %t.35 = zext i32 %t.34 to i64, !dbg !8
  %t.36 = icmp eq i64 %t.35, 1, !dbg !8
  %t.37 = and i1 %t.33, %t.36, !dbg !8
  %t.38 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !8
  %t.39 = zext i32 %t.38 to i64, !dbg !8
  %t.40 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !8
  %t.41 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !8
  %t.42 = mul i32 %t.40, %t.41, !dbg !8
  %t.43 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !8
  %t.44 = mul i32 %t.42, %t.43, !dbg !8
  %t.45 = zext i32 %t.44 to i64, !dbg !8
  %t.46 = mul i64 %t.39, %t.45, !dbg !8
  %t.47 = mul i64 %t.46, 4, !dbg !8
  %t.48 = icmp sge i64 %t.47, %out_n2, !dbg !8
  %t.49 = and i1 %t.37, %t.48, !dbg !8
  store i1 %t.49, i1* %"items().grid.slot", !dbg !8
  %t.50 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1, !dbg !8
  %t.51 = zext i32 %t.50 to i64, !dbg !8
  store i64 %t.51, i64* %"items().grid.row.slot", !dbg !8
  %t.52 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0, !dbg !8
  %t.53 = zext i32 %t.52 to i64, !dbg !8
  %t.54 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !8
  %t.55 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !8
  %t.56 = mul i32 %t.54, %t.55, !dbg !8
  %t.57 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !8
  %t.58 = mul i32 %t.56, %t.57, !dbg !8
  %t.59 = zext i32 %t.58 to i64, !dbg !8
  %t.60 = mul i64 %t.53, %t.59, !dbg !8
  %t.61 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0, !dbg !8
  %t.62 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1, !dbg !8
  %t.63 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2, !dbg !8
  %t.64 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !8
  %t.65 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !8
  %t.66 = mul i32 %t.62, %t.64, !dbg !8
  %t.67 = mul i32 %t.63, %t.64, !dbg !8
  %t.68 = mul i32 %t.67, %t.65, !dbg !8
  %t.69 = add i32 %t.61, %t.66, !dbg !8
  %t.70 = add i32 %t.69, %t.68, !dbg !8
  %t.71 = zext i32 %t.70 to i64, !dbg !8
  %t.72 = add i64 %t.60, %t.71, !dbg !8
  %t.73 = mul i64 %t.72, 4, !dbg !8
  store i64 %t.73, i64* %"items().grid.col.slot", !dbg !8
  %t.74 = load i64, i64* %"items().grid.row.slot", !dbg !8
  %t.75 = mul i64 %t.74, %out_n2, !dbg !8
  store i64 %t.75, i64* %"items().grid.base.slot", !dbg !8
  %t.76 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.77 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.78 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.79 = icmp slt i64 %t.78, %out_n2, !dbg !8
  %t.80 = and i1 %t.77, %t.79, !dbg !8
  %t.81 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.82 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.83 = add i64 %t.81, %t.82, !dbg !8
  %t.84 = mul i64 %out_n0, %out_n2, !dbg !8
  %t.85 = select i1 %t.80, i64 %t.83, i64 %t.84, !dbg !8
  %t.86 = load i64, i64* %"items().slot", !dbg !8
  %t.87 = select i1 %t.76, i64 %t.85, i64 %t.86, !dbg !8
  store i64 %t.87, i64* %"items().slot", !dbg !8
  %t.88 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.89 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.90 = icmp slt i64 %t.89, %out_n2, !dbg !8
  %t.91 = and i1 %t.88, %t.90, !dbg !8
  %t.92 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.93 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.94 = add i64 %t.92, %t.93, !dbg !8
  %t.95 = add i64 %t.94, 4, !dbg !8
  %t.96 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.97 = add i64 %t.96, %out_n2, !dbg !8
  %t.98 = icmp slt i64 %t.95, %t.97, !dbg !8
  %t.99 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.100 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.101 = add i64 %t.99, %t.100, !dbg !8
  %t.102 = add i64 %t.101, 4, !dbg !8
  %t.103 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.104 = add i64 %t.103, %out_n2, !dbg !8
  %t.105 = select i1 %t.98, i64 %t.102, i64 %t.104, !dbg !8
  %t.106 = mul i64 %out_n0, %out_n2, !dbg !8
  %t.107 = select i1 %t.91, i64 %t.105, i64 %t.106, !dbg !8
  store i64 %t.107, i64* %"items().grid.limit.slot", !dbg !8
  %t.108 = load i1, i1* %"items().grid.slot", !dbg !7
  br i1 %t.108, label %if.then.109, label %if.else.110, !dbg !7
if.then.109:
  br label %while.head.112, !dbg !7
while.head.112:
  %t.115 = load i64, i64* %"items().slot", !dbg !7
  %t.116 = load i64, i64* %"items().grid.limit.slot", !dbg !7
  %t.117 = icmp slt i64 %t.115, %t.116, !dbg !7
  br i1 %t.117, label %while.body.113, label %while.end.114, !dbg !7
while.body.113:
  %t.118 = load i64, i64* %"items().grid.row.slot", !dbg !8
  store i64 %t.118, i64* %b.slot, !dbg !8
  %t.119 = load i64, i64* %"items().slot", !dbg !8
  %t.120 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.121 = sub i64 %t.119, %t.120, !dbg !8
  store i64 %t.121, i64* %c.slot, !dbg !8
  store float 0x0000000000000000, float* %_sum_2.slot, !dbg !9
  store i64 %x_n1, i64* %_stop_2.slot, !dbg !9
  store i64 0, i64* %krn.count.122.slot, !dbg !9
  %t.123 = load i64, i64* %_stop_2.slot, !dbg !9
  br label %for.head.124, !dbg !9
for.head.124:
  %t.127 = load i64, i64* %krn.count.122.slot, !dbg !9
  %t.128 = icmp slt i64 %t.127, %t.123, !dbg !9
  br i1 %t.128, label %for.body.125, label %for.end.126, !dbg !9
for.body.125:
  %t.129 = load i64, i64* %krn.count.122.slot, !dbg !9
  store i64 %t.129, i64* %r.slot, !dbg !9
  %t.130 = load float, float* %_sum_2.slot, !dbg !9
  %t.131 = load i64, i64* %b.slot, !dbg !9
  %t.132 = load i64, i64* %r.slot, !dbg !9
  %t.133 = load i64, i64* %c.slot, !dbg !9
  %t.134 = mul i64 %t.131, %x_s0, !dbg !9
  %t.135 = add i64 %x_off, %t.134, !dbg !9
  %t.136 = mul i64 %t.132, %x_s1, !dbg !9
  %t.137 = add i64 %t.135, %t.136, !dbg !9
  %t.138 = mul i64 %t.133, %x_s2, !dbg !9
  %t.139 = add i64 %t.137, %t.138, !dbg !9
  %t.140 = mul i64 %t.139, 4, !dbg !9
  %t.141 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.140, !dbg !9
  %t.142 = bitcast i8 addrspace(1)* %t.141 to float addrspace(1)*, !dbg !9
  %t.143 = load float, float addrspace(1)* %t.142, align 4, !dbg !9
  %t.144 = fadd float %t.130, %t.143, !dbg !9
  store float %t.144, float* %_sum_2.slot, !dbg !9
  %t.145 = load i64, i64* %krn.count.122.slot, !dbg !9
  %t.146 = add i64 %t.145, 1, !dbg !9
  store i64 %t.146, i64* %krn.count.122.slot, !dbg !9
  br label %for.head.124, !dbg !9
for.end.126:
  %t.147 = load i64, i64* %b.slot, !dbg !10
  %t.148 = load i64, i64* %c.slot, !dbg !10
  %t.149 = load float, float* %_sum_2.slot, !dbg !10
  %t.150 = mul i64 %t.147, %out_s0, !dbg !10
  %t.151 = add i64 %out_off, %t.150, !dbg !10
  %t.152 = mul i64 0, %out_s1, !dbg !10
  %t.153 = add i64 %t.151, %t.152, !dbg !10
  %t.154 = mul i64 %t.148, %out_s2, !dbg !10
  %t.155 = add i64 %t.153, %t.154, !dbg !10
  %t.156 = mul i64 %t.155, 4, !dbg !10
  %t.157 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.156, !dbg !10
  %t.158 = bitcast i8 addrspace(1)* %t.157 to float addrspace(1)*, !dbg !10
  store float %t.149, float addrspace(1)* %t.158, align 4, !dbg !10
  %t.159 = load i64, i64* %"items().slot", !dbg !7
  %t.160 = add i64 %t.159, 1, !dbg !7
  store i64 %t.160, i64* %"items().slot", !dbg !7
  br label %while.head.112, !dbg !7
while.end.114:
  br label %if.end.111, !dbg !11
if.else.110:
  br label %while.head.161, !dbg !7
while.head.161:
  %t.164 = load i64, i64* %"items().slot", !dbg !7
  %t.165 = load i64, i64* %"items().grid.limit.slot", !dbg !7
  %t.166 = icmp slt i64 %t.164, %t.165, !dbg !7
  br i1 %t.166, label %while.body.162, label %while.end.163, !dbg !7
while.body.162:
  %t.167 = load i64, i64* %"items().slot", !dbg !7
  %t.168 = icmp eq i64 %out_n2, 0, !dbg !7
  %t.169 = icmp eq i64 %t.167, -9223372036854775808, !dbg !7
  %t.170 = icmp eq i64 %out_n2, -1, !dbg !7
  %t.171 = and i1 %t.169, %t.170, !dbg !7
  %t.172 = or i1 %t.168, %t.171, !dbg !7
  %t.173 = select i1 %t.172, i64 1, i64 %out_n2, !dbg !7
  %t.174 = sdiv i64 %t.167, %t.173, !dbg !7
  %t.175 = srem i64 %t.167, %t.173, !dbg !7
  %t.176 = xor i64 %t.175, %t.173, !dbg !7
  %t.177 = icmp ne i64 %t.175, 0, !dbg !7
  %t.178 = icmp slt i64 %t.176, 0, !dbg !7
  %t.179 = and i1 %t.177, %t.178, !dbg !7
  %t.180 = sub i64 %t.174, 1, !dbg !7
  %t.181 = select i1 %t.179, i64 %t.180, i64 %t.174, !dbg !7
  store i64 %t.181, i64* %b.slot, !dbg !7
  %t.182 = load i64, i64* %"items().slot", !dbg !7
  %t.183 = icmp eq i64 %out_n2, 0, !dbg !7
  %t.184 = icmp eq i64 %t.182, -9223372036854775808, !dbg !7
  %t.185 = icmp eq i64 %out_n2, -1, !dbg !7
  %t.186 = and i1 %t.184, %t.185, !dbg !7
  %t.187 = or i1 %t.183, %t.186, !dbg !7
  %t.188 = select i1 %t.187, i64 1, i64 %out_n2, !dbg !7
  %t.189 = sdiv i64 %t.182, %t.188, !dbg !7
  %t.190 = srem i64 %t.182, %t.188, !dbg !7
  %t.191 = xor i64 %t.190, %t.188, !dbg !7
  %t.192 = icmp ne i64 %t.190, 0, !dbg !7
  %t.193 = icmp slt i64 %t.191, 0, !dbg !7
  %t.194 = and i1 %t.192, %t.193, !dbg !7
  %t.195 = add i64 %t.190, %t.188, !dbg !7
  %t.196 = select i1 %t.194, i64 %t.195, i64 %t.190, !dbg !7
  store i64 %t.196, i64* %c.slot, !dbg !7
  store float 0x0000000000000000, float* %_sum_2.slot, !dbg !9
  store i64 %x_n1, i64* %_stop_2.slot, !dbg !9
  store i64 0, i64* %krn.count.197.slot, !dbg !9
  %t.198 = load i64, i64* %_stop_2.slot, !dbg !9
  br label %for.head.199, !dbg !9
for.head.199:
  %t.202 = load i64, i64* %krn.count.197.slot, !dbg !9
  %t.203 = icmp slt i64 %t.202, %t.198, !dbg !9
  br i1 %t.203, label %for.body.200, label %for.end.201, !dbg !9
for.body.200:
  %t.204 = load i64, i64* %krn.count.197.slot, !dbg !9
  store i64 %t.204, i64* %r.slot, !dbg !9
  %t.205 = load float, float* %_sum_2.slot, !dbg !9
  %t.206 = load i64, i64* %b.slot, !dbg !9
  %t.207 = load i64, i64* %r.slot, !dbg !9
  %t.208 = load i64, i64* %c.slot, !dbg !9
  %t.209 = mul i64 %t.206, %x_s0, !dbg !9
  %t.210 = add i64 %x_off, %t.209, !dbg !9
  %t.211 = mul i64 %t.207, %x_s1, !dbg !9
  %t.212 = add i64 %t.210, %t.211, !dbg !9
  %t.213 = mul i64 %t.208, %x_s2, !dbg !9
  %t.214 = add i64 %t.212, %t.213, !dbg !9
  %t.215 = mul i64 %t.214, 4, !dbg !9
  %t.216 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.215, !dbg !9
  %t.217 = bitcast i8 addrspace(1)* %t.216 to float addrspace(1)*, !dbg !9
  %t.218 = load float, float addrspace(1)* %t.217, align 4, !dbg !9
  %t.219 = fadd float %t.205, %t.218, !dbg !9
  store float %t.219, float* %_sum_2.slot, !dbg !9
  %t.220 = load i64, i64* %krn.count.197.slot, !dbg !9
  %t.221 = add i64 %t.220, 1, !dbg !9
  store i64 %t.221, i64* %krn.count.197.slot, !dbg !9
  br label %for.head.199, !dbg !9
for.end.201:
  %t.222 = load i64, i64* %b.slot, !dbg !10
  %t.223 = load i64, i64* %c.slot, !dbg !10
  %t.224 = load float, float* %_sum_2.slot, !dbg !10
  %t.225 = mul i64 %t.222, %out_s0, !dbg !10
  %t.226 = add i64 %out_off, %t.225, !dbg !10
  %t.227 = mul i64 0, %out_s1, !dbg !10
  %t.228 = add i64 %t.226, %t.227, !dbg !10
  %t.229 = mul i64 %t.223, %out_s2, !dbg !10
  %t.230 = add i64 %t.228, %t.229, !dbg !10
  %t.231 = mul i64 %t.230, 4, !dbg !10
  %t.232 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.231, !dbg !10
  %t.233 = bitcast i8 addrspace(1)* %t.232 to float addrspace(1)*, !dbg !10
  store float %t.224, float addrspace(1)* %t.233, align 4, !dbg !10
  %t.234 = load i64, i64* %"items().slot", !dbg !7
  %t.235 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.236 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.237 = mul i32 %t.235, %t.236, !dbg !7
  %t.238 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.239 = mul i32 %t.237, %t.238, !dbg !7
  %t.240 = zext i32 %t.239 to i64, !dbg !7
  %t.241 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.242 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.243 = mul i32 %t.241, %t.242, !dbg !7
  %t.244 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.245 = mul i32 %t.243, %t.244, !dbg !7
  %t.246 = zext i32 %t.245 to i64, !dbg !7
  %t.247 = mul i64 %t.240, %t.246, !dbg !7
  %t.248 = add i64 %t.234, %t.247, !dbg !7
  store i64 %t.248, i64* %"items().slot", !dbg !7
  br label %while.head.161, !dbg !7
while.end.163:
  br label %if.end.111, !dbg !11
if.end.111:
  ret void, !dbg !6
}
!air.kernel = !{!21}
!air.version = !{!22}
!air.language_version = !{!23}
!air.compile_options = !{!24, !25}
!llvm.module.flags = !{!26, !27, !28, !29, !30, !31, !32}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_047_sum_over_a_dimension/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_047_sum_over_a_dimension")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "sum_dim1", scope: !1, file: !1, line: 13, type: !4, scopeLine: 13, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 13, column: 1, scope: !5)
!7 = !DILocation(line: 14, column: 5, scope: !5)
!8 = !DILocation(line: 14, column: 17, scope: !5)
!9 = !DILocation(line: 15, column: 24, scope: !5)
!10 = !DILocation(line: 15, column: 9, scope: !5)
!11 = !DILocation(line: 0, scope: !5)
!12 = !{}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!15 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!16 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!17 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!18 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!19 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!20 = !{!13, !14, !15, !16, !17, !18, !19}
!21 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_dim1, !12, !20}
!22 = !{i32 2, i32 9, i32 0}
!23 = !{!"Metal", i32 4, i32 1, i32 0}
!24 = !{!"air.compile.denorms_disable"}
!25 = !{!"air.compile.fast_math_disable"}
!26 = !{i32 1, !"wchar_size", i32 4}
!27 = !{i32 7, !"air.max_device_buffers", i32 31}
!28 = !{i32 7, !"air.max_constant_buffers", i32 31}
!29 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!30 = !{i32 7, !"air.max_textures", i32 128}
!31 = !{i32 7, !"air.max_read_write_textures", i32 8}
!32 = !{i32 7, !"air.max_samplers", i32 16}
