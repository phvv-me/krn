; krn 0.0.1, kernel leaky_relu, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

define void @leaky_relu(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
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
  %y_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n0.slot = getelementptr i64, i64 addrspace(2)* %y_n0.base, i64 5
  %y_n0 = load i64, i64 addrspace(2)* %y_n0.slot, align 8
  %y_n1.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_n1.slot = getelementptr i64, i64 addrspace(2)* %y_n1.base, i64 6
  %y_n1 = load i64, i64 addrspace(2)* %y_n1.slot, align 8
  %y_off.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %y_off.slot = getelementptr i64, i64 addrspace(2)* %y_off.base, i64 9
  %y_off = load i64, i64 addrspace(2)* %y_off.slot, align 8
  %y_s1 = add i64 0, 1
  %y_s0 = mul i64 %y_s1, %y_n1
  %x_s1 = add i64 0, 1
  %x_s0 = mul i64 %x_s1, %x_n1
  %"items().slot" = alloca i64, !dbg !6
  %"items().grid.slot" = alloca i1, !dbg !6
  %"items().grid.row.slot" = alloca i64, !dbg !6
  %"items().grid.col.slot" = alloca i64, !dbg !6
  %"items().grid.base.slot" = alloca i64, !dbg !6
  %"items().grid.limit.slot" = alloca i64, !dbg !6
  %r.slot = alloca i64, !dbg !6
  %c.slot = alloca i64, !dbg !6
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
  %t.33 = icmp eq i64 %t.32, %x_n0, !dbg !8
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
  %t.48 = icmp sge i64 %t.47, %x_n1, !dbg !8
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
  %t.75 = mul i64 %t.74, %x_n1, !dbg !8
  store i64 %t.75, i64* %"items().grid.base.slot", !dbg !8
  %t.76 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.77 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.78 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.79 = icmp slt i64 %t.78, %x_n1, !dbg !8
  %t.80 = and i1 %t.77, %t.79, !dbg !8
  %t.81 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.82 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.83 = add i64 %t.81, %t.82, !dbg !8
  %t.84 = mul i64 %x_n0, %x_n1, !dbg !8
  %t.85 = select i1 %t.80, i64 %t.83, i64 %t.84, !dbg !8
  %t.86 = load i64, i64* %"items().slot", !dbg !8
  %t.87 = select i1 %t.76, i64 %t.85, i64 %t.86, !dbg !8
  store i64 %t.87, i64* %"items().slot", !dbg !8
  %t.88 = load i1, i1* %"items().grid.slot", !dbg !8
  %t.89 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.90 = icmp slt i64 %t.89, %x_n1, !dbg !8
  %t.91 = and i1 %t.88, %t.90, !dbg !8
  %t.92 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.93 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.94 = add i64 %t.92, %t.93, !dbg !8
  %t.95 = add i64 %t.94, 4, !dbg !8
  %t.96 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.97 = add i64 %t.96, %x_n1, !dbg !8
  %t.98 = icmp slt i64 %t.95, %t.97, !dbg !8
  %t.99 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.100 = load i64, i64* %"items().grid.col.slot", !dbg !8
  %t.101 = add i64 %t.99, %t.100, !dbg !8
  %t.102 = add i64 %t.101, 4, !dbg !8
  %t.103 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.104 = add i64 %t.103, %x_n1, !dbg !8
  %t.105 = select i1 %t.98, i64 %t.102, i64 %t.104, !dbg !8
  %t.106 = mul i64 %x_n0, %x_n1, !dbg !8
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
  store i64 %t.118, i64* %r.slot, !dbg !8
  %t.119 = load i64, i64* %"items().slot", !dbg !8
  %t.120 = load i64, i64* %"items().grid.base.slot", !dbg !8
  %t.121 = sub i64 %t.119, %t.120, !dbg !8
  store i64 %t.121, i64* %c.slot, !dbg !8
  %t.122 = load i64, i64* %r.slot, !dbg !9
  %t.123 = load i64, i64* %c.slot, !dbg !9
  %t.124 = load i64, i64* %r.slot, !dbg !9
  %t.125 = load i64, i64* %c.slot, !dbg !9
  %t.126 = mul i64 %t.124, %x_s0, !dbg !9
  %t.127 = add i64 %x_off, %t.126, !dbg !9
  %t.128 = mul i64 %t.125, %x_s1, !dbg !9
  %t.129 = add i64 %t.127, %t.128, !dbg !9
  %t.130 = mul i64 %t.129, 4, !dbg !9
  %t.131 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.130, !dbg !9
  %t.132 = bitcast i8 addrspace(1)* %t.131 to float addrspace(1)*, !dbg !9
  %t.133 = load float, float addrspace(1)* %t.132, align 4, !dbg !9
  %t.134 = fcmp ogt float %t.133, 0x0000000000000000, !dbg !9
  br i1 %t.134, label %select.then.135, label %select.else.136, !dbg !9
select.then.135:
  %t.138 = load i64, i64* %r.slot, !dbg !9
  %t.139 = load i64, i64* %c.slot, !dbg !9
  %t.140 = mul i64 %t.138, %x_s0, !dbg !9
  %t.141 = add i64 %x_off, %t.140, !dbg !9
  %t.142 = mul i64 %t.139, %x_s1, !dbg !9
  %t.143 = add i64 %t.141, %t.142, !dbg !9
  %t.144 = mul i64 %t.143, 4, !dbg !9
  %t.145 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.144, !dbg !9
  %t.146 = bitcast i8 addrspace(1)* %t.145 to float addrspace(1)*, !dbg !9
  %t.147 = load float, float addrspace(1)* %t.146, align 4, !dbg !9
  br label %select.end.137, !dbg !9
select.else.136:
  %t.148 = load i64, i64* %r.slot, !dbg !9
  %t.149 = load i64, i64* %c.slot, !dbg !9
  %t.150 = mul i64 %t.148, %x_s0, !dbg !9
  %t.151 = add i64 %x_off, %t.150, !dbg !9
  %t.152 = mul i64 %t.149, %x_s1, !dbg !9
  %t.153 = add i64 %t.151, %t.152, !dbg !9
  %t.154 = mul i64 %t.153, 4, !dbg !9
  %t.155 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.154, !dbg !9
  %t.156 = bitcast i8 addrspace(1)* %t.155 to float addrspace(1)*, !dbg !9
  %t.157 = load float, float addrspace(1)* %t.156, align 4, !dbg !9
  %t.158 = fmul float %t.157, 0x3F847AE140000000, !dbg !9
  br label %select.end.137, !dbg !9
select.end.137:
  %t.159 = phi float [ %t.147, %select.then.135 ], [ %t.158, %select.else.136 ], !dbg !9
  %t.160 = mul i64 %t.122, %y_s0, !dbg !9
  %t.161 = add i64 %y_off, %t.160, !dbg !9
  %t.162 = mul i64 %t.123, %y_s1, !dbg !9
  %t.163 = add i64 %t.161, %t.162, !dbg !9
  %t.164 = mul i64 %t.163, 4, !dbg !9
  %t.165 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.164, !dbg !9
  %t.166 = bitcast i8 addrspace(1)* %t.165 to float addrspace(1)*, !dbg !9
  store float %t.159, float addrspace(1)* %t.166, align 4, !dbg !9
  %t.167 = load i64, i64* %"items().slot", !dbg !7
  %t.168 = add i64 %t.167, 1, !dbg !7
  store i64 %t.168, i64* %"items().slot", !dbg !7
  br label %while.head.112, !dbg !7
while.end.114:
  br label %if.end.111, !dbg !10
if.else.110:
  br label %while.head.169, !dbg !7
while.head.169:
  %t.172 = load i64, i64* %"items().slot", !dbg !7
  %t.173 = load i64, i64* %"items().grid.limit.slot", !dbg !7
  %t.174 = icmp slt i64 %t.172, %t.173, !dbg !7
  br i1 %t.174, label %while.body.170, label %while.end.171, !dbg !7
while.body.170:
  %t.175 = load i64, i64* %"items().slot", !dbg !7
  %t.176 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.177 = icmp eq i64 %t.175, -9223372036854775808, !dbg !7
  %t.178 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.179 = and i1 %t.177, %t.178, !dbg !7
  %t.180 = or i1 %t.176, %t.179, !dbg !7
  %t.181 = select i1 %t.180, i64 1, i64 %x_n1, !dbg !7
  %t.182 = sdiv i64 %t.175, %t.181, !dbg !7
  %t.183 = srem i64 %t.175, %t.181, !dbg !7
  %t.184 = xor i64 %t.183, %t.181, !dbg !7
  %t.185 = icmp ne i64 %t.183, 0, !dbg !7
  %t.186 = icmp slt i64 %t.184, 0, !dbg !7
  %t.187 = and i1 %t.185, %t.186, !dbg !7
  %t.188 = sub i64 %t.182, 1, !dbg !7
  %t.189 = select i1 %t.187, i64 %t.188, i64 %t.182, !dbg !7
  store i64 %t.189, i64* %r.slot, !dbg !7
  %t.190 = load i64, i64* %"items().slot", !dbg !7
  %t.191 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.192 = icmp eq i64 %t.190, -9223372036854775808, !dbg !7
  %t.193 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.194 = and i1 %t.192, %t.193, !dbg !7
  %t.195 = or i1 %t.191, %t.194, !dbg !7
  %t.196 = select i1 %t.195, i64 1, i64 %x_n1, !dbg !7
  %t.197 = sdiv i64 %t.190, %t.196, !dbg !7
  %t.198 = srem i64 %t.190, %t.196, !dbg !7
  %t.199 = xor i64 %t.198, %t.196, !dbg !7
  %t.200 = icmp ne i64 %t.198, 0, !dbg !7
  %t.201 = icmp slt i64 %t.199, 0, !dbg !7
  %t.202 = and i1 %t.200, %t.201, !dbg !7
  %t.203 = add i64 %t.198, %t.196, !dbg !7
  %t.204 = select i1 %t.202, i64 %t.203, i64 %t.198, !dbg !7
  store i64 %t.204, i64* %c.slot, !dbg !7
  %t.205 = load i64, i64* %r.slot, !dbg !9
  %t.206 = load i64, i64* %c.slot, !dbg !9
  %t.207 = load i64, i64* %r.slot, !dbg !9
  %t.208 = load i64, i64* %c.slot, !dbg !9
  %t.209 = mul i64 %t.207, %x_s0, !dbg !9
  %t.210 = add i64 %x_off, %t.209, !dbg !9
  %t.211 = mul i64 %t.208, %x_s1, !dbg !9
  %t.212 = add i64 %t.210, %t.211, !dbg !9
  %t.213 = mul i64 %t.212, 4, !dbg !9
  %t.214 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.213, !dbg !9
  %t.215 = bitcast i8 addrspace(1)* %t.214 to float addrspace(1)*, !dbg !9
  %t.216 = load float, float addrspace(1)* %t.215, align 4, !dbg !9
  %t.217 = fcmp ogt float %t.216, 0x0000000000000000, !dbg !9
  br i1 %t.217, label %select.then.218, label %select.else.219, !dbg !9
select.then.218:
  %t.221 = load i64, i64* %r.slot, !dbg !9
  %t.222 = load i64, i64* %c.slot, !dbg !9
  %t.223 = mul i64 %t.221, %x_s0, !dbg !9
  %t.224 = add i64 %x_off, %t.223, !dbg !9
  %t.225 = mul i64 %t.222, %x_s1, !dbg !9
  %t.226 = add i64 %t.224, %t.225, !dbg !9
  %t.227 = mul i64 %t.226, 4, !dbg !9
  %t.228 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.227, !dbg !9
  %t.229 = bitcast i8 addrspace(1)* %t.228 to float addrspace(1)*, !dbg !9
  %t.230 = load float, float addrspace(1)* %t.229, align 4, !dbg !9
  br label %select.end.220, !dbg !9
select.else.219:
  %t.231 = load i64, i64* %r.slot, !dbg !9
  %t.232 = load i64, i64* %c.slot, !dbg !9
  %t.233 = mul i64 %t.231, %x_s0, !dbg !9
  %t.234 = add i64 %x_off, %t.233, !dbg !9
  %t.235 = mul i64 %t.232, %x_s1, !dbg !9
  %t.236 = add i64 %t.234, %t.235, !dbg !9
  %t.237 = mul i64 %t.236, 4, !dbg !9
  %t.238 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.237, !dbg !9
  %t.239 = bitcast i8 addrspace(1)* %t.238 to float addrspace(1)*, !dbg !9
  %t.240 = load float, float addrspace(1)* %t.239, align 4, !dbg !9
  %t.241 = fmul float %t.240, 0x3F847AE140000000, !dbg !9
  br label %select.end.220, !dbg !9
select.end.220:
  %t.242 = phi float [ %t.230, %select.then.218 ], [ %t.241, %select.else.219 ], !dbg !9
  %t.243 = mul i64 %t.205, %y_s0, !dbg !9
  %t.244 = add i64 %y_off, %t.243, !dbg !9
  %t.245 = mul i64 %t.206, %y_s1, !dbg !9
  %t.246 = add i64 %t.244, %t.245, !dbg !9
  %t.247 = mul i64 %t.246, 4, !dbg !9
  %t.248 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.247, !dbg !9
  %t.249 = bitcast i8 addrspace(1)* %t.248 to float addrspace(1)*, !dbg !9
  store float %t.242, float addrspace(1)* %t.249, align 4, !dbg !9
  %t.250 = load i64, i64* %"items().slot", !dbg !7
  %t.251 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.252 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.253 = mul i32 %t.251, %t.252, !dbg !7
  %t.254 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.255 = mul i32 %t.253, %t.254, !dbg !7
  %t.256 = zext i32 %t.255 to i64, !dbg !7
  %t.257 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.258 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.259 = mul i32 %t.257, %t.258, !dbg !7
  %t.260 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.261 = mul i32 %t.259, %t.260, !dbg !7
  %t.262 = zext i32 %t.261 to i64, !dbg !7
  %t.263 = mul i64 %t.256, %t.262, !dbg !7
  %t.264 = add i64 %t.250, %t.263, !dbg !7
  store i64 %t.264, i64* %"items().slot", !dbg !7
  br label %while.head.169, !dbg !7
while.end.171:
  br label %if.end.111, !dbg !10
if.end.111:
  ret void, !dbg !6
}
!air.kernel = !{!20}
!air.version = !{!21}
!air.language_version = !{!22}
!air.compile_options = !{!23, !24}
!llvm.module.flags = !{!25, !26, !27, !28, !29, !30, !31}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_020_leaky_relu/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_020_leaky_relu")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "leaky_relu", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 10, column: 1, scope: !5)
!7 = !DILocation(line: 11, column: 5, scope: !5)
!8 = !DILocation(line: 11, column: 17, scope: !5)
!9 = !DILocation(line: 12, column: 9, scope: !5)
!10 = !DILocation(line: 0, scope: !5)
!11 = !{}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!14 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!15 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!16 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!17 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!18 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!19 = !{!12, !13, !14, !15, !16, !17, !18}
!20 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @leaky_relu, !11, !19}
!21 = !{i32 2, i32 9, i32 0}
!22 = !{!"Metal", i32 4, i32 1, i32 0}
!23 = !{!"air.compile.denorms_disable"}
!24 = !{!"air.compile.fast_math_disable"}
!25 = !{i32 1, !"wchar_size", i32 4}
!26 = !{i32 7, !"air.max_device_buffers", i32 31}
!27 = !{i32 7, !"air.max_constant_buffers", i32 31}
!28 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!29 = !{i32 7, !"air.max_textures", i32 128}
!30 = !{i32 7, !"air.max_read_write_textures", i32 8}
!31 = !{i32 7, !"air.max_samplers", i32 16}
