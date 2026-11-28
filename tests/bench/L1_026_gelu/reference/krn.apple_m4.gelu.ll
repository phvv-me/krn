; krn 0.0.1, kernel gelu, target apple_m4, as built for the launch
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"
declare float @llvm.copysign.f32(float, float)
declare float @air.exp.f32(float)

define void @gelu(i8 addrspace(1)* readonly nocapture %x, i8 addrspace(1)* noalias nocapture %y, i8 addrspace(2)* %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) !dbg !5 {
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
  %x_2.slot = alloca float, !dbg !6
  %x_3.slot = alloca float, !dbg !6
  %ax.slot = alloca float, !dbg !6
  %ax_2.slot = alloca float, !dbg !6
  %z.slot = alloca float, !dbg !6
  %r_2.slot = alloca float, !dbg !6
  %s.slot = alloca float, !dbg !6
  %small.slot = alloca float, !dbg !6
  %ax_3.slot = alloca float, !dbg !6
  %s_2.slot = alloca float, !dbg !6
  %p.slot = alloca float, !dbg !6
  %q.slot = alloca float, !dbg !6
  %middle.slot = alloca float, !dbg !6
  %ax_4.slot = alloca float, !dbg !6
  %t.slot = alloca float, !dbg !6
  %s_3.slot = alloca float, !dbg !6
  %r_3.slot = alloca float, !dbg !6
  %q_2.slot = alloca float, !dbg !6
  %rb.slot = alloca float, !dbg !6
  %qb.slot = alloca float, !dbg !6
  %ratio.slot = alloca float, !dbg !6
  %c_2.slot = alloca float, !dbg !6
  %z_2.slot = alloca float, !dbg !6
  %tail.slot = alloca float, !dbg !6
  %magnitude.slot = alloca float, !dbg !6
  %damped.slot = alloca float, !dbg !6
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
  %t.124 = mul i64 %t.122, %x_s0, !dbg !9
  %t.125 = add i64 %x_off, %t.124, !dbg !9
  %t.126 = mul i64 %t.123, %x_s1, !dbg !9
  %t.127 = add i64 %t.125, %t.126, !dbg !9
  %t.128 = mul i64 %t.127, 4, !dbg !9
  %t.129 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.128, !dbg !9
  %t.130 = bitcast i8 addrspace(1)* %t.129 to float addrspace(1)*, !dbg !9
  %t.131 = load float, float addrspace(1)* %t.130, align 4, !dbg !9
  store float %t.131, float* %x_2.slot, !dbg !9
  %t.132 = load float, float* %x_2.slot, !dbg !12
  %t.133 = fmul float %t.132, 0x3FE6A09E60000000, !dbg !12
  store float %t.133, float* %x_3.slot, !dbg !12
  %t.134 = load float, float* %x_3.slot, !dbg !13
  %t.135 = call float @llvm.copysign.f32(float %t.134, float 0x3FF0000000000000), !dbg !13
  store float %t.135, float* %ax.slot, !dbg !13
  %t.136 = load float, float* %ax.slot, !dbg !14
  store float %t.136, float* %ax_2.slot, !dbg !14
  %t.137 = load float, float* %ax_2.slot, !dbg !15
  %t.138 = load float, float* %ax_2.slot, !dbg !15
  %t.139 = fmul float %t.137, %t.138, !dbg !15
  store float %t.139, float* %z.slot, !dbg !15
  %t.140 = load float, float* %z.slot, !dbg !16
  %t.141 = load float, float* %z.slot, !dbg !16
  %t.142 = load float, float* %z.slot, !dbg !16
  %t.143 = load float, float* %z.slot, !dbg !16
  %t.144 = fmul float %t.143, 0xBEF8EAD620000000, !dbg !16
  %t.145 = fadd float 0xBF77A29120000000, %t.144, !dbg !16
  %t.146 = fmul float %t.142, %t.145, !dbg !16
  %t.147 = fadd float 0xBF9D2A51E0000000, %t.146, !dbg !16
  %t.148 = fmul float %t.141, %t.147, !dbg !16
  %t.149 = fadd float 0xBFD4CD7D60000000, %t.148, !dbg !16
  %t.150 = fmul float %t.140, %t.149, !dbg !16
  %t.151 = fadd float 0x3FC06EBA80000000, %t.150, !dbg !16
  store float %t.151, float* %r_2.slot, !dbg !16
  %t.152 = load float, float* %z.slot, !dbg !17
  %t.153 = load float, float* %z.slot, !dbg !17
  %t.154 = load float, float* %z.slot, !dbg !17
  %t.155 = load float, float* %z.slot, !dbg !17
  %t.156 = load float, float* %z.slot, !dbg !17
  %t.157 = fmul float %t.156, 0xBED09C4340000000, !dbg !17
  %t.158 = fadd float 0x3F215DC920000000, %t.157, !dbg !17
  %t.159 = fmul float %t.155, %t.158, !dbg !17
  %t.160 = fadd float 0x3F74D022C0000000, %t.159, !dbg !17
  %t.161 = fmul float %t.154, %t.160, !dbg !17
  %t.162 = fadd float 0x3FB0A54C60000000, %t.161, !dbg !17
  %t.163 = fmul float %t.153, %t.162, !dbg !17
  %t.164 = fadd float 0x3FD97779C0000000, %t.163, !dbg !17
  %t.165 = fmul float %t.152, %t.164, !dbg !17
  %t.166 = fadd float 0x3FF0000000000000, %t.165, !dbg !17
  store float %t.166, float* %s.slot, !dbg !17
  %t.167 = load float, float* %ax.slot, !dbg !18
  %t.168 = load float, float* %r_2.slot, !dbg !18
  %t.169 = load float, float* %s.slot, !dbg !18
  %t.170 = fdiv float %t.168, %t.169, !dbg !18
  %t.171 = fadd float 0x3FF0000000000000, %t.170, !dbg !18
  %t.172 = fmul float %t.167, %t.171, !dbg !18
  store float %t.172, float* %small.slot, !dbg !18
  %t.173 = load float, float* %ax.slot, !dbg !19
  store float %t.173, float* %ax_3.slot, !dbg !19
  %t.174 = load float, float* %ax_3.slot, !dbg !20
  %t.175 = fsub float %t.174, 0x3FF0000000000000, !dbg !20
  store float %t.175, float* %s_2.slot, !dbg !20
  %t.176 = load float, float* %s_2.slot, !dbg !21
  %t.177 = load float, float* %s_2.slot, !dbg !21
  %t.178 = load float, float* %s_2.slot, !dbg !21
  %t.179 = load float, float* %s_2.slot, !dbg !21
  %t.180 = load float, float* %s_2.slot, !dbg !21
  %t.181 = load float, float* %s_2.slot, !dbg !21
  %t.182 = fmul float %t.181, 0xBF61BF3800000000, !dbg !21
  %t.183 = fadd float 0x3FA22A3660000000, %t.182, !dbg !21
  %t.184 = fmul float %t.180, %t.183, !dbg !21
  %t.185 = fadd float 0xBFBC639840000000, %t.184, !dbg !21
  %t.186 = fmul float %t.179, %t.185, !dbg !21
  %t.187 = fadd float 0x3FD45FCA80000000, %t.186, !dbg !21
  %t.188 = fmul float %t.178, %t.187, !dbg !21
  %t.189 = fadd float 0xBFD7D24100000000, %t.188, !dbg !21
  %t.190 = fmul float %t.177, %t.189, !dbg !21
  %t.191 = fadd float 0x3FDA8D00A0000000, %t.190, !dbg !21
  %t.192 = fmul float %t.176, %t.191, !dbg !21
  %t.193 = fadd float 0xBF6359B8C0000000, %t.192, !dbg !21
  store float %t.193, float* %p.slot, !dbg !21
  %t.194 = load float, float* %s_2.slot, !dbg !22
  %t.195 = load float, float* %s_2.slot, !dbg !22
  %t.196 = load float, float* %s_2.slot, !dbg !22
  %t.197 = load float, float* %s_2.slot, !dbg !22
  %t.198 = load float, float* %s_2.slot, !dbg !22
  %t.199 = load float, float* %s_2.slot, !dbg !22
  %t.200 = fmul float %t.199, 0x3F888B5460000000, !dbg !22
  %t.201 = fadd float 0x3F8BEDC260000000, %t.200, !dbg !22
  %t.202 = fmul float %t.198, %t.201, !dbg !22
  %t.203 = fadd float 0x3FC02660E0000000, %t.202, !dbg !22
  %t.204 = fmul float %t.197, %t.203, !dbg !22
  %t.205 = fadd float 0x3FB2635CE0000000, %t.204, !dbg !22
  %t.206 = fmul float %t.196, %t.205, !dbg !22
  %t.207 = fadd float 0x3FE14AF0A0000000, %t.206, !dbg !22
  %t.208 = fmul float %t.195, %t.207, !dbg !22
  %t.209 = fadd float 0x3FBB3E6620000000, %t.208, !dbg !22
  %t.210 = fmul float %t.194, %t.209, !dbg !22
  %t.211 = fadd float 0x3FF0000000000000, %t.210, !dbg !22
  store float %t.211, float* %q.slot, !dbg !22
  %t.212 = load float, float* %p.slot, !dbg !23
  %t.213 = load float, float* %q.slot, !dbg !23
  %t.214 = fdiv float %t.212, %t.213, !dbg !23
  %t.215 = fadd float %t.214, 0x3FEB0AC160000000, !dbg !23
  store float %t.215, float* %middle.slot, !dbg !23
  %t.216 = load float, float* %ax.slot, !dbg !24
  store float %t.216, float* %ax_4.slot, !dbg !24
  %t.217 = load float, float* %ax_4.slot, !dbg !25
  %t.218 = fcmp olt float %t.217, 0x403C000000000000, !dbg !25
  %t.219 = load float, float* %ax_4.slot, !dbg !25
  %t.220 = load float, float* %ax_4.slot, !dbg !25
  %t.221 = fdiv float 0x3FF0000000000000, %t.220, !dbg !25
  %t.222 = fmul float %t.221, 0x0000000000000000, !dbg !25
  %t.223 = fadd float %t.222, 0x403C000000000000, !dbg !25
  %t.224 = select i1 %t.218, float %t.219, float %t.223, !dbg !25
  store float %t.224, float* %t.slot, !dbg !25
  %t.225 = load float, float* %t.slot, !dbg !26
  %t.226 = load float, float* %t.slot, !dbg !26
  %t.227 = fmul float %t.225, %t.226, !dbg !26
  %t.228 = fdiv float 0x3FF0000000000000, %t.227, !dbg !26
  store float %t.228, float* %s_3.slot, !dbg !26
  %t.229 = load float, float* %s_3.slot, !dbg !27
  %t.230 = load float, float* %s_3.slot, !dbg !27
  %t.231 = load float, float* %s_3.slot, !dbg !27
  %t.232 = load float, float* %s_3.slot, !dbg !27
  %t.233 = load float, float* %s_3.slot, !dbg !27
  %t.234 = load float, float* %s_3.slot, !dbg !27
  %t.235 = load float, float* %s_3.slot, !dbg !27
  %t.236 = fmul float %t.235, 0xC023A0EFC0000000, !dbg !27
  %t.237 = fadd float 0xC054526560000000, %t.236, !dbg !27
  %t.238 = fmul float %t.234, %t.237, !dbg !27
  %t.239 = fadd float 0xC067135CE0000000, %t.238, !dbg !27
  %t.240 = fmul float %t.233, %t.239, !dbg !27
  %t.241 = fadd float 0xC0644CB180000000, %t.240, !dbg !27
  %t.242 = fmul float %t.232, %t.241, !dbg !27
  %t.243 = fadd float 0xC04F300AE0000000, %t.242, !dbg !27
  %t.244 = fmul float %t.231, %t.243, !dbg !27
  %t.245 = fadd float 0xC0251E0440000000, %t.244, !dbg !27
  %t.246 = fmul float %t.230, %t.245, !dbg !27
  %t.247 = fadd float 0xBFE63416E0000000, %t.246, !dbg !27
  %t.248 = fmul float %t.229, %t.247, !dbg !27
  %t.249 = fadd float 0xBF84341260000000, %t.248, !dbg !27
  store float %t.249, float* %r_3.slot, !dbg !27
  %t.250 = load float, float* %s_3.slot, !dbg !28
  %t.251 = load float, float* %s_3.slot, !dbg !28
  %t.252 = load float, float* %s_3.slot, !dbg !28
  %t.253 = load float, float* %s_3.slot, !dbg !28
  %t.254 = load float, float* %s_3.slot, !dbg !28
  %t.255 = load float, float* %s_3.slot, !dbg !28
  %t.256 = load float, float* %s_3.slot, !dbg !28
  %t.257 = load float, float* %s_3.slot, !dbg !28
  %t.258 = fmul float %t.257, 0xBFAEEFF2E0000000, !dbg !28
  %t.259 = fadd float 0x401A47EF80000000, %t.258, !dbg !28
  %t.260 = fmul float %t.256, %t.259, !dbg !28
  %t.261 = fadd float 0x405B28A3E0000000, %t.260, !dbg !28
  %t.262 = fmul float %t.255, %t.261, !dbg !28
  %t.263 = fadd float 0x407AD02160000000, %t.262, !dbg !28
  %t.264 = fmul float %t.254, %t.263, !dbg !28
  %t.265 = fadd float 0x40842B1920000000, %t.264, !dbg !28
  %t.266 = fmul float %t.253, %t.265, !dbg !28
  %t.267 = fadd float 0x407B290DE0000000, %t.266, !dbg !28
  %t.268 = fmul float %t.252, %t.267, !dbg !28
  %t.269 = fadd float 0x4061350C60000000, %t.268, !dbg !28
  %t.270 = fmul float %t.251, %t.269, !dbg !28
  %t.271 = fadd float 0x4033A6B9C0000000, %t.270, !dbg !28
  %t.272 = fmul float %t.250, %t.271, !dbg !28
  %t.273 = fadd float 0x3FF0000000000000, %t.272, !dbg !28
  store float %t.273, float* %q_2.slot, !dbg !28
  %t.274 = load float, float* %s_3.slot, !dbg !29
  %t.275 = load float, float* %s_3.slot, !dbg !29
  %t.276 = load float, float* %s_3.slot, !dbg !29
  %t.277 = load float, float* %s_3.slot, !dbg !29
  %t.278 = load float, float* %s_3.slot, !dbg !29
  %t.279 = load float, float* %s_3.slot, !dbg !29
  %t.280 = fmul float %t.279, 0xC07E384EA0000000, !dbg !29
  %t.281 = fadd float 0xC090045CE0000000, %t.280, !dbg !29
  %t.282 = fmul float %t.278, %t.281, !dbg !29
  %t.283 = fadd float 0xC083EC8820000000, %t.282, !dbg !29
  %t.284 = fmul float %t.277, %t.283, !dbg !29
  %t.285 = fadd float 0xC064145D40000000, %t.284, !dbg !29
  %t.286 = fmul float %t.276, %t.285, !dbg !29
  %t.287 = fadd float 0xC031C20960000000, %t.286, !dbg !29
  %t.288 = fmul float %t.275, %t.287, !dbg !29
  %t.289 = fadd float 0xBFE993BA80000000, %t.288, !dbg !29
  %t.290 = fmul float %t.274, %t.289, !dbg !29
  %t.291 = fadd float 0xBF84341240000000, %t.290, !dbg !29
  store float %t.291, float* %rb.slot, !dbg !29
  %t.292 = load float, float* %s_3.slot, !dbg !30
  %t.293 = load float, float* %s_3.slot, !dbg !30
  %t.294 = load float, float* %s_3.slot, !dbg !30
  %t.295 = load float, float* %s_3.slot, !dbg !30
  %t.296 = load float, float* %s_3.slot, !dbg !30
  %t.297 = load float, float* %s_3.slot, !dbg !30
  %t.298 = load float, float* %s_3.slot, !dbg !30
  %t.299 = fmul float %t.298, 0xC03670E240000000, !dbg !30
  %t.300 = fadd float 0x407DA874E0000000, %t.299, !dbg !30
  %t.301 = fmul float %t.297, %t.300, !dbg !30
  %t.302 = fadd float 0x40A3F219C0000000, %t.301, !dbg !30
  %t.303 = fmul float %t.296, %t.302, !dbg !30
  %t.304 = fadd float 0x40A8FFB760000000, %t.303, !dbg !30
  %t.305 = fmul float %t.295, %t.304, !dbg !30
  %t.306 = fadd float 0x409802EB20000000, %t.305, !dbg !30
  %t.307 = fmul float %t.294, %t.306, !dbg !30
  %t.308 = fadd float 0x40745CAE20000000, %t.307, !dbg !30
  %t.309 = fmul float %t.293, %t.308, !dbg !30
  %t.310 = fadd float 0x403E568B20000000, %t.309, !dbg !30
  %t.311 = fmul float %t.292, %t.310, !dbg !30
  %t.312 = fadd float 0x3FF0000000000000, %t.311, !dbg !30
  store float %t.312, float* %qb.slot, !dbg !30
  %t.313 = load float, float* %t.slot, !dbg !31
  %t.314 = fcmp olt float %t.313, 0x4006DB6DC0000000, !dbg !31
  %t.315 = load float, float* %r_3.slot, !dbg !31
  %t.316 = load float, float* %q_2.slot, !dbg !31
  %t.317 = fdiv float %t.315, %t.316, !dbg !31
  %t.318 = load float, float* %rb.slot, !dbg !31
  %t.319 = load float, float* %qb.slot, !dbg !31
  %t.320 = fdiv float %t.318, %t.319, !dbg !31
  %t.321 = select i1 %t.314, float %t.317, float %t.320, !dbg !31
  store float %t.321, float* %ratio.slot, !dbg !31
  %t.322 = load float, float* %t.slot, !dbg !32
  %t.323 = fmul float %t.322, 0x40B0010000000000, !dbg !32
  store float %t.323, float* %c_2.slot, !dbg !32
  %t.324 = load float, float* %c_2.slot, !dbg !33
  %t.325 = load float, float* %c_2.slot, !dbg !33
  %t.326 = load float, float* %t.slot, !dbg !33
  %t.327 = fsub float %t.325, %t.326, !dbg !33
  %t.328 = fsub float %t.324, %t.327, !dbg !33
  store float %t.328, float* %z_2.slot, !dbg !33
  %t.329 = load float, float* %z_2.slot, !dbg !34
  %t.330 = load float, float* %z_2.slot, !dbg !34
  %t.331 = fmul float %t.329, %t.330, !dbg !34
  %t.332 = fmul float %t.331, 0xBFF0000000000000, !dbg !34
  %t.333 = call float @air.exp.f32(float %t.332), !dbg !34
  %t.334 = fmul float %t.333, 0x3FE23BA940000000, !dbg !34
  %t.335 = load float, float* %z_2.slot, !dbg !34
  %t.336 = load float, float* %t.slot, !dbg !34
  %t.337 = fsub float %t.335, %t.336, !dbg !34
  %t.338 = load float, float* %z_2.slot, !dbg !34
  %t.339 = load float, float* %t.slot, !dbg !34
  %t.340 = fadd float %t.338, %t.339, !dbg !34
  %t.341 = fmul float %t.337, %t.340, !dbg !34
  %t.342 = load float, float* %ratio.slot, !dbg !34
  %t.343 = fadd float %t.341, %t.342, !dbg !34
  %t.344 = call float @air.exp.f32(float %t.343), !dbg !34
  %t.345 = fmul float %t.334, %t.344, !dbg !34
  %t.346 = load float, float* %t.slot, !dbg !34
  %t.347 = fdiv float %t.345, %t.346, !dbg !34
  %t.348 = fsub float %t.347, 0x3FF0000000000000, !dbg !34
  %t.349 = fmul float %t.348, 0xBFF0000000000000, !dbg !34
  store float %t.349, float* %tail.slot, !dbg !34
  %t.350 = load float, float* %ax.slot, !dbg !35
  %t.351 = fcmp olt float %t.350, 0x3FEB000000000000, !dbg !35
  %t.352 = load float, float* %small.slot, !dbg !35
  %t.353 = load float, float* %ax.slot, !dbg !35
  %t.354 = fcmp olt float %t.353, 0x3FF4000000000000, !dbg !35
  %t.355 = load float, float* %middle.slot, !dbg !35
  %t.356 = load float, float* %tail.slot, !dbg !35
  %t.357 = select i1 %t.354, float %t.355, float %t.356, !dbg !35
  %t.358 = select i1 %t.351, float %t.352, float %t.357, !dbg !35
  store float %t.358, float* %magnitude.slot, !dbg !35
  %t.359 = load float, float* %x_3.slot, !dbg !36
  %t.360 = load float, float* %x_3.slot, !dbg !36
  %t.361 = fcmp une float %t.359, %t.360, !dbg !36
  %t.362 = load float, float* %x_3.slot, !dbg !36
  %t.363 = load float, float* %magnitude.slot, !dbg !36
  %t.364 = load float, float* %x_3.slot, !dbg !36
  %t.365 = call float @llvm.copysign.f32(float %t.363, float %t.364), !dbg !36
  %t.366 = select i1 %t.361, float %t.362, float %t.365, !dbg !36
  %t.367 = fadd float 0x3FF0000000000000, %t.366, !dbg !36
  store float %t.367, float* %damped.slot, !dbg !36
  %t.368 = load i64, i64* %r.slot, !dbg !37
  %t.369 = load i64, i64* %c.slot, !dbg !37
  %t.370 = load float, float* %x_2.slot, !dbg !37
  %t.371 = fmul float 0x3FE0000000000000, %t.370, !dbg !37
  %t.372 = load float, float* %damped.slot, !dbg !37
  %t.373 = fmul float %t.371, %t.372, !dbg !37
  %t.374 = mul i64 %t.368, %y_s0, !dbg !37
  %t.375 = add i64 %y_off, %t.374, !dbg !37
  %t.376 = mul i64 %t.369, %y_s1, !dbg !37
  %t.377 = add i64 %t.375, %t.376, !dbg !37
  %t.378 = mul i64 %t.377, 4, !dbg !37
  %t.379 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.378, !dbg !37
  %t.380 = bitcast i8 addrspace(1)* %t.379 to float addrspace(1)*, !dbg !37
  store float %t.373, float addrspace(1)* %t.380, align 4, !dbg !37
  %t.381 = load i64, i64* %"items().slot", !dbg !7
  %t.382 = add i64 %t.381, 1, !dbg !7
  store i64 %t.382, i64* %"items().slot", !dbg !7
  br label %while.head.112, !dbg !7
while.end.114:
  br label %if.end.111, !dbg !38
if.else.110:
  br label %while.head.383, !dbg !7
while.head.383:
  %t.386 = load i64, i64* %"items().slot", !dbg !7
  %t.387 = load i64, i64* %"items().grid.limit.slot", !dbg !7
  %t.388 = icmp slt i64 %t.386, %t.387, !dbg !7
  br i1 %t.388, label %while.body.384, label %while.end.385, !dbg !7
while.body.384:
  %t.389 = load i64, i64* %"items().slot", !dbg !7
  %t.390 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.391 = icmp eq i64 %t.389, -9223372036854775808, !dbg !7
  %t.392 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.393 = and i1 %t.391, %t.392, !dbg !7
  %t.394 = or i1 %t.390, %t.393, !dbg !7
  %t.395 = select i1 %t.394, i64 1, i64 %x_n1, !dbg !7
  %t.396 = sdiv i64 %t.389, %t.395, !dbg !7
  %t.397 = srem i64 %t.389, %t.395, !dbg !7
  %t.398 = xor i64 %t.397, %t.395, !dbg !7
  %t.399 = icmp ne i64 %t.397, 0, !dbg !7
  %t.400 = icmp slt i64 %t.398, 0, !dbg !7
  %t.401 = and i1 %t.399, %t.400, !dbg !7
  %t.402 = sub i64 %t.396, 1, !dbg !7
  %t.403 = select i1 %t.401, i64 %t.402, i64 %t.396, !dbg !7
  store i64 %t.403, i64* %r.slot, !dbg !7
  %t.404 = load i64, i64* %"items().slot", !dbg !7
  %t.405 = icmp eq i64 %x_n1, 0, !dbg !7
  %t.406 = icmp eq i64 %t.404, -9223372036854775808, !dbg !7
  %t.407 = icmp eq i64 %x_n1, -1, !dbg !7
  %t.408 = and i1 %t.406, %t.407, !dbg !7
  %t.409 = or i1 %t.405, %t.408, !dbg !7
  %t.410 = select i1 %t.409, i64 1, i64 %x_n1, !dbg !7
  %t.411 = sdiv i64 %t.404, %t.410, !dbg !7
  %t.412 = srem i64 %t.404, %t.410, !dbg !7
  %t.413 = xor i64 %t.412, %t.410, !dbg !7
  %t.414 = icmp ne i64 %t.412, 0, !dbg !7
  %t.415 = icmp slt i64 %t.413, 0, !dbg !7
  %t.416 = and i1 %t.414, %t.415, !dbg !7
  %t.417 = add i64 %t.412, %t.410, !dbg !7
  %t.418 = select i1 %t.416, i64 %t.417, i64 %t.412, !dbg !7
  store i64 %t.418, i64* %c.slot, !dbg !7
  %t.419 = load i64, i64* %r.slot, !dbg !9
  %t.420 = load i64, i64* %c.slot, !dbg !9
  %t.421 = mul i64 %t.419, %x_s0, !dbg !9
  %t.422 = add i64 %x_off, %t.421, !dbg !9
  %t.423 = mul i64 %t.420, %x_s1, !dbg !9
  %t.424 = add i64 %t.422, %t.423, !dbg !9
  %t.425 = mul i64 %t.424, 4, !dbg !9
  %t.426 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.425, !dbg !9
  %t.427 = bitcast i8 addrspace(1)* %t.426 to float addrspace(1)*, !dbg !9
  %t.428 = load float, float addrspace(1)* %t.427, align 4, !dbg !9
  store float %t.428, float* %x_2.slot, !dbg !9
  %t.429 = load float, float* %x_2.slot, !dbg !12
  %t.430 = fmul float %t.429, 0x3FE6A09E60000000, !dbg !12
  store float %t.430, float* %x_3.slot, !dbg !12
  %t.431 = load float, float* %x_3.slot, !dbg !13
  %t.432 = call float @llvm.copysign.f32(float %t.431, float 0x3FF0000000000000), !dbg !13
  store float %t.432, float* %ax.slot, !dbg !13
  %t.433 = load float, float* %ax.slot, !dbg !14
  store float %t.433, float* %ax_2.slot, !dbg !14
  %t.434 = load float, float* %ax_2.slot, !dbg !15
  %t.435 = load float, float* %ax_2.slot, !dbg !15
  %t.436 = fmul float %t.434, %t.435, !dbg !15
  store float %t.436, float* %z.slot, !dbg !15
  %t.437 = load float, float* %z.slot, !dbg !16
  %t.438 = load float, float* %z.slot, !dbg !16
  %t.439 = load float, float* %z.slot, !dbg !16
  %t.440 = load float, float* %z.slot, !dbg !16
  %t.441 = fmul float %t.440, 0xBEF8EAD620000000, !dbg !16
  %t.442 = fadd float 0xBF77A29120000000, %t.441, !dbg !16
  %t.443 = fmul float %t.439, %t.442, !dbg !16
  %t.444 = fadd float 0xBF9D2A51E0000000, %t.443, !dbg !16
  %t.445 = fmul float %t.438, %t.444, !dbg !16
  %t.446 = fadd float 0xBFD4CD7D60000000, %t.445, !dbg !16
  %t.447 = fmul float %t.437, %t.446, !dbg !16
  %t.448 = fadd float 0x3FC06EBA80000000, %t.447, !dbg !16
  store float %t.448, float* %r_2.slot, !dbg !16
  %t.449 = load float, float* %z.slot, !dbg !17
  %t.450 = load float, float* %z.slot, !dbg !17
  %t.451 = load float, float* %z.slot, !dbg !17
  %t.452 = load float, float* %z.slot, !dbg !17
  %t.453 = load float, float* %z.slot, !dbg !17
  %t.454 = fmul float %t.453, 0xBED09C4340000000, !dbg !17
  %t.455 = fadd float 0x3F215DC920000000, %t.454, !dbg !17
  %t.456 = fmul float %t.452, %t.455, !dbg !17
  %t.457 = fadd float 0x3F74D022C0000000, %t.456, !dbg !17
  %t.458 = fmul float %t.451, %t.457, !dbg !17
  %t.459 = fadd float 0x3FB0A54C60000000, %t.458, !dbg !17
  %t.460 = fmul float %t.450, %t.459, !dbg !17
  %t.461 = fadd float 0x3FD97779C0000000, %t.460, !dbg !17
  %t.462 = fmul float %t.449, %t.461, !dbg !17
  %t.463 = fadd float 0x3FF0000000000000, %t.462, !dbg !17
  store float %t.463, float* %s.slot, !dbg !17
  %t.464 = load float, float* %ax.slot, !dbg !18
  %t.465 = load float, float* %r_2.slot, !dbg !18
  %t.466 = load float, float* %s.slot, !dbg !18
  %t.467 = fdiv float %t.465, %t.466, !dbg !18
  %t.468 = fadd float 0x3FF0000000000000, %t.467, !dbg !18
  %t.469 = fmul float %t.464, %t.468, !dbg !18
  store float %t.469, float* %small.slot, !dbg !18
  %t.470 = load float, float* %ax.slot, !dbg !19
  store float %t.470, float* %ax_3.slot, !dbg !19
  %t.471 = load float, float* %ax_3.slot, !dbg !20
  %t.472 = fsub float %t.471, 0x3FF0000000000000, !dbg !20
  store float %t.472, float* %s_2.slot, !dbg !20
  %t.473 = load float, float* %s_2.slot, !dbg !21
  %t.474 = load float, float* %s_2.slot, !dbg !21
  %t.475 = load float, float* %s_2.slot, !dbg !21
  %t.476 = load float, float* %s_2.slot, !dbg !21
  %t.477 = load float, float* %s_2.slot, !dbg !21
  %t.478 = load float, float* %s_2.slot, !dbg !21
  %t.479 = fmul float %t.478, 0xBF61BF3800000000, !dbg !21
  %t.480 = fadd float 0x3FA22A3660000000, %t.479, !dbg !21
  %t.481 = fmul float %t.477, %t.480, !dbg !21
  %t.482 = fadd float 0xBFBC639840000000, %t.481, !dbg !21
  %t.483 = fmul float %t.476, %t.482, !dbg !21
  %t.484 = fadd float 0x3FD45FCA80000000, %t.483, !dbg !21
  %t.485 = fmul float %t.475, %t.484, !dbg !21
  %t.486 = fadd float 0xBFD7D24100000000, %t.485, !dbg !21
  %t.487 = fmul float %t.474, %t.486, !dbg !21
  %t.488 = fadd float 0x3FDA8D00A0000000, %t.487, !dbg !21
  %t.489 = fmul float %t.473, %t.488, !dbg !21
  %t.490 = fadd float 0xBF6359B8C0000000, %t.489, !dbg !21
  store float %t.490, float* %p.slot, !dbg !21
  %t.491 = load float, float* %s_2.slot, !dbg !22
  %t.492 = load float, float* %s_2.slot, !dbg !22
  %t.493 = load float, float* %s_2.slot, !dbg !22
  %t.494 = load float, float* %s_2.slot, !dbg !22
  %t.495 = load float, float* %s_2.slot, !dbg !22
  %t.496 = load float, float* %s_2.slot, !dbg !22
  %t.497 = fmul float %t.496, 0x3F888B5460000000, !dbg !22
  %t.498 = fadd float 0x3F8BEDC260000000, %t.497, !dbg !22
  %t.499 = fmul float %t.495, %t.498, !dbg !22
  %t.500 = fadd float 0x3FC02660E0000000, %t.499, !dbg !22
  %t.501 = fmul float %t.494, %t.500, !dbg !22
  %t.502 = fadd float 0x3FB2635CE0000000, %t.501, !dbg !22
  %t.503 = fmul float %t.493, %t.502, !dbg !22
  %t.504 = fadd float 0x3FE14AF0A0000000, %t.503, !dbg !22
  %t.505 = fmul float %t.492, %t.504, !dbg !22
  %t.506 = fadd float 0x3FBB3E6620000000, %t.505, !dbg !22
  %t.507 = fmul float %t.491, %t.506, !dbg !22
  %t.508 = fadd float 0x3FF0000000000000, %t.507, !dbg !22
  store float %t.508, float* %q.slot, !dbg !22
  %t.509 = load float, float* %p.slot, !dbg !23
  %t.510 = load float, float* %q.slot, !dbg !23
  %t.511 = fdiv float %t.509, %t.510, !dbg !23
  %t.512 = fadd float %t.511, 0x3FEB0AC160000000, !dbg !23
  store float %t.512, float* %middle.slot, !dbg !23
  %t.513 = load float, float* %ax.slot, !dbg !24
  store float %t.513, float* %ax_4.slot, !dbg !24
  %t.514 = load float, float* %ax_4.slot, !dbg !25
  %t.515 = fcmp olt float %t.514, 0x403C000000000000, !dbg !25
  %t.516 = load float, float* %ax_4.slot, !dbg !25
  %t.517 = load float, float* %ax_4.slot, !dbg !25
  %t.518 = fdiv float 0x3FF0000000000000, %t.517, !dbg !25
  %t.519 = fmul float %t.518, 0x0000000000000000, !dbg !25
  %t.520 = fadd float %t.519, 0x403C000000000000, !dbg !25
  %t.521 = select i1 %t.515, float %t.516, float %t.520, !dbg !25
  store float %t.521, float* %t.slot, !dbg !25
  %t.522 = load float, float* %t.slot, !dbg !26
  %t.523 = load float, float* %t.slot, !dbg !26
  %t.524 = fmul float %t.522, %t.523, !dbg !26
  %t.525 = fdiv float 0x3FF0000000000000, %t.524, !dbg !26
  store float %t.525, float* %s_3.slot, !dbg !26
  %t.526 = load float, float* %s_3.slot, !dbg !27
  %t.527 = load float, float* %s_3.slot, !dbg !27
  %t.528 = load float, float* %s_3.slot, !dbg !27
  %t.529 = load float, float* %s_3.slot, !dbg !27
  %t.530 = load float, float* %s_3.slot, !dbg !27
  %t.531 = load float, float* %s_3.slot, !dbg !27
  %t.532 = load float, float* %s_3.slot, !dbg !27
  %t.533 = fmul float %t.532, 0xC023A0EFC0000000, !dbg !27
  %t.534 = fadd float 0xC054526560000000, %t.533, !dbg !27
  %t.535 = fmul float %t.531, %t.534, !dbg !27
  %t.536 = fadd float 0xC067135CE0000000, %t.535, !dbg !27
  %t.537 = fmul float %t.530, %t.536, !dbg !27
  %t.538 = fadd float 0xC0644CB180000000, %t.537, !dbg !27
  %t.539 = fmul float %t.529, %t.538, !dbg !27
  %t.540 = fadd float 0xC04F300AE0000000, %t.539, !dbg !27
  %t.541 = fmul float %t.528, %t.540, !dbg !27
  %t.542 = fadd float 0xC0251E0440000000, %t.541, !dbg !27
  %t.543 = fmul float %t.527, %t.542, !dbg !27
  %t.544 = fadd float 0xBFE63416E0000000, %t.543, !dbg !27
  %t.545 = fmul float %t.526, %t.544, !dbg !27
  %t.546 = fadd float 0xBF84341260000000, %t.545, !dbg !27
  store float %t.546, float* %r_3.slot, !dbg !27
  %t.547 = load float, float* %s_3.slot, !dbg !28
  %t.548 = load float, float* %s_3.slot, !dbg !28
  %t.549 = load float, float* %s_3.slot, !dbg !28
  %t.550 = load float, float* %s_3.slot, !dbg !28
  %t.551 = load float, float* %s_3.slot, !dbg !28
  %t.552 = load float, float* %s_3.slot, !dbg !28
  %t.553 = load float, float* %s_3.slot, !dbg !28
  %t.554 = load float, float* %s_3.slot, !dbg !28
  %t.555 = fmul float %t.554, 0xBFAEEFF2E0000000, !dbg !28
  %t.556 = fadd float 0x401A47EF80000000, %t.555, !dbg !28
  %t.557 = fmul float %t.553, %t.556, !dbg !28
  %t.558 = fadd float 0x405B28A3E0000000, %t.557, !dbg !28
  %t.559 = fmul float %t.552, %t.558, !dbg !28
  %t.560 = fadd float 0x407AD02160000000, %t.559, !dbg !28
  %t.561 = fmul float %t.551, %t.560, !dbg !28
  %t.562 = fadd float 0x40842B1920000000, %t.561, !dbg !28
  %t.563 = fmul float %t.550, %t.562, !dbg !28
  %t.564 = fadd float 0x407B290DE0000000, %t.563, !dbg !28
  %t.565 = fmul float %t.549, %t.564, !dbg !28
  %t.566 = fadd float 0x4061350C60000000, %t.565, !dbg !28
  %t.567 = fmul float %t.548, %t.566, !dbg !28
  %t.568 = fadd float 0x4033A6B9C0000000, %t.567, !dbg !28
  %t.569 = fmul float %t.547, %t.568, !dbg !28
  %t.570 = fadd float 0x3FF0000000000000, %t.569, !dbg !28
  store float %t.570, float* %q_2.slot, !dbg !28
  %t.571 = load float, float* %s_3.slot, !dbg !29
  %t.572 = load float, float* %s_3.slot, !dbg !29
  %t.573 = load float, float* %s_3.slot, !dbg !29
  %t.574 = load float, float* %s_3.slot, !dbg !29
  %t.575 = load float, float* %s_3.slot, !dbg !29
  %t.576 = load float, float* %s_3.slot, !dbg !29
  %t.577 = fmul float %t.576, 0xC07E384EA0000000, !dbg !29
  %t.578 = fadd float 0xC090045CE0000000, %t.577, !dbg !29
  %t.579 = fmul float %t.575, %t.578, !dbg !29
  %t.580 = fadd float 0xC083EC8820000000, %t.579, !dbg !29
  %t.581 = fmul float %t.574, %t.580, !dbg !29
  %t.582 = fadd float 0xC064145D40000000, %t.581, !dbg !29
  %t.583 = fmul float %t.573, %t.582, !dbg !29
  %t.584 = fadd float 0xC031C20960000000, %t.583, !dbg !29
  %t.585 = fmul float %t.572, %t.584, !dbg !29
  %t.586 = fadd float 0xBFE993BA80000000, %t.585, !dbg !29
  %t.587 = fmul float %t.571, %t.586, !dbg !29
  %t.588 = fadd float 0xBF84341240000000, %t.587, !dbg !29
  store float %t.588, float* %rb.slot, !dbg !29
  %t.589 = load float, float* %s_3.slot, !dbg !30
  %t.590 = load float, float* %s_3.slot, !dbg !30
  %t.591 = load float, float* %s_3.slot, !dbg !30
  %t.592 = load float, float* %s_3.slot, !dbg !30
  %t.593 = load float, float* %s_3.slot, !dbg !30
  %t.594 = load float, float* %s_3.slot, !dbg !30
  %t.595 = load float, float* %s_3.slot, !dbg !30
  %t.596 = fmul float %t.595, 0xC03670E240000000, !dbg !30
  %t.597 = fadd float 0x407DA874E0000000, %t.596, !dbg !30
  %t.598 = fmul float %t.594, %t.597, !dbg !30
  %t.599 = fadd float 0x40A3F219C0000000, %t.598, !dbg !30
  %t.600 = fmul float %t.593, %t.599, !dbg !30
  %t.601 = fadd float 0x40A8FFB760000000, %t.600, !dbg !30
  %t.602 = fmul float %t.592, %t.601, !dbg !30
  %t.603 = fadd float 0x409802EB20000000, %t.602, !dbg !30
  %t.604 = fmul float %t.591, %t.603, !dbg !30
  %t.605 = fadd float 0x40745CAE20000000, %t.604, !dbg !30
  %t.606 = fmul float %t.590, %t.605, !dbg !30
  %t.607 = fadd float 0x403E568B20000000, %t.606, !dbg !30
  %t.608 = fmul float %t.589, %t.607, !dbg !30
  %t.609 = fadd float 0x3FF0000000000000, %t.608, !dbg !30
  store float %t.609, float* %qb.slot, !dbg !30
  %t.610 = load float, float* %t.slot, !dbg !31
  %t.611 = fcmp olt float %t.610, 0x4006DB6DC0000000, !dbg !31
  %t.612 = load float, float* %r_3.slot, !dbg !31
  %t.613 = load float, float* %q_2.slot, !dbg !31
  %t.614 = fdiv float %t.612, %t.613, !dbg !31
  %t.615 = load float, float* %rb.slot, !dbg !31
  %t.616 = load float, float* %qb.slot, !dbg !31
  %t.617 = fdiv float %t.615, %t.616, !dbg !31
  %t.618 = select i1 %t.611, float %t.614, float %t.617, !dbg !31
  store float %t.618, float* %ratio.slot, !dbg !31
  %t.619 = load float, float* %t.slot, !dbg !32
  %t.620 = fmul float %t.619, 0x40B0010000000000, !dbg !32
  store float %t.620, float* %c_2.slot, !dbg !32
  %t.621 = load float, float* %c_2.slot, !dbg !33
  %t.622 = load float, float* %c_2.slot, !dbg !33
  %t.623 = load float, float* %t.slot, !dbg !33
  %t.624 = fsub float %t.622, %t.623, !dbg !33
  %t.625 = fsub float %t.621, %t.624, !dbg !33
  store float %t.625, float* %z_2.slot, !dbg !33
  %t.626 = load float, float* %z_2.slot, !dbg !34
  %t.627 = load float, float* %z_2.slot, !dbg !34
  %t.628 = fmul float %t.626, %t.627, !dbg !34
  %t.629 = fmul float %t.628, 0xBFF0000000000000, !dbg !34
  %t.630 = call float @air.exp.f32(float %t.629), !dbg !34
  %t.631 = fmul float %t.630, 0x3FE23BA940000000, !dbg !34
  %t.632 = load float, float* %z_2.slot, !dbg !34
  %t.633 = load float, float* %t.slot, !dbg !34
  %t.634 = fsub float %t.632, %t.633, !dbg !34
  %t.635 = load float, float* %z_2.slot, !dbg !34
  %t.636 = load float, float* %t.slot, !dbg !34
  %t.637 = fadd float %t.635, %t.636, !dbg !34
  %t.638 = fmul float %t.634, %t.637, !dbg !34
  %t.639 = load float, float* %ratio.slot, !dbg !34
  %t.640 = fadd float %t.638, %t.639, !dbg !34
  %t.641 = call float @air.exp.f32(float %t.640), !dbg !34
  %t.642 = fmul float %t.631, %t.641, !dbg !34
  %t.643 = load float, float* %t.slot, !dbg !34
  %t.644 = fdiv float %t.642, %t.643, !dbg !34
  %t.645 = fsub float %t.644, 0x3FF0000000000000, !dbg !34
  %t.646 = fmul float %t.645, 0xBFF0000000000000, !dbg !34
  store float %t.646, float* %tail.slot, !dbg !34
  %t.647 = load float, float* %ax.slot, !dbg !35
  %t.648 = fcmp olt float %t.647, 0x3FEB000000000000, !dbg !35
  %t.649 = load float, float* %small.slot, !dbg !35
  %t.650 = load float, float* %ax.slot, !dbg !35
  %t.651 = fcmp olt float %t.650, 0x3FF4000000000000, !dbg !35
  %t.652 = load float, float* %middle.slot, !dbg !35
  %t.653 = load float, float* %tail.slot, !dbg !35
  %t.654 = select i1 %t.651, float %t.652, float %t.653, !dbg !35
  %t.655 = select i1 %t.648, float %t.649, float %t.654, !dbg !35
  store float %t.655, float* %magnitude.slot, !dbg !35
  %t.656 = load float, float* %x_3.slot, !dbg !36
  %t.657 = load float, float* %x_3.slot, !dbg !36
  %t.658 = fcmp une float %t.656, %t.657, !dbg !36
  %t.659 = load float, float* %x_3.slot, !dbg !36
  %t.660 = load float, float* %magnitude.slot, !dbg !36
  %t.661 = load float, float* %x_3.slot, !dbg !36
  %t.662 = call float @llvm.copysign.f32(float %t.660, float %t.661), !dbg !36
  %t.663 = select i1 %t.658, float %t.659, float %t.662, !dbg !36
  %t.664 = fadd float 0x3FF0000000000000, %t.663, !dbg !36
  store float %t.664, float* %damped.slot, !dbg !36
  %t.665 = load i64, i64* %r.slot, !dbg !37
  %t.666 = load i64, i64* %c.slot, !dbg !37
  %t.667 = load float, float* %x_2.slot, !dbg !37
  %t.668 = fmul float 0x3FE0000000000000, %t.667, !dbg !37
  %t.669 = load float, float* %damped.slot, !dbg !37
  %t.670 = fmul float %t.668, %t.669, !dbg !37
  %t.671 = mul i64 %t.665, %y_s0, !dbg !37
  %t.672 = add i64 %y_off, %t.671, !dbg !37
  %t.673 = mul i64 %t.666, %y_s1, !dbg !37
  %t.674 = add i64 %t.672, %t.673, !dbg !37
  %t.675 = mul i64 %t.674, 4, !dbg !37
  %t.676 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.675, !dbg !37
  %t.677 = bitcast i8 addrspace(1)* %t.676 to float addrspace(1)*, !dbg !37
  store float %t.670, float addrspace(1)* %t.677, align 4, !dbg !37
  %t.678 = load i64, i64* %"items().slot", !dbg !7
  %t.679 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0, !dbg !7
  %t.680 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1, !dbg !7
  %t.681 = mul i32 %t.679, %t.680, !dbg !7
  %t.682 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2, !dbg !7
  %t.683 = mul i32 %t.681, %t.682, !dbg !7
  %t.684 = zext i32 %t.683 to i64, !dbg !7
  %t.685 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0, !dbg !7
  %t.686 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1, !dbg !7
  %t.687 = mul i32 %t.685, %t.686, !dbg !7
  %t.688 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2, !dbg !7
  %t.689 = mul i32 %t.687, %t.688, !dbg !7
  %t.690 = zext i32 %t.689 to i64, !dbg !7
  %t.691 = mul i64 %t.684, %t.690, !dbg !7
  %t.692 = add i64 %t.678, %t.691, !dbg !7
  store i64 %t.692, i64* %"items().slot", !dbg !7
  br label %while.head.383, !dbg !7
while.end.385:
  br label %if.end.111, !dbg !38
if.end.111:
  ret void, !dbg !6
}
!air.kernel = !{!48}
!air.version = !{!49}
!air.language_version = !{!50}
!air.compile_options = !{!51, !52}
!llvm.module.flags = !{!53, !54, !55, !56, !57, !58, !59}
!1 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_026_gelu/_krn.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/examples/kernelbench/L1_026_gelu")
!2 = distinct !DICompileUnit(language: DW_LANG_Python, file: !1, producer: "krn", isOptimized: false, runtimeVersion: 0, emissionKind: DebugDirectivesOnly)
!3 = !{i32 1, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "gelu", scope: !1, file: !1, line: 12, type: !4, scopeLine: 12, spFlags: DISPFlagDefinition, unit: !2)
!6 = !DILocation(line: 12, column: 1, scope: !5)
!7 = !DILocation(line: 13, column: 5, scope: !5)
!8 = !DILocation(line: 13, column: 17, scope: !5)
!9 = !DILocation(line: 14, column: 29, scope: !5)
!10 = !DIFile(filename: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/math/__init__.py", directory: "/Users/pedro/Developer/projects/krn/krn.py/src/krn/math")
!11 = !DILexicalBlockFile(scope: !5, file: !10, discriminator: 0)
!12 = !DILocation(line: 3821, column: 24, scope: !11)
!13 = !DILocation(line: 3314, column: 5, scope: !11)
!14 = !DILocation(line: 3315, column: 35, scope: !11)
!15 = !DILocation(line: 3022, column: 5, scope: !11)
!16 = !DILocation(line: 3023, column: 5, scope: !11)
!17 = !DILocation(line: 3027, column: 5, scope: !11)
!18 = !DILocation(line: 3315, column: 5, scope: !11)
!19 = !DILocation(line: 3316, column: 26, scope: !11)
!20 = !DILocation(line: 3041, column: 5, scope: !11)
!21 = !DILocation(line: 3042, column: 5, scope: !11)
!22 = !DILocation(line: 3054, column: 5, scope: !11)
!23 = !DILocation(line: 3316, column: 5, scope: !11)
!24 = !DILocation(line: 3317, column: 24, scope: !11)
!25 = !DILocation(line: 3223, column: 5, scope: !11)
!26 = !DILocation(line: 3224, column: 5, scope: !11)
!27 = !DILocation(line: 3225, column: 5, scope: !11)
!28 = !DILocation(line: 3242, column: 5, scope: !11)
!29 = !DILocation(line: 3266, column: 5, scope: !11)
!30 = !DILocation(line: 3278, column: 5, scope: !11)
!31 = !DILocation(line: 3294, column: 5, scope: !11)
!32 = !DILocation(line: 3295, column: 5, scope: !11)
!33 = !DILocation(line: 3296, column: 5, scope: !11)
!34 = !DILocation(line: 3317, column: 5, scope: !11)
!35 = !DILocation(line: 3318, column: 5, scope: !11)
!36 = !DILocation(line: 3821, column: 5, scope: !11)
!37 = !DILocation(line: 14, column: 9, scope: !5)
!38 = !DILocation(line: 0, scope: !5)
!39 = !{}
!40 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!41 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!42 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!43 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!44 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!45 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!46 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!47 = !{!40, !41, !42, !43, !44, !45, !46}
!48 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @gelu, !39, !47}
!49 = !{i32 2, i32 9, i32 0}
!50 = !{!"Metal", i32 4, i32 1, i32 0}
!51 = !{!"air.compile.denorms_disable"}
!52 = !{!"air.compile.fast_math_disable"}
!53 = !{i32 1, !"wchar_size", i32 4}
!54 = !{i32 7, !"air.max_device_buffers", i32 31}
!55 = !{i32 7, !"air.max_constant_buffers", i32 31}
!56 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!57 = !{i32 7, !"air.max_textures", i32 128}
!58 = !{i32 7, !"air.max_read_write_textures", i32 8}
!59 = !{i32 7, !"air.max_samplers", i32 16}
