; krn 0.0.1, kernel sum_dim1, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree nosync nounwind
define void @sum_dim1(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %x_n2.slot to i64 addrspace(2)*
  %x_n2 = load i64, i64 addrspace(2)* %1, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %2, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %3 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %3, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %4 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %4, align 8
  %out_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %5 = bitcast i8 addrspace(2)* %out_n2.slot to i64 addrspace(2)*
  %out_n2 = load i64, i64 addrspace(2)* %5, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %6 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %6, align 8
  %out_s0 = mul i64 %out_n2, %out_n1
  %x_s0 = mul i64 %x_n2, %x_n1
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.2 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.3 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 2
  %t.4 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 0
  %t.5 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 1
  %t.8 = mul i32 %t.5, %t.3
  %reass.add = add i32 %t.8, %t.2
  %reass.mul = mul i32 %reass.add, %t.4
  %t.10 = add i32 %reass.mul, %t.1
  %t.11 = zext i32 %t.10 to i64
  %t.12 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.13 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.14 = mul i32 %t.12, %t.13
  %t.15 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 2
  %t.16 = mul i32 %t.14, %t.15
  %t.17 = zext i32 %t.16 to i64
  %t.18 = mul nuw i64 %t.11, %t.17
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.21 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.26 = mul i32 %t.21, %t.13
  %reass.add44 = add i32 %t.26, %t.20
  %reass.mul45 = mul i32 %reass.add44, %t.12
  %t.28 = add i32 %reass.mul45, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.32 = zext i32 %t.5 to i64
  %t.33 = icmp eq i64 %out_n0, %t.32
  %t.34 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.36 = icmp eq i32 %t.34, 1
  %t.37 = and i1 %t.36, %t.33
  %t.39 = zext i32 %t.4 to i64
  %t.46 = shl nuw nsw i64 %t.39, 2
  %t.47 = mul i64 %t.46, %t.17
  %t.48 = icmp sge i64 %t.47, %out_n2
  %t.49 = and i1 %t.37, %t.48
  %t.51 = zext i32 %t.2 to i64
  %t.53 = zext i32 %t.1 to i64
  %t.60 = mul nuw i64 %t.17, %t.53
  %t.72 = add nuw i64 %t.60, %t.29
  %t.73 = shl i64 %t.72, 2
  %t.75 = mul i64 %out_n2, %t.51
  %t.79 = icmp slt i64 %t.73, %out_n2
  %t.80 = and i1 %t.79, %t.49
  %t.83 = add i64 %t.75, %t.73
  %t.84 = mul i64 %out_n2, %out_n0
  %t.85 = select i1 %t.80, i64 %t.83, i64 %t.84
  %t.95 = add i64 %t.83, 4
  %t.97 = add i64 %t.75, %out_n2
  %7 = tail call i64 @llvm.smin.i64(i64 %t.95, i64 %t.97)
  %t.107 = select i1 %t.80, i64 %7, i64 %t.84
  br i1 %t.49, label %while.head.112.preheader, label %while.head.161.preheader

while.head.161.preheader:                         ; preds = %krn.entry
  %t.16635 = icmp slt i64 %t.30, %t.107
  br i1 %t.16635, label %while.body.162.lr.ph, label %if.end.111

while.body.162.lr.ph:                             ; preds = %while.head.161.preheader
  %t.168 = icmp eq i64 %out_n2, 0
  %t.170 = icmp eq i64 %out_n2, -1
  %t.20332 = icmp sgt i64 %x_n1, 0
  %t.237 = mul i32 %t.4, %t.5
  %t.239 = mul i32 %t.237, %t.34
  %t.240 = zext i32 %t.239 to i64
  %t.247 = mul nuw i64 %t.17, %t.240
  br label %while.body.162

while.head.112.preheader:                         ; preds = %krn.entry
  %t.11741 = icmp slt i64 %t.85, %t.107
  br i1 %t.11741, label %while.body.113.lr.ph, label %if.end.111

while.body.113.lr.ph:                             ; preds = %while.head.112.preheader
  %t.12837 = icmp sgt i64 %x_n1, 0
  %t.134 = mul i64 %x_s0, %t.51
  %t.135 = add i64 %t.134, %x_off
  %t.150 = mul i64 %out_s0, %t.51
  %t.151 = add i64 %t.150, %out_off
  br label %while.body.113

while.body.113:                                   ; preds = %while.body.113.lr.ph, %for.end.126
  %"items().slot.042" = phi i64 [ %t.85, %while.body.113.lr.ph ], [ %t.160, %for.end.126 ]
  %t.121 = sub i64 %"items().slot.042", %t.75
  br i1 %t.12837, label %for.body.125.preheader, label %for.end.126

for.body.125.preheader:                           ; preds = %while.body.113
  %t.137 = add i64 %t.135, %t.121
  br label %for.body.125

for.body.125:                                     ; preds = %for.body.125.preheader, %for.body.125
  %krn.count.122.slot.039 = phi i64 [ %t.146, %for.body.125 ], [ 0, %for.body.125.preheader ]
  %_sum_2.slot.038 = phi float [ %t.144, %for.body.125 ], [ 0.000000e+00, %for.body.125.preheader ]
  %t.136 = mul i64 %krn.count.122.slot.039, %x_n2
  %t.139 = add i64 %t.137, %t.136
  %t.140 = shl i64 %t.139, 2
  %t.141 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.140
  %t.142 = bitcast i8 addrspace(1)* %t.141 to float addrspace(1)*
  %t.143 = load float, float addrspace(1)* %t.142, align 4
  %t.144 = fadd float %_sum_2.slot.038, %t.143
  %t.146 = add nuw nsw i64 %krn.count.122.slot.039, 1
  %t.128 = icmp slt i64 %t.146, %x_n1
  br i1 %t.128, label %for.body.125, label %for.end.126

for.end.126:                                      ; preds = %for.body.125, %while.body.113
  %_sum_2.slot.0.lcssa = phi float [ 0.000000e+00, %while.body.113 ], [ %t.144, %for.body.125 ]
  %t.155 = add i64 %t.151, %t.121
  %t.156 = shl i64 %t.155, 2
  %t.157 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.156
  %t.158 = bitcast i8 addrspace(1)* %t.157 to float addrspace(1)*
  store float %_sum_2.slot.0.lcssa, float addrspace(1)* %t.158, align 4
  %t.160 = add nsw i64 %"items().slot.042", 1
  %t.117 = icmp slt i64 %t.160, %t.107
  br i1 %t.117, label %while.body.113, label %if.end.111

while.body.162:                                   ; preds = %while.body.162.lr.ph, %for.end.201
  %"items().slot.136" = phi i64 [ %t.30, %while.body.162.lr.ph ], [ %t.248, %for.end.201 ]
  %t.169 = icmp eq i64 %"items().slot.136", -9223372036854775808
  %t.171 = and i1 %t.170, %t.169
  %t.172 = or i1 %t.168, %t.171
  %t.173 = select i1 %t.172, i64 1, i64 %out_n2
  %t.174 = sdiv i64 %"items().slot.136", %t.173
  %t.175 = srem i64 %"items().slot.136", %t.173
  %t.176 = xor i64 %t.173, %t.175
  %t.177 = icmp ne i64 %t.175, 0
  %t.178 = icmp slt i64 %t.176, 0
  %t.179 = and i1 %t.177, %t.178
  %t.180 = sext i1 %t.179 to i64
  %t.181 = add i64 %t.174, %t.180
  %t.195 = select i1 %t.179, i64 %t.173, i64 0
  %t.196 = add i64 %t.195, %t.175
  br i1 %t.20332, label %for.body.200.lr.ph, label %for.end.201

for.body.200.lr.ph:                               ; preds = %while.body.162
  %t.209 = mul i64 %t.181, %x_s0
  %t.210 = add i64 %t.196, %x_off
  %t.212 = add i64 %t.210, %t.209
  br label %for.body.200

for.body.200:                                     ; preds = %for.body.200.lr.ph, %for.body.200
  %krn.count.197.slot.034 = phi i64 [ 0, %for.body.200.lr.ph ], [ %t.221, %for.body.200 ]
  %_sum_2.slot.133 = phi float [ 0.000000e+00, %for.body.200.lr.ph ], [ %t.219, %for.body.200 ]
  %t.211 = mul i64 %krn.count.197.slot.034, %x_n2
  %t.214 = add i64 %t.212, %t.211
  %t.215 = shl i64 %t.214, 2
  %t.216 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.215
  %t.217 = bitcast i8 addrspace(1)* %t.216 to float addrspace(1)*
  %t.218 = load float, float addrspace(1)* %t.217, align 4
  %t.219 = fadd float %_sum_2.slot.133, %t.218
  %t.221 = add nuw nsw i64 %krn.count.197.slot.034, 1
  %t.203 = icmp slt i64 %t.221, %x_n1
  br i1 %t.203, label %for.body.200, label %for.end.201

for.end.201:                                      ; preds = %for.body.200, %while.body.162
  %_sum_2.slot.1.lcssa = phi float [ 0.000000e+00, %while.body.162 ], [ %t.219, %for.body.200 ]
  %t.225 = mul i64 %t.181, %out_s0
  %t.226 = add i64 %t.196, %out_off
  %t.230 = add i64 %t.226, %t.225
  %t.231 = shl i64 %t.230, 2
  %t.232 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.231
  %t.233 = bitcast i8 addrspace(1)* %t.232 to float addrspace(1)*
  store float %_sum_2.slot.1.lcssa, float addrspace(1)* %t.233, align 4
  %t.248 = add i64 %"items().slot.136", %t.247
  %t.166 = icmp slt i64 %t.248, %t.107
  br i1 %t.166, label %while.body.162, label %if.end.111

if.end.111:                                       ; preds = %for.end.201, %for.end.126, %while.head.161.preheader, %while.head.112.preheader
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.smin.i64(i64, i64) #1

attributes #0 = { argmemonly nofree nosync nounwind }
attributes #1 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_dim1, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!6 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!7 = !{i32 4, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!8 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!9 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!10 = !{i32 2, i32 9, i32 0}
!11 = !{!"Metal", i32 4, i32 1, i32 0}
!12 = !{!"air.compile.denorms_disable"}
!13 = !{!"air.compile.fast_math_disable"}
!14 = !{!"air.compile.framebuffer_fetch_disable"}
!15 = !{i32 1, !"wchar_size", i32 4}
!16 = !{i32 7, !"air.max_device_buffers", i32 31}
!17 = !{i32 7, !"air.max_constant_buffers", i32 31}
!18 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!19 = !{i32 7, !"air.max_textures", i32 128}
!20 = !{i32 7, !"air.max_read_write_textures", i32 8}
!21 = !{i32 7, !"air.max_samplers", i32 16}
