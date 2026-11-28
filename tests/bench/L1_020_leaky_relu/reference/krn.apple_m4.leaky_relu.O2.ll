; krn 0.0.1, kernel leaky_relu, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree nosync nounwind
define void @leaky_relu(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %1 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %1, align 8
  %y_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %y_n1.slot to i64 addrspace(2)*
  %y_n1 = load i64, i64 addrspace(2)* %2, align 8
  %y_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %3 = bitcast i8 addrspace(2)* %y_off.slot to i64 addrspace(2)*
  %y_off = load i64, i64 addrspace(2)* %3, align 8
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
  %reass.add39 = add i32 %t.26, %t.20
  %reass.mul40 = mul i32 %reass.add39, %t.12
  %t.28 = add i32 %reass.mul40, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.32 = zext i32 %t.5 to i64
  %t.33 = icmp eq i64 %x_n0, %t.32
  %t.34 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.36 = icmp eq i32 %t.34, 1
  %t.37 = and i1 %t.36, %t.33
  %t.39 = zext i32 %t.4 to i64
  %t.46 = shl nuw nsw i64 %t.39, 2
  %t.47 = mul i64 %t.46, %t.17
  %t.48 = icmp sge i64 %t.47, %x_n1
  %t.49 = and i1 %t.37, %t.48
  %t.51 = zext i32 %t.2 to i64
  %t.53 = zext i32 %t.1 to i64
  %t.60 = mul nuw i64 %t.17, %t.53
  %t.72 = add nuw i64 %t.60, %t.29
  %t.73 = shl i64 %t.72, 2
  %t.75 = mul i64 %x_n1, %t.51
  %t.79 = icmp slt i64 %t.73, %x_n1
  %t.80 = and i1 %t.79, %t.49
  %t.83 = add i64 %t.75, %t.73
  %t.84 = mul i64 %x_n1, %x_n0
  %t.85 = select i1 %t.80, i64 %t.83, i64 %t.84
  %t.95 = add i64 %t.83, 4
  %t.97 = add i64 %t.75, %x_n1
  %4 = tail call i64 @llvm.smin.i64(i64 %t.95, i64 %t.97)
  %t.107 = select i1 %t.80, i64 %4, i64 %t.84
  br i1 %t.49, label %while.head.112.preheader, label %while.head.169.preheader

while.head.169.preheader:                         ; preds = %krn.entry
  %t.17434 = icmp slt i64 %t.30, %t.107
  br i1 %t.17434, label %while.body.170.lr.ph, label %if.end.111

while.body.170.lr.ph:                             ; preds = %while.head.169.preheader
  %t.176 = icmp eq i64 %x_n1, 0
  %t.178 = icmp eq i64 %x_n1, -1
  %t.253 = mul i32 %t.4, %t.5
  %t.255 = mul i32 %t.253, %t.34
  %t.256 = zext i32 %t.255 to i64
  %t.263 = mul nuw i64 %t.17, %t.256
  br label %while.body.170

while.head.112.preheader:                         ; preds = %krn.entry
  %t.11736 = icmp slt i64 %t.85, %t.107
  br i1 %t.11736, label %while.body.113.lr.ph, label %if.end.111

while.body.113.lr.ph:                             ; preds = %while.head.112.preheader
  %t.160 = mul i64 %y_n1, %t.51
  %t.121 = sub i64 %t.160, %t.75
  %t.161 = add i64 %t.121, %y_off
  br label %while.body.113

while.body.113:                                   ; preds = %while.body.113.lr.ph, %while.body.113
  %"items().slot.037" = phi i64 [ %t.85, %while.body.113.lr.ph ], [ %t.168, %while.body.113 ]
  %t.129 = add i64 %"items().slot.037", %x_off
  %t.130 = shl i64 %t.129, 2
  %t.131 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.130
  %t.132 = bitcast i8 addrspace(1)* %t.131 to float addrspace(1)*
  %t.133 = load float, float addrspace(1)* %t.132, align 4
  %t.134 = fcmp ogt float %t.133, 0.000000e+00
  %t.158 = fmul float %t.133, 0x3F847AE140000000
  %t.159 = select i1 %t.134, float %t.133, float %t.158
  %t.163 = add i64 %t.161, %"items().slot.037"
  %t.164 = shl i64 %t.163, 2
  %t.165 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.164
  %t.166 = bitcast i8 addrspace(1)* %t.165 to float addrspace(1)*
  store float %t.159, float addrspace(1)* %t.166, align 4
  %t.168 = add nsw i64 %"items().slot.037", 1
  %t.117 = icmp slt i64 %t.168, %t.107
  br i1 %t.117, label %while.body.113, label %if.end.111

while.body.170:                                   ; preds = %while.body.170.lr.ph, %while.body.170
  %"items().slot.135" = phi i64 [ %t.30, %while.body.170.lr.ph ], [ %t.264, %while.body.170 ]
  %t.177 = icmp eq i64 %"items().slot.135", -9223372036854775808
  %t.179 = and i1 %t.178, %t.177
  %t.180 = or i1 %t.176, %t.179
  %t.181 = select i1 %t.180, i64 1, i64 %x_n1
  %t.182 = sdiv i64 %"items().slot.135", %t.181
  %t.183 = srem i64 %"items().slot.135", %t.181
  %t.184 = xor i64 %t.181, %t.183
  %t.185 = icmp ne i64 %t.183, 0
  %t.186 = icmp slt i64 %t.184, 0
  %t.187 = and i1 %t.185, %t.186
  %t.188 = sext i1 %t.187 to i64
  %t.189 = add i64 %t.182, %t.188
  %t.203 = select i1 %t.187, i64 %t.181, i64 0
  %t.204 = add i64 %t.203, %t.183
  %t.209 = mul i64 %t.189, %x_n1
  %t.210 = add i64 %t.204, %x_off
  %t.212 = add i64 %t.210, %t.209
  %t.213 = shl i64 %t.212, 2
  %t.214 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.213
  %t.215 = bitcast i8 addrspace(1)* %t.214 to float addrspace(1)*
  %t.216 = load float, float addrspace(1)* %t.215, align 4
  %t.217 = fcmp ogt float %t.216, 0.000000e+00
  %t.241 = fmul float %t.216, 0x3F847AE140000000
  %t.242 = select i1 %t.217, float %t.216, float %t.241
  %t.243 = mul i64 %t.189, %y_n1
  %t.244 = add i64 %t.204, %y_off
  %t.246 = add i64 %t.244, %t.243
  %t.247 = shl i64 %t.246, 2
  %t.248 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.247
  %t.249 = bitcast i8 addrspace(1)* %t.248 to float addrspace(1)*
  store float %t.242, float addrspace(1)* %t.249, align 4
  %t.264 = add i64 %"items().slot.135", %t.263
  %t.174 = icmp slt i64 %t.264, %t.107
  br i1 %t.174, label %while.body.170, label %if.end.111

if.end.111:                                       ; preds = %while.body.170, %while.body.113, %while.head.169.preheader, %while.head.112.preheader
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

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @leaky_relu, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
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
