; krn 0.0.1, kernel relu, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree nosync nounwind
define void @relu(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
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
  %reass.add31 = add i32 %t.26, %t.20
  %reass.mul32 = mul i32 %reass.add31, %t.12
  %t.28 = add i32 %reass.mul32, %t.19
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
  br i1 %t.49, label %while.head.112.preheader, label %while.head.147.preheader

while.head.147.preheader:                         ; preds = %krn.entry
  %t.15226 = icmp slt i64 %t.30, %t.107
  br i1 %t.15226, label %while.body.148.lr.ph, label %if.end.111

while.body.148.lr.ph:                             ; preds = %while.head.147.preheader
  %t.154 = icmp eq i64 %x_n1, 0
  %t.156 = icmp eq i64 %x_n1, -1
  %t.209 = mul i32 %t.4, %t.5
  %t.211 = mul i32 %t.209, %t.34
  %t.212 = zext i32 %t.211 to i64
  %t.219 = mul nuw i64 %t.17, %t.212
  br label %while.body.148

while.head.112.preheader:                         ; preds = %krn.entry
  %t.11728 = icmp slt i64 %t.85, %t.107
  br i1 %t.11728, label %while.body.113.lr.ph, label %if.end.111

while.body.113.lr.ph:                             ; preds = %while.head.112.preheader
  %t.138 = mul i64 %y_n1, %t.51
  %t.121 = sub i64 %t.138, %t.75
  %t.139 = add i64 %t.121, %y_off
  br label %while.body.113

while.body.113:                                   ; preds = %while.body.113.lr.ph, %while.body.113
  %"items().slot.029" = phi i64 [ %t.85, %while.body.113.lr.ph ], [ %t.146, %while.body.113 ]
  %t.127 = add i64 %"items().slot.029", %x_off
  %t.128 = shl i64 %t.127, 2
  %t.129 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.128
  %t.130 = bitcast i8 addrspace(1)* %t.129 to float addrspace(1)*
  %t.131 = load float, float addrspace(1)* %t.130, align 4
  %t.135 = fcmp olt float %t.131, 0.000000e+00
  %t.137 = select i1 %t.135, float 0.000000e+00, float %t.131
  %t.141 = add i64 %t.139, %"items().slot.029"
  %t.142 = shl i64 %t.141, 2
  %t.143 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.142
  %t.144 = bitcast i8 addrspace(1)* %t.143 to float addrspace(1)*
  store float %t.137, float addrspace(1)* %t.144, align 4
  %t.146 = add nsw i64 %"items().slot.029", 1
  %t.117 = icmp slt i64 %t.146, %t.107
  br i1 %t.117, label %while.body.113, label %if.end.111

while.body.148:                                   ; preds = %while.body.148.lr.ph, %while.body.148
  %"items().slot.127" = phi i64 [ %t.30, %while.body.148.lr.ph ], [ %t.220, %while.body.148 ]
  %t.155 = icmp eq i64 %"items().slot.127", -9223372036854775808
  %t.157 = and i1 %t.156, %t.155
  %t.158 = or i1 %t.154, %t.157
  %t.159 = select i1 %t.158, i64 1, i64 %x_n1
  %t.160 = sdiv i64 %"items().slot.127", %t.159
  %t.161 = srem i64 %"items().slot.127", %t.159
  %t.162 = xor i64 %t.159, %t.161
  %t.163 = icmp ne i64 %t.161, 0
  %t.164 = icmp slt i64 %t.162, 0
  %t.165 = and i1 %t.163, %t.164
  %t.166 = sext i1 %t.165 to i64
  %t.167 = add i64 %t.160, %t.166
  %t.181 = select i1 %t.165, i64 %t.159, i64 0
  %t.182 = add i64 %t.181, %t.161
  %t.185 = mul i64 %t.167, %x_n1
  %t.186 = add i64 %t.182, %x_off
  %t.188 = add i64 %t.186, %t.185
  %t.189 = shl i64 %t.188, 2
  %t.190 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.189
  %t.191 = bitcast i8 addrspace(1)* %t.190 to float addrspace(1)*
  %t.192 = load float, float addrspace(1)* %t.191, align 4
  %t.196 = fcmp olt float %t.192, 0.000000e+00
  %t.198 = select i1 %t.196, float 0.000000e+00, float %t.192
  %t.199 = mul i64 %t.167, %y_n1
  %t.200 = add i64 %t.182, %y_off
  %t.202 = add i64 %t.200, %t.199
  %t.203 = shl i64 %t.202, 2
  %t.204 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.203
  %t.205 = bitcast i8 addrspace(1)* %t.204 to float addrspace(1)*
  store float %t.198, float addrspace(1)* %t.205, align 4
  %t.220 = add i64 %"items().slot.127", %t.219
  %t.152 = icmp slt i64 %t.220, %t.107
  br i1 %t.152, label %while.body.148, label %if.end.111

if.end.111:                                       ; preds = %while.body.148, %while.body.113, %while.head.147.preheader, %while.head.112.preheader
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

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @relu, !1, !2}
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
