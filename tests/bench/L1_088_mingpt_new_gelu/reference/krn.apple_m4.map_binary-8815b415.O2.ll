; krn 0.0.1, kernel map_binary-8815b415, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree norecurse nosync nounwind
define void @map_binary(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* nocapture readonly %y, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %0 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %0, align 8
  %y_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %1 = bitcast i8 addrspace(2)* %y_off.slot to i64 addrspace(2)*
  %y_off = load i64, i64 addrspace(2)* %1, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %2, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %3 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %3, align 8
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
  %reass.add7 = add i32 %t.26, %t.20
  %reass.mul8 = mul i32 %reass.add7, %t.12
  %t.28 = add i32 %reass.mul8, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.355 = icmp slt i64 %t.30, %out_n0
  br i1 %t.355, label %while.body.32.lr.ph, label %while.end.33

while.body.32.lr.ph:                              ; preds = %krn.entry
  %t.62 = mul i32 %t.4, %t.5
  %t.63 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.64 = mul i32 %t.62, %t.63
  %t.65 = zext i32 %t.64 to i64
  %t.72 = mul nuw i64 %t.17, %t.65
  br label %while.body.32

while.body.32:                                    ; preds = %while.body.32.lr.ph, %while.body.32
  %i.slot.06 = phi i64 [ %t.30, %while.body.32.lr.ph ], [ %t.73, %while.body.32 ]
  %t.38 = add i64 %i.slot.06, %x_off
  %t.39 = shl i64 %t.38, 2
  %t.40 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.39
  %t.41 = bitcast i8 addrspace(1)* %t.40 to float addrspace(1)*
  %t.42 = load float, float addrspace(1)* %t.41, align 4
  %t.45 = add i64 %i.slot.06, %y_off
  %t.46 = shl i64 %t.45, 2
  %t.47 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.46
  %t.48 = bitcast i8 addrspace(1)* %t.47 to float addrspace(1)*
  %t.49 = load float, float addrspace(1)* %t.48, align 4
  %t.53 = fadd float %t.42, %t.49
  %t.55 = add i64 %i.slot.06, %out_off
  %t.56 = shl i64 %t.55, 2
  %t.57 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.56
  %t.58 = bitcast i8 addrspace(1)* %t.57 to float addrspace(1)*
  store float %t.53, float addrspace(1)* %t.58, align 4
  %t.73 = add i64 %i.slot.06, %t.72
  %t.35 = icmp slt i64 %t.73, %out_n0
  br i1 %t.35, label %while.body.32, label %while.end.33

while.end.33:                                     ; preds = %while.body.32, %krn.entry
  ret void
}

attributes #0 = { argmemonly nofree norecurse nosync nounwind }

!air.kernel = !{!0}
!air.version = !{!11}
!air.language_version = !{!12}
!air.compile_options = !{!13, !14, !15}
!llvm.module.flags = !{!16, !17, !18, !19, !20, !21, !22}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @map_binary, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 72, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!8 = !{i32 5, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroups_per_grid"}
!9 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!10 = !{i32 7, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!11 = !{i32 2, i32 9, i32 0}
!12 = !{!"Metal", i32 4, i32 1, i32 0}
!13 = !{!"air.compile.denorms_disable"}
!14 = !{!"air.compile.fast_math_disable"}
!15 = !{!"air.compile.framebuffer_fetch_disable"}
!16 = !{i32 1, !"wchar_size", i32 4}
!17 = !{i32 7, !"air.max_device_buffers", i32 31}
!18 = !{i32 7, !"air.max_constant_buffers", i32 31}
!19 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!20 = !{i32 7, !"air.max_textures", i32 128}
!21 = !{i32 7, !"air.max_read_write_textures", i32 8}
!22 = !{i32 7, !"air.max_samplers", i32 16}
