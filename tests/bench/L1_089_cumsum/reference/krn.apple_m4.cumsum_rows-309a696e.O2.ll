; krn 0.0.1, kernel cumsum_rows-309a696e, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree norecurse nosync nounwind
define void @cumsum_rows(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %1 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %1, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %2, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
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
  %reass.add13 = add i32 %t.26, %t.20
  %reass.mul14 = mul i32 %reass.add13, %t.12
  %t.28 = add i32 %reass.mul14, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.3510 = icmp slt i64 %t.30, %x_n0
  br i1 %t.3510, label %for.head.38.preheader.lr.ph, label %while.end.33

for.head.38.preheader.lr.ph:                      ; preds = %krn.entry
  %t.427 = icmp sgt i64 %x_n1, 0
  %t.71 = mul i32 %t.4, %t.5
  %t.72 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.73 = mul i32 %t.71, %t.72
  %t.74 = zext i32 %t.73 to i64
  %t.81 = mul nuw i64 %t.17, %t.74
  br label %for.head.38.preheader

for.head.38.preheader:                            ; preds = %for.head.38.preheader.lr.ph, %for.end.40
  %r.slot.011 = phi i64 [ %t.30, %for.head.38.preheader.lr.ph ], [ %t.82, %for.end.40 ]
  br i1 %t.427, label %for.body.39.lr.ph, label %for.end.40

for.body.39.lr.ph:                                ; preds = %for.head.38.preheader
  %t.47 = mul i64 %r.slot.011, %x_n1
  %t.48 = add i64 %t.47, %x_off
  %t.59 = mul i64 %r.slot.011, %out_n1
  %t.60 = add i64 %t.59, %out_off
  br label %for.body.39

for.body.39:                                      ; preds = %for.body.39.lr.ph, %for.body.39
  %krn.count.36.slot.09 = phi i64 [ 0, %for.body.39.lr.ph ], [ %t.67, %for.body.39 ]
  %total.slot.08 = phi float [ 0.000000e+00, %for.body.39.lr.ph ], [ %t.55, %for.body.39 ]
  %t.50 = add i64 %t.48, %krn.count.36.slot.09
  %t.51 = shl i64 %t.50, 2
  %t.52 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.51
  %t.53 = bitcast i8 addrspace(1)* %t.52 to float addrspace(1)*
  %t.54 = load float, float addrspace(1)* %t.53, align 4
  %t.55 = fadd float %total.slot.08, %t.54
  %t.62 = add i64 %t.60, %krn.count.36.slot.09
  %t.63 = shl i64 %t.62, 2
  %t.64 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.63
  %t.65 = bitcast i8 addrspace(1)* %t.64 to float addrspace(1)*
  store float %t.55, float addrspace(1)* %t.65, align 4
  %t.67 = add nuw nsw i64 %krn.count.36.slot.09, 1
  %t.42 = icmp slt i64 %t.67, %x_n1
  br i1 %t.42, label %for.body.39, label %for.end.40

for.end.40:                                       ; preds = %for.body.39, %for.head.38.preheader
  %t.82 = add i64 %r.slot.011, %t.81
  %t.35 = icmp slt i64 %t.82, %x_n0
  br i1 %t.35, label %for.head.38.preheader, label %while.end.33

while.end.33:                                     ; preds = %for.end.40, %krn.entry
  ret void
}

attributes #0 = { argmemonly nofree norecurse nosync nounwind }

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_rows, !1, !2}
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
