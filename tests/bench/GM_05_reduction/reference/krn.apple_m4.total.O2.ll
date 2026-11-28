; krn 0.0.1, kernel total, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: nofree norecurse nounwind
define void @total(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %0 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %0, align 8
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
  %reass.add5 = add i32 %t.26, %t.20
  %reass.mul6 = mul i32 %reass.add5, %t.12
  %t.28 = add i32 %reass.mul6, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.353 = icmp slt i64 %t.30, %x_n0
  br i1 %t.353, label %while.body.32.lr.ph, label %while.end.33

while.body.32.lr.ph:                              ; preds = %krn.entry
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %1 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %1, align 8
  %t.38 = shl i64 %out_off, 2
  %t.39 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.38
  %t.48 = bitcast i8 addrspace(1)* %t.39 to i32 addrspace(1)*
  %t.61 = mul i32 %t.4, %t.5
  %t.62 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.63 = mul i32 %t.61, %t.62
  %t.64 = zext i32 %t.63 to i64
  %t.71 = mul nuw i64 %t.17, %t.64
  br label %while.body.32

while.body.32:                                    ; preds = %while.body.32.lr.ph, %cas.done.50
  %i.slot.04 = phi i64 [ %t.30, %while.body.32.lr.ph ], [ %t.72, %cas.done.50 ]
  %t.43 = add i64 %i.slot.04, %x_off
  %t.44 = shl i64 %t.43, 2
  %t.45 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.44
  %t.46 = bitcast i8 addrspace(1)* %t.45 to float addrspace(1)*
  %t.47 = load float, float addrspace(1)* %t.46, align 4
  br label %cas.retry.49

cas.retry.49:                                     ; preds = %cas.retry.49, %while.body.32
  %t.52 = phi i32 [ 0, %while.body.32 ], [ %t.51, %cas.retry.49 ]
  %t.53 = bitcast i32 %t.52 to float
  %t.54 = fadd float %t.47, %t.53
  %t.55 = bitcast float %t.54 to i32
  %t.56 = cmpxchg i32 addrspace(1)* %t.48, i32 %t.52, i32 %t.55 monotonic monotonic, align 4
  %t.51 = extractvalue { i32, i1 } %t.56, 0
  %t.57 = extractvalue { i32, i1 } %t.56, 1
  br i1 %t.57, label %cas.done.50, label %cas.retry.49

cas.done.50:                                      ; preds = %cas.retry.49
  %t.72 = add i64 %i.slot.04, %t.71
  %t.35 = icmp slt i64 %t.72, %x_n0
  br i1 %t.35, label %while.body.32, label %while.end.33

while.end.33:                                     ; preds = %cas.done.50, %krn.entry
  ret void
}

attributes #0 = { nofree norecurse nounwind }

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @total, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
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
