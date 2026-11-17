; krn 0.0.1, kernel log_softmax_rows, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

declare float @air.exp.f32(float) local_unnamed_addr

declare float @air.log.f32(float) local_unnamed_addr

define void @log_softmax_rows(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.threadgroups_per_grid, <3 x i32> %krn.threads_per_threadgroup, <3 x i32> %krn.thread_position_in_threadgroup) local_unnamed_addr {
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
  %reass.add23 = add i32 %t.26, %t.20
  %reass.mul24 = mul i32 %reass.add23, %t.12
  %t.28 = add i32 %reass.mul24, %t.19
  %t.29 = zext i32 %t.28 to i64
  %t.30 = add nuw i64 %t.18, %t.29
  %t.3520 = icmp slt i64 %t.30, %x_n0
  br i1 %t.3520, label %while.body.32.lr.ph, label %while.end.33

while.body.32.lr.ph:                              ; preds = %krn.entry
  %t.5113 = icmp sgt i64 %x_n1, 0
  %t.128 = mul i32 %t.4, %t.5
  %t.129 = extractelement <3 x i32> %krn.threadgroups_per_grid, i64 2
  %t.130 = mul i32 %t.128, %t.129
  %t.131 = zext i32 %t.130 to i64
  %t.138 = mul nuw i64 %t.17, %t.131
  br label %while.body.32

while.body.32:                                    ; preds = %while.body.32.lr.ph, %for.end.95
  %r.slot.021 = phi i64 [ %t.30, %while.body.32.lr.ph ], [ %t.139, %for.end.95 ]
  %t.37 = mul i64 %r.slot.021, %x_n1
  %t.38 = add i64 %t.37, %x_off
  %t.41 = shl i64 %t.38, 2
  %t.42 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.41
  %t.43 = bitcast i8 addrspace(1)* %t.42 to float addrspace(1)*
  %t.44 = load float, float addrspace(1)* %t.43, align 4
  br i1 %t.5113, label %for.body.48, label %for.head.93.preheader

for.head.93.preheader:                            ; preds = %for.body.48, %while.body.32
  %total.slot.0.lcssa = phi float [ 0.000000e+00, %while.body.32 ], [ %t.87, %for.body.48 ]
  %peak.slot.0.lcssa = phi float [ %t.44, %while.body.32 ], [ %t.67, %for.body.48 ]
  br i1 %t.5113, label %for.body.94.lr.ph, label %for.end.95

for.body.94.lr.ph:                                ; preds = %for.head.93.preheader
  %t.116 = mul i64 %r.slot.021, %y_n1
  %t.117 = add i64 %t.116, %y_off
  br label %for.body.94

for.body.48:                                      ; preds = %while.body.32, %for.body.48
  %peak.slot.016 = phi float [ %t.67, %for.body.48 ], [ %t.44, %while.body.32 ]
  %total.slot.015 = phi float [ %t.87, %for.body.48 ], [ 0.000000e+00, %while.body.32 ]
  %krn.count.45.slot.014 = phi i64 [ %t.90, %for.body.48 ], [ 0, %while.body.32 ]
  %t.59 = add i64 %krn.count.45.slot.014, %t.38
  %t.60 = shl i64 %t.59, 2
  %t.61 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.60
  %t.62 = bitcast i8 addrspace(1)* %t.61 to float addrspace(1)*
  %t.63 = load float, float addrspace(1)* %t.62, align 4
  %t.64 = fcmp ogt float %peak.slot.016, %t.63
  %t.65 = fcmp uno float %peak.slot.016, 0.000000e+00
  %t.66 = or i1 %t.65, %t.64
  %t.67 = select i1 %t.66, float %peak.slot.016, float %t.63
  %t.71 = fsub float %peak.slot.016, %t.67
  %t.72 = tail call float @air.exp.f32(float %t.71)
  %t.73 = fmul float %total.slot.015, %t.72
  %t.83 = load float, float addrspace(1)* %t.62, align 4
  %t.85 = fsub float %t.83, %t.67
  %t.86 = tail call float @air.exp.f32(float %t.85)
  %t.87 = fadd float %t.73, %t.86
  %t.90 = add nuw nsw i64 %krn.count.45.slot.014, 1
  %t.51 = icmp slt i64 %t.90, %x_n1
  br i1 %t.51, label %for.body.48, label %for.head.93.preheader

for.body.94:                                      ; preds = %for.body.94.lr.ph, %for.body.94
  %krn.count.91.slot.019 = phi i64 [ 0, %for.body.94.lr.ph ], [ %t.124, %for.body.94 ]
  %t.106 = add i64 %krn.count.91.slot.019, %t.38
  %t.107 = shl i64 %t.106, 2
  %t.108 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.107
  %t.109 = bitcast i8 addrspace(1)* %t.108 to float addrspace(1)*
  %t.110 = load float, float addrspace(1)* %t.109, align 4
  %t.112 = fsub float %t.110, %peak.slot.0.lcssa
  %t.114 = tail call float @air.log.f32(float %total.slot.0.lcssa)
  %t.115 = fsub float %t.112, %t.114
  %t.119 = add i64 %t.117, %krn.count.91.slot.019
  %t.120 = shl i64 %t.119, 2
  %t.121 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.120
  %t.122 = bitcast i8 addrspace(1)* %t.121 to float addrspace(1)*
  store float %t.115, float addrspace(1)* %t.122, align 4
  %t.124 = add nuw nsw i64 %krn.count.91.slot.019, 1
  %t.97 = icmp slt i64 %t.124, %x_n1
  br i1 %t.97, label %for.body.94, label %for.end.95

for.end.95:                                       ; preds = %for.body.94, %for.head.93.preheader
  %t.139 = add i64 %r.slot.021, %t.138
  %t.35 = icmp slt i64 %t.139, %x_n0
  br i1 %t.35, label %while.body.32, label %while.end.33

while.end.33:                                     ; preds = %for.end.95, %krn.entry
  ret void
}

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>, <3 x i32>)* @log_softmax_rows, !1, !2}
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
