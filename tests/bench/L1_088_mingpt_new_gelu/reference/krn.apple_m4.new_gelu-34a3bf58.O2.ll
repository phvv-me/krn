; krn 0.0.1, kernel new_gelu-34a3bf58, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

declare float @air.tanh.f32(float) local_unnamed_addr

define void @new_gelu(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %y, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 32
  %1 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %1, align 8
  %y_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 40
  %2 = bitcast i8 addrspace(2)* %y_n0.slot to i64 addrspace(2)*
  %y_n0 = load i64, i64 addrspace(2)* %2, align 8
  %y_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %3 = bitcast i8 addrspace(2)* %y_n1.slot to i64 addrspace(2)*
  %y_n1 = load i64, i64 addrspace(2)* %3, align 8
  %y_s0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %4 = bitcast i8 addrspace(2)* %y_s0.slot to i64 addrspace(2)*
  %y_s0 = load i64, i64 addrspace(2)* %4, align 8
  %y_s1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %5 = bitcast i8 addrspace(2)* %y_s1.slot to i64 addrspace(2)*
  %y_s1 = load i64, i64 addrspace(2)* %5, align 8
  %y_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %6 = bitcast i8 addrspace(2)* %y_off.slot to i64 addrspace(2)*
  %y_off = load i64, i64 addrspace(2)* %6, align 8
  %v.slot9 = alloca [32 x float], align 4
  %v.valid.slot10 = alloca [32 x i1], align 1
  %t.615 = icmp sgt i64 %x_n1, 0
  br i1 %t.615, label %for.body.3.lr.ph, label %for.end.4

for.body.3.lr.ph:                                 ; preds = %krn.entry
  %t.8 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.9 = zext i32 %t.8 to i64
  %t.10 = shl nuw nsw i64 %t.9, 2
  %t.24 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.25 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.26 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.27 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.28 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.31 = mul i32 %t.28, %t.26
  %reass.add = add i32 %t.31, %t.25
  %reass.mul = mul i32 %reass.add, %t.27
  %t.33 = add i32 %reass.mul, %t.24
  %t.34 = zext i32 %t.33 to i64
  br label %for.body.3

for.body.3:                                       ; preds = %for.body.3.lr.ph, %count.end.87
  %krn.count.1.slot.016 = phi i64 [ 0, %for.body.3.lr.ph ], [ %t.153, %count.end.87 ]
  br label %count.body.37

count.body.37:                                    ; preds = %for.body.3, %tile.end.59
  %krn.count.35.slot.013 = phi i64 [ 0, %for.body.3 ], [ %t.72, %tile.end.59 ]
  %t.42 = shl nuw nsw i64 %krn.count.35.slot.013, 7
  %t.43 = add nuw nsw i64 %t.42, %t.34
  %7 = tail call i64 @llvm.umin.i64(i64 %t.43, i64 4095)
  %t.46 = and i64 %7, 1023
  %t.4712 = lshr i64 %7, 10
  %t.51 = or i64 %t.4712, %t.10
  %t.52 = icmp ult i64 %t.51, %x_n0
  %t.54 = or i64 %t.46, %krn.count.1.slot.016
  %t.55 = icmp ult i64 %t.54, %x_n1
  %t.56 = and i1 %t.52, %t.55
  br i1 %t.56, label %tile.load.57, label %tile.end.59

tile.load.57:                                     ; preds = %count.body.37
  %t.60 = mul i64 %t.51, %x_n1
  %t.61 = add i64 %t.54, %x_off
  %t.63 = add i64 %t.61, %t.60
  %t.64 = shl i64 %t.63, 2
  %t.65 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.64
  %t.66 = bitcast i8 addrspace(1)* %t.65 to float addrspace(1)*
  %t.67 = load float, float addrspace(1)* %t.66, align 4
  br label %tile.end.59

tile.end.59:                                      ; preds = %count.body.37, %tile.load.57
  %t.68 = phi float [ %t.67, %tile.load.57 ], [ 0.000000e+00, %count.body.37 ]
  %t.69 = getelementptr [32 x float], [32 x float]* %v.slot9, i64 0, i64 %krn.count.35.slot.013
  store float %t.68, float* %t.69, align 4
  %t.70 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot10, i64 0, i64 %krn.count.35.slot.013
  store i1 %t.56, i1* %t.70, align 1
  %t.72 = add nuw nsw i64 %krn.count.35.slot.013, 1
  %t.40 = icmp ult i64 %krn.count.35.slot.013, 31
  br i1 %t.40, label %count.body.37, label %count.body.86

count.body.86:                                    ; preds = %tile.end.59, %guard.skip.142
  %krn.count.84.slot.014 = phi i64 [ %t.151, %guard.skip.142 ], [ 0, %tile.end.59 ]
  %t.91 = shl nuw nsw i64 %krn.count.84.slot.014, 7
  %t.92 = add nuw nsw i64 %t.91, %t.34
  %t.93 = icmp ult i64 %t.92, 4096
  %t.94 = select i1 %t.93, i64 %t.92, i64 4095
  %t.95 = and i64 %t.94, 1023
  %t.9611 = lshr i64 %t.94, 10
  %t.97 = getelementptr [32 x float], [32 x float]* %v.slot9, i64 0, i64 %krn.count.84.slot.014
  %t.98 = getelementptr [32 x i1], [32 x i1]* %v.valid.slot10, i64 0, i64 %krn.count.84.slot.014
  %t.99 = load float, float* %t.97, align 4
  %t.100 = load i1, i1* %t.98, align 1
  %t.110 = fmul float %t.99, 0x3FA6E4E260000000
  %t.115 = fmul float %t.99, %t.110
  %t.121 = fmul float %t.99, %t.115
  %t.123 = fadd float %t.99, %t.121
  %t.125 = fmul float %t.123, 0x3FE9884540000000
  %t.126 = tail call float @air.tanh.f32(float %t.125)
  %t.133 = add nuw nsw i64 %t.9611, %t.10
  %t.134 = icmp ult i64 %t.133, %y_n0
  %t.136 = or i64 %t.95, %krn.count.1.slot.016
  %t.137 = icmp ult i64 %t.136, %y_n1
  %t.138 = and i1 %t.100, %t.93
  %t.139 = and i1 %t.138, %t.134
  %t.140 = and i1 %t.137, %t.139
  br i1 %t.140, label %guard.taken.141, label %guard.skip.142

guard.taken.141:                                  ; preds = %count.body.86
  %t.101 = fmul float %t.99, 5.000000e-01
  %t.127 = fadd float %t.126, 1.000000e+00
  %t.128 = fmul float %t.101, %t.127
  %t.143 = mul i64 %t.133, %y_s0
  %t.144 = add i64 %t.143, %y_off
  %t.145 = mul i64 %t.136, %y_s1
  %t.146 = add i64 %t.144, %t.145
  %t.147 = shl i64 %t.146, 2
  %t.148 = getelementptr i8, i8 addrspace(1)* %y, i64 %t.147
  %t.149 = bitcast i8 addrspace(1)* %t.148 to float addrspace(1)*
  store float %t.128, float addrspace(1)* %t.149, align 4
  br label %guard.skip.142

guard.skip.142:                                   ; preds = %guard.taken.141, %count.body.86
  %t.151 = add nuw nsw i64 %krn.count.84.slot.014, 1
  %t.89 = icmp ult i64 %krn.count.84.slot.014, 31
  br i1 %t.89, label %count.body.86, label %count.end.87

count.end.87:                                     ; preds = %guard.skip.142
  %t.153 = add i64 %krn.count.1.slot.016, 1024
  %t.6 = icmp slt i64 %t.153, %x_n1
  br i1 %t.6, label %for.body.3, label %for.end.4

for.end.4:                                        ; preds = %count.end.87, %krn.entry
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #0

attributes #0 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!llvm.module.flags = !{!14, !15, !16, !17, !18, !19, !20}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @new_gelu, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!6 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!7 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!8 = !{i32 5, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
!9 = !{i32 2, i32 9, i32 0}
!10 = !{!"Metal", i32 4, i32 1, i32 0}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_disable"}
!13 = !{!"air.compile.framebuffer_fetch_disable"}
!14 = !{i32 1, !"wchar_size", i32 4}
!15 = !{i32 7, !"air.max_device_buffers", i32 31}
!16 = !{i32 7, !"air.max_constant_buffers", i32 31}
!17 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!18 = !{i32 7, !"air.max_textures", i32 128}
!19 = !{i32 7, !"air.max_read_write_textures", i32 8}
!20 = !{i32 7, !"air.max_samplers", i32 16}
