; krn 0.0.1, kernel cumsum_middle, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

; Function Attrs: argmemonly nofree nosync nounwind
define void @cumsum_middle(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr #0 {
krn.entry:
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %x_n2.slot to i64 addrspace(2)*
  %x_n2 = load i64, i64 addrspace(2)* %1, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %2 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %2, align 8
  %out_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %3 = bitcast i8 addrspace(2)* %out_n2.slot to i64 addrspace(2)*
  %out_n2 = load i64, i64 addrspace(2)* %3, align 8
  %t.3612 = icmp sgt i64 %x_n1, 0
  br i1 %t.3612, label %for.body.33.lr.ph, label %for.end.34

for.body.33.lr.ph:                                ; preds = %krn.entry
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.4 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.6 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.5 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.7 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.10 = mul i32 %t.7, %t.5
  %reass.add = add i32 %t.10, %t.4
  %reass.mul = mul i32 %reass.add, %t.6
  %t.12 = add i32 %reass.mul, %t.3
  %t.13 = zext i32 %t.12 to i64
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %4 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %4, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %5 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %5, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %6 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %6, align 8
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %t.49 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.50 = zext i32 %t.49 to i64
  %t.51 = shl nuw nsw i64 %t.50, 6
  %7 = tail call i64 @llvm.umin.i64(i64 %t.13, i64 63)
  %t.95 = zext i32 %t.1 to i64
  %t.96 = icmp ugt i64 %x_n0, %t.95
  %t.103 = or i64 %7, %t.51
  %t.104 = icmp ult i64 %t.103, %x_n2
  %t.110 = mul i64 %x_n1, %t.95
  %t.147 = icmp ult i32 %t.12, 64
  %t.148 = select i1 %t.147, i64 %t.13, i64 63
  %t.157 = icmp ugt i64 %out_n0, %t.95
  %t.164 = add nuw nsw i64 %t.148, %t.51
  %t.165 = icmp ult i64 %t.164, %out_n2
  %t.172 = mul i64 %out_n1, %t.95
  %t.106 = and i1 %t.104, %t.96
  %t.113 = add i64 %x_off, %t.103
  %t.175 = add i64 %out_off, %t.164
  %t.166 = and i1 %t.147, %t.106
  %t.167 = and i1 %t.157, %t.166
  br label %for.body.33

for.body.33:                                      ; preds = %for.body.33.lr.ph, %count.end.141
  %krn.count.31.slot.018 = phi i64 [ 0, %for.body.33.lr.ph ], [ %t.184, %count.end.141 ]
  %carry.slot.013 = phi float [ 0.000000e+00, %for.body.33.lr.ph ], [ %t.121, %count.end.141 ]
  br i1 %t.106, label %tile.load.107, label %tile.end.109

tile.load.107:                                    ; preds = %for.body.33
  %reass.add20 = add i64 %krn.count.31.slot.018, %t.110
  %reass.mul21 = mul i64 %reass.add20, %x_n2
  %t.115 = add i64 %t.113, %reass.mul21
  %t.116 = shl i64 %t.115, 2
  %t.117 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.116
  %t.118 = bitcast i8 addrspace(1)* %t.117 to float addrspace(1)*
  %t.119 = load float, float addrspace(1)* %t.118, align 4
  br label %tile.end.109

tile.end.109:                                     ; preds = %for.body.33, %tile.load.107
  %t.120 = phi float [ %t.119, %tile.load.107 ], [ 0.000000e+00, %for.body.33 ]
  %t.121 = fadd float %carry.slot.013, %t.120
  %t.160 = icmp ult i64 %krn.count.31.slot.018, %out_n1
  %t.168 = and i1 %t.160, %t.167
  %t.169 = and i1 %t.165, %t.168
  br i1 %t.169, label %guard.taken.170, label %count.end.141

guard.taken.170:                                  ; preds = %tile.end.109
  %reass.add22 = add i64 %krn.count.31.slot.018, %t.172
  %reass.mul23 = mul i64 %reass.add22, %out_n2
  %t.177 = add i64 %t.175, %reass.mul23
  %t.178 = shl i64 %t.177, 2
  %t.179 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.178
  %t.180 = bitcast i8 addrspace(1)* %t.179 to float addrspace(1)*
  store float %t.121, float addrspace(1)* %t.180, align 4
  br label %count.end.141

count.end.141:                                    ; preds = %guard.taken.170, %tile.end.109
  %t.184 = add nuw nsw i64 %krn.count.31.slot.018, 1
  %t.36 = icmp sgt i64 %x_n1, %t.184
  br i1 %t.36, label %for.body.33, label %for.end.34

for.end.34:                                       ; preds = %count.end.141, %krn.entry
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #1

attributes #0 = { argmemonly nofree nosync nounwind }
attributes #1 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!llvm.module.flags = !{!14, !15, !16, !17, !18, !19, !20}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @cumsum_middle, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 112, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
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
