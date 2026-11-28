; krn 0.0.1, kernel sum_middle, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.lane.partial = internal unnamed_addr addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal unnamed_addr addrspace(3) global [4 x i32] undef, align 16

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

define void @sum_middle(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* noalias nocapture writeonly %partial, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
krn.entry:
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %x_n2.slot to i64 addrspace(2)*
  %x_n2 = load i64, i64 addrspace(2)* %1, align 8
  %partial_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %2 = bitcast i8 addrspace(2)* %partial_n0.slot to i64 addrspace(2)*
  %partial_n0 = load i64, i64 addrspace(2)* %2, align 8
  %partial_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %3 = bitcast i8 addrspace(2)* %partial_n1.slot to i64 addrspace(2)*
  %partial_n1 = load i64, i64 addrspace(2)* %3, align 8
  %partial_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %4 = bitcast i8 addrspace(2)* %partial_n2.slot to i64 addrspace(2)*
  %partial_n2 = load i64, i64 addrspace(2)* %4, align 8
  %partial_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %5 = bitcast i8 addrspace(2)* %partial_off.slot to i64 addrspace(2)*
  %partial_off = load i64, i64 addrspace(2)* %5, align 8
  %krn.table.68.slot23 = alloca [64 x float], align 4
  %krn.table.68.valid.slot24 = alloca [64 x i1], align 1
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.3 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.4 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.5 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.6 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.7 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.10 = mul i32 %t.7, %t.5
  %reass.add = add i32 %t.10, %t.4
  %reass.mul = mul i32 %reass.add, %t.6
  %t.12 = add i32 %reass.mul, %t.3
  %t.13 = zext i32 %t.12 to i64
  %t.3626 = icmp sgt i64 %x_n1, 0
  br i1 %t.3626, label %for.body.33.lr.ph, label %krn.entry.count.body.348_crit_edge

krn.entry.count.body.348_crit_edge:               ; preds = %krn.entry
  %.pre = zext i32 %t.1 to i64
  %.pre35 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %.pre36 = zext i32 %.pre35 to i64
  %.pre37 = shl nuw nsw i64 %.pre36, 6
  br label %count.body.348

for.body.33.lr.ph:                                ; preds = %krn.entry
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %6 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %6, align 8
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %t.49 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.50 = zext i32 %t.49 to i64
  %t.51 = shl nuw nsw i64 %t.50, 6
  %t.96 = icmp ult i32 %t.12, 64
  %t.97 = select i1 %t.96, i64 %t.13, i64 0
  %t.99 = zext i32 %t.1 to i64
  %t.100 = icmp ugt i64 %x_n0, %t.99
  %t.114 = mul i64 %x_n1, %t.99
  %t.161 = and i32 %t.12, 31
  %t.162 = icmp eq i32 %t.161, 0
  %7 = lshr i32 %t.12, 3
  %t.165 = and i32 %7, 536870908
  %8 = zext i32 %t.165 to i64
  %t.166 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %8
  %t.167 = bitcast i8 addrspace(3)* %t.166 to float addrspace(3)*
  %t.261 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %8
  %t.262 = bitcast i8 addrspace(3)* %t.261 to i32 addrspace(3)*
  %9 = tail call i64 @llvm.umin.i64(i64 %t.13, i64 63)
  %t.323 = getelementptr [64 x float], [64 x float]* %krn.table.68.slot23, i64 0, i64 %9
  %t.324 = getelementptr [64 x i1], [64 x i1]* %krn.table.68.valid.slot24, i64 0, i64 %9
  br label %for.body.33

for.body.33:                                      ; preds = %for.body.33.lr.ph, %count.body.306
  %krn.count.31.slot.031 = phi i64 [ 0, %for.body.33.lr.ph ], [ %t.334, %count.body.306 ]
  %total.valid.slot.028 = phi i1 [ true, %for.body.33.lr.ph ], [ %t.328, %count.body.306 ]
  %total.slot.027 = phi float [ 0.000000e+00, %for.body.33.lr.ph ], [ %t.327, %count.body.306 ]
  %t.102 = add i64 %krn.count.31.slot.031, %t.97
  %t.103 = icmp ult i64 %t.102, %x_n1
  %t.109 = and i1 %t.100, %t.103
  %reass.add33 = add i64 %t.102, %t.114
  %reass.mul34 = mul i64 %reass.add33, %x_n2
  br label %tile.body.78

tile.body.78:                                     ; preds = %for.body.33, %lane.merged.259
  %krn.tile.axis.76.slot.025 = phi i64 [ 0, %for.body.33 ], [ %t.290, %lane.merged.259 ]
  %t.107 = add nuw nsw i64 %krn.tile.axis.76.slot.025, %t.51
  %t.108 = icmp ult i64 %t.107, %x_n2
  %t.110 = and i1 %t.109, %t.108
  br i1 %t.110, label %tile.load.111, label %tile.end.113

tile.load.111:                                    ; preds = %tile.body.78
  %t.117 = add i64 %t.107, %x_off
  %t.119 = add i64 %t.117, %reass.mul34
  %t.120 = shl i64 %t.119, 2
  %t.121 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.120
  %t.122 = bitcast i8 addrspace(1)* %t.121 to float addrspace(1)*
  %t.123 = load float, float addrspace(1)* %t.122, align 4
  br label %tile.end.113

tile.end.113:                                     ; preds = %tile.body.78, %tile.load.111
  %t.124 = phi float [ %t.123, %tile.load.111 ], [ 0.000000e+00, %tile.body.78 ]
  %t.125 = and i1 %t.96, %t.110
  %t.129 = select i1 %t.125, float %t.124, float -0.000000e+00
  %t.131 = bitcast float %t.129 to i32
  %t.133 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.131, i16 16)
  %t.134 = bitcast i32 %t.133 to float
  %t.135 = fadd float %t.129, %t.134
  %t.137 = bitcast float %t.135 to i32
  %t.139 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.137, i16 8)
  %t.140 = bitcast i32 %t.139 to float
  %t.141 = fadd float %t.135, %t.140
  %t.143 = bitcast float %t.141 to i32
  %t.145 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.143, i16 4)
  %t.146 = bitcast i32 %t.145 to float
  %t.147 = fadd float %t.141, %t.146
  %t.149 = bitcast float %t.147 to i32
  %t.151 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.149, i16 2)
  %t.152 = bitcast i32 %t.151 to float
  %t.153 = fadd float %t.147, %t.152
  %t.155 = bitcast float %t.153 to i32
  %t.157 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.155, i16 1)
  br i1 %t.162, label %lane.lead.163, label %lane.merged.164

lane.lead.163:                                    ; preds = %tile.end.113
  %t.158 = bitcast i32 %t.157 to float
  %t.159 = fadd float %t.153, %t.158
  store float %t.159, float addrspace(3)* %t.167, align 4
  br label %lane.merged.164

lane.merged.164:                                  ; preds = %lane.lead.163, %tile.end.113
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.172 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.176 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.177 = fadd float %t.172, %t.176
  %t.181 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.182 = fadd float %t.177, %t.181
  %t.186 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.187 = fadd float %t.182, %t.186
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %narrow = select i1 %t.96, i1 %t.110, i1 false
  %t.234 = zext i1 %narrow to i32
  %t.237 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.234, i16 16)
  %t.238 = add i32 %t.237, %t.234
  %t.241 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.238, i16 8)
  %t.242 = add i32 %t.238, %t.241
  %t.245 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.242, i16 4)
  %t.246 = add i32 %t.242, %t.245
  %t.249 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.246, i16 2)
  %t.250 = add i32 %t.246, %t.249
  %t.253 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.250, i16 1)
  br i1 %t.162, label %lane.lead.258, label %lane.merged.259

lane.lead.258:                                    ; preds = %lane.merged.164
  %t.254 = add i32 %t.250, %t.253
  store i32 %t.254, i32 addrspace(3)* %t.262, align 4
  br label %lane.merged.259

lane.merged.259:                                  ; preds = %lane.lead.258, %lane.merged.164
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.267 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.271 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.272 = add i32 %t.271, %t.267
  %t.276 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.277 = add i32 %t.272, %t.276
  %t.281 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.282 = sub i32 0, %t.281
  %t.283 = icmp ne i32 %t.277, %t.282
  %t.284 = select i1 %t.283, float %t.187, float 0.000000e+00
  %t.287 = getelementptr [64 x float], [64 x float]* %krn.table.68.slot23, i64 0, i64 %krn.tile.axis.76.slot.025
  store float %t.284, float* %t.287, align 4
  %t.288 = getelementptr [64 x i1], [64 x i1]* %krn.table.68.valid.slot24, i64 0, i64 %krn.tile.axis.76.slot.025
  store i1 %t.283, i1* %t.288, align 1
  %t.290 = add nuw nsw i64 %krn.tile.axis.76.slot.025, 1
  %t.81 = icmp ult i64 %krn.tile.axis.76.slot.025, 63
  br i1 %t.81, label %tile.body.78, label %count.body.306

count.body.306:                                   ; preds = %lane.merged.259
  %t.325 = load float, float* %t.323, align 4
  %t.326 = load i1, i1* %t.324, align 1
  %t.327 = fadd float %total.slot.027, %t.325
  %t.328 = and i1 %total.valid.slot.028, %t.326
  %t.334 = add i64 %krn.count.31.slot.031, 64
  %t.36 = icmp sgt i64 %x_n1, %t.334
  br i1 %t.36, label %for.body.33, label %count.body.348

count.body.348:                                   ; preds = %count.body.306, %krn.entry.count.body.348_crit_edge
  %t.370.pre-phi = phi i64 [ %.pre37, %krn.entry.count.body.348_crit_edge ], [ %t.51, %count.body.306 ]
  %t.364.pre-phi = phi i64 [ %.pre, %krn.entry.count.body.348_crit_edge ], [ %t.99, %count.body.306 ]
  %total.slot.0.lcssa = phi float [ 0.000000e+00, %krn.entry.count.body.348_crit_edge ], [ %t.327, %count.body.306 ]
  %total.valid.slot.0.lcssa = phi i1 [ true, %krn.entry.count.body.348_crit_edge ], [ %t.328, %count.body.306 ]
  %t.355 = icmp ult i32 %t.12, 64
  %t.356 = select i1 %t.355, i64 %t.13, i64 63
  %t.365 = icmp ugt i64 %partial_n0, %t.364.pre-phi
  %t.367 = icmp ne i64 %partial_n1, 0
  %t.371 = add nuw nsw i64 %t.356, %t.370.pre-phi
  %t.372 = icmp ult i64 %t.371, %partial_n2
  %t.373 = and i1 %t.355, %total.valid.slot.0.lcssa
  %t.374 = and i1 %t.365, %t.373
  %t.375 = and i1 %t.367, %t.374
  %t.376 = and i1 %t.372, %t.375
  br i1 %t.376, label %guard.taken.377, label %count.end.349

guard.taken.377:                                  ; preds = %count.body.348
  %partial_s0 = mul i64 %partial_n1, %t.364.pre-phi
  %t.379 = mul i64 %partial_s0, %partial_n2
  %t.380 = add i64 %partial_off, %t.371
  %t.384 = add i64 %t.380, %t.379
  %t.385 = shl i64 %t.384, 2
  %t.386 = getelementptr i8, i8 addrspace(1)* %partial, i64 %t.385
  %t.387 = bitcast i8 addrspace(1)* %t.386 to float addrspace(1)*
  store float %total.slot.0.lcssa, float addrspace(1)* %t.387, align 4
  br label %count.end.349

count.end.349:                                    ; preds = %guard.taken.377, %count.body.348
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

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_middle, !1, !2}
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
