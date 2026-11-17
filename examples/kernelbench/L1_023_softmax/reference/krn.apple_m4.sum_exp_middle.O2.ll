; krn 0.0.1, kernel sum_exp_middle, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.lane.partial = internal unnamed_addr addrspace(3) global [4 x float] undef, align 16
@krn.lane.count = internal unnamed_addr addrspace(3) global [4 x i32] undef, align 16

declare float @air.exp.f32(float) local_unnamed_addr

declare i32 @air.simd_shuffle_xor.i32(i32, i16) local_unnamed_addr

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

define void @sum_exp_middle(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* nocapture readonly %peak, i8 addrspace(1)* noalias nocapture writeonly %total, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
krn.entry:
  %x_n0.base = bitcast i8 addrspace(2)* %krn.block to i64 addrspace(2)*
  %x_n0 = load i64, i64 addrspace(2)* %x_n0.base, align 8
  %x_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 8
  %0 = bitcast i8 addrspace(2)* %x_n1.slot to i64 addrspace(2)*
  %x_n1 = load i64, i64 addrspace(2)* %0, align 8
  %x_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 16
  %1 = bitcast i8 addrspace(2)* %x_n2.slot to i64 addrspace(2)*
  %x_n2 = load i64, i64 addrspace(2)* %1, align 8
  %x_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 48
  %2 = bitcast i8 addrspace(2)* %x_off.slot to i64 addrspace(2)*
  %x_off = load i64, i64 addrspace(2)* %2, align 8
  %peak_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 56
  %3 = bitcast i8 addrspace(2)* %peak_n0.slot to i64 addrspace(2)*
  %peak_n0 = load i64, i64 addrspace(2)* %3, align 8
  %peak_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 64
  %4 = bitcast i8 addrspace(2)* %peak_n1.slot to i64 addrspace(2)*
  %peak_n1 = load i64, i64 addrspace(2)* %4, align 8
  %peak_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 72
  %5 = bitcast i8 addrspace(2)* %peak_n2.slot to i64 addrspace(2)*
  %peak_n2 = load i64, i64 addrspace(2)* %5, align 8
  %peak_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %6 = bitcast i8 addrspace(2)* %peak_off.slot to i64 addrspace(2)*
  %peak_off = load i64, i64 addrspace(2)* %6, align 8
  %total_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 112
  %7 = bitcast i8 addrspace(2)* %total_n0.slot to i64 addrspace(2)*
  %total_n0 = load i64, i64 addrspace(2)* %7, align 8
  %total_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 120
  %8 = bitcast i8 addrspace(2)* %total_n1.slot to i64 addrspace(2)*
  %total_n1 = load i64, i64 addrspace(2)* %8, align 8
  %total_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 128
  %9 = bitcast i8 addrspace(2)* %total_n2.slot to i64 addrspace(2)*
  %total_n2 = load i64, i64 addrspace(2)* %9, align 8
  %total_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 160
  %10 = bitcast i8 addrspace(2)* %total_off.slot to i64 addrspace(2)*
  %total_off = load i64, i64 addrspace(2)* %10, align 8
  %top.slot28 = alloca [64 x float], align 4
  %top.valid.slot29 = alloca [64 x i1], align 1
  %krn.table.145.slot30 = alloca [64 x float], align 4
  %krn.table.145.valid.slot31 = alloca [64 x i1], align 1
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.9 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.10 = zext i32 %t.9 to i64
  %t.11 = shl nuw nsw i64 %t.10, 6
  %t.35 = zext i32 %t.1 to i64
  %t.36 = icmp ugt i64 %peak_n0, %t.35
  %t.38 = icmp ne i64 %peak_n1, 0
  %t.44 = and i1 %t.36, %t.38
  %peak_s0 = mul i64 %peak_n1, %t.35
  %t.49 = mul i64 %peak_s0, %peak_n2
  %t.50 = add i64 %t.49, %peak_off
  br label %tile.body.27

tile.body.27:                                     ; preds = %krn.entry, %tile.end.48
  %krn.tile.axis.25.slot.032 = phi i64 [ 0, %krn.entry ], [ %t.63, %tile.end.48 ]
  %t.42 = add nuw nsw i64 %krn.tile.axis.25.slot.032, %t.11
  %t.43 = icmp ult i64 %t.42, %peak_n2
  %t.45 = and i1 %t.44, %t.43
  br i1 %t.45, label %tile.load.46, label %tile.end.48

tile.load.46:                                     ; preds = %tile.body.27
  %t.54 = add i64 %t.50, %t.42
  %t.55 = shl i64 %t.54, 2
  %t.56 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.55
  %t.57 = bitcast i8 addrspace(1)* %t.56 to float addrspace(1)*
  %t.58 = load float, float addrspace(1)* %t.57, align 4
  br label %tile.end.48

tile.end.48:                                      ; preds = %tile.body.27, %tile.load.46
  %t.59 = phi float [ %t.58, %tile.load.46 ], [ 0.000000e+00, %tile.body.27 ]
  %t.60 = getelementptr [64 x float], [64 x float]* %top.slot28, i64 0, i64 %krn.tile.axis.25.slot.032
  store float %t.59, float* %t.60, align 4
  %t.61 = getelementptr [64 x i1], [64 x i1]* %top.valid.slot29, i64 0, i64 %krn.tile.axis.25.slot.032
  store i1 %t.45, i1* %t.61, align 1
  %t.63 = add nuw nsw i64 %krn.tile.axis.25.slot.032, 1
  %t.30 = icmp ult i64 %krn.tile.axis.25.slot.032, 63
  br i1 %t.30, label %tile.body.27, label %tile.end.21

tile.end.21:                                      ; preds = %tile.end.48
  %t.66 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.67 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.68 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.69 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.70 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.73 = mul i32 %t.70, %t.68
  %reass.add = add i32 %t.73, %t.67
  %reass.mul = mul i32 %reass.add, %t.69
  %t.75 = add i32 %reass.mul, %t.66
  %t.76 = zext i32 %t.75 to i64
  %t.9934 = icmp sgt i64 %x_n1, 0
  br i1 %t.9934, label %for.body.96.lr.ph, label %count.body.443

for.body.96.lr.ph:                                ; preds = %tile.end.21
  %x_s0 = mul i64 %x_n2, %x_n1
  %t.173 = icmp ult i32 %t.75, 64
  %t.174 = select i1 %t.173, i64 %t.76, i64 0
  %t.177 = icmp ugt i64 %x_n0, %t.35
  %t.191 = mul i64 %x_s0, %t.35
  %t.247 = and i32 %t.75, 31
  %t.248 = icmp eq i32 %t.247, 0
  %11 = lshr i32 %t.75, 3
  %t.251 = and i32 %11, 536870908
  %12 = zext i32 %t.251 to i64
  %t.252 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x float] addrspace(3)* @krn.lane.partial to i8 addrspace(3)*), i64 %12
  %t.253 = bitcast i8 addrspace(3)* %t.252 to float addrspace(3)*
  %t.356 = getelementptr i8, i8 addrspace(3)* bitcast ([4 x i32] addrspace(3)* @krn.lane.count to i8 addrspace(3)*), i64 %12
  %t.357 = bitcast i8 addrspace(3)* %t.356 to i32 addrspace(3)*
  %13 = tail call i64 @llvm.umin.i64(i64 %t.76, i64 63)
  %t.418 = getelementptr [64 x float], [64 x float]* %krn.table.145.slot30, i64 0, i64 %13
  %t.419 = getelementptr [64 x i1], [64 x i1]* %krn.table.145.valid.slot31, i64 0, i64 %13
  br label %for.body.96

for.body.96:                                      ; preds = %for.body.96.lr.ph, %count.body.401
  %krn.count.94.slot.039 = phi i64 [ 0, %for.body.96.lr.ph ], [ %t.429, %count.body.401 ]
  %acc.valid.slot.036 = phi i1 [ true, %for.body.96.lr.ph ], [ %t.423, %count.body.401 ]
  %acc.slot.035 = phi float [ 0.000000e+00, %for.body.96.lr.ph ], [ %t.422, %count.body.401 ]
  %t.179 = add i64 %krn.count.94.slot.039, %t.174
  %t.180 = icmp ult i64 %t.179, %x_n1
  %t.186 = and i1 %t.177, %t.180
  %t.193 = mul i64 %t.179, %x_n2
  br label %tile.body.155

tile.body.155:                                    ; preds = %for.body.96, %lane.merged.354
  %krn.tile.axis.153.slot.033 = phi i64 [ 0, %for.body.96 ], [ %t.385, %lane.merged.354 ]
  %t.184 = add nuw nsw i64 %krn.tile.axis.153.slot.033, %t.11
  %t.185 = icmp ult i64 %t.184, %x_n2
  %t.187 = and i1 %t.186, %t.185
  br i1 %t.187, label %tile.load.188, label %tile.end.190

tile.load.188:                                    ; preds = %tile.body.155
  %t.192 = add i64 %t.184, %x_off
  %t.194 = add i64 %t.192, %t.191
  %t.196 = add i64 %t.194, %t.193
  %t.197 = shl i64 %t.196, 2
  %t.198 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.197
  %t.199 = bitcast i8 addrspace(1)* %t.198 to float addrspace(1)*
  %t.200 = load float, float addrspace(1)* %t.199, align 4
  br label %tile.end.190

tile.end.190:                                     ; preds = %tile.body.155, %tile.load.188
  %t.201 = phi float [ %t.200, %tile.load.188 ], [ 0.000000e+00, %tile.body.155 ]
  %t.204 = getelementptr [64 x float], [64 x float]* %top.slot28, i64 0, i64 %krn.tile.axis.153.slot.033
  %t.205 = getelementptr [64 x i1], [64 x i1]* %top.valid.slot29, i64 0, i64 %krn.tile.axis.153.slot.033
  %t.206 = load float, float* %t.204, align 4
  %t.207 = load i1, i1* %t.205, align 1
  %t.208 = fsub float %t.201, %t.206
  %t.209 = and i1 %t.187, %t.207
  %t.210 = tail call float @air.exp.f32(float %t.208)
  %t.211 = and i1 %t.173, %t.209
  %t.215 = select i1 %t.211, float %t.210, float -0.000000e+00
  %t.217 = bitcast float %t.215 to i32
  %t.219 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.217, i16 16)
  %t.220 = bitcast i32 %t.219 to float
  %t.221 = fadd float %t.215, %t.220
  %t.223 = bitcast float %t.221 to i32
  %t.225 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.223, i16 8)
  %t.226 = bitcast i32 %t.225 to float
  %t.227 = fadd float %t.221, %t.226
  %t.229 = bitcast float %t.227 to i32
  %t.231 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.229, i16 4)
  %t.232 = bitcast i32 %t.231 to float
  %t.233 = fadd float %t.227, %t.232
  %t.235 = bitcast float %t.233 to i32
  %t.237 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.235, i16 2)
  %t.238 = bitcast i32 %t.237 to float
  %t.239 = fadd float %t.233, %t.238
  %t.241 = bitcast float %t.239 to i32
  %t.243 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.241, i16 1)
  br i1 %t.248, label %lane.lead.249, label %lane.merged.250

lane.lead.249:                                    ; preds = %tile.end.190
  %t.244 = bitcast i32 %t.243 to float
  %t.245 = fadd float %t.239, %t.244
  store float %t.245, float addrspace(3)* %t.253, align 4
  br label %lane.merged.250

lane.merged.250:                                  ; preds = %lane.lead.249, %tile.end.190
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.258 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 0), align 16
  %t.262 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 1), align 4
  %t.263 = fadd float %t.258, %t.262
  %t.267 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 2), align 8
  %t.268 = fadd float %t.263, %t.267
  %t.272 = load float, float addrspace(3)* getelementptr inbounds ([4 x float], [4 x float] addrspace(3)* @krn.lane.partial, i64 0, i64 3), align 4
  %t.273 = fadd float %t.268, %t.272
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.187, label %tile.load.302, label %tile.end.304

tile.load.302:                                    ; preds = %lane.merged.250
  %t.306 = add i64 %t.184, %x_off
  %t.308 = add i64 %t.306, %t.191
  %t.310 = add i64 %t.308, %t.193
  %t.311 = shl i64 %t.310, 2
  %t.312 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.311
  %t.313 = bitcast i8 addrspace(1)* %t.312 to float addrspace(1)*
  %t.314 = load float, float addrspace(1)* %t.313, align 4
  br label %tile.end.304

tile.end.304:                                     ; preds = %lane.merged.250, %tile.load.302
  %t.315 = phi float [ %t.314, %tile.load.302 ], [ 0.000000e+00, %lane.merged.250 ]
  %t.322 = fsub float %t.315, %t.206
  %t.324 = tail call float @air.exp.f32(float %t.322)
  %narrow = select i1 %t.173, i1 %t.209, i1 false
  %t.329 = zext i1 %narrow to i32
  %t.332 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.329, i16 16)
  %t.333 = add i32 %t.332, %t.329
  %t.336 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.333, i16 8)
  %t.337 = add i32 %t.333, %t.336
  %t.340 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.337, i16 4)
  %t.341 = add i32 %t.337, %t.340
  %t.344 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.341, i16 2)
  %t.345 = add i32 %t.341, %t.344
  %t.348 = tail call i32 @air.simd_shuffle_xor.i32(i32 %t.345, i16 1)
  br i1 %t.248, label %lane.lead.353, label %lane.merged.354

lane.lead.353:                                    ; preds = %tile.end.304
  %t.349 = add i32 %t.345, %t.348
  store i32 %t.349, i32 addrspace(3)* %t.357, align 4
  br label %lane.merged.354

lane.merged.354:                                  ; preds = %lane.lead.353, %tile.end.304
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.362 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 0), align 16
  %t.366 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 1), align 4
  %t.367 = add i32 %t.366, %t.362
  %t.371 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 2), align 8
  %t.372 = add i32 %t.367, %t.371
  %t.376 = load i32, i32 addrspace(3)* getelementptr inbounds ([4 x i32], [4 x i32] addrspace(3)* @krn.lane.count, i64 0, i64 3), align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  %t.377 = sub i32 0, %t.376
  %t.378 = icmp ne i32 %t.372, %t.377
  %t.379 = select i1 %t.378, float %t.273, float 0.000000e+00
  %t.382 = getelementptr [64 x float], [64 x float]* %krn.table.145.slot30, i64 0, i64 %krn.tile.axis.153.slot.033
  store float %t.379, float* %t.382, align 4
  %t.383 = getelementptr [64 x i1], [64 x i1]* %krn.table.145.valid.slot31, i64 0, i64 %krn.tile.axis.153.slot.033
  store i1 %t.378, i1* %t.383, align 1
  %t.385 = add nuw nsw i64 %krn.tile.axis.153.slot.033, 1
  %t.158 = icmp ult i64 %krn.tile.axis.153.slot.033, 63
  br i1 %t.158, label %tile.body.155, label %count.body.401

count.body.401:                                   ; preds = %lane.merged.354
  %t.420 = load float, float* %t.418, align 4
  %t.421 = load i1, i1* %t.419, align 1
  %t.422 = fadd float %acc.slot.035, %t.420
  %t.423 = and i1 %acc.valid.slot.036, %t.421
  %t.429 = add i64 %krn.count.94.slot.039, 64
  %t.99 = icmp sgt i64 %x_n1, %t.429
  br i1 %t.99, label %for.body.96, label %count.body.443

count.body.443:                                   ; preds = %count.body.401, %tile.end.21
  %acc.slot.0.lcssa = phi float [ 0.000000e+00, %tile.end.21 ], [ %t.422, %count.body.401 ]
  %acc.valid.slot.0.lcssa = phi i1 [ true, %tile.end.21 ], [ %t.423, %count.body.401 ]
  %t.450 = icmp ult i32 %t.75, 64
  %t.451 = select i1 %t.450, i64 %t.76, i64 63
  %t.460 = icmp ugt i64 %total_n0, %t.35
  %t.462 = icmp ne i64 %total_n1, 0
  %t.466 = add nuw nsw i64 %t.451, %t.11
  %t.467 = icmp ult i64 %t.466, %total_n2
  %t.468 = and i1 %t.450, %acc.valid.slot.0.lcssa
  %t.469 = and i1 %t.460, %t.468
  %t.470 = and i1 %t.462, %t.469
  %t.471 = and i1 %t.467, %t.470
  br i1 %t.471, label %guard.taken.472, label %count.end.444

guard.taken.472:                                  ; preds = %count.body.443
  %total_s0 = mul i64 %total_n1, %t.35
  %t.474 = mul i64 %total_s0, %total_n2
  %t.475 = add i64 %total_off, %t.466
  %t.479 = add i64 %t.475, %t.474
  %t.480 = shl i64 %t.479, 2
  %t.481 = getelementptr i8, i8 addrspace(1)* %total, i64 %t.480
  %t.482 = bitcast i8 addrspace(1)* %t.481 to float addrspace(1)*
  store float %acc.slot.0.lcssa, float addrspace(1)* %t.482, align 4
  br label %count.end.444

count.end.444:                                    ; preds = %guard.taken.472, %count.body.443
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #0

attributes #0 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14}
!llvm.module.flags = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @sum_exp_middle, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 168, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!7 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!8 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!9 = !{i32 6, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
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
