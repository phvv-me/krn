; krn 0.0.1, kernel softmax_middle, target apple_m4, after metal-opt -O2
; ModuleID = '<stdin>'
source_filename = "<stdin>"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.1"

@krn.stage.148 = internal unnamed_addr addrspace(3) global [256 x i8] undef, align 16
@krn.stage.148.valid = internal unnamed_addr addrspace(3) global [256 x i8] undef, align 16
@krn.stage.199 = internal unnamed_addr addrspace(3) global [256 x i8] undef, align 16
@krn.stage.199.valid = internal unnamed_addr addrspace(3) global [256 x i8] undef, align 16

declare void @air.wg.barrier(i32, i32, i32) local_unnamed_addr

declare float @air.exp.f32(float) local_unnamed_addr

define void @softmax_middle(i8 addrspace(1)* nocapture readonly %x, i8 addrspace(1)* nocapture readonly %peak, i8 addrspace(1)* nocapture readonly %total, i8 addrspace(1)* noalias nocapture writeonly %out, i8 addrspace(2)* nocapture readonly %krn.block, <3 x i32> %krn.threadgroup_position_in_grid, <3 x i32> %krn.thread_position_in_threadgroup, <3 x i32> %krn.threads_per_threadgroup) local_unnamed_addr {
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
  %total_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 112
  %6 = bitcast i8 addrspace(2)* %total_n0.slot to i64 addrspace(2)*
  %total_n0 = load i64, i64 addrspace(2)* %6, align 8
  %total_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 120
  %7 = bitcast i8 addrspace(2)* %total_n1.slot to i64 addrspace(2)*
  %total_n1 = load i64, i64 addrspace(2)* %7, align 8
  %total_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 128
  %8 = bitcast i8 addrspace(2)* %total_n2.slot to i64 addrspace(2)*
  %total_n2 = load i64, i64 addrspace(2)* %8, align 8
  %total_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 160
  %9 = bitcast i8 addrspace(2)* %total_off.slot to i64 addrspace(2)*
  %total_off = load i64, i64 addrspace(2)* %9, align 8
  %out_n0.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 168
  %10 = bitcast i8 addrspace(2)* %out_n0.slot to i64 addrspace(2)*
  %out_n0 = load i64, i64 addrspace(2)* %10, align 8
  %out_n1.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 176
  %11 = bitcast i8 addrspace(2)* %out_n1.slot to i64 addrspace(2)*
  %out_n1 = load i64, i64 addrspace(2)* %11, align 8
  %out_n2.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 184
  %12 = bitcast i8 addrspace(2)* %out_n2.slot to i64 addrspace(2)*
  %out_n2 = load i64, i64 addrspace(2)* %12, align 8
  %out_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 216
  %13 = bitcast i8 addrspace(2)* %out_off.slot to i64 addrspace(2)*
  %out_off = load i64, i64 addrspace(2)* %13, align 8
  %t.1 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 1
  %t.9 = extractelement <3 x i32> %krn.threadgroup_position_in_grid, i64 0
  %t.10 = zext i32 %t.9 to i64
  %t.11 = shl nuw nsw i64 %t.10, 6
  %t.18 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 0
  %t.19 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 1
  %t.20 = extractelement <3 x i32> %krn.thread_position_in_threadgroup, i64 2
  %t.21 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 0
  %t.22 = extractelement <3 x i32> %krn.threads_per_threadgroup, i64 1
  %t.25 = mul i32 %t.22, %t.20
  %reass.add = add i32 %t.25, %t.19
  %reass.mul = mul i32 %reass.add, %t.21
  %t.27 = add i32 %reass.mul, %t.18
  %t.28 = zext i32 %t.27 to i64
  %14 = tail call i64 @llvm.umin.i64(i64 %t.28, i64 63)
  %t.43 = zext i32 %t.1 to i64
  %t.44 = icmp ugt i64 %peak_n0, %t.43
  %t.46 = icmp ne i64 %peak_n1, 0
  %t.50 = or i64 %14, %t.11
  %t.51 = icmp ult i64 %t.50, %peak_n2
  %t.52 = and i1 %t.44, %t.46
  %t.53 = and i1 %t.52, %t.51
  br i1 %t.53, label %tile.load.54, label %tile.end.56

tile.load.54:                                     ; preds = %krn.entry
  %peak_off.slot = getelementptr i8, i8 addrspace(2)* %krn.block, i64 104
  %15 = bitcast i8 addrspace(2)* %peak_off.slot to i64 addrspace(2)*
  %peak_off = load i64, i64 addrspace(2)* %15, align 8
  %peak_s0 = mul i64 %peak_n1, %t.43
  %t.57 = mul i64 %peak_s0, %peak_n2
  %t.58 = add i64 %t.57, %t.50
  %t.62 = add i64 %t.58, %peak_off
  %t.63 = shl i64 %t.62, 2
  %t.64 = getelementptr i8, i8 addrspace(1)* %peak, i64 %t.63
  %t.65 = bitcast i8 addrspace(1)* %t.64 to float addrspace(1)*
  %t.66 = load float, float addrspace(1)* %t.65, align 4
  br label %tile.end.56

tile.end.56:                                      ; preds = %krn.entry, %tile.load.54
  %t.67 = phi float [ %t.66, %tile.load.54 ], [ 0.000000e+00, %krn.entry ]
  %t.113 = icmp ugt i64 %total_n0, %t.43
  %t.115 = icmp ne i64 %total_n1, 0
  %t.120 = icmp ult i64 %t.50, %total_n2
  %t.121 = and i1 %t.113, %t.115
  %t.122 = and i1 %t.121, %t.120
  br i1 %t.122, label %tile.load.123, label %tile.end.125

tile.load.123:                                    ; preds = %tile.end.56
  %total_s0 = mul i64 %total_n1, %t.43
  %t.126 = mul i64 %total_s0, %total_n2
  %t.127 = add i64 %total_off, %t.50
  %t.131 = add i64 %t.127, %t.126
  %t.132 = shl i64 %t.131, 2
  %t.133 = getelementptr i8, i8 addrspace(1)* %total, i64 %t.132
  %t.134 = bitcast i8 addrspace(1)* %t.133 to float addrspace(1)*
  %t.135 = load float, float addrspace(1)* %t.134, align 4
  br label %tile.end.125

tile.end.125:                                     ; preds = %tile.end.56, %tile.load.123
  %t.136 = phi float [ %t.135, %tile.load.123 ], [ 0.000000e+00, %tile.end.56 ]
  %t.14619 = icmp sgt i64 %x_n1, 0
  br i1 %t.14619, label %for.body.143.lr.ph, label %for.end.144

for.body.143.lr.ph:                               ; preds = %tile.end.125
  %t.169 = icmp ult i32 %t.27, 64
  %t.184 = shl nuw nsw i64 %t.28, 2
  %t.195 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.148.valid, i64 0, i64 %t.184
  %t.196 = bitcast i8 addrspace(3)* %t.195 to i1 addrspace(3)*
  %t.186 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.148, i64 0, i64 %t.184
  %t.187 = bitcast i8 addrspace(3)* %t.186 to float addrspace(3)*
  %t.246 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.199.valid, i64 0, i64 %t.184
  %t.247 = bitcast i8 addrspace(3)* %t.246 to i1 addrspace(3)*
  %t.237 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.199, i64 0, i64 %t.184
  %t.238 = bitcast i8 addrspace(3)* %t.237 to float addrspace(3)*
  %t.276 = icmp ugt i64 %x_n0, %t.43
  %t.290 = mul i64 %x_n1, %t.43
  %t.348 = icmp ugt i64 %out_n0, %t.43
  %t.363 = mul i64 %out_n1, %t.43
  br label %for.body.143

for.body.143:                                     ; preds = %for.body.143.lr.ph, %count.end.264
  %krn.count.141.slot.020 = phi i64 [ 0, %for.body.143.lr.ph ], [ %t.375, %count.end.264 ]
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br i1 %t.169, label %stage.store.177, label %count.end.214.critedge

stage.store.177:                                  ; preds = %for.body.143
  store float %t.67, float addrspace(3)* %t.187, align 4
  store i1 %t.53, i1 addrspace(3)* %t.196, align 4
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  store float %t.136, float addrspace(3)* %t.238, align 4
  store i1 %t.122, i1 addrspace(3)* %t.247, align 4
  br label %count.end.214

count.end.214.critedge:                           ; preds = %for.body.143
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %count.end.214

count.end.214:                                    ; preds = %count.end.214.critedge, %stage.store.177
  tail call void @air.wg.barrier(i32 3, i32 5, i32 1)
  br label %count.body.263

count.body.263:                                   ; preds = %count.end.214, %guard.skip.362
  %krn.count.261.slot.018 = phi i64 [ 0, %count.end.214 ], [ %t.373, %guard.skip.362 ]
  %t.268 = shl nuw nsw i64 %krn.count.261.slot.018, 7
  %t.269 = add nuw nsw i64 %t.268, %t.28
  %t.270 = icmp ult i64 %t.269, 4096
  %t.271 = select i1 %t.270, i64 %t.269, i64 4095
  %t.272 = and i64 %t.271, 63
  %t.27317 = lshr i64 %t.271, 6
  %t.278 = add i64 %t.27317, %krn.count.141.slot.020
  %t.279 = icmp ult i64 %t.278, %x_n1
  %t.283 = or i64 %t.272, %t.11
  %t.284 = icmp ult i64 %t.283, %x_n2
  %t.285 = and i1 %t.276, %t.279
  %t.286 = and i1 %t.284, %t.285
  br i1 %t.286, label %tile.load.287, label %tile.end.289

tile.load.287:                                    ; preds = %count.body.263
  %reass.add21 = add i64 %t.278, %t.290
  %reass.mul22 = mul i64 %reass.add21, %x_n2
  %t.293 = add i64 %t.283, %x_off
  %t.295 = add i64 %t.293, %reass.mul22
  %t.296 = shl i64 %t.295, 2
  %t.297 = getelementptr i8, i8 addrspace(1)* %x, i64 %t.296
  %t.298 = bitcast i8 addrspace(1)* %t.297 to float addrspace(1)*
  %t.299 = load float, float addrspace(1)* %t.298, align 4
  br label %tile.end.289

tile.end.289:                                     ; preds = %count.body.263, %tile.load.287
  %t.300 = phi float [ %t.299, %tile.load.287 ], [ 0.000000e+00, %count.body.263 ]
  %t.306 = shl nuw nsw i64 %t.272, 2
  %t.308 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.148, i64 0, i64 %t.306
  %t.309 = bitcast i8 addrspace(3)* %t.308 to float addrspace(3)*
  %t.310 = load float, float addrspace(3)* %t.309, align 4
  %t.318 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.148.valid, i64 0, i64 %t.306
  %t.319 = bitcast i8 addrspace(3)* %t.318 to i1 addrspace(3)*
  %t.320 = load i1, i1 addrspace(3)* %t.319, align 4
  %t.321 = fsub float %t.300, %t.310
  %t.322 = and i1 %t.286, %t.320
  %t.323 = tail call float @air.exp.f32(float %t.321)
  %t.341 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.199.valid, i64 0, i64 %t.306
  %t.342 = bitcast i8 addrspace(3)* %t.341 to i1 addrspace(3)*
  %t.343 = load i1, i1 addrspace(3)* %t.342, align 4
  %t.345 = and i1 %t.322, %t.343
  %t.351 = icmp ult i64 %t.278, %out_n1
  %t.356 = icmp ult i64 %t.283, %out_n2
  %t.357 = and i1 %t.270, %t.345
  %t.358 = and i1 %t.348, %t.357
  %t.359 = and i1 %t.351, %t.358
  %t.360 = and i1 %t.356, %t.359
  br i1 %t.360, label %guard.taken.361, label %guard.skip.362

guard.taken.361:                                  ; preds = %tile.end.289
  %reass.add23 = add i64 %t.278, %t.363
  %reass.mul24 = mul i64 %reass.add23, %out_n2
  %t.366 = add i64 %t.283, %out_off
  %t.368 = add i64 %t.366, %reass.mul24
  %t.369 = shl i64 %t.368, 2
  %t.370 = getelementptr i8, i8 addrspace(1)* %out, i64 %t.369
  %t.371 = bitcast i8 addrspace(1)* %t.370 to float addrspace(1)*
  %t.331 = getelementptr [256 x i8], [256 x i8] addrspace(3)* @krn.stage.199, i64 0, i64 %t.306
  %t.332 = bitcast i8 addrspace(3)* %t.331 to float addrspace(3)*
  %t.333 = load float, float addrspace(3)* %t.332, align 4
  %t.344 = fdiv float %t.323, %t.333
  store float %t.344, float addrspace(1)* %t.371, align 4
  br label %guard.skip.362

guard.skip.362:                                   ; preds = %guard.taken.361, %tile.end.289
  %t.373 = add nuw nsw i64 %krn.count.261.slot.018, 1
  %t.266 = icmp ult i64 %krn.count.261.slot.018, 31
  br i1 %t.266, label %count.body.263, label %count.end.264

count.end.264:                                    ; preds = %guard.skip.362
  %t.375 = add i64 %krn.count.141.slot.020, 64
  %t.146 = icmp slt i64 %t.375, %x_n1
  br i1 %t.146, label %for.body.143, label %for.end.144

for.end.144:                                      ; preds = %count.end.264, %tile.end.125
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind readnone speculatable willreturn
declare i64 @llvm.umin.i64(i64, i64) #0

attributes #0 = { nocallback nofree nosync nounwind readnone speculatable willreturn }

!air.kernel = !{!0}
!air.version = !{!11}
!air.language_version = !{!12}
!air.compile_options = !{!13, !14, !15}
!llvm.module.flags = !{!16, !17, !18, !19, !20, !21, !22}

!0 = !{void (i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(1)*, i8 addrspace(2)*, <3 x i32>, <3 x i32>, <3 x i32>)* @softmax_middle, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!7 = !{i32 4, !"air.buffer", !"air.buffer_size", i32 224, !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"ulong"}
!8 = !{i32 5, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threadgroup_position_in_grid"}
!9 = !{i32 6, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"thread_position_in_threadgroup"}
!10 = !{i32 7, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", !"air.arg_name", !"threads_per_threadgroup"}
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
